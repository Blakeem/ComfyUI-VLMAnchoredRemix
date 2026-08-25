"""pipeline.py: the builders, the three stages, and the run that chains them.

What is pinned here: BasicScheduler's arithmetic in build_sigmas, the ONE-lanczos init rule
and its mid-gray fallback, the noise draw's full-batch contract (the two pictures of a B=2
input must not share noise), that the sample stage never builds its own progress callback,
the decode fold and clamp, remix's per-picture wiring and batch broadcast, the caption
display landing before the sampling it describes, and the torch-only module scope.
Duck-typed fakes stand in for the VAE, the model and the guider, so no comfy install, no
model and no GPU are needed.
"""
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch

from vlm_anchored_remix import conditioning, pipeline

REPO_ROOT = Path(__file__).parent.parent.resolve()

# Fixture geometry: a 128x96 px base inside a 256x256 px box solves to 256x192 px.
BASE_H, BASE_W = 96, 128
MAX_W, MAX_H = 256, 256
SOLVED_W, SOLVED_H = 256, 192


class FakeVAE:
    """Duck-typed VAE at /8 spatial compression. `latent_dim` 3 is the video family (Wan,
    which Krea 2 uses), whose 5-D latent the noise draw and the decode fold both handle."""

    def __init__(self, latent_channels=16, latent_dim=2, decode_fill=0.5):
        self.latent_channels = latent_channels
        self.latent_dim = latent_dim
        self.decode_fill = decode_fill
        self.encoded = []
        self.decoded = []

    def encode(self, pixels):
        self.encoded.append(pixels)
        batch, height, width = int(pixels.shape[0]), int(pixels.shape[1]), int(pixels.shape[2])
        if self.latent_dim == 3:
            return torch.zeros((batch, self.latent_channels, 1, height // 8, width // 8))
        return torch.zeros((batch, self.latent_channels, height // 8, width // 8))

    def decode(self, samples):
        self.decoded.append(samples)
        height, width = int(samples.shape[-2]) * 8, int(samples.shape[-1]) * 8
        if samples.ndim == 5:
            shape = (int(samples.shape[0]), int(samples.shape[2]), height, width, 3)
        else:
            shape = (int(samples.shape[0]), height, width, 3)
        return torch.full(shape, self.decode_fill)


class FakeModel:
    """The one thing build_sigmas touches on a MODEL: get_model_object("model_sampling")."""

    def __init__(self):
        self.model_sampling = object()
        self.requested = []

    def get_model_object(self, name):
        self.requested.append(name)
        return self.model_sampling


class FakeGuider:
    """The guider surface sample_latent uses, for the stage tests that build no guider."""

    def __init__(self, returns=None):
        self.calls = []
        self.returns = returns

    def sample(self, noise, latent_image, sampler, sigmas, callback=None, disable_pbar=False, seed=None, **kwargs):
        self.calls.append({"noise": noise, "latent_image": latent_image, "sampler": sampler,
                           "sigmas": sigmas, "callback": callback,
                           "disable_pbar": disable_pbar, "seed": seed, **kwargs})
        return latent_image if self.returns is None else self.returns


@pytest.fixture
def no_previewer(monkeypatch):
    # A poisoned latent_preview: node.py owns the run's single ProgressBar, so the pipeline
    # touching prepare_callback at all is the failure this fixture makes loud.
    module = types.ModuleType("latent_preview")

    def prepare_callback(model, steps, x0_output_dict=None):
        raise AssertionError("pipeline.py must not build its own progress callback")

    module.prepare_callback = prepare_callback
    monkeypatch.setitem(sys.modules, "latent_preview", module)
    return module


@pytest.fixture
def stub_conditioning(monkeypatch):
    # build_conditioning replaced by a recorder handing back per-call sentinels: the
    # conditioning stage has its own test file, and the pipeline only has to route it.
    calls = []

    def build_conditioning(clip, vision_image=None, caption_image=None, caption_image_2=None,
                           caption_select=conditioning.CAPTION_OFF,
                           caption_select_2=conditioning.CAPTION_OFF, positive="",
                           negative="", vision_megapixels=None, vision_image_2=None,
                           vision_mask=None, vision_blend=None):
        calls.append({"clip": clip, "vision_image": vision_image,
                      "caption_image": caption_image, "caption_image_2": caption_image_2,
                      "caption_select": caption_select,
                      "caption_select_2": caption_select_2, "positive": positive,
                      "negative": negative, "vision_megapixels": vision_megapixels,
                      "vision_image_2": vision_image_2, "vision_mask": vision_mask,
                      "vision_blend": vision_blend})
        return f"positive-{len(calls)}", f"negative-{len(calls)}", f"caption-{len(calls)}"

    monkeypatch.setattr(pipeline.conditioning, "build_conditioning", build_conditioning)
    return calls


def _canvas(value=0.0, batch=1, height=BASE_H, width=BASE_W, channels=3):
    return torch.full((batch, height, width, channels), float(value))


def _mask(value=0.0, batch=1, height=BASE_H, width=BASE_W):
    return torch.full((batch, height, width), float(value))


# --- build_sigmas: BasicScheduler's arithmetic ------------------------------------------

def test_build_sigmas_full_denoise_schedules_exactly_steps(comfy_stubs):
    model = FakeModel()

    sigmas = pipeline.build_sigmas(model, "sgm_uniform", 20, 1.0)

    assert model.requested == ["model_sampling"]
    assert comfy_stubs["calculate_sigmas_calls"] == [(model.model_sampling, "sgm_uniform", 20)]
    # The stub returns 0..total_steps, so the tail slice is directly readable.
    assert torch.equal(sigmas, torch.arange(21, dtype=torch.float32))


@pytest.mark.parametrize("steps,denoise,total_steps", [
    (20, 0.5, 40),
    (28, 0.35, 80),
    (8, 0.75, 10),    # int(8/0.75) truncates 10.66 -> 10, as in core
])
def test_build_sigmas_partial_denoise_slices_the_tail(comfy_stubs, steps, denoise, total_steps):
    sigmas = pipeline.build_sigmas(FakeModel(), "normal", steps, denoise)

    assert comfy_stubs["calculate_sigmas_calls"][0][2] == total_steps
    assert sigmas.numel() == steps + 1
    # The tail of 0..total_steps: the schedule starts partway down, which IS the denoise.
    assert torch.equal(sigmas, torch.arange(total_steps - steps, total_steps + 1, dtype=torch.float32))


@pytest.mark.parametrize("denoise", [0.0, -1.0])
def test_build_sigmas_zero_denoise_returns_empty_without_scheduling(comfy_stubs, denoise):
    sigmas = pipeline.build_sigmas(FakeModel(), "normal", 20, denoise)

    assert sigmas.numel() == 0
    assert comfy_stubs["calculate_sigmas_calls"] == []


# --- build_guider / Noise_RandomNoise ---------------------------------------------------

def test_build_guider_sets_conds_and_cfg(comfy_stubs):
    model = FakeModel()
    positive, negative = object(), object()

    guider = pipeline.build_guider(model, positive, negative, 3.5)

    assert guider.model_patcher is model
    assert guider.cfg == 3.5
    assert guider.original_conds == {"positive": positive, "negative": negative}


def test_noise_stores_the_seed():
    assert pipeline.Noise_RandomNoise(1234).seed == 1234


def test_noise_delegates_to_prepare_noise(comfy_stubs):
    samples = torch.zeros(2, 4, 8, 8)

    out = pipeline.Noise_RandomNoise(99).generate_noise({"samples": samples, "batch_index": [1, 0]})

    assert comfy_stubs["prepare_noise_calls"] == [(samples, 99, [1, 0])]
    assert out.shape == samples.shape


# --- the init stage ---------------------------------------------------------------------

def test_a_base_already_at_the_solved_size_is_never_resized(comfy_stubs):
    # comfy's lanczos is a uint8 PIL round trip, so a same-size resize would cost quality
    # instead of doing nothing.
    vae = FakeVAE()
    base = _canvas(0.25, height=SOLVED_H, width=SOLVED_W)

    latent = pipeline.init_latent(vae, base, SOLVED_W, SOLVED_H)

    assert comfy_stubs["common_upscale_calls"] == []
    assert torch.equal(vae.encoded[0], base)
    assert latent.shape == (1, 16, SOLVED_H // 8, SOLVED_W // 8)


def test_a_base_off_the_solved_size_takes_exactly_one_lanczos(comfy_stubs):
    vae = FakeVAE()

    pipeline.init_latent(vae, _canvas(), SOLVED_W, SOLVED_H)

    assert comfy_stubs["common_upscale_calls"] == [
        ((1, 3, BASE_H, BASE_W), SOLVED_W, SOLVED_H, "lanczos", "disabled")]
    assert vae.encoded[0].shape == (1, SOLVED_H, SOLVED_W, 3)


def test_a_four_channel_base_is_narrowed_to_rgb(comfy_stubs):
    vae = FakeVAE()

    pipeline.init_latent(vae, _canvas(channels=4, height=SOLVED_H, width=SOLVED_W),
                         SOLVED_W, SOLVED_H)

    assert vae.encoded[0].shape[-1] == 3


def test_no_base_encodes_a_mid_gray_canvas_at_the_solved_size(comfy_stubs):
    # Content-free by design: intake requires denoise 1.0 without a base, so only the shape
    # of this encode survives.
    vae = FakeVAE()

    latent = pipeline.init_latent(vae, None, SOLVED_W, SOLVED_H)

    assert comfy_stubs["common_upscale_calls"] == []
    canvas = vae.encoded[0]
    assert canvas.shape == (1, SOLVED_H, SOLVED_W, 3)
    assert torch.equal(canvas, torch.full_like(canvas, 0.5))
    assert latent.shape == (1, 16, SOLVED_H // 8, SOLVED_W // 8)


# --- the sample stage --------------------------------------------------------------------

def test_the_noise_dummy_mirrors_a_four_dimensional_latent(comfy_stubs, no_previewer):
    latent = torch.zeros(1, 16, 24, 32)
    guider = FakeGuider()

    pipeline.sample_latent(guider, "SAMPLER", "SIGMAS", latent, pipeline.Noise_RandomNoise(7))

    drawn, seed, batch_inds = comfy_stubs["prepare_noise_calls"][0]
    assert drawn.shape == latent.shape and drawn.dtype == latent.dtype
    assert (seed, batch_inds) == (7, None)
    assert guider.calls[0]["noise"].shape == latent.shape


def test_the_noise_dummy_mirrors_a_video_family_five_dimensional_latent(comfy_stubs, no_previewer):
    # A 4-D draw against a 5-D latent would broadcast the sampler's noise/latent mix into a
    # fake temporal axis, which temporal models fold back into the batch.
    latent = torch.zeros(1, 16, 1, 24, 32)
    guider = FakeGuider()

    pipeline.sample_latent(guider, "SAMPLER", "SIGMAS", latent, pipeline.Noise_RandomNoise(7))

    assert comfy_stubs["prepare_noise_calls"][0][0].shape == latent.shape
    assert guider.calls[0]["noise"].shape == latent.shape


def test_the_draw_covers_the_full_batch_and_the_picture_takes_its_own_row(comfy_stubs, no_previewer):
    latent = torch.zeros(1, 16, 24, 32)
    rows = []

    for index in range(2):
        guider = FakeGuider()
        pipeline.sample_latent(guider, "SAMPLER", "SIGMAS", latent, pipeline.Noise_RandomNoise(7),
                               batch_size=2, batch_index=index)
        assert comfy_stubs["prepare_noise_calls"][index][0].shape == (2, 16, 24, 32)
        rows.append(guider.calls[0]["noise"])

    assert all(row.shape == latent.shape for row in rows)
    assert not torch.equal(rows[0], rows[1])


def test_the_stage_hands_the_callers_callback_to_the_sampler(comfy_stubs, no_previewer):
    # `no_previewer` is the other half of this: the stage must never build a callback of
    # its own, because node.py owns the run's single ProgressBar.
    callback = object()
    guider = FakeGuider()
    sigmas = torch.arange(9, dtype=torch.float32)

    pipeline.sample_latent(guider, "SAMPLER", sigmas, torch.zeros(1, 16, 24, 32),
                           pipeline.Noise_RandomNoise(7), callback=callback)

    call = guider.calls[0]
    assert call["callback"] is callback
    assert call["sampler"] == "SAMPLER"
    assert torch.equal(call["sigmas"], sigmas)      # the FULL schedule, never a slice
    assert call["seed"] == 7
    assert call["disable_pbar"] is False


def test_no_callback_leaves_the_sampler_with_none(comfy_stubs, no_previewer):
    guider = FakeGuider()

    pipeline.sample_latent(guider, "SAMPLER", "SIGMAS", torch.zeros(1, 16, 24, 32),
                           pipeline.Noise_RandomNoise(7))

    assert guider.calls[0]["callback"] is None


# --- the decode stage --------------------------------------------------------------------

def test_decode_clamps_the_image_into_gamut():
    class OutOfGamutVAE:
        def decode(self, samples):
            return torch.tensor([[[[-0.5, 0.25, 1.5]]]])

    image = pipeline.decode_image(OutOfGamutVAE(), torch.zeros(1, 16, 1, 1))

    assert torch.equal(image, torch.tensor([[[[0.0, 0.25, 1.0]]]]))


def test_decode_folds_a_video_family_decode_back_to_bhwc():
    # A video-family VAE decodes to [B,T,H,W,C]; T is 1 by construction, so folding it into
    # the batch is what core's VAEDecode does and keeps the IMAGE contract.
    vae = FakeVAE(latent_dim=3)

    image = pipeline.decode_image(vae, torch.zeros(2, 16, 1, 24, 32))

    assert image.shape == (2, 192, 256, 3)


# --- remix --------------------------------------------------------------------------------

def _remix(vae, **kwargs):
    return pipeline.remix(FakeModel(), "CLIP", vae, "SAMPLER", "SIGMAS",
                          pipeline.Noise_RandomNoise(42), 3.5, MAX_W, MAX_H, **kwargs)


def test_remix_chains_conditioning_into_the_guider_the_sampler_and_the_decode(
        comfy_stubs, no_previewer, stub_conditioning):
    vae = FakeVAE()
    base = _canvas(0.25)

    image, _captions = _remix(vae, base_image=base, caption_select="full scene",
                              caption_select_2="objects", positive="sharp fine detail",
                              negative="blurry")

    assert len(stub_conditioning) == 1
    assert stub_conditioning[0]["caption_select"] == "full scene"
    assert stub_conditioning[0]["caption_select_2"] == "objects"
    assert stub_conditioning[0]["positive"] == "sharp fine detail"
    assert stub_conditioning[0]["negative"] == "blurry"
    # conditioning -> guider -> sample -> decode, one chain per picture.
    call = comfy_stubs["sample_calls"][0]
    assert call["guider"].original_conds == {"positive": "positive-1", "negative": "negative-1"}
    assert call["guider"].cfg == 3.5
    assert torch.equal(vae.decoded[0], call["latent_image"] + call["noise"])
    assert image.shape == (1, SOLVED_H, SOLVED_W, 3)


def test_remix_solves_the_size_once_from_the_ratio_source(comfy_stubs, no_previewer, stub_conditioning):
    # base wins the priority, so the 128x96 base sets the ratio even with other sockets
    # connected, and the init resize targets the solved size.
    vae = FakeVAE()

    _remix(vae, base_image=_canvas(), vision_image=_canvas(height=64, width=256))

    assert comfy_stubs["common_upscale_calls"] == [
        ((1, 3, BASE_H, BASE_W), SOLVED_W, SOLVED_H, "lanczos", "disabled")]
    assert vae.encoded[0].shape == (1, SOLVED_H, SOLVED_W, 3)


def test_remix_without_a_base_starts_from_the_gray_canvas_at_the_vision_ratio(
        comfy_stubs, no_previewer, stub_conditioning):
    vae = FakeVAE()

    image, _captions = _remix(vae, vision_image=_canvas())

    canvas = vae.encoded[0]
    assert torch.equal(canvas, torch.full_like(canvas, 0.5))
    assert image.shape == (1, SOLVED_H, SOLVED_W, 3)


def test_the_second_caption_image_alone_drives_the_ratio_and_the_batch(
        comfy_stubs, no_previewer, stub_conditioning):
    # Last in the priority, so a run with only caption_image_2 connected still solves a size
    # and still loops one picture at a time. A 256x64 source fills the box's width alone.
    vae = FakeVAE()

    image, captions = _remix(vae, caption_image_2=_canvas(1.0, batch=2, height=64, width=256),
                             caption_select_2="objects")

    assert [call["caption_select_2"] for call in stub_conditioning] == ["objects"] * 2
    assert all(int(call["caption_image_2"].shape[0]) == 1 for call in stub_conditioning)
    assert captions == ["caption-1", "caption-2"]
    assert image.shape == (2, 64, 256, 3)


def test_the_two_pictures_of_a_batch_receive_different_noise(comfy_stubs, no_previewer, stub_conditioning):
    # The whole point of the full-batch draw: a per-picture [1,...] draw would hand both
    # pictures the same noise, because prepare_noise makes ONE randn over the size given.
    vae = FakeVAE()

    image, _captions = _remix(vae, base_image=_canvas(batch=2))

    first, second = comfy_stubs["sample_calls"]
    assert first["noise"].shape == (1, 16, SOLVED_H // 8, SOLVED_W // 8)
    assert not torch.equal(first["noise"], second["noise"])
    assert image.shape == (2, SOLVED_H, SOLVED_W, 3)


def test_a_batch_loops_per_picture_with_its_own_conditioning(comfy_stubs, no_previewer, stub_conditioning):
    vae = FakeVAE()
    vision = torch.cat([_canvas(1.0), _canvas(2.0)], dim=0)

    _remix(vae, vision_image=vision)

    assert len(stub_conditioning) == 2
    assert [float(call["vision_image"][0, 0, 0, 0]) for call in stub_conditioning] == [1.0, 2.0]
    assert all(int(call["vision_image"].shape[0]) == 1 for call in stub_conditioning)
    guiders = [call["guider"].original_conds["positive"] for call in comfy_stubs["sample_calls"]]
    assert guiders == ["positive-1", "positive-2"]


def test_every_picture_of_a_batch_is_conditioned_on_the_callers_own_text(
        comfy_stubs, no_previewer, stub_conditioning):
    # The loop's own result must never land back on the `positive` / `negative` parameters:
    # picture 2 would then be handed picture 1's CONDITIONING objects in place of the text.
    _remix(FakeVAE(), base_image=torch.cat([_canvas(1.0), _canvas(2.0)], dim=0),
           positive="sharp fine detail", negative="blurry")

    assert [call["positive"] for call in stub_conditioning] == ["sharp fine detail"] * 2
    assert [call["negative"] for call in stub_conditioning] == ["blurry"] * 2


def test_a_batch_returns_one_caption_per_picture_beside_the_image(
        comfy_stubs, no_previewer, stub_conditioning):
    # The STRING output the node joins: the pipeline keeps them one per picture, in order.
    vae = FakeVAE()

    image, captions = _remix(vae, base_image=torch.cat([_canvas(1.0), _canvas(2.0)], dim=0))

    assert captions == ["caption-1", "caption-2"]
    assert image.shape == (2, SOLVED_H, SOLVED_W, 3)


def test_a_batch_one_socket_broadcasts_across_the_drivers_pictures(comfy_stubs, no_previewer, stub_conditioning):
    # The roadmap's batch contract: the driver socket sets the count, and every other
    # connected socket is either batch 1 (broadcast) or the driver's batch (matched).
    vae = FakeVAE()
    base = torch.cat([_canvas(1.0), _canvas(2.0)], dim=0)

    _remix(vae, base_image=base, vision_image=_canvas(9.0),
           caption_image=torch.cat([_canvas(3.0), _canvas(4.0)], dim=0),
           caption_image_2=_canvas(7.0), vision_image_2=_canvas(8.0),
           vision_mask=torch.cat([_mask(5.0), _mask(6.0)], dim=0))

    assert [float(call["vision_image"][0, 0, 0, 0]) for call in stub_conditioning] == [9.0, 9.0]
    assert [float(call["caption_image"][0, 0, 0, 0]) for call in stub_conditioning] == [3.0, 4.0]
    assert [float(call["caption_image_2"][0, 0, 0, 0]) for call in stub_conditioning] == [7.0, 7.0]
    assert [float(call["vision_image_2"][0, 0, 0, 0]) for call in stub_conditioning] == [8.0, 8.0]
    assert [float(call["vision_mask"][0, 0, 0]) for call in stub_conditioning] == [5.0, 6.0]


def test_the_blend_inputs_reach_the_conditioning_stage(comfy_stubs, no_previewer, stub_conditioning):
    vae = FakeVAE()
    second, mask = _canvas(7.0), _mask(1.0)

    _remix(vae, vision_image=_canvas(), vision_image_2=second, vision_mask=mask,
           vision_blend="left right")

    call = stub_conditioning[0]
    assert torch.equal(call["vision_image_2"], second)
    assert torch.equal(call["vision_mask"], mask)
    assert call["vision_blend"] == "left right"


def test_a_bare_two_dimensional_mask_is_ranked_before_its_pictures_are_counted(
        comfy_stubs, no_previewer, stub_conditioning):
    # A [H,W] MASK would otherwise report its HEIGHT as a picture count and be rejected
    # against a 1-picture run.
    vae = FakeVAE()

    _remix(vae, vision_image=_canvas(), vision_image_2=_canvas(7.0),
           vision_mask=torch.zeros(BASE_H, BASE_W), vision_blend="mask")

    assert stub_conditioning[0]["vision_mask"].shape == (1, BASE_H, BASE_W)


@pytest.mark.parametrize("socket", ["vision_image", "caption_image", "caption_image_2",
                                    "vision_image_2", "vision_mask"])
@pytest.mark.parametrize("rows", [2, 5])
def test_a_socket_off_the_drivers_picture_count_is_rejected_by_name(
        comfy_stubs, no_previewer, stub_conditioning, socket, rows):
    # Short of the driver, an out-of-range row slice would hand a ZERO-row tensor to the
    # image tokenizer; long of it, the surplus rows would vanish unannounced.
    vae = FakeVAE()
    connected = _mask(batch=rows) if socket == "vision_mask" else _canvas(batch=rows)

    with pytest.raises(ValueError) as error:
        _remix(vae, base_image=_canvas(batch=3), **{socket: connected})

    message = str(error.value)
    assert socket in message and f"{rows} pictures" in message and "3 pictures" in message
    assert comfy_stubs["sample_calls"] == []


# --- the caption display -------------------------------------------------------------------

def test_each_pictures_caption_is_displayed_before_that_picture_is_sampled(
        comfy_stubs, no_previewer, stub_conditioning):
    # The whole point of the live line: the user reads what the picture is being drawn from
    # while it renders, so the call lands before the sampling it describes rather than after.
    vae = FakeVAE()
    shown = []

    def caption_display(text):
        shown.append((text, len(comfy_stubs["sample_calls"])))

    _remix(vae, base_image=torch.cat([_canvas(1.0), _canvas(2.0)], dim=0),
           caption_display=caption_display)

    assert shown == [("caption-1", 0), ("caption-2", 1)]


def test_a_two_caption_picture_displays_and_returns_both_texts_unsplit(
        comfy_stubs, no_previewer, monkeypatch):
    # The stage hands back its two captions already joined first-on-top, and the pipeline
    # carries that ONE string to the display and to the STRING output untouched.
    def build_conditioning(clip, **kwargs):
        return "positive", "negative", "a fox, centre\na wall of tools"

    monkeypatch.setattr(pipeline.conditioning, "build_conditioning", build_conditioning)
    shown = []

    _image, captions = _remix(FakeVAE(), caption_image=_canvas(),
                              caption_image_2=_canvas(1.0), caption_select="full scene",
                              caption_select_2="objects", caption_display=shown.append)

    assert shown == ["a fox, centre\na wall of tools"]
    assert captions == ["a fox, centre\na wall of tools"]


def test_a_picture_that_wrote_no_caption_displays_nothing(comfy_stubs, no_previewer, monkeypatch):
    # An empty caption is a picture with nothing to show, not a blank line under the node.
    def build_conditioning(clip, **kwargs):
        return "positive", "negative", ""

    monkeypatch.setattr(pipeline.conditioning, "build_conditioning", build_conditioning)
    shown = []

    _remix(FakeVAE(), vision_image=_canvas(), caption_display=shown.append)

    assert shown == []


def test_no_caption_display_leaves_the_run_untouched(comfy_stubs, no_previewer, stub_conditioning):
    # Every direct caller and every tests-AB harness passes none, so the run must not depend
    # on one existing.
    image, captions = _remix(FakeVAE(), vision_image=_canvas())

    assert captions == ["caption-1"]
    assert image.shape == (1, SOLVED_H, SOLVED_W, 3)


def test_remix_with_no_image_connected_names_every_socket(comfy_stubs, no_previewer, stub_conditioning):
    with pytest.raises(ValueError) as error:
        _remix(FakeVAE())

    message = str(error.value)
    assert "base_image" in message and "vision_image" in message
    assert "caption_image" in message and "caption_image_2" in message


# --- module scope ------------------------------------------------------------------------

def test_pipeline_module_never_imports_comfy():
    # A module-scope comfy import would pass on a machine where real comfy is importable
    # while silently breaking the stub-based pure suite. Subprocess pins it independent of
    # test order or prior imports.
    code = (
        "import sys\n"
        "import vlm_anchored_remix.pipeline\n"
        "assert 'torch' in sys.modules, 'pipeline.py should import torch at module scope'\n"
        "assert 'comfy' not in sys.modules, 'pipeline.py imported comfy at module scope'\n"
        "assert 'latent_preview' not in sys.modules, 'pipeline.py imported latent_preview'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
