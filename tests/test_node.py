"""node.py: the option surface, the fail-fast intake, the progress callback and the wiring.

What is pinned here: the socket and widget order the node draws, every intake rule rejected
by a message naming its inputs before any encode runs, which widget reaches which pipeline
parameter, the single ProgressBar spanning a batched run, the caption display and its four
silent routes, and the comfy-free module scope. pipeline.remix is a recorder in the wiring
tests and the real function in the two that must reach it, with the conditioning stage
recorded in its place.
"""
import importlib.util
import subprocess
import sys
import types
from pathlib import Path
from typing import ClassVar

import pytest
import torch

from vlm_anchored_remix import conditioning, node, pipeline
from vlm_anchored_remix.node import VLMAnchoredRemix

REPO_ROOT = Path(__file__).parent.parent.resolve()

# Fixture geometry: a 128x96 px source inside a 256x256 px box solves to 256x192 px.
SRC_H, SRC_W = 96, 128

# The required widgets in the order the node draws them, so this fixture stays readable
# against INPUT_TYPES. Handed over as keywords, so the order is documentation rather than
# contract.
WIDGETS = {
    "seed": 1234,
    "steps": 4,
    "cfg": 3.5,
    "sampler_name": "euler",
    "scheduler": "sgm_uniform",
    "denoise": 1.0,
    "caption": "off",
    "caption_2": "off",
    "vision_blend": "mix",
    "vision_megapixels": conditioning.VISION_BUDGET_MEGAPIXELS,
    "max_width": 256,
    "max_height": 256,
}


class FakeVAE:
    """Duck-typed VAE at /8 spatial compression, image family."""

    def __init__(self):
        self.encoded = []

    def encode(self, pixels):
        self.encoded.append(pixels)
        return torch.zeros((int(pixels.shape[0]), 16, int(pixels.shape[1]) // 8, int(pixels.shape[2]) // 8))

    def decode(self, samples):
        return torch.full((int(samples.shape[0]), int(samples.shape[-2]) * 8, int(samples.shape[-1]) * 8, 3), 0.5)


class FakeModel:
    """The MODEL surface both callers touch: build_sigmas asks for model_sampling, the
    previewer asks for the load device and the model's latent format."""

    def __init__(self):
        self.model_sampling = object()
        self.load_device = torch.device("cpu")
        self.model = types.SimpleNamespace(latent_format=object())
        self.requested = []

    def get_model_object(self, name):
        self.requested.append(name)
        return self.model_sampling


class FakeNested:
    """x0 as core hands it to a nested-latent callback: is_nested, with the streams under
    .tensors. No previewer can decode it, which is what the guard in make_progress is for."""

    def __init__(self, stream):
        self.is_nested = True
        self.tensors = [stream]


class FakePreviewer:
    def __init__(self):
        self.calls = []

    def decode_latent_to_preview_image(self, image_format, x0):
        self.calls.append((image_format, x0))
        return b"preview"


@pytest.fixture
def node_stubs(comfy_stubs, monkeypatch):
    """comfy_stubs plus the three surfaces node.py alone reaches: the sampler registry, the
    ProgressBar, and latent_preview. prepare_callback is poisoned because the node owns the
    run's only callback."""
    comfy_stubs["progress_bars"] = []
    comfy_stubs["sampler_object_calls"] = []
    comfy_stubs["previewer"] = None

    class StubKSampler:
        # Lists, as core's registry holds them, so the widget sees the type it will ship with.
        SAMPLERS: ClassVar = ["euler", "dpmpp_2m", "exp_heun_2_x0_sde"]
        SCHEDULERS: ClassVar = ["normal", "sgm_uniform", "simple"]

    class StubSampler:
        def __init__(self, name):
            self.name = name

    class StubProgressBar:
        def __init__(self, total):
            self.total = total
            self.updates = []
            comfy_stubs["progress_bars"].append(self)

        def update_absolute(self, value, total=None, preview=None):
            self.updates.append((value, total, preview))

    def sampler_object(name):
        comfy_stubs["sampler_object_calls"].append(name)
        return StubSampler(name)

    samplers_module = sys.modules["comfy.samplers"]
    monkeypatch.setattr(samplers_module, "KSampler", StubKSampler, raising=False)
    monkeypatch.setattr(samplers_module, "sampler_object", sampler_object, raising=False)
    monkeypatch.setattr(sys.modules["comfy.utils"], "ProgressBar", StubProgressBar, raising=False)

    preview_module = types.ModuleType("latent_preview")
    preview_module.get_previewer = lambda device, latent_format: comfy_stubs["previewer"]

    def prepare_callback(model, steps, x0_output_dict=None):
        raise AssertionError("the node owns the run's single callback; nothing else builds one")

    preview_module.prepare_callback = prepare_callback
    monkeypatch.setitem(sys.modules, "latent_preview", preview_module)
    return comfy_stubs


def _canvas(value=0.0, batch=1, height=SRC_H, width=SRC_W):
    return torch.full((batch, height, width, 3), float(value))


def _drive(monkeypatch, **overrides):
    """refine() with pipeline.remix replaced by a recorder: what is readable afterwards is
    which value reached which parameter, and the callback the node built.

    `captions` is not a widget: it is what the recorder hands back as the pipeline's
    per-picture captions."""
    recorded = {
        "model": FakeModel(),
        "clip": object(),
        "vae": FakeVAE(),
        "remix": None,
        "remixed": torch.rand(1, 192, 256, 3),
        "captions": overrides.pop("captions", [""]),
    }

    def fake_remix(model, clip, vae, sampler, sigmas, noise, cfg, max_width, max_height,
                   vision_image=None, caption_image=None, caption_image_2=None,
                   base_image=None, caption_select=conditioning.CAPTION_OFF,
                   caption_select_2=conditioning.CAPTION_OFF, positive="", negative="",
                   vision_megapixels=None, callback=None, vision_image_2=None,
                   vision_mask=None, vision_blend=None, caption_display=None):
        recorded["remix"] = {
            "model": model, "clip": clip, "vae": vae, "sampler": sampler, "sigmas": sigmas,
            "noise": noise, "cfg": cfg, "max_width": max_width, "max_height": max_height,
            "vision_image": vision_image, "caption_image": caption_image,
            "caption_image_2": caption_image_2, "base_image": base_image,
            "caption_select": caption_select, "caption_select_2": caption_select_2,
            "positive": positive, "negative": negative,
            "vision_megapixels": vision_megapixels,
            "callback": callback, "vision_image_2": vision_image_2,
            "vision_mask": vision_mask, "vision_blend": vision_blend,
            "caption_display": caption_display,
        }
        return recorded["remixed"], recorded["captions"]

    monkeypatch.setattr(pipeline, "remix", fake_remix)

    widgets = dict(WIDGETS)
    widgets.update(overrides)
    result = VLMAnchoredRemix().refine(model=recorded["model"], clip=recorded["clip"],
                                       vae=recorded["vae"], **widgets)
    return recorded, result


def _drive_real(monkeypatch, **overrides):
    """refine() over the REAL pipeline with the conditioning stage recorded: the caption
    source chain itself is conditioning.py's own test file."""
    recorded = {"model": FakeModel(), "clip": object(), "vae": FakeVAE(), "conditioning": []}

    def build_conditioning(clip, vision_image=None, caption_image=None, caption_image_2=None,
                           caption_select=conditioning.CAPTION_OFF,
                           caption_select_2=conditioning.CAPTION_OFF, positive="",
                           negative="", vision_megapixels=None, vision_image_2=None,
                           vision_mask=None, vision_blend=None):
        recorded["conditioning"].append({
            "clip": clip, "vision_image": vision_image, "caption_image": caption_image,
            "caption_image_2": caption_image_2, "caption_select": caption_select,
            "caption_select_2": caption_select_2, "positive": positive,
            "negative": negative, "vision_megapixels": vision_megapixels,
            "vision_image_2": vision_image_2, "vision_mask": vision_mask,
            "vision_blend": vision_blend,
        })
        return "positive", "negative", f"caption-{len(recorded['conditioning'])}"

    monkeypatch.setattr(pipeline.conditioning, "build_conditioning", build_conditioning)

    widgets = dict(WIDGETS)
    widgets.update(overrides)
    result = VLMAnchoredRemix().refine(model=recorded["model"], clip=recorded["clip"],
                                       vae=recorded["vae"], **widgets)
    return recorded, result


# --- the option surface ------------------------------------------------------------------

def test_the_sockets_and_widgets_are_the_ones_a_saved_workflow_holds(node_stubs):
    # Dict order IS the order the node draws: the three model sockets, then core KSampler's
    # own widget order, then this node's own options. vision_mask sits directly under the
    # image it applies to.
    spec = VLMAnchoredRemix.INPUT_TYPES()

    assert list(spec["required"]) == [
        "model", "clip", "vae", "seed", "steps", "cfg", "sampler_name", "scheduler",
        "denoise", "caption", "caption_2", "vision_blend", "vision_megapixels", "max_width",
        "max_height",
    ]
    assert list(spec["optional"]) == ["positive", "negative", "vision_image", "vision_mask",
                                      "vision_image_2", "caption_image", "caption_image_2",
                                      "base_image"]
    assert [spec["optional"][name][0] for name in spec["optional"]] == [
        "STRING", "STRING", "IMAGE", "MASK", "IMAGE", "IMAGE", "IMAGE", "IMAGE"]


def test_the_node_id_is_a_hidden_input_and_no_socket(node_stubs):
    # UNIQUE_ID is what the caption display writes under, and a hidden input creates no
    # socket and no widget, so it can never enter widgets_values.
    spec = VLMAnchoredRemix.INPUT_TYPES()

    assert spec["hidden"] == {"unique_id": "UNIQUE_ID"}
    assert "unique_id" not in spec["required"] and "unique_id" not in spec["optional"]


def test_refine_takes_every_input_by_name_in_the_order_the_node_declares_them(node_stubs):
    # ComfyUI calls FUNCTION with the input names as keywords, so a rename on either side is
    # a TypeError at execution time, which this catches at test time instead. HIDDEN inputs
    # arrive the same way (execution.py:218 puts them in input_data_all by name), so
    # unique_id belongs in the expected list beside the required and optional ones. The ORDER
    # is pinned too: the signature is the only other place the socket order is written down,
    # and a reader comparing the two must never have to reconcile them.
    import inspect

    spec = VLMAnchoredRemix.INPUT_TYPES()
    parameters = list(inspect.signature(VLMAnchoredRemix.refine).parameters)

    assert parameters == ["self", *spec["required"], *spec["optional"], *spec["hidden"]]


def test_the_blend_widget_offers_the_conditioning_modes_and_defaults_to_mix(node_stubs):
    # As with caption, the options come from the module that branches on them, so the widget
    # cannot offer a mode the blend rejects.
    options, config = VLMAnchoredRemix.INPUT_TYPES()["required"]["vision_blend"]

    assert options == conditioning.VISION_BLENDS
    assert options is not conditioning.VISION_BLENDS
    assert config["default"] == conditioning.VISION_BLEND_MIX


def test_every_input_carries_a_tooltip(node_stubs):
    spec = VLMAnchoredRemix.INPUT_TYPES()

    for section in ("required", "optional"):
        for name, (_socket, options) in spec[section].items():
            assert options.get("tooltip"), f"{name} has no tooltip"


@pytest.mark.parametrize("widget", ["caption", "caption_2"])
def test_each_caption_widget_offers_the_conditioning_selects_and_defaults_to_off(node_stubs,
                                                                                 widget):
    # The options come from the module that branches on them, so neither widget can offer a
    # string the conditioning stage rejects.
    options, config = VLMAnchoredRemix.INPUT_TYPES()["required"][widget]

    assert options == conditioning.CAPTION_SELECTS
    assert options is not conditioning.CAPTION_SELECTS
    assert config["default"] == conditioning.CAPTION_OFF


def test_the_text_inputs_are_wire_only_and_the_seed_carries_control_after_generate(node_stubs):
    # forceInput with no widget is what keeps a stretched node from growing a text box: the
    # only thing that grows is the caption display.
    spec = VLMAnchoredRemix.INPUT_TYPES()

    for name in ("positive", "negative"):
        config = spec["optional"][name][1]
        assert config["forceInput"] is True
        assert "multiline" not in config
    assert spec["required"]["seed"][1]["control_after_generate"] is True


@pytest.mark.parametrize("name", ["max_width", "max_height"])
def test_the_size_box_widgets_span_the_full_resolution_range_on_the_grid(node_stubs, name):
    _socket, config = VLMAnchoredRemix.INPUT_TYPES()["required"][name]

    assert config["default"] == 1536
    assert config["min"] == 256
    assert config["max"] == node.MAX_RESOLUTION == 16384
    assert config["step"] == 32


def test_the_widget_defaults_come_from_the_lists_the_node_offers(node_stubs):
    required = VLMAnchoredRemix.INPUT_TYPES()["required"]

    assert required["sampler_name"][1]["default"] in required["sampler_name"][0]
    assert required["scheduler"][1]["default"] in required["scheduler"][0]
    # Without a base image the intake demands denoise 1.0, so any other default would make a
    # freshly-dropped node an error until the user changes it.
    assert required["denoise"][1]["default"] == 1.0


def test_the_node_returns_an_image_and_its_caption_from_the_remix_category():
    assert VLMAnchoredRemix.RETURN_TYPES == ("IMAGE", "STRING")
    assert VLMAnchoredRemix.RETURN_NAMES == ("image", "caption")
    assert VLMAnchoredRemix.FUNCTION == "refine"
    assert VLMAnchoredRemix.CATEGORY == "image/remix"


# --- VALIDATE_INPUTS ---------------------------------------------------------------------

def test_a_valid_box_validates():
    assert VLMAnchoredRemix.VALIDATE_INPUTS(max_width=1536, max_height=768) is True


def test_an_unnamed_widget_is_left_to_comfys_own_validation():
    # Naming a widget in VALIDATE_INPUTS turns ComfyUI's range check OFF for it, so the two
    # named here are the two re-checked below and nothing else is claimed.
    assert VLMAnchoredRemix.VALIDATE_INPUTS() is True


@pytest.mark.parametrize("name", ["max_width", "max_height"])
def test_a_box_axis_off_the_grid_is_rejected_by_name(name):
    # The widget step is UI-only: an API-submitted workflow can send any INT.
    message = VLMAnchoredRemix.VALIDATE_INPUTS(**{name: 1000})

    assert isinstance(message, str)
    assert name in message and "multiple of 32" in message and "1000" in message


@pytest.mark.parametrize("value", [128, 32768])
@pytest.mark.parametrize("name", ["max_width", "max_height"])
def test_a_box_axis_outside_the_range_is_rejected_by_name(name, value):
    message = VLMAnchoredRemix.VALIDATE_INPUTS(**{name: value})

    assert isinstance(message, str)
    assert name in message and "256" in message and "16384" in message


# --- the intake --------------------------------------------------------------------------

def test_no_image_connected_at_all_is_rejected_naming_every_socket(node_stubs, monkeypatch):
    with pytest.raises(ValueError) as error:
        _drive(monkeypatch)

    message = str(error.value)
    assert "vision_image" in message and "base_image" in message
    assert "caption_image" in message and "caption_image_2" in message


def test_a_partial_denoise_without_a_base_is_rejected_naming_both_inputs(node_stubs, monkeypatch):
    # Nothing to preserve: below 1.0 the run starts from the base's latent, and there is none.
    with pytest.raises(ValueError) as error:
        _drive(monkeypatch, vision_image=_canvas(), denoise=0.5)

    message = str(error.value)
    assert "denoise" in message and "0.5" in message and "base_image" in message


def test_a_caption_image_with_captions_off_is_legal_and_simply_unread(node_stubs, monkeypatch):
    # The wire is ignored rather than rejected: caption 'off' means no VLM call, whatever is
    # connected to caption_image.
    recorded, _ = _drive_real(monkeypatch, vision_image=_canvas(), caption_image=_canvas(1.0),
                              caption="off")
    call = recorded["conditioning"][0]

    assert call["caption_select"] == "off"
    assert call["caption_image"] is not None


@pytest.mark.parametrize("widgets", [
    {"caption": "full scene"},
    {"caption_2": "objects"},
    {"caption": "full scene", "caption_2": "objects"},
])
def test_a_run_with_no_conditioning_source_is_rejected_naming_all_three_fixes(
        node_stubs, monkeypatch, widgets):
    # base_image alone with either caption mode picked conditions nothing: each caption
    # reads its own image socket and nothing else.
    with pytest.raises(ValueError) as error:
        _drive(monkeypatch, base_image=_canvas(), positive="   ", **widgets)

    message = str(error.value)
    assert "vision_image" in message and "caption_image" in message
    assert "caption_image_2" in message and "positive" in message


@pytest.mark.parametrize("sockets", [
    {"caption_image": _canvas(), "caption": "full scene"},
    {"caption_image_2": _canvas(), "caption_2": "objects"},
])
def test_either_active_caption_pair_alone_conditions_the_run(node_stubs, monkeypatch, sockets):
    # A pair is active when its select is on AND its own image is connected, and one active
    # pair is enough on its own.
    recorded, _ = _drive(monkeypatch, **sockets)

    assert recorded["remix"] is not None


@pytest.mark.parametrize("sockets", [
    {"caption_image_2": _canvas()},                          # the wire without the select
    {"caption_image": _canvas(), "caption_2": "objects"},     # the select without the wire
])
def test_an_incomplete_second_caption_pair_conditions_nothing(node_stubs, monkeypatch, sockets):
    # Neither half alone turns the second pair on, so the run still has nothing conditioning
    # it and is rejected rather than rendered blind.
    with pytest.raises(ValueError, match="nothing conditions the run"):
        _drive(monkeypatch, **sockets)


def test_a_second_vision_image_without_the_first_is_rejected_naming_both_sockets(node_stubs, monkeypatch):
    # vision_image sets the grid the second image is resampled onto, so there is no blend
    # without it.
    with pytest.raises(ValueError) as error:
        _drive(monkeypatch, base_image=_canvas(), positive="a fox", vision_image_2=_canvas(1.0))

    message = str(error.value)
    assert "vision_image_2" in message and "vision_image is not" in message


@pytest.mark.parametrize("sockets", [
    {"vision_image": _canvas()},
    {"base_image": _canvas(), "vision_image": _canvas(1.0)},
    {"caption_image": _canvas(), "caption": "full scene"},
    {"vision_image": _canvas(), "vision_image_2": _canvas(1.0)},
    {"base_image": _canvas(), "positive": "a fox"},
])
def test_the_intake_runs_before_anything_is_built(node_stubs, monkeypatch, sockets):
    # Every rejection above must land before the first encode. The legal combinations here
    # are what proves the guard is a filter and not a wall.
    recorded, _ = _drive(monkeypatch, **sockets)

    assert recorded["remix"] is not None


def test_a_base_at_denoise_one_is_legal_and_reaches_the_pipeline(node_stubs, monkeypatch):
    # At denoise 1.0 the base pixels contribute nothing, and the base is still the ratio
    # source, so it must not be rejected.
    base = _canvas(0.25)
    recorded, _ = _drive(monkeypatch, base_image=base, vision_image=_canvas(0.5), denoise=1.0)

    assert recorded["remix"]["base_image"] is base


def test_a_caption_mode_with_no_caption_image_reaches_the_stage_with_no_picture(node_stubs, monkeypatch):
    # The caption comes from the wire alone: with vision_image driving the run and nothing on
    # caption_image, the conditioning stage is handed the mode and no picture to read. That
    # it then makes no generate call is conditioning.py's own test.
    recorded, _ = _drive_real(monkeypatch, vision_image=_canvas(), caption="full scene",
                              positive="")
    call = recorded["conditioning"][0]

    assert call["caption_select"] == "full scene"
    assert call["caption_image"] is None


def test_a_second_caption_only_run_renders_at_the_second_caption_images_ratio(node_stubs,
                                                                              monkeypatch):
    # Only caption_image_2 connected, with caption_2 picked. Last in the ratio priority still
    # means the canvas takes that picture's ratio: a 256x64 source fills the box's width.
    recorded, result = _drive_real(monkeypatch, caption_image_2=_canvas(height=64, width=256),
                                   caption_2="objects")
    call = recorded["conditioning"][0]

    assert call["caption_select_2"] == "objects"
    assert call["caption_image"] is None
    assert int(call["caption_image_2"].shape[0]) == 1
    assert result[0].shape == (1, 64, 256, 3)
    assert result[1] == "caption-1"


def test_a_socket_off_the_drivers_picture_count_is_rejected_before_any_sampling(node_stubs, monkeypatch):
    # The batch contract is enforced once, inside pipeline.remix where the rows are sliced.
    # What is pinned here is that a node run still dies on it, naming the socket.
    with pytest.raises(ValueError) as error:
        _drive_real(monkeypatch, base_image=_canvas(batch=3), vision_image=_canvas(batch=2))

    message = str(error.value)
    assert "vision_image" in message and "2 pictures" in message and "3 pictures" in message
    assert node_stubs["sample_calls"] == []


# --- the wiring --------------------------------------------------------------------------

def test_the_result_is_the_pipelines_image_beside_its_joined_captions(node_stubs, monkeypatch):
    recorded, result = _drive(monkeypatch, vision_image=_canvas(),
                              captions=["a fox, centre", "a wall of tools"])

    assert isinstance(result, tuple) and len(result) == 2
    assert result[0] is recorded["remixed"]
    assert result[1] == "a fox, centre\n\na wall of tools"


@pytest.mark.parametrize("captions,expected", [
    ([""], ""),
    (["", ""], ""),
    (["a fox, centre", ""], "a fox, centre"),
    (["", "a wall of tools"], "a wall of tools"),
    # One picture's two captions are one entry, already joined first-on-top by the
    # conditioning stage, so the paragraph break stays BETWEEN pictures.
    (["a fox, centre\na wall of tools"], "a fox, centre\na wall of tools"),
    (["a fox, centre\na wall of tools", "a cart, right"],
     "a fox, centre\na wall of tools\n\na cart, right"),
])
def test_the_caption_output_skips_the_pictures_that_wrote_none(node_stubs, monkeypatch,
                                                               captions, expected):
    # A blank entry is a picture with no caption, not an empty paragraph in the output.
    _recorded, result = _drive(monkeypatch, vision_image=_canvas(), captions=captions)

    assert result[1] == expected


def test_the_sampling_objects_are_built_from_their_widgets(node_stubs, monkeypatch):
    recorded, _ = _drive(monkeypatch, vision_image=_canvas(), sampler_name="dpmpp_2m",
                         scheduler="simple", steps=6, denoise=1.0, seed=99)
    call = recorded["remix"]

    assert node_stubs["sampler_object_calls"] == ["dpmpp_2m"]
    assert call["sampler"].name == "dpmpp_2m"
    # build_sigmas is BasicScheduler: the stub schedules 0..steps and the tail slice keeps
    # steps+1 of them.
    assert node_stubs["calculate_sigmas_calls"][0][1:] == ("simple", 6)
    assert list(call["sigmas"]) == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert isinstance(call["noise"], pipeline.Noise_RandomNoise)
    assert call["noise"].seed == 99


def test_the_vision_budget_widget_reaches_the_pipeline(node_stubs, monkeypatch):
    recorded, _ = _drive(monkeypatch, vision_image=_canvas(), vision_megapixels=2.0)

    assert recorded["remix"]["vision_megapixels"] == 2.0


def test_the_untouched_vision_budget_widget_is_the_settled_budget(node_stubs):
    # A rounded 0.79 lands on 790000 px, which snaps to a different cell grid than
    # VISION_BUDGET on about one source ratio in seven, so a default run would not be the
    # shipped encode. That the constant routes back exactly is conditioning.py's own test.
    default = VLMAnchoredRemix.INPUT_TYPES()["required"]["vision_megapixels"][1]["default"]

    assert default == conditioning.VISION_BUDGET_MEGAPIXELS


def test_the_models_and_the_size_box_pass_through_unchanged(node_stubs, monkeypatch):
    recorded, _ = _drive(monkeypatch, vision_image=_canvas(), max_width=1024, max_height=512,
                         cfg=7.0)
    call = recorded["remix"]

    assert call["model"] is recorded["model"] and call["clip"] is recorded["clip"]
    assert call["vae"] is recorded["vae"]
    assert (call["max_width"], call["max_height"], call["cfg"]) == (1024, 512, 7.0)


def test_the_text_inputs_reach_the_conditioning_parameters(node_stubs, monkeypatch):
    # The caption widget's name and the pipeline's parameter name differ, so this is the one
    # place the mapping is readable.
    recorded, _ = _drive(monkeypatch, vision_image=_canvas(), caption="style only",
                         caption_2="characters", positive="sharp fine detail",
                         negative="watermark")
    call = recorded["remix"]

    assert call["caption_select"] == "style only"
    assert call["caption_select_2"] == "characters"
    assert call["positive"] == "sharp fine detail"
    assert call["negative"] == "watermark"


def test_an_unconnected_text_socket_reaches_the_pipeline_as_an_empty_string(node_stubs,
                                                                            monkeypatch):
    # An unwired socket sends no keyword at all, which is why refine defaults both to "".
    # The fixture leaves them out, so this is the shape every other wiring test runs in.
    recorded, _ = _drive(monkeypatch, vision_image=_canvas())
    call = recorded["remix"]

    assert call["positive"] == ""
    assert call["negative"] == ""


def test_the_image_sockets_reach_the_pipeline_untouched(node_stubs, monkeypatch):
    vision, caption_source, base = _canvas(0.1), _canvas(0.2), _canvas(0.3)
    second, mask = _canvas(0.4), torch.zeros(1, SRC_H, SRC_W)
    caption_source_2 = _canvas(0.5)
    recorded, _ = _drive(monkeypatch, vision_image=vision, caption_image=caption_source,
                         caption_image_2=caption_source_2, base_image=base, caption="objects",
                         caption_2="background", vision_image_2=second, vision_mask=mask)
    call = recorded["remix"]

    assert call["vision_image"] is vision
    assert call["caption_image"] is caption_source
    assert call["caption_image_2"] is caption_source_2
    assert call["base_image"] is base
    assert call["vision_image_2"] is second
    assert call["vision_mask"] is mask


def test_the_blend_widget_reaches_the_pipeline(node_stubs, monkeypatch):
    recorded, _ = _drive(monkeypatch, vision_image=_canvas(), vision_image_2=_canvas(1.0),
                         vision_blend="top bottom")

    assert recorded["remix"]["vision_blend"] == "top bottom"


# --- the on-node caption display -----------------------------------------------------------

@pytest.fixture
def prompt_server(monkeypatch):
    """A recording stand-in for ComfyUI's PromptServer, installed as the `server` module.

    Installed rather than merely faked, exactly as comfy itself is stubbed: the real
    server.py pulls in aiohttp and a whole web app. Returns the list of (text, node_id) sent.
    """
    sent = []

    class RecordingPromptServer:
        def send_progress_text(self, text, node_id, sid=None):
            sent.append((text, node_id))

    module = types.ModuleType("server")
    module.PromptServer = RecordingPromptServer
    RecordingPromptServer.instance = RecordingPromptServer()
    monkeypatch.setitem(sys.modules, "server", module)
    return sent


def test_the_caption_display_writes_the_caption_under_its_own_node(prompt_server):
    display = node.make_caption_display("42")

    display("a fox, centre")

    assert prompt_server == [("a fox, centre", "42")]


def test_a_run_with_no_node_id_builds_no_caption_display():
    # A direct caller and every tests-AB harness run without one, and there is nothing to
    # write under.
    assert node.make_caption_display(None) is None


def test_no_server_module_leaves_the_display_silent(monkeypatch):
    # None in sys.modules is what makes `import server` raise ImportError, which is the state
    # of any run outside a live ComfyUI, this suite included.
    monkeypatch.setitem(sys.modules, "server", None)

    assert node.make_caption_display("42")("a fox, centre") is None


def test_a_server_with_no_instance_leaves_the_display_silent(monkeypatch):
    # Core sets PromptServer.instance inside __init__, so on a headless run the attribute is
    # ABSENT rather than None.
    module = types.ModuleType("server")

    class PromptServer:
        def send_progress_text(self, text, node_id, sid=None):
            raise AssertionError("no server instance exists, so nothing may be sent")

    module.PromptServer = PromptServer
    monkeypatch.setitem(sys.modules, "server", module)

    assert node.make_caption_display("42")("a fox, centre") is None
    PromptServer.instance = None
    assert node.make_caption_display("42")("a fox, centre") is None


def test_a_failing_send_degrades_to_silence(monkeypatch):
    # The line is decoration, so a display failure must never end a render that has already
    # paid for its caption.
    module = types.ModuleType("server")

    class PromptServer:
        def send_progress_text(self, text, node_id, sid=None):
            raise RuntimeError("the websocket is gone")

    module.PromptServer = PromptServer
    PromptServer.instance = PromptServer()
    monkeypatch.setitem(sys.modules, "server", module)

    assert node.make_caption_display("42")("a fox, centre") is None


def test_the_caption_display_reaches_the_pipeline_carrying_the_nodes_id(node_stubs, monkeypatch,
                                                                        prompt_server):
    # The node builds it and the pipeline is only handed it, the same ownership the progress
    # bar has.
    recorded, _ = _drive(monkeypatch, vision_image=_canvas(), unique_id="7")

    recorded["remix"]["caption_display"]("a wall of tools")

    assert prompt_server == [("a wall of tools", "7")]


def test_a_run_without_a_node_id_hands_the_pipeline_no_display(node_stubs, monkeypatch):
    recorded, _ = _drive(monkeypatch, vision_image=_canvas())

    assert recorded["remix"]["caption_display"] is None


# --- the single progress bar -------------------------------------------------------------

def test_one_bar_spans_the_whole_batched_run(node_stubs, monkeypatch):
    # ONE bar per node execution, sized for every step of every picture. pipeline.remix
    # hands the same callback to each picture, so `step` restarting at 0 must not refill it.
    recorded, _ = _drive(monkeypatch, base_image=_canvas(batch=2), vision_image=_canvas(),
                         steps=4)
    callback = recorded["remix"]["callback"]
    x0 = torch.zeros(1, 16, 24, 32)

    for _picture in range(2):
        for step in range(4):
            callback(step, x0, x0, 4)

    assert len(node_stubs["progress_bars"]) == 1
    bar = node_stubs["progress_bars"][0]
    assert bar.total == 8
    assert [value for value, _total, _preview in bar.updates] == [1, 2, 3, 4, 5, 6, 7, 8]
    assert {total for _value, total, _preview in bar.updates} == {8}


def test_the_bar_never_runs_past_its_total(node_stubs, monkeypatch):
    # A sampler that emits more callbacks than the schedule has steps would otherwise push
    # the bar past 100%.
    recorded, _ = _drive(monkeypatch, vision_image=_canvas(), steps=2)
    callback = recorded["remix"]["callback"]
    x0 = torch.zeros(1, 16, 24, 32)

    for step in range(5):
        callback(step, x0, x0, 2)

    assert [value for value, _total, _preview in node_stubs["progress_bars"][0].updates] == [1, 2, 2, 2, 2]


def test_without_a_previewer_the_bar_advances_carrying_no_preview(node_stubs, monkeypatch):
    recorded, _ = _drive(monkeypatch, vision_image=_canvas(), steps=2)
    x0 = torch.zeros(1, 16, 24, 32)

    recorded["remix"]["callback"](0, x0, x0, 2)

    assert node_stubs["progress_bars"][0].updates == [(1, 2, None)]


def test_a_nested_x0_is_previewed_one_stream_at_a_time(node_stubs, monkeypatch):
    # Core wraps a nested-latent callback and hands x0 back as a NestedTensor, which no
    # previewer decodes. Without the guard every such preview would raise mid-sample.
    previewer = FakePreviewer()
    node_stubs["previewer"] = previewer
    recorded, _ = _drive(monkeypatch, vision_image=_canvas(), steps=2)
    stream = torch.zeros(1, 16, 24, 32)

    recorded["remix"]["callback"](0, FakeNested(stream), stream, 2)

    assert previewer.calls == [("JPEG", stream)]
    assert node_stubs["progress_bars"][0].updates == [(1, 2, b"preview")]


def test_the_pipeline_is_never_left_to_build_its_own_callback(node_stubs, monkeypatch):
    # latent_preview.prepare_callback is poisoned by the fixture: reaching the sampler with
    # a real callback in hand is what proves the node built it.
    _drive_real(monkeypatch, vision_image=_canvas(), steps=2)

    assert len(node_stubs["sample_calls"]) == 1
    assert callable(node_stubs["sample_calls"][0]["callback"])
    assert len(node_stubs["progress_bars"]) == 1


# --- registration ------------------------------------------------------------------------

def test_loads_via_the_comfyui_directory_mechanism():
    # Replicates the 0.3.45 loader (nodes.py:2119-2124): spec from the package's
    # __init__.py, registered in sys.modules BEFORE exec_module so relative imports
    # resolve via the spec's submodule_search_locations.
    module_name = "ComfyUI-VLMAnchoredRemix_x_test"
    spec = importlib.util.spec_from_file_location(module_name, REPO_ROOT / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)

        node_class = module.NODE_CLASS_MAPPINGS["VLMAnchoredRemix"]
        assert isinstance(node_class, type)
        assert {"VLMAnchoredRemix": node_class} == module.NODE_CLASS_MAPPINGS
        assert module.NODE_DISPLAY_NAME_MAPPINGS.keys() == module.NODE_CLASS_MAPPINGS.keys()
        assert module.NODE_DISPLAY_NAME_MAPPINGS["VLMAnchoredRemix"] == "VLM-Anchored Remix"
        assert "NODE_CLASS_MAPPINGS" in module.__all__
        assert "NODE_DISPLAY_NAME_MAPPINGS" in module.__all__
    finally:
        del sys.modules[module_name]


# --- module scope ------------------------------------------------------------------------

def test_node_module_never_imports_comfy_or_the_server():
    # The node package is imported at ComfyUI startup, long before any model is loaded, and
    # the pure suite runs against stubs. `server` is the third one to stay out: it pulls in
    # aiohttp and a whole web app, and the caption display is the only code that wants it.
    # Subprocess pins all three independent of test order.
    code = (
        "import sys\n"
        "import vlm_anchored_remix.node\n"
        "assert 'comfy' not in sys.modules, 'node.py imported comfy at module scope'\n"
        "assert 'latent_preview' not in sys.modules, 'node.py imported latent_preview at module scope'\n"
        "assert 'server' not in sys.modules, 'node.py imported server at module scope'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
