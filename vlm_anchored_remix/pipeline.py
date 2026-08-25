"""The sampling pipeline: image sockets in, one decoded IMAGE and its captions out.

    init      the latent the run starts from — the resized base, or a mid-gray canvas
    sample    ONE plain guider.sample over the whole canvas, no tiles
    decode    that latent back to a [B,H,W,C] IMAGE

`remix` runs size -> conditioning -> init -> sample -> decode for ONE picture and loops a
batch. `Noise_RandomNoise` / `build_sigmas` / `build_guider` mirror the core custom-sampling
nodes, so an in-node run and the equivalent hand-wired graph sample identically.

Module scope is torch-only. comfy is imported lazily inside functions, pinned by a
subprocess test.
"""
import torch

from . import conditioning, sizing

# --- in-process builders ---------------------------------------------------------------

class Noise_RandomNoise:
    # comfy_extras/nodes_custom_sampler.py Noise_RandomNoise: the object behind the NOISE
    # type, reproduced here because the node takes a seed widget rather than a NOISE input.
    def __init__(self, seed):
        self.seed = seed

    def generate_noise(self, input_latent):
        import comfy.sample

        latent_image = input_latent["samples"]
        batch_inds = input_latent.get("batch_index", None)
        return comfy.sample.prepare_noise(latent_image, self.seed, batch_inds)


def build_sigmas(model, scheduler, steps, denoise):
    # comfy_extras/nodes_custom_sampler.py BasicScheduler.execute: schedule `total_steps`
    # then keep only the last steps+1 sigmas, which is what makes `denoise` a partial-noise
    # start point rather than a step count. denoise <= 0.0 yields an EMPTY tensor.
    import comfy.samplers

    total_steps = steps
    if denoise < 1.0:
        if denoise <= 0.0:
            return torch.FloatTensor([])
        total_steps = int(steps / denoise)

    sigmas = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), scheduler, total_steps).cpu()
    return sigmas[-(steps + 1):]


def build_guider(model, positive, negative, cfg):
    # comfy_extras/nodes_custom_sampler.py CFGGuider.execute, and core's CFGGuider
    # specifically: its conds convention is what a hand-wired graph would produce.
    import comfy.samplers

    guider = comfy.samplers.CFGGuider(model)
    guider.set_conds(positive, negative)
    guider.set_cfg(cfg)
    return guider


# --- the stages ------------------------------------------------------------------------

def _lanczos_resize(image, width, height):
    # nodes.py ImageScaleBy's body with the method pinned to lanczos: NHWC -> NCHW -> NHWC.
    import comfy.utils

    samples = image.movedim(-1, 1)
    resized = comfy.utils.common_upscale(samples, width, height, "lanczos", "disabled")
    return resized.movedim(1, -1)


def init_latent(vae, base_image, width, height):
    """The latent the run starts from, for ONE picture: the base brought onto the solved
    size, or a mid-gray canvas when no base is connected."""
    if base_image is None:
        # Only the SHAPE of this encode survives — intake requires denoise 1.0 without a
        # base — and mid-gray is in gamut for every VAE family.
        pixels = torch.full((1, height, width, 3), 0.5)
    else:
        pixels = base_image[..., :3]
        # comfy.utils.common_upscale's lanczos branch round-trips through PIL on uint8, so
        # a same-size resize is a quantization loss rather than an identity.
        if int(pixels.shape[2]) != width or int(pixels.shape[1]) != height:
            pixels = _lanczos_resize(pixels, width, height)
    return vae.encode(pixels)


def sample_latent(guider, sampler, sigmas, latent, noise, callback=None, batch_size=1, batch_index=0):
    """The full schedule through one `guider.sample`, for ONE picture.

    `callback` comes from the caller and is used as given: node.py owns the run's single
    ProgressBar, so latent_preview.prepare_callback is never called here."""
    import comfy.model_management
    import comfy.utils

    # The dummy mirrors the encoded latent's layout, so a video-family VAE's 5-D
    # [1,C,1,h,w] latent gets 5-D noise instead of a broadcast into a fake temporal axis.
    # It is drawn at the FULL input batch with row batch_index taken from the draw:
    # prepare_noise makes ONE randn over the whole size, so a per-picture [1,...] draw
    # would hand every picture of a batch the same noise.
    draw_batch = batch_size if batch_size > 1 else int(latent.shape[0])
    dummy = torch.zeros((draw_batch, *latent.shape[1:]), dtype=latent.dtype)
    noise_tensor = noise.generate_noise({"samples": dummy})
    if batch_size > 1:
        noise_tensor = noise_tensor[batch_index:batch_index + 1]

    disable_pbar = not comfy.utils.PROGRESS_BAR_ENABLED
    samples = guider.sample(noise_tensor, latent, sampler, sigmas, callback=callback, disable_pbar=disable_pbar, seed=noise.seed)
    return samples.to(comfy.model_management.intermediate_device())


def decode_image(vae, samples):
    """The sampled latent back to a [B,H,W,C] IMAGE in [0,1]."""
    decoded = vae.decode(samples)
    # A video-family VAE decodes to [B,T,H,W,C]; fold T into the batch as core's VAEDecode
    # does. T is 1 by construction here, so this is a pure view.
    if decoded.ndim == 5:
        decoded = decoded.reshape(-1, decoded.shape[-3], decoded.shape[-2], decoded.shape[-1])
    return torch.clamp(decoded, min=0.0, max=1.0)


# --- the run ---------------------------------------------------------------------------

def _picture_row(image, index):
    # Broadcast-or-match: a batch-1 socket feeds every picture, any other socket supplies
    # its own row. Every downstream stage takes exactly one picture per socket.
    if image is None:
        return None
    return image[:1] if int(image.shape[0]) == 1 else image[index:index + 1]


def remix(model, clip, vae, sampler, sigmas, noise, cfg, max_width, max_height,
          vision_image=None, caption_image=None, caption_image_2=None, base_image=None,
          caption_select=conditioning.CAPTION_OFF, caption_select_2=conditioning.CAPTION_OFF,
          positive="", negative="", vision_megapixels=None, callback=None, vision_image_2=None,
          vision_mask=None, vision_blend=None, caption_display=None):
    """The whole run: solve the size once, then condition, init, sample and decode ONE
    picture at a time, concatenated back into a single IMAGE.

    Returns (image, captions), captions holding one entry per picture, each entry whatever
    caption texts that picture wrote joined by a newline. The first connected socket in the
    base / vision / caption / second caption priority drives both the ratio and the batch
    count. `caption_display` comes from the caller and is used as given: node.py owns the
    ComfyUI server call, so nothing here imports it."""
    # --- inputs
    driver = sizing.pick_ratio_source(base_image, vision_image, caption_image, caption_image_2)
    if driver is None:
        raise ValueError(
            "VLM-Anchored Remix: no image is connected. Connect base_image, vision_image, "
            "caption_image or caption_image_2.")
    width, height = sizing.solve_size(int(driver.shape[2]), int(driver.shape[1]),
                                      int(max_width), int(max_height))
    batch = int(driver.shape[0])
    # Rank-normalized before the row count is read: a [H,W] MASK would otherwise report its
    # height as a picture count.
    mask_rows = None if vision_mask is None else conditioning.normalize_mask(vision_mask)
    # Rejected here rather than at the slice: an out-of-range row slice returns a ZERO-row
    # tensor instead of raising, which survives every `is None` guard downstream and only
    # dies inside core's image tokenizer on a variable the user cannot place.
    for name, image in (("base_image", base_image), ("vision_image", vision_image),
                        ("caption_image", caption_image),
                        ("caption_image_2", caption_image_2),
                        ("vision_image_2", vision_image_2), ("vision_mask", mask_rows)):
        if image is None:
            continue
        rows = int(image.shape[0])
        if rows not in (1, batch):
            raise ValueError(
                f"VLM-Anchored Remix: {name} carries {rows} pictures, but the run is "
                f"{batch} pictures long. Every connected image socket must carry either "
                "1 picture, broadcast to every picture, or the same count as the ratio "
                "source.")
    pictures = []
    captions = []

    # --- process
    for index in range(batch):
        base_row = _picture_row(base_image, index)
        positive_cond, negative_cond, caption_text = conditioning.build_conditioning(
            clip,
            vision_image=_picture_row(vision_image, index),
            caption_image=_picture_row(caption_image, index),
            caption_image_2=_picture_row(caption_image_2, index),
            caption_select=caption_select, caption_select_2=caption_select_2,
            positive=positive, negative=negative, vision_megapixels=vision_megapixels,
            vision_image_2=_picture_row(vision_image_2, index),
            vision_mask=_picture_row(mask_rows, index), vision_blend=vision_blend)
        captions.append(caption_text)
        # Shown BEFORE the sampling below, which is the whole point: the caption is what the
        # picture is being drawn from, and the user reads it while the render runs.
        if caption_display is not None and caption_text:
            caption_display(caption_text)
        guider = build_guider(model, positive_cond, negative_cond, cfg)
        latent = init_latent(vae, base_row, width, height)
        samples = sample_latent(guider, sampler, sigmas, latent, noise, callback=callback,
                                batch_size=batch, batch_index=index)
        pictures.append(decode_image(vae, samples))

    # --- output
    return torch.cat(pictures, dim=0), captions
