"""The V1 node: the option surface, the fail-fast intake and the run's single progress bar.

    INPUT_TYPES       the sockets and widgets, one tooltip each
    VALIDATE_INPUTS   the widget ranges and the /32 grid, re-checked for API submissions
    refine            intake, then the sampling objects, then pipeline.remix

Module scope is comfy-free. comfy.samplers is imported inside INPUT_TYPES and refine,
comfy.utils and latent_preview inside the progress builder, and server inside the caption
display, pinned by a subprocess test.
"""

# Mirrors core nodes.MAX_RESOLUTION (importing it would pull comfy in at module scope).
MAX_RESOLUTION = 16384

# Smallest box either axis may cap, restated in VALIDATE_INPUTS because naming a widget
# there turns ComfyUI's own range check off for it.
MIN_BOX_AXIS = 256


def _check_intake(caption, caption_2, denoise, positive, vision_image, caption_image,
                  caption_image_2, base_image, vision_image_2):
    """Reject every unusable combination of sockets and widgets, before any encode runs.

    Each message names the inputs that produced it. The batch contract ACROSS the image
    sockets is checked by pipeline.remix, the one place that slices their rows, and
    vision_blend against vision_mask by conditioning.build_conditioning, the one place that
    reads them.
    """
    from . import conditioning

    # Checked before the no-image rule: with only vision_image_2 connected, an image IS
    # connected, and this is the rule that names the actual fix.
    if vision_image_2 is not None and vision_image is None:
        raise ValueError(
            "VLM-Anchored Remix: vision_image_2 is connected but vision_image is not. Both "
            "are needed, and vision_image is the one whose grid the second image is "
            "resampled onto. Connect vision_image, or disconnect vision_image_2.")
    if (vision_image is None and caption_image is None and caption_image_2 is None
            and base_image is None):
        raise ValueError(
            "VLM-Anchored Remix: no image is connected. Connect vision_image, caption_image, "
            "caption_image_2 or base_image. This node remixes an image, it does not run "
            "text-to-image.")
    if base_image is None and denoise < 1.0:
        raise ValueError(
            f"VLM-Anchored Remix: denoise is {denoise} but no base_image is connected, so "
            "there are no pixels to preserve. Connect base_image, or set denoise to 1.0.")
    # Either pair alone conditions the run.
    captioning = (conditioning.caption_pair_active(caption, caption_image)
                  or conditioning.caption_pair_active(caption_2, caption_image_2))
    if vision_image is None and not captioning and not (positive or "").strip():
        raise ValueError(
            "VLM-Anchored Remix: nothing conditions the run. vision_image is not connected, "
            "no caption is being written and positive is empty. Connect vision_image, connect "
            "caption_image or caption_image_2 with its caption mode picked, or connect text "
            "to positive.")


def make_progress(model, steps, batch):
    """The run's ONE progress callback, previewing like core's own.

    latent_preview.prepare_callback at run scale: pipeline.remix hands this single callback
    to every picture of a batch, so the emitted count rather than the sampler's `step` is
    what advances the bar across the whole run instead of refilling it per picture.
    """
    import comfy.utils
    import latent_preview

    previewer = latent_preview.get_previewer(model.load_device, model.model.latent_format)
    total = steps * batch
    pbar = comfy.utils.ProgressBar(total)
    emitted = 0

    def callback(step, x0, x, total_steps):
        nonlocal emitted
        preview = None
        if previewer:
            # Core wraps a nested-latent callback and hands x0 back as a NestedTensor that
            # no previewer decodes. Core's own callback previews stream 0, a no-op for the
            # image latents this node samples.
            if x0.is_nested:
                x0 = x0.tensors[0]
            preview = previewer.decode_latent_to_preview_image("JPEG", x0)
        emitted = min(emitted + 1, total)
        pbar.update_absolute(emitted, total, preview)

    return callback


def make_caption_display(unique_id):
    """The node's live caption line, or None when the run carries no node id.

    Mirrors the sibling tile-refine package's progress ledger: `server` is the ComfyUI web
    server, so every no-op route here is a NORMAL run rather than an error. No server module
    means a test or a subprocess import, and no PromptServer instance means headless use
    (core sets `instance` inside __init__, so the attribute does not exist until a server is
    constructed). Function-scope import: this module's scope stays comfy-free.
    """
    if unique_id is None:
        return None

    def display(text):
        try:
            from server import PromptServer
        except ImportError:
            return
        instance = getattr(PromptServer, "instance", None)
        if instance is None:
            return
        try:
            instance.send_progress_text(text, unique_id)
        except Exception:
            # The line is decoration. A display failure must degrade to silence rather than
            # end a render that has already paid for its caption.
            return

    return display


class VLMAnchoredRemix:
    """Remix ONE whole canvas, anchored to its source images through a VL CLIP.

    The canvas runs through one vae.encode and one vae.decode with no tiling, so
    max_width / max_height are bounded by VRAM rather than by the model alone.
    """

    @classmethod
    def INPUT_TYPES(s):
        # Lazy imports: node.py's module scope stays comfy-free (pinned by a subprocess
        # test). The option strings come from the module that branches on them, so what the
        # widget offers and what the stage accepts cannot diverge, and the list is copied so
        # no caller can poison a shared object.
        import comfy.samplers

        from . import conditioning, sizing

        # Dict order IS socket and widget order. seed through denoise sit in core KSampler's
        # own widget order, so the sampling half reads where a ComfyUI user looks for it, and
        # this node's own options sit below it.
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "The diffusion model that denoises the canvas."}),
                "clip": ("CLIP", {"tooltip": "The workflow's CLIP must be a vision-language text encoder of the Krea 2 family, since it encodes the vision tokens and writes the caption."}),
                "vae": ("VAE", {"tooltip": "The VAE encodes base_image and decodes the result in one whole pass with no tiling."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True, "tooltip": "Seed for the noise, drawn once for the whole batch so that two pictures never share noise."}),
                "steps": ("INT", {"default": 28, "min": 1, "max": 10000, "tooltip": "Sampling steps. The schedule is built for steps/denoise steps and only the last steps+1 sigmas are used, as in BasicScheduler."}),
                "cfg": ("FLOAT", {"default": 3.5, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01, "tooltip": "Classifier-free guidance scale applied against the negative conditioning. Vision tokens condition far more densely than a text prompt, so lower cfg until flat oversaturated patches clear."}),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS, {"default": "euler", "tooltip": "The sampler used to denoise the canvas."}),
                "scheduler": (comfy.samplers.KSampler.SCHEDULERS, {"default": "sgm_uniform", "tooltip": "The sigma schedule used when sampling."}),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "How much of the schedule to run, where 1.0 starts from pure noise and anything lower keeps part of base_image."}),
                "caption": (list(conditioning.CAPTION_SELECTS), {"default": conditioning.CAPTION_OFF, "tooltip": "What the VL model writes about caption_image, encoded as text above the positive input. Nothing is written unless caption_image is connected."}),
                "caption_2": (list(conditioning.CAPTION_SELECTS), {"default": conditioning.CAPTION_OFF, "tooltip": "What the VL model writes about caption_image_2, landing below the first caption. Nothing is written unless caption_image_2 is connected."}),
                "vision_blend": (list(conditioning.VISION_BLENDS), {"default": conditioning.VISION_BLEND_MIX, "tooltip": "How vision_image and vision_image_2 are combined across the vision grid: mix averages them, top bottom and left right split the grid in half, and mask blends between them by vision_mask coverage. Every mode needs vision_image_2 connected."}),
                # round False: the default 0.786432 must survive serialization exactly, or a
                # saved workflow re-encodes on a different grid for 13.7% of source ratios.
                "vision_megapixels": ("FLOAT", {"default": conditioning.VISION_BUDGET_MEGAPIXELS, "min": 0.0, "max": 4.0, "step": 0.01, "round": False, "tooltip": "Pixel budget for the vision encode in megapixels, where 0 means the source's own size capped at 4 megapixels. The token count is that area divided by 1024, so the default gives about 780 rows."}),
                "max_width": ("INT", {"default": 1536, "min": MIN_BOX_AXIS, "max": MAX_RESOLUTION, "step": sizing.SIZE_MULTIPLE, "tooltip": "Hard cap on the canvas width, with the ratio of base_image, else vision_image, else caption_image, else caption_image_2 fitted inside the box and snapped down to a multiple of 32. One whole VAE pass covers the canvas, so VRAM is the practical ceiling rather than the 16384 this widget allows."}),
                "max_height": ("INT", {"default": 1536, "min": MIN_BOX_AXIS, "max": MAX_RESOLUTION, "step": sizing.SIZE_MULTIPLE, "tooltip": "Hard cap on the canvas height, with the source ratio fitted inside the box and snapped down to a multiple of 32."}),
            },
            "optional": {
                # forceInput draws the two text inputs as sockets with no widget, so
                # stretching the node stretches the caption display and nothing else.
                "positive": ("STRING", {"forceInput": True, "tooltip": "Optional text added to the positive conditioning, joined by a newline under whatever captions were written. Text brings back objects the vision encode never showed, so keep it short and about treatment rather than content."}),
                "negative": ("STRING", {"forceInput": True, "tooltip": "Optional text encoded as the negative conditioning, which cfg guides against."}),
                "vision_image": ("IMAGE", {"tooltip": "Optional image encoded whole through the CLIP's vision path as the positive conditioning, which carries its style, content and layout into the result."}),
                "vision_mask": ("MASK", {"tooltip": "Optional mask over vision_image, read as coverage of each vision grid cell. The mask blend takes the covered cells from vision_image and the rest from vision_image_2."}),
                "vision_image_2": ("IMAGE", {"tooltip": "Optional second image combined into the vision encode by vision_blend, resampled to vision_image's exact encode grid so that a source of another ratio is stretched rather than cropped."}),
                "caption_image": ("IMAGE", {"tooltip": "Optional image the first caption is written from, ignored while caption is off."}),
                "caption_image_2": ("IMAGE", {"tooltip": "Optional image the second caption is written from, ignored while caption_2 is off."}),
                "base_image": ("IMAGE", {"tooltip": "Optional starting pixels, resized once to the solved size and encoded as the latent the run starts from. Below denoise 1.0 it is what the run keeps, so it is then required."}),
            },
            # The node's own id, so the caption can be written under the node's progress bar
            # while the render runs. Hidden inputs create no socket and no widget, and ComfyUI
            # passes this to FUNCTION as a keyword (execution.py:218).
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "caption")
    FUNCTION = "refine"
    CATEGORY = "image/remix"

    @classmethod
    def VALIDATE_INPUTS(s, max_width=None, max_height=None):
        # Naming widgets here disables ComfyUI's default min/max validation for them, so the
        # ranges are re-checked alongside the /32 constraint. The widget step is UI-only and
        # an API-submitted workflow can send any INT.
        from . import sizing

        for name, value in (("max_width", max_width), ("max_height", max_height)):
            if value is None:
                continue
            if value % sizing.SIZE_MULTIPLE != 0:
                return f"{name} must be a multiple of {sizing.SIZE_MULTIPLE}, got {value}"
            if value < MIN_BOX_AXIS or value > MAX_RESOLUTION:
                return f"{name} must be between {MIN_BOX_AXIS} and {MAX_RESOLUTION}, got {value}"
        return True

    def refine(self, model, clip, vae, seed, steps, cfg, sampler_name, scheduler, denoise,
               caption, caption_2, vision_blend, vision_megapixels, max_width, max_height,
               positive="", negative="", vision_image=None, vision_mask=None,
               vision_image_2=None, caption_image=None, caption_image_2=None, base_image=None,
               unique_id=None):
        # Lazy imports: node.py's module scope stays comfy-free (pinned by a subprocess test).
        import comfy.samplers

        from . import pipeline, sizing

        sampler = None
        sigmas = None
        noise = None
        callback = None
        caption_display = None

        # --- inputs
        _check_intake(caption, caption_2, denoise, positive, vision_image, caption_image,
                      caption_image_2, base_image, vision_image_2)
        # Never None: the intake above rejects a run with no image socket connected. Its
        # picture count is the run's, and pipeline.remix holds every other socket to it.
        driver = sizing.pick_ratio_source(base_image, vision_image, caption_image,
                                          caption_image_2)

        # --- process
        sampler = comfy.samplers.sampler_object(sampler_name)
        sigmas = pipeline.build_sigmas(model, scheduler, steps, denoise)
        noise = pipeline.Noise_RandomNoise(seed)
        # THE BAR IS CREATED HERE and nowhere else: pipeline.remix only accepts a callback,
        # so one owner means a batched run reports into one bar instead of one per picture.
        callback = make_progress(model, steps, int(driver.shape[0]))
        # Built here for the same reason the bar is: node.py is the only module that may
        # reach the ComfyUI server, and pipeline.remix takes a callback it never creates.
        caption_display = make_caption_display(unique_id)
        remixed, captions = pipeline.remix(
            model, clip, vae, sampler, sigmas, noise, cfg, max_width, max_height,
            vision_image=vision_image, caption_image=caption_image,
            caption_image_2=caption_image_2, base_image=base_image, caption_select=caption,
            caption_select_2=caption_2, positive=positive, negative=negative,
            vision_megapixels=vision_megapixels, callback=callback,
            vision_image_2=vision_image_2, vision_mask=vision_mask, vision_blend=vision_blend,
            caption_display=caption_display)

        # --- output
        # A blank line between pictures, so a batch reads as one picture per paragraph in the
        # STRING socket a preview node shows. Within a paragraph the two captions are already
        # newline-joined by the conditioning stage.
        return (remixed, "\n\n".join(text for text in captions if text))
