"""ComfyUI-facing plumbing for the verification harness: image IO, the model loads and
the one sampling object the pipeline does not build itself.

Every function here replicates one ComfyUI node body (named in its comment) so the
harness feeds the pipeline what the graph would. `ab_env.bootstrap()` must have run
first; all comfy imports are therefore function-local, which is also what keeps
run_remix.py free of comfy at every scope.
"""
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from PIL.PngImagePlugin import PngInfo

# ---------------------------------------------------------------- image IO


def load_image(path):
    """nodes.py LoadImage.load_image for a single-frame image: EXIF-transposed RGB as a
    [1,H,W,3] float tensor in [0,1].

    Unlike the tile-refine harness this one DOES take pixels from a PNG: its sources are
    finished renders on disk, and the node resizes them once itself."""
    with Image.open(path) as handle:
        frame = ImageOps.exif_transpose(handle).convert("RGB")
        pixels = np.array(frame, dtype=np.float32) / 255.0
    return torch.from_numpy(pixels)[None, ...]


def png_size(path):
    """(width, height) of a PNG on disk, read back from the file itself."""
    with Image.open(path) as handle:
        return handle.size


def to_uint8(image):
    """SaveImage's quantization, exactly: truncate, do NOT round.
    (nodes.py SaveImage: np.clip(255. * image, 0, 255).astype(np.uint8).)"""
    # .float() after .cpu(): fp16 canvases would otherwise scale IN fp16 (spacing 0.125
    # near 255), rounding before the truncation and biasing ~3% of pixels +1 vs SaveImage.
    scaled = 255.0 * image[0].detach().cpu().float().numpy()
    return np.clip(scaled, 0, 255).astype(np.uint8)


def summarize(settings):
    """One-line human-readable digest of a settings dict, for the second tEXt key."""
    keys = ("scenario", "caption", "prompt", "denoise", "sampler", "scheduler", "steps",
            "cfg", "seed", "max_width", "max_height")
    return " ".join(f"{k}={settings[k]}" for k in keys if k in settings)


def save_png(path, image, settings):
    """Write [1,H,W,3] to PNG with the run settings in a tEXt chunk.

    Returns the (width, height) read back OFF DISK and raises if it disagrees with the
    tensor — the only check that cannot be fooled by a wrong-shaped tensor upstream."""
    info = PngInfo()
    info.add_text("vlmremix", json.dumps(settings, indent=1, sort_keys=True))
    info.add_text("vlmremix_summary", summarize(settings))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(to_uint8(image)).save(path, pnginfo=info, compress_level=4)

    written = png_size(path)
    expected = (int(image.shape[2]), int(image.shape[1]))
    if written != expected:
        raise RuntimeError(f"{path}: wrote {written[0]}x{written[1]} but the tensor is {expected[0]}x{expected[1]}")
    return written


# ---------------------------------------------------------------- models and sampling

def load_clip(clip_name, clip_type):
    """CLIPLoader.load_clip with device="default"."""
    import comfy.sd
    import folder_paths

    clip_path = folder_paths.get_full_path_or_raise("text_encoders", clip_name)
    return comfy.sd.load_clip(
        ckpt_paths=[clip_path],
        embedding_directory=folder_paths.get_folder_paths("embeddings"),
        clip_type=getattr(comfy.sd.CLIPType, clip_type.upper()),
        model_options={},
    )


def load_unet(unet_name):
    """UNETLoader.load_unet with weight_dtype="default" (no dtype override)."""
    import comfy.sd
    import folder_paths

    unet_path = folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
    return comfy.sd.load_diffusion_model(unet_path, model_options={})


def load_vae(vae_name):
    """VAELoader.load_vae for a real .safetensors VAE (no taesd branch)."""
    import comfy.sd
    import comfy.utils
    import folder_paths

    vae_path = folder_paths.get_full_path_or_raise("vae", vae_name)
    state_dict, metadata = comfy.utils.load_torch_file(vae_path, return_metadata=True)
    vae = comfy.sd.VAE(sd=state_dict, metadata=metadata)
    vae.throw_exception_if_invalid()
    return vae


def build_sampler(sampler_name):
    """KSamplerSelect.get_sampler, which is also what node.py calls."""
    import comfy.samplers

    return comfy.samplers.sampler_object(sampler_name)


# ---------------------------------------------------------------- resources

def free_gpu():
    """Drop every ComfyUI-managed model off the GPU and empty the caching allocator.
    `del`eting a patcher is not enough — model_management keeps its own reference.

    Use this only when the model set is finished with. Between renders that share the
    same models use clear_cache(): unload_all_models() costs a full re-upload of the
    12 GB UNET across PCIe on the next sample."""
    import comfy.model_management

    # Cache-empty LAST: the collect that reaps the cycle-held patchers unload_all_models()
    # dropped has to run before the blocks they hold can be returned to the allocator.
    gc.collect()
    comfy.model_management.unload_all_models()
    gc.collect()
    comfy.model_management.soft_empty_cache()


def clear_cache():
    """Release cached allocator blocks WITHOUT unloading models, so consecutive renders
    start from a defragmented heap but the resident UNET is not re-uploaded."""
    import comfy.model_management

    gc.collect()
    comfy.model_management.soft_empty_cache()


class VramProbe:
    """Peak torch allocator usage across a block, in GiB. Reserved is the number
    that matters against the card's capacity; allocated is live tensor bytes."""

    def __init__(self):
        self.available = torch.cuda.is_available()
        self.allocated = 0.0
        self.reserved = 0.0
        self.started = 0.0
        self.elapsed = 0.0

    def __enter__(self):
        if self.available:
            torch.cuda.reset_peak_memory_stats()
        self.started = time.perf_counter()
        return self

    def __exit__(self, *_):
        self.elapsed = time.perf_counter() - self.started
        if self.available:
            self.allocated = torch.cuda.max_memory_allocated() / 1024 ** 3
            self.reserved = torch.cuda.max_memory_reserved() / 1024 ** 3
        return False

    def __str__(self):
        if not self.available:
            return f"{self.elapsed:.1f}s"
        return f"{self.elapsed:.1f}s  peak VRAM {self.allocated:.2f} GiB alloc / {self.reserved:.2f} GiB reserved"
