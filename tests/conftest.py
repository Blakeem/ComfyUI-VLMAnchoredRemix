# Root-resolution order (env var first), error-message style, and the comfy/utils.py
# vs utils/ shadowing hazard are credited to ComfyUI_UltimateSDUpscaleGuider/test/conftest.py.
import importlib.util
import os
import sys
import types
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).parent.parent.resolve()

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Comfy Desktop's bundled source tree, tried after the standard custom_nodes layout.
# Ordered newest-install-first: ComfyUI-Installs holds the current source install. The
# @comfyorgcomfyui-electron path is a pre-rename desktop build that may not exist any
# more, so it is only a last resort.
DESKTOP_COMFYUI_ROOTS = (
    Path(r"C:\Users\Blake\ComfyUI-Installs\ComfyUI\ComfyUI"),
    Path(r"C:\Users\Blake\AppData\Local\Programs\ComfyUI\resources\ComfyUI"),
    Path(r"C:\Users\Blake\AppData\Local\Programs\@comfyorgcomfyui-electron\resources\ComfyUI"),
)


def _resolve_comfyui_root():
    """Return (root, trace): the ComfyUI source root, or None with the paths checked."""
    trace = []

    env_root = os.environ.get("COMFYUI_ROOT")
    if env_root:
        path = Path(env_root).resolve()
        if (path / "comfy").is_dir():
            return path, trace
        raise ValueError(
            f"COMFYUI_ROOT={env_root} does not contain a 'comfy' directory"
        )
    trace.append("COMFYUI_ROOT env var: not set")

    standard_root = REPO_ROOT.parent.parent.resolve()
    if (standard_root / "comfy").is_dir():
        return standard_root, trace
    trace.append(f"standard layout {standard_root}: no 'comfy' directory")

    for desktop_root in DESKTOP_COMFYUI_ROOTS:
        if (desktop_root / "comfy").is_dir():
            return desktop_root, trace
        trace.append(f"Desktop install {desktop_root}: no 'comfy' directory")

    return None, trace


@pytest.fixture(scope="session")
def comfy_env():
    """Resolve a real ComfyUI install and put its root on sys.path.

    Only <root> is inserted, never <root>/comfy, whose utils.py would shadow
    ComfyUI's top-level utils/ package.
    """
    root, trace = _resolve_comfyui_root()
    if root is None:
        pytest.skip(
            "ComfyUI root not found. Checked:\n"
            + "\n".join(f"  - {step}" for step in trace)
        )
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    # A regular 'comfy' package elsewhere (e.g. comfy_cli's comfy 0.0.1 in
    # site-packages) beats the source tree's PEP 420 namespace portion regardless
    # of sys.path order. Verify the intended source is what actually resolves.
    spec = importlib.util.find_spec("comfy.samplers")
    origin = Path(spec.origin).resolve() if spec is not None and spec.origin else None
    if origin is None or origin.parent != (root / "comfy").resolve():
        pytest.skip(
            f"A different 'comfy' package shadows the ComfyUI source at {root} "
            f"(comfy.samplers resolved to: {origin}). Set COMFYUI_ROOT or remove the "
            "conflicting package."
        )
    return root


@pytest.fixture()
def comfy_stubs(monkeypatch):
    """Stub comfy in sys.modules so the lazy imports resolve without a real ComfyUI
    install. Returns a dict recording stub activity."""
    recorded = {
        "common_upscale_calls": [],
        "calculate_sigmas_calls": [],
        "prepare_noise_calls": [],
        "guiders": [],
        "sample_calls": [],
    }

    comfy_module = types.ModuleType("comfy")
    utils_module = types.ModuleType("comfy.utils")
    utils_module.PROGRESS_BAR_ENABLED = True

    def common_upscale(samples, width, height, upscale_method, crop):
        # Recording fake: shape/method/crop are what the callers are pinned on, and the
        # zeros return is deliberately NOT the input, so "did it resize?" is decidable.
        recorded["common_upscale_calls"].append(
            (tuple(samples.shape), width, height, upscale_method, crop)
        )
        return torch.zeros(
            (samples.shape[0], samples.shape[1], height, width),
            dtype=samples.dtype,
            device=samples.device,
        )

    utils_module.common_upscale = common_upscale

    model_management_module = types.ModuleType("comfy.model_management")
    model_management_module.intermediate_device = lambda: torch.device("cpu")

    samplers_module = types.ModuleType("comfy.samplers")

    def calculate_sigmas(model_sampling, scheduler_name, steps):
        # Returns 0..steps so the caller's tail slice is readable as plain integers.
        recorded["calculate_sigmas_calls"].append((model_sampling, scheduler_name, steps))
        return torch.arange(steps + 1, dtype=torch.float32)

    samplers_module.calculate_sigmas = calculate_sigmas

    class StubCFGGuider:
        """comfy.samplers.CFGGuider cut to what the pipeline touches: the conds land in
        `original_conds` under 'positive'/'negative', and `sample` records every argument
        and returns latent + noise, so the noise a picture received stays readable."""

        def __init__(self, model_patcher):
            self.model_patcher = model_patcher
            self.original_conds = {}
            self.cfg = 1.0
            recorded["guiders"].append(self)

        def set_conds(self, positive, negative):
            self.original_conds.update({"positive": positive, "negative": negative})

        def set_cfg(self, cfg):
            self.cfg = cfg

        def sample(self, noise, latent_image, sampler, sigmas, callback=None, disable_pbar=False, seed=None, **kwargs):
            recorded["sample_calls"].append({
                "guider": self, "noise": noise, "latent_image": latent_image,
                "sampler": sampler, "sigmas": sigmas, "callback": callback,
                "disable_pbar": disable_pbar, "seed": seed, **kwargs,
            })
            return latent_image + noise

    samplers_module.CFGGuider = StubCFGGuider

    sample_module = types.ModuleType("comfy.sample")

    def prepare_noise(latent_image, seed, batch_inds=None):
        # comfy/sample.py prepare_noise: ONE randn over the WHOLE latent size, so two rows
        # of a batched draw differ. A local generator, unlike core's torch.manual_seed, so
        # the stub does not reseed the global RNG other tests draw from.
        recorded["prepare_noise_calls"].append((latent_image, seed, batch_inds))
        generator = torch.Generator(device="cpu").manual_seed(seed)
        return torch.randn(latent_image.size(), dtype=latent_image.dtype,
                           layout=latent_image.layout, generator=generator, device="cpu")

    sample_module.prepare_noise = prepare_noise

    # 'import comfy.utils' attribute-resolves through the hand-inserted parent module.
    comfy_module.utils = utils_module
    comfy_module.model_management = model_management_module
    comfy_module.samplers = samplers_module
    comfy_module.sample = sample_module

    monkeypatch.setitem(sys.modules, "comfy", comfy_module)
    monkeypatch.setitem(sys.modules, "comfy.utils", utils_module)
    monkeypatch.setitem(sys.modules, "comfy.model_management", model_management_module)
    monkeypatch.setitem(sys.modules, "comfy.samplers", samplers_module)
    monkeypatch.setitem(sys.modules, "comfy.sample", sample_module)
    return recorded
