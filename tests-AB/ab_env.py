"""ComfyUI bootstrap for the standalone verification harness (no ComfyUI server).

`bootstrap()` MUST run before the first `comfy` / `comfy_extras` / `folder_paths`
import, because it decides which ComfyUI source tree those names resolve to and
what `folder_paths.base_path` is.

Root-resolution order and the `comfy/utils.py` vs top-level `utils/` shadowing
hazard are lifted from tests/conftest.py's `comfy_env` fixture. Only <root> ever
goes on sys.path — never <root>/comfy.

Deviation from tests/conftest.py, deliberate: the candidate list is ordered by
CAPABILITY, not by install location. This node conditions through a Krea 2 VL text
encoder, which an older tree has no support for at all, so `KREA2_MARKER` probes for
that support and roots that have it win. Set COMFYUI_ROOT to override the whole search.
"""
import importlib.util
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# --base-directory: where models/, output/, custom_nodes/ live. Matches the desktop
# app's own launch config (%APPDATA%/ComfyUI/config.json -> "basePath"), so
# folder_paths resolves exactly the files the workflow used.
MODEL_BASE_DIR = Path(r"C:\Users\Blake\Documents\ComfyUI")

# Memory-path flags the desktop app launches with on this 32 GB-RAM machine. They are
# I/O-path only (no math changes), and they are what keeps the harness on the same
# memory path as the app: --disable-pinned-memory keeps weight staging pageable,
# --fast-disk streams from NVMe.
MEMORY_ARGS = ("--disable-pinned-memory", "--fast-disk")

# (enabled, why) of the one-per-process DynamicVRAM bring-up; see _enable_dynamic_vram.
_DYNAMIC_VRAM = None

# Probed inside <root>/comfy to tell a Krea 2-capable tree from an older one.
KREA2_MARKER = Path("comfy") / "text_encoders" / "krea2.py"

# Searched in order; the first Krea 2-capable hit wins, else the first hit at all.
# ComfyUI-Installs is the current production source install (the tree tests/conftest.py
# also resolves first); the desktop paths below it are stale last resorts.
CANDIDATE_ROOTS = (
    Path(r"C:\Users\Blake\ComfyUI-Installs\ComfyUI\ComfyUI"),
    Path(r"C:\Users\Blake\AppData\Local\Programs\ComfyUI\resources\ComfyUI"),
    Path(r"C:\Users\Blake\AppData\Local\Programs\@comfyorgcomfyui-electron\resources\ComfyUI"),
    REPO_ROOT.parent.parent,
)


def _candidates():
    """Yield (path, has_comfy, supports_krea2) for every candidate root."""
    seen = set()
    for candidate in CANDIDATE_ROOTS:
        root = candidate.resolve()
        if root in seen:
            continue
        seen.add(root)
        yield root, (root / "comfy").is_dir(), (root / KREA2_MARKER).is_file()


def resolve_root():
    """Return (root, note): the ComfyUI source root to import, plus why it won."""
    env_root = os.environ.get("COMFYUI_ROOT")
    if env_root:
        root = Path(env_root).resolve()
        if not (root / "comfy").is_dir():
            raise SystemExit(f"COMFYUI_ROOT={env_root} has no 'comfy' directory")
        return root, "COMFYUI_ROOT env var"

    checked = list(_candidates())
    for root, has_comfy, krea2 in checked:
        if has_comfy and krea2:
            return root, "first Krea 2-capable candidate"
    for root, has_comfy, _ in checked:
        if has_comfy:
            return root, "WARNING: no Krea 2-capable root found; falling back (model load will likely fail)"
    raise SystemExit(
        "No ComfyUI root found. Checked:\n"
        + "\n".join(f"  - {r} (comfy={c}, krea2={k})" for r, c, k in checked)
    )


def _enable_dynamic_vram():
    """Mirror main.py's DynamicVRAM (comfy_aimdo) enablement. Returns (enabled, why).

    SOURCE OF TRUTH: <root>/main.py — its module-level `enables_dynamic_vram()` block
    (control.init) plus the `init_devices` block that follows the comfy.model_management
    import. Re-read BOTH when the pinned root moves; nothing else in the tree ever
    assigns `comfy.memory_management.aimdo_enabled`, and that flag gates the streaming
    weight loader (comfy/utils.py), the free-memory budget (model_patcher.py), three
    load branches (model_management.py), every --fast-disk staging path (ops.py,
    model_prefetch.py) and VAE offload (sd.py). Without it the harness runs a different
    memory path than the app it is supposed to reproduce."""
    import comfy_aimdo.control
    from comfy.cli_args import args, enables_dynamic_vram

    # main.py module level: control.init() before any torch device init.
    if enables_dynamic_vram():
        simple_vram_headroom = None if args.reserve_vram is None else int(args.reserve_vram * 1024 ** 3)
        try:
            comfy_aimdo.control.init(simple_vram_headroom=simple_vram_headroom,
                                     nvml_pressure=not args.disable_nvml_pressure)
        except TypeError:
            # comfy-aimdo 0.4.10 protocol.
            try:
                comfy_aimdo.control.init(simple_vram_headroom=simple_vram_headroom)
            except TypeError:
                # comfy-aimdo 0.4.9 protocol.
                comfy_aimdo.control.init()

    # main.py after its `import comfy.model_management`: device init, then the two globals.
    import comfy.memory_management
    import comfy.model_management
    import comfy.model_patcher

    if not (args.enable_dynamic_vram or (enables_dynamic_vram()
                                         and comfy.model_management.is_nvidia()
                                         and not comfy.model_management.is_wsl())):
        return False, "not enabled for this device/flags (main.py's own condition)"
    if (not args.enable_dynamic_vram) and (comfy.model_management.torch_version_numeric < (2, 8)):
        return False, f"torch {comfy.model_management.torch_version_numeric} < 2.8"

    try:
        aimdo_initialized = comfy_aimdo.control.init_devices(
            (d.index, int(args.vram_headroom * 1024 ** 3))
            for d in comfy.model_management.get_all_torch_devices())
    except TypeError:
        # comfy-aimdo 0.4.9 protocol.
        aimdo_initialized = comfy_aimdo.control.init_devices(
            d.index for d in comfy.model_management.get_all_torch_devices())
    if not aimdo_initialized:
        return False, "comfy_aimdo.control.init_devices() reported no working install"

    comfy_aimdo.control.set_log_info()   # main.py's default console log level branch
    comfy.model_patcher.CoreModelPatcher = comfy.model_patcher.ModelPatcherDynamic
    comfy.memory_management.aimdo_enabled = True
    return True, "comfy_aimdo devices initialized"


def bootstrap():
    """Put the ComfyUI root + this repo on sys.path, point folder_paths at the real
    model directory, and bring up DynamicVRAM the way main.py does.
    Returns (root, note). Safe to call twice."""
    # main.py sets this at module level, before native/torch init; the top of bootstrap()
    # is the same point relative to native init here.
    if os.name == "nt":
        os.environ["MIMALLOC_PURGE_DELAY"] = "0"

    root, note = resolve_root()
    for path in (str(REPO_ROOT), str(root)):
        if path not in sys.path:
            sys.path.insert(0, path)

    # A regular 'comfy' package elsewhere (comfy_cli ships one) beats the source
    # tree regardless of sys.path order — verify the intended source resolves.
    spec = importlib.util.find_spec("comfy.samplers")
    origin = Path(spec.origin).resolve() if spec is not None and spec.origin else None
    if origin is None or origin.parent != (root / "comfy").resolve():
        raise SystemExit(
            f"A different 'comfy' package shadows the ComfyUI source at {root} "
            f"(comfy.samplers resolved to: {origin})."
        )

    # folder_paths reads comfy.cli_args.args at import; cli_args only parses argv
    # once comfy.options.enable_args_parsing() has been called (main.py does this).
    # Enable it and hand it a synthetic argv so --base-directory is honoured and our
    # own flags are never seen by ComfyUI's parser.
    import comfy.options

    comfy.options.enable_args_parsing()
    saved_argv = sys.argv
    sys.argv = [saved_argv[0], "--base-directory", str(MODEL_BASE_DIR), *MEMORY_ARGS]
    try:
        import folder_paths  # noqa: F401  (import side effect is the point)
    finally:
        sys.argv = saved_argv

    # cli_args parses argv exactly once, at its own import, and says nothing when it
    # already ran: anything that imported comfy.cli_args / folder_paths before this
    # leaves base_directory None and every MEMORY_ARGS flag False, silently. Read the
    # parsed state back instead of trusting the side effect.
    from comfy.cli_args import args as parsed_args

    if parsed_args.base_directory != str(MODEL_BASE_DIR):
        raise SystemExit(
            f"comfy.cli_args was parsed before bootstrap(): --base-directory is {parsed_args.base_directory!r}, "
            f"expected {str(MODEL_BASE_DIR)!r}. Nothing may import comfy/folder_paths first.")
    for flag in MEMORY_ARGS:
        attribute = flag.lstrip("-").replace("-", "_")
        if not getattr(parsed_args, attribute, False):
            raise SystemExit(
                f"comfy.cli_args was parsed before bootstrap(): {flag} never took effect "
                f"(args.{attribute} is not set). Nothing may import comfy/folder_paths first.")

    # Attempted once per process — main.py runs these stages once, and bootstrap()
    # must stay safe to call twice.
    global _DYNAMIC_VRAM
    if _DYNAMIC_VRAM is None:
        try:
            _DYNAMIC_VRAM = _enable_dynamic_vram()
        except Exception as exc:   # comfy_aimdo missing, or any init raising
            _DYNAMIC_VRAM = (False, f"{type(exc).__name__}: {exc}")
    dynamic_vram, why = _DYNAMIC_VRAM
    if dynamic_vram:
        print(f"DynamicVRAM (comfy_aimdo) enabled, as main.py does: {why}")
    else:
        print("WARNING: DynamicVRAM (comfy_aimdo) NOT enabled — legacy ModelPatcher, "
              f"estimate-based VRAM accounting, --fast-disk inert: {why}")
    return root, note


def version(root):
    """ComfyUI's reported version string, or '?' if the file is missing."""
    marker = Path(root) / "comfyui_version.py"
    if not marker.is_file():
        return "?"
    scope = {}
    exec(marker.read_text(encoding="utf-8"), scope)  # noqa: S102 - tiny generated file
    return scope.get("__version__", "?")
