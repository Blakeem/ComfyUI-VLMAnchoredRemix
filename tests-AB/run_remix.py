"""Console verification runner for VLM-Anchored Remix, against the local ComfyUI install.

Three scenarios, one per assembly the node can build, all rendered from finished
`AB-Final-Matrix` pictures at the settings that matrix pins for its refine stage:

    reimagine    vision rows alone, no base — the whole canvas is drawn from noise
    restyle      one picture's style caption onto another picture's pixels
    self-anchor  vision rows AND caption text from the same picture, plus a prompt

`self-anchor` is the one that renders the vision+text row concatenation, the only
assembly step with no A/B history behind it.

    <venv-python> tests-AB/run_remix.py --list            # the scenario table, renders nothing
    <venv-python> tests-AB/run_remix.py                   # all three, sequentially
    <venv-python> tests-AB/run_remix.py --only self-anchor

Outputs: output\\VLMRemix-Verify\\{scenario}.png, each carrying its full settings in a
`vlmremix` tEXt chunk. One GPU sampling job at a time on this machine; check nvidia-smi
is idle before launching.
"""
import argparse
import dataclasses
import sys
from pathlib import Path

# ------------------------------------------------------------------ CONFIG

SOURCE_DIR = Path(r"C:\Users\Blake\Documents\ComfyUI\output\AB-Final-Matrix")
OUTPUT_DIR = Path(r"C:\Users\Blake\Documents\ComfyUI\output\VLMRemix-Verify")

UNET_NAME = "krea2Center_v408bitFp8Int8.safetensors"
CLIP_NAME = "qwen3-vl-4b-heretic_int8.safetensors"
CLIP_TYPE = "krea2"
VAE_NAME = "krea2RealVae_v10.safetensors"

# The refine stage AB-Final-Matrix\_README.md pins, so a verification render is judged
# against pictures made at the same settings.
SAMPLER = "exp_heun_2_x0_sde"
SCHEDULER = "sgm_uniform"
STEPS = 28
CFG = 3.5
SEED = 42
DENOISE = 0.50
MAX_WIDTH = 1536
MAX_HEIGHT = 1536

# The settled cell of each matrix scene, at seed 42: one picture per scene, all 1536x864.
FACE = r"1-face\13_VL+Caption_Lead_s42_v3.png"
CYBERCITY = r"2-cybercity\13_VL+Caption_Lead_s42_v3.png"
PORTRAIT = r"4-portrait\13_VL+Caption_Lead_s42_v3.png"

# ------------------------------------------------------------------ bootstrap

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ab_env  # noqa: E402  (must precede every comfy import)
import ab_models  # noqa: E402
import torch  # noqa: E402

from vlm_anchored_remix import conditioning, pipeline  # noqa: E402  (needs the repo root inserted above)

# ------------------------------------------------------------------ the scenario table


@dataclasses.dataclass(frozen=True)
class Scenario:
    """One verification render: which image sockets are connected, and what is asked
    of the VLM. Image fields are paths relative to SOURCE_DIR; empty means unconnected."""

    name: str
    note: str
    caption: str
    denoise: float
    vision: str = ""
    caption_image: str = ""
    base: str = ""
    prompt: str = ""

    def sources(self):
        """(socket name, relative path) for every connected image socket."""
        connected = (("vision_image", self.vision), ("caption_image", self.caption_image),
                     ("base_image", self.base))
        return [(socket, relative) for socket, relative in connected if relative]


SCENARIOS = (
    Scenario(
        name="reimagine",
        note="vision rows alone: no base, so the canvas is drawn from pure noise and only "
             "the vision encode holds it to the source",
        caption=conditioning.CAPTION_OFF,
        denoise=1.0,
        vision=FACE),
    Scenario(
        name="restyle",
        note="one picture's style onto another's pixels: the city base is kept at denoise "
             "0.5 and the face supplies a style-only caption, with no vision rows at all",
        caption=conditioning.CAPTION_STYLE_ONLY,
        denoise=DENOISE,
        caption_image=FACE,
        base=CYBERCITY),
    Scenario(
        name="self-anchor",
        note="vision, caption and base are the same picture: this is the run that renders "
             "the vision+text row concatenation, the only assembly step with no A/B history",
        caption=conditioning.CAPTION_FULL_SCENE,
        denoise=DENOISE,
        vision=PORTRAIT,
        caption_image=PORTRAIT,
        base=PORTRAIT,
        prompt="sharp fine detail"),
)


def source_path(relative):
    return SOURCE_DIR / relative


def output_path(scenario):
    return OUTPUT_DIR / f"{scenario.name}.png"


def validate_scenarios():
    """Fail before any GPU time on a table that cannot be rendered as written."""
    seen = set()
    for scenario in SCENARIOS:
        if scenario.name in seen:
            raise SystemExit(f"duplicate scenario {scenario.name}")
        seen.add(scenario.name)
        if scenario.caption not in conditioning.CAPTION_SELECTS:
            raise SystemExit(f"{scenario.name}: unknown caption {scenario.caption!r}")
        if not scenario.sources():
            raise SystemExit(f"{scenario.name}: no image socket is connected")
        if not scenario.base and scenario.denoise < 1.0:
            raise SystemExit(
                f"{scenario.name}: denoise {scenario.denoise} keeps pixels, but no base "
                "image is connected")
        for socket, relative in scenario.sources():
            if not source_path(relative).is_file():
                raise SystemExit(f"{scenario.name}: {socket} {source_path(relative)} is missing")


def select(only):
    """The scenarios named by --only, in table order; all of them when --only is unused."""
    unknown = sorted(set(only) - {scenario.name for scenario in SCENARIOS})
    if unknown:
        raise SystemExit("unknown scenario(s): " + ", ".join(unknown))
    return [scenario for scenario in SCENARIOS if not only or scenario.name in only]


def print_scenarios(selected):
    print(f"{len(selected)} of {len(SCENARIOS)} scenarios  {SAMPLER} / {SCHEDULER}  "
          f"{STEPS} steps  cfg {CFG}  seed {SEED}  max {MAX_WIDTH}x{MAX_HEIGHT}")
    for scenario in selected:
        print(f"  {scenario.name:<12} caption {scenario.caption:<11} "
              f"denoise {scenario.denoise:.2f}  {scenario.note}")
        for socket, relative in scenario.sources():
            print(f"      {socket:<14} {relative}")
        if scenario.prompt:
            print(f"      {'prompt':<14} {scenario.prompt!r}")
        print(f"      {'-> output':<14} {output_path(scenario)}")


# ------------------------------------------------------------------ the render

def settings(scenario, vision_mp=None):
    """What the PNG's tEXt chunk records: everything needed to reproduce the render."""
    recorded = {"scenario": scenario.name, "caption": scenario.caption,
                "prompt": scenario.prompt, "denoise": scenario.denoise,
                "sampler": SAMPLER, "scheduler": SCHEDULER, "steps": STEPS, "cfg": CFG,
                "seed": SEED, "max_width": MAX_WIDTH, "max_height": MAX_HEIGHT,
                "vision_megapixels": "default" if vision_mp is None else vision_mp,
                "unet": UNET_NAME, "clip": CLIP_NAME, "vae": VAE_NAME}
    recorded.update(dict(scenario.sources()))
    return recorded


def render(scenario, model, clip, vae, sampler, vision_mp=None):
    """One scenario end to end, through the same pipeline.remix call node.py makes."""
    images = {socket: ab_models.load_image(source_path(relative))
              for socket, relative in scenario.sources()}
    sigmas = pipeline.build_sigmas(model, SCHEDULER, STEPS, scenario.denoise)
    noise = pipeline.Noise_RandomNoise(SEED)

    with ab_models.VramProbe() as probe, torch.inference_mode():
        remixed, captions = pipeline.remix(
            model, clip, vae, sampler, sigmas, noise, CFG, MAX_WIDTH, MAX_HEIGHT,
            vision_image=images.get("vision_image"),
            caption_image=images.get("caption_image"),
            # The second caption pair is passed at its neutral values: no scenario in this
            # table exercises it, and the call mirrors the node's parameter for parameter.
            caption_image_2=None,
            base_image=images.get("base_image"),
            caption_select=scenario.caption,
            caption_select_2=conditioning.CAPTION_OFF,
            positive=scenario.prompt, vision_megapixels=vision_mp)

    # A budget-override render gets its own file, so A/B arms sit side by side instead of
    # overwriting the default render.
    destination = (output_path(scenario) if vision_mp is None
                   else OUTPUT_DIR / f"{scenario.name}-mp{vision_mp:g}.png")
    width, height = ab_models.save_png(destination, remixed, settings(scenario, vision_mp))
    print(f"[render]  {scenario.name:<12} {probe}  -> {destination.name} {width}x{height}")
    for caption in captions:
        if caption:
            # Flattened to one console line: what is being judged here is which caption the
            # picture was written from, not its formatting.
            print(f"      [caption] {' '.join(caption.split())[:160]}")


# ------------------------------------------------------------------ main

def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--only", action="append", default=[], metavar="NAME",
                        help="render only these scenarios, by name (repeatable)")
    parser.add_argument("--list", action="store_true",
                        help="print the scenario table and exit, touching no GPU")
    parser.add_argument("--vision-mp", type=float, default=None, metavar="MP",
                        help="vision encode budget in megapixels; 0 = the source's own size "
                             f"(default: the node's {conditioning.VISION_BUDGET_MEGAPIXELS:g})")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    validate_scenarios()
    selected = select(args.only)
    print_scenarios(selected)
    if args.vision_mp is not None:
        print(f"[cfg]     vision budget {args.vision_mp:g} MP (0 = source size)")
    if args.list:
        return 0

    root, note = ab_env.bootstrap()
    print(f"[env]     ComfyUI {ab_env.version(root)} at {root}  ({note})")
    print("[env]     torch {}  cuda {}  device {}".format(
        torch.__version__, torch.version.cuda,
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"))

    print(f"[clip]    loading {CLIP_NAME} ({CLIP_TYPE})")
    clip = ab_models.load_clip(CLIP_NAME, CLIP_TYPE)
    print(f"[unet]    loading {UNET_NAME}")
    model = ab_models.load_unet(UNET_NAME)
    print(f"[vae]     loading {VAE_NAME}")
    vae = ab_models.load_vae(VAE_NAME)
    sampler = ab_models.build_sampler(SAMPLER)

    for scenario in selected:
        # Allocator blocks only: unloading between scenarios would re-upload the whole
        # UNET across PCIe for the next one.
        ab_models.clear_cache()
        render(scenario, model, clip, vae, sampler, vision_mp=args.vision_mp)

    # One GPU sampling job at a time on this machine, so the card is handed back before
    # this process lingers on any teardown.
    del model, clip, vae
    ab_models.free_gpu()
    print(f"[done]    {len(selected)} scenario(s) in {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
