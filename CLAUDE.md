# ComfyUI-VLMAnchoredRemix

One ComfyUI node, `VLMAnchoredRemix`, that remixes an entire image at full canvas with no
tiling. Conditioning comes from a Krea 2 family VL CLIP as vision tokens off the source
images plus captions the VL model writes itself. The project is experimental and exists to
test what Krea 2 and its VLM can do when combining and transferring styles.

## Module structure

```
__init__.py              NODE_CLASS_MAPPINGS, the ComfyUI entry point
vlm_anchored_remix/
  node.py                INPUT_TYPES, VALIDATE_INPUTS, refine
                         owns the intake check, the run's one ProgressBar,
                         and the PromptServer caption line
  sizing.py              pick_ratio_source, solve_size
  pipeline.py            remix, build_sigmas, build_guider, init_latent,
                         sample_latent, decode_image
  conditioning.py        build_conditioning, the vision encode, the vision
                         blend, the captions, the row concatenation
```

`node.py` calls `pipeline.remix` once. For each picture of the batch `remix` runs
`sizing.solve_size`, then `conditioning.build_conditioning`, then `init_latent`,
`sample_latent`, and `decode_image`. The decoded pictures are concatenated into one IMAGE.

The positive conditioning is built by concatenating on the row axis, with the vision rows
first and the caption plus `positive` text rows after them.

## Conventions

- Module scope stays comfy-free in `node.py` and `sizing.py`, and torch-only in
  `pipeline.py` and `conditioning.py`. Every `comfy` import sits inside a function. A
  subprocess test pins this.
- `node.py` is the only module that may reach the ComfyUI server or create a ProgressBar.
  `pipeline.py` takes a callback and a display function that it never creates.
- Every error message starts with `VLM-Anchored Remix: ` and names the inputs that
  produced it.
- Functions are written IPO with `# --- inputs`, `# --- process`, and `# --- output`
  markers.
- The caption instruction wording in `conditioning.py` is A/B settled.
  `SETTLED_RICH_INSTRUCTION` and `SETTLED_POSITION_INSTRUCTION` are frozen character for
  character, EU spelling included. Never reword or reflow them.
- `VISION_BUDGET_MEGAPIXELS` must stay exact. The `vision_megapixels` widget sets
  `round: False` so the default survives serialization and re-encodes on the same grid.

## Testing

```
pytest
ruff check .
```

`tests/conftest.py` resolves a real ComfyUI install from the `COMFYUI_ROOT` environment
variable, then the standard `custom_nodes` layout, then the Comfy Desktop paths. Tests
marked `gpu` need CUDA and model files, and are deselected by default.

`tests-AB` holds a console runner that renders three scenarios against local models. It is
a verification tool rather than part of the node, so `T201` is allowed there.

## pyproject.toml

The file holds the ruff and pytest configuration and the test extras. It carries no
`[tool.comfy]` block, since the project is not published to the ComfyUI registry.
