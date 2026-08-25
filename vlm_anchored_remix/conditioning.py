"""The conditioning stage: one positive built from three surfaces, plus the negative.

    vision encode   the whole source image, area-resampled to VISION_BUDGET and run through
                    the VL CLIP's vision path with no text, optionally blended cell for cell
                    with a second image's encode by vision_blend
    captions        the VL model's own description of caption_image, then of
                    caption_image_2, each asked with its own select's instruction and
                    encoded as plain text
    positive text   the user's own text off the positive socket, encoded under the captions

build_conditioning concatenates them on the ROW axis, vision rows first. Everything here is
the tile-refine repo's proven machinery with the per-tile row slicing removed.

Module scope is torch-only. comfy is imported lazily inside functions, pinned by a
subprocess test.
"""
import math
import re

import torch

# Krea 2's conditioning template (comfy/text_encoders/krea2.py KREA2_TEMPLATE), passed
# explicitly: with images attached and no template the tokenizer picks qwen3vl's IMAGE
# text-gen template, whose prefix survives Krea 2's template strip and shifts the row layout.
KREA2_TEMPLATE = "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"

# Expands to one <|image_pad|> token per merged patch of the attached image.
VISION_BLOCK = "<|vision_start|><|image_pad|><|vision_end|>"

# One merged patch covers this many encode-side pixels (patch 16 x spatial merge 2).
MERGED_CELL = 32

# Vision encode budget (total pixels, aspect preserved, snapped to /MERGED_CELL so
# process_qwen2vl_images' own rounding is an identity and the grid is exactly h/32 by w/32).
VISION_BUDGET = 768 * 1024

# VISION_BUDGET as the vision_megapixels widget states it, so the shipped default routes back
# to exactly this many pixels. A rounded 0.79 would miss by 3568 px, which is enough to move
# the /MERGED_CELL snap by a whole cell row on about one source ratio in seven.
VISION_BUDGET_MEGAPIXELS = VISION_BUDGET / 1_000_000

# Ceiling for a caller-chosen budget. Token count is pixels/1024, and the tower's 48x48
# position table is native at 768x768 px with everything past it interpolated, so spatial
# precision softens as the stretch grows. 4 MP (~3900 rows, ~2.3x stretch) is the working
# bound until an A/B moves it.
VISION_BUDGET_CAP = 4_000_000

# Caption input budget (total pixels, aspect preserved). What the VLM reads is always a
# resampled COPY, never pixels headed for sampling.
VL_INPUT_BUDGET = 384 * 384

# The instruction wording is A/B-settled and frozen character-for-character, EU spelling
# included: US spelling measurably dropped detail. Never reword, reflow or Americanise it.
# Two independent bounds keep an answer terminating, and either one alone suffices: the
# "up to eight" ceiling and GROUP_CLAUSE. On top of the ceiling the clause suppresses
# quantity words. "short phrase" holds an item to 6-11 words, where "sentence" licenses 40.
GROUP_CLAUSE = "Name whole objects and count repeated objects as one entry."

SETTLED_RICH_INSTRUCTION = (
    "Describe this image, one short line per part. Start with the overall style, palette "
    "and lighting. Then say what fills the left, the centre, the right, the top and the "
    "bottom, giving each part its own description with what is there, its colour and what "
    "its surface is made of.")

# The five regions are a stop condition set by the QUESTION rather than by how busy the
# picture is, which is why this wording never runs away without the ceiling.
RICH_GROUPED_INSTRUCTION = f"{SETTLED_RICH_INSTRUCTION} {GROUP_CLAUSE}"

SETTLED_POSITION_INSTRUCTION = (
    "List up to eight main things in this image, one per line, each a short phrase naming "
    f"the thing, its position in the frame, and how much of it shows. {GROUP_CLAUSE}")

# The two surfaces the tile-refine repo never had. Both stay inside the settled bounds
# above: short lines, a stop condition inside the question, GROUP_CLAUSE where objects are
# listed. Wording is open to a later A/B, unlike the two frozen instructions.
STYLE_ONLY_INSTRUCTION = (
    "Describe only the artistic style of this image, one short line per part: the medium, "
    "the palette with its main colours, the lighting, the texture and brushwork, the level "
    "of detail, the overall mood. Never name any object, person or place shown in the image.")

# The ceilings are conditional rather than "up to N": the VLM reads "up to N" as a quota
# and invents entries to fill it when the image holds fewer.
OBJECTS_INSTRUCTION = (
    "List each main thing in this image, one per line, each a short phrase naming the "
    "thing, its colour and what its surface is made of. Never invent a thing the image "
    "does not show. If the image shows more than eight, list only the eight most "
    f"prominent. {GROUP_CLAUSE}")

CHARACTERS_INSTRUCTION = (
    "Describe each character shown in this image, one short line per character, naming "
    "their build, hair, face and skin, and what they are wearing with each garment's "
    "colour and material. Never invent a character the image does not show. If the image "
    "shows more than four, describe only the four most prominent. Say nothing about the "
    "background or the setting.")

# The mirror of CHARACTERS_INSTRUCTION: the same picture minus its people, so the two modes
# can caption one image between them without either naming what the other owns.
BACKGROUND_INSTRUCTION = (
    "Describe only the background and setting of this image, one short line per part: the "
    "kind of place, the ground, the sky or ceiling, the light and weather, and any "
    "structures or scenery with their colour and material. Never name any character, person "
    "or creature shown in the image.")

CAPTION_OFF = "off"
CAPTION_FULL_SCENE = "full scene"
CAPTION_STYLE_ONLY = "style only"
CAPTION_CHARACTERS = "characters"
CAPTION_BACKGROUND = "background"
CAPTION_OBJECTS = "objects"
CAPTION_POSITIONS = "positions"
CAPTION_SELECTS = [CAPTION_OFF, CAPTION_FULL_SCENE, CAPTION_STYLE_ONLY, CAPTION_CHARACTERS,
                   CAPTION_BACKGROUND, CAPTION_OBJECTS, CAPTION_POSITIONS]

# What each on-value asks the VLM, and how long an answer it budgets for. The cap must cover
# the reasoning turn as well as the answer, because captions are generated with thinking=True.
CAPTION_INSTRUCTIONS = {
    CAPTION_FULL_SCENE: (RICH_GROUPED_INSTRUCTION, 768),
    CAPTION_STYLE_ONLY: (STYLE_ONLY_INSTRUCTION, 512),
    CAPTION_CHARACTERS: (CHARACTERS_INSTRUCTION, 512),
    CAPTION_BACKGROUND: (BACKGROUND_INSTRUCTION, 512),
    CAPTION_OBJECTS: (OBJECTS_INSTRUCTION, 512),
    CAPTION_POSITIONS: (SETTLED_POSITION_INSTRUCTION, 512),
}

# What vision_blend offers and what _blend_weights branches on, in one list, so the widget
# cannot offer a mode the blend rejects.
VISION_BLEND_MIX = "mix"
VISION_BLEND_TOP_BOTTOM = "top bottom"
VISION_BLEND_LEFT_RIGHT = "left right"
VISION_BLEND_MASK = "mask"
VISION_BLENDS = [VISION_BLEND_MIX, VISION_BLEND_TOP_BOTTOM, VISION_BLEND_LEFT_RIGHT,
                 VISION_BLEND_MASK]

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)

_META_LINE = ("wait,", "wait ", "here's a revised", "here is a revised", "revised version",
              "let me", "i need to", "actually,")


# --- image preparation ----------------------------------------------------------------

def vision_budget_pixels(vision_megapixels, source):
    # The vision_megapixels widget's semantics, in one place: None is the settled default,
    # 0 (or less) is the source's own area so the encode sees every pixel the picture has,
    # and every path is capped by VISION_BUDGET_CAP.
    if vision_megapixels is None:
        return VISION_BUDGET
    if vision_megapixels <= 0:
        return min(int(source.shape[1]) * int(source.shape[2]), VISION_BUDGET_CAP)
    return min(round(vision_megapixels * 1_000_000), VISION_BUDGET_CAP)


def resample_for_vision(source, budget=None):
    # Snapped to /MERGED_CELL so the merged-patch grid is exactly h/32 by w/32. This copy is
    # conditioning-side only: pixels headed for sampling are resized once, elsewhere.
    import comfy.utils

    if budget is None:
        budget = VISION_BUDGET
    samples = source.movedim(-1, 1)
    scale = math.sqrt(budget / (samples.shape[3] * samples.shape[2]))
    width = max(MERGED_CELL, round(samples.shape[3] * scale / MERGED_CELL) * MERGED_CELL)
    height = max(MERGED_CELL, round(samples.shape[2] * scale / MERGED_CELL) * MERGED_CELL)
    resampled = comfy.utils.common_upscale(samples, width, height, "area", "disabled")
    return resampled.movedim(1, -1)[:, :, :, :3], height, width


def resample_to_vision_size(source, enc_h, enc_w):
    # The second vision image lands on the FIRST image's encode size exactly, so the two
    # grids are cell for cell comparable. A source of another ratio is stretched, not cropped.
    import comfy.utils

    samples = source.movedim(-1, 1)
    resampled = comfy.utils.common_upscale(samples, enc_w, enc_h, "area", "disabled")
    return resampled.movedim(1, -1)[:, :, :, :3]


def normalize_mask(vision_mask):
    """A MASK as [B,H,W], from either the [H,W] or the [B,H,W] form comfy nodes emit."""
    if vision_mask.ndim == 2:
        return vision_mask.unsqueeze(0)
    if vision_mask.ndim != 3:
        raise ValueError(
            "VLM-Anchored Remix: vision_mask must be a [H,W] or [B,H,W] MASK tensor, got "
            f"{vision_mask.ndim} dimensions.")
    return vision_mask


def resample_for_caption(source):
    # No /MERGED_CELL snap here, unlike resample_for_vision: nothing selects rows out of this
    # encode, so the tokenizer's own rounding is free to apply.
    import comfy.utils

    samples = source.movedim(-1, 1)
    scale = math.sqrt(VL_INPUT_BUDGET / (samples.shape[3] * samples.shape[2]))
    width = round(samples.shape[3] * scale)
    height = round(samples.shape[2] * scale)
    resampled = comfy.utils.common_upscale(samples, width, height, "area", "disabled")
    return resampled.movedim(1, -1)[:, :, :, :3]


def _one_picture(image):
    # Core's tokenizer attaches images[0] alone (comfy/text_encoders/qwen_vl.py
    # process_qwen2vl_images), so a whole batch would condition every picture on row 0.
    return None if image is None else image[:1]


# --- caption generation ---------------------------------------------------------------

def strip_thinking(text):
    """Cut Qwen3's reasoning turn off the front of an answer.

    Mandatory rather than cosmetic: the caption is encoded as text, so an unstripped
    <think> block reaches the DiT as hundreds of tokens of the model talking to itself."""
    if "<think>" not in text:
        return text.strip()
    body = _THINK_BLOCK.sub("", text)
    if "</think>" in body:                  # truncated/unclosed: keep what follows the last
        body = body.rsplit("</think>", 1)[-1]
    return re.sub(r"</?think>", "", body).strip()


def clean_caption(text):
    """Remove the VLM's own formatting artifacts so the DiT never reads them as content.

    Three observed failures, all of which would reach the conditioning verbatim: a heading
    label ("**Answer:**"), the model narrating its own edit ("Wait, I need to rephrase"),
    and a repetition loop that lists the same items several times inside one caption.
    Dedup is by normalized line, so "chicken, left" and "chicken, right" both survive."""
    kept, seen, dropped = [], set(), False
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        low = line.lower().lstrip("*_#-• ")
        if low.startswith(_META_LINE) or (
                not kept and line.startswith("**") and line.endswith(":**")):
            dropped = True                              # heading or meta narration
            continue
        key = " ".join(low.rstrip(".").split())
        if key in seen:
            dropped = True                              # the repetition loop
            continue
        seen.add(key)
        kept.append(line)
    # Nothing to remove => hand back the ORIGINAL string, byte for byte. Rejoining would
    # otherwise drop the markdown line-break spaces and re-tokenize a caption that was fine.
    return text if not dropped else "\n".join(kept).strip()


def _tokenize_images(clip, text, image, **kwargs):
    # The two tokenizer guards, plus the tail length the concatenation is derived from: the
    # rows AFTER vision_end. Returns (tokens, tail_len). Nothing is encoded here.
    try:
        tokens = clip.tokenize(text, images=[image], **kwargs)
    except TypeError as error:
        raise RuntimeError(
            "VLM-Anchored Remix: this CLIP's tokenizer does not accept images. The node "
            f"needs a vision-language text encoder (Krea 2 family). ({error})") from error
    ids = [t[0] for t in tokens[next(iter(tokens))][0]]
    pad_pos = next((i for i, v in enumerate(ids) if isinstance(v, dict)), None)
    if pad_pos is None:
        raise RuntimeError(
            "VLM-Anchored Remix: the tokenizer produced no image tokens. The node needs a "
            "vision-language text encoder (Krea 2 family).")
    return tokens, len(ids) - (pad_pos + 2)


def generate_caption(clip, vl_input, instruction, max_length, thinking=True):
    """One greedy caption of `vl_input`, then the settled fallback chain for an image whose
    stop token fires immediately."""
    if not hasattr(clip, "generate") or not hasattr(clip, "decode"):
        raise RuntimeError(
            "VLM-Anchored Remix: this CLIP cannot generate text. A caption needs a "
            "vision-language text encoder with a text-generation head (Krea 2 family). Set "
            "caption and caption_2 to 'off' with any other CLIP.")

    tokens, _tail = _tokenize_images(clip, instruction, vl_input, thinking=thinking)
    ids = clip.generate(tokens, do_sample=False, max_length=max_length, repetition_penalty=1.05)
    text = strip_thinking(clip.decode(ids))
    if not text:
        ids = clip.generate(tokens, do_sample=True, max_length=max_length, temperature=0.7,
                            top_k=64, top_p=0.95, min_p=0.05, repetition_penalty=1.05, seed=42)
        text = strip_thinking(clip.decode(ids))
    if not text:
        retokens, _tail = _tokenize_images(clip, "Write one short sentence describing this image.",
                                           vl_input, thinking=False)
        ids = clip.generate(retokens, do_sample=False, max_length=max_length, repetition_penalty=1.05)
        text = strip_thinking(clip.decode(ids))
    if not text:
        raise RuntimeError(
            "VLM-Anchored Remix: caption generation returned an empty answer after every "
            "fallback.")
    return text


def caption_pair_active(caption_select, caption_source):
    """One caption pair's whole on-switch: a select that is not off AND its own image
    connected. The intake and the caption stage both read this, so the rule has one owner."""
    return caption_select != CAPTION_OFF and caption_source is not None


def _pair_caption(clip, caption_select, caption_source):
    # An inactive pair is silently no caption, never an error: the wire turns a pair on.
    if not caption_pair_active(caption_select, caption_source):
        return ""
    instruction, max_tokens = CAPTION_INSTRUCTIONS[caption_select]
    return clean_caption(generate_caption(clip, resample_for_caption(caption_source),
                                          instruction, max_tokens))


# --- encodes and the row-axis concatenation -------------------------------------------

def _encode_text(clip, text):
    # nodes.py CLIPTextEncode.encode. An empty string is the blank encode the negative takes
    # when nothing is typed, and this module is its only owner.
    return clip.encode_from_tokens_scheduled(clip.tokenize(text))


def _entry_extras(entry):
    # A row selection's extras: the encode's own, minus the whole-image attention mask (its
    # absence means "attend to everything", which is exact for the rows kept).
    extras = dict(entry[1])
    extras.pop("attention_mask", None)
    return extras


def _encode_vision(clip, vision_copy, enc_h, enc_w):
    # ONE pure-vision encode of the resampled copy. The expected stripped length is derived
    # from the token stream (vision_start + N grid rows + vision_end + tail) and asserted
    # against the encoder's output, so a core layout change fails fast instead of silently
    # scrambling the row layout the text is concatenated onto.
    n_rows = (enc_h // MERGED_CELL) * (enc_w // MERGED_CELL)
    tokens, tail_len = _tokenize_images(clip, VISION_BLOCK, vision_copy,
                                        llama_template=KREA2_TEMPLATE)
    expected_seq = 1 + n_rows + 1 + tail_len
    encoded = clip.encode_from_tokens_scheduled(tokens)
    seq = int(encoded[0][0].shape[1])
    if seq != expected_seq:
        raise RuntimeError(
            f"VLM-Anchored Remix: the encoded vision conditioning has {seq} rows, expected "
            f"{expected_seq} (vision grid {enc_h // MERGED_CELL}x{enc_w // MERGED_CELL} + "
            f"template tail {tail_len}). The text encoder's template or strip layout does "
            "not match the Krea 2 contract this node builds by.")
    return encoded, n_rows


def _keep_vision_rows(encoded, n_rows):
    # [vision_start, grid rows, vision_end], the shipped encode MINUS its template tail. The
    # stream carries exactly ONE tail and it arrives with the text rows concatenated after
    # these. A second tail sitting mid-stream is what this selection exists to prevent.
    keep = 1 + n_rows + 1
    return [[entry[0][:, :keep], _entry_extras(entry)] for entry in encoded]


def _text_tail_len(clip, text, probe_image):
    # How many rows this text occupies after vision_end (its own rows plus the template
    # tail), read off the TOKEN stream rather than off any encoder output, which is what
    # makes it an independent expectation for _encode_text_checked to be checked against.
    # Nothing is encoded here. The image only makes the stream well-formed for the tokenizer.
    _tokens, tail_len = _tokenize_images(clip, VISION_BLOCK + text, probe_image,
                                         llama_template=KREA2_TEMPLATE)
    return tail_len


def _encode_text_checked(clip, text, expected_rows):
    # Krea 2's template strip removes a PREFIX only, so what survives a text-only encode is
    # [text rows][template tail] and nothing else. Asserting that against the in-stream tail
    # length makes a template change fail fast instead of silently concatenating a
    # differently-shaped stream onto the vision rows.
    encoded = _encode_text(clip, text)
    seq = int(encoded[0][0].shape[1])
    if seq != expected_rows:
        raise RuntimeError(
            f"VLM-Anchored Remix: the text-only encode has {seq} rows, expected "
            f"{expected_rows} (text + template tail). The text encoder's template or strip "
            "layout does not match the Krea 2 contract this node concatenates by.")
    return encoded


def _cat_rows(vision_entries, text_entries):
    # The positive: vision rows, then text rows, on the ROW axis. Extras are the VISION
    # encode's, so anything the text encode carries that the vision encode does not would
    # vanish silently. Both are hard errors instead: a stray extra key, and a real
    # pooled_output (Krea 2 produces None on both encodes).
    merged = []
    for vision, text in zip(vision_entries, text_entries, strict=True):
        vision_extras, text_extras = _entry_extras(vision), _entry_extras(text)
        stray = sorted(set(text_extras) - set(vision_extras))
        if stray:
            raise RuntimeError(
                "VLM-Anchored Remix: the text encode carries conditioning extras the vision "
                f"encode lacks ({stray}). Concatenating the rows would drop them silently.")
        if text_extras.get("pooled_output") is not None:
            raise RuntimeError(
                "VLM-Anchored Remix: the text encode has a real pooled_output. The "
                "concatenated positive keeps the vision encode's, so this one would be "
                "dropped silently.")
        rows = torch.cat([vision[0], text[0].to(vision[0].device, vision[0].dtype)], dim=1)
        merged.append([rows, vision_extras])
    return merged


def _check_blend(vision_blend, vision_mask):
    # The blend's whole contract, checked once at the boundary so _blend_weights below can
    # branch on a value it already knows is legal.
    if vision_blend not in VISION_BLENDS:
        raise ValueError(
            f"VLM-Anchored Remix: vision_blend must be one of {VISION_BLENDS}, got "
            f"{vision_blend!r}.")
    if vision_blend == VISION_BLEND_MASK and vision_mask is None:
        raise ValueError(
            "VLM-Anchored Remix: vision_blend is 'mask' but no vision_mask is connected. "
            "Connect vision_mask, or pick another vision_blend.")


def _mask_coverage(vision_mask, grid_h, grid_w):
    # Area resampling the mask onto the merged-patch grid turns it into per-cell coverage, so
    # a cell the mask half covers takes half of each encode instead of picking one.
    import comfy.utils

    mask = normalize_mask(vision_mask)[:1].unsqueeze(1).to(torch.float32)
    coverage = comfy.utils.common_upscale(mask, grid_w, grid_h, "area", "disabled")
    return coverage.reshape(-1).clamp(0.0, 1.0)


def _blend_weights(vision_blend, vision_mask, grid_h, grid_w):
    """How much of vision_image each grid cell takes, flat in the grid's raster order.

    Cell (r, c) sits at flat row r * grid_w + c, so every mode is one vector the caller
    lerps the two encodes' rows along."""
    if vision_blend == VISION_BLEND_MIX:
        return torch.full((grid_h * grid_w,), 0.5)
    if vision_blend == VISION_BLEND_MASK:
        return _mask_coverage(vision_mask, grid_h, grid_w)
    if vision_blend == VISION_BLEND_TOP_BOTTOM:
        index = torch.arange(grid_h).reshape(grid_h, 1).expand(grid_h, grid_w)
        half = grid_h // 2
    else:
        index = torch.arange(grid_w).reshape(1, grid_w).expand(grid_h, grid_w)
        half = grid_w // 2
    return (index < half).to(torch.float32).reshape(-1)


def _blend_grid_rows(encoded, second, n_rows, weights):
    # Rows 1..n_rows are the grid cells. vision_start, vision_end, the template tail and the
    # extras all stay the FIRST encode's, so the layout every later stage slices by is the
    # layout a single-image run would have produced.
    blended = []
    for entry, other in zip(encoded, second, strict=True):
        rows = entry[0].clone()
        grid = rows[:, 1:1 + n_rows]
        other_grid = other[0][:, 1:1 + n_rows].to(grid.device, grid.dtype)
        weight = weights.to(grid.device, grid.dtype).reshape(1, n_rows, 1)
        rows[:, 1:1 + n_rows] = weight * grid + (1.0 - weight) * other_grid
        blended.append([rows, dict(entry[1])])
    return blended


def _build_positive(clip, vision_image, text, vision_megapixels=None, vision_image_2=None,
                    vision_mask=None, vision_blend=VISION_BLEND_MIX):
    if vision_image is None:
        return _encode_text(clip, text)

    vision_copy, enc_h, enc_w = resample_for_vision(
        vision_image, budget=vision_budget_pixels(vision_megapixels, vision_image))
    encoded, n_rows = _encode_vision(clip, vision_copy, enc_h, enc_w)
    if vision_image_2 is not None:
        second_copy = resample_to_vision_size(vision_image_2, enc_h, enc_w)
        second, _second_rows = _encode_vision(clip, second_copy, enc_h, enc_w)
        weights = _blend_weights(vision_blend, vision_mask,
                                 enc_h // MERGED_CELL, enc_w // MERGED_CELL)
        encoded = _blend_grid_rows(encoded, second, n_rows, weights)
    if not text:
        return encoded
    expected_rows = _text_tail_len(clip, text, vision_copy)
    return _cat_rows(_keep_vision_rows(encoded, n_rows),
                     _encode_text_checked(clip, text, expected_rows))


# --- the stage ------------------------------------------------------------------------

def build_conditioning(clip, vision_image=None, caption_image=None, caption_image_2=None,
                       caption_select=CAPTION_OFF, caption_select_2=CAPTION_OFF, positive="",
                       negative="", vision_megapixels=None, vision_image_2=None,
                       vision_mask=None, vision_blend=None):
    """The node's whole conditioning stage, for ONE picture per image argument.

    Returns (positive CONDITIONING, negative CONDITIONING, caption_text), the first two in
    comfy's convention. caption_text is the first caption over the second, joined by a
    newline, which is what the text encode carries above the `positive` text and what the
    node displays. It is "" whenever neither caption pair wrote anything."""
    # --- inputs
    # Named by the WIDGET each select belongs to, since that is what the user picked.
    for name, select in (("caption", caption_select), ("caption_2", caption_select_2)):
        if select not in CAPTION_SELECTS:
            raise ValueError(
                f"VLM-Anchored Remix: {name} must be one of {CAPTION_SELECTS}, got "
                f"{select!r}.")
    vision_source = _one_picture(vision_image)
    second_source = _one_picture(vision_image_2)
    caption_source = _one_picture(caption_image)
    caption_source_2 = _one_picture(caption_image_2)
    # None is the settled default, as it is for vision_megapixels: a caller that predates the
    # widget gets the shipped mode.
    blend = VISION_BLEND_MIX if vision_blend is None else vision_blend
    # Blending is what makes the mode and the mask readable at all, so nothing is rejected
    # while the second image is unconnected.
    if vision_source is not None and second_source is not None:
        _check_blend(blend, vision_mask)
    positive_text = (positive or "").strip()
    negative_text = (negative or "").strip()

    # --- process
    # Each pair reads its own image through its own resample, so one picture's subject can be
    # stacked onto another's, with the positive text filling in what neither picture shows.
    first_caption = _pair_caption(clip, caption_select, caption_source)
    second_caption = _pair_caption(clip, caption_select_2, caption_source_2)
    caption_text = "\n".join(part for part in (first_caption, second_caption) if part)
    text = "\n".join(part for part in (caption_text, positive_text) if part)

    # --- output
    positive_cond = _build_positive(clip, vision_source, text,
                                    vision_megapixels=vision_megapixels,
                                    vision_image_2=second_source, vision_mask=vision_mask,
                                    vision_blend=blend)
    negative_cond = _encode_text(clip, negative_text)
    return positive_cond, negative_cond, caption_text
