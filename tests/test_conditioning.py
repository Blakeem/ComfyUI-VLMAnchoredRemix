"""conditioning.py: the vision encode, the caption, and the positive text in one positive.

What is pinned here: the settled instruction strings and the select table, the template-tail
rule on BOTH branches, that each caption comes from its own image socket alone, the order the
two captions and the positive text stack in, the four vision blend modes and their grid
arithmetic, the empty-answer fallback rungs, that the VLM reads a resampled COPY and never a
whole batch, every fail-fast guard, and the torch-only module scope. A duck-typed clip stands
in for the VL text encoder, so no comfy install and no model are needed.
"""
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from vlm_anchored_remix import conditioning

REPO_ROOT = Path(__file__).parent.parent.resolve()

# Fixture geometry: source 192x128 px, encode 96x64 px -> a 3x2 merged-cell grid.
CANVAS_H, CANVAS_W = 128, 192
ENC_H, ENC_W = 64, 96
N_ROWS = 6
TAIL = 4
VISION_SEQ = 1 + N_ROWS + 1 + TAIL       # the full encode, template tail included
KEPT_ROWS = 1 + N_ROWS + 1               # what survives once text follows


class FakeVLClip:
    """Duck-typed VL clip with a text generator.

    The token stream mirrors the Krea 2 layout _tokenize_images parses (prefix,
    vision_start, ONE dict image token, vision_end, tail), and the tail grows with the text
    so two different strings really do produce two different sequence lengths. Every
    tokenize/generate/encode is recorded, and the encode is deterministic: feature value ==
    sequence position.
    """

    def __init__(self, n_rows=N_ROWS, tail_len=TAIL, answer=None, seq_override=None,
                 text_seq_override=None, text_pooled=None, text_extras=None):
        self.n_rows = n_rows
        self.tail_len = tail_len
        self.answer = answer if answer is not None else (lambda image, instruction: "a plain caption")
        self.seq_override = seq_override
        # The text half is knobbed separately so a broken text encode can be driven without
        # also breaking the vision encode. Krea 2 returns pooled_output None on a text-only
        # encode, which is what makes the row-axis concatenation lossless.
        self.text_seq_override = text_seq_override
        self.text_pooled = text_pooled
        self.text_extras = {} if text_extras is None else text_extras
        self.tokenize_calls = []
        self.generate_calls = []
        self.encoded = []
        self._answers = {}

    def tokenize(self, text, images=None, llama_template=None, thinking=None):
        image = None if images is None else images[0]
        self.tokenize_calls.append({"text": text, "image": image,
                                    "llama_template": llama_template, "thinking": thinking})
        body = text[len(conditioning.VISION_BLOCK):] if text.startswith(conditioning.VISION_BLOCK) else text
        tail_rows = self.tail_len + len(body.split())
        stream = [(10, 1.0)] * 5
        if image is not None:
            stream += [(151652, 1.0), ({"type": "image"}, 1.0), (151653, 1.0)]
        stream += [(20, 1.0)] * tail_rows
        # "_probe" rides behind the stream key so the production `next(iter(tokens))` still
        # picks the stream. It is what lets generate/encode see what they were handed.
        return {"qwen3vl_4b": [stream], "_probe": (text, image, tail_rows)}

    def generate(self, tokens, **kwargs):
        text, image, _tail = tokens["_probe"]
        self.generate_calls.append({"text": text, "image": image, **kwargs})
        handle = len(self.generate_calls)
        self._answers[handle] = self.answer(image, text)
        return handle

    def decode(self, token_ids, skip_special_tokens=True):
        return self._answers[token_ids]

    def encode_from_tokens_scheduled(self, tokens):
        text, image, tail_rows = tokens["_probe"]
        self.encoded.append(text)
        if image is None:                         # a text-only encode is only its own rows
            seq = tail_rows if self.text_seq_override is None else self.text_seq_override
            extras = dict(self.text_extras, pooled_output=self.text_pooled,
                          attention_mask=torch.ones(1, seq))
        else:
            seq = 1 + self.n_rows + 1 + tail_rows if self.seq_override is None else self.seq_override
            extras = {"pooled_output": torch.zeros(1, 4), "attention_mask": torch.ones(1, seq)}
        tensor = torch.arange(seq, dtype=torch.float32).reshape(1, seq, 1).expand(1, seq, 8).clone()
        return [[tensor, extras]]


class TaggedVisionClip(FakeVLClip):
    """FakeVLClip whose vision encode writes the source picture's own fill value into
    feature 1, so two encodes of two different pictures stay readable apart after a blend.
    Feature 0 is still the row's position in its own encode."""

    def encode_from_tokens_scheduled(self, tokens):
        entries = super().encode_from_tokens_scheduled(tokens)
        _text, image, _tail = tokens["_probe"]
        if image is not None:
            entries[0][0][:, :, 1] = float(image[0, 0, 0, 0])
        return entries


@pytest.fixture
def stubbed_images(monkeypatch):
    # Encode geometry pinned to the fixture grid and the caption resample made an identity,
    # so the pixels each stage is handed stay readable without comfy. Every budget has its
    # own test below.
    monkeypatch.setattr(conditioning, "resample_for_vision",
                        lambda source, budget=None: (source, ENC_H, ENC_W))
    monkeypatch.setattr(conditioning, "resample_to_vision_size",
                        lambda source, enc_h, enc_w: source)
    monkeypatch.setattr(conditioning, "resample_for_caption", lambda source: source)


@pytest.fixture
def area_upscale(comfy_stubs, monkeypatch):
    # comfy_stubs' common_upscale returns zeros, which cannot show a mask's coverage. The
    # mask path is the one caller whose output VALUES matter, so it runs against a real area
    # resample, which is exactly what comfy.utils.common_upscale's "area" branch is.
    def common_upscale(samples, width, height, upscale_method, crop):
        comfy_stubs["common_upscale_calls"].append(
            (tuple(samples.shape), width, height, upscale_method, crop))
        return torch.nn.functional.interpolate(samples, size=(height, width),
                                               mode=upscale_method)

    monkeypatch.setattr(sys.modules["comfy.utils"], "common_upscale", common_upscale)
    return comfy_stubs


def _canvas(value=0.0, batch=1):
    return torch.full((batch, CANVAS_H, CANVAS_W, 3), float(value))


def _grid_rows(positive):
    """The N grid cells of a positive, without vision_start, vision_end or the tail."""
    return positive[0][0][0, 1:1 + N_ROWS]


# --- the instruction table -------------------------------------------------------------

def test_the_seven_caption_selects_are_offered_in_order():
    assert conditioning.CAPTION_SELECTS == ["off", "full scene", "style only", "characters",
                                            "background", "objects", "positions"]


def test_the_settled_instructions_are_the_ab_settled_strings():
    # A/B-settled wording, EU spelling included: US spelling measurably dropped detail. Any
    # reflow, reword or Americanisation is a silent quality change, so the exact strings are
    # pinned here rather than merely described.
    assert conditioning.GROUP_CLAUSE == "Name whole objects and count repeated objects as one entry."
    assert conditioning.SETTLED_RICH_INSTRUCTION == (
        "Describe this image, one short line per part. Start with the overall style, palette "
        "and lighting. Then say what fills the left, the centre, the right, the top and the "
        "bottom, giving each part its own description with what is there, its colour and what "
        "its surface is made of.")
    assert conditioning.RICH_GROUPED_INSTRUCTION == (
        conditioning.SETTLED_RICH_INSTRUCTION + " " + conditioning.GROUP_CLAUSE)
    assert conditioning.SETTLED_POSITION_INSTRUCTION == (
        "List up to eight main things in this image, one per line, each a short phrase naming "
        "the thing, its position in the frame, and how much of it shows. "
        "Name whole objects and count repeated objects as one entry.")
    assert "centre" in conditioning.SETTLED_RICH_INSTRUCTION
    assert "colour" in conditioning.SETTLED_RICH_INSTRUCTION


def test_the_table_maps_every_on_value_to_its_instruction_and_budget():
    assert set(conditioning.CAPTION_INSTRUCTIONS) == set(conditioning.CAPTION_SELECTS) - {"off"}
    assert conditioning.CAPTION_INSTRUCTIONS["full scene"] == (
        conditioning.RICH_GROUPED_INSTRUCTION, 768)
    assert conditioning.CAPTION_INSTRUCTIONS["positions"] == (
        conditioning.SETTLED_POSITION_INSTRUCTION, 512)
    assert conditioning.CAPTION_INSTRUCTIONS["style only"] == (
        conditioning.STYLE_ONLY_INSTRUCTION, 512)
    assert conditioning.CAPTION_INSTRUCTIONS["characters"] == (
        conditioning.CHARACTERS_INSTRUCTION, 512)
    assert conditioning.CAPTION_INSTRUCTIONS["background"] == (
        conditioning.BACKGROUND_INSTRUCTION, 512)
    assert conditioning.CAPTION_INSTRUCTIONS["objects"] == (
        conditioning.OBJECTS_INSTRUCTION, 512)


def test_the_characters_instruction_names_the_people_and_nothing_else():
    # The ceiling is conditional and the no-invention sentence is explicit: "up to four"
    # read as a quota and the VLM invented characters to fill it. The last sentence is the
    # whole point of the mode, so it is pinned rather than described. EU spelling throughout.
    assert conditioning.CHARACTERS_INSTRUCTION == (
        "Describe each character shown in this image, one short line per character, naming "
        "their build, hair, face and skin, and what they are wearing with each garment's "
        "colour and material. Never invent a character the image does not show. If the "
        "image shows more than four, describe only the four most prominent. Say nothing "
        "about the background or the setting.")
    assert "up to" not in conditioning.CHARACTERS_INSTRUCTION
    assert "Never invent" in conditioning.CHARACTERS_INSTRUCTION
    assert "colour" in conditioning.CHARACTERS_INSTRUCTION
    assert conditioning.CHARACTERS_INSTRUCTION.endswith(
        "Say nothing about the background or the setting.")


def test_the_background_instruction_names_the_setting_and_no_character():
    # The mirror of the characters mode: a fixed part list is the stop condition, and the
    # last sentence keeps the two modes from claiming each other's half of the picture.
    assert conditioning.BACKGROUND_INSTRUCTION == (
        "Describe only the background and setting of this image, one short line per part: "
        "the kind of place, the ground, the sky or ceiling, the light and weather, and any "
        "structures or scenery with their colour and material. Never name any character, "
        "person or creature shown in the image.")
    assert "colour" in conditioning.BACKGROUND_INSTRUCTION
    assert conditioning.BACKGROUND_INSTRUCTION.endswith(
        "Never name any character, person or creature shown in the image.")


def test_the_new_instructions_keep_the_settled_bounds():
    # Style-only carries its stop condition as a fixed part list and forbids naming content.
    # Objects carries the same conditional ceiling and no-invention sentence as characters,
    # plus the grouping clause. EU spelling in both.
    assert conditioning.STYLE_ONLY_INSTRUCTION == (
        "Describe only the artistic style of this image, one short line per part: the medium, "
        "the palette with its main colours, the lighting, the texture and brushwork, the level "
        "of detail, the overall mood. Never name any object, person or place shown in the image.")
    assert conditioning.OBJECTS_INSTRUCTION == (
        "List each main thing in this image, one per line, each a short phrase naming the "
        "thing, its colour and what its surface is made of. Never invent a thing the image "
        "does not show. If the image shows more than eight, list only the eight most "
        "prominent. Name whole objects and count repeated objects as one entry.")
    assert "up to" not in conditioning.OBJECTS_INSTRUCTION
    assert "Never invent" in conditioning.OBJECTS_INSTRUCTION
    assert conditioning.OBJECTS_INSTRUCTION.endswith(conditioning.GROUP_CLAUSE)
    assert "position" not in conditioning.OBJECTS_INSTRUCTION


# --- strip_thinking / clean_caption ----------------------------------------------------

@pytest.mark.parametrize("raw,expected", [
    ("plain answer", "plain answer"),
    ("  padded  ", "padded"),
    ("<think>reasoning here</think>the answer", "the answer"),
    ("<think>a</think>mid<think>b</think>end", "midend"),
    # A stray close with no open (the model reopened mid-answer): keep what follows the LAST
    # close, which is core's own rule in TextGenerateLTX2Prompt.
    ("<think>one</think>middle</think>the answer", "the answer"),
    # Unbalanced open with no close at all: the tags go, the text stays. There is no
    # reasoning boundary to cut on, and dropping the whole answer would be worse.
    ("<think>never closed", "never closed"),
])
def test_strip_thinking(raw, expected):
    assert conditioning.strip_thinking(raw) == expected


def test_clean_caption_returns_the_original_string_when_nothing_is_removed():
    text = "**bold** opener\nsecond line\nthird line"
    assert conditioning.clean_caption(text) is text


@pytest.mark.parametrize("raw,expected", [
    ("**Answer:**\na tree, left", "a tree, left"),
    ("a tree, left\nWait, I need to rephrase.", "a tree, left"),
    ("a tree, left\na tree, left.\na cart, right", "a tree, left\na cart, right"),
])
def test_clean_caption_cuts_headings_meta_and_exact_repeats(raw, expected):
    assert conditioning.clean_caption(raw) == expected


# --- the two resample budgets ----------------------------------------------------------

def test_resample_for_vision_snaps_the_copy_to_merged_cells(comfy_stubs):
    source = torch.zeros(1, 1536, 1152, 3)

    copy, enc_h, enc_w = conditioning.resample_for_vision(source)

    shape, width, height, method, crop = comfy_stubs["common_upscale_calls"][-1]
    assert shape == (1, 3, 1536, 1152)                 # channels-first, the source itself
    assert (enc_h, enc_w) == (1024, 768)
    assert (width, height) == (enc_w, enc_h)
    assert (method, crop) == ("area", "disabled")
    assert enc_h * enc_w == conditioning.VISION_BUDGET
    assert copy.shape == (1, enc_h, enc_w, 3)


def test_resample_for_vision_snaps_a_ratio_that_does_not_land_on_the_grid(comfy_stubs):
    # The snap is what makes process_qwen2vl_images' own rounding an identity, so the
    # merged-patch grid is exactly h/32 by w/32 and the row count is derivable.
    _copy, enc_h, enc_w = conditioning.resample_for_vision(torch.zeros(1, 100, 100, 3))

    assert enc_h % conditioning.MERGED_CELL == 0
    assert enc_w % conditioning.MERGED_CELL == 0
    assert (enc_h, enc_w) == (896, 896)


def test_vision_budget_pixels_maps_every_widget_value():
    source = torch.zeros(1, 900, 1600, 3)

    assert conditioning.vision_budget_pixels(None, source) == conditioning.VISION_BUDGET
    # The widget's shipped default has to land back on the settled budget to the pixel: a
    # rounded 0.79 would move the snapped cell grid on about one source ratio in seven.
    assert conditioning.vision_budget_pixels(
        conditioning.VISION_BUDGET_MEGAPIXELS, source) == conditioning.VISION_BUDGET
    assert conditioning.vision_budget_pixels(0.0, source) == 900 * 1600
    assert conditioning.vision_budget_pixels(2.0, source) == 2_000_000
    # Both routes to a large budget stop at the cap: an explicit value, and a source whose
    # own area exceeds it.
    assert conditioning.vision_budget_pixels(9.0, source) == conditioning.VISION_BUDGET_CAP
    huge = torch.zeros(1, 4000, 4000, 3)
    assert conditioning.vision_budget_pixels(0.0, huge) == conditioning.VISION_BUDGET_CAP


def test_resample_for_vision_honours_an_explicit_budget(comfy_stubs):
    _copy, enc_h, enc_w = conditioning.resample_for_vision(torch.zeros(1, 864, 1536, 3),
                                                           budget=2_000_000)

    assert enc_h % conditioning.MERGED_CELL == 0
    assert enc_w % conditioning.MERGED_CELL == 0
    # Snapped area lands within one cell row/column of the asked budget.
    assert abs(enc_h * enc_w - 2_000_000) / 2_000_000 < 0.05
    assert (enc_h, enc_w) == (1056, 1888)


def test_resample_for_caption_uses_a_384_budget_copy(comfy_stubs):
    # What the VLM reads is a separate area-resampled COPY, aspect preserved, never pixels
    # headed for sampling.
    source = torch.zeros(1, 512, 1024, 3)

    vl_input = conditioning.resample_for_caption(source)

    shape, width, height, method, crop = comfy_stubs["common_upscale_calls"][-1]
    assert shape == (1, 3, 512, 1024)
    assert (width, height) == (543, 272)                # sqrt(384*384 / (1024*512)), 2:1 kept
    assert abs(width * height - conditioning.VL_INPUT_BUDGET) / conditioning.VL_INPUT_BUDGET < 0.01
    assert (method, crop) == ("area", "disabled")
    assert vl_input.shape == (1, 272, 543, 3)
    assert vl_input is not source


# --- generate_caption ------------------------------------------------------------------

def test_generate_caption_asks_with_thinking_and_strips_the_reasoning():
    clip = FakeVLClip(answer=lambda image, instruction: "<think>hmm</think>a fox, centre")

    text = conditioning.generate_caption(clip, torch.zeros(1, 8, 8, 3),
                                         conditioning.SETTLED_POSITION_INSTRUCTION, 512)

    assert text == "a fox, centre"
    call = clip.tokenize_calls[0]
    assert call["text"] == conditioning.SETTLED_POSITION_INSTRUCTION
    assert call["thinking"] is True
    assert clip.generate_calls == [{
        "text": conditioning.SETTLED_POSITION_INSTRUCTION,
        "image": call["image"],
        "do_sample": False,
        "max_length": 512,
        "repetition_penalty": 1.05,
    }]


def test_generate_caption_falls_back_through_sampling_then_a_simpler_question():
    # An image whose stop token fires immediately answers empty. The settled chain retries
    # with sampling on, then re-asks a plainer question, before giving up.
    answers = ["", "", "<think>x</think>a wall of tools"]

    def answer(image, instruction):
        return answers[min(len(answers) - 1, len(clip.generate_calls) - 1)]

    clip = FakeVLClip(answer=answer)
    text = conditioning.generate_caption(clip, torch.zeros(1, 8, 8, 3), "describe", 256)

    assert text == "a wall of tools"
    assert [c["do_sample"] for c in clip.generate_calls] == [False, True, False]
    assert clip.generate_calls[1]["temperature"] == 0.7
    assert clip.generate_calls[1]["top_k"] == 64
    assert clip.generate_calls[1]["top_p"] == 0.95
    assert clip.generate_calls[1]["min_p"] == 0.05
    assert clip.generate_calls[1]["seed"] == 42
    assert clip.tokenize_calls[-1]["text"] == "Write one short sentence describing this image."
    assert clip.tokenize_calls[-1]["thinking"] is False


def test_generate_caption_raises_when_every_fallback_is_empty():
    clip = FakeVLClip(answer=lambda image, instruction: "")
    with pytest.raises(RuntimeError, match="empty answer after every fallback"):
        conditioning.generate_caption(clip, torch.zeros(1, 8, 8, 3), "describe", 256)


def test_generate_caption_rejects_a_clip_that_cannot_generate():
    class NoGeneratorClip:
        def tokenize(self, text, images=None, **kwargs):
            return {"l": [[(1, 1.0)]]}

    with pytest.raises(RuntimeError, match="cannot generate text"):
        conditioning.generate_caption(NoGeneratorClip(), torch.zeros(1, 8, 8, 3), "describe", 256)


def test_generate_caption_rejects_a_tokenizer_that_refuses_images():
    class StrictSignatureClip(FakeVLClip):
        def tokenize(self, text):
            return {"l": [[(1, 1.0)]]}

    with pytest.raises(RuntimeError, match="does not accept images"):
        conditioning.generate_caption(StrictSignatureClip(), torch.zeros(1, 8, 8, 3), "describe", 256)


def test_generate_caption_rejects_a_clip_without_image_tokens():
    class NoImageTokenClip(FakeVLClip):
        def tokenize(self, text, images=None, **kwargs):
            return {"qwen3vl_4b": [[(10, 1.0)] * 8], "_probe": (text, None, 4)}

    with pytest.raises(RuntimeError, match="no image tokens"):
        conditioning.generate_caption(NoImageTokenClip(), torch.zeros(1, 8, 8, 3), "describe", 256)


# --- the template tail rule, both branches ---------------------------------------------

def test_a_vision_only_positive_keeps_the_template_tail(stubbed_images):
    # Nothing is concatenated, so the encode ships whole and its tail is the stream's one
    # tail, sitting where the encoder put it.
    clip = FakeVLClip()

    positive, _negative, _caption = conditioning.build_conditioning(clip, vision_image=_canvas())

    tensor, extras = positive[0]
    assert tensor.shape == (1, VISION_SEQ, 8)
    assert tensor[0, :, 0].tolist() == list(range(VISION_SEQ))
    assert "attention_mask" in extras
    assert clip.encoded == [conditioning.VISION_BLOCK, ""]


def test_text_after_the_vision_rows_drops_the_vision_template_tail(stubbed_images):
    # With text following, the vision encode is cut to [vision_start, grid rows, vision_end]
    # and the one tail the stream carries arrives with the text rows. The fake's feature
    # value is the row's position in its own encode, so the two halves are readable apart.
    clip = FakeVLClip()

    positive, _negative, _caption = conditioning.build_conditioning(
        clip, vision_image=_canvas(), positive="a fox")

    text_rows = TAIL + 2                                # tail + the positive text's two words
    tensor, extras = positive[0]
    assert tensor.shape == (1, KEPT_ROWS + text_rows, 8)
    assert tensor[0, :KEPT_ROWS, 0].tolist() == list(range(KEPT_ROWS))
    assert tensor[0, KEPT_ROWS:, 0].tolist() == list(range(text_rows))
    # Extras are the VISION encode's, and a whole-image attention mask is wrong for a
    # selection of its rows.
    assert "attention_mask" not in extras
    assert extras["pooled_output"].shape == (1, 4)


def test_the_caption_and_the_positive_text_share_one_text_encode(stubbed_images):
    clip = FakeVLClip(answer=lambda image, instruction: "a fox, centre")

    conditioning.build_conditioning(clip, vision_image=_canvas(), caption_image=_canvas(1.0),
                                    caption_select="full scene", positive="sharp fine detail")

    # ONE vision encode, ONE text encode carrying the caption and the positive text joined by
    # a newline, then the negative's own encode.
    assert clip.encoded == [conditioning.VISION_BLOCK, "a fox, centre\nsharp fine detail", ""]


def test_a_positive_with_no_vision_image_is_a_plain_text_encode(stubbed_images):
    clip = FakeVLClip()

    positive, _negative, _caption = conditioning.build_conditioning(clip, positive="a fox")

    tensor, extras = positive[0]
    assert tensor.shape == (1, TAIL + 2, 8)
    assert "attention_mask" in extras
    assert all(call["image"] is None for call in clip.tokenize_calls)
    assert clip.encoded == ["a fox", ""]


# --- the negative ----------------------------------------------------------------------

def test_the_negative_is_the_text_encode_of_its_own_string(stubbed_images):
    clip = FakeVLClip()

    _positive, negative, _caption = conditioning.build_conditioning(
        clip, positive="a fox", negative="blurry, low detail")

    assert clip.encoded[-1] == "blurry, low detail"
    assert negative[0][0].shape == (1, TAIL + 3, 8)


def test_a_blank_negative_is_the_empty_encode(stubbed_images):
    # This module is the single owner of the blank-negative encode, so nothing downstream
    # needs its own empty-encode builder.
    clip = FakeVLClip()

    _positive, negative, _caption = conditioning.build_conditioning(
        clip, positive="a fox", negative="   ")

    assert clip.encoded[-1] == ""
    assert negative[0][0].shape == (1, TAIL, 8)


# --- the first caption comes from caption_image alone ----------------------------------

def test_the_caption_reads_caption_image_and_no_other_socket(stubbed_images):
    # There is no fallback chain: whatever else is connected, the caption is written from
    # the picture on the caption_image wire.
    clip = FakeVLClip(answer=lambda image, instruction: f"tag {float(image[0, 0, 0, 0]):.1f}")

    conditioning.build_conditioning(clip, caption_image=_canvas(1.0),
                                    vision_image=_canvas(2.0), caption_select="full scene")

    assert float(clip.generate_calls[0]["image"][0, 0, 0, 0]) == 1.0


def test_a_caption_select_with_no_caption_image_writes_no_caption(stubbed_images):
    # No error and no VLM call: the wire is what turns captioning on, so a vision-only run
    # with the widget left on simply carries no caption text.
    clip = FakeVLClip()

    positive, _negative, caption = conditioning.build_conditioning(
        clip, vision_image=_canvas(), caption_select="full scene")

    assert caption == ""
    assert clip.generate_calls == []
    assert clip.encoded == [conditioning.VISION_BLOCK, ""]
    assert positive[0][0].shape == (1, VISION_SEQ, 8)


def test_the_generated_caption_is_returned_beside_the_conditioning(stubbed_images):
    clip = FakeVLClip(answer=lambda image, instruction: "a fox, centre")

    _positive, _negative, caption = conditioning.build_conditioning(
        clip, vision_image=_canvas(), caption_image=_canvas(1.0), caption_select="objects")

    assert caption == "a fox, centre"


@pytest.mark.parametrize("select", ["full scene", "style only", "characters", "background",
                                    "objects", "positions"])
def test_each_caption_select_asks_its_table_entry(stubbed_images, select):
    clip = FakeVLClip()
    instruction, max_tokens = conditioning.CAPTION_INSTRUCTIONS[select]

    conditioning.build_conditioning(clip, vision_image=_canvas(),
                                    caption_image=_canvas(1.0), caption_select=select)

    assert len(clip.generate_calls) == 1
    assert clip.generate_calls[0]["text"] == instruction
    assert clip.generate_calls[0]["max_length"] == max_tokens
    assert clip.tokenize_calls[0]["thinking"] is True


def test_caption_off_never_reaches_the_generator(stubbed_images):
    # A connected caption_image with the widget off is legal and simply unread.
    clip = FakeVLClip()

    _positive, _negative, caption = conditioning.build_conditioning(
        clip, vision_image=_canvas(), caption_image=_canvas(1.0), caption_select="off")

    assert caption == ""
    assert clip.generate_calls == []


def test_the_generated_caption_is_cleaned_before_it_is_encoded(stubbed_images):
    # clean_caption runs on the way out, so the DiT never reads the VLM's own headings or
    # its repetition loop as content.
    clip = FakeVLClip(answer=lambda image, instruction: "**Answer:**\na fox, centre")

    conditioning.build_conditioning(clip, vision_image=_canvas(), caption_image=_canvas(1.0),
                                    caption_select="full scene")

    assert clip.encoded[1] == "a fox, centre"


def test_the_vlm_reads_a_resampled_copy_of_the_caption_source(comfy_stubs):
    # Through the real resample, not the fixture's identity stub: what the VLM is handed is
    # a separate copy at VL_INPUT_BUDGET, never pixels headed for sampling.
    source = _canvas()
    clip = FakeVLClip()

    conditioning.build_conditioning(clip, caption_image=source, caption_select="full scene",
                                    positive="a fox")

    handed = clip.generate_calls[0]["image"]
    assert handed is not source
    assert tuple(handed.shape) != tuple(source.shape)
    budget = conditioning.VL_INPUT_BUDGET
    assert abs(handed.shape[1] * handed.shape[2] - budget) / budget < 0.01


def test_a_batched_image_is_never_handed_whole_to_the_tokenizer(stubbed_images):
    # Core's tokenizer attaches images[0] alone, so a whole batch would condition every
    # picture on row 0. The caller owns the picture loop and every socket arrives as one
    # picture.
    clip = FakeVLClip()

    conditioning.build_conditioning(clip, vision_image=_canvas(batch=2),
                                    caption_image=_canvas(1.0, batch=2),
                                    caption_image_2=_canvas(2.0, batch=2),
                                    caption_select="full scene", caption_select_2="objects")

    handed = [call["image"] for call in clip.tokenize_calls if call["image"] is not None]
    assert handed
    assert all(int(image.shape[0]) == 1 for image in handed)


# --- the second caption pair and the text stack ----------------------------------------

def test_the_second_caption_reads_caption_image_2_and_lands_under_the_first(stubbed_images):
    # Two pictures captioned into one text encode: caption 1 on top, caption 2 under it,
    # the user's own text last.
    clip = FakeVLClip(answer=lambda image, instruction: f"tag {float(image[0, 0, 0, 0]):.1f}")

    _positive, _negative, caption = conditioning.build_conditioning(
        clip, vision_image=_canvas(), caption_image=_canvas(1.0), caption_image_2=_canvas(2.0),
        caption_select="full scene", caption_select_2="objects", positive="sharp fine detail")

    assert [float(call["image"][0, 0, 0, 0]) for call in clip.generate_calls] == [1.0, 2.0]
    assert caption == "tag 1.0\ntag 2.0"
    assert clip.encoded == [conditioning.VISION_BLOCK,
                            "tag 1.0\ntag 2.0\nsharp fine detail", ""]


def test_each_pair_asks_its_own_select_with_its_own_budget(stubbed_images):
    clip = FakeVLClip()

    conditioning.build_conditioning(clip, caption_image=_canvas(1.0),
                                    caption_image_2=_canvas(2.0), caption_select="full scene",
                                    caption_select_2="style only")

    assert [(call["text"], call["max_length"]) for call in clip.generate_calls] == [
        conditioning.CAPTION_INSTRUCTIONS["full scene"],
        conditioning.CAPTION_INSTRUCTIONS["style only"]]


@pytest.mark.parametrize("first,second,positive,expected", [
    ("full scene", "objects", "sharp fine detail", "one\ntwo\nsharp fine detail"),
    ("full scene", "off", "sharp fine detail", "one\nsharp fine detail"),
    ("off", "objects", "sharp fine detail", "two\nsharp fine detail"),
    ("full scene", "objects", "", "one\ntwo"),
    ("off", "off", "sharp fine detail", "sharp fine detail"),
])
def test_the_text_encode_stacks_caption_one_caption_two_then_the_positive_text(
        stubbed_images, first, second, positive, expected):
    # An empty part is skipped rather than left as a blank line, so a run with one pair off
    # encodes exactly what a single-caption run encoded.
    names = {1.0: "one", 2.0: "two"}
    clip = FakeVLClip(answer=lambda image, instruction: names[float(image[0, 0, 0, 0])])

    conditioning.build_conditioning(clip, caption_image=_canvas(1.0),
                                    caption_image_2=_canvas(2.0), caption_select=first,
                                    caption_select_2=second, positive=positive)

    assert clip.encoded[0] == expected


@pytest.mark.parametrize("first,second,expected", [
    ("full scene", "objects", "one\ntwo"),
    ("full scene", "off", "one"),
    ("off", "objects", "two"),
    ("off", "off", ""),
])
def test_the_returned_caption_is_both_texts_first_on_top_without_the_positive_text(
        stubbed_images, first, second, expected):
    # What the node outputs and displays: the captions alone, in the order they were
    # encoded, never the user's own text.
    names = {1.0: "one", 2.0: "two"}
    clip = FakeVLClip(answer=lambda image, instruction: names[float(image[0, 0, 0, 0])])

    _positive, _negative, caption = conditioning.build_conditioning(
        clip, vision_image=_canvas(), caption_image=_canvas(1.0),
        caption_image_2=_canvas(2.0), caption_select=first, caption_select_2=second,
        positive="sharp fine detail")

    assert caption == expected


def test_a_second_caption_select_with_no_second_image_writes_nothing(stubbed_images):
    # The wire-only rule, per pair: the select alone never reaches the generator.
    clip = FakeVLClip(answer=lambda image, instruction: "a fox, centre")

    _positive, _negative, caption = conditioning.build_conditioning(
        clip, vision_image=_canvas(), caption_image=_canvas(1.0), caption_select="full scene",
        caption_select_2="objects")

    assert caption == "a fox, centre"
    assert len(clip.generate_calls) == 1


def test_a_connected_second_image_with_caption_2_off_is_simply_unread(stubbed_images):
    # The other half of the same rule: the wire alone is ignored rather than rejected.
    clip = FakeVLClip(answer=lambda image, instruction: "a fox, centre")

    _positive, _negative, caption = conditioning.build_conditioning(
        clip, vision_image=_canvas(), caption_image=_canvas(1.0), caption_image_2=_canvas(2.0),
        caption_select="full scene")

    assert caption == "a fox, centre"
    assert [float(call["image"][0, 0, 0, 0]) for call in clip.generate_calls] == [1.0]


def test_the_second_pair_alone_writes_the_whole_caption(stubbed_images):
    # Nothing about the first pair is required for the second to run.
    clip = FakeVLClip(answer=lambda image, instruction: "a wall of tools")

    _positive, _negative, caption = conditioning.build_conditioning(
        clip, caption_image_2=_canvas(2.0), caption_select_2="objects")

    assert caption == "a wall of tools"
    assert clip.encoded == ["a wall of tools", ""]


def test_each_caption_reads_its_own_resampled_copy(comfy_stubs):
    # Through the REAL resample: each pair gets its own copy at VL_INPUT_BUDGET, and neither
    # is pixels headed for sampling.
    first, second = _canvas(1.0), torch.full((1, 512, 512, 3), 2.0)
    clip = FakeVLClip()

    conditioning.build_conditioning(clip, caption_image=first, caption_image_2=second,
                                    caption_select="full scene", caption_select_2="objects")

    handed = [call["image"] for call in clip.generate_calls]
    assert handed[0] is not first and handed[1] is not second
    assert tuple(handed[0].shape) != tuple(handed[1].shape)
    budget = conditioning.VL_INPUT_BUDGET
    for copy in handed:
        assert abs(copy.shape[1] * copy.shape[2] - budget) / budget < 0.01


def test_an_unknown_second_caption_select_is_rejected_by_its_widget_name(stubbed_images):
    with pytest.raises(ValueError, match="caption_2 must be one of"):
        conditioning.build_conditioning(FakeVLClip(), vision_image=_canvas(),
                                        caption_select_2="rich")


# --- the dual vision blend --------------------------------------------------------------

def test_the_four_blend_modes_are_offered_in_order():
    assert conditioning.VISION_BLENDS == ["mix", "top bottom", "left right", "mask"]


def test_mix_averages_the_grid_rows_and_keeps_the_wrapper_from_the_first_image(stubbed_images):
    # Only rows 1..N move. vision_start, vision_end and the template tail stay the FIRST
    # encode's, so the layout every later stage slices by is unchanged.
    clip = TaggedVisionClip()

    positive, _negative, _caption = conditioning.build_conditioning(
        clip, vision_image=_canvas(1.0), vision_image_2=_canvas(2.0), vision_blend="mix")

    tensor, extras = positive[0]
    assert tensor.shape == (1, VISION_SEQ, 8)
    assert _grid_rows(positive)[:, 1].tolist() == [1.5] * N_ROWS
    assert tensor[0, 0, 1] == 1.0                                   # vision_start
    assert tensor[0, 1 + N_ROWS:, 1].tolist() == [1.0] * (1 + TAIL)  # vision_end + the tail
    # Feature 0 is still the row's own position, so nothing but the grid values changed.
    assert tensor[0, :, 0].tolist() == list(range(VISION_SEQ))
    # A lerp keeps every row the encode had, so the whole-image attention mask still
    # describes the stream and stays. Only a row SELECTION drops it.
    assert "attention_mask" in extras


def test_top_bottom_takes_the_upper_grid_rows_from_the_first_image(stubbed_images):
    # A 2x3 grid: grid_h // 2 is 1, so grid row 0 (flat cells 0-2) is vision_image and grid
    # row 1 (flat cells 3-5) is vision_image_2.
    clip = TaggedVisionClip()

    positive, _negative, _caption = conditioning.build_conditioning(
        clip, vision_image=_canvas(1.0), vision_image_2=_canvas(2.0),
        vision_blend="top bottom")

    assert _grid_rows(positive)[:, 1].tolist() == [1.0, 1.0, 1.0, 2.0, 2.0, 2.0]


def test_left_right_takes_the_left_grid_columns_from_the_first_image(stubbed_images):
    # The same 2x3 grid: grid_w // 2 is 1, so column 0 is vision_image and columns 1-2 are
    # vision_image_2. Cell (r, c) sits at flat row r * grid_w + c.
    clip = TaggedVisionClip()

    positive, _negative, _caption = conditioning.build_conditioning(
        clip, vision_image=_canvas(1.0), vision_image_2=_canvas(2.0),
        vision_blend="left right")

    assert _grid_rows(positive)[:, 1].tolist() == [1.0, 2.0, 2.0, 1.0, 2.0, 2.0]


def test_the_mask_lerps_a_half_covered_cell_between_the_two_encodes(stubbed_images, area_upscale):
    # A 2x6 mask over the 2x3 grid: each cell averages two mask columns, so the middle cell
    # of the top row is half covered and takes half of each encode.
    mask = torch.zeros(1, 2, 6)
    mask[0, 0, :3] = 1.0
    clip = TaggedVisionClip()

    positive, _negative, _caption = conditioning.build_conditioning(
        clip, vision_image=_canvas(1.0), vision_image_2=_canvas(2.0), vision_blend="mask",
        vision_mask=mask)

    # coverage 1.0 / 0.5 / 0.0 across the top row, 0.0 across the bottom: value = 2 - coverage.
    assert _grid_rows(positive)[:, 1].tolist() == [1.0, 1.5, 2.0, 2.0, 2.0, 2.0]


def test_the_mask_is_read_from_either_rank_and_area_resampled_onto_the_grid(stubbed_images,
                                                                            area_upscale):
    # The bare [H,W] form comfy nodes also emit, and the ONE resample the mask path makes:
    # onto the merged-patch grid, never onto the pixel size.
    flat = torch.zeros(2, 6)
    flat[0, :3] = 1.0

    positive, _negative, _caption = conditioning.build_conditioning(
        TaggedVisionClip(), vision_image=_canvas(1.0), vision_image_2=_canvas(2.0),
        vision_blend="mask", vision_mask=flat)

    assert _grid_rows(positive)[:, 1].tolist() == [1.0, 1.5, 2.0, 2.0, 2.0, 2.0]
    assert area_upscale["common_upscale_calls"] == [((1, 1, 2, 6), 3, 2, "area", "disabled")]


def test_a_mask_of_the_wrong_rank_is_rejected_by_name():
    with pytest.raises(ValueError, match=r"vision_mask must be a \[H,W\] or \[B,H,W\] MASK"):
        conditioning.normalize_mask(torch.zeros(1, 1, 8, 8))


def test_the_second_vision_image_is_resampled_to_the_first_images_grid(comfy_stubs):
    # Through the REAL resamples: whatever ratio the second image arrives at, it lands on the
    # first image's exact encode size, which is what makes the two grids cell for cell
    # comparable. vision_megapixels 0 keeps the 192x128 source at its own size, a 6x4 grid.
    clip = FakeVLClip(n_rows=24)

    conditioning.build_conditioning(clip, vision_image=_canvas(1.0),
                                    vision_image_2=torch.full((1, 64, 256, 3), 2.0),
                                    vision_megapixels=0.0)

    first, second = comfy_stubs["common_upscale_calls"]
    assert first == ((1, 3, CANVAS_H, CANVAS_W), 192, 128, "area", "disabled")
    assert second == ((1, 3, 64, 256), 192, 128, "area", "disabled")


def test_the_blend_keeps_the_template_tail_rule_when_text_follows(stubbed_images):
    clip = TaggedVisionClip()

    positive, _negative, _caption = conditioning.build_conditioning(
        clip, vision_image=_canvas(1.0), vision_image_2=_canvas(2.0), positive="a fox")

    text_rows = TAIL + 2
    tensor, extras = positive[0]
    assert tensor.shape == (1, KEPT_ROWS + text_rows, 8)
    assert tensor[0, 1:1 + N_ROWS, 1].tolist() == [1.5] * N_ROWS
    # The wrappers are the FIRST image's on this branch too, and the ONE tail in the stream
    # is the text encode's: the second encode contributes grid cells and nothing else.
    assert tensor[0, 0, 1] == 1.0 and tensor[0, 1 + N_ROWS, 1] == 1.0
    assert tensor[0, KEPT_ROWS:, 0].tolist() == list(range(text_rows))
    assert "attention_mask" not in extras


@pytest.mark.parametrize("blend", ["mask", "not a blend mode"])
def test_an_unconnected_second_image_ignores_the_blend_mode_and_the_mask(stubbed_images, blend):
    # Blending is what makes vision_blend and vision_mask readable at all, so with one vision
    # image the single-image path runs untouched and neither input is rejected.
    plain, _negative, _caption = conditioning.build_conditioning(
        TaggedVisionClip(), vision_image=_canvas(1.0))
    positive, _negative, _caption = conditioning.build_conditioning(
        TaggedVisionClip(), vision_image=_canvas(1.0), vision_blend=blend,
        vision_mask=torch.ones(1, 2, 6))

    assert torch.equal(positive[0][0], plain[0][0])


def test_the_mask_mode_with_no_mask_connected_is_rejected_naming_both_inputs(stubbed_images):
    with pytest.raises(ValueError) as error:
        conditioning.build_conditioning(TaggedVisionClip(), vision_image=_canvas(1.0),
                                        vision_image_2=_canvas(2.0), vision_blend="mask")

    message = str(error.value)
    assert "vision_blend" in message and "vision_mask" in message


def test_an_unknown_blend_mode_is_rejected_by_name(stubbed_images):
    with pytest.raises(ValueError, match="vision_blend must be one of"):
        conditioning.build_conditioning(TaggedVisionClip(), vision_image=_canvas(1.0),
                                        vision_image_2=_canvas(2.0), vision_blend="diagonal")


def test_an_unset_blend_mode_is_the_shipped_default(stubbed_images):
    # None is the settled default, as it is for vision_megapixels: a caller that predates the
    # widget still blends.
    positive, _negative, _caption = conditioning.build_conditioning(
        TaggedVisionClip(), vision_image=_canvas(1.0), vision_image_2=_canvas(2.0),
        vision_blend=None)

    assert _grid_rows(positive)[:, 1].tolist() == [1.5] * N_ROWS


def test_a_batched_second_vision_image_is_never_handed_whole_to_the_tokenizer(stubbed_images):
    clip = TaggedVisionClip()

    conditioning.build_conditioning(clip, vision_image=_canvas(1.0, batch=2),
                                    vision_image_2=_canvas(2.0, batch=2))

    handed = [call["image"] for call in clip.tokenize_calls if call["image"] is not None]
    assert len(handed) == 2
    assert all(int(image.shape[0]) == 1 for image in handed)


# --- fail-fast guards ------------------------------------------------------------------

def test_an_unknown_caption_select_is_rejected_by_name(stubbed_images):
    with pytest.raises(ValueError, match="caption must be one of"):
        conditioning.build_conditioning(FakeVLClip(), vision_image=_canvas(),
                                        caption_select="rich")


def test_a_vision_encode_whose_layout_disagrees_is_rejected(stubbed_images):
    clip = FakeVLClip(seq_override=VISION_SEQ + 3)

    with pytest.raises(RuntimeError, match="encoded vision conditioning has"):
        conditioning.build_conditioning(clip, vision_image=_canvas())


def test_a_text_encode_of_the_wrong_length_is_rejected(stubbed_images):
    # The concatenation's contract: a text-only encode must be exactly the text+tail rows
    # the in-stream token layout says it is. Anything else means the template strip changed,
    # and cat'ing it would silently reshape the positive.
    clip = FakeVLClip(text_seq_override=TAIL + 99)

    with pytest.raises(RuntimeError, match="text-only encode has"):
        conditioning.build_conditioning(clip, vision_image=_canvas(), positive="a fox")


def test_text_extras_the_vision_encode_lacks_are_rejected(stubbed_images):
    clip = FakeVLClip(text_extras={"guidance": torch.ones(1)})

    with pytest.raises(RuntimeError, match="extras the vision encode lacks"):
        conditioning.build_conditioning(clip, vision_image=_canvas(), positive="a fox")


def test_a_text_encode_with_a_real_pooled_output_is_rejected(stubbed_images):
    clip = FakeVLClip(text_pooled=torch.zeros(1, 4))

    with pytest.raises(RuntimeError, match="real pooled_output"):
        conditioning.build_conditioning(clip, vision_image=_canvas(), positive="a fox")


# --- module scope ----------------------------------------------------------------------

def test_conditioning_module_never_imports_comfy():
    # A module-scope comfy import would pass on a machine where real comfy is importable
    # while silently breaking the stub-based pure suite. Subprocess pins it independent of
    # test order or prior imports.
    code = (
        "import sys\n"
        "import vlm_anchored_remix.conditioning\n"
        "assert 'comfy' not in sys.modules, 'conditioning.py imported comfy at module scope'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
