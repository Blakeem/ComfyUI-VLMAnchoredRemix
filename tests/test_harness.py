"""tests-AB/run_remix.py: the scenario table and the argument parsing.

Nothing here loads a model or touches the GPU. That is possible only because the
harness keeps every comfy import and every model load inside main(), which the last
test in this file pins in a subprocess.
"""
import contextlib
import subprocess
import sys
from pathlib import Path

import pytest

from vlm_anchored_remix import conditioning

REPO_ROOT = Path(__file__).parent.parent.resolve()
HARNESS_DIR = REPO_ROOT / "tests-AB"

# tests-AB is hyphenated and so is not importable as a package: the directory itself goes
# on sys.path, exactly as run_remix.py does for its own siblings.
if str(HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(HARNESS_DIR))

import run_remix  # noqa: E402  (needs the sys.path insert above)

# The AB-Final-Matrix renders live outside the repo, so a clone skips the rows that read
# them instead of failing the default gate.
requires_source_pictures = pytest.mark.skipif(
    not run_remix.SOURCE_DIR.is_dir(),
    reason=f"the AB-Final-Matrix source pictures are not on this machine "
           f"({run_remix.SOURCE_DIR})")

# --- the settings the whole table shares -----------------------------------------------

def test_the_refine_settings_are_the_ones_the_matrix_readme_pins():
    # AB-Final-Matrix\_README.md, refine stage. A verification render is only comparable
    # to those pictures while these agree with it.
    assert run_remix.SAMPLER == "exp_heun_2_x0_sde"
    assert run_remix.SCHEDULER == "sgm_uniform"
    assert run_remix.STEPS == 28
    assert run_remix.CFG == 3.5
    assert run_remix.SEED == 42
    assert run_remix.DENOISE == 0.50
    assert (run_remix.MAX_WIDTH, run_remix.MAX_HEIGHT) == (1536, 1536)


def test_the_outputs_land_in_their_own_folder_named_by_scenario():
    for scenario in run_remix.SCENARIOS:
        destination = run_remix.output_path(scenario)

        assert destination.parent == run_remix.OUTPUT_DIR
        assert destination.name == f"{scenario.name}.png"


# --- the scenario table ----------------------------------------------------------------

def test_the_table_names_the_three_settled_scenarios_in_order():
    assert [s.name for s in run_remix.SCENARIOS] == ["reimagine", "restyle", "self-anchor"]


@pytest.mark.parametrize("name,caption,denoise,sockets", [
    ("reimagine", conditioning.CAPTION_OFF, 1.0, {"vision_image"}),
    ("restyle", conditioning.CAPTION_STYLE_ONLY, 0.50, {"caption_image", "base_image"}),
    ("self-anchor", conditioning.CAPTION_FULL_SCENE, 0.50,
     {"vision_image", "caption_image", "base_image"}),
])
def test_each_scenario_connects_the_sockets_its_own_path_needs(name, caption, denoise, sockets):
    scenario = next(s for s in run_remix.SCENARIOS if s.name == name)

    assert scenario.caption == caption
    assert scenario.denoise == denoise
    assert {socket for socket, _ in scenario.sources()} == sockets


def test_self_anchor_is_the_one_scenario_that_concatenates_vision_and_text():
    # The vision rows and the text rows both have to be non-empty for _cat_rows to run at
    # all, which is why this scenario carries a caption AND a prompt on one picture.
    scenario = next(s for s in run_remix.SCENARIOS if s.name == "self-anchor")

    assert scenario.vision == scenario.base == scenario.caption_image
    assert scenario.caption != conditioning.CAPTION_OFF
    assert scenario.prompt == "sharp fine detail"
    assert [s.name for s in run_remix.SCENARIOS if s.prompt] == ["self-anchor"]


def test_every_caption_is_one_the_conditioning_stage_accepts():
    for scenario in run_remix.SCENARIOS:
        assert scenario.caption in conditioning.CAPTION_SELECTS


def test_every_caption_mode_in_the_table_has_a_caption_image_to_read():
    # The caption is written from caption_image alone, so a row with a mode picked and that
    # socket empty would render with a silently dead widget.
    for scenario in run_remix.SCENARIOS:
        if scenario.caption != conditioning.CAPTION_OFF:
            assert scenario.caption_image, f"{scenario.name} captions with no caption_image"


@requires_source_pictures
def test_every_source_picture_is_on_disk():
    for scenario in run_remix.SCENARIOS:
        assert scenario.sources(), f"{scenario.name} connects no image socket"
        for socket, relative in scenario.sources():
            path = run_remix.source_path(relative)
            assert path.is_file(), f"{scenario.name}: {socket} {path} is missing"


@requires_source_pictures
def test_validate_scenarios_accepts_the_shipped_table():
    # It raises SystemExit on anything it rejects, so returning at all is the assertion.
    assert run_remix.validate_scenarios() is None


@pytest.mark.parametrize("broken,message", [
    ({"name": "no-image", "caption": conditioning.CAPTION_OFF, "denoise": 1.0},
     "no image socket"),
    ({"name": "kept-pixels-no-base", "caption": conditioning.CAPTION_OFF, "denoise": 0.5,
      "vision": "1-face/x.png"},
     "no base"),
    ({"name": "unknown-caption", "caption": "not a caption mode", "denoise": 1.0,
      "vision": "1-face/x.png"},
     "unknown caption"),
])
def test_validate_scenarios_rejects_an_unrenderable_row_by_name(monkeypatch, broken, message):
    scenario = run_remix.Scenario(note="", **broken)
    monkeypatch.setattr(run_remix, "SCENARIOS", (scenario,))

    with pytest.raises(SystemExit, match=message):
        run_remix.validate_scenarios()


def test_validate_scenarios_rejects_a_missing_source_picture(monkeypatch):
    scenario = run_remix.Scenario(name="gone", note="", caption=conditioning.CAPTION_OFF,
                                  denoise=1.0, vision="1-face/not-a-render.png")
    monkeypatch.setattr(run_remix, "SCENARIOS", (scenario,))

    with pytest.raises(SystemExit, match="vision_image"):
        run_remix.validate_scenarios()


def test_validate_scenarios_rejects_two_rows_sharing_a_name(monkeypatch, tmp_path):
    # The name is what --only selects and what names the output PNG, so a duplicate would
    # silently overwrite one render with the other.
    (tmp_path / "twin.png").write_bytes(b"")
    twin = run_remix.Scenario(name="twin", note="", caption=conditioning.CAPTION_OFF,
                              denoise=1.0, vision="twin.png")
    monkeypatch.setattr(run_remix, "SCENARIOS", (twin, twin))
    monkeypatch.setattr(run_remix, "source_path", lambda relative: tmp_path / relative)

    with pytest.raises(SystemExit, match="duplicate scenario"):
        run_remix.validate_scenarios()


def test_the_recorded_settings_carry_the_scenario_and_every_connected_socket():
    scenario = next(s for s in run_remix.SCENARIOS if s.name == "restyle")

    recorded = run_remix.settings(scenario)

    assert recorded["scenario"] == "restyle"
    assert recorded["denoise"] == scenario.denoise
    assert recorded["caption"] == scenario.caption
    assert recorded["sampler"] == run_remix.SAMPLER
    assert recorded["base_image"] == scenario.base
    assert recorded["caption_image"] == scenario.caption_image
    assert "vision_image" not in recorded


# --- the render call -------------------------------------------------------------------

@pytest.fixture()
def recorded_remix(monkeypatch, tmp_path):
    """Stand in for everything render() touches outside the harness, and record the one
    pipeline.remix call it makes. No model, no GPU, no file written."""
    calls = []

    def remix(*args, **kwargs):
        calls.append(kwargs)
        return "remixed", ["a fox, centre"]

    monkeypatch.setattr(run_remix.ab_models, "load_image",
                        lambda path: f"pixels:{Path(path).parent.name}")
    monkeypatch.setattr(run_remix.ab_models, "VramProbe", contextlib.nullcontext)
    monkeypatch.setattr(run_remix.ab_models, "save_png", lambda path, image, settings: (1536, 864))
    monkeypatch.setattr(run_remix.pipeline, "build_sigmas", lambda *args: "sigmas")
    monkeypatch.setattr(run_remix.pipeline, "Noise_RandomNoise", lambda seed: f"noise:{seed}")
    monkeypatch.setattr(run_remix.pipeline, "remix", remix)
    monkeypatch.setattr(run_remix, "OUTPUT_DIR", tmp_path)
    return calls


@pytest.mark.parametrize("name,expected", [
    ("reimagine", {"vision_image": "pixels:1-face", "caption_image": None, "base_image": None}),
    ("restyle", {"vision_image": None, "caption_image": "pixels:1-face",
                 "base_image": "pixels:2-cybercity"}),
    ("self-anchor", {"vision_image": "pixels:4-portrait",
                     "caption_image": "pixels:4-portrait",
                     "base_image": "pixels:4-portrait"}),
])
def test_render_hands_every_picture_to_the_socket_the_table_names(recorded_remix, name, expected):
    # A swapped socket still renders, and renders something plausible, so nothing but this
    # tells the two apart before the owner judges the picture.
    scenario = next(s for s in run_remix.SCENARIOS if s.name == name)

    run_remix.render(scenario, "model", "clip", "vae", "sampler")

    (passed,) = recorded_remix
    for socket, pixels in expected.items():
        assert passed[socket] == pixels
    assert passed["caption_select"] == scenario.caption
    assert passed["positive"] == scenario.prompt


def test_the_second_caption_pair_is_passed_at_its_neutral_values(recorded_remix):
    # No scenario in the table exercises it, so every render must leave the second pair off
    # with nothing on its socket.
    run_remix.render(run_remix.SCENARIOS[0], "model", "clip", "vae", "sampler")

    (passed,) = recorded_remix
    assert passed["caption_image_2"] is None
    assert passed["caption_select_2"] == conditioning.CAPTION_OFF


def test_render_leaves_the_vision_budget_at_the_nodes_default(recorded_remix, tmp_path):
    # None is what routes conditioning.py to VISION_BUDGET, so an un-overridden render is
    # comparable to the AB-Final-Matrix pictures. The file keeps the plain scenario name.
    scenario = run_remix.SCENARIOS[0]

    run_remix.render(scenario, "model", "clip", "vae", "sampler")

    (passed,) = recorded_remix
    assert passed["vision_megapixels"] is None
    assert (tmp_path / f"{scenario.name}.png") == run_remix.output_path(scenario)


@pytest.mark.parametrize("vision_mp,suffix", [(2.0, "-mp2"), (0.0, "-mp0")])
def test_a_budget_override_reaches_the_pipeline_and_takes_its_own_file(recorded_remix, monkeypatch,
                                                                       tmp_path, vision_mp, suffix):
    # An A/B arm must not overwrite the default render, and 0 (the source's own size) is a
    # real override rather than "unset".
    scenario = run_remix.SCENARIOS[0]
    written = []

    def save_png(path, image, settings):
        written.append(path)
        return 1536, 864

    monkeypatch.setattr(run_remix.ab_models, "save_png", save_png)

    run_remix.render(scenario, "model", "clip", "vae", "sampler", vision_mp=vision_mp)

    (passed,) = recorded_remix
    assert passed["vision_megapixels"] == vision_mp
    assert written == [tmp_path / f"{scenario.name}{suffix}.png"]
    assert run_remix.settings(scenario, vision_mp)["vision_megapixels"] == vision_mp


# --- the argument parsing --------------------------------------------------------------

def test_no_arguments_selects_every_scenario():
    args = run_remix.build_parser().parse_args([])

    assert args.only == []
    assert args.list is False
    assert run_remix.select(args.only) == list(run_remix.SCENARIOS)


def test_only_selects_one_scenario_by_name():
    args = run_remix.build_parser().parse_args(["--only", "self-anchor"])

    assert [s.name for s in run_remix.select(args.only)] == ["self-anchor"]


def test_only_is_repeatable_and_the_selection_keeps_table_order():
    args = run_remix.build_parser().parse_args(["--only", "self-anchor", "--only", "reimagine"])

    assert [s.name for s in run_remix.select(args.only)] == ["reimagine", "self-anchor"]


def test_an_unknown_scenario_name_is_rejected_by_name():
    with pytest.raises(SystemExit, match="unknown scenario"):
        run_remix.select(["restyleee"])


@requires_source_pictures
def test_list_prints_every_selected_scenario_and_never_reaches_the_bootstrap(capsys, monkeypatch):
    import ab_env

    def refuse(*_args, **_kwargs):
        raise AssertionError("--list reached the ComfyUI bootstrap")

    monkeypatch.setattr(ab_env, "bootstrap", refuse)

    assert run_remix.main(["--list"]) == 0

    printed = capsys.readouterr().out
    for scenario in run_remix.SCENARIOS:
        assert scenario.name in printed
        for _socket, relative in scenario.sources():
            assert relative in printed


@requires_source_pictures
def test_list_of_one_scenario_prints_only_that_one(capsys, monkeypatch):
    import ab_env

    monkeypatch.setattr(ab_env, "bootstrap", lambda *a, **k: pytest.fail("bootstrap ran"))

    run_remix.main(["--only", "reimagine", "--list"])

    printed = capsys.readouterr().out
    assert "reimagine" in printed
    assert "self-anchor" not in printed


# --- module scope ----------------------------------------------------------------------

def test_the_harness_module_scope_imports_no_comfy_and_starts_no_cuda():
    # Everything comfy or GPU lives inside main(), which is the only reason this file can
    # drive the table and the parser under the "not gpu" gate.
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(HARNESS_DIR)!r})\n"
        "import run_remix\n"
        "import torch\n"
        "assert 'comfy' not in sys.modules, 'run_remix.py imported comfy at module scope'\n"
        "assert not torch.cuda.is_initialized(), 'run_remix.py initialized CUDA at module scope'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
