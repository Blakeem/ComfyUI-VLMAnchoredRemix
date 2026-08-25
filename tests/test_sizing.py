"""sizing.py: the ratio source priority and the box fit.

Every expected size below is hand-computed from the source ratio and the box, so the
solver is pinned against arithmetic rather than against itself. No torch, no comfy, no
fakes — the module is pure math.
"""
import subprocess
import sys
from pathlib import Path

import pytest

from vlm_anchored_remix import sizing

REPO_ROOT = Path(__file__).parent.parent.resolve()


# --- pick_ratio_source -----------------------------------------------------------------

@pytest.mark.parametrize("connected,expected", [
    (("base", "vision", "caption", "caption 2"), "base"),
    ((None, "vision", "caption", "caption 2"), "vision"),
    ((None, None, "caption", "caption 2"), "caption"),
    ((None, None, None, "caption 2"), "caption 2"),
    (("base", None, None, None), "base"),
    ((None, "vision", None, None), "vision"),
])
def test_the_ratio_source_is_the_first_connected_socket_in_priority(connected, expected):
    assert sizing.pick_ratio_source(*connected) == expected


def test_no_connected_socket_has_no_ratio_source():
    assert sizing.pick_ratio_source(None, None, None, None) is None


# --- solve_size: the box fit -----------------------------------------------------------

@pytest.mark.parametrize("src_w,src_h,max_w,max_h,expected", [
    # 4:3 into a square box: width binds at 1536, height 1536*768/1024 = 1152, both /32.
    (1024, 768, 1536, 1536, (1536, 1152)),
    # Square source, square box: both axes land on the box.
    (1000, 1000, 1536, 1536, (1536, 1536)),
    # Portrait into a square box: height binds, width 1536*800/1200 = 1024.
    (800, 1200, 1536, 1536, (1024, 1536)),
    # 2:1 source into a 2:1 box: neither axis binds first, both land exactly.
    (1000, 500, 1536, 768, (1536, 768)),
    # Snap DOWN, not to nearest: height fits at 1075.2, and 1075 // 32 * 32 = 1056.
    (1000, 700, 1536, 1536, (1536, 1056)),
    # Extreme landscape that still clears the floor: height 1536*512/4096 = 192.
    (4096, 512, 1536, 1536, (1536, 192)),
    # Extreme portrait, the same case transposed.
    (512, 4096, 1536, 1536, (192, 1536)),
    # Exactly at the 64 px floor: height fits at 68, and 68 // 32 * 32 = 64.
    (1536, 68, 1536, 1536, (1536, 64)),
])
def test_solve_size_fits_the_ratio_inside_the_box(src_w, src_h, max_w, max_h, expected):
    solved = sizing.solve_size(src_w, src_h, max_w, max_h)

    assert solved == expected
    width, height = solved
    assert width <= max_w and height <= max_h
    assert width % sizing.SIZE_MULTIPLE == 0 and height % sizing.SIZE_MULTIPLE == 0
    # The /32 snap also satisfies the /8 latent grid, which is why there is only one snap.
    assert width % 8 == 0 and height % 8 == 0


@pytest.mark.parametrize("src_w,src_h,max_w,max_h,expected", [
    (512, 512, 1536, 1536, (1536, 1536)),
    (256, 192, 1536, 1536, (1536, 1152)),
])
def test_a_source_smaller_than_the_box_is_scaled_up_to_it(src_w, src_h, max_w, max_h, expected):
    # The box is the limit, not the source: this node upscales as readily as it downscales.
    assert sizing.solve_size(src_w, src_h, max_w, max_h) == expected


def test_the_ratio_is_kept_within_one_snapped_cell():
    # The snap is the only thing that moves the solved ratio off the source's, so the two
    # can never differ by more than the cell it rounds away.
    width, height = sizing.solve_size(1000, 700, 1536, 1536)

    assert abs(width / height - 1000 / 700) < sizing.SIZE_MULTIPLE / height


# --- solve_size: the fail-fast guards --------------------------------------------------

@pytest.mark.parametrize("src_w,src_h,max_w,max_h", [
    (4000, 100, 1536, 1536),      # height fits at 38, snapping to 32
    (100, 4000, 1536, 1536),      # the same case transposed
    (1536, 63, 1536, 1536),       # one pixel under the 68 px case that clears the floor
])
def test_an_axis_below_the_floor_is_rejected_by_name(src_w, src_h, max_w, max_h):
    with pytest.raises(ValueError) as error:
        sizing.solve_size(src_w, src_h, max_w, max_h)

    message = str(error.value)
    assert f"{src_w}x{src_h} px source" in message
    assert f"{max_w}x{max_h} px box" in message
    assert str(sizing.MIN_AXIS) in message


@pytest.mark.parametrize("src_w,src_h,max_w,max_h", [
    (0, 768, 1536, 1536),
    (1024, 0, 1536, 1536),
    (1024, 768, 0, 1536),
    (1024, 768, 1536, 0),
])
def test_a_zero_dimension_is_rejected_before_any_division(src_w, src_h, max_w, max_h):
    with pytest.raises(ValueError, match="at least 1 px"):
        sizing.solve_size(src_w, src_h, max_w, max_h)


# --- module scope ----------------------------------------------------------------------

def test_sizing_module_is_stdlib_only():
    # Pure math with no tensor in it, so neither torch nor comfy has any business being
    # imported by it. The docstring-only package init is what keeps this true.
    code = (
        "import sys\n"
        "import vlm_anchored_remix.sizing\n"
        "assert 'torch' not in sys.modules, 'sizing.py imported torch at module scope'\n"
        "assert 'comfy' not in sys.modules, 'sizing.py imported comfy at module scope'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
