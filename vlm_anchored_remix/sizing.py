"""Pure size math for the one canvas this node samples.

`pick_ratio_source` names the socket the ratio (and the batch loop) follows.
`solve_size` fits that source's ratio inside the max_width x max_height box.

Stdlib only: no torch, no comfy. A subprocess test pins it.
"""

# 32 is the Krea 2 vision grid's merged-patch cell and 4x the /8 latent grid, so one snap
# satisfies both.
SIZE_MULTIPLE = 32

# Under this an axis carries too few latent cells for a sampler to resolve anything.
MIN_AXIS = 64


def pick_ratio_source(base_image, vision_image, caption_image, caption_image_2):
    """The first connected image in the settled priority: base, then vision, then the first
    caption image, then the second.

    None when no image socket is connected."""
    for image in (base_image, vision_image, caption_image, caption_image_2):
        if image is not None:
            return image
    return None


def solve_size(src_w, src_h, max_w, max_h):
    """The largest (width, height) inside the max_w x max_h box that keeps src_w:src_h,
    each axis snapped DOWN to SIZE_MULTIPLE.

    The box is the only limit, so a source smaller than the box is scaled UP to it."""
    # --- inputs
    if min(src_w, src_h, max_w, max_h) < 1:
        raise ValueError(
            f"VLM-Anchored Remix: cannot solve a size from a {src_w}x{src_h} px source "
            f"inside a {max_w}x{max_h} px box; every dimension must be at least 1 px.")

    # --- process
    # Integer arithmetic throughout, never a float scale factor: on a ratio whose scale is
    # not exactly representable, a float product landing a hair under the box (1535.9999)
    # would snap a whole cell down.
    if max_w * src_h <= max_h * src_w:
        fit_w, fit_h = max_w, (max_w * src_h) // src_w
    else:
        fit_w, fit_h = (max_h * src_w) // src_h, max_h
    width = fit_w // SIZE_MULTIPLE * SIZE_MULTIPLE
    height = fit_h // SIZE_MULTIPLE * SIZE_MULTIPLE

    # --- output
    if width < MIN_AXIS or height < MIN_AXIS:
        raise ValueError(
            f"VLM-Anchored Remix: a {src_w}x{src_h} px source inside a {max_w}x{max_h} px "
            f"box solves to {width}x{height} px, under the {MIN_AXIS} px minimum on an "
            "axis. Raise max_width or max_height, or use a source with a less extreme "
            "ratio.")
    return width, height
