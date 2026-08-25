from .vlm_anchored_remix.node import VLMAnchoredRemix

NODE_CLASS_MAPPINGS = {
    "VLMAnchoredRemix": VLMAnchoredRemix,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "VLMAnchoredRemix": "VLM-Anchored Remix",
}

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
]
