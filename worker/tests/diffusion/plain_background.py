"""Run the ActionMeshV2 adapter with a stand-in for RMBG-1.4 (tests only): the subject is whatever is not near-white,
as on the plain backgrounds RMBG-1.4 is made for. Everything else is ActionMeshV2's own code.

    python plain_background.py <adapter.py> <spec.json>
"""
import os
import runpy
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.environ["OPENLIFT_SRC"], "ActionMeshV2"))
from actionmeshv2 import video  # noqa: E402
from PIL import Image  # noqa: E402


class NotWhite:
    def __init__(self, device, weights="briaai/RMBG-1.4", local_dir=None):
        self.weights = weights

    def __call__(self, frame):
        if video.has_valid_alpha(frame):
            return frame
        rgb = np.asarray(frame.convert("RGB"))
        alpha = (rgb.min(axis=2) < 200).astype(np.uint8) * 255
        return Image.fromarray(np.dstack([rgb, alpha]), "RGBA")


video.BackgroundRemover = NotWhite
sys.argv = sys.argv[1:]
sys.path.insert(0, sys.argv[0].rsplit("/", 1)[0])
runpy.run_path(sys.argv[0], run_name="__main__")
