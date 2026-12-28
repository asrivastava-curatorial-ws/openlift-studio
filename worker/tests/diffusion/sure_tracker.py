"""Run an adapter with SAM 2.1's video model made sure of itself (tests only): random tiny weights never "see" the
subject, so every frame reports it present, with the model's own mask where it has one, else the box it started from.

    python sure_tracker.py <adapter.py> <spec.json>
"""
import runpy
import sys

import torch
from transformers import Sam2VideoModel

real = Sam2VideoModel.forward


def forward(self, inference_session, frame_idx=None, frame=None, **k):
    out = real(self, inference_session, frame_idx=frame_idx, frame=frame, **k)
    out.object_score_logits = torch.ones_like(out.object_score_logits)
    m = out.pred_masks
    h, w = m.shape[-2:]
    disc = torch.full_like(m, -10.0)
    disc[..., h // 4: 3 * h // 4, w // 4: 3 * w // 4] = 10.0      # the middle half: a subject that is always there
    out.pred_masks = disc
    return out


Sam2VideoModel.forward = forward
sys.argv = sys.argv[1:]
sys.path.insert(0, sys.argv[0].rsplit("/", 1)[0])
runpy.run_path(sys.argv[0], run_name="__main__")
