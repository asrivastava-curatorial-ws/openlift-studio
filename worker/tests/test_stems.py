"""Song → Stems (stems.py) with the real Demucs library and an untrained model of the same architecture, saved
in the layout of Demucs' Hugging Face repositories (<name>.yaml + <signature>.safetensors). Needs a Python with
Demucs 4.1 and PyTorch: OPENLIFT_TEST_DEMUCS_PY."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from audio_helpers import errors, outputs, progress_monotonic, run

PY = os.environ.get("OPENLIFT_TEST_DEMUCS_PY")
pytestmark = pytest.mark.skipif(not PY, reason="no Demucs environment (OPENLIFT_TEST_DEMUCS_PY)")
sf = pytest.importorskip("soundfile")

MAKE = """
import json, sys, torch
from safetensors.torch import save_file
from demucs.htdemucs import HTDemucs
torch.manual_seed(0)
m = HTDemucs(sources=["drums", "bass", "other", "vocals"], channels=8, t_layers=1)
args, kwargs = m._init_args_kwargs
save_file({k: v.contiguous() for k, v in m.state_dict().items()}, sys.argv[1] + "/abc12345.safetensors",
          metadata={"klass": "demucs.htdemucs.HTDemucs", "args": json.dumps(list(args)), "kwargs": json.dumps(kwargs)})
open(sys.argv[1] + "/htdemucs.yaml", "w").write("models: ['abc12345']\\n")
"""


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    d = tmp_path_factory.mktemp("htdemucs")
    subprocess.run([PY, "-c", MAKE, str(d)], check=True, capture_output=True, timeout=300)
    return d


def test_separates_into_stems_and_instrumental(tmp_path, model):
    sr = 44100
    t = np.arange(sr * 6) / sr
    song = np.stack([0.2 * np.sin(2 * np.pi * 220 * t), 0.2 * np.sin(2 * np.pi * 330 * t)], axis=1).astype(np.float32)
    sf.write(str(tmp_path / "song.wav"), song, sr)
    ev, _ = run(tmp_path, "stems", {"model": "htdemucs", "format": "flac", "shifts": 1, "overlap": 0.25},
                inputs={"song": [str(tmp_path / "song.wav")]}, models={"htdemucs": str(model)}, python=PY,
                pythonpath="", env={"FAKE_CUDA": "0"})
    out = outputs(ev)
    folder = Path(out["stems_dir"])
    parts = {s: sf.read(str(folder / f"{s}.flac"))[0] for s in ("drums", "bass", "other", "vocals")}
    inst = sf.read(str(folder / "instrumental.flac"))[0]
    assert all(len(p) == len(song) for p in parts.values())
    assert np.abs(inst + parts["vocals"] - sum(parts.values())).max() < 1e-3   # instrumental = all but the voice
    assert progress_monotonic(ev)


def test_missing_model(tmp_path):
    f = tmp_path / "a.wav"
    sf.write(str(f), np.zeros((4410, 2), np.float32), 44100)
    ev, _ = run(tmp_path, "stems", {"model": "htdemucs_6s"}, inputs={"song": [str(f)]}, models={}, python=PY,
                pythonpath="", ok=False)
    assert "Engines" in errors(ev)
