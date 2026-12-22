"""Text / Video → Sound effects (sound_effects.py) against an MMAudio stand-in, and its piece-joining maths."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from audio_helpers import calls_of, errors, outputs, progress_monotonic, run
from conftest import ADAPTERS

sf = pytest.importorskip("soundfile")
imageio_ffmpeg = pytest.importorskip("imageio_ffmpeg")
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
sys.path.insert(0, str(ADAPTERS))
import sound_effects  # noqa: E402


def models(tmp: Path) -> dict:
    snap = tmp / "snap" / "mmaudio"
    (snap / "weights").mkdir(parents=True, exist_ok=True)
    (snap / "weights" / "mmaudio_large_44k_v2.pth").write_bytes(b"w")
    files = tmp / "models" / "mmaudio"
    files.mkdir(parents=True, exist_ok=True)
    for f in ("v1-44.pth", "synchformer_state_dict.pth"):
        (files / f).write_bytes(b"w")
    other = {k: str(tmp / "snap" / k) for k in ("dfn5b-clip", "bigvgan-v2-44k")}
    for v in other.values():
        Path(v).mkdir(parents=True, exist_ok=True)
    return {"mmaudio-large-44k-v2": str(snap), "mmaudio-vae-44k": str(files), "mmaudio-synchformer": str(files), **other}


def video(tmp: Path, seconds: float) -> Path:
    v = tmp / f"silent-{seconds:g}.mp4"
    subprocess.run([FFMPEG, "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=25",
                    "-t", str(seconds), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(v)], check=True)
    return v


def test_pieces_cover_long_clips_with_overlaps():
    assert sound_effects.pieces(8.0) == [(0.0, 8.0)]
    p = sound_effects.pieces(20.0)
    assert p[0] == (0.0, 8.0) and p[-1] == (12.0, 8.0)
    for (a, la), (b, _) in zip(p, p[1:]):
        assert b < a + la                                   # every join overlaps
    sr = 1000
    parts = [(s, np.ones(int(l * sr), np.float32)) for s, l in p]
    joined = sound_effects.join(parts, sr, 20.0)
    assert len(joined) == 20000 and np.allclose(joined, 1.0, atol=1e-5)   # crossfades keep a steady level


def test_text_to_sound_versions_and_loop(tmp_path):
    ev, calls = run(tmp_path, "sound_effects", {"prompt": "heavy rain on a tin roof", "negative": "music",
                                                "duration": 6.0, "variants": 2, "loop": True, "format": "wav",
                                                "steps": 25, "cfg": 4.5, "seed": 11}, models=models(tmp_path))
    g = calls_of(calls, "generate")
    assert len(g) == 1 and g[0]["batch"] == 2 and g[0]["text"] == "heavy rain on a tin roof" and not g[0]["video"]
    assert g[0]["negative"] == "music" and g[0]["steps"] == 25
    assert calls_of(calls, "torch_seed")[-1]["seed"] == 11
    assert calls_of(calls, "features")[0]["mode"] == "44k" and calls_of(calls, "get_my_mmaudio")[0]["name"] == "large_44k_v2"
    paths = [Path(p) for p in outputs(ev)["sound_paths"]]
    assert [p.name for p in paths] == ["heavy-rain-on-a-tin-roof-1.wav", "heavy-rain-on-a-tin-roof-2.wav"]
    x, sr = sf.read(str(paths[0]))
    assert sr == 44100 and abs(len(x) / sr - (6.0 - 1.5)) < 0.05      # a loop is one blend shorter
    assert progress_monotonic(ev)


def test_long_video_is_scored_in_pieces_and_muxed(tmp_path):
    v = video(tmp_path, 19.0)
    ev, calls = run(tmp_path, "sound_effects", {"prompt": "", "variants": 1, "format": "wav", "seed": 3,
                                                "video_sound": "replace"}, inputs={"video": [str(v)]},
                    models=models(tmp_path))
    loads = calls_of(calls, "load_video")
    assert len(loads) == 3 and all(abs(c["got"] - 8.0) < 0.1 for c in loads)
    out = outputs(ev)
    x, sr = sf.read(out["sound_path"])
    assert abs(len(x) / sr - 19.0) < 0.05
    probe = subprocess.run([FFMPEG, "-i", out["video_path"]], capture_output=True, text=True).stderr
    assert "Duration: 00:00:19" in probe and "Audio: aac" in probe


def test_short_video_single_pass(tmp_path):
    v = video(tmp_path, 5.0)
    ev, calls = run(tmp_path, "sound_effects", {"prompt": "footsteps", "variants": 1}, inputs={"video": [str(v)]},
                    models=models(tmp_path))
    g = calls_of(calls, "generate")
    assert len(g) == 1 and g[0]["video"] and g[0]["video_batch"] == 1


def test_needs_gpu_and_weights(tmp_path):
    ev, _ = run(tmp_path, "sound_effects", {"prompt": "thunder"}, models={}, ok=False)
    assert "Engines" in errors(ev)
    ev, _ = run(tmp_path, "sound_effects", {"prompt": "thunder"}, models=models(tmp_path), env={"FAKE_CUDA": "0"},
                ok=False, name="nogpu")
    assert "GPU" in errors(ev)
