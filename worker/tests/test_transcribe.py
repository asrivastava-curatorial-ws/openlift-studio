"""Speech → Subtitles (transcribe.py) against a faster-whisper stand-in."""

from __future__ import annotations

from pathlib import Path

import pytest

from audio_helpers import calls_of, errors, outputs, progress_monotonic, run, warnings

import sys  # noqa: E402
from conftest import ADAPTERS  # noqa: E402
sys.path.insert(0, str(ADAPTERS))
import _timedtext  # noqa: E402


def models(tmp: Path) -> dict:
    out = {}
    for mid in ("whisper-large-v3-turbo", "whisper-large-v3", "whisper-small"):
        d = tmp / "snap" / mid
        d.mkdir(parents=True, exist_ok=True)
        out[mid] = str(d)
    return out


def media(tmp: Path, name="talk.mp4") -> Path:
    f = tmp / name
    f.write_bytes(b"not decoded by the stand-in")
    return f


def test_subtitles_transcript_and_word_lyrics(tmp_path):
    f = media(tmp_path)
    ev, calls = run(tmp_path, "transcribe", {"language": "auto", "task": "transcribe", "model": "turbo",
                                             "prompt": "Visvesvaraya", "max_chars": 42, "words": True, "vad": True},
                    inputs={"media": [str(f)]}, models=models(tmp_path))
    load = calls_of(calls, "whisper_load")[-1]
    assert load["model"] == "whisper-large-v3-turbo" and load["device"] == "cuda" and load["compute_type"] == "float16"
    # the cuBLAS / cuDNN wheel folders are on the library path when CTranslate2 starts
    assert "nvidia/cublas/lib" in load["ld"] and "nvidia/cudnn/lib" in load["ld"]
    tr = calls_of(calls, "whisper_transcribe")[-1]
    assert tr["language"] is None and tr["initial_prompt"] == "Visvesvaraya" and tr["word_timestamps"] and tr["vad_filter"]
    out = outputs(ev)
    srt = _timedtext.read(out["srt_path"])
    assert all(len(line) <= 52 for c in srt for line in c["text"].split("\n"))     # two balanced lines at most
    assert len(srt) >= 3                                                           # the long sentence was split
    assert srt[0]["start"] == pytest.approx(0.5)
    lrc = Path(out["lrc_path"]).read_text("utf-8")
    assert "<00:00.50>Welcome" in lrc and "यह" in lrc                               # word-timed lyrics
    assert Path(out["txt_path"]).read_text("utf-8").splitlines()[1] == "यह भाप इंजन उन्नीस सौ तेईस में बना था।"
    assert out["subtitle_map"] == {str(f): out["vtt_path"]}
    assert Path(out["vtt_path"]).read_text("utf-8").startswith("WEBVTT\nLanguage: en")
    assert progress_monotonic(ev)


def test_translation_uses_large_v3(tmp_path):
    f = media(tmp_path, "interview.wav")
    ev, calls = run(tmp_path, "transcribe", {"language": "kn", "task": "translate", "model": "turbo", "words": False},
                    inputs={"media": [str(f)]}, models=models(tmp_path))
    assert calls_of(calls, "whisper_load")[-1]["model"] == "whisper-large-v3"
    tr = calls_of(calls, "whisper_transcribe")[-1]
    assert tr["task"] == "translate" and tr["language"] == "kn" and not tr["word_timestamps"]
    assert Path(outputs(ev)["vtt_path"]).read_text("utf-8").startswith("WEBVTT\nLanguage: en")


def test_cpu_fallback_when_the_gpu_libraries_fail(tmp_path):
    f = media(tmp_path)
    ev, calls = run(tmp_path, "transcribe", {"model": "small"}, inputs={"media": [str(f)]}, models=models(tmp_path),
                    env={"FAKE_FAIL": "cuda"})
    assert "CPU" in warnings(ev)
    load = calls_of(calls, "whisper_load")[-1]
    assert load["device"] == "cpu" and load["compute_type"] == "int8" and load["model"] == "whisper-small"


def test_no_gpu_uses_the_cpu_quietly(tmp_path):
    f = media(tmp_path)
    ev, calls = run(tmp_path, "transcribe", {"model": "small"}, inputs={"media": [str(f)]}, models=models(tmp_path),
                    env={"FAKE_CT2_GPUS": "0"})
    assert calls_of(calls, "whisper_load")[-1]["device"] == "cpu" and not warnings(ev)


def test_missing_model_points_to_engines(tmp_path):
    f = media(tmp_path)
    ev, _ = run(tmp_path, "transcribe", {"model": "large-v3"}, inputs={"media": [str(f)]}, models={}, ok=False)
    assert "Engines" in errors(ev)


def test_an_unreadable_file_is_skipped_and_named(tmp_path):
    good, bad = media(tmp_path, "talk.mp4"), media(tmp_path, "broken.mp4")
    ev, _ = run(tmp_path, "transcribe", {"model": "small"}, inputs={"media": [str(bad), str(good)]},
                models=models(tmp_path), env={"FAKE_FAIL": "decode"})
    assert "broken.mp4 could not be transcribed (open() got an unexpected keyword argument" in warnings(ev)
    assert list(outputs(ev)["subtitle_map"]) == [str(good)]


def test_nothing_transcribed_reports_the_first_error(tmp_path):
    bad = media(tmp_path, "broken.mp4")
    ev, _ = run(tmp_path, "transcribe", {"model": "small"}, inputs={"media": [str(bad)]}, models=models(tmp_path),
                env={"FAKE_FAIL": "decode"}, ok=False)
    assert "Nothing was transcribed. First error: broken.mp4: open() got an unexpected keyword argument" in errors(ev)


def test_errors_while_decoding_lazily_are_caught(tmp_path):
    f = media(tmp_path)
    ev, _ = run(tmp_path, "transcribe", {"model": "small"}, inputs={"media": [str(f)]}, models=models(tmp_path),
                env={"FAKE_FAIL": "generate"}, ok=False)
    assert "First error: talk.mp4: Library libcublas.so.12 is not found" in errors(ev)
    assert "Traceback" not in errors(ev)


def test_whisper_env_pins_a_pyav_that_faster_whisper_supports():
    """faster-whisper 1.2.1 calls av.open(..., metadata_errors=...), which PyAV 19 removed; installed
    environments get the pin through top_up (seconds, no rebuild)."""
    import json
    from openlift_worker.manifest import load_manifests
    m = load_manifests()["whisper"]
    assert "av==18.1.1" in m.top_up
    steps = json.dumps([s.model_dump() for s in m.steps])
    assert "faster-whisper==1.2.1" in steps
