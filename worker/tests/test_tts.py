"""Narration (tts.py) with stand-ins for Kokoro and Indic Parler-TTS, plus a real Kokoro run when a Kokoro
environment and its model files are available (OPENLIFT_TEST_KOKORO_PY, OPENLIFT_TEST_KOKORO_MODELS)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from audio_helpers import calls_of, errors, outputs, progress_monotonic, run, warnings

sf = pytest.importorskip("soundfile")
pytest.importorskip("pyloudnorm")
import sys  # noqa: E402
from conftest import ADAPTERS  # noqa: E402
sys.path.insert(0, str(ADAPTERS))
import _timedtext  # noqa: E402

SCRIPT = ("Welcome to the Visvesvaraya Industrial and Technological Museum. This engine was built in 1923.\n\n"
          "It pulled trains for forty years!")


def kokoro_models(tmp: Path) -> None:
    d = tmp / "models" / "kokoro"
    d.mkdir(parents=True, exist_ok=True)
    (d / "kokoro-v1.0.onnx").write_bytes(b"onnx")
    (d / "voices-v1.0.bin").write_bytes(b"voices")


def parler_models(tmp: Path) -> dict:
    a, b = tmp / "snap" / "parler", tmp / "snap" / "t5"
    a.mkdir(parents=True, exist_ok=True)
    b.mkdir(parents=True, exist_ok=True)
    return {"indic-parler-tts": str(a), "flan-t5-large-tokenizer": str(b)}


def test_kokoro_narration_sentences_captions_and_loudness(tmp_path):
    kokoro_models(tmp_path)
    ev, calls = run(tmp_path, "tts", {"task": "narration", "engine": "kokoro", "prompt": SCRIPT, "language": "en",
                                      "voice": "male", "speed": 1.1, "pause": 0.4, "name": "intro", "format": "wav",
                                      "kiosk": True, "seed": 0})
    out = outputs(ev)
    wav = Path(out["speech_path"])
    assert wav.name == "intro.en.wav"
    said = calls_of(calls, "kokoro_create")
    assert [c["text"] for c in said] == ["Welcome to the Visvesvaraya Industrial and Technological Museum.",
                                         "This engine was built in 1923.", "It pulled trains for forty years!"]
    assert {c["voice"] for c in said} == {"am_michael"} and {c["lang"] for c in said} == {"en-us"}
    assert said[0]["speed"] == pytest.approx(1.1)
    x, sr = sf.read(str(wav))
    assert sr == 24000
    cues = _timedtext.read(wav.with_suffix(".vtt"))
    assert len(cues) == 3
    # every caption covers sound, every gap between captions is silent, and the paragraph break is longer
    for c in cues:
        seg = x[int(c["start"] * sr) + 50: int(c["end"] * sr) - 50]
        assert np.abs(seg).max() > 0.05
    gaps = [(a["end"], b["start"]) for a, b in zip(cues, cues[1:])]
    for a, b in gaps:
        assert np.abs(x[int(a * sr) + 50: int(b * sr) - 50]).max() < 1e-4
    assert gaps[1][1] - gaps[1][0] > 2 * (gaps[0][1] - gaps[0][0])
    import pyloudnorm
    assert pyloudnorm.Meter(sr).integrated_loudness(x) == pytest.approx(-16.0, abs=0.5)
    for ext in ("srt", "lrc", "txt"):
        assert wav.with_suffix(f".{ext}").exists()
    assert progress_monotonic(ev)


def test_kokoro_hindi_voice_and_mp3(tmp_path):
    kokoro_models(tmp_path)
    ev, calls = run(tmp_path, "tts", {"task": "narration", "engine": "kokoro", "prompt": "आपका स्वागत है। यह इंजन पुराना है।",
                                      "language": "hi", "voice": "female", "name": "intro", "format": "mp3"})
    said = calls_of(calls, "kokoro_create")
    assert [c["voice"] for c in said] == ["hf_alpha", "hf_alpha"] and said[0]["lang"] == "hi"
    assert Path(outputs(ev)["speech_path"]).name == "intro.hi.mp3"


def test_kokoro_needs_its_files(tmp_path):
    ev, _ = run(tmp_path, "tts", {"task": "narration", "engine": "kokoro", "prompt": "Hello.", "language": "en"}, ok=False)
    assert "Engines" in errors(ev)


def test_parler_named_speaker_description_and_rate(tmp_path):
    ms = parler_models(tmp_path)
    ev, calls = run(tmp_path, "tts", {"task": "narration", "engine": "parler", "prompt": "ನಮಸ್ಕಾರ. ಇದು ಹಳೆಯ ಎಂಜಿನ್.",
                                      "language": "kn", "voice": "male", "tone": "calm", "speed": 0.85, "seed": 5,
                                      "name": "intro", "format": "flac"}, models=ms, env={"FAKE_CUDA": "1"})
    toks = calls_of(calls, "tokenize")
    descriptions = [c["text"] for c in toks if c["tokenizer"] == "t5"]
    assert descriptions and all(d.startswith("Suresh speaks in a calm") and "slow pace" in d for d in descriptions)
    prompts = [c["text"] for c in toks if c["tokenizer"] == "parler"]
    assert prompts == ["ನಮಸ್ಕಾರ.", "ಇದು ಹಳೆಯ ಎಂಜಿನ್."]
    assert {c["seed"] for c in calls_of(calls, "set_seed")} == {5}
    assert calls_of(calls, "parler_load")[0]["dtype"] == "bfloat16" and calls_of(calls, "parler_to")[0]["device"] == "cuda"
    x, sr = sf.read(outputs(ev)["speech_path"])
    assert sr == 44100 and Path(outputs(ev)["speech_path"]).name == "intro.kn.flac"


def test_parler_on_cpu_warns_and_unnamed_voice(tmp_path):
    ms = parler_models(tmp_path)
    ev, calls = run(tmp_path, "tts", {"task": "narration", "engine": "parler", "prompt": "ତୁମକୁ ସ୍ୱାଗତ।",
                                      "language": "or", "voice": "female"}, models=ms, env={"FAKE_CUDA": "0"})
    assert "CPU" in warnings(ev)
    d = [c["text"] for c in calls_of(calls, "tokenize") if c["tokenizer"] == "t5"][0]
    assert d.startswith("A female speaker speaks in a warm")
    assert calls_of(calls, "parler_load")[0]["dtype"] == "float32"


def test_parler_gated_download_hint(tmp_path):
    ev, _ = run(tmp_path, "tts", {"task": "narration", "engine": "parler", "prompt": "Hello.", "language": "en"}, ok=False)
    assert "token" in errors(ev)


def test_exhibit_narration_speaks_only_what_has_no_recording(tmp_path):
    kokoro_models(tmp_path)
    model = tmp_path / "lamp.glb"
    model.write_bytes(b"glb")
    rec = tmp_path / "intro.hi.mp3"
    rec.write_bytes(b"mp3")
    ann = {str(model): {"hotspots": [
        {"id": "spout", "title": {"en": "The spout", "hi": "टोंटी"}, "text": {"en": "Oil flowed out here."},
         "audio": {"hi": "/x/recorded.hi.mp3"}},
        {"title": {"kn": "ಬತ್ತಿ"}}]}}
    ev, calls = run(tmp_path, "tts", {"task": "exhibit", "engine": "kokoro", "languages": "en+hi+kn",
                                      "default_language": "en", "narrate_voice": "male", "title_en": "Bronze lamp",
                                      "text_en": "Made in Kalaburagi.", "title_hi": "कांस्य दीपक", "title_kn": "ಕಂಚಿನ ದೀಪ"},
                    inputs={"model": [str(model)], "audio": [str(rec)]}, extra={"annotations": ann})
    said = [c["text"] for c in calls_of(calls, "kokoro_create")]
    assert said == ["Bronze lamp.", "Made in Kalaburagi.", "The spout.", "Oil flowed out here."]
    assert {c["voice"] for c in calls_of(calls, "kokoro_create")} == {"am_michael"}
    assert "Kannada" in warnings(ev)                      # Kokoro cannot speak the Kannada texts
    m = json.loads(Path(outputs(ev)["narration_map"]).read_text())
    assert set(m["intro"]) == {"en"} and set(m["hotspots"]["spout"]) == {"en"}
    assert all(Path(p).exists() for p in [*m["intro"].values(), *m["hotspots"]["spout"].values()])


@pytest.mark.skipif(not (os.environ.get("OPENLIFT_TEST_KOKORO_PY") and os.environ.get("OPENLIFT_TEST_KOKORO_MODELS")),
                    reason="no Kokoro environment with model files (OPENLIFT_TEST_KOKORO_PY, OPENLIFT_TEST_KOKORO_MODELS)")
def test_real_kokoro_english_and_hindi(tmp_path):
    (tmp_path / "models").symlink_to(Path(os.environ["OPENLIFT_TEST_KOKORO_MODELS"]))
    for lang, text in (("en", "Welcome to the museum. Enjoy your visit."), ("hi", "संग्रहालय में आपका स्वागत है।")):
        ev, _ = run(tmp_path, "tts", {"task": "narration", "engine": "kokoro", "prompt": text, "language": lang,
                                      "voice": "female", "name": "real", "format": "wav"},
                    python=os.environ["OPENLIFT_TEST_KOKORO_PY"], pythonpath="", name=f"real-{lang}")
        x, sr = sf.read(outputs(ev)["speech_path"])
        assert sr == 24000 and len(x) / sr > 1.0 and np.abs(x).max() > 0.1
