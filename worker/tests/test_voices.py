"""My voices (2.3): Clone a voice, narration in a cloned voice (Chatterbox, IndicF5) and the voice changer.

The adapters run for real against stand-ins that mirror the pinned upstream APIs (chatterbox at ab55923c,
IndicF5's remote code, resemble-perth, faster-whisper), so the wiring, consent, provenance and audio handling
are tested here; the models themselves first run in the GPU smoke test (`voices` case).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from audio_helpers import calls_of, errors, outputs, run, warnings
from openlift_worker.jobs import StepError
from openlift_worker.pipelines import CATALOG, clone_engine, tts_engine


def speech_wav(path: Path, seconds: float = 12.0, sr: int = 44100) -> Path:
    t = np.arange(int(seconds * sr)) / sr
    a = 0.3 * np.sin(2 * np.pi * 150 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t))
    sf.write(str(path), a.astype(np.float32), sr)
    return path


def whisper_models(tmp: Path) -> dict:
    d = tmp / "snap" / "whisper-large-v3-turbo"
    d.mkdir(parents=True, exist_ok=True)
    return {"whisper-large-v3-turbo": str(d)}


def clone(tmp: Path, params: dict, seconds: float = 12.0, ok=True, env=None):
    tmp.mkdir(parents=True, exist_ok=True)
    rec = speech_wav(tmp / "curator.wav", seconds)
    voices = tmp / "voices"
    return run(tmp, "voice_clone", {"model": "turbo", "language": "auto", **params}, inputs={"recording": [str(rec)]},
               models=whisper_models(tmp), ok=ok, env=env,
               extra={"paths": {"models": str(tmp / "models"), "voices": str(voices)}})


def make_voice(tmp: Path, vid="curator-kannada", transcript="This engine pulled trains for forty years.") -> Path:
    d = tmp / "voices" / vid
    d.mkdir(parents=True, exist_ok=True)
    speech_wav(d / "reference.wav", 10.0, 24000)
    (d / "voice.json").write_text(json.dumps({
        "name": "Curator", "language": "kn", "transcript": transcript, "speaker": "A. Srivastava",
        "consent": {"basis": "self", "speaker": "A. Srivastava", "statement": "own voice", "confirmed": "2026-12-22T12:00:00"},
        "reference_seconds": 10.0, "created": 1798000000}))
    return d


def chatterbox_models(tmp: Path) -> dict:
    d = tmp / "snap" / "chatterbox"
    d.mkdir(parents=True, exist_ok=True)
    for f in ("ve.pt", "s3gen.pt", "grapheme_mtl_merged_expanded_v1.json", "t3_mtl23ls_v3.safetensors", "conds.pt"):
        (d / f).write_bytes(b"x")
    return {"chatterbox-multilingual": str(d)}


def indicf5_models(tmp: Path, vocos: bool = True) -> dict:
    d = tmp / "snap" / "indicf5"
    (d / "checkpoints").mkdir(parents=True, exist_ok=True)
    for f in ("model.py", "model.safetensors", "config.json", "checkpoints/vocab.txt"):
        (d / f).write_bytes(b"x")
    out = {"indicf5": str(d)}
    if vocos:
        v = tmp / "snap" / "vocos"
        v.mkdir(parents=True, exist_ok=True)
        (v / "config.yaml").write_text("feature_extractor: {}\n")
        (v / "pytorch_model.bin").write_bytes(b"x")
        out["vocos-mel-24khz"] = str(v)
    return out


def voice_spec(tmp: Path) -> dict:
    return {"paths": {"models": str(tmp / "models"), "voices": str(tmp / "voices")}}


# ----------------------------------------------------------------------------- Clone a voice
def test_clone_cuts_the_clearest_speech_and_keeps_consent(tmp_path):
    ev, calls = clone(tmp_path, {"name": "Curator, Kannada", "consent": "self", "speaker": ""})
    out = outputs(ev)
    folder = Path(out["voice_dir"])
    assert folder.parent == tmp_path / "voices" and out["voice_id"].startswith("curator-kannada-")
    meta = json.loads((folder / "voice.json").read_text())
    assert meta["consent"]["basis"] == "self" and meta["speaker"] == "Curator, Kannada"
    assert "chose to have their voice cloned" in meta["consent"]["statement"] and meta["consent"]["confirmed"]
    assert meta["transcript"].startswith("Welcome to the museum") and meta["language"] == "en"
    with wave.open(str(folder / "reference.wav")) as w:
        secs = w.getnframes() / w.getframerate()
        assert w.getframerate() == 24000 and w.getnchannels() == 1
    assert 6.0 <= secs <= 15.5 and abs(meta["reference_seconds"] - round(secs, 2)) < 0.02
    tr = calls_of(calls, "whisper_transcribe")[0]
    assert tr["word_timestamps"] is True and tr["vad_filter"] is True and tr["audio"].startswith("samples[")
    assert {c["sr"] for c in calls_of(calls, "decode_audio")} == {16000, 24000}


def test_clone_refuses_without_consent_or_speaker(tmp_path):
    ev, _ = clone(tmp_path, {"name": "Someone", "consent": ""}, ok=False)
    assert "does not clone a voice without that" in errors(ev)
    ev, _ = clone(tmp_path / "b", {"name": "Guide", "consent": "permission", "speaker": ""}, ok=False)
    assert "Write the name of the person whose voice this is" in errors(ev)
    assert not (tmp_path / "voices").exists() and not (tmp_path / "b" / "voices").exists()


def test_clone_with_permission_names_the_speaker(tmp_path):
    ev, _ = clone(tmp_path, {"name": "Guide (Tamil)", "consent": "permission", "speaker": "R. Lakshmi",
                             "language": "ta"})
    meta = json.loads((Path(outputs(ev)["voice_dir"]) / "voice.json").read_text())
    assert meta["speaker"] == "R. Lakshmi" and meta["consent"]["basis"] == "permission"
    assert meta["consent"]["statement"].startswith("R. Lakshmi, the person speaking") and meta["language"] == "ta"


def test_clone_rejects_a_too_short_recording_and_unreadable_sound(tmp_path):
    ev, _ = clone(tmp_path, {"name": "Short", "consent": "self"}, seconds=2.5, ok=False)
    assert "only 2.5 s long" in errors(ev)
    ev, _ = clone(tmp_path / "b", {"name": "Mute", "consent": "self"}, ok=False, env={"FAKE_FAIL": "nosound"})
    assert "could not be read" in errors(ev)


# ----------------------------------------------------------------------------- narration in a cloned voice
def test_chatterbox_narration_in_a_cloned_voice_with_provenance(tmp_path):
    make_voice(tmp_path)
    ev, calls = run(tmp_path, "tts", {"task": "narration", "engine": "chatterbox", "voice_id": "curator-kannada",
                                      "language": "hi", "tone": "lively", "prompt": "नमस्ते। यह इंजन बहुत पुराना है।",
                                      "name": "welcome", "format": "wav"},
                    models=chatterbox_models(tmp_path), extra=voice_spec(tmp_path))
    load = calls_of(calls, "chatterbox_load")[0]
    assert load["t3_model"] == "v3"
    assert calls_of(calls, "chatterbox_conditionals")[0]["reference"] == "reference.wav"
    gens = calls_of(calls, "chatterbox_generate")
    assert len(gens) == 2 and {g["language_id"] for g in gens} == {"hi"}
    assert gens[0]["exaggeration"] == 0.75 and gens[0]["cfg_weight"] == 0.3            # ‘lively’
    assert len(calls_of(calls, "perth_watermark")) == 2                                # every line watermarked
    speech = Path(outputs(ev)["speech_path"])
    assert speech.name == "welcome.hi.wav" and speech.exists()
    pv = json.loads(speech.with_suffix("").with_suffix(".hi.voice.json").read_text())
    assert pv["voice"] == "Curator" and pv["speaker"] == "A. Srivastava" and pv["consent"]["basis"] == "self"
    assert pv["engine"] == "Chatterbox" and "PerTh" in pv["watermark"]
    assert (speech.parent / "welcome.hi.vtt").exists()


def test_indicf5_speaks_from_the_reference_and_its_transcript(tmp_path):
    make_voice(tmp_path, transcript="ಈ ಉಗಿ ಎಂಜಿನ್ ತುಂಬಾ ಹಳೆಯದು.")
    ev, calls = run(tmp_path, "tts", {"task": "narration", "engine": "indicf5", "voice_id": "curator-kannada",
                                      "language": "kn", "prompt": "ಸುಸ್ವಾಗತ. ಈ ಎಂಜಿನ್ ೧೯೨೩ರಲ್ಲಿ ನಿರ್ಮಿಸಲಾಯಿತು."},
                    models=indicf5_models(tmp_path), extra=voice_spec(tmp_path))
    # 2.3.1 GPU run: its model code's Hub calls failed offline; now they are answered from disk
    assert calls_of(calls, "indicf5_files")[0]["files"] == ["model.safetensors", "vocab.txt", "config.yaml",
                                                            "pytorch_model.bin"]
    gens = calls_of(calls, "indicf5_generate")
    assert len(gens) == 2 and all(g["ref_text"] == "ಈ ಉಗಿ ಎಂಜಿನ್ ತುಂಬಾ ಹಳೆಯದು." for g in gens)
    assert len(calls_of(calls, "perth_watermark")) == 2
    pv = json.loads(next(Path(outputs(ev)["speech_path"]).parent.glob("*.voice.json")).read_text())
    assert pv["engine"] == "IndicF5"


def test_a_missing_or_unsafe_voice_is_refused(tmp_path):
    for vid in ("", "nobody", "../../etc"):
        ev, _ = run(tmp_path / (vid.replace("/", "_") or "empty"), "tts",
                    {"task": "narration", "engine": "chatterbox", "voice_id": vid, "language": "en", "prompt": "Hello."},
                    models=chatterbox_models(tmp_path), extra=voice_spec(tmp_path), ok=False)
        assert "Choose one of My voices" in errors(ev), vid


# ----------------------------------------------------------------------------- voice changer
def stems(tmp: Path, name: str, seconds: float) -> str:
    d = tmp / "stems" / name
    d.mkdir(parents=True, exist_ok=True)
    speech_wav(d / "vocals.wav", seconds, 44100)
    t = np.arange(int(seconds * 44100)) / 44100
    sf.write(str(d / "instrumental.wav"), np.stack([0.1 * np.sin(2 * np.pi * 440 * t)] * 2, axis=1).astype(np.float32), 44100)
    return str(d)


def test_voice_changer_keeps_timing_and_the_background(tmp_path):
    make_voice(tmp_path)
    src = speech_wav(tmp_path / "talk.wav", 45.0)
    ev, calls = run(tmp_path, "voice_convert", {"voice_id": "curator-kannada", "keep_background": True, "format": "wav"},
                    inputs={"song": [str(src)]}, outputs={"stem_dirs": [stems(tmp_path, "talk", 45.0)]},
                    models=chatterbox_models(tmp_path), extra=voice_spec(tmp_path))
    assert calls_of(calls, "s3gen_load") and calls_of(calls, "vc_target")[0]["reference"] == "reference.wav"
    pieces = calls_of(calls, "vc_generate")
    assert len(pieces) >= 3 and all(p["seconds"] <= 20.0 for p in pieces)            # cut at quiet points
    assert abs(sum(p["seconds"] for p in pieces) - 45.0) < 0.01
    out = Path(outputs(ev)["audio_path"])
    a, sr = sf.read(str(out))
    assert sr == 24000 and abs(len(a) / sr - 45.0) < 0.05                             # same length as the source
    pv = json.loads(out.with_name(out.name.replace(".wav", ".voice.json")).read_text())
    assert pv["voice"] == "Curator" and pv["source"] == "talk.wav" and "PerTh" in pv["watermark"]


def test_voice_changer_video_keeps_its_picture(tmp_path):
    import imageio_ffmpeg
    make_voice(tmp_path)
    video = tmp_path / "gallery.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                    "testsrc=size=64x48:rate=10", "-f", "lavfi", "-i", "sine=frequency=300:sample_rate=44100", "-t", "3",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(video)], check=True)
    ev, _ = run(tmp_path, "voice_convert", {"voice_id": "curator-kannada", "keep_background": False, "format": "wav"},
                inputs={"song": [str(video)]}, models=chatterbox_models(tmp_path), extra=voice_spec(tmp_path))
    out = Path(outputs(ev)["video_path"])
    assert out.name == "gallery.curator-kannada.mp4" and out.stat().st_size > 1000
    probe = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-i", str(out)], capture_output=True, text=True)
    assert "Video: h264" in probe.stderr and "Audio: aac" in probe.stderr


def test_voice_changer_without_separated_stems_warns(tmp_path):
    make_voice(tmp_path)
    src = speech_wav(tmp_path / "talk.wav", 5.0)
    ev, _ = run(tmp_path, "voice_convert", {"voice_id": "curator-kannada", "keep_background": True},
                inputs={"song": [str(src)]}, models=chatterbox_models(tmp_path), extra=voice_spec(tmp_path))
    assert "whole sound track is converted" in warnings(ev)


# ----------------------------------------------------------------------------- pipelines, API, storage
def test_engines_by_language():
    assert clone_engine({"language": "kn"}) == "indicf5" and clone_engine({"language": "de"}) == "chatterbox"
    assert clone_engine({"language": "hi"}) == "chatterbox" and clone_engine({"language": "hi", "clone_engine": "indicf5"}) == "indicf5"
    assert tts_engine({"engine": "clone", "language": "ta"}) == "indicf5"
    assert tts_engine({"engine": "auto", "language": "ta"}) == "parler"               # built-in voices unchanged


def test_pipelines_validate_consent_voice_and_language(tmp_path):
    clone_p, tts_p, changer = CATALOG["clone_voice"], CATALOG["text_to_speech"], CATALOG["voice_changer"]
    ok = {"recording": [str(speech_wav(tmp_path / "r.wav", 3.0))]}
    with pytest.raises(StepError, match="without that"):
        clone_p.validate(ok, clone_p.resolve_params({"name": "Curator", "consent": ""}))
    with pytest.raises(StepError, match="name of the person"):
        clone_p.validate(ok, clone_p.resolve_params({"name": "Guide", "consent": "permission"}))
    clone_p.validate(ok, clone_p.resolve_params({"name": "Curator", "consent": "self"}))
    steps = clone_p.build(ok, clone_p.resolve_params({"name": "Curator", "consent": "self"}))
    assert [(s.backend, s.adapter) for s in steps] == [("whisper", "voice_clone")]
    with pytest.raises(StepError, match="Choose one of My voices"):
        tts_p.validate({}, tts_p.resolve_params({"engine": "clone", "prompt": "Hello there", "voice_id": ""}))
    with pytest.raises(StepError, match="not this one"):
        tts_p.validate({}, tts_p.resolve_params({"engine": "clone", "prompt": "Hello there", "voice_id": "v",
                                                 "language": "ur"}))
    p = tts_p.resolve_params({"engine": "clone", "prompt": "Hello there", "voice_id": "v", "language": "kn"})
    step = tts_p.build({}, p)[0]
    assert step.backend == "indicf5" and step.params["engine"] == "indicf5" and step.models == ["indicf5", "vocos-mel-24khz"]
    assert [(s.backend, s.adapter) for s in changer.build({"song": ["/a.mp4"]}, changer.resolve_params(
        {"voice_id": "v"}))] == [("demucs", "stems"), ("chatterbox", "voice_convert")]
    assert [s.backend for s in changer.build({"song": ["/a.wav"]}, changer.resolve_params(
        {"voice_id": "v", "keep_background": False}))] == ["chatterbox"]


def test_voices_api_lists_renames_and_deletes(tmp_path):
    from fastapi.testclient import TestClient

    from conftest import ADAPTERS
    from openlift_worker.server import build_context, create_app
    ctx = build_context(tmp_path / "data", ADAPTERS, "tok", uv=shutil.which("uv"), start_engine=False)
    h = {"X-OpenLift-Token": "tok"}
    with TestClient(create_app(ctx)) as c:
        assert c.get("/api/voices", headers=h).json() == []
        make_voice(ctx.paths.storage)                        # <storage>/voices/curator-kannada
        (ctx.paths.voices / "broken").mkdir()                # no voice.json: not listed
        vs = c.get("/api/voices", headers=h).json()
        assert [v["id"] for v in vs] == ["curator-kannada"] and vs[0]["reference"].endswith("reference.wav")
        r = c.patch("/api/voices/curator-kannada", json={"name": "Curator (Kannada)", "speaker": "someone else"}, headers=h)
        assert r.json()["name"] == "Curator (Kannada)" and r.json()["speaker"] == "A. Srivastava"   # consent fields are fixed
        assert c.delete("/api/voices/..%2F..%2Fetc", headers=h).status_code == 404
        assert c.delete("/api/voices/curator-kannada", headers=h).json() == {"ok": True}
        assert c.get("/api/voices", headers=h).json() == [] and c.get("/api/voices").status_code == 401


def test_voices_move_with_the_storage_folder(tmp_path):
    from openlift_worker import storage
    from openlift_worker.paths import AppPaths
    paths = AppPaths(tmp_path / "data").ensure()
    make_voice(paths.storage)
    items = storage._storage_items(paths, tmp_path / "elsewhere", tools=True, include_jobs=False, exclude_jobs=set())
    assert any(i.category == "voices" and i.dst == tmp_path / "elsewhere" / "voices" for i in items)


def test_indicf5_without_its_vocoder_says_so(tmp_path):
    make_voice(tmp_path, transcript="ಈ ಉಗಿ ಎಂಜಿನ್ ತುಂಬಾ ಹಳೆಯದು.")
    ev, _ = run(tmp_path, "tts", {"task": "narration", "engine": "indicf5", "voice_id": "curator-kannada",
                                  "language": "kn", "prompt": "ಸುಸ್ವಾಗತ."},
                models=indicf5_models(tmp_path, vocos=False), extra=voice_spec(tmp_path), ok=False)
    assert "IndicF5's vocoder (Vocos) is not downloaded" in errors(ev)


def test_unanswered_hub_calls_still_fail_offline(tmp_path):
    """The redirect only answers files that are on disk; anything else still goes to the (offline) Hub."""
    import os
    import subprocess
    import sys

    from conftest import ADAPTERS
    snap = indicf5_models(tmp_path)
    code = ("import sys; sys.path.insert(0, %r); import tts; tts.answer_hub_from_disk({'charactr/vocos-mel-24khz': %r})\n"
            "from huggingface_hub import hf_hub_download as h\n"
            "print(h('charactr/vocos-mel-24khz', 'config.yaml'))\n"
            "try:\n    h('charactr/vocos-mel-24khz', 'missing.bin')\nexcept Exception as e:\n    print('offline', type(e).__name__)\n"
            % (str(ADAPTERS), snap["vocos-mel-24khz"]))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env={**os.environ, "HF_HUB_OFFLINE": "1", "HF_HOME": str(tmp_path / "hf")})
    lines = r.stdout.strip().splitlines()
    assert lines[0].endswith("vocos/config.yaml") and lines[1].startswith("offline "), r.stdout + r.stderr
