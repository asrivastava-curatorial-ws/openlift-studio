"""The audio suite's tools in the catalogue: engines chosen per language, steps, requirements, inputs."""

from __future__ import annotations

from pathlib import Path

import pytest

from openlift_worker.jobs import StepError
from openlift_worker.manifest import load_manifests
from openlift_worker.pipelines import CATALOG, classify, tts_engine

AUDIO = ["text_to_song", "song_edit", "text_to_speech", "transcribe", "stems", "audio_finish", "audio_mix",
         "lyric_video", "sound_effects", "learn_style"]


def test_audio_tools_are_listed_and_their_engines_exist():
    engines = load_manifests()
    for pid in AUDIO:
        p = CATALOG[pid]
        assert p.workspace == "audio" and p.group == "Audio"
        params = p.resolve_params({"prompt": "x" * 20, "name": "Style"})
        for backend, models in p.requirements({}, params):
            assert backend in engines, (pid, backend)
            ids = {m.id for m in engines[backend].models}
            assert set(models) <= ids, (pid, backend, models)


@pytest.mark.parametrize("lang,engine,choice,accent", [
    ("kn", "parler", "auto", "indian"), ("ta", "parler", "kokoro", "indian"), ("fr", "kokoro", "auto", "indian"),
    ("en", "parler", "auto", "indian"), ("en", "kokoro", "auto", "american"), ("hi", "parler", "auto", "indian"),
    ("hi", "kokoro", "kokoro", "indian"), ("en-gb", "kokoro", "parler", "indian")])
def test_tts_engine_by_language(lang, engine, choice, accent):
    assert tts_engine({"language": lang, "engine": choice, "accent": accent}) == engine


def test_tts_validation_rejects_a_language_the_engine_cannot_speak():
    p = CATALOG["text_to_speech"]
    with pytest.raises(StepError):
        p.validate({}, p.resolve_params({"prompt": "Hello there", "language": "kn", "engine": "kokoro"}))
    p.validate({}, p.resolve_params({"prompt": "Hello there", "language": "kn", "engine": "auto"}))
    steps = p.build({}, p.resolve_params({"prompt": "Hello", "language": "kn"}))
    assert [(s.backend, s.adapter, s.models) for s in steps] == [("parler", "tts", ["indic-parler-tts", "flan-t5-large-tokenizer"])]


def test_transcribe_adds_a_caption_step_for_videos(tmp_path):
    v = tmp_path / "talk.mp4"
    v.write_bytes(b"x")
    p = CATALOG["transcribe"]
    params = p.resolve_params({"burn_in": True, "task": "translate", "model": "turbo"})
    steps = p.build({"media": [str(v)]}, params)
    assert [s.adapter for s in steps] == ["transcribe", "lyric_video"] and steps[0].models == ["whisper-large-v3"]
    assert steps[1].params["source_output"] == "subtitle_map"
    a = tmp_path / "talk.wav"
    a.write_bytes(b"x")
    assert [s.adapter for s in p.build({"media": [str(a)]}, params)] == ["transcribe"]


def test_exhibit_narration_step_and_learn_style_test_song(tmp_path):
    e = CATALOG["exhibit_package"]
    steps = e.build({"model": [str(tmp_path / "m.glb")]}, e.resolve_params({"narrate": "parler", "prepare": False}))
    assert [s.id for s in steps] == ["narrate", "package"] and steps[0].backend == "parler"
    assert steps[0].params == {"task": "exhibit", "engine": "parler"}
    ls = CATALOG["learn_style"]
    steps = ls.build({}, ls.resolve_params({"name": "VITM", "test_song": True}))
    assert [s.adapter for s in steps] == ["learn_style", "song"] and steps[1].params["style_output"] == "style_dir"


def test_lyric_video_needs_timed_lyrics(tmp_path):
    p = CATALOG["lyric_video"]
    song = tmp_path / "song.wav"
    song.write_bytes(b"x")
    with pytest.raises(StepError):
        p.validate({"song": [str(song)]}, p.resolve_params({}))
    song.with_suffix(".lrc").write_text("[00:01.00]hi\n")
    p.validate({"song": [str(song)]}, p.resolve_params({}))
    assert classify(song.with_suffix(".lrc")) == "subtitles"


def test_mix_needs_music_or_video(tmp_path):
    p = CATALOG["audio_mix"]
    v = tmp_path / "voice.wav"
    v.write_bytes(b"x")
    with pytest.raises(StepError):
        p.validate({"voice": [str(v)]}, p.resolve_params({}))


def test_sound_effects_needs_a_description_without_video(tmp_path):
    p = CATALOG["sound_effects"]
    with pytest.raises(StepError):
        p.validate({}, p.resolve_params({"prompt": ""}))
    v = tmp_path / "clip.mp4"
    v.write_bytes(b"x")
    p.validate({"video": [str(v)]}, p.resolve_params({"prompt": ""}))


def test_new_engines_have_licence_classes_and_platforms():
    m = load_manifests()
    assert m["mmaudio"].licence_class == "non-commercial" and m["demucs"].licence_class == "unverified"
    for eid in ("audiotools", "kokoro", "parler", "whisper"):
        assert m[eid].licence_class == "foss"
    assert set(m["audiotools"].platforms) == {"linux", "windows", "macos"}
    assert any(mm.gated for mm in m["parler"].models)
    for eid in ("kokoro", "mmaudio"):
        for mm in m[eid].models:
            if mm.kind == "adapter":
                assert mm.adapter == "fetch_url" and (mm.adapter_args.get("sha256") or mm.adapter_args.get("md5"))
    assert Path(__file__).resolve().parents[2].joinpath("adapters", "fetch_url.py").is_file()
