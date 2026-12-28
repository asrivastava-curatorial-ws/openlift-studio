"""Text → Song and Song editing (ACE-Step 1.5).

The adapter runs against a stand-in for ACE-Step (tests/fake_acestep) whose dataclasses carry upstream's exact
field names at the pinned commit, so the arguments, files and fall-backs are checked without a GPU or the weights.
The GPU smoke test (`song` case) makes real songs.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import wave
from pathlib import Path

import pytest

from openlift_worker.jobs import StepError
from openlift_worker.manifest import load_manifests
from openlift_worker.pipelines import CATALOG, SONG_LANGS

from conftest import ADAPTERS

FAKE = Path(__file__).resolve().parent / "fake_acestep"
# acestep/constants.py VALID_LANGUAGES at the pinned commit (2e59c9d)
UPSTREAM_LANGS = {"ar", "az", "bg", "bn", "ca", "cs", "da", "de", "el", "en", "es", "fa", "fi", "fr", "he", "hi", "hr",
                  "ht", "hu", "id", "is", "it", "ja", "ko", "la", "lt", "ms", "ne", "nl", "no", "pa", "pl", "pt", "ro",
                  "ru", "sa", "sk", "sr", "sv", "sw", "ta", "te", "th", "tl", "tr", "uk", "ur", "vi", "yue", "zh",
                  "unknown"}


def snapshot(root: Path, parts: dict[str, list[str]], blobs: Path) -> Path:
    """A Hugging Face-style snapshot: files are links into blobs/, like the real cache."""
    for part, files in parts.items():
        d = root / part if part else root
        d.mkdir(parents=True, exist_ok=True)
        for fn in files:
            blob = blobs / f"{root.name}-{part}-{fn}".replace("/", "_")
            blob.parent.mkdir(parents=True, exist_ok=True)
            size = (2 << 20) if fn.endswith(".safetensors") else 64
            blob.write_bytes(b"\0" * size if fn.endswith(".safetensors") else f"original {fn}\n".encode())
            os.symlink(blob, d / fn)
    return root


def models(tmp: Path, xl=False, small=False, sft=False, large=False) -> dict[str, str]:
    blobs = tmp / "hf" / "blobs"
    main = snapshot(tmp / "hf" / "main", {
        "acestep-v15-turbo": ["config.json", "model.safetensors", "modeling_acestep.py"],
        "vae": ["config.json", "diffusion_pytorch_model.safetensors"],
        "Qwen3-Embedding-0.6B": ["config.json", "model.safetensors", "tokenizer.json"],
        "acestep-5Hz-lm-1.7B": ["config.json", "model.safetensors"],
        "": ["README.md"]}, blobs)
    out = {"acestep-main": str(main)}
    if sft:
        out["acestep-xl-sft"] = str(snapshot(tmp / "hf" / "sft", {"": ["config.json", "model.safetensors"]}, blobs))
    if large:
        out["acestep-lm-4b"] = str(snapshot(tmp / "hf" / "lm4", {"": ["config.json", "model.safetensors"]}, blobs))
    if xl:
        out["acestep-xl-turbo"] = str(snapshot(tmp / "hf" / "xl", {"": ["config.json", "model.safetensors"]}, blobs))
    if small:
        out["acestep-lm-0.6b"] = str(snapshot(tmp / "hf" / "lm06", {"": ["config.json", "model.safetensors"]}, blobs))
    return out


def run_song(tmp: Path, params: dict, ms: dict, inputs: dict | None = None, env: dict | None = None, ok=True, name="job",
             given: dict | None = None):
    job = tmp / name
    step = job / "steps" / "compose"
    step.mkdir(parents=True, exist_ok=True)
    log = tmp / f"{name}.calls.jsonl"
    spec = {"job_id": name, "step_id": "compose", "job_dir": str(job), "step_dir": str(step), "inputs": inputs or {},
            "params": params, "outputs": given or {}, "models": ms, "paths": {"models": str(tmp / "models")}}
    (step / "spec.json").write_text(json.dumps(spec))
    r = subprocess.run([sys.executable, "-u", str(ADAPTERS / "song.py"), str(step / "spec.json")], capture_output=True,
                       text=True, timeout=300, cwd=str(step),
                       env={**os.environ, "PYTHONPATH": str(FAKE), "FAKE_ACESTEP_LOG": str(log), **(env or {})})
    events = [json.loads(line[5:]) for line in r.stdout.splitlines() if line.startswith("@@OL ")]
    if ok:
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    else:
        assert r.returncode != 0, r.stdout[-2000:]
    calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    return events, calls


def call(calls, name):
    found = [c for c in calls if c["call"] == name]
    return found[-1] if found else None


def outputs(events):
    return {e["key"]: e["value"] for e in events if e["type"] == "output"}


def errors(events):
    return " ".join(e.get("message", "") for e in events if e["type"] == "error")


def warnings(events):
    return " ".join(e.get("message", "") for e in events if e["type"] == "warning")


BASE = {"task": "text2music", "mode": "lyrics", "prompt": "warm acoustic folk, soft female vocals",
        "lyrics": "[Verse]\nTwinkle above the hills\n[Chorus]\nSleep now, little one", "language": "hi",
        "duration": 0, "variants": 2, "model": "turbo", "format": "wav", "seed": 7, "planner": "auto",
        "creativity": 0.85, "timings": True, "bpm": 0, "key": "", "time_signature": "auto", "fade_in": 0, "fade_out": 2.0}


# ----------------------------------------------------------------------------- text → song
def test_song_from_lyrics_files_arguments_and_model_folder(tmp_path):
    ms = models(tmp_path)
    events, calls = run_song(tmp_path, dict(BASE), ms)
    out = outputs(events)
    songs = [Path(p) for p in out["song_paths"]]
    assert len(songs) == 2 and all(s.exists() and s.suffix == ".wav" for s in songs)
    for n, s in enumerate(songs):
        meta = json.loads(s.with_suffix(".json").read_text())
        assert meta["seed"] == 7 + n and meta["vocal_language"] == "hi" and meta["lyrics"].startswith("[Verse]")
        assert meta["bpm"] == 96 and meta["keyscale"] == "A minor"           # the planner's choices are recorded
        assert meta["planner"] == "acestep-5Hz-lm-1.7B (vllm)" and meta["model"] == "acestep-v15-turbo"
        # ACE-Step's own repaint cache reads this sidecar and the latents beside it
        assert (s.parent / meta["repaint_source_latents_file"]).exists()
        assert s.with_suffix(".lrc").read_text().startswith("[00:00.50]")
    arts = [e for e in events if e["type"] == "artifact"]
    assert [a["kind"] for a in arts] == ["audio", "audio", "file"] and arts[0]["label"] == "Song 1 · 0:02 · clearest words (50%) · seed 7"
    prog = [e["fraction"] for e in events if e["type"] == "progress"]
    assert prog == sorted(prog) and prog[-1] == 1.0

    gp = call(calls, "generate_music")["params"]
    cfg = call(calls, "generate_music")["config"]
    assert gp["shift"] == 3.0 and gp["inference_steps"] == 8 and gp["thinking"] is True and gp["vocal_language"] == "hi"
    assert gp["duration"] == -1.0 and gp["bpm"] is None and gp["fade_out_duration"] == 2.0 and gp["task_type"] == "text2music"
    assert cfg["seeds"] == [7, 8] and cfg["use_random_seed"] is False and cfg["audio_format"] == "wav"
    init = call(calls, "initialize_service")
    assert init["config_path"] == "acestep-v15-turbo" and init["quantization"] is None and init["hf_offline"] == "1"
    assert init["offload_to_cpu"] is True and init["offload_dit_to_cpu"] is False   # ACE-Step's 12–16 GB defaults
    lm = call(calls, "llm_initialize")
    assert lm["lm_model_path"] == "acestep-5Hz-lm-1.7B" and lm["backend"] == "vllm"
    lrc = [c for c in calls if c["call"] == "get_lyric_timestamp"]
    assert len(lrc) == 2 and all(c["rows"] == 1 and c["vocal_language"] == "hi" for c in lrc)

    # the checkpoints folder: weights linked to the download, everything else a real copy, downloads untouched
    ckpt = Path(init["checkpoints_dir"])
    w = ckpt / "acestep-v15-turbo" / "model.safetensors"
    assert w.is_symlink() and Path(os.path.realpath(w)) == Path(os.path.realpath(Path(ms["acestep-main"]) / "acestep-v15-turbo" / "model.safetensors"))
    code = ckpt / "acestep-v15-turbo" / "modeling_acestep.py"
    assert not code.is_symlink() and code.read_text() == "# synced by ACE-Step\n"
    assert (Path(ms["acestep-main"]) / "acestep-v15-turbo" / "modeling_acestep.py").read_text() == "original modeling_acestep.py\n"


def test_describe_mode_writes_lyrics_and_needs_the_planner(tmp_path):
    ms = models(tmp_path)
    p = {**BASE, "mode": "describe", "prompt": "a lullaby about the stars for a planetarium show", "lyrics": "", "variants": 1}
    events, calls = run_song(tmp_path, p, ms)
    sample = call(calls, "create_sample")
    assert sample["query"].startswith("a lullaby") and sample["vocal_language"] == "hi"
    gp = call(calls, "generate_music")["params"]
    assert gp["lyrics"].startswith("[Verse]\nTwinkle") and gp["caption"].startswith("gentle folk lullaby")
    assert gp["bpm"] == 72 and gp["keyscale"] == "D major" and gp["duration"] == 12.0   # the plan, where not set
    txt = Path(outputs(events)["lyrics_path"]).read_text()
    assert "Sleep now, little one" in txt and txt.startswith("Style: gentle folk")

    # a 5 GB GPU runs no planner (ACE-Step's tiers 1–2): a description cannot become a song there
    events, calls = run_song(tmp_path, p, ms, env={"FAKE_ACESTEP_VRAM": "5"}, ok=False, name="small")
    assert "needs ACE-Step's planner" in errors(events) and call(calls, "generate_music") is None


def test_instrumental_xl_on_a_16_gb_card_and_planner_fallbacks(tmp_path):
    ms = models(tmp_path, xl=True)
    p = {**BASE, "mode": "instrumental", "lyrics": "", "model": "xl-turbo", "variants": 1, "seed": -1, "format": "flac"}
    events, calls = run_song(tmp_path, p, ms)
    init = call(calls, "initialize_service")
    assert init["config_path"] == "acestep-v15-xl-turbo" and init["quantization"] == "int8_weight_only"  # XL < 16 GB
    assert init["offload_to_cpu"] is True
    gp = call(calls, "generate_music")["params"]
    assert gp["lyrics"] == "[Instrumental]" and gp["instrumental"] is True
    assert call(calls, "generate_music")["config"]["use_random_seed"] is True
    song = Path(outputs(events)["song_path"])
    assert song.suffix == ".flac" and not song.with_suffix(".lrc").exists() and "lyrics_path" not in outputs(events)

    # XL chosen but not downloaded
    events, _ = run_song(tmp_path, p, models(tmp_path / "b"), ok=False, name="noxl")
    assert "XL model is not downloaded" in errors(events)
    # the fast LM backend fails: the planner starts with the PyTorch one instead
    events, calls = run_song(tmp_path, dict(BASE, variants=1), ms, env={"FAKE_ACESTEP_FAIL": "vllm"}, name="pt")
    assert [c["backend"] for c in calls if c["call"] == "llm_initialize"] == ["vllm", "pt"]
    assert "vllm backend" in warnings(events)
    assert json.loads(Path(outputs(events)["song_path"]).with_suffix(".json").read_text())["planner"].endswith("(pt)")
    # an 8 GB card plans with the 0.6B model: chosen and downloaded, it is used
    events, calls = run_song(tmp_path, dict(BASE, variants=1, planner="small"), models(tmp_path / "c", small=True),
                             env={"FAKE_ACESTEP_VRAM": "8"}, name="small")
    assert call(calls, "llm_initialize")["lm_model_path"] == "acestep-5Hz-lm-0.6B"
    assert call(calls, "initialize_service")["offload_dit_to_cpu"] is True
    # …not downloaded or not chosen: no planner, a warning that says what to do, the song is still made
    events, calls = run_song(tmp_path, dict(BASE, variants=1), ms, env={"FAKE_ACESTEP_VRAM": "8"}, name="small2")
    assert call(calls, "llm_initialize") is None and "0.6B planner" in warnings(events)
    assert call(calls, "generate_music")["params"]["thinking"] is False


def test_best_downloaded_model_ranked_versions_and_reference(tmp_path):
    """‘Automatic’ takes XL SFT when it is there: 50 steps with guidance, one version at a time on a 16 GB card,
    versions sorted by how clearly the words are sung, guided by a reference track."""
    ref = tmp_path / "reference.wav"
    ref.write_bytes(b"RIFF")
    p = {**BASE, "model": "auto", "variants": 3, "planner": "large"}
    given = {"enhanced": {"request": "A lullaby about the moon", "model": "gemma.gguf", "fields": {}}}
    events, calls = run_song(tmp_path, p, models(tmp_path, xl=True, sft=True, large=True), inputs={"reference": str(ref)},
                             env={"FAKE_ACESTEP_SCORES": "0.41,0.87,0.62"}, given=given)
    init = call(calls, "initialize_service")
    assert init["config_path"] == "acestep-v15-xl-sft" and init["quantization"] == "int8_weight_only"
    assert init["offload_dit_to_cpu"] is True                       # room for the 4B planner on 16 GB
    assert call(calls, "llm_initialize")["lm_model_path"] == "acestep-5Hz-lm-4B"
    gens = [c for c in calls if c["call"] == "generate_music"]
    assert len(gens) == 3
    for g, seed in zip(gens, (7, 8, 9)):
        prm, cfg = g["params"], g["config"]
        assert prm["inference_steps"] == 50 and prm["guidance_scale"] == 7.0 and prm["reference_audio"] == str(ref)
        assert cfg["batch_size"] == 1 and cfg["seeds"] == [seed]
    songs = outputs(events)["song_paths"]
    assert Path(songs[0]).name == "a-lullaby-about-the-1.wav"
    metas = [json.loads(Path(x).with_suffix(".json").read_text()) for x in songs]
    assert [m["lyrics_score"] for m in metas] == [0.87, 0.62, 0.41]
    assert metas[0]["reference"] == "reference.wav" and metas[0]["request"] == "A lullaby about the moon"
    # without the XL downloads, ‘automatic’ is the standard model as before
    _, calls = run_song(tmp_path, {**BASE, "model": "auto"}, models(tmp_path / "std"), name="std")
    assert call(calls, "initialize_service")["config_path"] == "acestep-v15-turbo"
    assert call(calls, "generate_music")["params"]["inference_steps"] == 8


def test_failures_say_what_to_do(tmp_path):
    ms = models(tmp_path)
    events, _ = run_song(tmp_path, dict(BASE), {}, ok=False, name="noweights")
    assert "Engines → ACE-Step" in errors(events)
    broken = models(tmp_path / "b")
    for f in (Path(broken["acestep-main"]) / "vae").iterdir():
        f.unlink()
    events, _ = run_song(tmp_path, dict(BASE), broken, ok=False, name="incomplete")
    assert "incomplete" in errors(events)
    events, _ = run_song(tmp_path, dict(BASE), ms, env={"FAKE_ACESTEP_FAIL": "dit"}, ok=False, name="dit")
    assert "could not load the song model: Error initializing model: CUDA out of memory" in errors(events)
    events, _ = run_song(tmp_path, dict(BASE), ms, env={"FAKE_ACESTEP_FAIL": "generate"}, ok=False, name="gen")
    assert "could not make the song: CUDA out of memory" in errors(events)
    events, _ = run_song(tmp_path, dict(BASE), ms, env={"FAKE_ACESTEP_VRAM": "0"}, ok=False, name="cpu")
    assert "needs an NVIDIA GPU" in errors(events)
    # ACE-Step's save-memory mode keeps no alignment data: the songs are made, without timings
    events, _ = run_song(tmp_path, dict(BASE, variants=1), ms, env={"FAKE_ACESTEP_SAVE_MEMORY": "1"}, name="savemem")
    song = Path(outputs(events)["song_path"])
    assert song.exists() and not song.with_suffix(".lrc").exists() and "Lyric timings were not made" in warnings(events)


# ----------------------------------------------------------------------------- editing
def test_cover_repaint_and_extend_reuse_what_the_song_was_made_with(tmp_path):
    ms = models(tmp_path)
    events, _ = run_song(tmp_path, dict(BASE, variants=1), ms, name="orig")
    song = Path(outputs(events)["song_path"])
    with wave.open(str(song)) as w:
        length = w.getnframes() / w.getframerate()
    edit = {"task": "cover", "prompt": "", "lyrics": "", "strength": 0.6, "language": "auto", "variants": 1,
            "model": "turbo", "format": "mp3", "seed": 3, "timings": True, "fade_in": 0, "fade_out": 0}
    events, calls = run_song(tmp_path, dict(edit, prompt="jazz piano trio, brushed drums"), ms,
                             inputs={"song": [str(song)]}, name="cover")
    gp = call(calls, "generate_music")["params"]
    assert gp["task_type"] == "cover" and gp["src_audio"] == str(song) and gp["audio_cover_strength"] == 0.6
    assert gp["lyrics"].startswith("[Verse]") and gp["vocal_language"] == "hi"     # from the song's sidecar
    assert gp["thinking"] is False and call(calls, "llm_initialize") is None       # edits need no planner
    assert call(calls, "generate_music")["config"]["mp3_bitrate"] == "320k"
    arts = [e for e in events if e["type"] == "artifact"]
    assert arts[0]["label"].startswith("New version 1") and json.loads(
        Path(outputs(events)["song_path"]).with_suffix(".json").read_text())["source"] == song.name

    events, calls = run_song(tmp_path, dict(edit, task="extend", extend_seconds=10, extend_at="end"), ms,
                             inputs={"song": [str(song)]}, name="extend")
    gp = call(calls, "generate_music")["params"]
    assert gp["task_type"] == "repaint" and gp["chunk_mask_mode"] == "explicit"
    assert gp["repainting_start"] == pytest.approx(length) and gp["repainting_end"] == pytest.approx(length + 10)
    assert gp["caption"] == BASE["prompt"]                                          # the style it was made with
    events, calls = run_song(tmp_path, dict(edit, task="extend", extend_seconds=5, extend_at="start"), ms,
                             inputs={"song": [str(song)]}, name="extend2")
    gp = call(calls, "generate_music")["params"]
    assert (gp["repainting_start"], gp["repainting_end"]) == (-5.0, 0.0)

    events, calls = run_song(tmp_path, dict(edit, task="repaint", start=0.5, end=1.5, lyrics="[Chorus]\nNew words"), ms,
                             inputs={"song": [str(song)]}, name="repaint")
    gp = call(calls, "generate_music")["params"]
    assert (gp["repainting_start"], gp["repainting_end"]) == (0.5, 1.5) and gp["lyrics"] == "[Chorus]\nNew words"
    events, _ = run_song(tmp_path, dict(edit, task="repaint", start=1.0, end=9.0), ms, inputs={"song": [str(song)]},
                         ok=False, name="badsection")
    assert "inside the song" in errors(events)
    # a song from elsewhere: no sidecar, so a style is required
    other = tmp_path / "other.wav"
    with wave.open(str(other), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000), w.writeframes(b"\0\0" * 16000)
    events, _ = run_song(tmp_path, dict(edit), ms, inputs={"song": [str(other)]}, ok=False, name="nostyle")
    assert "Describe the style" in errors(events)


# ----------------------------------------------------------------------------- pipelines, manifest
def test_song_pipelines_build_require_and_validate(tmp_path):
    t, e = CATALOG["text_to_song"], CATALOG["song_edit"]
    song = tmp_path / "song.wav"
    with wave.open(str(song), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000), w.writeframes(b"\0\0" * 1600)
    p = t.resolve_params({"mode": "describe", "prompt": "a song about monsoon rain in Bengaluru"})
    assert [(s.backend, s.adapter, s.params) for s in t.build({}, p)] == [("acestep", "song", {"task": "text2music"})]
    assert t.requirements({}, p) == [("acestep", ["acestep-main"])]
    p = t.resolve_params({"mode": "lyrics", "prompt": "folk", "lyrics": "[Verse] a few words here", "model": "xl-turbo",
                          "planner": "small"})
    assert t.requirements({}, p) == [("acestep", ["acestep-main", "acestep-xl-turbo", "acestep-lm-0.6b"])]
    for params, msg in (({"mode": "describe", "prompt": "song"}, "Describe the song"),
                        ({"mode": "describe", "prompt": "a long enough description", "planner": "off"}, "needs the planner"),
                        ({"mode": "lyrics", "prompt": "folk", "lyrics": ""}, "Add the lyrics"),
                        ({"mode": "instrumental", "prompt": ""}, "Describe the music")):
        with pytest.raises(StepError, match=msg):
            t.validate({}, t.resolve_params(params))
    p = e.resolve_params({"edit": "repaint", "start": 20, "end": 10})
    with pytest.raises(StepError, match="after its start"):
        e.validate({"song": [str(song)]}, p)
    e.validate({"song": [str(song)]}, e.resolve_params({"edit": "cover"}))
    with pytest.raises(StepError, match="Song is required"):
        e.validate({}, e.resolve_params({}))
    assert [s.params for s in e.build({}, e.resolve_params({"edit": "extend"}))] == [{"task": "extend"}]
    assert {c["value"] for c in SONG_LANGS} - {"auto"} == UPSTREAM_LANGS - {"unknown"}   # exactly the languages ACE-Step knows


def test_acestep_manifest():
    m = load_manifests()["acestep"]
    assert m.python == "3.11" and m.category == "audio" and m.licence_class == "foss" and m.platforms == ["linux"]
    torch = m.steps[0]
    assert (torch.type, torch.torch, torch.torchaudio, torch.cuda) == ("torch", "2.10.0", "2.10.0", "cu128")
    git = m.steps[1]
    assert git.rev == "2e59c9d00d62c86ddb3d3b779203a20663f001f7" and git.dest == "ACE-Step-1.5"
    pins = m.steps[2].packages
    assert all("==" in p or p.startswith("flash-attn @ https://") for p in pins), [p for p in pins if "==" not in p]
    assert not any(p.lower().startswith(("torch==", "nvidia-", "triton==")) for p in pins)   # from the torch step
    assert m.steps[3].no_deps and m.steps[3].packages[-1] == "{src}/ACE-Step-1.5"
    assert {x.id: x.required for x in m.models} == {
        "acestep-main": True, "acestep-lm-0.6b": False, "acestep-xl-turbo": False, "acestep-xl-sft": False, "acestep-lm-4b": False}
    assert all(x.license.startswith("MIT") for x in m.models)
    assert any(u.license == "Apache-2.0" and "Qwen3-Embedding" in u.name for u in m.upstream)
