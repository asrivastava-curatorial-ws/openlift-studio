"""Songs with ACE-Step 1.5: text → song, and song editing (restyle, redo a section, extend).

Environment: acestep (ACE-Step 1.5 from its pinned source, with the packages its lock file lists).
The adapter drives ACE-Step's own Python API the way its command-line tool does: GPU-tier defaults
from ``acestep.gpu_config``, the song model (DiT) first, then the planner language model.

Spec params (see the text_to_song and song_edit pipelines):
  task              text2music | cover | repaint | extend
  mode              describe | lyrics | instrumental        (text2music)
  prompt            what the song is about (describe) or its style (genre, mood, instruments, voice)
  lyrics            lyrics with [Verse] / [Chorus] tags
  language          ISO 639-1 code, or "auto"
  duration          seconds, 0 = automatic
  variants          songs per run
  model             auto (the best one downloaded) | turbo | xl-turbo | xl-sft
  format            wav | flac | mp3
  bpm, key, time_signature, seed (-1 = random), fade_in, fade_out, timings, creativity
  planner           auto (the 1.7B planner that comes with the weights) | large (4B) | small (0.6B) | off
  inputs.reference  a track whose sound and style guide the new song (text2music)
  strength          cover: 0–1, how closely the new version follows the original
  start, end        repaint: the section to redo, in seconds
  extend_seconds, extend_at   extend: how much music to add, at the end or the start
  style_strength    0–1, how strongly a house style (inputs.style, or the previous step's output named
                    by style_output) is applied; a style uses the standard model without INT8

Several versions are ranked by how clearly their words are sung (ACE-Step's own lyric alignment score), best
first. Writes songs/<name>-<n>.<ext> with, beside each song, <name>-<n>.lrc (lyric timings), <name>-<n>.json
(everything needed to make it again, in the sidecar format ACE-Step's repaint cache reads) and
<name>-<n>.repaint_latents.npy (so a later repaint starts from the exact song, not a re-encoding).
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import shutil
import time
import wave
from pathlib import Path

import _ol

UPSTREAM = "ACE-Step 1.5 (2e59c9d)"
DIT = {"turbo": "acestep-v15-turbo", "xl-turbo": "acestep-v15-xl-turbo", "xl-sft": "acestep-v15-xl-sft"}
MODEL_IDS = {"main": "acestep-main", "xl-turbo": "acestep-xl-turbo", "xl-sft": "acestep-xl-sft"}
BEST_FIRST = ("xl-sft", "xl-turbo", "turbo")
# where each downloaded repository goes inside ACE-Step's checkpoints folder ("" = its root)
LAYOUT = {"acestep-main": "", "acestep-lm-0.6b": "acestep-5Hz-lm-0.6B", "acestep-lm-4b": "acestep-5Hz-lm-4B",
          "acestep-xl-turbo": "acestep-v15-xl-turbo", "acestep-xl-sft": "acestep-v15-xl-sft"}
WEIGHTS = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".npz", ".npy", ".onnx", ".gguf")
TURBO_STEPS, TURBO_SHIFT = 8, 3.0     # ACE-Step's guidance for turbo models: 8 steps, shift 3.0
SFT_STEPS, SFT_GUIDANCE = 50, 7.0     # and for SFT models: 50 steps, classifier-free guidance 7


# ----------------------------------------------------------------------------- checkpoints folder
def _place(real: Path, dst: Path) -> None:
    """dst → real without copying when the file system allows: a symlink, else a hard link, else a copy."""
    for make in (lambda: os.symlink(real, dst), lambda: os.link(real, dst)):
        try:
            make()
            return
        except OSError:
            continue
    shutil.copy2(real, dst)


def build_checkpoints(models: dict[str, str], root: Path) -> Path:
    """ACE-Step wants one folder holding every model part (vae/, the DiT, the LM, the text encoder) and
    writes its model code files into it. Rebuild that folder from the downloaded snapshots on each run:
    weights as links (no extra disk space), other files as small real copies, so nothing ACE-Step
    writes can change a download."""
    ckpt = root / "checkpoints"
    shutil.rmtree(ckpt, ignore_errors=True)
    ckpt.mkdir(parents=True)
    for mid, sub in LAYOUT.items():
        src = models.get(mid)
        if not src or not Path(src).is_dir():
            continue
        base = ckpt / sub if sub else ckpt
        for dirpath, dirnames, filenames in os.walk(src):
            dirnames[:] = [d for d in dirnames if d not in (".git", ".cache", "__pycache__")]
            rel = Path(dirpath).relative_to(src)
            (base / rel).mkdir(parents=True, exist_ok=True)
            for fn in filenames:
                real = Path(os.path.realpath(Path(dirpath) / fn))
                if not real.is_file():
                    continue
                dst = base / rel / fn
                if fn.lower().endswith(WEIGHTS) and real.stat().st_size > (1 << 20):
                    _place(real, dst)
                else:
                    shutil.copy2(real, dst)
    return ckpt


# ----------------------------------------------------------------------------- helpers
def slug(text: str, default: str = "song") -> str:
    words = re.findall(r"[A-Za-z0-9]+", text or "")[:4]
    s = "-".join(w.lower() for w in words)[:40].strip("-")
    return s or default


def mmss(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 60}:{s % 60:02d}"


def audio_seconds(path: Path) -> float:
    try:
        import soundfile
        return float(soundfile.info(str(path)).duration)
    except Exception:  # noqa: BLE001
        pass
    try:
        with wave.open(str(path), "rb") as w:
            return w.getnframes() / float(w.getframerate())
    except Exception:  # noqa: BLE001
        return 0.0


def sidecar(path: Path) -> dict:
    """The <song>.json written next to a song made by OpenLift (or by ACE-Step's own interface)."""
    try:
        data = json.loads(path.with_suffix(".json").read_text("utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def find_style(spec) -> tuple[Path | None, dict]:
    """A house style learned with Songs → House style: chosen as an input, or made by the step before
    (params.style_output). Returns (adapter folder, style.json) or (None, {})."""
    p = spec.params
    folder = spec.input_list("style")[0] if spec.inputs.get("style") else None
    if folder is None and p.get("style_output") and spec.outputs.get(p["style_output"]):
        folder = Path(spec.outputs[p["style_output"]])
    if folder is None:
        return None, {}
    meta = {}
    for cand in (folder / "style.json", folder.parent / "style.json"):
        if cand.is_file():
            try:
                meta = json.loads(cand.read_text("utf-8"))
            except (OSError, ValueError):
                meta = {}
            folder = cand.parent
            break
    adapter = folder / "adapter" if (folder / "adapter").is_dir() else folder
    if not any(adapter.glob("*.safetensors")):
        _ol.fail(f"{folder.name} is not a house style: choose the folder that Songs → House style made "
                 "(it holds style.json and an adapter folder).")
    return adapter, meta


def known_fields(cls, values: dict) -> dict:
    """Keep the arguments ACE-Step's dataclass knows; say which were dropped (an upstream rename)."""
    names = {f.name for f in dataclasses.fields(cls)}
    dropped = sorted(k for k in values if k not in names)
    if dropped:
        _ol.warn(f"ACE-Step does not know {', '.join(dropped)}; ignored.")
    return {k: v for k, v in values.items() if k in names}


def to_numpy(x):
    if hasattr(x, "detach"):
        return x.detach().cpu().float().numpy()
    return x


def language_code(value: str) -> str:
    v = (value or "auto").strip().lower()
    return "unknown" if v in ("", "auto", "unknown") else v


class Progress:
    """ACE-Step reports progress gradio-style, progress(0.51, desc="…"); map it onto [start, end]."""

    def __init__(self, start: float, end: float):
        self.start, self.end, self.pos = start, end, start

    def __call__(self, value=None, desc=None, *args, **kwargs):
        if isinstance(value, (tuple, list)) and len(value) == 2 and value[1]:
            value = value[0] / value[1]
        try:
            v = float(value)
        except (TypeError, ValueError):
            return None
        pos = self.start + (self.end - self.start) * min(max(v, 0.0), 1.0)
        if pos > self.pos + 1e-4:
            self.pos = pos
            _ol.progress(pos, str(desc) if desc else None)
        return None


# ----------------------------------------------------------------------------- main
def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    if p.get("film_music"):                      # the music of ‘Story → Film’: described by its storyboard, as long as the film
        import _film
        story = _film.load(spec)
        about = story["music"] or "Gentle background music with acoustic instruments, unobtrusive and warm"
        p = {**p, "prompt": about.rstrip(".") + ". Instrumental, no voice.", "lyrics": "",
             "duration": min(240.0, sum(s["seconds"] for s in story["shots"]) + 8)}
    task = p.get("task", "text2music")
    mode = p.get("mode", "lyrics") if task == "text2music" else "edit"
    model = p.get("model", "turbo")
    models = spec.get("models") or {}
    if not models.get(MODEL_IDS["main"]):
        _ol.fail("ACE-Step's weights are not downloaded: open Engines → ACE-Step and download them.")
    if model == "auto":
        model = next(m for m in BEST_FIRST if m == "turbo" or models.get(MODEL_IDS[m]))
    style_adapter, style = find_style(spec)
    if style_adapter is not None and model != "turbo":
        _ol.warn("A house style is learned on the standard model: using the standard model for this song.")
        model = "turbo"
    if model != "turbo" and not models.get(MODEL_IDS[model]):
        _ol.fail(f"This XL model is not downloaded: open Engines → ACE-Step and download ‘{model.replace('xl-', 'XL ')} DiT’, "
                 "or choose the standard model.")
    steps = SFT_STEPS if model == "xl-sft" else TURBO_STEPS
    guidance = SFT_GUIDANCE if model == "xl-sft" else 1.0

    root = Path((spec.get("paths") or {}).get("models") or os.environ.get("OPENLIFT_MODELS") or spec.job_dir) / "acestep"
    _ol.progress(0.01, "Preparing ACE-Step's model folder")
    ckpt = build_checkpoints(models, root)
    # Offline from here: every part was downloaded through Engines, so nothing may be fetched at run time.
    os.environ["ACESTEP_CHECKPOINTS_DIR"] = str(ckpt)
    os.environ["ACESTEP_PROJECT_ROOT"] = str(root)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    from acestep.gpu_config import (find_best_lm_model_on_disk, get_gpu_config, is_lm_model_size_allowed,
                                    resolve_lm_backend, set_global_gpu_config)
    from acestep.handler import AceStepHandler
    from acestep.inference import GenerationConfig, GenerationParams, create_sample, generate_music
    from acestep.llm_inference import LLMHandler
    from acestep.model_downloader import check_main_model_exists, check_model_exists

    config_path = DIT[model]
    if not check_main_model_exists(ckpt) or not check_model_exists(config_path, ckpt):
        _ol.fail("ACE-Step's model files are incomplete. Open Engines → ACE-Step and download the weights again.")

    gc = get_gpu_config()
    set_global_gpu_config(gc)
    vram = float(gc.gpu_memory_gb or 0)
    if vram <= 0:
        _ol.fail("ACE-Step needs an NVIDIA GPU with CUDA; none was found.")
    xl = model.startswith("xl")
    choice = str(p.get("planner", "auto"))
    big_planner = choice == "large" and bool(models.get("acestep-lm-4b")) and task == "text2music"
    offload = bool(gc.offload_to_cpu_default) or (xl and vram < 20)
    # the 4B planner and the song model do not fit a 16 GB card together: the song model waits in RAM
    offload_dit = bool(gc.offload_dit_to_cpu_default) or (big_planner and vram < 22)
    quant = "int8_weight_only" if ((xl and vram < 20) or vram <= 6) and style_adapter is None else None
    _ol.log(f"GPU: {vram:.1f} GB, ACE-Step tier {gc.tier}; model {config_path}; offload to RAM: "
            f"{'song model too' if offload_dit else 'yes' if offload else 'no'}; INT8: {'yes' if quant else 'no'}")

    # inputs, and what an earlier OpenLift / ACE-Step run recorded about them
    src_audio, src_meta, src_len = None, {}, 0.0
    if task != "text2music":
        items = spec.input_list("song")
        if not items:
            _ol.fail("Add the song to edit.")
        src_audio = items[0]
        src_meta = sidecar(src_audio)
        src_len = audio_seconds(src_audio)
        if src_len <= 0:
            _ol.fail(f"{src_audio.name}: could not read its length; use WAV, FLAC or MP3.")

    prompt = " ".join(str(p.get("prompt") or "").split())
    lyrics = str(p.get("lyrics") or "").strip()
    language = language_code(p.get("language"))
    instrumental = mode == "instrumental"
    if task != "text2music":
        prompt = prompt or str(src_meta.get("caption") or "")
        lyrics = lyrics or str(src_meta.get("lyrics") or "")
        if language == "unknown":
            language = language_code(src_meta.get("vocal_language") or src_meta.get("language"))
        instrumental = bool(src_meta.get("instrumental")) and not p.get("lyrics")
        if not prompt:
            _ol.fail("Describe the style for the new version (genre, mood, instruments, voice).")

    # 1. the song model ----------------------------------------------------------------------------------
    _ol.progress(0.03, "Loading the song model (first run: a minute or two)")
    t0 = time.time()
    dit = AceStepHandler()
    msg, ok = dit.initialize_service(project_root=str(root), config_path=config_path, device="cuda",
                                     use_flash_attention=dit.is_flash_attention_available("cuda"),
                                     compile_model=False, offload_to_cpu=offload, offload_dit_to_cpu=offload_dit,
                                     quantization=quant)
    if not ok:
        _ol.fail("ACE-Step could not load the song model: " + str(msg).strip().splitlines()[0][:400])
    _ol.log(f"Song model ready in {time.time() - t0:.0f}s")
    style_scale = 0.0
    if style_adapter is not None:
        msg = str(dit.load_lora(str(style_adapter)))
        if not msg.startswith("✅"):
            _ol.fail(f"The house style could not be loaded: {msg[:300]}")
        style_scale = max(0.0, min(1.0, float(p.get("style_strength", 1.0))))
        dit.set_lora_scale(style_scale)
        dit.set_use_lora(True)
        _ol.log(f"House style ‘{style.get('name', style_adapter.parent.name)}’ at {style_scale:.0%}")

    # 2. the planner language model (lyrics in ‘describe’ mode; tempo, key and structure) ----------------
    llm = LLMHandler()
    planner = ""
    wants_planner = task == "text2music" and choice != "off"
    if wants_planner and gc.init_lm_default:
        found = llm.get_available_5hz_lm_models()
        disk = [m for m in found if is_lm_model_size_allowed(m, gc.available_lm_models) and "4B" not in m]
        if choice == "small":
            disk = [m for m in disk if "0.6B" in m]
        elif big_planner:
            disk = [m for m in found if "4B" in m] or disk
        elif choice == "large":
            _ol.warn("The 4B planner is not downloaded (Engines → ACE-Step → Planner 4B); using the standard one.")
        lm_name = None
        if disk:
            lm_name = disk[0] if "4B" in disk[0] else find_best_lm_model_on_disk(gc.recommended_lm_model, disk)
        if lm_name:
            _ol.progress(0.12, f"Loading the planner ({lm_name.split('-')[-1]})")
            backend = resolve_lm_backend(gc.recommended_backend, gc)
            for be in dict.fromkeys([backend, "pt"]):
                msg, ok = llm.initialize(checkpoint_dir=str(ckpt), lm_model_path=lm_name, backend=be, device="cuda",
                                         offload_to_cpu=offload, dtype=None)
                if ok:
                    planner = f"{lm_name} ({be})"
                    break
                _ol.warn(f"The planner did not start with the {be} backend: {str(msg).strip().splitlines()[0][:200]}")
        elif "0.6B" in (gc.recommended_lm_model or "") or choice == "small":
            _ol.warn("This GPU plans with the 0.6B planner: download it in Engines → ACE-Step and choose it under "
                     "‘Planner’.")
    if mode == "describe" and not planner:
        _ol.fail("Making a song from a description needs ACE-Step's planner model, which does not run on this GPU "
                 "or is not downloaded. Give your own lyrics, or choose an instrumental.")
    if wants_planner and not planner and mode != "describe":
        _ol.warn("Making the song without the planner: tempo, key and structure come from the song model alone.")

    # 3. what to make ------------------------------------------------------------------------------------
    bpm = int(p.get("bpm") or 0) or None
    key = str(p.get("key") or "").strip()
    ts = str(p.get("time_signature") or "auto")
    ts = "" if ts == "auto" else ts
    duration = float(p.get("duration") or 0)
    if mode == "describe":
        _ol.progress(0.2, "Writing the lyrics and planning the song")
        sample = create_sample(llm, query=prompt, instrumental=False,
                               vocal_language=None if language == "unknown" else language,
                               temperature=float(p.get("creativity", 0.85)))
        if not getattr(sample, "success", False):
            _ol.fail("The planner could not write the song: " + str(getattr(sample, "error", "") or "no result"))
        caption, lyrics = sample.caption or prompt, sample.lyrics or ""
        instrumental = bool(getattr(sample, "instrumental", False))
        language = language if language != "unknown" else language_code(sample.language)
        bpm = bpm or sample.bpm
        key = key or sample.keyscale or ""
        ts = ts or sample.timesignature or ""
        duration = duration or float(sample.duration or 0)
        _ol.log("Planner's style: " + caption)
        _ol.log("Planner's lyrics:\n" + lyrics)
    else:
        caption = prompt
    if instrumental:
        lyrics = "[Instrumental]"
    elif task == "text2music" and not lyrics:
        _ol.fail("Add the lyrics, or choose ‘Describe it’ or ‘Instrumental’.")

    trigger = str(style.get("trigger") or "").strip()
    if trigger and not caption.lower().startswith(trigger.lower()):
        caption = f"{trigger}, {caption}"

    use_lm = bool(planner) and task == "text2music"
    max_len = gc.max_duration_with_lm if use_lm else gc.max_duration_without_lm
    max_batch = gc.max_batch_size_with_lm if use_lm else gc.max_batch_size_without_lm
    variants = max(1, int(p.get("variants", 2)))
    if variants > max_batch:
        _ol.warn(f"This GPU makes at most {max_batch} version(s) at once; making {max_batch}.")
        variants = max_batch
    if duration > max_len:
        _ol.warn(f"This GPU makes songs up to {mmss(max_len)}; shortened from {mmss(duration)}.")
        duration = float(max_len)

    gp = {"task_type": "text2music", "caption": caption[:512], "lyrics": lyrics[:4096], "instrumental": instrumental,
          "vocal_language": language, "bpm": bpm, "keyscale": key, "timesignature": ts,
          "duration": duration if duration > 0 else -1.0, "inference_steps": steps, "shift": TURBO_SHIFT,
          "guidance_scale": guidance, "thinking": use_lm, "lm_temperature": float(p.get("creativity", 0.85)),
          "fade_in_duration": float(p.get("fade_in") or 0), "fade_out_duration": float(p.get("fade_out") or 0)}
    reference = spec.input_list("reference")[0] if task == "text2music" and spec.inputs.get("reference") else None
    if reference is not None:
        gp["reference_audio"] = str(reference)
        _ol.log(f"Guided by the sound of {reference.name}")
    if task == "cover":
        gp.update(task_type="cover", src_audio=str(src_audio), duration=-1.0,
                  audio_cover_strength=float(p.get("strength", 0.8)))
    elif task in ("repaint", "extend"):
        if task == "repaint":
            start, end = float(p.get("start", 0)), float(p.get("end", 0))
            end = src_len if end <= 0 else end
            if not 0 <= start < end <= src_len + 0.01:
                _ol.fail(f"Choose a section inside the song (0–{src_len:.1f} s), with the end after the start.")
        else:
            more = float(p.get("extend_seconds", 30))
            start, end = ((src_len, src_len + more) if p.get("extend_at", "end") == "end" else (-more, 0.0))
            if src_len + more > max_len:
                _ol.fail(f"The extended song would be {mmss(src_len + more)}; this GPU makes songs up to {mmss(max_len)}.")
        gp.update(task_type="repaint", src_audio=str(src_audio), repainting_start=start, repainting_end=end,
                  chunk_mask_mode="explicit", duration=-1.0)
        _ol.log(f"{'Redoing' if task == 'repaint' else 'Adding'} {start:.1f}–{end:.1f} s of {src_audio.name} ({mmss(src_len)})")
    seed = int(p.get("seed", -1))
    fmt = p.get("format", "wav")
    # XL SFT on smaller cards: one version at a time (its guidance doubles the work held in memory)
    rounds = [[i] for i in range(variants)] if model == "xl-sft" and vram < 24 else [list(range(variants))]

    # 4. make it -----------------------------------------------------------------------------------------
    raw = spec.step_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    made: list[dict] = []        # {"audio", "tensors", "lm_meta", "time"} for each version
    for r, idx in enumerate(rounds):
        gp["seed"] = seed + idx[0] if seed >= 0 else -1
        params = GenerationParams(**known_fields(GenerationParams, gp))
        config = GenerationConfig(**known_fields(GenerationConfig, {
            "batch_size": len(idx), "use_random_seed": seed < 0, "seeds": [seed + i for i in idx] if seed >= 0 else None,
            "audio_format": fmt, "mp3_bitrate": "320k"}))
        lo, hi = 0.25 + 0.63 * r / len(rounds), 0.25 + 0.63 * (r + 1) / len(rounds)
        if len(rounds) > 1:
            _ol.progress(lo, f"Making version {r + 1} of {len(rounds)}")
        result = generate_music(dit, llm, params, config, save_dir=str(raw), progress=Progress(lo, hi))
        if not getattr(result, "success", False):
            if made:             # keep the versions that worked
                _ol.warn(f"Version {r + 1} could not be made: {str(result.error or result.status_message)[:200]}")
                break
            _ol.fail("ACE-Step could not make the song: " + str(result.error or result.status_message or "no result")[:500])
        extra = result.extra_outputs or {}
        kept = [extra.get(k) for k in ("pred_latents", "encoder_hidden_states", "encoder_attention_mask",
                                       "context_latents", "lyric_token_idss")]
        for i, a in enumerate(result.audios or []):
            made.append({"audio": a, "tensors": [t[i:i + 1] if t is not None else None for t in kept],
                         "lm_meta": extra.get("lm_metadata") or {},
                         "time": float((extra.get("time_costs") or {}).get("pipeline_total_time") or 0) if i == 0 else 0.0})
    if not made:
        _ol.fail("ACE-Step returned no audio.")
    _ol.log(f"Made {len(made)} version(s) in {time.time() - t0:.0f}s")

    # which one sings its words most clearly: ACE-Step's own alignment score between lyrics and audio
    sings = bool(lyrics) and not instrumental
    aligned = sings and all(t is not None for m in made for t in m["tensors"])
    lang_for_timing = language if language != "unknown" else "en"
    if aligned and len(made) > 1:
        _ol.progress(0.9, "Listening for the clearest version")
        for m in made:
            t = m["tensors"]
            try:
                res = dit.get_lyric_score(pred_latent=t[0], encoder_hidden_states=t[1], encoder_attention_mask=t[2],
                                          context_latents=t[3], lyric_token_ids=t[4], vocal_language=lang_for_timing,
                                          inference_steps=steps, seed=42)
                if res.get("success"):
                    m["score"] = float(res.get("dit_score") or 0.0)
            except Exception as e:  # noqa: BLE001 - ranking is a bonus
                _ol.log(f"(could not score a version: {e})")
        if all("score" in m for m in made):
            made.sort(key=lambda m: -m["score"])

    # 5. keep it: songs, lyric timings, sidecars ---------------------------------------------------------
    od = spec.out_dir("songs")
    enhanced = spec.outputs.get("enhanced") or {}
    base = slug(str(enhanced.get("request") or caption) if task == "text2music" else f"{src_audio.stem}-{task}")
    ext = "wav" if fmt == "wav32" else fmt
    timings = bool(p.get("timings", True)) and aligned
    if bool(p.get("timings", True)) and sings and not timings:
        _ol.warn("Lyric timings were not made: ACE-Step kept no alignment data (its save-memory mode).")
    paths: list[str] = []
    for i, m in enumerate(made):
        a, tensors, lm_meta = m["audio"], m["tensors"], m["lm_meta"]
        n = i + 1
        dst = od / f"{base}-{n}.{ext}"
        k = 2
        while dst.exists():
            dst = od / f"{base}-{n}-{k}.{ext}"
            k += 1
        src = Path(a.get("path") or "")
        if src.is_file():
            shutil.move(str(src), dst)
        else:
            import soundfile
            soundfile.write(str(dst.with_suffix(".wav")), to_numpy(a["tensor"]).T, int(a.get("sample_rate", 48000)))
            dst = dst.with_suffix(".wav")
        sr = int(a.get("sample_rate", 48000))
        t = a.get("tensor")
        seconds = (t.shape[-1] / sr) if t is not None else audio_seconds(dst)
        ap = a.get("params") or {}
        meta = {
            "generator": f"OpenLift Studio + {UPSTREAM}", "model": config_path, "planner": planner or None,
            "task": task, "caption": caption, "lyrics": lyrics, "instrumental": instrumental,
            "vocal_language": language, "bpm": lm_meta.get("bpm") or bpm, "keyscale": lm_meta.get("keyscale") or key,
            "timesignature": lm_meta.get("timesignature") or ts, "duration": round(seconds, 2),
            "seed": ap.get("seed"), "inference_steps": steps, "shift": TURBO_SHIFT, "guidance_scale": guidance,
            "source": src_audio.name if src_audio else None,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "licence": "Made with ACE-Step 1.5 (MIT). Its model card allows commercial use of generated music.",
        }
        if "score" in m:
            meta["lyrics_score"] = round(m["score"], 3)
        if reference is not None:
            meta["reference"] = reference.name
        if enhanced:
            meta.update(request=enhanced.get("request"), written_by=enhanced.get("model"))
        if style_adapter is not None:
            meta["house_style"] = {"name": style.get("name") or style_adapter.parent.name,
                                   "trigger": trigger, "strength": style_scale}
        if task == "cover":
            meta["cover_strength"] = gp.get("audio_cover_strength")
        if task in ("repaint", "extend"):
            meta["section"] = [gp["repainting_start"], gp["repainting_end"]]
        if tensors[0] is not None:
            try:
                import numpy as np
                lat = to_numpy(tensors[0])[0]
                if getattr(lat, "ndim", 0) == 2:
                    np.save(dst.with_suffix(".repaint_latents.npy"), lat.astype("float32"))
                    meta["repaint_source_latents_file"] = dst.with_suffix(".repaint_latents.npy").name
            except Exception as e:  # noqa: BLE001
                _ol.warn(f"Could not keep the song's latents for later repaints: {e}")
        if timings:
            _ol.progress(0.94 + 0.05 * i / len(made), f"Timing the lyrics of version {n}")
            try:
                res = dit.get_lyric_timestamp(
                    pred_latent=tensors[0], encoder_hidden_states=tensors[1], encoder_attention_mask=tensors[2],
                    context_latents=tensors[3], lyric_token_ids=tensors[4], total_duration_seconds=float(seconds),
                    vocal_language=lang_for_timing, inference_steps=steps, seed=42)
                if res.get("success") and res.get("lrc_text"):
                    dst.with_suffix(".lrc").write_text(res["lrc_text"].strip() + "\n", encoding="utf-8")
                    meta["lyrics_timings"] = dst.with_suffix(".lrc").name
                else:
                    _ol.warn(f"Version {n}: lyric timings failed ({res.get('error') or 'empty'}).")
            except Exception as e:  # noqa: BLE001
                _ol.warn(f"Version {n}: lyric timings failed ({e}).")
        dst.with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        clearest = f" · clearest words ({m['score']:.0%})" if i == 0 and "score" in m and len(made) > 1 else ""
        label = {"text2music": "Song", "cover": "New version", "repaint": "Redone", "extend": "Extended"}[task]
        _ol.artifact("audio", dst, f"{label} {n} · {mmss(seconds)}{clearest} · seed {meta['seed']}")
        paths.append(str(dst))
        if i == 0:
            _ol.metric("length", mmss(seconds))
            if meta["bpm"]:
                _ol.metric("tempo", f"{meta['bpm']} BPM")
            if meta["keyscale"]:
                _ol.metric("key", meta["keyscale"])
    if task == "text2music" and not instrumental:
        txt = od / f"{base}-lyrics.txt"
        txt.write_text(f"Style: {caption}\n\n{lyrics}\n", encoding="utf-8")
        _ol.artifact("file", txt, "Lyrics and style (paste into ‘My lyrics’ to change them)")
        _ol.output("lyrics_path", str(txt))
    _ol.metric("versions", len(paths))
    _ol.metric("model", config_path + (f", planner {planner}" if planner else ""))
    total = sum(m["time"] for m in made)
    if total:
        _ol.metric("generation", f"{total:.0f} s")
    _ol.output("song_path", paths[0])
    if p.get("film_music"):
        _ol.output("film_music", paths[0])
    _ol.output("song_paths", paths)
    shutil.rmtree(raw, ignore_errors=True)
    _ol.progress(1.0, f"{len(paths)} version(s), {mmss(audio_seconds(Path(paths[0])) or 0)} each")


if __name__ == "__main__":
    main()
