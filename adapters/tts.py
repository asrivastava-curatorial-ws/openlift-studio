"""Narration from text with Kokoro (kokoro-onnx, CPU) or Indic Parler-TTS (AI4Bharat, PyTorch), or in a cloned
voice from My voices with Chatterbox Multilingual V3 (Resemble AI; 23 languages) or IndicF5 (AI4Bharat; 11 Indian
languages). Files made in a cloned voice carry Resemble AI's inaudible PerTh watermark and a .voice.json that says
whose voice it is and on what consent.

Environment: kokoro (kokoro-onnx, onnxruntime, espeak-ng), parler (parler-tts, transformers, torch), chatterbox
or indicf5 — the step's engine param says which; all have numpy, scipy, soundfile and pyloudnorm.
Tasks:
  narration: params.prompt read in params.language → speech/<name>.<lang>.<format> + .srt/.vtt/.lrc/.txt
  exhibit:   speaks the Exhibit packager's title + description per language, and every hotspot's title + text,
             where no recording was given → narration/intro.<lang>.wav, narration/<hotspot>.<lang>.wav and a map
             (output narration_map) that exhibit_package reads.
Models: kokoro-v1.0 + kokoro-voices-v1.0 (files under <models>/kokoro/), or indic-parler-tts + flan-t5-large-tokenizer.
Outputs: speech_path, captions (vtt), narration_map (exhibit)
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np

import _audio
import _ol
import _timedtext

# Kokoro: (espeak language, female voice, male voice). Grades from Kokoro's VOICES.md: af_heart is its best voice.
KOKORO = {
    "en": ("en-us", "af_heart", "am_michael"), "en-gb": ("en-gb", "bf_emma", "bm_george"),
    "hi": ("hi", "hf_alpha", "hm_omega"), "es": ("es", "ef_dora", "em_alex"), "fr": ("fr-fr", "ff_siwis", "ff_siwis"),
    "it": ("it", "if_sara", "im_nicola"), "pt": ("pt-br", "pf_dora", "pm_alex"), "ja": ("ja", "jf_alpha", "jm_kumo"),
    "zh": ("cmn", "zf_xiaobei", "zm_yunjian"),
}
# Indic Parler-TTS: the recommended named speakers (female, male) from AI4Bharat's model card
PARLER_SPEAKERS = {
    "en": ("Mary", "Thoma"), "hi": ("Divya", "Rohit"), "kn": ("Anu", "Suresh"), "ta": ("Jaya", None),
    "te": ("Lalitha", "Prakash"), "ml": ("Anjali", "Harish"), "mr": ("Sunita", "Sanjay"), "bn": ("Aditi", "Arjun"),
}
TONES = {"warm": "a warm, friendly and expressive", "calm": "a calm, gentle and soothing",
         "lively": "an animated, enthusiastic and very expressive", "formal": "a clear, confident and formal"}
LANG_NAMES = {"en": "English", "hi": "Hindi", "kn": "Kannada"}


# ----------------------------------------------------------------------------- engines
class Kokoro:
    def __init__(self, spec: _ol.Spec):
        from kokoro_onnx import Kokoro as K
        root = Path((spec.get("paths") or {}).get("models") or os.environ.get("OPENLIFT_MODELS") or ".") / "kokoro"
        model, voices = root / "kokoro-v1.0.onnx", root / "voices-v1.0.bin"
        if not model.is_file() or not voices.is_file():
            _ol.fail("Kokoro's model files are not downloaded: open Engines → Kokoro and download them.")
        self.k = K(str(model), str(voices))
        self.sr = 24000

    def supports(self, lang: str) -> bool:
        return lang in KOKORO

    def say(self, text: str, lang: str, voice: str, tone: str, speed: float, seed: int) -> np.ndarray:
        espeak, female, male = KOKORO[lang]
        audio, sr = self.k.create(text, voice=female if voice == "female" else male,
                                  speed=float(np.clip(speed, 0.5, 2.0)), lang=espeak)
        self.sr = sr
        return np.asarray(audio, np.float32)


class Parler:
    def __init__(self, spec: _ol.Spec):
        models = spec.get("models") or {}
        main, tok = models.get("indic-parler-tts"), models.get("flan-t5-large-tokenizer")
        if not main or not tok:
            _ol.fail("Indic Parler-TTS's weights are not downloaded: open Engines → Indic Parler-TTS and download "
                     "them (accept AI4Bharat's terms on Hugging Face and add a token in Settings first).")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        import torch
        from parler_tts import ParlerTTSForConditionalGeneration
        from transformers import AutoTokenizer
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        if self.device == "cpu":
            _ol.warn("No NVIDIA GPU found: Indic Parler-TTS runs on the CPU, about ten times slower than real time.")
        self.model = ParlerTTSForConditionalGeneration.from_pretrained(main, torch_dtype=dtype).to(self.device).eval()
        self.tok = AutoTokenizer.from_pretrained(main)
        name = str(getattr(self.model.config.text_encoder, "_name_or_path", ""))
        if name and "flan-t5" not in name:
            _ol.warn(f"Indic Parler-TTS expects the description tokenizer of {name}; using flan-t5-large's.")
        self.desc_tok = AutoTokenizer.from_pretrained(tok)
        self.sr = int(self.model.config.sampling_rate)

    def supports(self, lang: str) -> bool:
        return lang in {"en", "hi", "kn", "ta", "te", "ml", "mr", "bn", "gu", "or", "as", "ur", "ne", "sa", "kok",
                        "mai", "doi", "brx", "mni", "sat", "sd"}

    @staticmethod
    def description(lang: str, voice: str, tone: str, speed: float) -> str:
        """A Parler-TTS voice description; a named speaker keeps the voice the same from sentence to sentence."""
        names = PARLER_SPEAKERS.get(lang, (None, None))
        name = names[0] if voice == "female" else names[1]
        pace = "slow" if speed < 0.9 else ("fast" if speed > 1.12 else "moderate")
        who = name or f"A {voice} speaker"
        return (f"{who} speaks in {TONES.get(tone, TONES['warm'])} voice at a {pace} pace. The recording is very "
                f"clear and close-up, with no background noise.")

    def say(self, text: str, lang: str, voice: str, tone: str, speed: float, seed: int) -> np.ndarray:
        torch = self.torch
        from transformers import set_seed
        set_seed(int(seed))
        d = self.desc_tok(self.description(lang, voice, tone, speed), return_tensors="pt").to(self.device)
        pr = self.tok(text, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            gen = self.model.generate(input_ids=d.input_ids, attention_mask=d.attention_mask,
                                      prompt_input_ids=pr.input_ids, prompt_attention_mask=pr.attention_mask)
        return gen.to(torch.float32).cpu().numpy().squeeze().astype(np.float32)


def load_voice(spec: _ol.Spec) -> dict:
    """The chosen voice from My voices: voice.json plus the path of its reference recording."""
    vid = str(spec.params.get("voice_id") or "")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,79}", vid):
        _ol.fail("Choose one of My voices (Audio → Clone a voice makes one from a short recording).")
    folder = Path((spec.get("paths") or {}).get("voices") or "") / vid
    try:
        meta = json.loads((folder / "voice.json").read_text("utf-8")) if vid else None
    except (OSError, ValueError):
        meta = None
    if not meta or not (folder / "reference.wav").is_file():
        _ol.fail("Choose one of My voices (Audio → Clone a voice makes one from a short recording).")
    meta.update({"id": vid, "reference": str(folder / "reference.wav")})
    return meta


# Delivery → (Chatterbox exaggeration, CFG weight): more exaggeration is more expressive; a lower CFG weight
# slows the pace (Resemble AI's guidance: 0.5/0.5 by default, 0.7/0.3 for expressive speech).
CHATTERBOX_TONES = {"warm": (0.5, 0.5), "calm": (0.35, 0.5), "lively": (0.75, 0.3), "formal": (0.4, 0.6)}
CHATTERBOX_LANGS = {"ar", "da", "de", "el", "en", "es", "fi", "fr", "he", "hi", "it", "ja", "ko", "ms", "nl", "no",
                    "pl", "pt", "ru", "sv", "sw", "tr", "zh"}
INDICF5_LANGS = {"as", "bn", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te"}


class Chatterbox:
    """A voice from My voices in 23 languages (Chatterbox Multilingual V3). Outputs are PerTh-watermarked."""

    def __init__(self, spec: _ol.Spec):
        ckpt = (spec.get("models") or {}).get("chatterbox-multilingual")
        if not ckpt:
            _ol.fail("Chatterbox's weights are not downloaded: open Engines → Chatterbox and download them.")
        self.voice = load_voice(spec)
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        import torch
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            _ol.warn("No NVIDIA GPU found: Chatterbox runs on the CPU, several times slower than real time.")
        self.model = ChatterboxMultilingualTTS.from_local(ckpt, self.device, t3_model="v3")
        self.model.prepare_conditionals(self.voice["reference"], exaggeration=0.5)
        self.sr = int(self.model.sr)

    def supports(self, lang: str) -> bool:
        return lang in CHATTERBOX_LANGS

    def say(self, text: str, lang: str, voice: str, tone: str, speed: float, seed: int) -> np.ndarray:
        exaggeration, cfg = CHATTERBOX_TONES.get(tone, CHATTERBOX_TONES["warm"])
        if speed < 0.9:
            cfg = min(cfg, 0.3)
        self.torch.manual_seed(int(seed))
        wav = self.model.generate(text, language_id=lang, exaggeration=exaggeration, cfg_weight=cfg)
        return wav.squeeze(0).detach().cpu().numpy().astype(np.float32)


def answer_hub_from_disk(snapshots: dict[str, str]) -> None:
    """Make huggingface_hub.hf_hub_download return files OpenLift already downloaded.

    IndicF5's model code (loaded with trust_remote_code) fetches its own weights and vocabulary with
    hf_hub_download(config.name_or_path, …) — a local folder when loaded offline, which the Hub library
    rejects as a repo id — and the Vocos vocoder by name (2.3.1 GPU run: LocalEntryNotFoundError).
    ``snapshots`` maps repo ids and folders to downloaded snapshot folders. Call this before that code is
    imported, so its ``from huggingface_hub import hf_hub_download`` binds this function."""
    import huggingface_hub

    roots = {str(k): Path(v) for k, v in snapshots.items() if v}
    original = huggingface_hub.hf_hub_download

    def root_of(repo_id) -> Path | None:
        if str(repo_id) in roots:
            return roots[str(repo_id)]
        try:
            p = Path(str(repo_id))
            return next((r for r in roots.values() if p.is_absolute() and r.resolve() == p.resolve()), None)
        except OSError:
            return None

    def hf_hub_download(repo_id, filename, *args, subfolder=None, **kwargs):
        root = root_of(repo_id)
        if root is not None:
            f = (root / subfolder / filename) if subfolder else root / filename
            if f.is_file():
                return str(f)
        return original(repo_id, filename, *args, subfolder=subfolder, **kwargs)

    huggingface_hub.hf_hub_download = hf_hub_download


class IndicF5:
    """A voice from My voices in 11 Indian languages (AI4Bharat's IndicF5). It speaks each line from the voice's
    reference and that reference's transcript; outputs get the same PerTh watermark as Chatterbox's."""

    def __init__(self, spec: _ol.Spec):
        path = (spec.get("models") or {}).get("indicf5")
        if not path:
            _ol.fail("IndicF5's weights are not downloaded: open Engines → IndicF5 and download them (accept "
                     "AI4Bharat's conditions on Hugging Face and add a token in Settings first).")
        self.voice = load_voice(spec)
        if not str(self.voice.get("transcript", "")).strip():
            _ol.fail(f"‘{self.voice.get('name')}’ has no transcript of its reference, which IndicF5 needs: clone it "
                     "again (Clone a voice writes one).")
        vocos = (spec.get("models") or {}).get("vocos-mel-24khz")
        if not vocos:
            _ol.fail("IndicF5's vocoder (Vocos) is not downloaded: open Engines → IndicF5 and download its weights.")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        answer_hub_from_disk({path: path, "ai4bharat/IndicF5": path, "charactr/vocos-mel-24khz": vocos})
        import perth
        import torch
        from transformers import AutoModel
        self.model = AutoModel.from_pretrained(path, trust_remote_code=True)
        if torch.cuda.is_available():
            try:
                self.model = self.model.to("cuda")
            except (RuntimeError, AttributeError) as e:
                _ol.warn(f"IndicF5 stays on the CPU ({str(e)[:120]}).")
        else:
            _ol.warn("No NVIDIA GPU found: IndicF5 runs on the CPU, several times slower than real time.")
        self.watermark = perth.PerthImplicitWatermarker()
        self.sr = 24000

    def supports(self, lang: str) -> bool:
        return lang in INDICF5_LANGS

    def say(self, text: str, lang: str, voice: str, tone: str, speed: float, seed: int) -> np.ndarray:
        import torch
        torch.manual_seed(int(seed))
        a = np.asarray(self.model(text, ref_audio_path=self.voice["reference"], ref_text=self.voice["transcript"]))
        a = a.astype(np.float32) / 32768.0 if a.dtype == np.int16 else a.astype(np.float32)
        return np.asarray(self.watermark.apply_watermark(a.reshape(-1), sample_rate=self.sr), np.float32)


ENGINES = {"parler": Parler, "chatterbox": Chatterbox, "indicf5": IndicF5}


def engine_for(spec: _ol.Spec):
    return ENGINES.get(spec.params.get("engine"), Kokoro)(spec)


def provenance(eng) -> dict | None:
    """For a cloned voice: whose voice, on what consent, which engine, and the watermark."""
    v = getattr(eng, "voice", None)
    if not v:
        return None
    return {"voice": v.get("name"), "voice_id": v.get("id"), "speaker": v.get("speaker"), "consent": v.get("consent"),
            "engine": type(eng).__name__, "watermark": "Resemble AI PerTh (inaudible)",
            "note": "Synthetic speech in a cloned voice, made with OpenLift Studio."}


# ----------------------------------------------------------------------------- text
def pieces(text: str, max_chars: int) -> list[list[str]]:
    """Paragraphs of sentences; sentences longer than max_chars are split at commas or semicolons."""
    paras = [p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    out = []
    for para in paras:
        sents = []
        for s in _timedtext.split_sentences(" ".join(para.split())):
            while len(s) > max_chars:
                cut = max(s.rfind(",", 0, max_chars), s.rfind(";", 0, max_chars), s.rfind("،", 0, max_chars))
                if cut < max_chars // 3:
                    cut = s.rfind(" ", 0, max_chars)
                if cut <= 0:
                    break
                sents.append(s[: cut + 1].strip())
                s = s[cut + 1:].strip()
            if s:
                sents.append(s)
        if sents:
            out.append(sents)
    return out


def speak(eng, text: str, lang: str, p: dict, progress=None) -> tuple[np.ndarray, int, list[dict]]:
    """The whole text, sentence by sentence, with pauses; returns (audio [n, 1], sample rate, cues)."""
    paras = pieces(text, 220 if isinstance(eng, Parler) else 250 if isinstance(eng, (Chatterbox, IndicF5)) else 400)
    total = sum(len(s) for s in paras) or 1
    pause = float(p.get("pause", 0.35))
    chunks, cues, t, done = [], [], 0.0, 0
    for pi, sents in enumerate(paras):
        for si, sent in enumerate(sents):
            a = eng.say(sent, lang, p.get("voice", "female"), p.get("tone", "warm"), float(p.get("speed", 1.0)),
                        int(p.get("seed", 0)))
            sr = eng.sr
            a, _, _ = _audio.trim_silence(a.reshape(-1, 1), sr, pad_s=0.03)
            dur = len(a) / sr
            if dur > 0:
                cues.append({"start": round(t, 3), "end": round(t + dur, 3), "text": _timedtext.wrap_caption(sent)})
            chunks.append(a)
            t += dur
            gap = pause * (2.2 if si == len(sents) - 1 and pi < len(paras) - 1 else 1.0)
            if not (pi == len(paras) - 1 and si == len(sents) - 1):
                chunks.append(np.zeros((int(gap * sr), 1), np.float32))
                t += gap
            done += 1
            if progress:
                progress(done / total, sent)
    if not chunks:
        _ol.fail("There is nothing to read.")
    return np.concatenate(chunks).astype(np.float32), eng.sr, cues


def finish_audio(audio: np.ndarray, sr: int, p: dict) -> np.ndarray:
    pad = np.zeros((int(0.15 * sr), 1), np.float32)
    audio = np.concatenate([pad, audio, pad])
    if p.get("kiosk", True):
        audio, info = _audio.normalise(audio, sr, -16.0, -1.0)
    return audio


def shift(cues: list[dict], dt: float) -> list[dict]:
    return [{**c, "start": round(c["start"] + dt, 3), "end": round(c["end"] + dt, 3)} for c in cues]


# ----------------------------------------------------------------------------- tasks
def narration(spec: _ol.Spec, eng) -> None:
    p = spec.params
    lang = p.get("language", "en")
    if not eng.supports(lang):
        _ol.fail(f"This engine does not speak {lang}.")
    text = str(p.get("prompt") or "").strip()
    name = _ol.file_name(p.get("name"), "narration", space="-")
    tag = "en" if lang == "en-gb" else lang
    fmt = p.get("format", "wav")
    out = spec.out_dir("speech")
    stem, k = f"{name}.{tag}", 2
    while (out / f"{stem}.{fmt}").exists():
        stem, k = f"{name}-{k}.{tag}", k + 1
    base = out / stem
    audio, sr, cues = speak(eng, text, lang, p, lambda f, s: _ol.progress(0.1 + 0.8 * f, s[:60]))
    audio = finish_audio(audio, sr, p)
    cues = shift(cues, 0.15)
    path = out / f"{stem}.{fmt}"
    _audio.save(path, audio, sr)
    seconds = len(audio) / sr
    caps = _timedtext.write_all(cues, base, ("srt", "vtt", "lrc"), lang=tag)
    (out / f"{stem}.txt").write_text(text + "\n", "utf-8")
    pv = provenance(eng)
    if pv:
        (out / f"{stem}.voice.json").write_text(json.dumps(pv, indent=1, ensure_ascii=False), "utf-8")
        _ol.metric("voice", pv["voice"])
    _ol.artifact("audio", path, f"{path.name} · {int(seconds) // 60}:{int(seconds) % 60:02d} · {len(cues)} sentences")
    _ol.artifact("file", caps["srt"], "Captions (SRT)")
    _ol.artifact("file", caps["vtt"], "Captions (WebVTT)")
    _ol.output("speech_path", str(path))
    _ol.output("audio_path", str(path))
    _ol.output("captions", str(caps["vtt"]))
    _ol.metric("length", f"{seconds:.1f} s")
    _ol.metric("sentences", len(cues))


def hotspot_id(h: dict, i: int) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "", str(h.get("id") or f"h{i + 1}")) or f"h{i + 1}"


def lang_of(name: str) -> str | None:
    parts = name.lower().split(".")
    for part in reversed(parts[:-1]):
        if part in ("en", "hi", "kn"):
            return part
    return None


def exhibit(spec: _ol.Spec, eng) -> None:
    """Speak what the exhibit shows where no recording was given, for the Exhibit packager."""
    p = spec.params
    langs = [lg for lg in ("en", "hi", "kn") if lg in (p.get("languages") or "en+hi+kn").split("+")] or ["en"]
    original = spec.input_list("model")[0] if spec.inputs.get("model") else None
    ann = (spec.get("annotations") or {}).get(str(original), {}) if original else {}
    recorded = {lang_of(a.name) or p.get("default_language", "en") for a in spec.input_list("audio")}
    jobs: list[tuple[str, str, str]] = []  # (key, language, text)
    for lg in langs:
        if lg in recorded:
            continue
        title, text = str(p.get(f"title_{lg}") or "").strip(), str(p.get(f"text_{lg}") or "").strip()
        body = ". ".join(x.rstrip(".।") for x in (title, text) if x)
        if body:
            jobs.append(("intro", lg, body + ("।" if lg == "hi" else ".")))
    for i, h in enumerate(ann.get("hotspots") or []):
        hid = hotspot_id(h, i)
        for lg in langs:
            if (h.get("audio") or {}).get(lg):
                continue
            title = str((h.get("title") or {}).get(lg) or "").strip()
            text = str((h.get("text") or {}).get(lg) or "").strip()
            body = ". ".join(x.rstrip(".।") for x in (title, text) if x)
            if body:
                jobs.append((hid, lg, body + ("।" if lg == "hi" else ".")))
    skipped = sorted({lg for _, lg, _ in jobs if not eng.supports(lg)})
    if skipped:
        _ol.warn(f"{', '.join(LANG_NAMES.get(s, s) for s in skipped)}: this engine does not speak it, so those texts "
                 "stay silent. Indic Parler-TTS speaks English, Hindi and Kannada.")
    jobs = [j for j in jobs if eng.supports(j[1])]
    out = spec.out_dir("narration")
    result: dict = {"intro": {}, "hotspots": {}}
    if not jobs:
        _ol.log("Every text already has a recording, or there is no text to speak.")
    for k, (key, lg, body) in enumerate(jobs):
        _ol.progress(0.1 + 0.85 * k / len(jobs), f"{LANG_NAMES[lg]}: {key}")
        q = {**p, "language": lg, "voice": p.get("narrate_voice") or p.get("voice") or "female"}
        audio, sr, _ = speak(eng, body, lg, q)
        audio = finish_audio(audio, sr, q)
        path = out / f"{key}.{lg}.wav"
        _audio.save(path, audio, sr)
        _ol.artifact("audio", path, f"{'Introduction' if key == 'intro' else 'Hotspot ' + key} · {LANG_NAMES[lg]}")
        if key == "intro":
            result["intro"][lg] = str(path)
        else:
            result["hotspots"].setdefault(key, {})[lg] = str(path)
    mp = spec.job_dir / "narration-map.json"
    mp.write_text(json.dumps(result, ensure_ascii=False, indent=1), "utf-8")
    _ol.output("narration_map", str(mp))
    _ol.metric("narration", f"{len(jobs)} spoken text(s)")


def film(spec: _ol.Spec) -> None:
    """The narration of every shot of a storyboard (film/voice/shot-01.wav), and each shot made long enough for it."""
    import _film
    p = spec.params
    story = _film.load(spec)
    lang = story["language"] or p.get("language", "en")
    todo = [s for s in story["shots"] if s["narration"]]
    eng, made = None, 0
    for i, shot in enumerate(todo):
        f = _film.shot_file(spec, "voice", shot, ".wav")
        done = shot_said(f)
        if done == {"text": shot["narration"], "language": lang}:
            continue                                       # continued from an earlier storyboard, unchanged
        if eng is None:
            _ol.progress(0.02, "Loading the voice model")
            eng = engine_for(spec)
            if not eng.supports(lang):
                _ol.fail(f"This engine does not speak {LANG_NAMES.get(lang, lang)}.")
        _ol.progress(0.1 + 0.85 * i / len(todo), f"Shot {shot['id']}: {shot['narration'][:60]}")
        audio, sr, cues = speak(eng, shot["narration"], lang, {**p, "language": lang})
        audio, _ = _audio.normalise(audio, sr, -18.0, -2.0)
        _audio.save(f, audio, sr)
        f.with_suffix(".json").write_text(json.dumps({"text": shot["narration"], "language": lang, "seconds": round(len(audio) / sr, 3),
                                                      "cues": cues, "voice": provenance(eng)}, ensure_ascii=False, indent=1), "utf-8")
        made += 1
    for shot in story["shots"]:
        side = _film.shot_file(spec, "voice", shot, ".json")
        if shot["narration"] and side.exists():
            need = json.loads(side.read_text("utf-8"))["seconds"] + 0.7
            shot["seconds"] = round(max(3.0, min(15.0, need if need > shot["seconds"] or shot["seconds"] - need > 1.5 else shot["seconds"])), 2)
    _film.save(spec, story)
    _ol.metric("narration", f"{len(todo)} shot(s), {made} spoken now")
    _ol.metric("film_length", f"{sum(s['seconds'] for s in story['shots']):.0f} s")


def shot_said(f: Path) -> dict | None:
    try:
        d = json.loads(f.with_suffix(".json").read_text("utf-8"))
        return {"text": d["text"], "language": d["language"]} if f.exists() else None
    except (OSError, ValueError, KeyError):
        return None


def main() -> None:
    spec = _ol.load_spec()
    task = spec.params.get("task", "narration")
    if task == "film":
        film(spec)
        _ol.progress(1.0, "Spoken")
        return
    _ol.progress(0.02, "Loading the voice model")
    eng = engine_for(spec)
    if task == "exhibit":
        exhibit(spec, eng)
    else:
        narration(spec, eng)
    _ol.progress(1.0, "Spoken")


if __name__ == "__main__":
    main()
