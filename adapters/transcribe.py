"""Speech (or singing) to subtitles, transcript and timed lyrics with faster-whisper.

Environment: whisper (faster-whisper, CTranslate2; on Linux and Windows also NVIDIA cuBLAS 12 and cuDNN 9 wheels).
Inputs: inputs.media — audio or video files.
Params: language (auto | code), task (transcribe | translate), model, prompt (names and terms), max_chars, words, vad.
Models: whisper-large-v3-turbo | whisper-large-v3 | whisper-small (CTranslate2 conversions).
Outputs: subtitle_map ({media: .vtt}), vtt_path, srt_path, lrc_path, txt_path (first file)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import _ol
import _timedtext

MODEL_IDS = {"turbo": "whisper-large-v3-turbo", "large-v3": "whisper-large-v3", "small": "whisper-small"}


def cuda_library_dirs() -> list[Path]:
    """The cuBLAS and cuDNN libraries that come as Python wheels (nvidia-cublas-cu12, nvidia-cudnn-cu12)."""
    out = []
    try:
        import nvidia  # namespace package of the NVIDIA wheels
    except ImportError:
        return out
    for base in getattr(nvidia, "__path__", []):
        for sub in ("cublas", "cudnn"):
            for leaf in ("lib", "bin"):
                d = Path(base) / sub / leaf
                if d.is_dir():
                    out.append(d)
    return out


def ensure_cuda_libraries() -> None:
    """CTranslate2 loads cuBLAS and cuDNN by name when it starts on the GPU. On Linux the loader only reads
    LD_LIBRARY_PATH when a process starts, so the adapter restarts itself once with the wheel folders on it;
    on Windows the folders are added to the DLL search path."""
    dirs = [str(d) for d in cuda_library_dirs()]
    if not dirs:
        return
    if sys.platform.startswith("linux"):
        cur = os.environ.get("LD_LIBRARY_PATH", "")
        if all(d in cur.split(os.pathsep) for d in dirs) or os.environ.get("OL_CUDA_LIBS_SET"):
            return
        os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(dirs + ([cur] if cur else []))
        os.environ["OL_CUDA_LIBS_SET"] = "1"
        os.execv(sys.executable, [sys.executable, "-u", *sys.argv])
    elif sys.platform == "win32":
        os.environ["PATH"] = os.pathsep.join(dirs + [os.environ.get("PATH", "")])
        for d in dirs:
            try:
                os.add_dll_directory(d)
            except (OSError, AttributeError):
                pass


def load_model(path: str):
    from faster_whisper import WhisperModel
    import ctranslate2
    if ctranslate2.get_cuda_device_count() > 0:
        try:
            return WhisperModel(path, device="cuda", compute_type="float16"), "GPU"
        except (RuntimeError, ValueError, OSError) as e:
            _ol.warn(f"The GPU could not be used ({str(e)[:160]}); transcribing on the CPU instead.")
    threads = max(1, (os.cpu_count() or 4) - 1)
    return WhisperModel(path, device="cpu", compute_type="int8", cpu_threads=threads), "CPU"


def to_cues(segments: list[dict]) -> list[dict]:
    cues = []
    for s in segments:
        text = " ".join(s["text"].split())
        if not text:
            continue
        cue = {"start": s["start"], "end": s["end"], "text": text}
        if s.get("words"):
            cue["words"] = [[w["start"], w["end"], w["word"].strip()] for w in s["words"] if w["word"].strip()]
        cues.append(cue)
    return cues


def subtitle_cues(cues: list[dict], max_chars: int) -> list[dict]:
    """Subtitle-sized cues: at most two lines of max_chars and 6 s, split at word boundaries."""
    out = []
    for c in _timedtext.chunk_cues(cues, max_chars * 2, 6.0):
        out.append({"start": c["start"], "end": c["end"], "text": _timedtext.wrap_caption(c["text"], max_chars)})
    return out


def main() -> None:
    ensure_cuda_libraries()
    spec = _ol.load_spec()
    p = spec.params
    media = spec.input_list("media")
    if not media:
        _ol.fail("Add an audio or video file.")
    model_key = p.get("model", "turbo")
    if p.get("task") == "translate" and model_key == "turbo":
        model_key = "large-v3"
    path = (spec.get("models") or {}).get(MODEL_IDS[model_key])
    if not path:
        _ol.fail(f"Whisper {model_key} is not downloaded: open Engines → Whisper and download it.")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    _ol.progress(0.02, f"Loading Whisper {model_key}")
    model, where = load_model(path)
    _ol.log(f"Whisper {model_key} on the {where}")
    lang = None if p.get("language", "auto") == "auto" else p["language"]
    words = bool(p.get("words", True))
    out = spec.out_dir("subtitles")
    mapping, first, errors = {}, {}, []
    for i, f in enumerate(media):
        lo, hi = 0.05 + 0.93 * i / len(media), 0.05 + 0.93 * (i + 1) / len(media)
        _ol.progress(lo, f"{f.name}: listening")
        try:
            segs, info = model.transcribe(str(f), language=lang, task=p.get("task", "transcribe"), beam_size=5,
                                          initial_prompt=(p.get("prompt") or "").strip() or None,
                                          word_timestamps=words, vad_filter=bool(p.get("vad", True)),
                                          condition_on_previous_text=True,
                                          hallucination_silence_threshold=2.0 if words else None)
            segments = []
            for s in segs:  # decoding runs lazily here, so GPU-library errors surface inside this loop
                segments.append({"start": round(s.start, 3), "end": round(s.end, 3), "text": s.text,
                                 "words": [{"start": round(w.start, 3), "end": round(w.end, 3), "word": w.word,
                                            "probability": round(w.probability, 3)} for w in (s.words or [])]})
                if info.duration:
                    _ol.progress(lo + (hi - lo) * min(1.0, s.end / info.duration), f"{f.name}: {s.text.strip()[:60]}")
        except Exception as e:  # noqa: BLE001 - unreadable media or a library problem: report, carry on
            why = (str(e).strip().splitlines() or [type(e).__name__])[0][:240]
            errors.append(f"{f.name}: {why}")
            _ol.warn(f"{f.name} could not be transcribed ({why}).")
            continue
        cues = to_cues(segments)
        if not cues:
            _ol.warn(f"{f.name}: no speech found.")
            continue
        base = out / f.stem
        subs = subtitle_cues(cues, int(p.get("max_chars", 42)))
        target = "en" if p.get("task") == "translate" else info.language
        files = {
            "srt": base.with_name(base.name + ".srt"), "vtt": base.with_name(base.name + ".vtt"),
            "lrc": base.with_name(base.name + ".lrc"), "txt": base.with_name(base.name + ".txt"),
        }
        files["srt"].write_text(_timedtext.to_srt(subs), "utf-8")
        files["vtt"].write_text(_timedtext.to_vtt(subs, target), "utf-8")
        files["lrc"].write_text(_timedtext.to_lrc(cues, f.stem, words=words), "utf-8")
        files["txt"].write_text(_timedtext.to_text(cues), "utf-8")
        js = base.with_name(base.name + ".json")
        js.write_text(json.dumps({"file": f.name, "language": info.language,
                                  "language_probability": round(info.language_probability, 3),
                                  "task": p.get("task", "transcribe"), "model": model_key,
                                  "duration": round(info.duration, 3), "segments": segments},
                                 ensure_ascii=False, indent=1), "utf-8")
        _ol.artifact("file", files["srt"], f"{f.stem} · subtitles (SRT)")
        _ol.artifact("file", files["vtt"], f"{f.stem} · subtitles (WebVTT)")
        _ol.artifact("file", files["lrc"], f"{f.stem} · timed lyrics (LRC)")
        _ol.artifact("file", files["txt"], f"{f.stem} · transcript")
        mapping[str(f)] = str(files["vtt"])
        if not first:
            first = files
            _ol.metric("language", f"{info.language} ({info.language_probability:.0%})" if lang is None else info.language)
        _ol.log(f"{f.name}: {len(subs)} subtitles, language {info.language}")
    if not mapping:
        _ol.fail("Nothing was transcribed. " + (f"First error: {errors[0]}" if errors else
                                                "No speech was found in the files."))
    _ol.output("subtitle_map", mapping)
    for k in ("vtt", "srt", "lrc", "txt"):
        _ol.output(f"{k}_path", str(first[k]))
    _ol.metric("files", len(mapping))
    _ol.progress(1.0, "Transcribed")


if __name__ == "__main__":
    main()
