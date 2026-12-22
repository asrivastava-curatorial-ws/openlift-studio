"""Audio → Clone a voice: a clean reference cut of someone speaking, with its exact transcript, saved to
My voices for narration in that voice and for the voice changer.

Environment: whisper (faster-whisper with PyAV, numpy).  Models: whisper-large-v3-turbo.
Inputs:  recording: one audio or video file, ideally 10–60 s of one person speaking clearly.
Params:  name, language (auto | code), consent (self | permission), speaker, transcript (optional), model.
Writes   <voices>/<id>/reference.wav: the clearest 6–15 s of speech, cut between words (24 kHz mono)
         <voices>/<id>/voice.json:    name, language, the reference's transcript, the speaker and their consent
Outputs: voice_id, voice_dir
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import time
import wave
from pathlib import Path

import numpy as np

import _ol
import transcribe

SR = 24000
MIN_S, BEST_S, MAX_S = 6.0, 11.0, 15.0
BREAK = re.compile(r"[.?!।॥,;:]$")


def decode(path: Path, sr: int) -> np.ndarray:
    """Mono float32 samples at ``sr`` from any audio or video file (faster-whisper's PyAV decoder)."""
    from faster_whisper.audio import decode_audio
    try:
        return np.asarray(decode_audio(str(path), sampling_rate=sr), np.float32)
    except Exception as e:  # noqa: BLE001 - no sound in it, or a file PyAV cannot read
        _ol.fail(f"The sound of {path.name} could not be read ({str(e).strip()[:160]}).")


def phrases(words: list[dict]) -> list[dict]:
    """Words grouped into phrases that end at punctuation, a pause of 0.35 s or 5 s of speech."""
    out: list[dict] = []
    cur: list[dict] = []
    for i, w in enumerate(words):
        cur.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        if (nxt is None or BREAK.search(w["word"].strip()) or nxt["start"] - w["end"] > 0.35
                or w["end"] - cur[0]["start"] > 5.0):
            out.append({"start": cur[0]["start"], "end": cur[-1]["end"],
                        "text": "".join(x["word"] for x in cur).strip(),
                        "p": float(np.mean([x["probability"] for x in cur]))})
            cur = []
    return out


def best_window(units: list[dict]) -> tuple[float, float, str] | None:
    """The run of phrases, 6–15 s long, with the most confident speech, preferring about 11 s."""
    best, best_score = None, -1e9
    for i in range(len(units)):
        for j in range(i, len(units)):
            start, end = units[i]["start"], units[j]["end"]
            dur = end - start
            if dur > MAX_S:
                break
            if dur < MIN_S:
                continue
            speech = sum(u["end"] - u["start"] for u in units[i:j + 1]) / dur   # little silence inside
            score = float(np.mean([u["p"] for u in units[i:j + 1]])) + 0.3 * speech - 0.02 * abs(dur - BEST_S)
            if score > best_score:
                best_score = score
                best = (start, end, " ".join(u["text"] for u in units[i:j + 1]))
    return best


def tidy(a: np.ndarray) -> np.ndarray:
    """No DC offset, speech at about −20 dBFS RMS (peaks under −1 dBFS), 20 ms fades."""
    if not len(a):
        return a
    a = a - float(np.mean(a))
    rms = float(np.sqrt(np.mean(a ** 2)))
    if rms > 1e-5:
        a = a * (0.1 / rms)
    peak = float(np.max(np.abs(a)))
    if peak > 0.89:
        a = a * (0.89 / peak)
    n = min(len(a) // 2, int(0.02 * SR))
    if n:
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
        a[:n] *= ramp
        a[-n:] *= ramp[::-1]
    return a.astype(np.float32)


def write_wav(path: Path, a: np.ndarray, sr: int = SR) -> None:
    pcm = (np.clip(a, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40]
    return f"{s or 'voice'}-{dt.datetime.now():%Y%m%d-%H%M%S}"


def main() -> None:
    transcribe.ensure_cuda_libraries()
    spec = _ol.load_spec()
    p = spec.params
    name = " ".join(str(p.get("name", "")).split())[:80]
    if not name:
        _ol.fail("Give the voice a name (e.g. ‘Curator, Kannada’).")
    basis = p.get("consent", "")
    speaker = " ".join(str(p.get("speaker", "")).split())[:120]
    if basis not in ("self", "permission"):
        _ol.fail("Confirm that this is your own voice or that the person speaking agreed to have their voice "
                 "cloned. OpenLift does not clone a voice without that.")
    if basis == "permission" and not speaker:
        _ol.fail("Write the name of the person whose voice this is (they agreed to have it cloned).")
    speaker = speaker or name
    files = spec.input_list("recording")
    if not files:
        _ol.fail("Add a recording of the voice: 10–60 seconds of one person speaking clearly.")
    src = files[0]
    voices_root = Path((spec.get("paths") or {}).get("voices") or "")
    if not str(voices_root) or str(voices_root) == ".":
        _ol.fail("OpenLift did not say where My voices are kept (paths.voices).")

    _ol.progress(0.03, f"Reading {src.name}")
    audio16 = decode(src, 16000)
    seconds = len(audio16) / 16000
    if seconds < 4:
        _ol.fail(f"{src.name} is only {seconds:.1f} s long: record 10–60 seconds of the person speaking.")

    path = (spec.get("models") or {}).get(transcribe.MODEL_IDS[p.get("model", "turbo")])
    if not path:
        _ol.fail("Whisper is not downloaded: open Engines → Whisper and download it.")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    _ol.progress(0.08, "Loading Whisper")
    model, where = transcribe.load_model(path)
    lang = p.get("language", "auto")
    _ol.progress(0.15, f"Finding the clearest speech ({where})")
    segs, info = model.transcribe(audio16, language=None if lang == "auto" else lang, beam_size=5,
                                  word_timestamps=True, vad_filter=True, condition_on_previous_text=False)
    words = [{"start": w.start, "end": w.end, "word": w.word, "probability": w.probability}
             for s in segs for w in (s.words or [])]
    lang = info.language if lang == "auto" else lang
    speech = sum(w["end"] - w["start"] for w in words)
    if speech < 4:
        _ol.fail(f"Only {speech:.1f} s of speech was found in {src.name}: record 10–60 seconds of one person "
                 "speaking clearly, with little background sound.")
    window = best_window(phrases(words))
    own = " ".join(str(p.get("transcript", "")).split())
    if own and seconds <= MAX_S + 1:          # a short clip and its own transcript: used whole
        start, end, text = words[0]["start"], words[-1]["end"], own
    elif window:
        start, end, text = window
    else:                                     # all speech is shorter than 6 s: take all of it
        start, end = words[0]["start"], words[-1]["end"]
        text = " ".join(u["text"] for u in phrases(words))
        _ol.warn(f"The recording has {speech:.0f} s of speech; 10 s or more clones a voice more faithfully.")

    _ol.progress(0.8, "Cutting and cleaning the reference")
    a24 = decode(src, SR)
    lo, hi = max(0, int((start - 0.12) * SR)), min(len(a24), int((end + 0.2) * SR))
    ref = tidy(a24[lo:hi].copy())
    vid = slug(name)
    folder = voices_root / vid
    folder.mkdir(parents=True, exist_ok=True)
    write_wav(folder / "reference.wav", ref)
    now = time.time()
    statement = (f"{speaker} is the person speaking in this recording and chose to have their voice cloned."
                 if basis == "self" else
                 f"{speaker}, the person speaking in this recording, agreed to have their voice cloned.")
    meta = {"name": name, "description": str(p.get("description", "")).strip()[:200], "language": lang,
            "transcript": text, "speaker": speaker,
            "consent": {"basis": basis, "speaker": speaker, "statement": statement,
                        "confirmed": dt.datetime.fromtimestamp(now).isoformat(timespec="seconds")},
            "source": src.name, "reference_seconds": round(len(ref) / SR, 2), "created": now}
    (folder / "voice.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), "utf-8")
    _ol.log(f"reference {start:.2f}–{end:.2f} s of {src.name}: {text}")
    _ol.artifact("audio", folder / "reference.wav", f"{name} · reference ({len(ref) / SR:.1f} s)")
    _ol.artifact("file", folder / "voice.json", "Voice details and consent")
    _ol.metric("reference_s", round(len(ref) / SR, 1))
    _ol.metric("language", lang)
    _ol.output("voice_id", vid)
    _ol.output("voice_dir", str(folder))
    _ol.progress(1.0, f"‘{name}’ is in My voices")


if __name__ == "__main__":
    main()
