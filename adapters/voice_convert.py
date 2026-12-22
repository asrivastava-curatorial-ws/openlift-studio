"""Speech → Another voice (voice changer): the speech in recordings or videos re-spoken in a voice from My
voices by Chatterbox's voice conversion (S3Gen). The words, timing and intonation stay; only the voice changes.
With "keep the background", Demucs separates the speech first (step before) and the music and sound go back
underneath. Every result carries Resemble AI's inaudible PerTh watermark and a .voice.json that says whose
voice it is and on what consent.

Environment: chatterbox (torch, chatterbox, soundfile, scipy, imageio-ffmpeg).
Models:  chatterbox-multilingual (its s3gen.pt and conds.pt).
Inputs:  song: recordings or videos (the same input id as the Demucs step, which reads it too).
Params:  voice_id, keep_background, format.   Earlier outputs: stem_dirs (vocals + instrumental per input).
Outputs: converted (list of files), audio_path (first audio), video_path (first video)
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np

import _audio
import _ol
import tts

PIECE_S = 20.0


def pieces(a: np.ndarray, sr: int, max_s: float = PIECE_S) -> list[tuple[int, int]]:
    """Spans of at most max_s, each cut at the quietest 50 ms in the last 40 % before its limit."""
    n, step = len(a), int(max_s * sr)
    if n <= step:
        return [(0, n)]
    win = max(1, int(0.05 * sr))
    env = np.sqrt(np.convolve(a.astype(np.float64) ** 2, np.ones(win) / win, mode="same"))
    spans, start = [], 0
    while n - start > step:
        lo, hi = start + int(step * 0.6), start + step
        cut = lo + int(np.argmin(env[lo:hi]))
        spans.append((start, cut))
        start = cut
    spans.append((start, n))
    return spans


def fit(a: np.ndarray, n: int) -> np.ndarray:
    """Exactly n samples, so every piece keeps its place against the picture and the background."""
    return a[:n] if len(a) >= n else np.concatenate([a, np.zeros(n - len(a), np.float32)])


def load_vc(ckpt: str):
    """Chatterbox's voice changer from the multilingual download (the same S3Gen weights as its s3gen.pt)."""
    import torch
    from chatterbox.models.s3gen import S3Gen
    from chatterbox.vc import ChatterboxVC

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        _ol.warn("No NVIDIA GPU found: the voice changer runs on the CPU, slower than real time.")
    s3gen = S3Gen()
    s3gen.load_state_dict(torch.load(Path(ckpt) / "s3gen.pt", map_location="cpu", weights_only=True), strict=False)
    s3gen.to(device).eval()
    ref = None
    conds = Path(ckpt) / "conds.pt"
    if conds.exists():
        ref = torch.load(conds, map_location="cpu", weights_only=True)["gen"]
    return ChatterboxVC(s3gen, device, ref_dict=ref)


def convert(vc, mono: np.ndarray, sr: int, work: Path, progress) -> np.ndarray:
    """The voice track in the target voice, at the changer's sample rate, piece by piece, same length."""
    import soundfile as sf

    spans = pieces(mono, sr)
    out = []
    for k, (s, e) in enumerate(spans):
        tmp = work / f"piece_{k:04d}.wav"
        sf.write(str(tmp), mono[s:e], sr, subtype="PCM_16")
        w = vc.generate(str(tmp)).squeeze(0).detach().cpu().numpy().astype(np.float32)
        out.append(fit(w, round((e - s) * vc.sr / sr)))
        progress((k + 1) / len(spans))
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    files = spec.input_list("song")
    if not files:
        _ol.fail("Add the recordings or videos whose voice should change.")
    voice = tts.load_voice(spec)
    ckpt = (spec.get("models") or {}).get("chatterbox-multilingual")
    if not ckpt:
        _ol.fail("Chatterbox's weights are not downloaded: open Engines → Chatterbox and download them.")
    stem_dirs = (spec.get("outputs") or {}).get("stem_dirs") or []
    keep = bool(p.get("keep_background", True)) and len(stem_dirs) == len(files)
    if p.get("keep_background", True) and not keep:
        _ol.warn("The background was not separated, so the whole sound track is converted.")
    fmt = p.get("format", "wav")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    _ol.progress(0.03, "Loading the voice changer")
    vc = load_vc(ckpt)
    vc.set_target_voice(voice["reference"])
    out = spec.out_dir("converted")
    made, first_audio, first_video = [], None, None
    pv = {"voice": voice.get("name"), "voice_id": voice.get("id"), "speaker": voice.get("speaker"),
          "consent": voice.get("consent"), "engine": "Chatterbox voice conversion",
          "watermark": "Resemble AI PerTh (inaudible)",
          "note": "Speech re-spoken in a cloned voice, made with OpenLift Studio."}
    with tempfile.TemporaryDirectory(prefix="ol-vc-") as tmp:
        for i, f in enumerate(files):
            lo, hi = 0.08 + 0.9 * i / len(files), 0.08 + 0.9 * (i + 1) / len(files)
            _ol.progress(lo, f"{f.name}: changing the voice")
            try:
                speech, sr = _audio.load(Path(stem_dirs[i]) / "vocals.wav" if keep else f)
            except _audio.NoAudio:
                _ol.warn(f"{f.name} has no sound; skipped.")
                continue
            mono = speech.mean(axis=1) if speech.ndim == 2 else speech
            changed = convert(vc, mono.astype(np.float32), sr, Path(tmp),
                              lambda frac: _ol.progress(lo + (hi - lo) * 0.9 * frac, f"{f.name}: changing the voice"))
            mix = changed.reshape(-1, 1)
            if keep:
                bg, bsr = _audio.load(Path(stem_dirs[i]) / "instrumental.wav")
                bg = _audio.channels(_audio.resample(bg, bsr, vc.sr), 1)
                n = max(len(mix), len(bg))
                mix = np.pad(mix, ((0, n - len(mix)), (0, 0))) + np.pad(bg, ((0, n - len(bg)), (0, 0)))
            peak = float(np.max(np.abs(mix))) if len(mix) else 0.0
            if peak > 0.97:
                mix = mix * (0.97 / peak)
            stem = f"{f.stem}.{voice['id']}"
            if f.suffix.lower() in _audio.VIDEO_EXT:
                ext = f.suffix.lower() if f.suffix.lower() in (".mov", ".mkv") else ".mp4"   # AAC sound fits these
                video = _audio.mux_video(f, mix, vc.sr, out / f"{stem}{ext}")
                _ol.artifact("video", video, f"{f.name} in ‘{voice.get('name')}’")
                made.append(str(video))
                first_video = first_video or str(video)
                path = _audio.save(out / f"{stem}.{fmt}", mix, vc.sr)
            else:
                path = _audio.save(out / f"{stem}.{fmt}", mix, vc.sr)
                made.append(str(path))
            _ol.artifact("audio", path, f"{f.name} in ‘{voice.get('name')}’")
            (out / f"{stem}.voice.json").write_text(json.dumps({**pv, "source": f.name}, indent=1, ensure_ascii=False),
                                                     "utf-8")
            first_audio = first_audio or str(path)
    if not made:
        _ol.fail("No file could be converted.")
    _ol.output("converted", made)
    _ol.output("audio_path", first_audio)
    if first_video:
        _ol.output("video_path", first_video)
    _ol.metric("voice", voice.get("name"))
    _ol.metric("files", len(made))
    _ol.progress(1.0, f"{len(made)} file(s) in ‘{voice.get('name')}’")


if __name__ == "__main__":
    main()
