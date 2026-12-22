"""Make audio kiosk-ready: the same loudness for every file, peaks under a ceiling, silence trimmed, fades,
seamless loops, one format and sample rate. Videos get the finished sound put back on the same picture.

Environment: audiotools (numpy, scipy, soundfile, pyloudnorm, imageio-ffmpeg).
Inputs: inputs.audio — audio files or videos (their sound is finished).
Params: preset (kiosk | gallery | broadcast | streaming | custom), target_lufs, true_peak, trim, fade_in,
        fade_out, loop, loop_crossfade, channels (keep | mono | stereo), sample_rate (keep | 44100 | 48000),
        format (wav | flac | mp3 | ogg | opus | m4a), video_sound.
Outputs: audio_paths, audio_path, video_paths, report_path
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import _audio
import _ol

PRESETS = {  # integrated loudness (LUFS), true-peak ceiling (dBTP)
    "kiosk": (-16.0, -1.0),      # touch screens, headphones and small speakers; speech and music
    "gallery": (-20.0, -1.0),    # several exhibits sharing a room; background loops
    "broadcast": (-23.0, -1.0),  # EBU R128 (TV, projection with a calibrated sound system)
    "streaming": (-14.0, -1.0),  # YouTube, Instagram, music services
}


def settings(p: dict) -> tuple[float, float]:
    preset = p.get("preset", "kiosk")
    if preset in PRESETS:
        return PRESETS[preset]
    return float(p.get("target_lufs", -16.0)), float(p.get("true_peak", -1.0))


def unique(folder: Path, stem: str, ext: str) -> Path:
    out = folder / f"{stem}.{ext}"
    n = 2
    while out.exists():
        out = folder / f"{stem}-{n}.{ext}"
        n += 1
    return out


def mmss(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 60}:{s % 60:02d}"


def finish(data, sr: int, p: dict, target: float, ceiling: float) -> tuple:
    """One file through the chain; returns (audio, sample rate, info)."""
    info = {"trimmed_s": 0.0, "loop_crossfade_s": 0.0}
    want_sr = p.get("sample_rate", "keep")
    if want_sr != "keep" and int(want_sr) != sr:
        data, sr = _audio.resample(data, sr, int(want_sr)), int(want_sr)
    ch = p.get("channels", "keep")
    if ch == "mono":
        data = _audio.channels(data, 1)
    elif ch == "stereo":
        data = _audio.channels(data, 2)
    if p.get("trim", True):
        data, a, b = _audio.trim_silence(data, sr)
        info["trimmed_s"] = a + b
    if p.get("loop"):
        data, used = _audio.make_loop(data, sr, float(p.get("loop_crossfade", 2.0)))
        info["loop_crossfade_s"] = used
    else:
        data = _audio.fade(data, sr, float(p.get("fade_in", 0.0)), float(p.get("fade_out", 0.0)))
    data, li = _audio.normalise(data, sr, target, ceiling)
    info.update(li)
    info["seconds"] = len(data) / sr
    return data, sr, info


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    files = spec.input_list("audio")
    if not files:
        _ol.fail("Add at least one audio file or video.")
    target, ceiling = settings(p)
    fmt = p.get("format", "wav")
    out_audio = spec.out_dir("audio")
    out_video = None
    rows, audio_paths, video_paths = [], [], []
    _ol.log(f"Target {target:.1f} LUFS, peaks under {ceiling:.1f} dBTP, {_audio.FORMATS[fmt][1]}")
    for i, f in enumerate(files):
        lo, hi = i / len(files), (i + 1) / len(files)
        _ol.progress(lo, f"{f.name}: reading")
        is_video = f.suffix.lower() in _audio.VIDEO_EXT
        try:
            data, sr = _audio.load(f)
        except _audio.NoAudio:
            _ol.warn(f"{f.name} has no sound — skipped.")
            continue
        except (RuntimeError, OSError) as e:
            _ol.warn(f"{f.name} could not be read ({e}) — skipped.")
            continue
        _ol.progress(lo + (hi - lo) * 0.3, f"{f.name}: measuring and levelling")
        keep_sync = is_video and p.get("video_sound", True)
        # A video's sound must stay in step with its picture: no trimming, no loop
        data, sr, info = finish(data, sr, {**p, "trim": False, "loop": False} if keep_sync else p, target, ceiling)
        if not math.isfinite(info["lufs_before"]):
            _ol.warn(f"{f.name} is silent: written unchanged apart from the format.")
        out = unique(out_audio, f.stem, fmt)
        _ol.progress(lo + (hi - lo) * 0.7, f"{f.name}: writing {out.name}")
        _audio.save(out, data, sr)
        audio_paths.append(str(out))
        label = f"{out.stem} · {_audio.fmt_lufs(info['lufs_after'])} LUFS · {mmss(info['seconds'])}"
        if info["loop_crossfade_s"]:
            label += " · loop"
        _ol.artifact("audio", out, label)
        if keep_sync:
            out_video = out_video or spec.out_dir("videos")
            vid = unique(out_video, f.stem, "mp4")
            _ol.progress(lo + (hi - lo) * 0.85, f"{f.name}: putting the sound back on the picture")
            try:
                _audio.mux_video(f, data, sr, vid)
                video_paths.append(str(vid))
                _ol.artifact("video", vid, f"{vid.stem} · finished sound")
            except RuntimeError as e:
                _ol.warn(f"{f.name}: the video could not be rewritten ({e}); the finished sound is in {out.name}.")
        rows.append({
            "file": f.name, "result": out.name, "seconds": round(info["seconds"], 2),
            "lufs_before": round(info["lufs_before"], 2) if math.isfinite(info["lufs_before"]) else "",
            "lufs_after": round(info["lufs_after"], 2) if math.isfinite(info["lufs_after"]) else "",
            "true_peak_before_dbtp": round(info["tp_before"], 2) if math.isfinite(info["tp_before"]) else "",
            "true_peak_after_dbtp": round(info["tp_after"], 2) if math.isfinite(info["tp_after"]) else "",
            "gain_db": round(info["gain_db"], 2), "limited_db": round(info["limited_db"], 2),
            "trimmed_s": round(info["trimmed_s"], 2), "loop_crossfade_s": round(info["loop_crossfade_s"], 2),
        })
        _ol.log(f"{f.name}: {_audio.fmt_lufs(info['lufs_before'])} → {_audio.fmt_lufs(info['lufs_after'])} LUFS, "
                f"peak {info['tp_after']:.1f} dBTP, gain {info['gain_db']:+.1f} dB, limiter {info['limited_db']:.1f} dB")
    if not rows:
        _ol.fail("None of the files had sound to finish.")
    report = spec.job_dir / "loudness-report.csv"
    with open(report, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    _ol.artifact("file", report, "Loudness report (CSV)")
    after = [r["lufs_after"] for r in rows if r["lufs_after"] != ""]
    if after:
        _ol.metric("loudness", f"{min(after):.1f} to {max(after):.1f} LUFS" if len(after) > 1 else f"{after[0]:.1f} LUFS")
    peaks = [r["true_peak_after_dbtp"] for r in rows if r["true_peak_after_dbtp"] != ""]
    if peaks:
        _ol.metric("peak", f"{max(peaks):.1f} dBTP")
    _ol.metric("files", len(rows))
    _ol.output("audio_paths", audio_paths)
    _ol.output("audio_path", audio_paths[0])
    if video_paths:
        _ol.output("video_paths", video_paths)
        _ol.output("video_path", video_paths[0])
    _ol.output("report_path", str(report))
    _ol.progress(1.0, f"{len(rows)} file(s) finished")


if __name__ == "__main__":
    main()
