"""Timed text on video: karaoke-style lyric videos for songs (LRC with line or word timing, SRT, VTT), and
captioned copies of videos (subtitles burned into the picture).

Environment: audiotools (numpy, soundfile, Pillow with raqm, imageio-ffmpeg). Fonts: adapters/assets/fonts
(Noto, SIL OFL 1.1) — Latin, Devanagari, Bengali, Gurmukhi, Gujarati, Oriya, Tamil, Telugu, Kannada, Malayalam.
Inputs: inputs.<media_key> (a song, or the video to caption), inputs.lyrics (optional .lrc/.srt/.vtt; default:
        the file of the same name next to the song, or the previous step's output named by params.source_output),
        inputs.background (optional picture or video behind the lyrics).
Params: mode (lyrics | captions), size, fps, theme, title, subtitle, visualiser, progress_bar, font_scale,
        caption_position (bottom | top), media_key, source_output.
Outputs: video_path
"""

from __future__ import annotations

import json
import re
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np

import _audio
import _ol
import _textlayer as tl
import _timedtext

THEMES = {
    "dark": {"bg": ("#0d1117", "#1c2541"), "text": "#e6edf3", "dim": "#8b949e", "hl": "#ffd33d", "accent": "#58a6ff", "stroke": "#000000"},
    "light": {"bg": ("#ffffff", "#dde4ee"), "text": "#1f2328", "dim": "#6e7781", "hl": "#cf222e", "accent": "#0969da", "stroke": "#ffffff"},
    "indigo": {"bg": ("#0b1026", "#2a3a8c"), "text": "#f0f3ff", "dim": "#97a3d6", "hl": "#ffcf5c", "accent": "#7aa2ff", "stroke": "#000000"},
    "sunset": {"bg": ("#2b1033", "#a8432b"), "text": "#fff4e6", "dim": "#e0b4a5", "hl": "#ffe066", "accent": "#ffb347", "stroke": "#1a0a10"},
}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


# ----------------------------------------------------------------------------- inputs
def timed_text_for(spec: _ol.Spec, media: Path, duration: float) -> tuple[list[dict], Path | None]:
    p = spec.params
    candidates = list(spec.input_list("lyrics"))
    src = spec.outputs.get(p.get("source_output") or "")
    if isinstance(src, dict):  # {media path: timed text} from Speech → Subtitles
        src = src.get(str(media))
    if src:
        candidates.insert(0, Path(src))
    sib = _timedtext.sibling(media)
    if sib:
        candidates.append(sib)
    for c in candidates:
        if c.is_file() and c.suffix.lower() in _timedtext.TIMED_EXT:
            cues = _timedtext.read(c, duration)
            if cues:
                return cues, c
    return [], None


def song_title(media: Path, p: dict, source: Path | None = None) -> str:
    if p.get("title", "").strip():
        return p["title"].strip()
    if source is not None and source.suffix.lower() == ".lrc":
        tags = _timedtext.lrc_tags(source.read_text("utf-8-sig", errors="replace"))
        if tags.get("ti"):
            return tags["ti"]
    side = media.with_suffix(".json")
    if side.is_file():
        try:
            meta = json.loads(side.read_text("utf-8"))
            if meta.get("title"):
                return str(meta["title"])
        except (OSError, ValueError):
            pass
    return re.sub(r"[-_]+\d*$", "", media.stem).replace("-", " ").replace("_", " ").strip().title()


def probe_video(path: Path) -> tuple[int, int, float]:
    """Picture size after rotation (rounded to even numbers) and frame rate."""
    cmd = [_audio.ffmpeg(), "-hide_banner", "-nostdin", "-i", str(path), "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
           "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    err = r.stderr.decode("utf-8", "replace")
    out = err.split("Output #0", 1)[-1]
    m = re.search(r"Video: rawvideo.*?,\s*(\d{2,5})x(\d{2,5})[\s,\[]", out)
    if not m:
        raise RuntimeError(f"{path.name} has no picture that ffmpeg can read")
    fps = re.search(r"(\d+(?:\.\d+)?) fps", err) or re.search(r"(\d+(?:\.\d+)?) tbr", err)
    return int(m.group(1)), int(m.group(2)), float(fps.group(1)) if fps else 30.0


# ----------------------------------------------------------------------------- backgrounds
def gradient(W: int, H: int, top: str, bottom: str) -> np.ndarray:
    a, b = np.array(tl.hex_rgb(top), np.float32), np.array(tl.hex_rgb(bottom), np.float32)
    t = np.linspace(0, 1, H, dtype=np.float32)[:, None]
    col = a * (1 - t) + b * t
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    vig = 1 - 0.35 * (((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2) / 2
    return (col[:, None, :] * vig[..., None]).clip(0, 255).astype(np.uint8)


def picture(path: Path, W: int, H: int, darken: float) -> np.ndarray:
    from PIL import Image, ImageFilter
    im = Image.open(path).convert("RGB")
    s = max(W / im.width, H / im.height)
    im = im.resize((max(W, round(im.width * s)), max(H, round(im.height * s))), Image.LANCZOS)
    x, y = (im.width - W) // 2, (im.height - H) // 2
    im = im.crop((x, y, x + W, y + H))
    small = im.resize((W // 4, H // 4), Image.BILINEAR).filter(ImageFilter.GaussianBlur(max(2, H // 240)))
    im = small.resize((W, H), Image.BILINEAR)
    return (np.asarray(im, np.float32) * darken).astype(np.uint8)


class VideoFrames:
    """Frames of a video from an ffmpeg pipe, at W×H and fps; loops it when asked."""

    def __init__(self, path: Path, W: int, H: int, fps: float, loop: bool, filters: str = ""):
        vf = f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},fps={fps}" + (f",{filters}" if filters else "")
        cmd = [_audio.ffmpeg(), "-hide_banner", "-nostdin", "-loglevel", "error"]
        if loop:
            cmd += ["-stream_loop", "-1"]
        cmd += ["-i", str(path), "-an", "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        self.size = W * H * 3
        self.shape = (H, W, 3)
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)

    def read(self) -> np.ndarray | None:
        buf = self.proc.stdout.read(self.size)
        if len(buf) < self.size:
            return None
        return np.frombuffer(buf, np.uint8).reshape(self.shape).copy()

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()


# ----------------------------------------------------------------------------- visualiser
def spectrum(mono: np.ndarray, sr: int, fps: float, n: int, bands: int = 48) -> np.ndarray:
    """Level per frequency band per video frame, 0..1, with a gentle fall so the bars do not flicker."""
    win = 2048
    hop = sr / fps
    x = np.concatenate([np.zeros(win), mono.astype(np.float32), np.zeros(win)])
    w = np.hanning(win).astype(np.float32)
    freqs = np.fft.rfftfreq(win, 1 / sr)
    edges = np.searchsorted(freqs, np.geomspace(40, min(14000, sr * 0.45), bands + 1))
    for i in range(1, len(edges)):
        edges[i] = max(edges[i], edges[i - 1] + 1)
    out = np.zeros((n, bands), np.float32)
    view = np.lib.stride_tricks.sliding_window_view(x, win)
    for k0 in range(0, n, 256):
        ks = np.arange(k0, min(n, k0 + 256))
        starts = np.clip((ks * hop).astype(np.int64) + win // 2, 0, len(view) - 1)
        mag = np.abs(np.fft.rfft(view[starts] * w, axis=1))
        csum = np.concatenate([np.zeros((len(ks), 1), np.float32), np.cumsum(mag, axis=1)], axis=1)
        band = (csum[:, edges[1:]] - csum[:, edges[:-1]]) / (edges[1:] - edges[:-1])
        out[ks] = 20 * np.log10(band + 1e-6)
    lo = np.percentile(out, 10, axis=0)
    hi = np.percentile(out, 99.5, axis=0)
    out = ((out - lo) / np.maximum(hi - lo, 1e-3)).clip(0, 1) ** 1.4
    for k in range(1, n):
        out[k] = np.maximum(out[k], out[k - 1] * 0.82)
    return out


# ----------------------------------------------------------------------------- karaoke timing
def word_spans(cue: dict) -> list[tuple[float, float]]:
    words = cue["text"].split()
    if cue.get("words") and len(cue["words"]) == len(words):
        return [(w[0], w[1]) for w in cue["words"]]
    start, end = cue["start"], cue["end"]
    sing = max(0.6, min(end - start, (end - start) * 0.9))
    lens = np.array([max(1, len(w)) for w in words], np.float64)
    edges = start + sing * np.concatenate([[0], np.cumsum(lens) / lens.sum()])
    return [(float(edges[i]), float(edges[i + 1])) for i in range(len(words))]


def active(cues: list[dict], t: float) -> int:
    """Index of the line on screen at time t (the last one started), or -1 before the first."""
    lo, hi = 0, len(cues)
    while lo < hi:
        mid = (lo + hi) // 2
        if cues[mid]["start"] <= t:
            lo = mid + 1
        else:
            hi = mid
    return lo - 1


# ----------------------------------------------------------------------------- main
def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    mode = p.get("mode", "lyrics")
    media_items = spec.input_list(p.get("media_key", "song"))
    if not media_items:
        _ol.fail("Add the song (or the video to caption).")
    if mode == "captions":
        videos = [m for m in media_items if m.suffix.lower() in _audio.VIDEO_EXT]
        if not videos:
            _ol.fail("Captions are burned into a video: choose a video file.")
        made = [make(spec, v, mode, (i / len(videos), (i + 1) / len(videos))) for i, v in enumerate(videos)]
    else:
        made = [make(spec, media_items[0], mode, (0.0, 1.0))]
    made = [m for m in made if m]
    if not made:
        _ol.fail("No video was made.")
    _ol.output("video_path", str(made[0]))
    _ol.output("video_paths", [str(m) for m in made])
    _ol.progress(1.0, "Video ready")


def make(spec: _ol.Spec, media: Path, mode: str, band: tuple[float, float]) -> Path | None:
    """One video: a lyric video of a song, or a captioned copy of a video. Returns its path."""
    p = spec.params
    lo, hi = band

    if mode == "captions":
        W, H, fps = probe_video(media)
        duration = _audio.video_duration(media)
    else:
        W, H = (int(v) for v in str(p.get("size", "1920x1080")).lower().split("x"))
        fps = float(p.get("fps", 30))
        duration = None
    _ol.progress(lo + (hi - lo) * 0.01, f"{media.name}: reading the sound")
    try:
        audio, sr = _audio.load(media)
    except _audio.NoAudio:
        if mode != "captions":
            _ol.fail(f"{media.name} has no sound.")
        audio, sr = np.zeros((int(duration * 48000), 1), np.float32), 48000
    duration = duration or len(audio) / sr
    cues, source = timed_text_for(spec, media, duration)
    if not cues:
        if mode == "captions":
            _ol.warn(f"{media.name}: no captions to put on it (nothing was said?) — skipped.")
            return None
        _ol.fail("No timed lyrics or captions found. Add an .lrc, .srt or .vtt file (Text → Song and "
                 "Speech → Subtitles make them), or keep one with the same name next to the song.")
    _ol.log(f"{len(cues)} lines from {source.name if source else 'the previous step'}; {W}×{H} at {fps:g} fps, "
            f"{duration:.1f} s")

    theme = THEMES.get(p.get("theme", "dark"), THEMES["dark"])
    scale = float(p.get("font_scale", 1.0))
    portrait = H > W
    n_frames = int(round(duration * fps))

    bg_static, bg_video = None, None
    backgrounds = spec.input_list("background")
    if mode == "captions":
        bg_video = VideoFrames(media, W, H, fps, loop=False)
    elif backgrounds and backgrounds[0].suffix.lower() in _audio.VIDEO_EXT:
        bg_video = VideoFrames(backgrounds[0], W, H, fps, loop=True,
                               filters="boxblur=8:1,colorlevels=romax=0.45:gomax=0.45:bomax=0.45")
    elif backgrounds and backgrounds[0].suffix.lower() in IMAGE_EXT:
        bg_static = picture(backgrounds[0], W, H, 0.45 if p.get("theme", "dark") != "light" else 0.9)
    else:
        bg_static = gradient(W, H, *theme["bg"])

    if mode == "captions":
        px = int(round(min(W, H) * 0.055 * scale))
        max_w = int(W * 0.84)
    else:
        px = int(round((W * 0.082 if portrait else H * 0.072) * scale))
        max_w = int(W * (0.88 if portrait else 0.84))
    side_px = int(px * 0.62)

    @lru_cache(maxsize=12)
    def layers(i: int, kind: str) -> tl.Layer:
        text = cues[i]["text"].replace("\n", " ") if mode != "captions" else cues[i]["text"]
        if kind == "base":
            return tl.render(text, px, theme["text"] if mode != "captions" else "#ffffff", max_w,
                             stroke=theme["stroke"] if mode != "captions" else None)
        if kind == "hl":
            return tl.render(text, px, theme["hl"], max_w, stroke=theme["stroke"])
        return tl.render(text, side_px, theme["dim"], max_w, stroke=theme["stroke"])

    title = song_title(media, p, source) if mode != "captions" else ""
    subtitle = p.get("subtitle", "").strip()
    head = tl.render(title, int(H * 0.034), theme["text"], int(W * 0.7), stroke=theme["stroke"], align="left") if title else None
    sub = tl.render(subtitle, int(H * 0.024), theme["dim"], int(W * 0.7), stroke=theme["stroke"], align="left") if subtitle else None
    card_title = tl.render(title, int(px * 1.15), theme["text"], max_w, stroke=theme["stroke"]) if title else None
    card_sub = tl.render(subtitle, side_px, theme["dim"], max_w, stroke=theme["stroke"]) if subtitle else None

    bars = None
    if mode != "captions" and p.get("visualiser", True):
        _ol.progress(lo + (hi - lo) * 0.03, "Analysing the music for the visualiser")
        bars = spectrum(audio.mean(axis=1), sr, fps, n_frames)
    accent = tl.hex_rgb(theme["accent"])
    out = spec.out_dir("videos") / f"{media.stem}-{'captioned' if mode == 'captions' else 'lyrics'}.mp4"
    k = 2
    while out.exists():
        out = out.with_name(f"{media.stem}-{'captioned' if mode == 'captions' else 'lyrics'}-{k}.mp4")
        k += 1

    enc = [_audio.ffmpeg(), "-hide_banner", "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", f"{fps:g}", "-i", "-", "-i", str(media),
           "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "256k", "-shortest", "-movflags", "+faststart", str(out)]
    proc = subprocess.Popen(enc, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    frame = np.empty((H, W, 3), np.uint8)
    margin = int(H * 0.045)
    first = cues[0]["start"]
    written = 0
    try:
        for f in range(n_frames):
            t = f / fps
            if bg_video is not None:
                img = bg_video.read()
                if img is None:
                    if mode == "captions":
                        break
                    img = frame  # background video ended early: hold its last frame
                frame[:] = img
            else:
                frame[:] = bg_static
            i = active(cues, t)
            if mode == "captions":
                if i >= 0 and t < cues[i]["end"]:
                    L = layers(i, "base")
                    pad = int(px * 0.35)
                    x = (W - L.w) // 2
                    y = H - margin - L.h - pad if p.get("caption_position", "bottom") == "bottom" else margin + pad
                    tl.box(frame, x - pad, y - pad // 2, x + L.w + pad, y + L.h + pad // 2, (0, 0, 0), 0.62)
                    tl.blend(frame, L.rgba, x, y)
            else:
                if head is not None:
                    tl.blend(frame, head.rgba, margin, margin, 0.9)
                    if sub is not None:
                        tl.blend(frame, sub.rgba, margin, margin + head.h + 4, 0.9)
                cy = int(H * (0.47 if bars is not None else 0.5))
                if i < 0 or (t >= cues[i]["end"] and (i + 1 >= len(cues) or cues[i + 1]["start"] - cues[i]["end"] > 3)):
                    # before the first line, or a long instrumental gap: a title card, then the next line in waiting
                    nxt = i + 1
                    if i < 0 and card_title is not None and first - t > 1.0:
                        a = min(1.0, (first - t - 1.0) / 0.6)
                        tl.blend(frame, card_title.rgba, (W - card_title.w) // 2, cy - card_title.h // 2, a)
                        if card_sub is not None:
                            tl.blend(frame, card_sub.rgba, (W - card_sub.w) // 2, cy + card_title.h // 2 + 8, a)
                    elif nxt < len(cues):
                        L = layers(nxt, "dim")
                        tl.blend(frame, L.rgba, (W - L.w) // 2, cy - L.h // 2, 0.75)
                else:
                    cur = layers(i, "base")
                    hl = layers(i, "hl")
                    x0, y0 = (W - cur.w) // 2, cy - cur.h // 2
                    a = min(1.0, (t - cues[i]["start"]) / 0.18)
                    tl.blend(frame, cur.rgba, x0, y0, a)
                    for (bx0, by0, bx1, by1), (ws, we) in zip(hl.boxes, word_spans(cues[i])):
                        if t >= we:
                            frac = 1.0
                        elif t > ws:
                            frac = (t - ws) / max(1e-3, we - ws)
                        else:
                            break
                        sub_rgba = hl.rgba[max(0, by0):by1]
                        tl.blend(frame, sub_rgba, x0, y0 + max(0, by0), a, clip=(bx0, int(bx0 + (bx1 - bx0) * frac)))
                    gap = int(px * 0.45)
                    if i > 0:
                        P = layers(i - 1, "dim")
                        tl.blend(frame, P.rgba, (W - P.w) // 2, y0 - gap - P.h, 0.55)
                    if i + 1 < len(cues):
                        N = layers(i + 1, "dim")
                        tl.blend(frame, N.rgba, (W - N.w) // 2, y0 + cur.h + gap, 0.8)
                if bars is not None:
                    nb = bars.shape[1]
                    span = W * 0.8
                    bw = span / nb
                    base_y = H - margin
                    for b in range(nb):
                        hgt = int(bars[f, b] * H * 0.13) + 2
                        bx = int(W * 0.1 + b * bw)
                        tl.box(frame, bx, base_y - hgt, bx + max(2, int(bw * 0.62)), base_y, accent, 0.5)
                if p.get("progress_bar", True):
                    tl.box(frame, 0, H - 6, W, H, (128, 128, 128), 0.25)
                    tl.box(frame, 0, H - 6, int(W * t / duration), H, accent, 0.9)
            proc.stdin.write(frame.tobytes())
            written += 1
            if f % max(1, n_frames // 50) == 0:
                _ol.progress(lo + (hi - lo) * (0.05 + 0.93 * f / n_frames),
                             f"{media.name}: {int(t) // 60}:{int(t) % 60:02d} / {int(duration) // 60}:{int(duration) % 60:02d}")
        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", "replace")
        if proc.wait() != 0:
            _ol.fail(f"The video could not be encoded: {err[-500:]}")
    except BrokenPipeError:
        err = proc.stderr.read().decode("utf-8", "replace")
        _ol.fail(f"The video encoder stopped: {err[-500:]}")
    finally:
        if bg_video is not None:
            bg_video.close()
        if proc.poll() is None:
            proc.kill()
    if written == 0:
        _ol.fail("No frames were written.")
    label = f"{out.stem} · {W}×{H} · {len(cues)} lines" if mode != "captions" else f"{out.stem} · captions burned in"
    _ol.artifact("video", out, label)
    _ol.metric("lines", len(cues))
    _ol.metric("frames", written)
    return out


if __name__ == "__main__":
    main()
