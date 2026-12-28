"""Storyboard → finished film: title, clips with soft cuts, narration, music that dips under the voice, subtitles.
Also the storyboard sheet (PDF) to show and discuss.

Environment: audiotools (numpy, soundfile, Pillow, ffmpeg). Reads film/ and, when clips were enlarged, outputs.video_paths.
Inputs: music (optional file). Params: make (film | storyboard), dissolve, title_card, credits, burn_subtitles, music_level.
Outputs: video_path, captions, sheet_path
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

import _audio
import _film
import _ol
import _textlayer as tl
import _timedtext
import _video
from audio_mix import voice_activity

FPS, SR = 24, 48000


# ----------------------------------------------------------------------------- the sheet
def sheet(spec, story: dict) -> Path | None:
    """A4 landscape pages, six shots each: picture, number, length, narration, movement."""
    W, H, cols, rows, m = 1754, 1240, 3, 2, 60
    cw, ch = (W - 2 * m - (cols - 1) * 36) // cols, (H - 2 * m - 90 - 30) // rows
    pages, page = [], None
    for i, s in enumerate(story["shots"]):
        if i % (cols * rows) == 0:
            page = np.full((H, W, 3), 255, np.uint8)
            head = tl.render(story["title"], 40, "#1f2328", W - 2 * m - 260, stroke=None, align="left")
            tl.blend(page, head.rgba, m, m - 14)
            no = tl.render(f"{i // (cols * rows) + 1} / {-(-len(story['shots']) // (cols * rows))}", 22, "#59636e", 240, stroke=None, align="right")
            tl.blend(page, no.rgba, W - m - no.w, m)
            pages.append(page)
        k = i % (cols * rows)
        x, y = m + (k % cols) * (cw + 36), m + 70 + (k // cols) * (ch + 30)
        f = _film.shot_file(spec, "frames", s, ".png")
        ih = round(cw * 9 / 16)
        if f.exists():
            im = Image.open(f).convert("RGB")
            im.thumbnail((cw, ih), Image.LANCZOS)
            page[y:y + im.height, x + (cw - im.width) // 2: x + (cw - im.width) // 2 + im.width] = np.asarray(im)
        ty = y + ih + 8
        for text, px, col in ((f"{s['id']} · {s['seconds']:.1f} s", 20, "#0969da"), (s["narration"], 21, "#1f2328"), (s["movement"], 17, "#59636e")):
            if not text:
                continue
            room = y + ch - ty
            t, layer = text, tl.render(text, px, col, cw, stroke=None, align="left")
            while layer.h > room and len(t.split()) > 4:
                t = " ".join(t.split()[:-3]).rstrip("….,;") + "…"
                layer = tl.render(t, px, col, cw, stroke=None, align="left")
            if layer.h <= room:
                tl.blend(page, layer.rgba, x, ty)
                ty += layer.h + 6
    if not pages:
        return None
    ims = [Image.fromarray(p) for p in pages]
    out = _film.folder(spec) / "storyboard.pdf"
    ims[0].save(out, save_all=True, append_images=ims[1:], resolution=150.0)
    png = _film.folder(spec) / "storyboard.png"
    ims[0].save(png)
    _ol.artifact("image", png, "Storyboard" + (f" (page 1 of {len(ims)})" if len(ims) > 1 else ""))
    _ol.artifact("file", out, "Storyboard to print (PDF)")
    return out


# ----------------------------------------------------------------------------- the film
def card(back: np.ndarray, text: str, small: str, seconds: float) -> list[np.ndarray]:
    """A title over the blurred picture, moving in slowly."""
    H, W = back.shape[:2]
    im = Image.fromarray(back).filter(ImageFilter.GaussianBlur(H / 40))
    dark = np.asarray(Image.blend(im, Image.new("RGB", im.size, (10, 12, 16)), 0.45))
    layers = [tl.render(text, round(H * 0.085), "#ffffff", round(W * 0.8))] if text else []
    if small:
        layers.append(tl.render(small, round(H * 0.034), "#dfe5ec", round(W * 0.72)))
    n, out = round(seconds * FPS), []
    total = sum(x.h for x in layers) + round(H * 0.03) * (len(layers) - 1)
    big = Image.fromarray(dark)
    for i in range(n):
        z = 1 + 0.03 * i / max(1, n)
        cw, ch = W / z, H / z
        f = np.array(big.resize((W, H), Image.BILINEAR, box=((W - cw) / 2, (H - ch) / 2, (W + cw) / 2, (H + ch) / 2)))
        a = min(1.0, i / (0.5 * FPS), (n - 1 - i) / (0.3 * FPS) + 0.35)
        y = (H - total) // 2
        for x in layers:
            tl.blend(f, x.rgba, (W - x.w) // 2, y, max(0.0, a))
            y += x.h + round(H * 0.03)
        out.append(f)
    return out


def subtitle(frame: np.ndarray, text: str, cache: dict) -> None:
    H, W = frame.shape[:2]
    if text not in cache:
        cache[text] = tl.render(text.replace("\n", " "), round(H * 0.045), "#ffffff", round(W * 0.82))
    L = cache[text]
    x, y, pad = (W - L.w) // 2, H - round(H * 0.06) - L.h, round(H * 0.012)
    tl.box(frame, x - 2 * pad, y - pad, x + L.w + 2 * pad, y + L.h + pad, (0, 0, 0), 0.55)
    tl.blend(frame, L.rgba, x, y)


def film(spec, story: dict) -> Path:
    p = spec.params
    shots = story["shots"]
    big = [Path(x) for x in spec.outputs.get("video_paths") or []]
    clips = big if len(big) == len(shots) else [_film.shot_file(spec, "clips", s, ".mp4") for s in shots]
    for s, c in zip(shots, clips):
        if not c.exists():
            _ol.fail(f"The clip of shot {s['id']} is missing.")
    info = _video.probe(clips[0])
    W, H = info["width"], info["height"]
    dis = round(max(0.0, min(1.5, float(p.get("dissolve", 0.4)))) * FPS)
    want = [max(round(s["seconds"] * FPS), dis * 2 + 4) for s in shots]
    title_s = 3.2 if p.get("title_card", True) else 0.0
    credits = " ".join(str(p.get("credits") if p.get("credits") is not None else "").split())
    head, tail = round(title_s * FPS), round(2.8 * FPS) if credits else 0

    # -- when every shot starts (each one overlaps the one before by the dissolve)
    starts, t = [], (head - dis if head else 0)
    for n in want:
        starts.append(t)
        t += n - dis
    total = t + dis + (tail - dis if tail else 0)

    # -- sound
    _ol.progress(0.05, "Mixing the sound")
    mix = np.zeros((round(total / FPS * SR) + 1, 2), np.float32)
    cues: list[dict] = []
    for s, at in zip(shots, starts):
        wav = _film.shot_file(spec, "voice", s, ".wav")
        side = wav.with_suffix(".json")
        if not (s["narration"] and wav.exists()):
            continue
        v, _ = _audio.load(wav, sr=SR)
        v = _audio.channels(v, 2)
        t0 = at / FPS + (0.3 if dis or not at else 0.2)
        a = round(t0 * SR)
        v = v[: max(0, len(mix) - a)]
        mix[a:a + len(v)] += v
        try:
            for c in json.loads(side.read_text("utf-8")).get("cues") or []:
                cues.append({"start": round(c["start"] + t0, 3), "end": round(c["end"] + t0, 3), "text": c["text"]})
        except (OSError, ValueError):
            cues.append({"start": round(t0, 3), "end": round(t0 + len(v) / SR, 3), "text": _timedtext.wrap_caption(s["narration"])})
    said = bool(cues)
    given = spec.input_list("music")
    made = spec.outputs.get("film_music")
    kept = next(iter(sorted(_film.folder(spec).glob("music.*"))), None)
    music = given[0] if given else Path(made) if made else kept
    if made and not given:                      # stays with the storyboard, for the next cut
        shutil.copy2(made, _film.folder(spec) / f"music{Path(made).suffix}")
    if music:
        try:
            m, _ = _audio.load(music, sr=SR)
            m = _audio.channels(m, 2)
            m = _audio.loop_to(m, len(mix), SR, 1.5)[: len(mix)] if len(m) < len(mix) else m[: len(mix)]
            ml, vl = _audio.loudness(m, SR), _audio.loudness(mix, SR) if said else -18.0
            gain = (vl + float(p.get("music_level", -7.0)) - ml) if np.isfinite(ml) and np.isfinite(vl) else 0.0
            act = voice_activity(mix, SR, 0.15, 0.6) if said else np.zeros(len(mix), np.float32)
            m = m * (10 ** ((gain - 11.0 * act) / 20))[:, None]
            mix = mix + _audio.fade(m, SR, 0.4, min(3.0, total / FPS / 4))
        except _audio.NoAudio:
            _ol.warn(f"{Path(music).name} has no sound; the film has no music.")
    sound = None
    if said or music:
        mix, _ = _audio.normalise(mix, SR, -16.0, -1.0)
        sound = spec.step_dir / "film.wav"
        _audio.save(sound, mix, SR)

    # -- picture
    name = _ol.file_name(story["title"], "film")
    out = _film.folder(spec) / f"{name}.mp4"
    enc = [_audio.ffmpeg(), "-hide_banner", "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", *(["-i", str(sound)] if sound else []), "-map", "0:v:0", *(["-map", "1:a:0"] if sound else []),
           "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", *(["-c:a", "aac", "-b:a", "256k"] if sound else []),
           "-metadata", f"title={story['title']}", "-metadata", "comment=AI-generated pictures and narration, made with OpenLift Studio",
           "-movflags", "+faststart", "-frames:v", str(total), str(out)]
    proc = subprocess.Popen(enc, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    burn, cache, count = bool(p.get("burn_subtitles")), {}, 0

    def put(f: np.ndarray) -> None:
        nonlocal count
        if count >= total:
            return
        f = np.array(f, dtype=np.uint8)
        if burn:
            now = count / FPS
            c = next((c for c in cues if c["start"] <= now < c["end"] + 0.15), None)
            if c:
                subtitle(f, c["text"], cache)
        proc.stdin.write(f.tobytes())
        count += 1
        if count % 48 == 0:
            _ol.progress(0.15 + 0.8 * count / total, f"Cutting the film: {count / FPS:.0f} of {total / FPS:.0f} s")

    def reader(k: int):
        """Exactly want[k] frames of shot k; the last one is held if the clip is shorter."""
        last, n = None, 0
        for f in _video.frames(clips[k], W, H, FPS):
            if n >= want[k]:
                return
            last = f
            n += 1
            yield f
        while n < want[k] and last is not None:
            n += 1
            yield last

    def mixf(a: np.ndarray, b: np.ndarray, x: float) -> np.ndarray:
        w = int(round(x * 256))
        return ((a.astype(np.uint16) * (256 - w) + b.astype(np.uint16) * w) >> 8).astype(np.uint8)

    try:
        tail_frames: list[np.ndarray] = []
        if head:
            first = next(_video.frames(clips[0], W, H, FPS))
            fr = card(first, story["title"], "", title_s)
            for f in fr[: head - dis]:
                put(f)
            tail_frames = fr[head - dis:]
        last = None
        for k in range(len(shots)):
            buf: list[np.ndarray] = []
            for i, f in enumerate(reader(k)):
                if i < len(tail_frames):
                    f = mixf(tail_frames[i], f, (i + 1) / (len(tail_frames) + 1))
                buf.append(np.array(f))
                if len(buf) > dis:
                    last = buf.pop(0)
                    put(last)
            tail_frames = buf
            last = buf[-1] if buf else last
        if tail:
            fr = card(last, "", credits, tail / FPS)
            for i, f in enumerate(fr):
                put(mixf(tail_frames[i], f, (i + 1) / (dis + 1)) if i < len(tail_frames) else f)
        else:
            for f in tail_frames:
                put(f)
        while count < total and last is not None:
            put(last)
        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", "replace")
        if proc.wait() != 0:
            _ol.fail(f"The film could not be written: {err[-400:]}")
    except BrokenPipeError:
        _ol.fail(f"The video encoder stopped: {proc.stderr.read().decode('utf-8', 'replace')[-400:]}")
    finally:
        if proc.poll() is None:
            proc.kill()
    _video.record(out, {"tool": "story_film", "title": story["title"], "shots": len(shots), "size": [W, H], "fps": FPS, "frames": count,
                        "written_by": story["written_by"], "look": _film.LOOKS[story["look"]][0]})
    if cues:
        caps = _timedtext.write_all(cues, out.with_suffix(""), ("srt", "vtt"), lang=story["language"])
        _ol.artifact("file", caps["srt"], "Subtitles (SRT)")
        _ol.output("captions", str(caps["vtt"]))
    _ol.artifact("video", out, f"{story['title']} · {int(count / FPS) // 60}:{int(count / FPS) % 60:02d} · {W} × {H}")
    _ol.metric("length", f"{int(count / FPS) // 60}:{int(count / FPS) % 60:02d}")
    _ol.metric("shots", len(shots))
    _ol.output("video_path", str(out))
    return out


def main() -> None:
    spec = _ol.load_spec()
    story = _film.load(spec)
    _ol.progress(0.02, "Laying out the storyboard")
    pdf = sheet(spec, story)
    if pdf:
        _ol.output("sheet_path", str(pdf))
    if str(spec.params.get("make") or "film") == "film":
        film(spec, story)
    _ol.artifact("storyboard", _film.folder(spec), f"Storyboard folder ({len(story['shots'])} shots): change storyboard.json and use it again")
    _ol.output("storyboard_folder", str(_film.folder(spec)))
    _ol.progress(1.0, story["title"])


if __name__ == "__main__":
    main()
