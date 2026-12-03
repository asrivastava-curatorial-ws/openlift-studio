"""Collect photos or extract the sharpest frames from video(s) into one folder.

Environment: sfm (OpenCV + Pillow + imageio-ffmpeg).
Outputs: images_dir, image_count, from_video
"""

from __future__ import annotations

import math
import re
import shutil
import subprocess
from pathlib import Path

import _ol

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm", ".mts", ".m2ts"}


def natural_key(p: Path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.name)]


def ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def probe(video: Path) -> tuple[float, float]:
    """(duration_s, fps) using ffmpeg's own output (no ffprobe needed)."""
    r = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", str(video)], capture_output=True, text=True)
    txt = r.stderr
    dur = 0.0
    m = re.search(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", txt)
    if m:
        dur = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    fps = 30.0
    m = re.search(r"(\d+(?:\.\d+)?) fps", txt)
    if m:
        fps = float(m.group(1))
    return dur, fps


def sharpness(path: Path) -> float:
    import cv2
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0.0
    h, w = img.shape
    scale = 640 / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(img, cv2.CV_64F).var())


def extract_video(video: Path, out_dir: Path, prefix: str, target: int, max_size: int,
                  frac0: float, frac1: float) -> list[Path]:
    dur, fps = probe(video)
    if dur <= 0:
        _ol.fail(f"Could not read the duration of {video.name}; is it a valid video?")
    # Extract ~3 candidates per kept frame, then keep the sharpest in each window.
    candidates = max(target * 3, 30)
    rate = min(fps, candidates / dur)
    tmp = out_dir.parent / f"_cand_{prefix}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    scale = (f"scale='if(gt(iw,ih),min({max_size},iw),-2)':'if(gt(iw,ih),-2,min({max_size},ih))'"
             if max_size > 0 else "null")
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-stats", "-i", str(video),
           "-vf", f"fps={rate:.6f},{scale}", "-q:v", "2", "-start_number", "0", str(tmp / "c_%06d.jpg")]
    expected = max(1, int(dur * rate))

    def on_line(line: str, cr: bool) -> None:
        m = re.search(r"frame=\s*(\d+)", line)
        if m:
            f = min(1.0, int(m.group(1)) / expected)
            _ol.progress(frac0 + (frac1 - frac0) * 0.8 * f, f"Extracting frames from {video.name}: {m.group(1)}/{expected}")

    _ol.run(cmd, on_line=on_line)
    cands = sorted(tmp.glob("c_*.jpg"))
    if not cands:
        _ol.fail(f"No frames could be extracted from {video.name}")
    keep: list[Path] = []
    window = max(1, len(cands) / target)
    i = 0.0
    while int(i) < len(cands) and len(keep) < target:
        group = cands[int(i):max(int(i) + 1, int(i + window))]
        best = max(group, key=sharpness)
        keep.append(best)
        i += window
    out = []
    for k, src in enumerate(keep):
        dst = out_dir / f"{prefix}_{k:05d}.jpg"
        shutil.move(str(src), dst)
        out.append(dst)
    shutil.rmtree(tmp, ignore_errors=True)
    return out


def prepare_photo(src: Path, dst: Path, max_size: int) -> None:
    from PIL import Image, ImageOps
    with Image.open(src) as im:
        exif = im.getexif()
        im = ImageOps.exif_transpose(im)
        if im.mode not in ("RGB", "L"):
            bg = Image.new("RGB", im.size, (0, 0, 0))
            if "A" in im.getbands():
                bg.paste(im, mask=im.getchannel("A"))
                im = bg
            else:
                im = im.convert("RGB")
        elif im.mode == "L":
            im = im.convert("RGB")
        if max_size > 0 and max(im.size) > max_size:
            s = max_size / max(im.size)
            im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
        if exif:
            exif[0x0112] = 1  # orientation already applied
        im.save(dst, "JPEG", quality=95, exif=exif.tobytes() if exif else b"")


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    max_images = int(p.get("max_images") or 250)
    max_size = int(p.get("max_size") or 1600)
    media = spec.input_list("media") or spec.input_list("videos")
    out_dir = spec.step_dir / "images"
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)

    videos = [m for m in media if m.suffix.lower() in VIDEO_EXT]
    photos: list[Path] = []
    for m in media:
        if m.is_dir():
            photos.extend(sorted((f for f in m.iterdir() if f.suffix.lower() in IMAGE_EXT), key=natural_key))
        elif m.suffix.lower() in IMAGE_EXT:
            photos.append(m)

    if videos:
        durations = [max(probe(v)[0], 0.1) for v in videos]
        total = sum(durations)
        written: list[Path] = []
        acc = 0.0
        for idx, (v, d) in enumerate(zip(videos, durations)):
            target = max(8, round(max_images * d / total))
            f0, f1 = acc / total, (acc + d) / total
            written += extract_video(v, out_dir, f"v{idx}", target, max_size, f0, f1)
            acc += d
        _ol.log(f"Kept {len(written)} sharp frames from {len(videos)} video(s)")
        count, from_video = len(written), True
    else:
        if len(photos) > max_images:
            step = len(photos) / max_images
            photos = [photos[int(i * step)] for i in range(max_images)]
            _ol.warn(f"Using {max_images} of the photos (evenly spaced). Raise ‘Max images’ to use more.")
        names = set()
        for i, src in enumerate(photos):
            stem = src.stem
            name = f"{stem}.jpg"
            if name in names:
                name = f"{stem}_{i}.jpg"
            names.add(name)
            try:
                prepare_photo(src, out_dir / name, max_size)
            except Exception as e:
                _ol.warn(f"Skipping {src.name}: {e}")
            _ol.progress((i + 1) / len(photos), f"Preparing photos {i + 1}/{len(photos)}")
        count, from_video = len(list(out_dir.glob("*.jpg"))), False
        # Flag very blurry photos (they hurt camera solving)
        scores = {f.name: sharpness(f) for f in out_dir.glob("*.jpg")}
        if scores:
            med = sorted(scores.values())[len(scores) // 2]
            blurry = [n for n, s in scores.items() if s < 0.15 * med]
            if blurry:
                _ol.warn(f"{len(blurry)} photo(s) look blurry and may not register: {', '.join(sorted(blurry)[:5])}")
    if count < 3:
        _ol.fail("Fewer than 3 usable images.")
    _ol.metric("images", count)
    _ol.output("images_dir", str(out_dir))
    _ol.output("image_count", count)
    _ol.output("from_video", from_video)
    _ol.progress(1.0, f"{count} images ready")


if __name__ == "__main__":
    main()
