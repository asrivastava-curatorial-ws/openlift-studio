"""Follow one subject through a video and cut it out: Grounding DINO finds it by name, SAM 2.1 follows it.

Environment: diffusion. Unmodified transformers models: Grounding DINO (grounding-dino) finds the subject by name in the
first frame; SAM 2.1 (sam2, whose checkpoint is a Sam2VideoModel) follows it frame by frame in streaming mode, with a
memory of the last frames only, so a video of any length fits in memory. Every frame is written as it is done.

Inputs: video (a video file or a folder of frames). Params: pick (what to follow; empty: the frames are only read, for
a later step that wants them as pictures), start, seconds (at most max_seconds, 120 by default), rate (auto | frames
per second), folder_fps, threshold, previews (a transparent WebM, the subject on green and the mask as MP4s).
Outputs: frames_dir (PNG per frame, transparent around the subject), fps, image_path (the first frame), frames.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import numpy as np

import _audio
import _diffusion as d
import _ol
import _pick
import _video

MAX_SIDE = 1280
MAX_SECONDS = 120                  # every frame is written as a PNG: two minutes of 1280 px frames is about 5 GB
KEEP = 24                          # frames of memory kept: SAM 2.1 looks back at most 16 (object pointers) and 6 (masks)
EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")


def natural(name: str) -> list:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def target_rate(rate, fps: float) -> float:
    """The video's own rate up to 30 frames per second ("auto"), or the chosen one, never above the video's."""
    if str(rate or "auto") in ("", "auto", "0"):
        return min(fps, 30.0)
    return max(1.0, min(float(rate), fps))


def even_size(w: int, h: int) -> tuple[int, int]:
    s = min(1.0, MAX_SIDE / max(w, h))
    return max(2, round(w * s / 2) * 2), max(2, round(h * s / 2) * 2)


def open_frames(src: Path, start: float, seconds: float, rate, folder_fps: float):
    """(RGB uint8 frames one by one, frames per second, width, height, how many at most)."""
    from PIL import Image
    if src.is_dir():
        names = sorted((n for n in os.listdir(src) if n.lower().endswith(EXTS) and not n.startswith(".")), key=natural)
        if not names:
            _ol.fail(f"The folder {src.name} holds no pictures (PNG or JPEG frames).")
        fps = target_rate(rate, folder_fps)
        stride = max(1, round(folder_fps / fps))
        names = names[round(start * folder_fps)::stride]
        if seconds > 0:
            names = names[:max(1, round(seconds * folder_fps / stride))]
        if not names:
            _ol.fail(f"The folder {src.name} has fewer frames than ‘From’ skips.")
        with Image.open(src / names[0]) as im:
            w, h = even_size(*im.size)

        def gen():
            for n in names:
                with Image.open(src / n) as im:
                    yield np.asarray(im.convert("RGB").resize((w, h), Image.Resampling.LANCZOS))
        return gen(), folder_fps / stride, w, h, len(names)
    info = _video.probe(src)
    fps = target_rate(rate, info["fps"])
    w, h = even_size(info["width"], info["height"])
    left = max(0.0, info["seconds"] - start)
    length = min(left, seconds) if seconds > 0 else left
    return _video.frames(src, w, h, fps, start, seconds), fps, w, h, max(1, round(length * fps)) if length else 0


class Previews:
    """The subject on green and its mask as MP4s, written frame by frame."""

    def __init__(self, od: Path, stem: str, w: int, h: int, fps: float):
        self.green = _video.Writer(od / f"{stem}-on-green.mp4", w, h, fps, crf=18)
        self.mask = _video.Writer(od / f"{stem}-mask.mp4", w, h, fps, crf=18)
        self.key = np.array([0, 177, 64], np.float32)

    def add(self, rgb: np.ndarray, alpha: np.ndarray) -> None:
        a = alpha[..., None].astype(np.float32) / 255.0
        self.green.add([(rgb * a + self.key * (1 - a)).astype(np.uint8)])
        self.mask.add([np.repeat(alpha[..., None], 3, 2)])

    def close(self) -> list[Path]:
        return [self.green.close(), self.mask.close()]


def webm(frames_dir: Path, fps: float, out: Path) -> bool:
    """A transparent WebM (VP9 with alpha) of the PNG frames, which browsers and Godot play."""
    r = subprocess.run([_audio.ffmpeg(), "-hide_banner", "-nostdin", "-loglevel", "error", "-y", "-framerate", f"{fps:g}",
                        "-i", str(frames_dir / "frame_%05d.png"), "-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-b:v", "0",
                        "-crf", "32", "-row-mt", "1", "-auto-alt-ref", "0", "-metadata", "comment=Made with OpenLift Studio",
                        str(out)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if r.returncode != 0:
        _ol.warn(f"The transparent WebM could not be written: {r.stderr.decode('utf-8', 'replace')[-300:]}")
        return False
    return True


def soft(mask: np.ndarray) -> np.ndarray:
    """A mask (bool) with a one-pixel soft edge."""
    import cv2
    return cv2.GaussianBlur(mask.astype(np.uint8) * 255, (3, 3), 0)


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    made = spec.outputs.get("video_path")
    src = Path(made) if made else next(iter(spec.input_list("video")), None)
    if src is None:
        _ol.fail("Add a video first.")
    words = str(p.get("pick") or "").strip()
    start, seconds = max(0.0, float(p.get("start") or 0)), max(0.0, float(p.get("seconds") or 0))
    most = float(p.get("max_seconds") or MAX_SECONDS)         # Video → animated 3D animates at most a minute
    seconds = min(seconds or most, most)
    frames, fps, w, h, expected = open_frames(src, 0.0 if made else start, 0.0 if made else seconds, p.get("rate"),
                                              float(p.get("folder_fps") or 24))
    od = spec.out_dir()
    fd = od / "frames"
    fd.mkdir(parents=True, exist_ok=True)
    stem = d.slug(words or src.stem, "subject")
    first_rgb = next(frames, None)
    if first_rgb is None:
        _ol.fail(f"No frames could be read from {src.name}" + (f" after {start:g} s." if start else "."))
    from PIL import Image

    def save(i: int, rgb: np.ndarray, alpha: np.ndarray | None) -> Path:
        f = fd / f"frame_{i + 1:05d}.png"
        img = Image.fromarray(rgb) if alpha is None else Image.fromarray(np.dstack([rgb, alpha]), "RGBA")
        img.save(f, compress_level=3)
        return f

    def counted(i: int) -> str:
        return f"frame {i + 1}" + (f" of {expected}" if expected else "")

    if not words:                                         # only the frames, as pictures
        first = save(0, first_rgb, None)
        n = 1
        for n, rgb in enumerate(frames, 2):
            save(n - 1, rgb, None)
            if n % 10 == 0:
                _ol.progress(min(0.95, n / max(expected, n + 1)), f"Reading {counted(n - 1)}")
        _ol.output("frames_dir", str(fd))
        _ol.output("fps", round(fps, 3))
        _ol.output("image_path", str(first))
        _ol.output("frames", n)
        _ol.metric("frames", n)
        _ol.progress(1.0, f"{n} frames read")
        return

    # find it by name in the first frame
    _ol.progress(0.02, f"Looking for {words} in the first frame")
    first_img = Image.fromarray(first_rgb)
    boxes, scores = _pick.find(spec, first_img, words, float(p.get("threshold") or 0.3))
    if not boxes:
        at = f" (at {start:g} s)" if start and not made else ""
        _ol.fail(f"‘{words}’ was not found in the first frame{at}. Set ‘From’ to a moment where it is clearly in view, or "
                 "name it differently (‘the dog’, ‘the red kite’).")
    if len(scores) > 1 and scores[1] > scores[0] - 0.05:
        _ol.warn(f"{len(boxes)} things look like ‘{words}’; the surest one is followed. Describe it more exactly "
                 "(‘the brown dog on the left’) to choose another.")
    box = boxes[0]
    _ol.metric("found", f"{scores[0]:.2f}")

    # follow it, frame by frame
    torch, device, dtype = d.torch_setup()
    from transformers import Sam2VideoModel, Sam2VideoProcessor
    folder = d.need(spec, "sam2", "SAM 2.1 (follows the subject)")
    proc = Sam2VideoProcessor.from_pretrained(folder)
    model = Sam2VideoModel.from_pretrained(folder, torch_dtype=dtype).to(device).eval()
    session = proc.init_video_session(inference_device=device, dtype=dtype)
    previews = Previews(od, stem, w, h, fps) if p.get("previews") else None
    last_good: np.ndarray | None = None
    lost: list[int] = []
    min_area = 0.0005 * w * h
    first_path = None
    n = 0
    with torch.inference_mode():
        rgb, i = first_rgb, 0
        it = iter(frames)
        while rgb is not None:
            x = proc(images=Image.fromarray(rgb), device=device, return_tensors="pt")
            if i == 0:
                proc.add_inputs_to_inference_session(inference_session=session, frame_idx=0, obj_ids=1,
                                                     input_boxes=[[list(box)]], original_size=x.original_sizes[0])
            out = model(inference_session=session, frame_idx=i, frame=x.pixel_values[0].to(dtype))
            logits = proc.post_process_masks([out.pred_masks.float()], original_sizes=x.original_sizes, binarize=False)[0]
            mask = (logits[0, 0] > 0).cpu().numpy()
            seen = float(out.object_score_logits.flatten()[0]) > 0
            if not seen or mask.sum() < min_area:
                lost.append(i)
                mask = last_good if last_good is not None else mask
            else:
                last_good = mask
            alpha = soft(mask)
            f = save(i, rgb, alpha)
            first_path = first_path or f
            if previews:
                previews.add(rgb, alpha)
            session.processed_frames.pop(i - 1, None)          # streaming: the pixels of a done frame are not needed again
            outs = session.output_dict_per_obj[0]["non_cond_frame_outputs"]
            for k in [k for k in outs if k < i - KEEP]:
                del outs[k]
            n = i + 1
            if n % 5 == 0:
                _ol.progress(0.1 + 0.85 * min(1.0, n / max(expected, n + 1)), f"Following {words}: {counted(i)}")
            rgb, i = next(it, None), i + 1
    del model
    d.forget()

    if lost:
        if len(lost) * 2 > n:
            _ol.fail(f"‘{words}’ was lost in {len(lost)} of {n} frames. Choose a stretch where it stays in view, or name "
                     "it more exactly.")
        where = ", ".join(f"{k / fps:.1f} s" for k in lost[:6]) + ("…" if len(lost) > 6 else "")
        _ol.warn(f"‘{words}’ was hidden or out of the picture in {len(lost)} of {n} frames ({where}); those frames keep "
                 "the last outline.")
    _ol.metric("frames", n)
    _ol.metric("frame rate", f"{fps:g} fps")
    _ol.artifact("image", first_path, f"{words}: the first frame, cut out")
    _ol.artifact("folder", fd, f"{n} frames, transparent around {words} (PNG)")
    if previews:
        green, mask_mp4 = previews.close()
        if webm(fd, fps, od / f"{stem}.webm"):
            _ol.artifact("video", od / f"{stem}.webm", f"{words}, transparent (WebM with alpha)")
        _ol.artifact("video", green, f"{words} on green (for any video editor)")
        _ol.artifact("video", mask_mp4, "The mask (white = the subject)")
    _ol.output("frames_dir", str(fd))
    _ol.output("fps", round(fps, 3))
    _ol.output("image_path", str(first_path))
    _ol.output("frames", n)
    _ol.progress(1.0, f"{words} followed through {n} frames")


if __name__ == "__main__":
    main()
