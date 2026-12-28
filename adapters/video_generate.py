"""Text or picture → video clip with sound left empty, 2–15 seconds.

Environment: diffusion. Models: FastWan 2.2 5B (3 steps, default), Wan 2.2 5B, HunyuanVideo 1.5 (from a picture).
Inputs: image (optional first frame) or outputs.image_path (a first frame painted by an earlier step).
Params: prompt, then (one line per further 5 s), model, seconds, size (720p | 480p), ratio, seed, steps, add_to_prompt
(a sentence added to every prompt by the tool, e.g. a still camera for Text → animated 3D).
Clips longer than the model's 5 seconds continue from the last frame of the clip before.
Outputs: video_path, image_path (first frame), last_frame
"""

from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np

import _diffusion as d
import _ol
import _safety
import _video


def cut(seconds: float, fps: int, most: int) -> list[int]:
    """Frames per clip (each 4n + 1; every clip after the first repeats one frame, which is dropped again)."""
    total = max(9, round(seconds * fps)) + 1
    clips, done = [], 0
    while done < total - 3:
        left = total - done + (1 if clips else 0)
        n = min(most, left)
        n = (max(9, n) - 1 + 3) // 4 * 4 + 1 if n < most else most
        clips.append(n)
        done += n - (1 if len(clips) > 1 else 0)
    if len(clips) > 1 and clips[-1] < 33:             # no stub at the end: share the frames between the last two
        both = clips[-2] + clips[-1]
        a = (both // 2) // 4 * 4 + 1
        clips[-2:] = [min(most, max(a, 33)), min(most, max(33, (both - a) // 4 * 4 + 1))]
    return clips


def crop_to(image, w: int, h: int):
    from PIL import ImageOps, Image
    return ImageOps.fit(image, (w, h), Image.LANCZOS)


def shoot_all(film, prompts: list[int], image, w, h, clips, seed, steps, lo, hi, check):
    """Yields frames clip by clip, each continuing the one before."""
    from PIL import Image
    last = None
    for i, n in enumerate(clips):
        a, b = lo + (hi - lo) * i / len(clips), lo + (hi - lo) * (i + 1) / len(clips)
        label = f"Part {i + 1} of {len(clips)}" if len(clips) > 1 else "Filming"
        bar = d.StepBar(a, a + (b - a) * 0.86, label)
        start = Image.fromarray(last) if last is not None else image
        clip = film.shoot(prompts[min(i, len(prompts) - 1)], w, h, n, seed + 1000 * i, bar, start, steps)
        _ol.progress(a + (b - a) * 0.97, f"{label}: checking")
        for k in np.linspace(0, len(clip) - 1, 6).round().astype(int):
            if not check.ok(Image.fromarray(clip[k])):
                _ol.fail("The safety check found nudity in this video, so it was not kept. Change the description or the seed.")
        if last is not None:
            clip = _video.same_colours(clip, last)[1:]
        last = clip[-1].copy()
        yield clip


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    prompt = " ".join(str(p.get("prompt") or "").split())
    later = [" ".join(x.split()) for x in str(p.get("then") or "").splitlines() if x.strip()]
    _safety.check_prompt(prompt, *later)
    given = spec.input_list("image")
    painted = spec.outputs.get("image_path") if not given else None
    if not prompt and not given:
        _ol.fail("Describe the video first.")
    if given:
        _safety.no_real_faces(given[:1], "animate", "Use a picture without people, or let OpenLift paint the first frame.")
    first = d.load_image(given[0] if given else painted) if (given or painted) else None

    film = _video.film(spec, str(p.get("model") or "auto"))
    r = str(p.get("ratio") or "auto")
    ratio = (first.width / first.height if first is not None else 16 / 9) if r in ("auto", "same") else d.RATIOS[r][0] / d.RATIOS[r][1]
    ratio = min(2.4, max(1 / 2.4, ratio))
    w, h = film.size(ratio, str(p.get("size") or "720p"))
    seconds = max(1.0, min(15.0, float(p.get("seconds", 5))))
    clips = cut(seconds, film.fps, film.max_frames)
    steps = int(p.get("steps") or 0)
    seed = int(p.get("seed", -1))
    seed = random.randrange(2**31 - 1) if seed < 0 else seed
    motion = prompt or "The scene comes to life with gentle, natural movement; slow steady camera."
    extra = " ".join(str(p.get("add_to_prompt") or "").split())
    if extra:
        motion, later = f"{motion.rstrip('.')}. {extra}", [f"{x.rstrip('.')}. {extra}" for x in later]
    film.read([motion, *later][:len(clips)])
    film.load(w, h, max(clips))
    check = _safety.PictureCheck(spec)
    start = crop_to(first, w, h) if first is not None else None

    t0 = time.time()
    od = spec.out_dir("videos")
    stem = d.slug(prompt or (Path(given[0]).stem if given else ""), "video")
    raw = d.unique(od, stem, ".mp4")
    out = _video.Writer(raw, w, h, film.fps, note="AI-generated with OpenLift Studio")
    opening = last = None
    for clip in shoot_all(film, list(range(len(film.embeds))), start, w, h, clips, seed, steps, 0.14, 0.97, check):
        opening = clip[0] if opening is None else opening
        last = clip[-1]
        out.add(clip)
    out.close()
    n = out.n
    _video.record(raw, {"tool": "text_to_video" if first is None else "image_to_video", "prompt": motion, "then": later,
                        "model": film.m["title"], "licence": film.m["licence"], "seed": seed,
                        "steps": steps or film.default_steps, "size": [w, h], "fps": film.fps, "frames": n,
                        "from": Path(given[0]).name if given else None})
    from PIL import Image
    ends = {}
    for name, f in (("first", opening), ("last", last)):
        ends[name] = spec.job_dir / f"{raw.stem}-{name}.png"
        d.save_picture(Image.fromarray(f), ends[name], {"tool": "video_frame", "model": film.m["title"], "seed": seed,
                                                        "generated": first is None or bool(painted) or _safety.made_by_openlift(given[0])},
                       composite=bool(given))
    _ol.artifact("video", raw, f"{raw.stem} · {w} × {h} · {n / film.fps:.1f} s")
    _ol.artifact("image", ends["last"], "Last frame (start the next clip from it)")
    _ol.metric("model", film.m["title"])
    _ol.metric("size", f"{w} × {h}, {film.fps} frames/s")
    _ol.metric("frames", n)
    _ol.metric("seconds", round(time.time() - t0, 1))
    _ol.output("video_path", str(raw))
    _ol.output("last_frame", str(ends["last"]))
    _ol.progress(1.0, f"{n / film.fps:.1f} s, {w} × {h}")


if __name__ == "__main__":
    main()
