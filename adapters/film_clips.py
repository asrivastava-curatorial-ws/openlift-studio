"""Storyboard → clips: every first frame filmed for as long as its narration needs (film/clips/shot-01.mp4).

Environment: diffusion (FastWan 2.2 5B, or Wan 2.2 5B). Clips that are already there are kept, so a stopped film goes on
where it was.
"""

from __future__ import annotations

import json

import _diffusion as d
import _film
import _ol
import _safety
import _video
import video_generate as one


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    story = _film.load(spec)
    seed = int(p.get("seed", -1))
    seed = int(story.get("seed") or 7) if seed < 0 else seed
    film = _video.film(spec, str(p.get("model") or "fast"))
    a, b = d.RATIOS.get(story["ratio"], (16, 9))
    w, h = film.size(a / b, str(p.get("size") or "720p"))
    look = _film.LOOKS[story["look"]][0]

    def describe(s: dict) -> str:
        return (s["movement"] or "Gentle natural movement, slow push in.") + f" {look} style."
    todo = []
    for s in story["shots"]:
        f = _film.shot_file(spec, "clips", s, ".mp4")
        frame = _film.shot_file(spec, "frames", s, ".png")
        if not frame.exists():
            _ol.fail(f"The first frame of shot {s['id']} is missing.")
        try:
            old = json.loads(f.with_suffix(".json").read_text("utf-8"))
        except (OSError, ValueError):
            old = {}
        # a clip stays while it fits the storyboard: its size, its length, its movement and the picture it starts from
        if f.exists() and old.get("size") == [w, h] and float(old.get("asked") or 0) >= s["seconds"] - 0.1 and old.get("prompt") == describe(s) \
                and frame.stat().st_mtime <= f.stat().st_mtime:
            continue
        todo.append((s, f, frame))
    _ol.output("video_paths", [str(_film.shot_file(spec, "clips", s, ".mp4")) for s in story["shots"]])
    if not todo:
        _ol.progress(1.0, "Every clip is there already")
        return
    words = [describe(s) for s, _, _ in todo]
    _safety.check_prompt(*words)
    plans = [one.cut(s["seconds"], film.fps, film.max_frames) for s, _, _ in todo]
    film.read(words)
    film.load(w, h, max(max(c) for c in plans))
    check = _safety.PictureCheck(spec)
    amount = sum(sum(c) for c in plans)
    done = 0
    for k, ((s, f, frame), clips) in enumerate(zip(todo, plans)):
        lo, hi = 0.1 + 0.88 * done / amount, 0.1 + 0.88 * (done + sum(clips)) / amount
        _ol.log(f"Shot {s['id']}: {s['seconds']} s, {len(clips)} part(s)")
        start = one.crop_to(d.load_image(frame), w, h)
        tmp = f.with_name(f.stem + ".part.mp4")
        out = _video.Writer(tmp, w, h, film.fps, note="AI-generated with OpenLift Studio")
        for clip in one.shoot_all(film, [k], start, w, h, clips, seed + 31 * s["id"] + 7919 * s["seed_shift"], int(p.get("steps") or 0),
                                  lo, hi, check):
            out.add(clip)
        out.close()
        tmp.replace(f)
        _video.record(f, {"tool": "film_clip", "shot": s["id"], "prompt": words[k], "model": film.m["title"], "size": [w, h],
                          "fps": film.fps, "frames": out.n, "asked": s["seconds"]})
        _ol.artifact("video", f, f"Shot {s['id']} · {out.n / film.fps:.1f} s")
        done += sum(clips)
    _ol.metric("clips", len(todo))
    _ol.metric("model", film.m["title"])
    _ol.progress(1.0, f"{len(todo)} clips")


if __name__ == "__main__":
    main()
