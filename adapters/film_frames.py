"""Storyboard → pictures: first a reference picture of every character, then the first frame of every shot, painted
with those references so that characters stay the same.

Environment: diffusion (FLUX.2 klein). Reads and completes film/. Frames that are already there are kept.
"""

from __future__ import annotations

import _diffusion as d
import _film
import _ol
import _safety


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    story = _film.load(spec)
    look = _film.look_words(story)
    root = _film.folder(spec)
    seed = int(p.get("seed", -1))
    seed = int(story.get("seed") or 7) if seed < 0 else seed
    ratio = d.RATIOS.get(story["ratio"], (16, 9))
    w, h = d.fit_size(ratio, float(p.get("megapixels") or 1.0), 16)
    _safety.check_prompt(*[c["look"] for c in story["cast"]], *[s["picture"] for s in story["shots"]])

    used = {c for s in story["shots"] for c in s["cast"]}
    cast_file = {c["name"]: root / "cast" / f"{_ol.file_name(c['name'], f'cast {i + 1}')}.png" for i, c in enumerate(story["cast"])}
    (root / "cast").mkdir(exist_ok=True)
    looks = {c["name"]: c["look"] for c in story["cast"]}

    def describe(s: dict) -> str:
        text = f"{s['picture'].rstrip('.')}. "
        for i, n in enumerate(n for n in s["cast"] if n in cast_file):
            text += f"{n} is the one in picture {i + 1}, with exactly the same face, proportions, clothes and colours: {looks[n].rstrip('.')}. "
        return text + look

    def portrait(c: dict) -> str:
        return f"{c['look']} Full view, standing alone on a plain light background, even light, nothing else in the picture. {look}"

    # what is there already stays, unless its description was changed in the storyboard
    refs = [c for c in story["cast"] if c["name"] in used and _film.made_with(cast_file[c["name"]]) != portrait(c)]
    new = {c["name"] for c in refs}
    shots = [s for s in story["shots"] if new & set(s["cast"]) or _film.made_with(_film.shot_file(spec, "frames", s, ".png")) != describe(s)]
    if not refs and not shots:
        _ol.progress(1.0, "Every picture is there already")
        return
    prompts = [portrait(c) for c in refs] + [describe(s) for s in shots]
    painter = d.Painter(spec, "klein")
    painter.read(prompts)
    painter.load(w * h / 1_048_576 * 3)
    check = _safety.PictureCheck(spec)
    total = len(prompts)

    def paint(k: int, label: str, sd: int, **kw):
        for again in range(3):                      # a frame that fails the check is painted again with another seed
            lo, hi = 0.12 + 0.86 * k / total, 0.12 + 0.86 * (k + 1) / total
            im = painter.paint(k, d.StepBar(lo, hi, label), sd + 101 * again, **kw)
            if check.ok(im):
                return im, sd + 101 * again
        _ol.fail(f"{label}: no picture passed the safety check. Change the description in the storyboard.")

    k = 0
    for c in refs:
        im, sd = paint(k, f"Character: {c['name']}", seed + 11 * k, width=768, height=1024)
        f = cast_file[c["name"]]
        d.save_picture(im, f, {"tool": "film_cast", "prompt": prompts[k], "model": painter.m["title"], "seed": sd})
        _ol.artifact("image", f, f"Character · {c['name']}")
        k += 1
    for s in shots:
        pics = [d.load_image(cast_file[n]) for n in s["cast"] if n in cast_file]
        im, sd = paint(k, f"Shot {s['id']} of {len(story['shots'])}", seed + 1000 + 17 * s["id"] + 7919 * s["seed_shift"],
                       width=w, height=h, **({"image": pics} if pics else {}))
        f = _film.shot_file(spec, "frames", s, ".png")
        d.save_picture(im, f, {"tool": "film_frame", "shot": s["id"], "prompt": prompts[k], "model": painter.m["title"], "seed": sd})
        _ol.artifact("image", f, f"Shot {s['id']}")
        k += 1
    _ol.metric("pictures", total)
    _ol.metric("model", painter.m["title"])
    _ol.progress(1.0, f"{len(shots)} shots painted")


if __name__ == "__main__":
    main()
