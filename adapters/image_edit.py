"""Change a picture by instruction ("make it night", "turn the label into Kannada"), or combine up to three.

Environment: diffusion. Inputs: image (1–3 pictures; the first one is changed, the others are looked at).
Params: prompt, model (auto | klein | qwen-edit), ratio (same = the picture's own), variants, seed, steps.
With as_first_frame (Text or picture → Video), the pictures of the input named by input_key are the things and characters
of the video's first frame, which is described by first_frame (from the prompt improver) or the prompt.
Outputs: image_path, image_paths
"""

from __future__ import annotations

import random

import _diffusion as d
import _ol
import _safety


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    prompt = " ".join(str((p.get("first_frame") if p.get("as_first_frame") else "") or p.get("prompt") or "").split())
    if len(prompt) < 3:
        _ol.fail("Write what to change first." if not p.get("as_first_frame") else "Describe the video first.")
    _safety.check_prompt(prompt)
    files = spec.input_list(str(p.get("input_key") or "image"))[:3]
    if p.get("as_first_frame"):
        prompt = (f"One still frame from a film: {prompt.rstrip('.')}. The things and characters from the reference "
                  "picture(s) appear in it exactly as they look there: same shapes, colours, markings and clothes.")
    _safety.no_real_faces(files, "redraw", "Use a picture without people, use ‘Change part of a picture’ for the "
                          "background, or start from a picture made with OpenLift.")
    images = [d.load_image(f, 2048) for f in files]
    key = d.pick_image_model(spec, str(p.get("model") or "auto"), ["qwen-edit", "klein"])
    m = d.IMAGE_MODELS[key]
    ratio = d.RATIOS.get(str(p.get("ratio") or "same"), (images[0].width, images[0].height))
    w, h = d.fit_size(ratio, float(p.get("megapixels") or 1.0), 16)
    steps = int(p.get("steps") or 0) or m["steps"]
    n = max(1, min(8, int(p.get("variants", 2))))
    seed = int(p.get("seed", -1))
    seed = random.randrange(2**31 - 1) if seed < 0 else seed

    painter = d.Painter(spec, key)
    painter.read([prompt], images)
    painter.load(w * h / 1_048_576 * (1 + len(images)))
    check = _safety.PictureCheck(spec)
    od = spec.out_dir("pictures")
    paths: list[str] = []
    for i in range(n):
        lo, hi = 0.15 + 0.82 * i / n, 0.15 + 0.82 * (i + 1) / n
        out = painter.paint(0, d.StepBar(lo, hi, f"Version {i + 1} of {n}" if n > 1 else "Changing the picture"), seed + i, steps,
                            image=images, width=w, height=h)
        if not check.ok(out):
            continue
        f = d.unique(od, f"{files[0].stem}-edit-{len(paths) + 1}", ".png")
        d.save_picture(out, f, {"tool": "edit_image", "prompt": prompt, "model": m["title"], "seed": seed + i, "steps": steps,
                                "from": [x.name for x in files], "size": [w, h], "licence": m["licence"],
                                "generated": all(_safety.made_by_openlift(x) for x in files)}, composite=True)
        _ol.artifact("image", f, f"Version {len(paths) + 1} · {w} × {h} · seed {seed + i}", before=str(files[0]))
        paths.append(str(f))
    check.report()
    if not paths:
        _ol.fail("No version passed the safety check. Change the instruction and try again.")
    _ol.metric("model", m["title"])
    _ol.metric("size", f"{w} × {h}")
    _ol.output("image_path", paths[0])
    _ol.output("image_paths", paths)
    _ol.progress(1.0, f"{len(paths)} version(s), {w} × {h}")


if __name__ == "__main__":
    main()
