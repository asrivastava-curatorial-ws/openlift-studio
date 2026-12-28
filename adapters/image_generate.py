"""Text → image with FLUX.2 klein 4B, Z-Image Turbo or Qwen-Image 2512 (all Apache-2.0).

Environment: diffusion. Params: prompt, model (auto | klein | zimage | qwen), style, ratio, megapixels, variants,
steps (0 = the model's own), seed (-1 = random). Pictures go to pictures/ (or ``out_dir``).
Outputs: image_path, image_paths
"""

from __future__ import annotations

import random
import re

import _diffusion as d
import _ol
import _safety

STYLES = {
    "none": "",
    "photo": "Photograph, natural light, realistic materials and textures, 50 mm lens.",
    "museum": "Museum illustration, accurate and clear, clean pale background, fine shading, labelled-diagram clarity without any text.",
    "watercolour": "Loose watercolour painting on textured paper, soft edges, visible brush strokes.",
    "flat": "Flat vector illustration, simple geometric shapes, limited palette, no outlines, no texture.",
    "3d": "Soft 3D render, rounded forms, studio lighting, matte materials, plain background.",
    "line": "Black ink line drawing on white paper, clean contours, light hatching.",
    "blueprint": "Technical blueprint, white lines on deep blue, orthographic views, thin construction lines, no text.",
    "comic": "Comic book panel, bold ink outlines, flat colours, halftone shading.",
    "oil": "Oil painting, rich colours, visible impasto brushwork, warm museum light.",
    "poster": "Vintage travel poster, bold simplified shapes, limited palette, grainy screen-print texture.",
    "isometric": "Isometric illustration, clean edges, soft shadows, small detailed scene on a plain background.",
}


# pictures that become 3D models: the whole thing, nothing around it, no shadows that would be taken for shape
FOR_3D = {
    "object": "One single object, shown whole and centred, seen from the front at a slight angle and slightly from above. "
              "Plain light grey background, soft even light without hard shadows, nothing else in the picture.",
    "figure": "One single full figure from head to feet, centred, facing the camera, standing upright in an A-pose with straight arms "
              "held away from the body and legs slightly apart. Plain light grey background, soft even light, nothing else in the picture.",
}
LOOKS_3D = {"real": "Realistic materials and colours.", "toy": "Smooth stylised toy with simple rounded forms and matte colours.",
            "clay": "Unpainted light grey clay model with clear forms.", "lowpoly": "Low-poly model with flat faces and few colours.",
            "bronze": "Cast bronze sculpture with a natural patina.", "wood": "Carved from wood with visible grain."}


def full_prompt(prompt: str, style: str, panorama: bool = False, for_3d: str = "", look: str = "") -> str:
    out = " ".join(prompt.split())
    if for_3d in FOR_3D:
        return " ".join(x for x in (out.rstrip(".") + ".", LOOKS_3D.get(look, ""), FOR_3D[for_3d]) if x)
    if STYLES.get(style):
        out = out.rstrip(".") + ". " + STYLES[style]
    if panorama:
        out = "360 degree equirectangular panorama. " + out
    return out


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    prompt = str((p.get("first_frame") if p.get("as_first_frame") else "") or p.get("prompt") or "").strip()
    if len(prompt) < 3:
        _ol.fail("Describe the picture first.")
    _safety.check_prompt(prompt)
    panorama = str(p.get("ratio")) == "360"
    text_in_picture = bool(re.search(r"[\"“”]", prompt))
    key = "qwen" if panorama else d.pick_image_model(
        spec, str(p.get("model") or "auto"), ["qwen", "zimage", "klein"] if text_in_picture else ["zimage", "qwen", "klein"])
    m = d.IMAGE_MODELS[key]
    text = full_prompt(prompt, str(p.get("style") or "none"), panorama, str(p.get("for_3d") or ""), str(p.get("look") or ""))
    ratio = d.RATIOS["2:1"] if panorama else d.RATIOS.get(str(p.get("ratio") or "1:1"), (1, 1))
    w, h = d.fit_size(ratio, float(p.get("megapixels") or 1.0), 16)
    steps = int(p.get("steps") or 0) or (8 if panorama else m["steps"])
    n = max(1, min(8, int(p.get("variants", 2))))
    seed = int(p.get("seed", -1))
    seed = random.randrange(2**31 - 1) if seed < 0 else seed

    painter = d.Painter(spec, key, panorama)
    painter.read([text])
    painter.load(w * h / 1_048_576)
    check = _safety.PictureCheck(spec)
    od = spec.out_dir(str(p.get("out_dir") or "pictures"))
    paths: list[str] = []
    for i in range(n):
        lo, hi = 0.15 + 0.82 * i / n, 0.15 + 0.82 * (i + 1) / n
        image = painter.paint(0, d.StepBar(lo, hi, f"Picture {i + 1} of {n}" if n > 1 else "Making the picture"), seed + i, steps,
                              width=w, height=h)
        if not check.ok(image):
            continue
        f = d.unique(od, f"{d.slug(prompt)}-{len(paths) + 1}", ".png")
        d.save_picture(image, f, {"tool": "text_to_image", "prompt": text, "request": prompt, "model": m["title"],
                                  "seed": seed + i, "steps": steps, "size": [w, h], "licence": m["licence"]})
        _ol.artifact("image", f, f"Picture {len(paths) + 1} · {w} × {h} · seed {seed + i}")
        paths.append(str(f))
    check.report()
    if not paths:
        _ol.fail("No picture passed the safety check. Change the description and try again.")
    _ol.metric("model", m["title"])
    _ol.metric("size", f"{w} × {h}")
    _ol.metric("pictures", len(paths))
    _ol.output("image_path", paths[0])
    _ol.output("image_paths", paths)
    _ol.progress(1.0, f"{len(paths)} picture(s), {w} × {h}")


if __name__ == "__main__":
    main()
