"""Image → SVG: trace a picture into editable vector shapes with VTracer (MIT / Apache-2.0).

Environment: vector (vtracer, Pillow).
Inputs: inputs.image (one or more pictures)
Outputs: svg_path (the first), svg_paths

Presets: "logo" (flat colours, few shapes), "illustration" (more colours), "photo" (many colours, detailed),
"line art" (black and white). The SVG is cleaned like Text → SVG output, so CorelDRAW opens it editable.
"""

from __future__ import annotations

import io
import re
import time
from pathlib import Path

import _ol
import _svg

PRESETS = {
    "logo": {"base": "poster", "max_colors": 8, "filter_speckle": 8, "mode": "spline"},
    "illustration": {"base": "poster", "max_colors": 24, "filter_speckle": 4, "mode": "spline"},
    "photo": {"base": "photo", "max_colors": None, "filter_speckle": 4, "mode": "spline"},
    "lineart": {"base": "bw", "max_colors": None, "filter_speckle": 6, "mode": "spline"},
}


def config(p: dict):
    import vtracer
    pre = PRESETS.get(p.get("preset", "logo"), PRESETS["logo"])
    base = getattr(vtracer.Config, pre["base"])
    cfg = base() if callable(base) else base
    cfg.filter_speckle = int(p.get("speckle") or pre["filter_speckle"])
    if pre["max_colors"] and int(p.get("colors") or 0) == 0:
        cfg.max_colors = pre["max_colors"]
    elif int(p.get("colors") or 0) > 0:
        cfg.max_colors = int(p["colors"])
    cfg.mode = "polygon" if p.get("smooth") is False else pre["mode"]
    return cfg


def prepare(path: Path, max_side: int) -> tuple[bytes, tuple[int, int]]:
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        im = im.convert("RGBA")
        if max(im.size) > max_side:
            s = max_side / max(im.size)
            im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "PNG")
        return buf.getvalue(), im.size


def main() -> None:
    import vtracer  # noqa: F401  (fail early with the import error if the engine is broken)
    spec = _ol.load_spec()
    p = spec.params
    items = spec.input_list("image")
    if not items:
        _ol.fail("Add a picture to trace.")
    od = spec.out_dir("svg")
    paths: list[str] = []
    for i, src in enumerate(items):
        t0 = time.time()
        _ol.progress(i / len(items), f"Tracing {src.name}")
        data, size = prepare(src, int(p.get("max_size", 2000)))
        cfg = config(p)
        raw = cfg.convert_bytes(data, format="png")
        try:
            out, info, _ = _svg.clean_text(raw, None, src.stem)
        except _svg.SvgError as e:
            _ol.fail(f"{src.name}: the traced SVG could not be checked ({e}).")
        if float(p.get("width_mm") or 0) > 0:
            w_mm = float(p["width_mm"])
            out = re.sub(r'<svg ([^>]*?)width="[^"]*" height="[^"]*"', lambda m: f'<svg {m.group(1)}', out, count=1)
            out = out.replace("<svg ", f'<svg width="{w_mm:g}mm" height="{w_mm * size[1] / size[0]:.2f}mm" ', 1)
        dst = od / f"{src.stem}.svg"
        dst.write_text(out, encoding="utf-8")
        paths.append(str(dst))
        _ol.artifact("image", dst, f"Editable SVG of {src.name} ({info['elements']:,} shapes)")
        _ol.log(f"{src.name}: {info['elements']} shapes in {time.time() - t0:.1f}s")
        if i == 0:
            _ol.metric("shapes", info["elements"])
            _ol.metric("size", f"{size[0]} × {size[1]} px traced")
    _ol.metric("files", len(paths))
    _ol.output("svg_path", paths[0])
    _ol.output("svg_paths", paths)
    _ol.progress(1.0, f"{len(paths)} SVG file(s)")


if __name__ == "__main__":
    main()
