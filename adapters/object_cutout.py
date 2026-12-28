"""Cut one named object out of a busy photo: the starting picture for the image → 3D tools.

Environment: diffusion. Grounding DINO finds it by name, SAM 2.1 draws its outline, BiRefNet follows its fine edges.
Inputs: image. Params: pick, pick_confidence. Outputs: image_path
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import _diffusion as d
import _ol
import _pick
from image_cutout import BiRefNet, follow_edges, own_colours


def blend(alpha: np.ndarray, outline: np.ndarray, grow: int) -> tuple[np.ndarray, bool]:
    """BiRefNet's soft edge inside SAM's outline. When the two disagree (the object is not the main thing in the crop,
    or something stands in front of it), SAM's outline alone. Returns the mask and whether BiRefNet was used."""
    import cv2
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
    near = cv2.dilate(outline.astype(np.uint8), k) > 0
    sure = cv2.erode(outline.astype(np.uint8), k) > 0
    a = np.where(near, alpha, 0.0)
    both = ((a > 0.5) & outline).sum() / max(1, ((a > 0.5) | outline).sum())
    if both < 0.7:
        return outline.astype(np.float32), False
    return np.maximum(a, sure).astype(np.float32), True


def main() -> None:
    spec = _ol.load_spec()
    words = str(spec.params.get("pick") or "").strip()
    srcs = spec.input_list("image")
    net, done = None, []
    for k, src in enumerate(srcs):
        part = f" ({k + 1} of {len(srcs)})" if len(srcs) > 1 else ""
        image = d.load_image(src)
        mask, _ = _pick.pick(spec, image, words, every=False, threshold=float(spec.params.get("pick_confidence") or 0.35))
        m = np.asarray(mask) > 127
        ys, xs = np.nonzero(m)
        if len(ys) < 64:
            _ol.fail(f"‘{words}’ is too small in {src.name}. Use a closer photo of it.")
        pad = round(0.12 * max(xs.max() - xs.min(), ys.max() - ys.min())) + 8
        x0, x1 = max(0, int(xs.min()) - pad), min(image.width, int(xs.max()) + pad + 1)
        y0, y1 = max(0, int(ys.min()) - pad), min(image.height, int(ys.max()) + pad + 1)
        if min(x1 - x0, y1 - y0) < 200:
            _ol.warn(f"The object is small in {src.name}, so the 3D model will have little detail. A closer photo works better.")
        rgb = np.asarray(image.convert("RGB"))[y0:y1, x0:x1]
        m = m[y0:y1, x0:x1]
        _ol.progress((k + 0.6) / len(srcs), f"Following its edges{part}")
        if net is None:
            f = Path(d.need(spec, "birefnet-general", "BiRefNet (cuts objects out)"))
            net = BiRefNet(spec.src / "BiRefNet", f if f.is_file() else next(f.rglob("*.pth")))
        size = max(rgb.shape[:2])
        a, soft = blend(net(rgb), m, max(3, round(0.012 * size)))
        if not soft:
            a = follow_edges(rgb, a, max(2, round(size / 500)))
        a = np.clip((a - 0.04) / 0.92, 0, 1)
        from PIL import Image
        out = Image.fromarray(np.dstack([own_colours(rgb, a), (a * 255).round().astype(np.uint8)]), "RGBA")
        dst = d.unique(spec.out_dir("prepared"), f"{src.stem}-{d.slug(words)}", ".png")
        out.save(dst)
        _ol.artifact("image", dst, f"‘{words}’ cut out{part}", before=str(src))
        done.append(str(dst))
    del net
    d.forget()
    _ol.metric("edges", "BiRefNet inside SAM 2.1" if soft else "SAM 2.1")
    _ol.output("image_path", done[0])
    if len(done) > 1:
        _ol.output("image_paths", done)
    _ol.progress(1.0, f"‘{words}’ cut out")

if __name__ == "__main__":
    main()
