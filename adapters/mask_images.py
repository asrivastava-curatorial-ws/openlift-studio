"""Mask the background of capture photos (turntables, photo tents, sweeps), so only the object is solved
and trained.

Environment: sfm (OpenCV) for method "backdrop"; segment (ONNX Runtime + OpenCV) for method "ai".
Inputs:  outputs.images_dir (prepared photos)
Outputs: masks_dir — one "<image name>.png" per photo, COLMAP's convention: 255 = object, 0 = ignore.

backdrop  A plain backdrop and turntable (white, black, grey or chroma green/blue). The backdrop colours
          are learnt from each photo's border, everything clearly different is the object; the largest
          regions are kept, holes filled and the edge refined with GrabCut. No AI model, no GPU.
ai        Any background: the ISNet salient-object model (Apache-2.0, run with ONNX Runtime on the CPU).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

import _ol

WORK = 768          # processing size (longest side); masks are scaled back to full size


def clean(mask: np.ndarray, min_share: float = 0.2, hole_share: float = 0.01) -> np.ndarray:
    """Keep the large regions (≥ min_share of the largest), fill small holes, smooth the edge.

    Holes larger than ``hole_share`` of the object stay background: that is the backdrop seen through a
    handle or a loop, not a highlight on the object."""
    import cv2
    m = (mask > 0).astype(np.uint8)
    k = max(3, (min(m.shape) // 200) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return m * 255
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = 1 + np.nonzero(areas >= areas.max() * min_share)[0]
    m = np.isin(lab, keep).astype(np.uint8)
    # holes: regions not reachable from the border; fill only the small ones
    flood = np.pad(m, 1).copy()
    cv2.floodFill(flood, None, (0, 0), 1)
    holes = (flood == 0)[1:-1, 1:-1].astype(np.uint8)
    nh, hlab, hstats, _ = cv2.connectedComponentsWithStats(holes, 8)
    if nh > 1:
        small = 1 + np.nonzero(hstats[1:, cv2.CC_STAT_AREA] <= max(16, hole_share * int(m.sum())))[0]
        m = (m > 0) | np.isin(hlab, small)
    return (m > 0).astype(np.uint8) * 255


def backdrop_distance(img_bgr: np.ndarray) -> tuple[np.ndarray, bool]:
    """Colour distance (ΔE-like, lightness down-weighted) of every pixel to the backdrop colours learnt
    from the photo's border, and whether that border looks like a plain backdrop."""
    import cv2
    h, w = img_bgr.shape[:2]
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1:] -= 128.0
    b = max(2, int(0.04 * min(h, w)))
    border = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                             lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    k = 3
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, labels, centres = cv2.kmeans(border, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    # ignore tiny clusters (an object touching the border)
    counts = np.bincount(labels.ravel(), minlength=k)
    centres = centres[counts >= 0.1 * counts.max()]
    # lightness differences matter less than colour: shadows on a sweep stay background
    wts = np.array([0.5, 1.0, 1.0], np.float32)
    d = np.min(np.stack([np.sqrt((((lab - c) * wts) ** 2).sum(-1)) for c in centres]), axis=0)
    bd = np.min(np.stack([np.sqrt((((border - c) * wts) ** 2).sum(-1)) for c in centres]), axis=0)
    plain = float(np.quantile(bd, 0.9)) < 8.0
    return d, plain


def refine_ai(img_bgr: np.ndarray, m: np.ndarray) -> np.ndarray:
    """With a plain backdrop, drop large backdrop-coloured regions the AI kept: the turntable top and the
    backdrop seen through loops and handles."""
    d, plain = backdrop_distance(img_bgr)
    if not plain:
        return m
    import cv2
    bg_like = ((d < 6.0) & (m > 0)).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bg_like, 8)
    if n <= 1:
        return m
    big = 1 + np.nonzero(stats[1:, cv2.CC_STAT_AREA] >= 0.004 * m.size)[0]
    out = m.copy()
    out[np.isin(lab, big)] = 0
    return clean(out)


def backdrop_mask(img_bgr: np.ndarray, threshold: float = 0.0) -> np.ndarray:
    import cv2
    d, _ = backdrop_distance(img_bgr)
    d8 = np.clip(d * 4.0, 0, 255).astype(np.uint8)
    otsu, _ = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t = max(float(otsu), 4.0 * (threshold if threshold > 0 else 10.0))   # ΔE ≥ 10 by default
    m = clean((d8 > t).astype(np.uint8))
    return grabcut(img_bgr, m)


def grabcut(img_bgr: np.ndarray, m: np.ndarray) -> np.ndarray:
    import cv2
    if m.max() == 0 or m.min() == 255:
        return m
    k = max(3, (min(m.shape) // 60) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    sure_fg = cv2.erode(m, se)
    maybe = cv2.dilate(m, se)
    gc = np.full(m.shape, cv2.GC_BGD, np.uint8)
    gc[maybe > 0] = cv2.GC_PR_BGD
    gc[m > 0] = cv2.GC_PR_FGD
    gc[sure_fg > 0] = cv2.GC_FGD
    try:
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv2.grabCut(img_bgr, gc, None, bgd, fgd, 2, cv2.GC_INIT_WITH_MASK)
        out = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        return clean(out)
    except cv2.error:
        return m


class Isnet:
    """ISNet (DIS) general-use salient object model via ONNX Runtime, as packaged for rembg."""

    def __init__(self, model: Path):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, (os.cpu_count() or 2) - 1)
        self.sess = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
        self.name = self.sess.get_inputs()[0].name

    def __call__(self, img_bgr: np.ndarray) -> np.ndarray:
        import cv2
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        x = cv2.resize(rgb, (1024, 1024), interpolation=cv2.INTER_AREA).astype(np.float32)
        x = x / max(float(x.max()), 1.0) - 0.5
        x = x.transpose(2, 0, 1)[None]
        pred = self.sess.run(None, {self.name: x})[0][0, 0]
        pred = (pred - pred.min()) / max(float(pred.max() - pred.min()), 1e-6)
        p = cv2.resize(pred, (img_bgr.shape[1], img_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
        return refine_ai(img_bgr, clean((p > 0.5).astype(np.uint8)))


def model_path() -> Path:
    root = Path(os.environ.get("OPENLIFT_MODELS", "."))
    return root / "segment" / "isnet-general-use.onnx"


def main() -> None:
    import cv2
    spec = _ol.load_spec()
    p = spec.params
    images_dir = Path(spec.outputs.get("images_dir") or "")
    if not images_dir.is_dir():
        _ol.fail("No prepared images found (prepare step missing).")
    method = p.get("method") or p.get("background") or "backdrop"
    names = sorted(x.name for x in images_dir.iterdir() if x.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not names:
        _ol.fail("No images to mask.")
    out = spec.job_dir / "masks"
    out.mkdir(parents=True, exist_ok=True)
    seg = None
    if method == "ai":
        mp = model_path()
        if not mp.exists():
            _ol.fail("The background-masking model is not downloaded. Open Engines → Background masking → download it.")
        seg = Isnet(mp)
    grow = int(p.get("mask_grow", 3))
    shares, odd = [], []
    for i, name in enumerate(names):
        img = cv2.imread(str(images_dir / name), cv2.IMREAD_COLOR)
        if img is None:
            _ol.fail(f"{name} could not be read.")
        h, w = img.shape[:2]
        s = WORK / max(h, w)
        small = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else img
        m = seg(small) if seg is not None else backdrop_mask(small, float(p.get("mask_threshold", 0) or 0))
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
        m = np.where(m >= 128, 255, 0).astype(np.uint8)
        if grow > 0:   # a little margin keeps the object's own edge
            m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
        share = float((m > 0).mean())
        shares.append(share)
        if share < 0.005 or share > 0.95:
            odd.append(name)
        cv2.imwrite(str(out / f"{name}.png"), m)
        if i == 0 or i == len(names) // 2:
            prev = img.copy()
            prev[m == 0] = (prev[m == 0] * 0.25).astype(np.uint8)
            pv = spec.job_dir / f"mask_preview_{i + 1}.jpg"
            cv2.imwrite(str(pv), prev, [cv2.IMWRITE_JPEG_QUALITY, 88])
            _ol.artifact("image", pv, f"Mask preview (photo {i + 1})")
        _ol.progress((i + 1) / len(names), f"Masking {i + 1}/{len(names)}")
    _ol.metric("masked_images", len(names))
    _ol.metric("object_share", f"{100 * float(np.median(shares)):.0f} % of each photo (median)")
    if odd:
        _ol.warn(f"{len(odd)} photo(s) look wrong after masking (almost nothing or almost everything kept), e.g. "
                 f"{', '.join(odd[:3])}. " + ("Is the backdrop plain? Try the AI method." if seg is None else ""))
    if len(odd) > 0.5 * len(names):
        _ol.fail("Masking failed for most photos. Use a plain, evenly lit backdrop, or the AI method, or turn "
                 "background removal off for scenes and rooms.")
    _ol.output("masks_dir", str(out))
    _ol.progress(1.0, f"{len(names)} masks")


if __name__ == "__main__":
    main()
