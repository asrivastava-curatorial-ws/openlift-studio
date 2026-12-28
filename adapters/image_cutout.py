"""Cut the main object out of pictures: transparent PNGs, or a plain background, cropped and centred if wanted.

Environment: diffusion for quality "best" (BiRefNet, MIT, PyTorch on the GPU or CPU);
             segment for quality "fast" (ISNet, Apache-2.0, ONNX Runtime on the CPU).
Inputs: images. Params: quality, background (transparent | white | black | grey | colour), colour, crop,
margin (%), square, shadow. Outputs: image_path, image_paths, mask_paths
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

import _ol

MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


class BiRefNet:
    """The original network (github.com/ZhengPeng7/BiRefNet) with its general-use weights."""
    title = "BiRefNet general"

    def __init__(self, src: Path, weights: Path, side: int = 1024):
        import torch
        sys.path.insert(0, str(src))
        here = os.getcwd()
        from models.birefnet import BiRefNet as Net
        os.chdir(here)
        self.torch, self.side = torch, side
        self.net = Net(bb_pretrained=False)
        state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
        self.net.load_state_dict({k.replace("_orig_mod.", "").removeprefix("module."): v for k, v in state.items()})
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.dev == "cuda" else torch.float32
        self.net.eval().to(self.dev, self.dtype)

    def look(self, rgb: np.ndarray) -> np.ndarray:
        import cv2
        n = self.side
        x = cv2.resize(rgb, (n, n), interpolation=cv2.INTER_AREA if max(rgb.shape) > n else cv2.INTER_CUBIC)
        x = ((x.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]
        with self.torch.inference_mode():
            y = self.net(self.torch.from_numpy(x).to(self.dev, self.dtype))[-1].float().sigmoid()[0, 0].cpu().numpy()
        return np.clip(cv2.resize(y, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        """uint8 HWC → soft mask 0–1, same size. A small object in a large photo gets a second, closer look."""
        a = self.look(rgb)
        h, w = a.shape
        ys, xs = np.nonzero(a > 0.3)
        if max(h, w) > 1.3 * self.side and len(ys):
            m = 0.08 * max(xs.max() - xs.min(), ys.max() - ys.min()) + 16
            x0, x1 = int(max(0, xs.min() - m)), int(min(w, xs.max() + m))
            y0, y1 = int(max(0, ys.min() - m)), int(min(h, ys.max() + m))
            if (x1 - x0) * (y1 - y0) < 0.8 * w * h:
                close = np.zeros_like(a)
                close[y0:y1, x0:x1] = self.look(rgb[y0:y1, x0:x1])
                a = close
            a = follow_edges(rgb, a, max(2, round(max(h, w) / self.side * 2)))
        return a


class Isnet:
    title = "ISNet general use"

    def __init__(self, weights: Path):
        import mask_images
        self.net = mask_images.Isnet(weights)

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        import cv2
        x = cv2.resize(rgb, (1024, 1024), interpolation=cv2.INTER_AREA).astype(np.float32)
        x = (x / max(float(x.max()), 1.0) - 0.5).transpose(2, 0, 1)[None]
        y = self.net.sess.run(None, {self.net.name: x})[0][0, 0]
        y = (y - y.min()) / max(float(y.max() - y.min()), 1e-6)
        a = np.clip(cv2.resize(y, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR), 0, 1)
        return follow_edges(rgb, np.clip((a - 0.3) / 0.4, 0, 1), max(2, round(max(rgb.shape) / 1024 * 2)))


def follow_edges(rgb: np.ndarray, a: np.ndarray, r: int, eps: float = 1e-4) -> np.ndarray:
    """Make a mask that was enlarged follow the photo's own edges (guided filter, He 2010)."""
    import cv2
    g, p, k = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0, a.astype(np.float32), (2 * r + 1, 2 * r + 1)
    mg, mp = cv2.blur(g, k), cv2.blur(p, k)
    s = (cv2.blur(g * p, k) - mg * mp) / (cv2.blur(g * g, k) - mg * mg + eps)
    return np.clip(cv2.blur(s, k) * g + cv2.blur(mp - s * mg, k), 0.0, 1.0)


def network(spec):
    models = spec.get("models") or {}
    if str(spec.params.get("quality") or "best") == "fast":
        import mask_images
        f = mask_images.model_path()
        if not f.exists():
            _ol.fail("ISNet is not downloaded: open Engines → Background masking and download it.")
        return Isnet(f)
    if not models.get("birefnet-general"):
        _ol.fail("BiRefNet is not downloaded: open Engines → Image and video studio and download it.")
    f = Path(models["birefnet-general"])
    return BiRefNet(spec.src / "BiRefNet", f if f.is_file() else next(f.glob("*.pth")))


def own_colours(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """The object's own colours along its soft edge, without the old background shining through
    (approximate fast foreground estimation, Forte 2021: two blur-fusion passes)."""
    import cv2
    img, a = rgb.astype(np.float32), alpha[..., None].astype(np.float32)
    fg, bg = img, img
    for r in (90, 6):
        ba = cv2.blur(alpha.astype(np.float32), (r, r))[..., None]
        f = cv2.blur(fg * a, (r, r)) / (ba + 1e-5)
        b = cv2.blur(bg * (1 - a), (r, r)) / (1 - ba + 1e-5)
        fg = np.clip(f + a * (img - a * f - (1 - a) * b), 0, 255)
        bg = b
    return fg.round().astype(np.uint8)


def ground_shadow(alpha: np.ndarray, strength: float = 0.38) -> np.ndarray:
    """A soft contact shadow under the object (0–1), same size."""
    import cv2
    h, w = alpha.shape
    ys, xs = np.nonzero(alpha > 0.5)
    if len(ys) == 0:
        return np.zeros_like(alpha)
    y1, x0, x1 = ys.max(), xs.min(), xs.max()
    s = np.zeros((h, w), np.float32)
    rw, rh = max(4, int(0.46 * (x1 - x0))), max(3, int(0.045 * (x1 - x0)))
    cv2.ellipse(s, (int((x0 + x1) / 2), int(min(h - 1, y1 - rh * 0.2))), (rw, rh), 0, 0, 360, 1.0, -1)
    k = max(3, int(0.05 * (x1 - x0))) | 1
    return cv2.GaussianBlur(s, (k, k), 0) * strength


def hex_colour(text: str) -> tuple[int, int, int]:
    t = str(text or "").strip().lstrip("#")
    try:
        return tuple(int(t[i:i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]
    except ValueError:
        _ol.fail(f"‘{text}’ is not a colour. Write it like #0b3d2e.")


def main() -> None:
    from PIL import Image, ImageOps
    spec = _ol.load_spec()
    p = spec.params
    files = spec.input_list("images") or [Path(x) for x in spec.outputs.get("image_paths") or []]
    _ol.progress(0.02, "Loading the network")
    net = network(spec)
    bg = str(p.get("background") or "transparent")
    colour = {"white": (255, 255, 255), "black": (0, 0, 0), "grey": (232, 232, 232)}.get(bg) or (
        hex_colour(p.get("colour")) if bg == "colour" else None)
    od = spec.out_dir("cutouts")
    paths, masks, t0 = [], [], time.time()
    for k, src in enumerate(files):
        _ol.progress(0.05 + 0.92 * k / len(files), f"Cutting out {Path(src).name}")
        im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
        rgb = np.asarray(im)
        a = net(rgb)
        a = np.clip((a - 0.04) / 0.92, 0, 1)
        if (a > 0.5).mean() < 0.0005:
            _ol.warn(f"{Path(src).name}: nothing stands out from the background, so it was left out.")
            continue
        fg = own_colours(rgb, a)
        rgba = np.dstack([fg, (a * 255).round().astype(np.uint8)])
        sh = ground_shadow(a) if p.get("shadow") else None
        if p.get("crop", False) or p.get("square", False):
            ys, xs = np.nonzero(a > 0.05)
            x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
            m = round(float(p.get("margin", 8)) / 100 * max(x1 - x0, y1 - y0))
            W, H = x1 - x0 + 2 * m, y1 - y0 + 2 * m
            if p.get("square", False):
                W = H = max(W, H)
            ox, oy = (W - (x1 - x0)) // 2, (H - (y1 - y0)) // 2
            canvas = np.zeros((H, W, 4), np.uint8)
            canvas[oy:oy + y1 - y0, ox:ox + x1 - x0] = rgba[y0:y1, x0:x1]
            rgba = canvas
            if sh is not None:
                sh = ground_shadow(rgba[..., 3] / 255.0)
        if colour is None:
            if sh is not None:                  # black shadow underneath, both with transparency
                al = rgba[..., 3:4] / 255.0
                al2 = al + sh[..., None] * (1 - al)
                rgba = np.dstack([(rgba[..., :3] * al / np.maximum(al2, 1e-4)).round().astype(np.uint8),
                                  (al2 * 255).round().astype(np.uint8)])
            out = Image.fromarray(rgba, "RGBA")
        else:
            back = np.empty((*rgba.shape[:2], 3), np.float32)
            back[:] = colour
            if sh is not None:
                back *= (1 - sh)[..., None]
            al = rgba[..., 3:4].astype(np.float32) / 255.0
            out = Image.fromarray((rgba[..., :3] * al + back * (1 - al)).round().astype(np.uint8))
        stem, g, n = Path(src).stem, od / f"{Path(src).stem}-cutout.png", 2
        while g.exists():
            g, n = od / f"{stem}-cutout-{n}.png", n + 1
        info = None
        try:                                    # keep the record of a picture made with OpenLift
            from PIL.PngImagePlugin import PngInfo
            rec = json.loads((getattr(Image.open(src), "text", None) or {}).get("OpenLift") or "{}")
            if rec:
                info = PngInfo()
                info.add_text("OpenLift", json.dumps(rec, ensure_ascii=True))
        except Exception:  # noqa: BLE001 - not a PNG of ours
            pass
        out.save(g, pnginfo=info)
        mk = spec.out_dir("masks") / f"{g.stem}.png"
        Image.fromarray((a * 255).round().astype(np.uint8)).save(mk)
        _ol.artifact("image", g, f"{stem} · {out.width} × {out.height}", before=str(src))
        paths.append(str(g))
        masks.append(str(mk))
    if not paths:
        _ol.fail("No object was found. Use pictures where one thing stands out, or ‘Change part of a picture’ to pick it by name.")
    _ol.metric("model", net.title)
    _ol.metric("pictures", len(paths))
    _ol.metric("seconds", round(time.time() - t0, 1))
    _ol.output("image_path", paths[0])
    _ol.output("image_paths", paths)
    _ol.output("mask_paths", masks)
    _ol.progress(1.0, f"{len(paths)} cut-out(s)")


if __name__ == "__main__":
    main()
