"""Enlarge and sharpen pictures 2–4× with Real-ESRGAN (BSD-3-Clause), tile by tile, so any size works.

Environment: diffusion (spandrel). Inputs: images. Params: factor (2 | 3 | 4), kind (photo | drawing), strength,
seamless (the left and right side of a 360° picture belong together).
Transparent PNGs keep their transparency. Outputs: image_path, image_paths
"""

from __future__ import annotations

import time
from pathlib import Path

import _diffusion as d
import _ol
import _safety

MODELS = {"photo": ("realesrgan-x4plus", "Real-ESRGAN x4plus"), "drawing": ("realesrgan-anime", "Real-ESRGAN x4plus anime 6B")}


def enlarge(net, rgb, device, dtype, tile: int, pad: int = 24, on_tile=None):
    """rgb uint8 HWC → uint8 HWC, net.scale times larger. Tiles overlap by ``pad``; only their centres are used."""
    import numpy as np
    import torch
    s = net.scale
    h, w = rgb.shape[:2]
    out = np.empty((h * s, w * s, 3), np.uint8)
    boxes = [(y, x) for y in range(0, h, tile) for x in range(0, w, tile)]
    for i, (y, x) in enumerate(boxes):
        y1, x1 = min(h, y + tile), min(w, x + tile)
        ya, xa, yb, xb = max(0, y - pad), max(0, x - pad), min(h, y1 + pad), min(w, x1 + pad)
        t = torch.from_numpy(rgb[ya:yb, xa:xb].copy()).to(device).permute(2, 0, 1)[None].to(dtype) / 255.0
        with torch.inference_mode():
            r = net(t)[0].float().clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
        out[y * s:y1 * s, x * s:x1 * s] = r[(y - ya) * s:(y1 - ya) * s, (x - xa) * s:(x1 - xa) * s]
        if on_tile:
            on_tile((i + 1) / len(boxes))
    return out


def load(spec, kind: str):
    """The network on the GPU (half precision) or the CPU."""
    torch, device, _ = d.torch_setup()
    from spandrel import ImageModelDescriptor, ModelLoader
    mid, title = MODELS[kind]
    folder = Path(d.need(spec, mid, title))
    f = folder if folder.is_file() else d.one_file(folder, "*.pth")
    net = ModelLoader(device="cpu").load_from_file(str(f))
    if not isinstance(net, ImageModelDescriptor):
        _ol.fail(f"{f.name} is not an upscaling model.")
    dtype = torch.float16 if device == "cuda" and net.supports_half else torch.float32
    net.to(device, dtype).eval()
    return net, device, dtype, title


def main() -> None:
    import numpy as np
    from PIL import Image, ImageOps
    spec = _ol.load_spec()
    p = spec.params
    files = spec.input_list("images") or [Path(x) for x in spec.outputs.get("image_paths") or []]
    factor = int(p.get("factor", 2))
    strength = max(0.0, min(1.0, float(p.get("strength", 1.0))))
    net, device, dtype, title = load(spec, str(p.get("kind") or "photo"))
    tile = 512 if device == "cuda" and d.free_gb() > 5 else 256
    od = spec.out_dir("pictures")
    paths, t0 = [], time.time()
    for k, f in enumerate(files):
        im = ImageOps.exif_transpose(Image.open(f))
        alpha = im.convert("RGBA").getchannel("A") if im.mode in ("RGBA", "LA", "P") else None
        if alpha is not None and alpha.getextrema()[0] == 255:
            alpha = None
        rgb = im.convert("RGB")
        W, H = rgb.width * factor, rgb.height * factor
        if W * H > 400e6:
            _ol.fail(f"{Path(f).name}: {W} × {H} would be larger than 400 megapixels. Choose a smaller factor.")
        label = f"{Path(f).name}" + (f" ({k + 1} of {len(files)})" if len(files) > 1 else "")

        def on_tile(x, k=k, label=label):
            _ol.progress(0.05 + 0.92 * (k + x) / len(files), f"Enlarging {label}")
        a, edge = np.asarray(rgb), 32 if p.get("seamless") else 0
        if edge:
            a = np.pad(a, [(0, 0), (edge, edge), (0, 0)], mode="wrap")
        big = enlarge(net, a, device, dtype, tile, on_tile=on_tile)
        big = Image.fromarray(big[:, edge * net.scale:big.shape[1] - edge * net.scale] if edge else big)
        if big.size != (W, H):
            big = big.resize((W, H), Image.LANCZOS)
        if strength < 1.0:                     # keep some of the original's own grain
            big = Image.blend(rgb.resize((W, H), Image.LANCZOS), big, strength)
        if alpha is not None:
            big.putalpha(alpha.resize((W, H), Image.LANCZOS))
        generated = _safety.made_by_openlift(f)
        g = d.unique(od, f"{Path(f).stem}-{factor}x", ".png")
        d.save_picture(big, g, {"tool": "upscale_image", "model": title, "factor": factor, "from": Path(f).name,
                                "generated": generated, "size": [W, H]}, composite=True)
        _ol.artifact("image", g, f"{Path(f).stem} · {W} × {H}", before=str(f))
        paths.append(str(g))
    _ol.metric("model", title)
    _ol.metric("pictures", len(paths))
    _ol.metric("seconds", round(time.time() - t0, 1))
    _ol.output("image_path", paths[0])
    _ol.output("image_paths", paths)
    _ol.progress(1.0, f"{len(paths)} picture(s), {factor}×")


if __name__ == "__main__":
    main()
