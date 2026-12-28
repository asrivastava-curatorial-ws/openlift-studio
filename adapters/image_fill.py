"""Work on a part of a picture; every pixel outside that part stays exactly as it was.

remove   take something out and continue the background behind it (LaMa, Apache-2.0: no description, no invention)
add      put something new there (the old content is taken out first, then FLUX.2 klein paints the description)
change   change what is there by instruction (FLUX.2 klein sees the original)
extend   make the picture wider or taller, continuing it on the new sides

Environment: diffusion. Inputs: image; mask (optional picture: white = the part), or params.pick = its name.
Only the surroundings of the part are worked on, at the model's own resolution, and set back in with a soft edge.
Outputs: image_path, mask_path
"""

from __future__ import annotations

import random
from pathlib import Path

import _diffusion as d
import _ol
import _safety

TITLES = {"remove": "removed", "add": "added", "change": "changed", "extend": "extended"}


def grow(mask, px: int):
    from PIL import ImageFilter
    for _ in range(max(0, px) // 4):
        mask = mask.filter(ImageFilter.MaxFilter(9))
    return mask


def window(box, size, margin: float, least: int, multiple: int = 1) -> tuple[int, int, int, int]:
    """The part's box with its surroundings, inside the picture."""
    x0, y0, x1, y1 = box
    m = max(least, margin * max(x1 - x0, y1 - y0))
    return (int(max(0, x0 - m)), int(max(0, y0 - m)), int(min(size[0], x1 + m)), int(min(size[1], y1 + m)))


class Lama:
    """LaMa fills the white part of a mask from its surroundings."""

    def __init__(self, spec):
        import torch
        folder = d.need(spec, "big-lama", "LaMa (removes things)")
        f = Path(folder) if Path(folder).is_file() else d.one_file(folder, "*.pt")
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = torch.jit.load(str(f), map_location="cpu").eval().to(self.dev)

    def fill(self, image, mask, max_side: int = 1280):
        import numpy as np
        import torch
        from PIL import Image
        s = min(1.0, max_side / max(image.size))
        w, h = (max(8, round(v * s / 8) * 8) for v in image.size)
        im = np.asarray(image.resize((w, h), Image.LANCZOS), dtype=np.float32) / 255.0
        mk = (np.asarray(mask.resize((w, h), Image.BILINEAR)) > 20).astype(np.float32)
        with torch.inference_mode():
            out = self.net(torch.from_numpy(im).permute(2, 0, 1)[None].to(self.dev), torch.from_numpy(mk)[None, None].to(self.dev))
        res = (out[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
        return Image.fromarray(res).resize(image.size, Image.LANCZOS)

    def close(self):
        self.net = None
        d.forget()


def lama(spec, image, mask, max_side: int = 1280):
    net = Lama(spec)
    out = net.fill(image, mask, max_side)
    net.close()
    return out


def spots(mask, join: int = 24) -> list:
    """The marked parts one by one, smallest first: [(box, its own mask)]. Parts closer than ``join`` px belong together."""
    import cv2
    import numpy as np
    m = (np.asarray(mask) > 20).astype(np.uint8)
    wide = cv2.dilate(m, np.ones((join + 1, join + 1), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(wide, connectivity=8)
    out = []
    for i in sorted(range(1, n), key=lambda i: stats[i, cv2.CC_STAT_AREA]):
        x, y, w, h = (int(v) for v in stats[i, :4])
        own = np.zeros_like(m)
        own[y:y + h, x:x + w] = m[y:y + h, x:x + w] * (lab[y:y + h, x:x + w] == i)
        ys, xs = np.nonzero(own[y:y + h, x:x + w])
        out.append(((x + int(xs.min()), y + int(ys.min()), x + int(xs.max()) + 1, y + int(ys.max()) + 1), own))
    return out


def take_out(net, image, mask, on_step=None):
    """Fill every marked part from its surroundings. Each part gets its own window, so that small things in a large photo
    are filled at the photo's own sharpness; what is already filled helps the next."""
    import cv2
    import numpy as np
    from PIL import Image
    left = (np.asarray(mask) > 20).astype(np.uint8)
    out = image.copy()
    todo = spots(mask)
    for k, (box, own) in enumerate(todo):
        win = window(box, image.size, 0.6, 96)
        x0, y0, x1, y1 = win
        ring = max(3, round(2 * max(x1 - x0, y1 - y0) / 1280))
        here, unknown = out.crop(win), left[y0:y1, x0:x1]
        hole = cv2.dilate(unknown, np.ones((2 * ring + 1, 2 * ring + 1), np.uint8)) * 255
        new = net.fill(here, Image.fromarray(hole))
        out.paste(put_back(here, new, Image.fromarray(own[y0:y1, x0:x1] * 255), ring), win[:2])
        left[own > 0] = 0
        if on_step:
            on_step(k + 1, len(todo))
    return out


def match_colours(new, old, mask):
    """Painted pictures come back a shade off: shift the new part so that the ring around it matches the original."""
    import numpy as np
    from PIL import Image
    ring = (np.asarray(grow(mask, 24)) > 128) & (np.asarray(mask) < 20)
    if ring.sum() < 64:
        return new
    a, b = np.asarray(new).astype(np.float32), np.asarray(old).astype(np.float32)
    shift = np.clip((b[ring] - a[ring]).mean(0), -18, 18)
    return Image.fromarray(np.clip(a + shift, 0, 255).astype(np.uint8))


def put_back(image, new, mask, ring: float):
    """``new`` over ``image``: completely inside the marked part (nothing of what was there may shine through), fading
    out within ``ring`` pixels around it. Further out every pixel stays exactly as it was."""
    import cv2
    import numpy as np
    from PIL import Image
    away = cv2.distanceTransform((np.asarray(mask) <= 20).astype(np.uint8), cv2.DIST_L2, 5)
    soft = np.clip(1.0 - away / max(float(ring), 1e-3), 0.0, 1.0)
    return Image.composite(new, image, Image.fromarray((soft * 255).round().astype(np.uint8)))


def main() -> None:
    import numpy as np
    from PIL import Image, ImageFilter
    spec = _ol.load_spec()
    p = spec.params
    action = str(p.get("action") or "remove")
    prompt = " ".join(str(p.get("prompt") or "").split())
    if action in ("add", "change") and len(prompt) < 3:
        _ol.fail("Write what should be there." if action == "add" else "Write what to change.")
    _safety.check_prompt(prompt)
    src = spec.input_list("image")[0]
    image = d.load_image(src, 6000)
    offset = (0, 0)

    # -- which part
    if action == "extend":
        r = str(p.get("extend_to") or "16:9")
        if r in d.RATIOS:
            rw, rh = d.RATIOS[r]
            W, H = max(image.width, round(image.height * rw / rh)), max(image.height, round(image.width * rh / rw))
        else:
            W, H = round(image.width * 1.5), round(image.height * 1.5)
        side = {"left": (0.0, 0.5), "right": (1.0, 0.5), "top": (0.5, 0.0), "bottom": (0.5, 1.0)}.get(str(p.get("keep_at")), (0.5, 0.5))
        offset = (round((W - image.width) * side[0]), round((H - image.height) * side[1]))
        if (W - image.width) + (H - image.height) < 16:
            _ol.fail("The picture already has this shape. Choose another one.")
        canvas = Image.new("RGB", (W, H))
        canvas.paste(image, offset)
        mask = Image.new("L", (W, H), 255)
        inset = max(4, round(0.012 * min(image.size)))          # repaint a thin edge of the original for a clean join
        x0 = offset[0] + (inset if offset[0] else 0)
        y0 = offset[1] + (inset if offset[1] else 0)
        x1 = offset[0] + image.width - (inset if offset[0] + image.width < W else 0)
        y1 = offset[1] + image.height - (inset if offset[1] + image.height < H else 0)
        mask.paste(0, (x0, y0, x1, y1))
        _safety.no_people_in(mask, image, src, offset, "The new part")
    else:
        canvas = image
        painted = spec.input_list("mask")
        if painted:
            mask = d.load_image(painted[0]).convert("L").resize(image.size, Image.BILINEAR)
            count = 1
        elif str(p.get("pick") or "").strip():
            import _pick
            mask, count = _pick.pick(spec, image, str(p["pick"]), bool(p.get("pick_every", True)), float(p.get("pick_confidence", 0.35)))
            mask = grow(mask, max(4, round(0.008 * max(image.size))))
        else:
            _ol.fail("Paint over the part first, or write its name.")
        if np.asarray(mask).max() < 40:
            _ol.fail("Nothing is painted yet: paint over the part first.")
        _ol.metric("parts", count)
        if action != "remove":
            _safety.no_people_in(mask, image, src)
    box = mask.point(lambda v: 255 if v > 20 else 0).getbbox()
    share = (np.asarray(mask) > 100).mean()
    if share > 0.92:
        _ol.fail("Almost the whole picture is marked. Mark a smaller part, or use ‘Edit a picture’.")

    seed = int(p.get("seed", -1))
    seed = random.randrange(2**31 - 1) if seed < 0 else seed
    n = 1 if action == "remove" else max(1, min(6, int(p.get("variants", 2))))
    margin = {"remove": 0.6, "add": 0.5, "change": 0.35, "extend": 9.0}[action]
    win = (0, 0, *canvas.size) if action == "extend" else window(box, canvas.size, margin, 96)
    part, pm = canvas.crop(win), mask.crop(win)
    ring = max(8, round(0.008 * max(part.size)))

    _ol.progress(0.06, "Continuing the background" if action in ("remove", "extend") else "Clearing the part")
    if action == "change":
        bare = part
    elif action == "extend":
        bare = put_back(part, lama(spec, part, pm), pm, 0)
    else:
        net = Lama(spec)
        bare = take_out(net, part, pm, lambda k, n: _ol.progress((0.06 + 0.9 * k / n) if action == "remove" else 0.06, f"Part {k} of {n}" if n > 1 else "Cleared"))
        net.close()
    results = []
    if action == "remove":
        results.append((bare, None))
    else:
        w, h = d.fit_size((part.width, part.height), 1.0, 16)
        text = {"add": f"Add {prompt} to this picture. Match its light, perspective, scale and style.",
                "change": prompt,
                "extend": "Continue this picture naturally towards its edges, with the same light, perspective and style, as "
                          "one seamless photograph." + (f" {prompt}" if prompt else "")}[action]
        painter = d.Painter(spec, "klein", inpaint=True)
        painter.read([text])
        painter.load(3.0)
        check = _safety.PictureCheck(spec)
        steps = int(p.get("steps") or 0) or 6
        small, smask = bare.resize((w, h), Image.LANCZOS), pm.resize((w, h), Image.BILINEAR)
        smask = grow(smask, 8).filter(ImageFilter.GaussianBlur(2))
        for i in range(n):
            lo, hi = 0.2 + 0.75 * i / n, 0.2 + 0.75 * (i + 1) / n
            out = painter.paint(0, d.StepBar(lo, hi, f"Version {i + 1} of {n}" if n > 1 else "Painting"), seed + i, steps,
                                image=small, mask_image=smask, width=w, height=h, strength=1.0)
            if check.ok(out):
                out = out.resize(part.size, Image.LANCZOS)
                results.append((match_colours(out, bare, pm), seed + i))
        check.report()
        if not results:
            _ol.fail("No version passed the safety check. Change the description and try again.")

    od = spec.out_dir("pictures")
    mask_file = spec.job_dir / "mask.png"
    mask.save(mask_file)
    paths = []
    for i, (new, s) in enumerate(results):
        full = canvas.copy()
        full.paste(new if action == "remove" else put_back(part, new, pm, ring), win[:2])
        f = d.unique(od, f"{src.stem}-{TITLES[action]}" + (f"-{i + 1}" if len(results) > 1 else ""), ".png")
        d.save_picture(full, f, {"tool": "fill_image", "action": action, "prompt": prompt, "from": src.name, "seed": s,
                                 "model": "LaMa" if action == "remove" else "FLUX.2 klein 4B", "size": list(full.size),
                                 "licence": "Apache-2.0", "generated": _safety.made_by_openlift(src)}, composite=True)
        _ol.artifact("image", f, f"{TITLES[action].capitalize()}" + (f" · version {i + 1}" if len(results) > 1 else ""),
                     before=str(src))
        paths.append(str(f))
    _ol.artifact("image", mask_file, "The marked part")
    _ol.metric("changed", f"{100 * share:.1f} % of the picture")
    _ol.output("image_path", paths[0])
    _ol.output("image_paths", paths)
    _ol.output("mask_path", str(mask_file))
    _ol.progress(1.0, f"{canvas.width} × {canvas.height}, {len(paths)} version(s)")


if __name__ == "__main__":
    main()
