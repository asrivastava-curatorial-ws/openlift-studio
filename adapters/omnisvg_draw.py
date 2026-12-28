"""Pictures or words → a vector drawing of a few dozen closed, flat-coloured shapes, with OmniSVG 1.1 8B (Apache-2.0).

Tracing (VTracer) follows every pixel edge; OmniSVG looks at the picture and draws it again the way an illustrator would, so
there are few shapes with few points, easy to edit in CorelDRAW or Inkscape. Best for icons, emblems, cartoons and simple
illustrations; it leaves out photographic detail, and writing in pictures does not survive.

Environment: diffusion. Its own token tables (tokenizer.py, config.yaml) are used unmodified; its drawing library is not
needed, the paths are written here. Inputs: image (none = params.prompt is drawn). Params: versions, steadiness, max_tokens,
width_mm, height_mm, seed. Outputs: svg_path, svg_paths
"""

from __future__ import annotations

import random
import sys
import types
from pathlib import Path

import numpy as np

import _diffusion as d
import _ol
import _safety
import _svg

GRID = 200                      # OmniSVG's drawing grid
SYSTEM = """You are an expert SVG code generator. 
Generate precise, valid SVG path commands that accurately represent the described scene or object.
Focus on capturing key shapes, spatial relationships, and visual composition."""
KEYS = {r"^transformer\.visual\.": "model.visual.", r"^transformer\.model\.": "model.language_model.", r"^transformer\.lm_head\.": "lm_head."}


# ----------------------------------------------------------------------------- its tokens ↔ paths
def token_tables(src: Path, size: str):
    """Upstream's SVGTokenizer; the drawing library it imports for its own output is not installed and not used."""
    for name, what in {"deepsvg": (), "deepsvg.difflib": (), "deepsvg.difflib.tensor": ("SVGTensor",), "deepsvg.svglib": (),
                       "deepsvg.svglib.svg": ("SVG",), "deepsvg.svglib.geom": ("Bbox",)}.items():
        m = types.ModuleType(name)
        for w in what:
            setattr(m, w, type(w, (), {}))
        sys.modules.setdefault(name, m)
    sys.path.insert(0, str(src))
    from tokenizer import SVGTokenizer
    return SVGTokenizer(str(src / "config.yaml"), model_size=size)


def num(v: float) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".")


def path_data(rows, shift=(0.0, 0.0)) -> str:
    """Rows of [command, rx, ry, rotation, large, sweep, -, -, c1x, c1y, c2x, c2y, x, y] → an SVG path."""
    out, open_, start = [], False, ""
    x0, y0 = shift

    def pt(a, b):
        return f"{num(a - x0)} {num(b - y0)}"
    for r in rows:
        c, end = int(r[0]), pt(r[12], r[13])
        if c == 0:
            out.append("M" + end)
            open_, start = True, end
        elif not open_:
            continue                                     # a line without a start
        elif c == 1:
            out.append("L" + end)
        elif c == 2:
            out.append(f"C{pt(r[8], r[9])} {pt(r[10], r[11])} {end}")
        elif c == 3:
            out.append(f"A{num(abs(r[1]))} {num(abs(r[2]))} {num(r[3])} {int(r[4] > 0)} {int(r[5] > 0)} {end}")
        elif c == 6:
            if end != start:
                out.append("L" + end)
            out.append("Z")
    return " ".join(out)


def drawing(tables, ids, frame: tuple[float, float, float, float]) -> str | None:
    """Token ids of one answer → SVG text, cut to ``frame`` (the picture's own shape on the square grid)."""
    import contextlib
    import io
    import torch
    with contextlib.redirect_stdout(io.StringIO()):      # it prints a line per odd token
        ids = [i for i in ids if i != tables.PAD_TOKEN_ID]
        if tables.EOS_TOKEN_ID in ids:
            ids = ids[:ids.index(tables.EOS_TOKEN_ID)]
        xy = tables.process_generated_tokens(torch.tensor([[tables.BOS_TOKEN_ID, *ids, tables.EOS_TOKEN_ID]]))
        if len(xy) == 0:
            return None
        paths, colours = tables.raster_svg(xy)
        paths = paths[0] if paths else []
        fills = [tables.token_to_color(c) for c in colours]
    fills += ["#000000"] * (len(paths) - len(fills))
    x0, y0, w, h = frame
    body = []
    for rows, fill in zip(paths, fills):
        data = path_data(rows.tolist(), (x0, y0))
        if data.count(" ") < 3 or fill == "none":
            continue
        body.append(f'<path fill="{"#000000" if fill == "currentColor" else fill}" d="{data}"/>')
    if not body:
        return None
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {num(w)} {num(h)}"><g id="drawing">\n' + "\n".join(body)
            + "\n</g></svg>")


# ----------------------------------------------------------------------------- a small painter, to compare and to preview
def flatten(rows, scale: float, shift) -> list[np.ndarray]:
    """The path as polygons (curves in 16 pieces; an arc as its chord is enough to compare with)."""
    polys, cur, last = [], [], np.zeros(2)
    t = np.linspace(0, 1, 17)[1:, None]
    for r in rows:
        c, e = int(r[0]), np.array(r[12:14], float)
        if c == 0:
            if len(cur) > 2:
                polys.append(np.array(cur))
            cur = [e]
        elif c == 2:
            a, b = np.array(r[8:10], float), np.array(r[10:12], float)
            cur += list((1 - t) ** 3 * last + 3 * (1 - t) ** 2 * t * a + 3 * (1 - t) * t * t * b + t ** 3 * e)
        elif c in (1, 3):
            cur.append(e)
        if c != 6:
            last = e
    if len(cur) > 2:
        polys.append(np.array(cur))
    return [((p - np.array(shift)) * scale).astype(np.float32) for p in polys]


def paint(svg: str, long_side: int = 512) -> np.ndarray:
    """RGB preview of a drawing written by ``drawing``."""
    import re
    import cv2
    w, h = (float(v) for v in re.search(r'viewBox="0 0 (\S+) (\S+)"', svg).groups())
    s = long_side / max(w, h)
    im = np.full((max(1, round(h * s)), max(1, round(w * s)), 3), 255, np.uint8)
    for fill, data in re.findall(r'<path fill="#([0-9a-f]{6})" d="([^"]*)"', svg):
        rows = []
        for cmd, args in re.findall(r"([MLCAZ])([^MLCAZ]*)", data):
            v = [float(x) for x in args.split()]
            r = [0.0] * 14
            r[0] = {"M": 0, "L": 1, "C": 2, "A": 3, "Z": 6}[cmd]
            if cmd == "C":
                r[8:14] = v
            elif cmd != "Z":
                r[12:14] = v[-2:]
            rows.append(r)
        polys = [np.round(p * 16).astype(np.int32) for p in flatten(rows, s, (0, 0))]
        if polys:
            cv2.fillPoly(im, polys, tuple(int(fill[i:i + 2], 16) for i in (0, 2, 4)), cv2.LINE_AA, 4)
    return im


def likeness(a: np.ndarray, b: np.ndarray) -> float:
    """How alike two pictures are, 0–1 (colours of small areas and where the edges are)."""
    import cv2
    b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
    ga, gb = (cv2.GaussianBlur(x, (0, 0), 3).astype(np.float32) for x in (a, b))
    colour = 1 - np.abs(ga - gb).mean() / 128

    def edges(x):
        g = cv2.GaussianBlur(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), (0, 0), 2).astype(np.float32)
        e = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
        return cv2.GaussianBlur(e, (0, 0), 3).ravel()
    ea, eb = edges(a), edges(b)
    same = float((ea * eb).sum() / max(1e-6, np.linalg.norm(ea) * np.linalg.norm(eb)))
    return float(np.clip(0.6 * colour + 0.4 * same, 0, 1))


# ----------------------------------------------------------------------------- the model
class Model:
    def __init__(self, spec, size: str):
        torch, device, _ = d.torch_setup()
        import re
        from transformers import AutoConfig, AutoTokenizer, Qwen2_5_VLForConditionalGeneration, Qwen2VLImageProcessor
        base, weights = Path(d.need(spec, "omnisvg-base", "Qwen2.5-VL's settings (for OmniSVG)")), d.need(spec, "omnisvg-8b", "OmniSVG 8B")
        self.torch, self.device = torch, device
        self.tables = token_tables(spec.src / "OmniSVG", size)
        c = self.tables.config["model"]
        vocab = self.tables._get_model_specific_config("model", "vocab_size")
        self.bos, self.eos, self.pad = c["bos_token_id"], c["eos_token_id"], c["pad_token_id"]
        self.tok = AutoTokenizer.from_pretrained(base)
        self.eye = Qwen2VLImageProcessor.from_pretrained(base)
        cfg = AutoConfig.from_pretrained(base)
        for k in {id(x): x for x in (cfg, cfg.get_text_config())}.values():
            k.vocab_size, k.bos_token_id, k.eos_token_id, k.pad_token_id = vocab, self.bos, self.eos, self.pad
        cfg.tie_word_embeddings = False
        cfg.get_text_config().tie_word_embeddings = False
        state = torch.load(d.one_file(weights, "pytorch_model.bin"), map_location="cpu", weights_only=True, mmap=True)
        named = {}
        for k, v in state.items():
            for a, b in KEYS.items():
                k = re.sub(a, b, k)
            named[k] = v
        opts = {"dtype": torch.bfloat16}
        if device == "cuda":
            total = torch.cuda.get_device_properties(0).total_memory / 1024**3
            opts["device_map"] = {"": 0}
            if total < 20:                               # 17 GB of weights: 8-bit on 15 GB and more, otherwise 4-bit
                from transformers import BitsAndBytesConfig
                skip = {"llm_int8_skip_modules": ["visual", "lm_head"]}
                opts["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True, **skip) if total > 14.5 else BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, **skip)
                _ol.log(f"OmniSVG runs in {'8' if total > 14.5 else '4'}-bit on this GPU ({total:.0f} GB).")
        self.net = Qwen2_5_VLForConditionalGeneration.from_pretrained(None, config=cfg, state_dict=named, **opts).eval()
        missing = [k for k in self.net.state_dict() if k not in named and "rotary" not in k and not k.endswith(("SCB", "weight_format"))]
        if device != "cuda" and missing:
            _ol.fail(f"OmniSVG's weights do not fit its base model ({len(missing)} missing, e.g. {missing[0]}).")

    def answers(self, words: str, picture, n: int, temperature: float, top_p: float, top_k: int, penalty: float, most: int, seed: int, on_step):
        torch = self.torch
        extra, seen = {}, ""
        if picture is not None:
            e = self.eye(images=[picture], return_tensors="pt")
            count = int(e["image_grid_thw"][0].prod()) // self.eye.merge_size ** 2
            seen = "<|vision_start|>" + "<|image_pad|>" * count + "<|vision_end|>"
            extra = {"pixel_values": e["pixel_values"].to(self.net.device, self.net.dtype), "image_grid_thw": e["image_grid_thw"].to(self.net.device)}
        text = (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{words}{seen}<|im_end|>\n<|im_start|>assistant\n")
        ids = self.tok(text, return_tensors="pt", add_special_tokens=False).to(self.net.device)
        from transformers import StoppingCriteria, StoppingCriteriaList
        start = ids["input_ids"].shape[1]

        class Tell(StoppingCriteria):
            def __call__(self, x, scores, **kw):
                on_step(x.shape[1] - start)
                return torch.zeros(x.shape[0], dtype=torch.bool, device=x.device)
        torch.manual_seed(seed)
        with torch.inference_mode():
            out = self.net.generate(**ids, **extra, do_sample=True, temperature=temperature, top_p=top_p, top_k=top_k, repetition_penalty=penalty,
                                    max_new_tokens=most, num_return_sequences=n, eos_token_id=self.eos, pad_token_id=self.pad, bos_token_id=self.bos,
                                    use_cache=True, stopping_criteria=StoppingCriteriaList([Tell()]))
        return out[:, start:].tolist()


def on_square(im):
    """The whole picture on a white square, and which part of the drawing grid it takes."""
    from PIL import Image
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im)
    im = im.convert("RGB")
    side = max(im.size)
    sq = Image.new("RGB", (side, side), (255, 255, 255))
    x, y = (side - im.width) // 2, (side - im.height) // 2
    sq.paste(im, (x, y))
    k = GRID / side
    return sq.resize((448, 448), Image.LANCZOS), (x * k, y * k, im.width * k, im.height * k), im


def main() -> None:
    from PIL import Image, ImageOps
    spec = _ol.load_spec()
    p = spec.params
    files = spec.input_list("image")
    prompt = " ".join(str(p.get("prompt") or "").split())
    if files:
        _safety.no_real_faces(files, "redraw", "‘Trace’ works on any photo.")
    else:
        if len(prompt) < 3:
            _ol.fail("Describe the graphic first, or add a picture.")
        _safety.check_prompt(prompt)
    want = max(1, min(8, int(p.get("versions", 4))))
    seed = int(p.get("seed", 42))
    seed = random.randrange(2**31 - 1) if seed < 0 else seed
    most = max(256, min(4096, int(p.get("max_tokens", 2048))))
    _ol.progress(0.02, "Loading OmniSVG 8B")
    model = Model(spec, str(p.get("omnisvg_size") or "8B"))
    od = spec.out_dir("svg")
    check = _safety.PictureCheck(spec) if not files else None
    jobs = [(f.stem, f) for f in files] or [(d.slug(prompt, "drawing"), None)]
    paths: list[str] = []
    for k, (name, f) in enumerate(jobs):
        lo, hi = 0.12 + 0.85 * k / len(jobs), 0.12 + 0.85 * (k + 1) / len(jobs)

        def on_step(i, lo=lo, hi=hi, name=name):
            if i % 16 == 0:
                _ol.progress(lo + (hi - lo) * 0.95 * min(1.0, i / most), f"Drawing {name}: {i} steps")
        if f is None:
            icon = any(w in prompt.lower() for w in ("icon", "logo", "symbol", "badge", "pictogram", "emblem"))
            t, top_p, top_k, pen = (0.5, 0.88, 50, 1.05) if icon else (0.6, 0.90, 60, 1.03)          # upstream's own settings
            words = (f"Generate an SVG illustration for: {prompt}\n        \nRequirements:\n- Create complete SVG path commands\n"
                     "- Include proper coordinates and colors\n- Maintain visual clarity and composition")
            picture, frame, target = None, (0.0, 0.0, float(GRID), float(GRID)), None
        else:
            t, top_p, top_k, pen = 0.3, 0.90, 50, 1.05
            words = "Generate SVG code that accurately represents this image:"
            picture, frame, target = on_square(ImageOps.exif_transpose(Image.open(f)))
        found = []
        for ids in model.answers(words, picture, min(8, want + 2), t, top_p, top_k, pen, most, seed + k, on_step):
            svg = drawing(model.tables, ids, frame)
            if not svg:
                continue
            view = paint(svg)
            if view.mean() > 252:
                continue                                 # nearly empty
            score = likeness(np.asarray(target.resize((view.shape[1], view.shape[0]))), view) if target is not None else svg.count("<path")
            found.append((score, svg, view))
        if check:
            found = [x for x in found if check.ok(Image.fromarray(x[2]))]
        found.sort(key=lambda x: -x[0])
        if not found:
            _ol.warn(f"{name}: no usable drawing came out. Try another seed" + (", or trace it instead." if f else "."))
            continue
        size = None
        if float(p.get("width_mm") or 0) > 0:
            wmm = float(p["width_mm"])
            size = (wmm, float(p.get("height_mm") or 0) or round(wmm * frame[3] / frame[2], 2))
        for i, (score, svg, _) in enumerate(found[:want]):
            text, info, _notes = _svg.clean_text(svg, size, prompt[:120] or name)
            g = d.unique(od, _ol.file_name(name, "drawing") + (f"-{i + 1}" if want > 1 else ""), ".svg")
            g.write_text(text, encoding="utf-8")
            note = f", {score:.0%} alike" if target is not None else ""
            _ol.artifact("image", g, f"{name} · {info['elements']} shapes{note}", **({"before": str(f)} if f else {}))
            paths.append(str(g))
    if check:
        check.report()
    if not paths:
        _ol.fail("No usable drawing came out. Try another seed, or simpler words.")
    _ol.metric("drawings", len(paths))
    _ol.metric("model", f"OmniSVG 1.1 {p.get('omnisvg_size') or '8B'}")
    _ol.output("svg_path", paths[0])
    _ol.output("svg_paths", paths)
    _ol.progress(1.0, f"{len(paths)} drawing(s)")


if __name__ == "__main__":
    main()
