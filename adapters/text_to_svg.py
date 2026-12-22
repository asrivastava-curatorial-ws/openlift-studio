"""Text → SVG: a local coding model (llama.cpp) draws the described graphic as plain SVG 1.1.
OpenLift checks each drawing (well-formed XML, only plain shapes / groups / text / gradients, valid path
data, something visible), cleans it for CorelDRAW and Inkscape, and sends any problem back to the model
for a fix, up to the chosen number of attempts.

Environment: llm (llama-cpp-python). Standard library otherwise.
Outputs: svg_path
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import _ol
import _svg
from text_to_cad import find_gguf, gpu_layers

SYSTEM = """You are an expert vector illustrator. You draw exactly what the user describes as clean, editable SVG 1.1 code for CorelDRAW, Inkscape and Illustrator.

Rules:
- Start with <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 W H"> using the requested proportions (default 800 × 600).
- Use only these elements: g, path, rect, circle, ellipse, line, polyline, polygon, text, tspan, defs, linearGradient, radialGradient, stop, title.
- Style with attributes only (fill, stroke, stroke-width, opacity, font-family, font-size, font-weight, text-anchor). Never use <style>, class or style="...".
- No scripts, images, links, filters, masks, clip paths or <use>.
- Group related shapes in <g id="..."> with short meaningful ids (background, frame, icon, title, labels, ...), like layers.
- Keep every text as real <text> so it stays editable. Use font-family="Arial, Helvetica, sans-serif" unless asked otherwise; for Hindi use "Noto Sans Devanagari, Mangal, sans-serif"; for Kannada "Noto Sans Kannada, Tunga, sans-serif".
- Use simple, clean geometry and round coordinates to at most one decimal.
- Reply with one ```svg code block and nothing else."""

EXAMPLES = [
    ("A flat icon of a green leaf on a white rounded square, with a darker vein down the middle.",
     """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">
  <g id="background">
    <rect x="8" y="8" width="240" height="240" rx="40" fill="#ffffff" stroke="#d0d7de" stroke-width="4"/>
  </g>
  <g id="leaf">
    <path d="M64 192 C64 104 120 56 200 56 C200 136 152 192 64 192 Z" fill="#2da44e"/>
    <path d="M72 184 L184 72" fill="none" stroke="#1a7f37" stroke-width="8" stroke-linecap="round"/>
  </g>
</svg>"""),
    ("A museum direction sign, 3:1, dark blue with a white arrow pointing right and the words 'Science Gallery'.",
     """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 300">
  <defs>
    <linearGradient id="panel" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#1f4e8c"/>
      <stop offset="1" stop-color="#16385f"/>
    </linearGradient>
  </defs>
  <g id="background">
    <rect x="0" y="0" width="900" height="300" rx="24" fill="url(#panel)"/>
  </g>
  <g id="text">
    <text x="60" y="175" font-family="Arial, Helvetica, sans-serif" font-size="72" font-weight="bold" fill="#ffffff">Science Gallery</text>
  </g>
  <g id="arrow">
    <path d="M700 130 L790 130 L790 95 L860 150 L790 205 L790 170 L700 170 Z" fill="#ffffff"/>
  </g>
</svg>"""),
]

CODE_RE = re.compile(r"```(?:svg|xml|html)?\s*\n(.*?)```", re.S)


def extract_svg(text: str) -> str:
    blocks = [b.strip() for b in CODE_RE.findall(text or "")]
    blocks = [b for b in blocks if "<svg" in b] or blocks
    if blocks:
        return max(blocks, key=len)
    m = re.search(r"<svg\b.*?</svg>", text or "", re.S)
    return m.group(0) if m else ""


def request_text(description: str, ratio: str) -> str:
    extra = ""
    if ratio and ratio != "auto":
        box = RATIOS.get(ratio)
        extra = f" Use a {ratio} canvas" + (f" (viewBox=\"0 0 {box[0]} {box[1]}\")." if box else ".")
    return f"{description.strip()}{extra}\n\nDraw this as SVG 1.1 following the rules."


def repair_text(err: str, line: int | None, svg: str) -> str:
    where = ""
    if line:
        lines = svg.splitlines()
        if 1 <= line <= len(lines):
            where = f" at line {line}:\n    {lines[line - 1].strip()[:200]}"
    return (f"That SVG has a problem{where}\n{err}\n\nFix it and reply with the complete corrected SVG in one "
            "```svg block, following all the rules.")


RATIOS = {"auto": None, "1:1": (800, 800), "4:3": (800, 600), "3:4": (600, 800), "16:9": (1280, 720),
          "9:16": (720, 1280), "3:1": (900, 300), "A4 portrait": (210, 297), "A4 landscape": (297, 210)}


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    description = str(p.get("prompt") or "").strip()
    if len(description) < 6:
        _ol.fail("Describe the graphic first: what it shows, its style and colours, and any text.")
    model_id = str(p.get("model") or "qwen25-coder-7b")
    model_dir = (spec.get("models") or {}).get(model_id)
    if not model_dir:
        _ol.fail(f"The model {model_id} is not downloaded. Open Engines → Local language model.")
    attempts = max(1, min(8, int(p.get("attempts", 3))))
    temperature = float(p.get("temperature", 0.3))
    seed = int(p.get("seed", 42))
    ratio = str(p.get("ratio", "auto"))
    size_mm = None
    if float(p.get("width_mm") or 0) > 0 and float(p.get("height_mm") or 0) > 0:
        size_mm = (float(p["width_mm"]), float(p["height_mm"]))
    work = spec.step_dir

    import llama_cpp
    from llama_cpp import Llama
    gguf = find_gguf(model_dir)
    gpu_ok = bool(llama_cpp.llama_supports_gpu_offload())
    n_layers = gpu_layers(gguf, int(p.get("model_layers", 48)), gpu_ok)
    where = "CPU" if n_layers == 0 else ("GPU" if n_layers < 0 else f"GPU ({n_layers} layers) + CPU")
    _ol.progress(0.02, f"Loading {gguf.name} on the {where}")
    t0 = time.time()
    llm = Llama(model_path=str(gguf), n_ctx=int(p.get("context", 8192)), n_gpu_layers=n_layers, seed=seed, verbose=False)
    _ol.log(f"model loaded in {time.time() - t0:.1f}s ({where}; llama.cpp {llama_cpp.__version__})")

    messages = [{"role": "system", "content": SYSTEM}]
    for q, a in EXAMPLES:
        messages += [{"role": "user", "content": request_text(q, "auto")},
                     {"role": "assistant", "content": f"```svg\n{a}\n```"}]
    if size_mm and ratio == "auto":
        ratio = f"{size_mm[0]:g}:{size_mm[1]:g}"
    messages.append({"role": "user", "content": request_text(description, ratio)})
    base_len = len(messages)
    history: list[dict] = []
    final = None
    svg = ""
    span = 0.9 / attempts
    for attempt in range(1, attempts + 1):
        start = 0.05 + span * (attempt - 1)
        _ol.progress(start, f"Drawing (attempt {attempt}/{attempts})")
        text, tokens = "", 0
        for chunk in llm.create_chat_completion(messages=messages, temperature=temperature, top_p=0.95,
                                                max_tokens=int(p.get("max_tokens", 3000)), seed=seed + attempt,
                                                stream=True):
            text += chunk["choices"][0].get("delta", {}).get("content") or ""
            tokens += 1
            if tokens % 40 == 0:
                _ol.progress(start + span * 0.8 * min(1.0, tokens / 1500),
                             f"Drawing (attempt {attempt}/{attempts}, {tokens} tokens)")
        svg = extract_svg(text)
        raw = work / f"attempt_{attempt}.svg.txt"
        raw.write_text(svg or text, encoding="utf-8")
        err, line, notes = None, None, []
        if not svg:
            err = "The reply contained no SVG."
        else:
            try:
                out, info, notes = _svg.clean_text(svg, size_mm, " ".join(description.split())[:120])
                final = (out, info)
            except _svg.SvgError as e:
                err, line = str(e), e.line
        history.append({"attempt": attempt, "ok": err is None, "error": err, "removed": notes[:20], "file": raw.name})
        if err is None:
            if notes:
                _ol.log(f"cleaned for CorelDRAW: {', '.join(sorted(set(notes)))[:400]}")
            break
        _ol.log(f"attempt {attempt}: {err}")
        del messages[base_len:]
        messages += [{"role": "assistant", "content": f"```svg\n{svg}\n```" if svg else text[:4000]},
                     {"role": "user", "content": repair_text(err, line, svg)}]
    (work / "attempts.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
    _ol.artifact("file", work / "attempts.json", "Attempts and errors")
    if final is None:
        _ol.fail(f"The model could not draw a valid SVG in {attempts} attempt(s). Last problem: {history[-1]['error']} "
                 "Try a simpler description (one subject, a few colours, any text in quotes), the 14B model, or more attempts.")
    out, info = final
    od = spec.out_dir("svg")
    slug = re.sub(r"[^a-z0-9]+", "-", description.lower())[:40].strip("-") or "drawing"
    path = od / f"{slug}.svg"
    path.write_text(out, encoding="utf-8")
    _ol.artifact("image", path, "Editable SVG (CorelDRAW, Inkscape, Illustrator)")
    _ol.metric("attempts", len(history))
    _ol.metric("elements", info["elements"])
    _ol.metric("groups", info["groups"])
    if info["texts"]:
        _ol.metric("texts", " · ".join(info["texts"])[:120])
    _ol.output("svg_path", str(path))
    _ol.progress(1.0, f"SVG ready: {info['elements']} shapes in {info['groups']} groups")


if __name__ == "__main__":
    main()
