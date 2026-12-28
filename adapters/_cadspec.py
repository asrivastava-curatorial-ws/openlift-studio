"""What a described part must be: overall size, holes and features, read from the description by the language
model, then compared with the solid that was really built (cad_check.py measures it). Standard library only.
"""

from __future__ import annotations

import re

NUMBER = r"\d+(?:\.\d+)?"
SPEC_SCHEMA = {
    "type": "object",
    "properties": {
        "overall_mm": {"type": "array", "minItems": 3, "maxItems": 3, "items": {"type": "number"}},
        "holes": {"type": "array", "maxItems": 8, "items": {
            "type": "object",
            "properties": {"diameter_mm": {"type": "number"}, "count": {"type": "integer"}, "through": {"type": "boolean"}},
            "required": ["diameter_mm", "count", "through"]}},
        "round_outsides_mm": {"type": "array", "maxItems": 6, "items": {"type": "number"}},
        "hollow": {"type": "boolean"},
    },
    "required": ["overall_mm", "holes", "round_outsides_mm", "hollow"],
}
SPEC_SYSTEM = """You read a description of a mechanical part and extract only what it states or what follows from it by simple arithmetic. Millimetres.
- overall_mm: the finished part's outer size [length X, width Y, height Z], largest footprint side as X, including every flange, boss and leg. Add stacked heights. Use 0 for a side the description does not fix.
- holes: every group of round holes, bores and counterbores with its diameter (never the radius), how many, and whether they go right through. A counterbored or stepped hole gives one entry per diameter.
- round_outsides_mm: diameters of round outer surfaces (shafts, bosses, flanges, discs).
- hollow: true for a box, housing, tube or enclosure with an inside space.
Do not invent anything. Clearance holes: M3 3.4, M4 4.5, M5 5.5, M6 6.6, M8 9, M10 11."""
SPEC_EXAMPLES = [
    ("A flanged bushing: flange 40 mm diameter and 5 mm thick, body 20 mm diameter and 25 mm long above the flange, "
     "with a 10 mm through bore.",
     {"overall_mm": [40, 40, 30], "holes": [{"diameter_mm": 10, "count": 1, "through": True}],
      "round_outsides_mm": [40, 20], "hollow": False}),
    ("An L bracket 60 mm wide, legs 50 mm and 40 mm, 5 mm thick, two 6 mm holes in each leg.",
     {"overall_mm": [60, 50, 40], "holes": [{"diameter_mm": 6, "count": 4, "through": True}],
      "round_outsides_mm": [], "hollow": False}),
]

BRIEF_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "maxLength": 60},
        "overall": {"type": "string", "maxLength": 160},
        "body": {"type": "string", "maxLength": 400},
        "features": {"type": "array", "minItems": 1, "maxItems": 12, "items": {"type": "string", "maxLength": 240}},
        "edges": {"type": "string", "maxLength": 200},
        "assumptions": {"type": "array", "maxItems": 8, "items": {"type": "string", "maxLength": 160}},
    },
    "required": ["name", "overall", "body", "features", "edges", "assumptions"],
}
BRIEF_SYSTEM = """You are a senior mechanical designer. You turn a short request into a complete, buildable specification for one part, so a CAD programmer needs to guess nothing.

- Keep every dimension and feature the request gives, exactly. Never contradict it.
- Fill in what is missing with sound engineering values: standard clearance holes (M3 3.4, M4 4.5, M5 5.5, M6 6.6, M8 9, M10 11 mm), walls of 2 to 4 mm for plastic and 4 to 8 mm for metal, hole centres at least 1.5 diameters from an edge, stiffening ribs or gussets where a real part has them.
- overall: outer length × width × height in mm.
- body: the main solid and how to build it (extrude, revolve, box, shell), with sizes.
- features: one per line, in build order. For each: what it is, its size, how many, and where, as coordinates from the part's centre (X, Y) and its base (Z = 0), or as a distance from named edges. Say if a hole goes through or how deep it is.
- edges: which edges get fillets or chamfers and how large, always smaller than the thinnest wall they touch. Keep it simple.
- assumptions: every value you added yourself.
- Plain millimetres. No threads (give the plain hole instead), no text, no materials, no tolerances. One solid part."""


def brief_text(b: dict) -> str:
    """The specification as text: shown to the user, and given to the model that writes the program."""
    lines = [f"{b['name']}.", f"Overall size: {b['overall']}", f"Main body: {b['body']}", "Features:"]
    lines += [f"{i}. {f}" for i, f in enumerate(b["features"], 1)]
    if str(b.get("edges") or "").strip():
        lines.append(f"Edges: {b['edges']}")
    return "\n".join(lines)


def numbers(text: str) -> list[float]:
    """The dimensions a description states, without counts such as ‘4 holes’ or thread names such as M6."""
    out = []
    t = re.sub(r"\b[Mm]\d+(?:\.\d+)?\b", " ", text or "")
    t = re.sub(rf"\b({NUMBER})\s*(?:×|x|X|\*|by)\s*(?=\d)", r"\1 mm ", t)
    t = re.sub(rf"\b{NUMBER}\s*(?:°|deg\w*|%|off\b|pcs\b|times\b)", " ", t)
    for m in re.finditer(rf"(?<![\w.])({NUMBER})\s*(mm|millimet\w+|cm|m\b)?", t):
        v = float(m.group(1))
        unit = (m.group(2) or "").lower()
        after = t[m.end():m.end() + 24].lower()
        if not unit and re.match(r"\s*(?:\w+\s+){0,2}(?:holes?|slots?|ribs?|fins?|legs?|bosses|feet|teeth|sides?|bolts?|screws?|ports?)\b", after):
            continue
        v *= 10 if unit == "cm" else 1000 if unit == "m" else 1
        if v > 0 and v not in out:
            out.append(v)
    return out


def lost_numbers(request: str, text: str) -> list[float]:
    """Dimensions of the request that a rewritten description no longer has."""
    have = {float(n) for n in re.findall(NUMBER, text)} | set(numbers(text))
    return [x for x in numbers(request) if not any(abs(x - y) < 0.01 for y in have)]


def _close(a: float, b: float, tol: float = 0.35) -> bool:
    return abs(a - b) <= max(tol, 0.012 * max(abs(a), abs(b)))


def _match_sizes(want: list[float], have: list[float]) -> list[float]:
    """Stated sides that the part does not have, whichever way round it was drawn."""
    left, missing = list(have), []
    for w in sorted((x for x in want if x > 0), reverse=True):
        hit = next((h for h in left if _close(w, h)), None)
        if hit is None:
            missing.append(w)
        else:
            left.remove(hit)
    return missing


def compare(spec: dict | None, built: dict, description: str, program: str) -> tuple[list[str], float]:
    """(what does not match, 0–1 how well the part matches). ``built`` is cad_check's result."""
    issues: list[str] = []
    points, got = 0.0, 0.0
    size = built.get("size_mm") or [0, 0, 0]
    if spec:
        want = [float(x or 0) for x in spec.get("overall_mm") or []]
        stated = [x for x in want if x > 0]
        if stated:
            missing = _match_sizes(want, size)
            points += 3
            got += 3 * (1 - len(missing) / len(stated))
            if missing:
                issues.append("Overall size: the description gives "
                              + " × ".join(f"{x:g}" if x else "?" for x in want)
                              + f" mm, but the part measures {size[0]:g} × {size[1]:g} × {size[2]:g} mm.")
        holes = built.get("holes") or []
        for h in spec.get("holes") or []:
            d, n = float(h.get("diameter_mm") or 0), int(h.get("count") or 0)
            if d <= 0 or n <= 0 or d > 2 * max(size):
                continue
            points += 2
            same = [x for x in holes if _close(x["diameter"], d, 0.12)]
            count = sum(x["count"] for x in same)
            if n in (count, sum(x.get("segments", x["count"]) for x in same)):   # a hole through both ears of a fork
                got += 1.5
                if h.get("through") and any(not x["through"] for x in same):
                    issues.append(f"The {d:g} mm hole(s) must go right through the part.")
                else:
                    got += 0.5
            elif count == 0:
                hint = ""
                if any(_close(x["diameter"], 2 * d, 0.12) for x in holes):
                    hint = f" There are {2 * d:g} mm holes instead: `.hole()` takes the diameter, not the radius."
                elif any(_close(x["diameter"], d / 2, 0.12) for x in holes):
                    hint = f" There are {d / 2:g} mm holes instead: `.circle()` takes the radius (diameter / 2)."
                issues.append(f"{n} hole(s) of {d:g} mm diameter are described; the part has none.{hint}")
            else:
                got += 0.5
                issues.append(f"{n} hole(s) of {d:g} mm diameter are described; the part has {count}.")
        for d in spec.get("round_outsides_mm") or []:
            d = float(d or 0)
            if d <= 0:
                continue
            points += 1
            if any(_close(x["diameter"], d, 0.15) for x in built.get("cylinders") or []):
                got += 1
            else:
                issues.append(f"A round outside of {d:g} mm diameter is described, but no such surface exists.")
        if spec.get("hollow"):
            points += 1
            solid = size[0] * size[1] * size[2]
            if solid and built.get("volume_mm3", 0) < 0.85 * solid:
                got += 1
            else:
                issues.append("The part should be hollow, but it is solid.")
    # every dimension in the user's words should at least appear in the program or on the part
    stated = numbers(description)
    if stated:
        code_numbers = {float(x) for x in re.findall(NUMBER, program or "")}
        seen = code_numbers | {round(2 * x, 4) for x in code_numbers} | {round(x / 2, 4) for x in code_numbers} | set(size)
        lost = [x for x in stated if not any(_close(x, y, 0.01) for y in seen)]
        points += 2
        got += 2 * (1 - len(lost) / len(stated))
        if lost:
            issues.append("These dimensions from the description are not used: " + ", ".join(f"{x:g} mm" for x in lost[:6]) + ".")
    if built.get("solids", 1) > 1:
        points += 1
        issues.append(f"The result is {built['solids']} separate solids; it must be one connected part "
                      "(make the bodies overlap, then union them).")
    return issues, round(got / points, 3) if points else 1.0


# ----------------------------------------------------------------------------- reference pictures (2.7.1)
REF_SCHEMA = {
    "type": "object",
    "properties": {
        "part": {"type": "string"},
        "features": {"type": "array", "maxItems": 10, "items": {"type": "string"}},
        "dimensions": {"type": "array", "maxItems": 12, "items": {"type": "string"}},
    },
    "required": ["part", "features", "dimensions"],
}
REF_SYSTEM = ("You look at photos, sketches or technical drawings of one mechanical part for a CAD engineer. Describe only "
              "the part: part = its overall shape and proportions in one sentence; features = each hole, slot, boss, rib, "
              "pocket, thread, chamfer or rounded edge with where it is; dimensions = only numbers that are written in the "
              "pictures, each with what it measures. Do not guess sizes that are not written. No colours, no background.")


def read_references(llm, pictures: list, request: str) -> str:
    """What the user's photos or drawings show, as text for the request ("" when nothing usable came back)."""
    ask = (f"The part is described as:\n{request}\n\nDescribe the part in the {len(pictures)} picture(s) as instructed. "
           "Where a picture and the description disagree, say what the picture shows.")
    data = llm.look([str(x) for x in pictures], ask, schema=REF_SCHEMA, system=REF_SYSTEM, max_tokens=700)
    if not data or not str(data.get("part") or "").strip():
        return ""
    out = "What the reference pictures show: " + str(data["part"]).strip().rstrip(".") + "."
    if data.get("features"):
        out += "\nFeatures in the pictures: " + "; ".join(str(f).strip() for f in data["features"] if str(f).strip()) + "."
    if data.get("dimensions"):
        out += "\nDimensions written in the pictures: " + "; ".join(str(f).strip() for f in data["dimensions"] if str(f).strip()) + "."
    return out + "\nWhere the description gives a value, the description wins."
