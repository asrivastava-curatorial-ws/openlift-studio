"""Text → CAD: a local language model (llama.cpp) writes a CadQuery program for the described part.

Every program is built in the CAD environment. An error goes back to the model for a fix. A part that
builds is measured and compared with the description (overall size, holes, round outsides, every stated
dimension) and, when the model can see, looked at from four sides; what does not match goes back too. The
part that matches best is kept, whichever attempt made it.

Environment: llm. Builds with the cad environment (spec["pythons"]["cad"] + adapters/cad_check.py).
Outputs: code_path, step_path, stl_path
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from pathlib import Path

import _cadspec
import _ol
from _llm import LocalLLM

SYSTEM = """You are an expert mechanical CAD engineer. You write CadQuery 2 Python programs that build exactly the part the user describes.

Rules:
- Units are millimetres. Use every dimension the user gives. When one is missing, choose a sensible value.
- Start with `import cadquery as cq` (and `import math` if needed). Import nothing else. Do not read or write files and do not export: OpenLift exports the result.
- Put every dimension in a named variable at the top, so the part is easy to edit.
- Assign the finished part, a single cq.Workplane holding one solid (union separate bodies), to a variable named `result`.
- Use only these cq.Workplane methods, with only these arguments (names exactly as written):
  workplane(offset=0.0); faces(selector); edges(selector); vertices(selector)
  box(length, width, height, centered=True); cylinder(height, radius, centered=True); sphere(radius)
  rect(xLen, yLen, centered=True, forConstruction=False); circle(radius); polygon(nSides, diameter); slot2D(length, diameter, angle=0)
  moveTo(x, y); lineTo(x, y); threePointArc(point1, point2); polyline(listOfXYTuple); close(); center(x, y)
  extrude(until, both=False); revolve(angleDegrees=360.0, axisStart=None, axisEnd=None); loft(); sweep(path)
  hole(diameter, depth=None); cboreHole(diameter, cboreDiameter, cboreDepth, depth=None); cskHole(diameter, cskDiameter, cskAngle, depth=None); cutThruAll(); cutBlind(until)
  pushPoints(pntList); rarray(xSpacing, ySpacing, xCount, yCount); polarArray(radius, startAngle, angle, count)
  fillet(radius); chamfer(length); shell(thickness)
  union(toUnion); cut(toCut); intersect(toIntersect); translate(vec); rotate(axisStartPoint, axisEndPoint, angleDegrees); mirror(mirrorPlane="XY")
- Prefer simple solids at explicit coordinates, combined with union() and cut(), over long chains of face selections: it is easier to get right. Let bodies that join overlap by a little, and let cutting tools reach past the surface they cut.
- circle(radius) takes the radius; hole(diameter) and cboreHole() take the diameter.
- Build the base body first, then add material, then cut holes and pockets, then fillet or chamfer last. Keep fillet radii and chamfers smaller than the walls they touch.
- `.fillet(r)` and `.chamfer(d)` change only the edges selected just before them: always select edges first, e.g. `.edges("|Z").chamfer(d)` for the vertical corner edges of a block, `.edges(">Z").fillet(r)` for its top edges, `.edges("%CIRCLE").chamfer(d)` for round edges. Never call them right after `.workplane()`, `.rect()` or `.pushPoints()`.
- Keep the part centred on the origin in X and Y, standing on the XY plane (Z up).
- Reply with one ```python code block and nothing else."""

EXAMPLES = [
    ("A flanged bushing: flange 40 mm diameter and 5 mm thick, body 20 mm diameter and 25 mm long above the "
     "flange, with a 10 mm through bore.",
     """import cadquery as cq

flange_d = 40.0
flange_t = 5.0
body_d = 20.0
body_len = 25.0
bore_d = 10.0

result = (
    cq.Workplane("XY")
    .circle(flange_d / 2).extrude(flange_t)
    .faces(">Z").workplane()
    .circle(body_d / 2).extrude(body_len)
    .faces(">Z").workplane()
    .hole(bore_d)
)"""),
    ("A rectangular base plate 100 × 60 × 8 mm with 5 mm rounded vertical corners and four 5 mm through holes "
     "8 mm in from each corner.",
     """import cadquery as cq

length = 100.0
width = 60.0
thickness = 8.0
corner_r = 5.0
hole_d = 5.0
inset = 8.0

result = (
    cq.Workplane("XY")
    .box(length, width, thickness)
    .edges("|Z").fillet(corner_r)
    .faces(">Z").workplane()
    .rect(length - 2 * inset, width - 2 * inset, forConstruction=True)
    .vertices()
    .hole(hole_d)
    .translate((0, 0, thickness / 2))
)"""),
    ("A round cover plate, 80 mm diameter and 4 mm thick, with a 30 mm centre hole and six 5 mm bolt holes "
     "on a 66 mm pitch circle. Break every circular edge with a 0.5 mm chamfer.",
     """import cadquery as cq

plate_d = 80.0
plate_t = 4.0
centre_d = 30.0
bolt_d = 5.0
pitch_d = 66.0
bolt_count = 6
edge_chamfer = 0.5

result = (
    cq.Workplane("XY")
    .circle(plate_d / 2).extrude(plate_t)
    .faces(">Z").workplane()
    .hole(centre_d)
    .faces(">Z").workplane()
    .polarArray(pitch_d / 2, 0, 360, bolt_count)
    .hole(bolt_d)
    .edges("%CIRCLE").chamfer(edge_chamfer)
)"""),
    ("An L-shaped mounting bracket 60 mm wide and 5 mm thick: a 50 mm horizontal leg and a 40 mm vertical leg, "
     "each with two 6 mm holes.",
     """import cadquery as cq

width = 60.0
base_len = 50.0
upright_h = 40.0
t = 5.0
hole_d = 6.0
hole_spacing = width / 2

base = cq.Workplane("XY").box(base_len, width, t, centered=(False, True, False))
upright = cq.Workplane("XY").box(t, width, upright_h, centered=(False, True, False))
base_holes = (
    cq.Workplane("XY")
    .pushPoints([(base_len * 0.6, -hole_spacing / 2), (base_len * 0.6, hole_spacing / 2)])
    .circle(hole_d / 2).extrude(t)
)
upright_holes = (
    cq.Workplane("YZ")
    .pushPoints([(-hole_spacing / 2, upright_h * 0.6), (hole_spacing / 2, upright_h * 0.6)])
    .circle(hole_d / 2).extrude(t)
)
result = (
    base.union(upright).cut(base_holes).cut(upright_holes)
    .translate((-base_len / 2, 0, 0))
)"""),
    ("An open-top electronics enclosure, outside 90 x 60 x 30 mm with 2.5 mm walls and floor, 4 mm rounded vertical "
     "corners, four corner posts 7 mm in diameter with 2.5 mm pilot holes 12 mm deep for the lid screws, and a "
     "12 mm cable hole in the middle of one short side.",
     """import cadquery as cq

length = 90.0
width = 60.0
height = 30.0
wall = 2.5
corner_r = 4.0
post_d = 7.0
pilot_d = 2.5
pilot_depth = 12.0
cable_d = 12.0

outer = cq.Workplane("XY").box(length, width, height, centered=(True, True, False)).edges("|Z").fillet(corner_r)
inner = (
    cq.Workplane("XY").workplane(offset=wall)
    .box(length - 2 * wall, width - 2 * wall, height, centered=(True, True, False))
    .edges("|Z").fillet(corner_r - wall)
)
px = length / 2 - wall - post_d / 2 + 1.0  # overlap the walls
py = width / 2 - wall - post_d / 2 + 1.0
corners = [(px, py), (px, -py), (-px, py), (-px, -py)]
posts = cq.Workplane("XY").pushPoints(corners).circle(post_d / 2).extrude(height)
pilots = cq.Workplane("XY").workplane(offset=height - pilot_depth).pushPoints(corners).circle(pilot_d / 2).extrude(pilot_depth + 1)
cable = cq.Workplane("YZ").workplane(offset=length / 2 - 2 * wall).center(0, height / 2).circle(cable_d / 2).extrude(4 * wall)

result = outer.cut(inner).union(posts).cut(pilots).cut(cable)"""),
    ("A stepped shaft 100 mm long: 25 mm diameter for the first 60 mm, then 18 mm diameter for 40 mm, with a 6 mm "
     "wide, 3 mm deep, 30 mm long keyway in the middle of the thick part and 1 mm chamfers on both ends.",
     """import cadquery as cq

d1 = 25.0
len1 = 60.0
d2 = 18.0
len2 = 40.0
key_w = 6.0
key_depth = 3.0
key_len = 30.0
chamfer = 1.0

thick = cq.Workplane("XY").circle(d1 / 2).extrude(len1).faces("<Z").chamfer(chamfer)
thin = cq.Workplane("XY").workplane(offset=len1).circle(d2 / 2).extrude(len2).faces(">Z").chamfer(chamfer)
keyway = (
    cq.Workplane("XY")
    .box(key_depth + 5, key_w, key_len, centered=(False, True, True))
    .translate((d1 / 2 - key_depth, 0, len1 / 2))
)

result = thick.union(thin).cut(keyway)"""),
    ("A V-belt pulley, 80 mm outside diameter and 24 mm wide, with a groove 10 mm deep, 14 mm wide at the rim and "
     "6 mm at the bottom, a 30 mm hub sticking out 10 mm on one side and a 12 mm bore.",
     """import cadquery as cq

outer_d = 80.0
width = 24.0
groove_depth = 10.0
groove_top = 14.0
groove_bottom = 6.0
hub_d = 30.0
hub_len = 10.0
bore_d = 12.0

r = outer_d / 2
profile = [
    (0, 0), (r, 0), (r, (width - groove_top) / 2),
    (r - groove_depth, (width - groove_bottom) / 2), (r - groove_depth, (width + groove_bottom) / 2),
    (r, (width + groove_top) / 2), (r, width), (hub_d / 2, width), (hub_d / 2, width + hub_len), (0, width + hub_len),
]
body = cq.Workplane("XZ").polyline(profile).close().revolve(360, (0, 0, 0), (0, 1, 0))
bore = cq.Workplane("XY").workplane(offset=-1).circle(bore_d / 2).extrude(width + hub_len + 2)

result = body.cut(bore)"""),
    ("A shelf bracket: 80 x 40 mm base and 60 mm tall back plate, both 5 mm thick, joined by a 5 mm triangular rib in "
     "the middle, two 5.5 mm screw holes in the back plate 40 mm apart and one in the base.",
     """import cadquery as cq

depth = 80.0
width = 40.0
height = 60.0
t = 5.0
rib_t = 5.0
hole_d = 5.5
hole_spacing = 40.0

base = cq.Workplane("XY").box(depth, width, t, centered=(False, True, False))
back = cq.Workplane("XY").box(t, width, height, centered=(False, True, False))
rib = (
    cq.Workplane("XZ").workplane(offset=-rib_t / 2)
    .polyline([(t - 1, t - 1), (depth - 10, t - 1), (t - 1, height - 10)]).close()
    .extrude(rib_t)
)
z_mid = t + (height - t) / 2
back_holes = (
    cq.Workplane("YZ").workplane(offset=-1)
    .pushPoints([(width / 2 - 8, z_mid - hole_spacing / 2), (width / 2 - 8, z_mid + hole_spacing / 2)])
    .circle(hole_d / 2).extrude(t + 2)
)
base_hole = cq.Workplane("XY").workplane(offset=-1).center(depth * 0.6, -width / 2 + 9).circle(hole_d / 2).extrude(t + 2)

result = base.union(back).union(rib).cut(back_holes).cut(base_hole).translate((-depth / 2, 0, 0))"""),
]

CODE_RE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.S)


def extract_code(text: str) -> str:
    blocks = [b.strip() for b in CODE_RE.findall(text or "")]
    if blocks:
        return max(blocks, key=len)
    if "cadquery" in (text or "") or "cq." in (text or ""):
        return text.strip().strip("`")
    return ""


def request_text(description: str) -> str:
    return (f"{description.strip()}\n\nWrite the CadQuery program for this part. Dimensions are in millimetres; "
            "assign the finished part to `result`.")


# What to tell the model about CadQuery errors that small models repeat (2.2.1 smoke test: four attempts
# in a row at "Chamfer requires that edges be selected").
HINTS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"(Chamfer|Fillet) requires that edges be selected", re.I),
     "`.{0}()` changes only the edges selected just before it. Select them first, straight after the solid is "
     "made: `.edges(\"|Z\").{0}(…)` for the vertical corner edges, `.edges(\">Z\").{0}(…)` for the top edges, "
     "`.edges(\"%CIRCLE\").{0}(…)` for round edges. Do not call it after `.workplane()`, `.rect()` or "
     "`.pushPoints()`."),
    (re.compile(r"BRep_API: command not done|StdFail_NotDone|BRepFillet|BRepOffset|not valid", re.I),
     "OpenCascade could not build a fillet, chamfer, shell or cut. Make fillets and chamfers smaller than the "
     "thinnest wall or shortest edge they touch, select fewer edges, and add them before cutting holes."),
    (re.compile(r"No pending wires|Cannot (?:extrude|revolve)", re.I),
     "There is no closed 2D sketch to extrude or revolve: draw it on a workplane first, e.g. `.rect(w, h)` or "
     "`.circle(r)`, then `.extrude(depth)`."),
    (re.compile(r"Cannot find a solid", re.I),
     "There is no solid yet: start with `.box()`, `.cylinder()` or a sketch plus `.extrude()` before adding "
     "holes, fillets or cuts."),
    (re.compile(r"multiple objects selected|must be planar|more than one", re.I),
     "`.workplane()` needs exactly one planar face selected first, e.g. `.faces(\">Z\")`."),
    (re.compile(r"unexpected keyword argument '(\w+)'"),
     "`{0}=` is not an argument of that method: pass only the arguments it takes (listed after the error). "
     "`centered=` exists for `.box()`, `.rect()`, `.cylinder()` and `.sphere()`; `.workplane()` only takes `offset=`."),
    (re.compile(r"has no attribute '(\w+)'"),
     "`{0}` is not available here; use only the CadQuery operations listed in the rules."),
]


def hint_for(error: str) -> str:
    for rx, text in HINTS:
        m = rx.search(error or "")
        if m:
            arg = m.group(1) if rx.groups else ""
            return text.format(arg.lower() if arg.lower() in ("chamfer", "fillet") else arg)
    return ""


def repair_text(res: dict, code: str) -> str:
    where = ""
    if res.get("line"):
        lines = code.splitlines()
        n = int(res["line"])
        if 1 <= n <= len(lines):
            where = f" at line {n}:\n    {lines[n - 1].strip()}"
    hint = hint_for(res.get("error", ""))
    return (f"Building that program failed{where}\n{res.get('error', 'unknown error')}\n\n"
            + (f"Hint: {hint}\n\n" if hint else "") +
            "Fix the problem and reply with the complete corrected program in one ```python block. "
            "Keep the same dimensions and features.")


def check(cad_python: str, checker: Path, program: Path, out_dir: Path, timeout: float,
          lenient: bool = False) -> dict:
    try:
        r = subprocess.run([cad_python, "-I", str(checker), str(program), str(out_dir), str(timeout)]
                           + (["--lenient"] if lenient else []), capture_output=True, text=True, timeout=timeout + 60)
    except subprocess.TimeoutExpired:
        return {"ok": False, "stage": "timeout", "line": None, "error": "The CAD build did not finish in time."}
    for line in reversed(r.stdout.strip().splitlines()):
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                break
    return {"ok": False, "stage": "run", "line": None,
            "error": (r.stderr.strip().splitlines() or ["the CAD checker failed"])[-1][:500]}


def rescue(cad_python: str, checker: Path, work: Path, history: list[dict], timeout: float):
    """Last resort: build the latest programs that ran again (up to four, newest first), leaving out the
    fillets and chamfers OpenCascade cannot make and arguments CadQuery does not have.
    Returns (result, code) or None."""
    tried = 0
    for h in reversed(history):
        if h.get("stage") not in ("run", "shape") or tried >= 4:
            continue
        tried += 1
        program = work / h["program"]
        res = check(cad_python, checker, program, work / f"build_{h['attempt']}_without_edges", timeout, lenient=True)
        if res.get("ok") and res.get("skipped"):
            return res, program.read_text(encoding="utf-8")
    return None


def left_out(skipped: list[dict]) -> str:
    """'1 chamfer, the centered= argument of workplane()' for the warning and the metric."""
    parts = []
    for op in ("fillet", "chamfer"):
        n = sum(1 for s_ in skipped if s_["op"] == op and not s_.get("arg"))
        if n:
            parts.append(f"{n} {op}{'s' if n > 1 else ''}")
    args = [s_ for s_ in skipped if s_.get("arg")]
    parts += [f"the {s_['arg']}= argument of {s_['op']}()" for s_ in args[:3]]
    if len(args) > 3:
        parts.append(f"{len(args) - 3} more argument(s)")
    return ", ".join(parts)


def mismatch_text(issues: list[str]) -> str:
    return ("That program builds, but the part does not match the description:\n- " + "\n- ".join(issues) +
            "\n\nCorrect exactly these points, keep everything that is already right, and reply with the complete "
            "program in one ```python block.")


LOOK_SCHEMA = {
    "type": "object",
    "properties": {"what_it_shows": {"type": "string", "maxLength": 240}, "matches": {"type": "boolean"},
                   "wrong_or_missing": {"type": "array", "maxItems": 4, "items": {"type": "string", "maxLength": 180}}},
    "required": ["what_it_shows", "matches", "wrong_or_missing"],
}


def look_at_part(llm, description: str, built: dict, references: list | None = None) -> list[str]:
    """What the model sees wrong in four views of the part ([] when it matches or cannot be judged). With the user's
    reference pictures beside them, the part is compared with those too."""
    if not (llm.sees and built.get("views")):
        return []
    refs = [str(x) for x in references or []]
    size = " × ".join(f"{x:g}" for x in built["size_mm"])
    question = (f"The {'first ' if refs else ''}picture shows one CAD part from four sides (isometric, top, front, right side). "
                f"It measures {size} mm.\nIt should be:\n{description}\n\n"
                + (f"The other {len(refs)} picture(s) are the photos or drawings the part is made from: it should look like "
                   "the part in them, apart from colour and material.\n\n" if refs else "")
                + "Compare shape and features only. Is a described feature missing, in the wrong place or plainly the wrong "
                "shape? Ignore exact sizes, colours, and anything the description does not mention. Only report what you "
                "can clearly see.")
    try:
        seen = llm.look([built["views"], *refs], question, schema=LOOK_SCHEMA,
                        system="You are a careful CAD reviewer. You report only clear errors.")
    except Exception as e:  # noqa: BLE001 - an extra check, never a reason to fail
        _ol.log(f"(could not look at the part: {type(e).__name__}: {e})")
        return []
    if not seen:
        return []
    _ol.log(f"looked at the part: {seen.get('what_it_shows')} → {'matches' if seen.get('matches') else 'differs'}")
    return [] if seen.get("matches") else [str(x) for x in seen.get("wrong_or_missing") or [] if str(x).strip()][:3]


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    description = str(p.get("prompt") or "").strip()
    enhanced = spec.outputs.get("enhanced") or {}
    request = str(enhanced.get("request") or description)       # the user's own words: their numbers must be there
    if len(description) < 8:
        _ol.fail("Describe the part first (its shape, main dimensions in mm and features such as holes).")
    cad_python = (spec.get("pythons") or {}).get("cad")
    if not cad_python or not Path(cad_python).exists():
        _ol.fail("Text → CAD builds the part with the CAD tools: install “CAD export (OpenCascade)” in Engines.")
    checker = Path(__file__).resolve().parent / "cad_check.py"
    attempts = max(1, min(8, int(p.get("attempts", 4))))
    temperature = float(p.get("temperature", 0.2))
    timeout = float(p.get("build_timeout", 90))
    verify = bool(p.get("verify", True))
    work = spec.step_dir
    references = spec.input_list("references")[:4]
    llm = LocalLLM(spec, wanted=str(p.get("model") or "auto"), vision=verify or bool(references),
                   context=int(p.get("context", 12288)), seed=int(p.get("seed", 42)))
    if references and not llm.sees:
        _ol.warn(f"{llm.name} cannot see pictures, so your {len(references)} reference picture(s) were not used. "
                 "Gemma 4 and Qwen3.6 can: download one in Engines → Local language model.")
        references = []
    elif references and not enhanced.get("pictures_read"):
        _ol.progress(0.02, f"Looking at your {len(references)} picture(s)")
        seen = _cadspec.read_references(llm, references, description)
        if seen:
            _ol.log(seen)
            description = f"{description}\n\n{seen}"
    think = bool(p.get("think", True)) and llm.thinks and llm.fast      # partly on the CPU it would take an hour
    minutes = max(0.0, float(p.get("max_minutes", 8)))                    # after that, a part that builds is good enough
    begun = time.time()

    wanted = None
    if verify:
        _ol.progress(0.04, "Reading the dimensions")
        ask = [{"role": "system", "content": _cadspec.SPEC_SYSTEM}]
        for q, a in _cadspec.SPEC_EXAMPLES:
            ask += [{"role": "user", "content": q}, {"role": "assistant", "content": json.dumps(a)}]
        wanted = llm.chat_json(ask + [{"role": "user", "content": description}], _cadspec.SPEC_SCHEMA,
                               temperature=0.0, max_tokens=400)
        _ol.log(f"expected: {json.dumps(wanted)}")

    messages = [{"role": "system", "content": SYSTEM}]
    for q, a in EXAMPLES:
        messages += [{"role": "user", "content": request_text(q)},
                     {"role": "assistant", "content": f"```python\n{a}\n```"}]
    messages.append({"role": "user", "content": request_text(description)})
    base_len = len(messages)

    history: list[dict] = []
    best: dict | None = None            # {"result", "code", "issues", "score", "attempt"}
    result: dict = {}
    looks = 0
    span = 0.88 / attempts
    for attempt in range(1, attempts + 1):
        start = 0.06 + span * (attempt - 1)
        what = f"Writing the program (attempt {attempt}/{attempts})"
        _ol.progress(start, what)
        t1 = time.time()

        def on_tokens(n, thinking, start=start, what=what, t1=t1):
            _ol.progress(start + span * (0.35 * min(1, n / 3000) if thinking else 0.35 + 0.3 * min(1, n / 900)),
                         f"{'Working out the geometry' if thinking else what} ({n} tokens, {time.time() - t1:.0f} s)")

        text = llm.chat(messages, temperature=min(0.9, temperature + 0.1 * (attempt - 1)),
                        max_tokens=int(p.get("max_tokens", 2400)), think=think, think_budget=3500,
                        seed=llm.seed + attempt, on_tokens=on_tokens)
        code = extract_code(text)
        program = work / f"attempt_{attempt}.py"
        program.write_text(code or text, encoding="utf-8")
        _ol.log(f"attempt {attempt}: {getattr(llm, 'tokens', 0)} tokens in {time.time() - t1:.1f}s")
        issues: list[str] = []
        score = 0.0
        if not code:
            result = {"ok": False, "stage": "format", "line": None,
                      "error": "The reply contained no Python code block."}
        else:
            _ol.progress(start + span * 0.7, f"Building and checking the part (attempt {attempt}/{attempts})")
            result = check(cad_python, checker, program, work / f"build_{attempt}", timeout)
        if result.get("ok"):
            if verify:
                issues, score = _cadspec.compare(wanted, result, request, code)
                if not issues and looks < 2:
                    _ol.progress(start + span * 0.85, "Looking at the part from four sides")
                    issues = look_at_part(llm, description, result, references)
                    looks += 1
                    score -= 0.08 * len(issues)
            else:
                score = 1.0
            _ol.log(f"attempt {attempt}: valid solid, {result['size_mm']} mm, {result['solids']} solid(s), match {score:.0%}"
                    + ("".join(f"\n  - {i}" for i in issues)))
            if best is None or score > best["score"]:
                best = {"result": result, "code": code, "issues": issues, "score": score, "attempt": attempt}
        else:
            _ol.log(f"attempt {attempt} failed ({result.get('stage')}): {result.get('error')}")
        history.append({"attempt": attempt, "ok": result.get("ok", False), "stage": result.get("stage"),
                        "error": result.get("error"), "line": result.get("line"), "program": program.name,
                        "match": round(score, 3) if result.get("ok") else None, "differs": issues})
        if result.get("ok") and not issues:
            break
        if time.time() - begun > 60 * minutes and (best or attempt >= 2):
            _ol.log(f"stopped after {attempt} attempt(s) and {(time.time() - begun) / 60:.0f} minutes")
            break
        # keep the context short: the request, the latest program and what is wrong with it
        del messages[base_len:]
        messages += [{"role": "assistant", "content": f"```python\n{code}\n```" if code else text[:4000]},
                     {"role": "user", "content": mismatch_text(issues) if result.get("ok") else repair_text(result, code)}]

    skipped: list[dict] = []
    if best:
        result, code = best["result"], best["code"]
    else:
        _ol.progress(0.95, "Building the last programs without what failed (fillets, chamfers, unknown arguments)")
        found = rescue(cad_python, checker, work, history, timeout)
        if found:
            result, code = found
            skipped = result["skipped"]
            history.append({"attempt": "lenient", "ok": True, "stage": None, "error": None, "line": None,
                            "skipped": skipped})
            _ol.warn(f"The part was built without {left_out(skipped)}, which the model could not get right "
                     f"({skipped[0]['error']}). Check the part; part.py lists what was left out, to add in FreeCAD "
                     "or CQ-editor. A larger model (Qwen3.6 35B) makes fewer of these mistakes.")
            if verify:
                issues, score = _cadspec.compare(wanted, result, request, code)
                best = {"result": result, "code": code, "issues": issues, "score": score, "attempt": "lenient"}
    (work / "attempts.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
    _ol.artifact("file", work / "attempts.json", "Attempts and errors")
    if not result.get("ok"):
        _ol.fail(f"The model could not write a working program in {len(history)} attempt(s). Last problem: "
                 f"{result.get('error')}. Try ‘Improve my description first’, describe the part step by step (base "
                 "shape first, then each feature with its position and size), choose a larger model such as "
                 "Qwen3.6 35B, or allow more attempts.")
    if best and best["issues"]:
        _ol.warn("Check the part, it may differ from the description: " + " ".join(best["issues"][:3]))

    od = spec.out_dir("cad")
    part = od / "part.py"
    header = ("# Generated by OpenLift Studio Text → CAD with " + llm.name + " (local).\n"
              "# Edit the dimensions below and re-run in CQ-editor or FreeCAD (CadQuery workbench).\n"
              "# Request: " + " ".join(request.split())[:400] + "\n\n")
    note = ""
    if skipped:  # line numbers in part.py: the program's own plus the header above it
        shift = header.count("\n")
        note = ("\n# OpenLift: left out of part.step and part.stl because they could not be built:\n"
                + "".join(f"#   line {s_['line'] + shift if s_.get('line') else '?'}: "
                          + (f"{s_['op']}({s_['arg']}=…), argument dropped" if s_.get("arg") else s_["op"])
                          + f" ({s_['error']})\n" for s_ in skipped))
    part.write_text(header + code.rstrip() + "\n\nif \"show_object\" in globals():\n    show_object(result)\n"
                    + note, encoding="utf-8")
    step, stl = od / "part.step", od / "part.stl"
    shutil.copyfile(result["step"], step)
    shutil.copyfile(result["stl"], stl)
    x, y, z = result["size_mm"]
    _ol.metric("attempts", len(history))
    _ol.metric("size_mm", f"{x:g} × {y:g} × {z:g}")
    _ol.metric("volume_cm3", round(result["volume_mm3"] / 1000, 2))
    _ol.metric("solids", result["solids"])
    if best and verify:
        _ol.metric("match", f"{best['score']:.0%}")
    if result.get("holes"):
        _ol.metric("holes", ", ".join(f"{h['count']} × Ø{h['diameter']:g}" for h in result["holes"][:6]))
    if skipped:
        _ol.metric("left_out", left_out(skipped))
    _ol.artifact("cad", step, "STEP (solid, mm)")
    if result.get("views"):
        shutil.copyfile(result["views"], od / "views.png")
        _ol.artifact("image", od / "views.png", "Four views")
    _ol.artifact("code", part, "Editable CadQuery program")
    _ol.artifact("mesh", stl, "STL", up="+Z")
    _ol.output("code_path", str(part))
    _ol.output("step_path", str(step))
    _ol.output("stl_path", str(stl))
    _ol.progress(1.0, f"Part ready: {x:g} × {y:g} × {z:g} mm, {len(history)} attempt(s)")


if __name__ == "__main__":
    main()
