"""Text → CAD: a local coding model (llama.cpp) writes a CadQuery program for the described part.
OpenLift checks and builds each program in the CAD environment and sends any error back to the model
for a fix, up to the chosen number of attempts.

Environment: llm. Builds with the cad environment (spec["pythons"]["cad"] + adapters/cad_check.py).
Outputs: code_path, step_path, stl_path
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import _ol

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
- Build the base body first, then add features. Keep fillet radii and chamfers smaller than the walls they touch.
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
]

CODE_RE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.S)


def extract_code(text: str) -> str:
    blocks = [b.strip() for b in CODE_RE.findall(text or "")]
    if blocks:
        return max(blocks, key=len)
    if "cadquery" in (text or "") or "cq." in (text or ""):
        return text.strip().strip("`")
    return ""


def find_gguf(model_dir: str | Path) -> Path:
    files = sorted(Path(model_dir).rglob("*.gguf"))
    if not files:
        _ol.fail(f"No .gguf file in {model_dir}. Download the model again in Engines.")
    whole = [f for f in files if not re.search(r"-\d{5}-of-\d{5}\.gguf$", f.name)]
    return whole[0] if whole else next((f for f in files if "-00001-of-" in f.name), files[0])


def free_vram_gb() -> float | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    idx = (os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0]
    try:
        out = subprocess.run([exe, "-i", idx, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return float(out.strip().splitlines()[0]) / 1024
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def gpu_layers(model_file: Path, layers: int, gpu_ok: bool) -> int:
    """All layers on the GPU when the model fits in free memory (plus room for the context), a share
    of them when it partly fits, none on CPU-only builds or PCs."""
    if not gpu_ok:
        return 0
    free = free_vram_gb()
    size = model_file.stat().st_size / 1024**3
    if free is None:
        return -1
    if free >= size + 1.5:
        return -1
    share = max(0.0, (free - 1.5) / size)
    return int(layers * share)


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


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    description = str(p.get("prompt") or "").strip()
    if len(description) < 8:
        _ol.fail("Describe the part first (its shape, main dimensions in mm and features such as holes).")
    model_id = str(p.get("model") or "qwen25-coder-7b")
    model_dir = spec["models"].get(model_id)
    if not model_dir:
        _ol.fail(f"The model {model_id} is not downloaded. Open Engines → Local language model.")
    cad_python = (spec.get("pythons") or {}).get("cad")
    if not cad_python or not Path(cad_python).exists():
        _ol.fail("Text → CAD builds the part with the CAD tools: install “CAD export (OpenCascade)” in Engines.")
    checker = Path(__file__).resolve().parent / "cad_check.py"
    attempts = max(1, min(8, int(p.get("attempts", 4))))
    temperature = float(p.get("temperature", 0.2))
    seed = int(p.get("seed", 42))
    timeout = float(p.get("build_timeout", 90))
    work = spec.step_dir

    import llama_cpp
    from llama_cpp import Llama

    gguf = find_gguf(model_dir)
    gpu_ok = bool(llama_cpp.llama_supports_gpu_offload())
    n_layers = gpu_layers(gguf, int(p.get("model_layers", 48)), gpu_ok)
    where = "CPU" if n_layers == 0 else ("GPU" if n_layers < 0 else f"GPU ({n_layers} layers) + CPU")
    _ol.progress(0.02, f"Loading {gguf.name} on the {where}")
    t0 = time.time()
    llm = Llama(model_path=str(gguf), n_ctx=int(p.get("context", 8192)), n_gpu_layers=n_layers, seed=seed,
                verbose=False)
    _ol.log(f"model loaded in {time.time() - t0:.1f}s ({where}; llama.cpp {llama_cpp.__version__})")

    messages = [{"role": "system", "content": SYSTEM}]
    for q, a in EXAMPLES:
        messages += [{"role": "user", "content": request_text(q)},
                     {"role": "assistant", "content": f"```python\n{a}\n```"}]
    messages.append({"role": "user", "content": request_text(description)})
    base_len = len(messages)

    history: list[dict] = []
    result: dict = {}
    code = ""
    span = 0.9 / attempts
    for attempt in range(1, attempts + 1):
        start = 0.05 + span * (attempt - 1)
        _ol.progress(start, f"Writing the program (attempt {attempt}/{attempts})")
        text, tokens, t1 = "", 0, time.time()
        for chunk in llm.create_chat_completion(messages=messages, temperature=temperature, top_p=0.95,
                                                max_tokens=int(p.get("max_tokens", 1600)), seed=seed + attempt,
                                                stream=True):
            delta = chunk["choices"][0].get("delta", {}).get("content") or ""
            text += delta
            tokens += 1
            if tokens % 40 == 0:
                _ol.progress(start + span * 0.6 * min(1.0, tokens / 900),
                             f"Writing the program (attempt {attempt}/{attempts}, {tokens} tokens)")
        code = extract_code(text)
        program = work / f"attempt_{attempt}.py"
        program.write_text(code or text, encoding="utf-8")
        _ol.log(f"attempt {attempt}: {tokens} tokens in {time.time() - t1:.1f}s")
        if not code:
            result = {"ok": False, "stage": "format", "line": None,
                      "error": "The reply contained no Python code block."}
        else:
            _ol.progress(start + span * 0.7, f"Building and checking the part (attempt {attempt}/{attempts})")
            result = check(cad_python, checker, program, work / f"build_{attempt}", timeout)
        history.append({"attempt": attempt, "ok": result.get("ok", False), "stage": result.get("stage"),
                        "error": result.get("error"), "line": result.get("line"), "program": program.name})
        if result.get("ok"):
            _ol.log(f"attempt {attempt}: valid solid, {result['size_mm']} mm, {result['solids']} solid(s)")
            break
        _ol.log(f"attempt {attempt} failed ({result.get('stage')}): {result.get('error')}")
        # keep the context short: the request, the latest program and what went wrong with it
        del messages[base_len:]
        messages += [{"role": "assistant", "content": f"```python\n{code}\n```" if code else text[:4000]},
                     {"role": "user", "content": repair_text(result, code)}]

    skipped: list[dict] = []
    if not result.get("ok"):
        _ol.progress(0.95, "Building the last programs without what failed (fillets, chamfers, unknown arguments)")
        found = rescue(cad_python, checker, work, history, timeout)
        if found:
            result, code = found
            skipped = result["skipped"]
            history.append({"attempt": "lenient", "ok": True, "stage": None, "error": None, "line": None,
                            "skipped": skipped})
            _ol.warn(f"The part was built without {left_out(skipped)}, which the model could not get right "
                     f"({skipped[0]['error']}). Check the part; part.py lists what was left out, to add in FreeCAD "
                     "or CQ-editor. The 14B model makes fewer of these mistakes.")
    (work / "attempts.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
    _ol.artifact("file", work / "attempts.json", "Attempts and errors")
    if not result.get("ok"):
        _ol.fail(f"The model could not write a working program in {attempts} attempt(s). Last problem: "
                 f"{result.get('error')}. Try describing the part step by step (base shape first, then each "
                 "feature with its position and size), choose the 14B model, or allow more attempts.")

    od = spec.out_dir("cad")
    part = od / "part.py"
    header = ("# Generated by OpenLift Studio Text → CAD with " + gguf.name + " (local, Apache-2.0 weights).\n"
              "# Edit the dimensions below and re-run in CQ-editor or FreeCAD (CadQuery workbench).\n"
              "# Request: " + " ".join(description.split())[:400] + "\n\n")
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
    if skipped:
        _ol.metric("left_out", left_out(skipped))
    _ol.artifact("cad", step, "STEP (solid, mm)")
    _ol.artifact("code", part, "Editable CadQuery program")
    _ol.artifact("mesh", stl, "STL", up="+Z")
    _ol.output("code_path", str(part))
    _ol.output("step_path", str(step))
    _ol.output("stl_path", str(stl))
    _ol.progress(1.0, f"Part ready: {x:g} × {y:g} × {z:g} mm, {len(history)} attempt(s)")


if __name__ == "__main__":
    main()
