"""Run generated CadQuery candidates safely, score them against the input shape, export the best.

Environment: cad. Every candidate runs in its own child process with a time limit, after a
static check that only allows CadQuery/math code (no file, OS or import access).
The winner is mapped back from cadrille's normalised frame (±100 units) to the input's size,
and wrapped in an editable part.py.
Outputs: step_path, stl_path, code_path
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

import _ol

ALLOWED_IMPORTS = {"cadquery", "math"}
FORBIDDEN_NAMES = {"eval", "exec", "open", "compile", "__import__", "globals", "locals", "vars", "getattr",
                   "setattr", "delattr", "input", "breakpoint", "exit", "quit", "help", "memoryview", "type"}

RUNNER = r'''
import json, math, sys
import cadquery as cq
code = open(sys.argv[1]).read()
safe_builtins = {n: __builtins__[n] if isinstance(__builtins__, dict) else getattr(__builtins__, n)
                 for n in ("abs", "min", "max", "range", "len", "float", "int", "round", "sum", "list", "tuple",
                           "dict", "enumerate", "zip", "bool", "print", "pow", "sorted", "reversed", "map", "any", "all")}
def _imp(name, *a, **k):
    if name in ("cadquery", "math"):
        return __import__(name, *a, **k)
    raise ImportError(name)
safe_builtins["__import__"] = _imp
g = {"__builtins__": safe_builtins, "cq": cq, "math": math, "__name__": "__cadrille__"}
exec(compile(code, "candidate.py", "exec"), g)
r = g.get("r") or g.get("result")
shape = r.val() if hasattr(r, "val") else r
scale, ox, oy, oz = (float(x) for x in sys.argv[4:8])
shape = shape.scale(scale).translate(cq.Vector(ox, oy, oz))
cq.exporters.export(shape, sys.argv[2])
cq.exporters.export(shape, sys.argv[3], tolerance=0.01 * max(scale, 1e-6), angularTolerance=0.2)
print(json.dumps({"volume": shape.Volume(), "valid": shape.isValid()}))
'''


def static_check(code: str) -> str | None:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"syntax error: {e}"
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name.split(".")[0] for a in node.names] if isinstance(node, ast.Import) else [(node.module or "").split(".")[0]]
            if any(n not in ALLOWED_IMPORTS for n in names):
                return f"disallowed import {names}"
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            return f"disallowed name {node.id}"
        elif isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            return f"disallowed attribute {node.attr}"
    return None


def chamfer(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.spatial import cKDTree
    da, _ = cKDTree(b).query(a)
    db, _ = cKDTree(a).query(b)
    return float(da.mean() + db.mean())


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    cand_dir = Path(spec.outputs["candidates_dir"])
    norm = json.loads(Path(spec.outputs["normalization_json"]).read_text())
    pts = np.load(spec.outputs["points_npz"])["dense"]  # normalised to [-1, 1]
    import trimesh
    scale = norm["extent"] / 200.0           # cadrille units (±100) → input units
    target = float(p.get("target_size_mm") or 0)
    axis = p.get("size_axis", "max")
    work = spec.step_dir
    runner = work / "runner.py"
    runner.write_text(RUNNER)
    results = []
    cands = sorted(cand_dir.glob("cand_*.py"))
    for i, c in enumerate(cands):
        code = c.read_text()
        res = {"candidate": c.name}
        problem = static_check(code)
        if problem:
            res.update(ok=False, error=problem)
            results.append(res)
            continue
        step_i, stl_i = work / f"{c.stem}.step", work / f"{c.stem}.stl"
        # Score in the normalised frame (scale 0.01 maps ±100 code units onto the ±1 point cloud)
        try:
            r = subprocess.run([sys.executable, str(runner), str(c), str(step_i), str(stl_i), "0.01", "0", "0", "0"],
                               capture_output=True, text=True, timeout=60)
        except subprocess.TimeoutExpired:
            res.update(ok=False, error="timed out")
            results.append(res)
            continue
        if r.returncode != 0 or not stl_i.exists():
            res.update(ok=False, error=(r.stderr.strip().splitlines() or ["failed"])[-1][:300])
            results.append(res)
            continue
        m = trimesh.load(str(stl_i), force="mesh")
        if len(m.faces) == 0:
            res.update(ok=False, error="empty solid")
            results.append(res)
            continue
        sample, _ = trimesh.sample.sample_surface(m, 8192, seed=0)
        res.update(ok=True, chamfer=round(chamfer(np.asarray(sample), pts), 5))
        results.append(res)
        _ol.progress(0.1 + 0.6 * (i + 1) / len(cands), f"Checked candidate {i + 1}/{len(cands)}")
    good = [r for r in results if r.get("ok")]
    (work / "scores.json").write_text(json.dumps(results, indent=1))
    for r in results:
        _ol.log(f"{r['candidate']}: " + (f"chamfer {r['chamfer']}" if r.get("ok") else f"rejected ({r['error']})"))
    if not good:
        _ol.fail("None of the generated programs produced a valid solid. Try more candidates, or a simpler, "
                 "cleaner mesh of a mechanical part.")
    best = min(good, key=lambda r: r["chamfer"])
    code = (cand_dir / best["candidate"]).read_text()

    # Real-size mapping: undo the normalisation (input units), optionally scale so the chosen axis
    # matches the measured size, then centre the part on the origin and sit it on Z = 0.
    bm = trimesh.load(str(work / (Path(best["candidate"]).stem + ".stl")), force="mesh")
    lo_n, hi_n = bm.bounds                      # normalised frame (code units × 0.01)
    final_scale = scale
    if target > 0:
        ext_input = (hi_n - lo_n) * 100.0 * scale
        cur = float(ext_input.max() if axis == "max" else ext_input[{"x": 0, "y": 1, "z": 2}[axis]])
        if cur > 0:
            final_scale = scale * (target / cur)
    lo, hi = lo_n * 100.0 * final_scale, hi_n * 100.0 * final_scale
    center = np.array([-(lo[0] + hi[0]) / 2.0, -(lo[1] + hi[1]) / 2.0, -lo[2]])
    od = spec.out_dir("cad")
    step, stl = od / "part.step", od / "part.stl"
    r = subprocess.run([sys.executable, str(runner), str(cand_dir / best["candidate"]), str(step), str(stl),
                        str(final_scale), *[str(float(x)) for x in center]], capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        _ol.fail("Exporting the selected candidate failed: " + r.stderr[-400:])
    info = json.loads(r.stdout.strip().splitlines()[-1])
    part = od / "part.py"
    part.write_text(
        "# Generated by cadrille (CC BY-NC 4.0 weights) via OpenLift Studio — edit freely in CQ-editor or FreeCAD.\n"
        f"# Best of {len(cands)} candidates (Chamfer distance {best['chamfer']} in normalised units).\n"
        + code.rstrip() + "\n\n"
        "# --- OpenLift: map cadrille's normalised frame (±100 units) to the real part size ---\n"
        "import cadquery as cq\n"
        f"_shape = (r.val() if hasattr(r, 'val') else r).scale({float(final_scale)!r})"
        f".translate(cq.Vector({float(center[0])!r}, {float(center[1])!r}, {float(center[2])!r}))\n"
        "result = cq.Workplane('XY').add(_shape)\n"
        "if 'show_object' in globals():\n    show_object(result)\n")
    _ol.metric("candidates_valid", len(good))
    _ol.metric("chamfer_best", best["chamfer"])
    _ol.metric("volume", round(float(info.get("volume", 0.0)), 3))
    _ol.artifact("code", part, "Editable CadQuery program")
    _ol.artifact("cad", step, "STEP (parametric solid)")
    _ol.artifact("mesh", stl, "STL preview", up="+Z")
    _ol.artifact("file", work / "scores.json", "Candidate scores")
    _ol.output("step_path", str(step))
    _ol.output("stl_path", str(stl))
    _ol.output("code_path", str(part))
    _ol.progress(1.0, f"Parametric part ready ({len(good)}/{len(cands)} candidates valid)")


if __name__ == "__main__":
    main()
