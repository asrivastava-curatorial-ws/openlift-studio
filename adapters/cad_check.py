"""Check and build one CadQuery program written by a language model (Text → CAD).

Environment: cad.   Usage: python cad_check.py <program.py> <out_dir> [timeout_s] [--lenient]

Prints one JSON line, either
  {"ok": true, "solids": n, "faces": n, "volume_mm3": v, "size_mm": [x, y, z], "step": path, "stl": path,
   "holes": [{"diameter", "count", "segments", "through", "depth"}], "cylinders": [{"diameter", "count"}],
   "views": path of a picture of the part, "skipped": [{"op": "fillet" | "chamfer", "line": n, "error": "..."}]}
or
  {"ok": false, "stage": "check" | "run" | "shape" | "timeout", "error": "...", "line": n | null}

The program must pass a static check first (only ``cadquery`` and ``math`` imports; no file, OS,
dynamic-code, import/export or private-attribute access), then runs in a child process with a small
set of built-ins and a time limit, so a bad program can neither touch files nor hang the job.

With --lenient (Text → CAD's last resort), a fillet or chamfer that OpenCascade cannot build, or that
leaves an invalid solid, is left out instead of failing the build: the solid stays as it was before
that call. A keyword argument that the CadQuery method does not have is dropped. "skipped" lists each
one with its line in the program.

A TypeError from calling a CadQuery method with wrong arguments carries that method's real parameters,
so the model can correct the call.
"""

from __future__ import annotations

import ast
import functools
import inspect
import json
import re
import subprocess
import sys
import traceback
from pathlib import Path

ALLOWED_IMPORTS = {"cadquery", "math"}
FORBIDDEN_NAMES = {"eval", "exec", "open", "compile", "__import__", "globals", "locals", "vars", "getattr",
                   "setattr", "delattr", "input", "breakpoint", "exit", "quit", "help", "memoryview", "type",
                   "object", "super", "classmethod", "staticmethod", "property", "__builtins__"}
# CadQuery calls that read or write files (exporters, importers, Shape.exportStep, Workplane.save …)
FORBIDDEN_ATTR_PREFIXES = ("export", "import", "save", "load", "write", "read", "open")
SAFE_BUILTINS = ("abs", "min", "max", "range", "len", "float", "int", "round", "sum", "list", "tuple", "dict", "set",
                 "enumerate", "zip", "bool", "str", "print", "pow", "sorted", "reversed", "map", "filter", "any",
                 "all", "isinstance", "divmod", "ValueError", "TypeError", "Exception", "ZeroDivisionError",
                 "True", "False", "None")


def static_check(code: str) -> dict | None:
    """None when the program may run, else {"error": ..., "line": ...}."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return {"error": f"SyntaxError: {e.msg}", "line": e.lineno}
    for node in ast.walk(tree):
        line = getattr(node, "lineno", None)
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom) and node.level:
                return {"error": "relative imports are not allowed", "line": line}
            names = [a.name.split(".")[0] for a in node.names] if isinstance(node, ast.Import) \
                else [(node.module or "").split(".")[0]]
            bad = [n for n in names if n not in ALLOWED_IMPORTS]
            if bad:
                return {"error": f"only cadquery and math may be imported (not {', '.join(bad)})", "line": line}
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            return {"error": f"`{node.id}` is not allowed in a CAD program", "line": line}
        elif isinstance(node, ast.Attribute):
            low = node.attr.lower()
            if node.attr.startswith("_"):
                return {"error": f"private attribute `{node.attr}` is not allowed", "line": line}
            if low.startswith(FORBIDDEN_ATTR_PREFIXES):
                return {"error": f"`{node.attr}` reads or writes files; OpenLift exports the result itself", "line": line}
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            return {"error": "global/nonlocal is not allowed", "line": line}
    return None


def _to_shape(obj, cq):
    """The solid(s) a program produced, from a Workplane, Assembly or Shape."""
    if isinstance(obj, cq.Assembly):
        return obj.toCompound()
    if isinstance(obj, cq.Workplane):
        try:
            return obj.findSolid()
        except ValueError:
            vals = [v for v in obj.vals() if isinstance(v, cq.Shape)]
            if not vals:
                return None
            return vals[0] if len(vals) == 1 else cq.Compound.makeCompound(vals)
    if isinstance(obj, cq.Shape):
        return obj
    return None


SIGNATURE_ERROR = re.compile(r"(?:\b(\w+)\.)?(\w+)\(\) (?:got an unexpected keyword argument|missing \d+ required|"
                             r"takes (?:from )?\d+|got multiple values)")


def parameters_of(fn) -> str:
    """'offset=0.0, invert=False, …' for a CadQuery method, without self."""
    ps = [p for p in inspect.signature(fn).parameters.values() if p.name != "self"]
    return ", ".join(p.name if p.default is p.empty else f"{p.name}={p.default!r}" for p in ps)


def signature_hint(cq, message: str) -> str:
    """For 'Workplane.workplane() got an unexpected keyword argument …': the method's real parameters."""
    m = SIGNATURE_ERROR.search(message)
    if not m:
        return ""
    owner = getattr(cq, m.group(1), None) if m.group(1) else cq.Workplane
    fn = getattr(owner, m.group(2), None) if owner is not None else None
    if fn is None or not callable(fn):
        return ""
    try:
        params = parameters_of(fn)
    except (TypeError, ValueError):
        return ""
    return f" | {m.group(1) + '.' if m.group(1) else ''}{m.group(2)}() takes ({params})"[:400]


def locate(lines: list[str], line: int | None, *needles: str) -> int | None:
    """The first line at or after ``line`` that contains every needle. Python reports a call inside a
    multi-line chain at the chain's first line; this finds the call itself."""
    start = line or 1
    for i in range(start - 1, len(lines)):
        if all(n in lines[i] for n in needles):
            return i + 1
    return line


def _part_line() -> int | None:
    return next((f.lineno for f in reversed(traceback.extract_stack()) if f.filename == "part.py"), None)


def lenient_edges(cq, skipped: list) -> None:
    """Make Workplane.fillet/chamfer leave the solid unchanged when they fail (recorded in ``skipped``)."""
    for name in ("fillet", "chamfer"):
        original = getattr(cq.Workplane, name)

        def wrapped(self, *args, _original=original, _name=name, **kwargs):
            try:
                out = _original(self, *args, **kwargs)
                solid = out.findSolid()
                if solid.isValid():
                    return out
                problem = "it left an invalid solid"
            except Exception as e:  # noqa: BLE001 - OpenCascade raises many kinds
                problem = f"{type(e).__name__}: {e}"
                try:
                    self.findSolid()
                except Exception:  # noqa: BLE001 - no solid to keep: the original error stands
                    raise e from None
            skipped.append({"op": _name, "line": _part_line(), "error": problem[:200]})
            return self.newObject([self.findSolid()])

        setattr(cq.Workplane, name, wrapped)


def lenient_kwargs(cq, skipped: list) -> None:
    """Drop keyword arguments that a Workplane method does not have (recorded in ``skipped``)."""
    for name, fn in inspect.getmembers(cq.Workplane, inspect.isfunction):
        if name.startswith("_"):
            continue
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            continue
        if any(p.kind is p.VAR_KEYWORD for p in params.values()):
            continue

        @functools.wraps(fn)
        def wrapped(self, *args, _fn=fn, _name=name, _allowed=frozenset(params), **kwargs):
            for k in [k for k in kwargs if k not in _allowed]:
                kwargs.pop(k)
                skipped.append({"op": _name, "arg": k, "line": _part_line(),
                                "error": f"{_name}() has no {k}= argument"})
            return _fn(self, *args, **kwargs)

        setattr(cq.Workplane, name, wrapped)


def measure(shape) -> tuple[list[dict], list[dict]]:
    """(round holes, round outsides) of the solid, by diameter. A hole is a full cylinder whose surface faces
    its own axis; rounded corners and slot ends are only part of a turn and do not count."""
    import math

    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.gp import gp_Pnt
    from OCP.TopAbs import TopAbs_IN, TopAbs_REVERSED

    groups: dict = {}
    for face in shape.Faces():
        if face.geomType() != "CYLINDER":
            continue
        surf = BRepAdaptor_Surface(face.wrapped)
        cyl = surf.Cylinder()
        ax, r = cyl.Axis(), cyl.Radius()
        d, o = ax.Direction(), ax.Location()
        dv, ov = [d.X(), d.Y(), d.Z()], [o.X(), o.Y(), o.Z()]
        lead = max(range(3), key=lambda i: abs(dv[i]))
        flip = -1 if dv[lead] < 0 else 1
        dv = [flip * x for x in dv]
        t0 = sum(a * b for a, b in zip(ov, dv))
        foot = [a - t0 * b for a, b in zip(ov, dv)]
        concave = (face.wrapped.Orientation() == TopAbs_REVERSED) == bool(cyl.Position().Direct())
        key = (concave, round(r, 3), tuple(round(x, 3) + 0.0 for x in dv), tuple(round(x, 2) + 0.0 for x in foot))
        v = sorted((t0 + flip * surf.FirstVParameter(), t0 + flip * surf.LastVParameter()))
        groups.setdefault(key, []).append((v[0], v[1], surf.LastUParameter() - surf.FirstUParameter()))
    solids = [s.wrapped for s in shape.Solids()]

    def filled(foot, dv, t) -> bool:
        p = gp_Pnt(*[a + t * b for a, b in zip(foot, dv)])
        return any(BRepClass3d_SolidClassifier(s, p, 1e-6).State() == TopAbs_IN for s in solids)

    holes: dict = {}
    outsides: dict = {}
    for (concave, r, dv, foot), parts in groups.items():
        parts.sort()
        runs: list[list[float]] = []                 # stretches along the axis: [from, to, turn]
        for lo, hi, turn in parts:
            if runs and lo <= runs[-1][1] + 1e-3:
                same = abs(lo - runs[-1][0]) < 1e-3 and abs(hi - runs[-1][1]) < 1e-3
                runs[-1][2] = runs[-1][2] + turn if same else max(runs[-1][2], turn)
                runs[-1][1] = max(runs[-1][1], hi)
            else:
                runs.append([lo, hi, turn])
        full = [x for x in runs if x[2] > 2 * math.pi * 0.9]
        if not full:
            continue
        dia = round(2 * r, 3)
        if not concave:
            outsides.setdefault(dia, set()).add((dv, foot))
            continue
        eps = max(0.02, 0.02 * r)
        lo, hi = full[0][0], full[-1][1]
        through = not filled(foot, dv, lo - eps) and not filled(foot, dv, hi + eps)
        h = holes.setdefault(dia, {"diameter": dia, "count": 0, "segments": 0, "through": True, "depth": 0.0})
        h["count"] += 1
        h["segments"] += len(full)
        h["through"] = h["through"] and through
        h["depth"] = round(max(h["depth"], hi - lo), 3)
    return (sorted(holes.values(), key=lambda h: h["diameter"]),
            [{"diameter": k, "count": len(v)} for k, v in sorted(outsides.items())])


def run_child(code_path: str, out_dir: str, lenient: bool = False) -> dict:
    import builtins
    import math

    import cadquery as cq

    skipped: list = []
    if lenient:
        lenient_kwargs(cq, skipped)
        lenient_edges(cq, skipped)

    code = Path(code_path).read_text(encoding="utf-8")
    shown: list = []
    safe = {n: getattr(builtins, n) for n in SAFE_BUILTINS if hasattr(builtins, n)}

    def _imp(name, globals=None, locals=None, fromlist=(), level=0):
        if level == 0 and name.split(".")[0] in ALLOWED_IMPORTS:
            return __import__(name, globals, locals, fromlist, level)
        raise ImportError(f"import of {name} is not allowed")

    safe["__import__"] = _imp
    g = {"__builtins__": safe, "__name__": "__main__", "cq": cq, "cadquery": cq, "math": math,
         "show_object": lambda obj, *a, **k: shown.append(obj), "debug": lambda *a, **k: None}
    try:
        exec(compile(code, "part.py", "exec"), g)
    except Exception as e:  # noqa: BLE001 - every error goes back to the model
        tb = traceback.extract_tb(e.__traceback__)
        line = next((fr.lineno for fr in reversed(tb) if fr.filename == "part.py"), None)
        hint = ""
        if isinstance(e, TypeError):
            hint = signature_hint(cq, str(e))
            m, kw = SIGNATURE_ERROR.search(str(e)), re.search(r"keyword argument '(\w+)'", str(e))
            if m:
                line = locate(code.splitlines(), line, f".{m.group(2)}(", *([f"{kw.group(1)}="] if kw else []))
        return {"ok": False, "stage": "run", "error": f"{type(e).__name__}: {e}"[:600] + hint, "line": line}
    lines = code.splitlines()
    for item in skipped:
        item["line"] = locate(lines, item["line"], f".{item['op']}(", *([f"{item['arg']}="] if item.get("arg") else []))
    obj = g.get("result")
    if obj is None:
        obj = shown[-1] if shown else g.get("part")
    if obj is None:
        return {"ok": False, "stage": "shape", "line": None,
                "error": "The program did not assign the finished part to a variable named `result`."}
    shape = _to_shape(obj, cq)
    if shape is None:
        return {"ok": False, "stage": "shape", "line": None,
                "error": f"`result` is a {type(obj).__name__} with no solid in it; it must be a cq.Workplane "
                         "holding the finished solid."}
    solids = shape.Solids()
    if not solids:
        return {"ok": False, "stage": "shape", "line": None,
                "error": "The program made no solid (only a 2D sketch, wire or face). Extrude, revolve, loft or "
                         "sweep the profile into a solid."}
    volume = sum(s.Volume() for s in solids)
    if volume <= 1e-6:
        return {"ok": False, "stage": "shape", "line": None, "error": "The solid has zero volume."}
    if not shape.isValid():
        return {"ok": False, "stage": "shape", "line": None,
                "error": "The solid is not valid (self-intersecting or broken faces). Avoid fillets/chamfers larger "
                         "than the walls they touch and overlapping cuts that leave zero-thickness walls."}
    bb = shape.BoundingBox()
    size = [round(bb.xlen, 3), round(bb.ylen, 3), round(bb.zlen, 3)]
    if max(size) > 100_000:
        return {"ok": False, "stage": "shape", "line": None,
                "error": f"The part is {max(size) / 1000:.0f} m long: dimensions must be in millimetres."}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    step, stl = out / "part.step", out / "part.stl"
    cq.exporters.export(shape, str(step))
    tol = max(0.005, min(0.5, max(size) * 0.0005))
    cq.exporters.export(shape, str(stl), tolerance=tol, angularTolerance=0.2)
    holes, cylinders, views = [], [], None
    try:                                             # helps to judge the part; never a reason to refuse it
        holes, cylinders = measure(shape)
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import _views
        if _views.sheet(stl, out / "views.png"):
            views = str(out / "views.png")
    except Exception as e:  # noqa: BLE001
        print(f"(could not measure or draw the part: {type(e).__name__}: {e})", file=sys.stderr)
    return {"ok": True, "solids": len(solids), "faces": len(shape.Faces()), "volume_mm3": round(volume, 3),
            "size_mm": size, "step": str(step), "stl": str(stl), "holes": holes, "cylinders": cylinders,
            "views": views, "skipped": skipped}


def check(code_path: str, out_dir: str, timeout: float = 90.0, lenient: bool = False) -> dict:
    code = Path(code_path).read_text(encoding="utf-8")
    problem = static_check(code)
    if problem:
        return {"ok": False, "stage": "check", **problem}
    try:
        r = subprocess.run([sys.executable, "-I", __file__, "--child", code_path, out_dir]
                           + (["--lenient"] if lenient else []), capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"ok": False, "stage": "timeout", "line": None,
                "error": f"The program took longer than {timeout:.0f} s to build (an endless loop, or very "
                         "complex fillets?). Use simpler operations."}
    for line in reversed(r.stdout.strip().splitlines()):
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                break
    err = (r.stderr.strip().splitlines() or [f"the build process exited with code {r.returncode}"])[-1]
    return {"ok": False, "stage": "run", "line": None, "error": err[:700]}


def main() -> int:
    args = sys.argv[1:]
    lenient = "--lenient" in args
    args = [a for a in args if a != "--lenient"]
    if args and args[0] == "--child":
        try:
            res = run_child(args[1], args[2], lenient)
        except Exception as e:  # noqa: BLE001 - exporting or OpenCascade failures
            res = {"ok": False, "stage": "shape", "line": None, "error": f"{type(e).__name__}: {e}"[:700]}
        print(json.dumps(res), flush=True)
        return 0
    if len(args) < 2:
        print(__doc__)
        return 2
    print(json.dumps(check(args[0], args[1], float(args[2]) if len(args) > 2 else 90.0, lenient)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
