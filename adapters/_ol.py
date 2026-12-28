"""Shared helpers for OpenLift adapters.

Adapters run *inside* a backend environment (e.g. the TRELLIS.2 venv) and talk to
the worker through JSON lines on stdout prefixed with ``@@OL``. Everything else
they (or upstream code) print is kept in the job log.

Only the standard library is used here, so every environment can import it.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable, Iterable

_child: subprocess.Popen | None = None
_recent: deque[str] = deque(maxlen=80)   # last output lines of the last run()


def emit(_type: str, **data) -> None:
    sys.stdout.write("@@OL " + json.dumps({"type": _type, **data}, default=str) + "\n")
    sys.stdout.flush()


def progress(fraction: float, message: str | None = None) -> None:
    emit("progress", fraction=max(0.0, min(1.0, float(fraction))), message=message)


def artifact(kind: str, path: str | os.PathLike, label: str | None = None, **meta) -> None:
    emit("artifact", kind=kind, path=str(Path(path).resolve()), label=label or Path(path).name, **meta)


def remove_artifact(path: str | os.PathLike) -> None:
    emit("artifact_remove", path=str(Path(path).resolve()))


def output(key: str, value) -> None:
    emit("output", key=key, value=value)


def metric(key: str, value) -> None:
    emit("metric", key=key, value=value)


def warn(message: str) -> None:
    emit("warning", message=message)


def log(message: str) -> None:
    print(message, flush=True)


def fail(message: str, code: int = 2) -> None:
    emit("error", message=message)
    sys.exit(code)


class Spec(dict):
    @property
    def params(self) -> dict:
        return self["params"]

    @property
    def inputs(self) -> dict:
        return self["inputs"]

    @property
    def outputs(self) -> dict:
        return self.get("outputs") or {}

    @property
    def step_dir(self) -> Path:
        return Path(self["step_dir"])

    @property
    def job_dir(self) -> Path:
        return Path(self["job_dir"])

    @property
    def src(self) -> Path:
        return Path(os.environ.get("OPENLIFT_SRC") or self.get("backend_src") or ".")

    def input_list(self, key: str) -> list[Path]:
        v = self.inputs.get(key)
        items = v if isinstance(v, list) else ([v] if v else [])
        return [Path(x) for x in items]

    def picture(self, key: str = "image") -> Path:
        """The picture a 3D step starts from: the one an earlier step of this job made (a generated picture, an object cut
        out by name), otherwise the user's own."""
        made = self.outputs.get("image_path")
        if made and Path(made).exists():
            return Path(made)
        given = self.input_list(key)
        if not given:
            fail("Add a picture first.")
        return given[0]

    def pictures(self, key: str = "image") -> list[Path]:
        """All pictures a 3D step starts from, in order: those an earlier step of this job made (objects cut out by name,
        a generated picture), otherwise the user's own."""
        made = [Path(x) for x in (self.outputs.get("image_paths") or []) if Path(x).exists()]
        if made:
            return made
        one = self.outputs.get("image_path")
        if one and Path(one).exists():
            return [Path(one)]
        given = self.input_list(key)
        if not given:
            fail("Add a picture first.")
        return given

    def out_dir(self, name: str = "outputs") -> Path:
        d = self.job_dir / name
        d.mkdir(parents=True, exist_ok=True)
        return d


def load_spec() -> Spec:
    if len(sys.argv) < 2:
        fail("usage: adapter.py <spec.json>")
    spec = Spec(json.loads(Path(sys.argv[1]).read_text("utf-8")))
    _install_signal_handlers()
    return spec


def _install_signal_handlers() -> None:
    def handler(signum, frame):
        if _child is not None and _child.poll() is None:
            try:
                if sys.platform != "win32":
                    os.killpg(_child.pid, signal.SIGTERM)
                else:
                    _child.terminate()
            except Exception:
                pass
        sys.exit(130)
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, handler)
        except (ValueError, OSError):
            pass


def run(cmd: Iterable, *, cwd=None, env: dict | None = None, on_line: Callable[[str, bool], None] | None = None,
        check: bool = True) -> int:
    """Run a child process, echoing its output (with \\r-aware line splitting) and parsing lines."""
    global _child
    cmd = [str(c) for c in cmd]
    log("$ " + " ".join(cmd))
    kwargs = {"start_new_session": True} if sys.platform != "win32" else {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    _child = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              stdin=subprocess.DEVNULL, bufsize=0, **kwargs)
    buf = b""
    last_cr = 0.0
    _recent.clear()
    assert _child.stdout is not None
    while True:
        chunk = _child.stdout.read(4096)
        if not chunk:
            break
        buf += chunk
        while True:
            m = re.search(rb"\r\n|\n|\r", buf)
            if not m:
                break
            line = buf[:m.start()].decode("utf-8", errors="replace")
            cr = m.group() == b"\r"
            buf = buf[m.end():]
            if not line.strip():
                continue
            if cr:
                now = time.monotonic()
                if now - last_cr > 1.0:  # echo progress bars at most once per second
                    last_cr = now
                    sys.stdout.write(line + "\r")
                    sys.stdout.flush()
            else:
                print(line, flush=True)
                _recent.append(line)
            if on_line:
                try:
                    on_line(line, cr)
                except Exception as e:  # parsing must never kill the job
                    log(f"(progress parser: {e})")
    if buf.strip():
        print(buf.decode("utf-8", errors="replace"), flush=True)
        _recent.append(buf.decode("utf-8", errors="replace"))
        if on_line:
            on_line(buf.decode("utf-8", errors="replace"), False)
    code = _child.wait()
    _child = None
    if check and code != 0:
        fail(f"{Path(cmd[0]).name} exited with code {code}{error_hint()}", code=code if 0 < code < 128 else 2)
    return code


_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_EXCEPTION_LINE = re.compile(r"^[A-Za-z_][\w.]*(?:Error|Exception)\b")          # e.g. "ValueError: ..."
_ERROR_LINE = re.compile(r"^(?:Error\b|ERROR\b|FAILED\b|fatal error\b|error:)")


def lfs_pointer(path: str | Path) -> bool:
    """True if ``path`` is a Git LFS pointer (a small text stub) instead of the real file, which is
    what a repository's example models are when it was cloned without git-lfs."""
    try:
        with open(path, "rb") as f:
            return f.read(48).startswith(b"version https://git-lfs.github.com/spec/")
    except OSError:
        return False


def recent_output() -> list[str]:
    """Output lines (without colour codes) of the last ``run()``, newest last."""
    return [_ANSI.sub("", ln).strip() for ln in _recent if _ANSI.sub("", ln).strip()]


def error_hint(lines: list[str] | None = None) -> str:
    """': <the last line that looks like an error>' from a child's output, or '' if there is none, so a
    failed job says why (e.g. the Python exception) instead of only 'exited with code 1'."""
    lines = recent_output() if lines is None else lines
    errors = [ln for ln in lines if _EXCEPTION_LINE.match(ln)] or [ln for ln in lines if _ERROR_LINE.match(ln)]
    return f": {errors[-1][:400]}" if errors else ""


TQDM = re.compile(r"(\d+)/(\d+)\s*\[")


class StageProgress:
    """Map a stage's console progress bars onto [start, end] without ever going backwards.

    Tools often print several bars in one stage (loading, then predicting, then writing). The first bar
    fills `share` of the range; each new bar (its fraction drops back) fills `share` of what is left.
    """

    def __init__(self, start: float, end: float, share: float = 0.6):
        self.end, self.share = float(end), float(share)
        self.base, self.pos, self.last = float(start), float(start), 0.0
        self.top = self.base + (self.end - self.base) * self.share

    def update(self, frac: float) -> float | None:
        if frac + 0.05 < self.last:            # a new bar started
            self.base = self.pos
            self.top = self.base + (self.end - self.base) * self.share
        self.last = frac
        pos = self.base + (self.top - self.base) * frac
        if pos > self.pos + 1e-4:
            self.pos = pos
            return pos
        return None

    def feed(self, line: str) -> None:
        frac = tqdm_fraction(line)
        if frac is not None:
            pos = self.update(frac)
            if pos is not None:
                progress(pos)


def file_name(text: str, default: str = "file", limit: int = 60, space: str = " ") -> str:
    """A title as a file name: letters of every script with their vowel signs, digits, dots and dashes.
    (``\\w`` alone drops the vowel signs of Hindi, Kannada and the other Indian scripts.)"""
    import unicodedata
    out = "".join(c if unicodedata.category(c)[0] in "LNM" or c in "._-" else " " for c in str(text or ""))
    return space.join(out.split())[:limit].strip(" .-_") or default


def tqdm_fraction(line: str) -> float | None:
    m = TQDM.search(line)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        if b > 0:
            return min(1.0, a / b)
    return None


def is_splat_ply(path: Path) -> bool:
    """A .ply holding 3D Gaussians (f_dc_0 / opacity properties) rather than a mesh or point cloud."""
    try:
        with open(path, "rb") as f:
            head = f.read(4096)
    except OSError:
        return False
    end = head.find(b"end_header")
    text = head[: end if end > 0 else len(head)]
    return b"f_dc_0" in text and b"opacity" in text


def write_ply_gaussians(path: Path, means, scales, quats, opacities, sh0, shN=None) -> int:
    """Write a standard 3DGS PLY (INRIA layout) from numpy arrays.

    means [N,3], scales [N,3] (log), quats [N,4] (wxyz), opacities [N] (logit),
    sh0 [N,1,3] or [N,3], shN [N,K,3] or None.
    """
    import numpy as np
    n = means.shape[0]
    sh0 = sh0.reshape(n, 3)
    cols = [("x", means[:, 0]), ("y", means[:, 1]), ("z", means[:, 2]),
            ("nx", np.zeros(n)), ("ny", np.zeros(n)), ("nz", np.zeros(n))]
    for i in range(3):
        cols.append((f"f_dc_{i}", sh0[:, i]))
    if shN is not None and shN.size:
        k = shN.shape[1]
        rest = shN.transpose(0, 2, 1).reshape(n, 3 * k)  # channel-major like INRIA
        for i in range(3 * k):
            cols.append((f"f_rest_{i}", rest[:, i]))
    cols.append(("opacity", opacities.reshape(n)))
    for i in range(3):
        cols.append((f"scale_{i}", scales[:, i]))
    for i in range(4):
        cols.append((f"rot_{i}", quats[:, i]))
    arr = np.empty(n, dtype=[(name, "<f4") for name, _ in cols])
    for name, data in cols:
        arr[name] = np.asarray(data, dtype=np.float32)
    header = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n
    header += "".join(f"property float {name}\n" for name, _ in cols)
    header += "end_header\n"
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(arr.tobytes())
    return n


def mesh_vertex_colors(mesh):
    """RGBA uint8 per vertex from vertex/face colours, or from a glTF COLOR_0 that trimesh keeps
    next to a material (``visual.vertex_attributes['color']``). None when the mesh has no colours."""
    import numpy as np
    vis = mesh.visual
    try:
        if vis.kind in ("vertex", "face"):
            return np.asarray(vis.vertex_colors, dtype=np.uint8)
        va = getattr(vis, "vertex_attributes", None)
        if va is not None and "color" in va:
            c = np.asarray(va["color"])
            if c.ndim != 2 or len(c) != len(mesh.vertices):
                return None
            if c.dtype.kind == "f":
                c = np.clip(c * (255.0 if c.max() <= 1.0 + 1e-6 else 1.0), 0, 255)
            c = c.astype(np.uint8)
            if c.shape[1] == 3:
                c = np.concatenate([c, np.full((len(c), 1), 255, np.uint8)], axis=1)
            return c
    except Exception:  # noqa: BLE001
        return None
    return None


def keep_vertex_colors(scene) -> None:
    """Make glTF vertex colours survive trimesh's scene flattening, in place.

    trimesh stores a COLOR_0 that sits next to an untextured material in
    ``visual.vertex_attributes['color']``, and ``Scene.dump()`` / ``to_mesh()`` / concatenation drop
    it silently. Such meshes become plain vertex-coloured meshes (colour × base-colour factor);
    textured meshes are left alone.
    """
    import numpy as np
    import trimesh
    geoms = scene.geometry.values() if isinstance(scene, trimesh.Scene) else [scene]
    for g in geoms:
        vis = getattr(g, "visual", None)
        if not isinstance(g, trimesh.Trimesh) or vis is None or vis.kind != "texture":
            continue
        mat = getattr(vis, "material", None)
        textured = getattr(vis, "uv", None) is not None and (
            getattr(mat, "baseColorTexture", None) is not None or getattr(mat, "image", None) is not None)
        colors = None if textured else mesh_vertex_colors(g)
        if colors is None:
            continue
        factor = getattr(mat, "baseColorFactor", None)
        if factor is not None:
            colors = (colors.astype(float) * np.asarray(factor, float).reshape(1, 4) / 255.0).clip(0, 255).astype(np.uint8)
        g.visual = trimesh.visual.ColorVisuals(g, vertex_colors=colors)


def export_glb(mesh, path, roughness: float = 0.85) -> None:
    """Write a GLB with vertex normals and an explicit non-metallic material.

    trimesh writes no material for plain or vertex-coloured meshes, and glTF's default material
    is fully metallic, which looks dark or chrome-like in viewers, Blender and game engines.
    Vertex colours are kept (COLOR_0) and multiply the white base colour.
    """
    import numpy as np
    import trimesh
    m = mesh
    if not hasattr(mesh.visual, "material"):
        colors = mesh_vertex_colors(mesh)
        base = [255, 255, 255, 255] if colors is not None else [200, 205, 212, 255]
        mat = trimesh.visual.material.PBRMaterial(name="openlift_default", baseColorFactor=base, metallicFactor=0.0,
                                                  roughnessFactor=roughness, doubleSided=True)
        m = mesh.copy()
        m.visual = trimesh.visual.TextureVisuals(material=mat)
        if colors is not None:
            m.visual.vertex_attributes["color"] = np.asarray(colors, dtype=np.uint8)
    m.export(str(path), file_type="glb", include_normals=True)


def read_ply_gaussians(path: Path) -> dict:
    """Read a binary little-endian 3DGS PLY into numpy arrays (no plyfile dependency)."""
    import numpy as np
    with open(path, "rb") as f:
        header = b""
        while not header.endswith(b"end_header\n"):
            line = f.readline()
            if not line:
                raise ValueError("bad PLY header")
            header += line
        text = header.decode("ascii")
        if "binary_little_endian" not in text:
            raise ValueError("only binary_little_endian PLY is supported")
        n = int(re.search(r"element vertex (\d+)", text).group(1))
        props = re.findall(r"property (\w+) (\w+)", text)
        type_map = {"float": "<f4", "float32": "<f4", "double": "<f8", "uchar": "u1", "uint8": "u1",
                    "int": "<i4", "uint": "<u4", "short": "<i2", "ushort": "<u2"}
        dtype = [(name, type_map[t]) for t, name in props]
        data = np.frombuffer(f.read(n * np.dtype(dtype).itemsize), dtype=dtype, count=n)
    names = data.dtype.names
    out = {"means": np.stack([data["x"], data["y"], data["z"]], 1).astype(np.float32)}
    out["sh0"] = np.stack([data[f"f_dc_{i}"] for i in range(3)], 1).astype(np.float32)
    rest = sorted([n_ for n_ in names if n_.startswith("f_rest_")], key=lambda s: int(s.split("_")[-1]))
    if rest:
        k = len(rest) // 3
        r = np.stack([data[n_] for n_ in rest], 1).reshape(-1, 3, k).transpose(0, 2, 1)
        out["shN"] = r.astype(np.float32)
    else:
        out["shN"] = np.zeros((len(data), 0, 3), np.float32)
    out["opacities"] = data["opacity"].astype(np.float32)
    out["scales"] = np.stack([data[f"scale_{i}"] for i in range(3)], 1).astype(np.float32)
    out["quats"] = np.stack([data[f"rot_{i}"] for i in range(4)], 1).astype(np.float32)
    return out
