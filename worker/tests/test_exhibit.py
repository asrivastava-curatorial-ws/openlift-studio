"""Exhibit, archive, graphics and batch tools (2.0).

Pure-Python parts run everywhere. The adapters run in real environments when OPENLIFT_PREVIEW_ENVS points at
a folder with installed environments (cad, and optionally vector), exactly as the worker starts them.
"""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import os
import struct
import subprocess
import sys
import textwrap
import time
import zipfile
from pathlib import Path

import pytest

from openlift_worker.jobs import StepError
from openlift_worker.pipelines import CATALOG, classify

from conftest import ADAPTERS

np = pytest.importorskip("numpy")
ENVS = os.environ.get("OPENLIFT_PREVIEW_ENVS", "")
CAD_PY = Path(ENVS) / "cad" / "bin" / "python" if ENVS else None
VEC_PY = Path(ENVS) / "vector" / "bin" / "python" if ENVS else None
needs_cad = pytest.mark.skipif(not (CAD_PY and CAD_PY.exists()), reason="set OPENLIFT_PREVIEW_ENVS (needs the cad env)")
needs_vec = pytest.mark.skipif(not (VEC_PY and VEC_PY.exists()), reason="set OPENLIFT_PREVIEW_ENVS (needs the vector env)")
sys.path.insert(0, str(ADAPTERS))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ADAPTERS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def gaussians(n=2000, k=15, seed=0):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return {"means": rng.normal(size=(n, 3)).astype(np.float32), "scales": rng.normal(-4, 0.5, (n, 3)).astype(np.float32),
            "quats": q.astype(np.float32), "opacities": rng.normal(0, 2, n).astype(np.float32),
            "sh0": rng.normal(0, 0.6, (n, 3)).astype(np.float32), "shN": rng.normal(0, 0.15, (n, k, 3)).astype(np.float32)}


def run(python, adapter, spec: dict, tmp: Path, env=None, timeout=600):
    step = Path(spec["step_dir"])
    step.mkdir(parents=True, exist_ok=True)
    sp = step / "spec.json"
    sp.write_text(json.dumps(spec))
    r = subprocess.run([str(python), "-u", str(ADAPTERS / f"{adapter}.py"), str(sp)], capture_output=True, text=True,
                       timeout=timeout, cwd=str(step), env={**os.environ, **(env or {})})
    events = [json.loads(line[5:]) for line in r.stdout.splitlines() if line.startswith("@@OL ")]
    assert r.returncode == 0, (r.stdout[-3000:] + r.stderr[-3000:])
    return events


def arts(events, kind=None):
    return [e for e in events if e["type"] == "artifact" and (kind is None or e["kind"] == kind)]


def outputs(events):
    return {e["key"]: e["value"] for e in events if e["type"] == "output"}


# ----------------------------------------------------------------------------- SPZ and splat clean-up
def test_spz_round_trip_and_size(tmp_path):
    sp = _load("_splat")
    g = gaussians()
    for version in (2, 3):
        f = tmp_path / f"v{version}.spz"
        sp.write_spz(f, g, version=version)
        raw = gzip.decompress(f.read_bytes())
        magic, ver, n, deg = struct.unpack_from("<IIIB", raw, 0)
        assert (magic, ver, n, deg) == (0x5053474E, version, 2000, 3)
        h = sp.read_spz(f)
        assert np.abs(h["means"] - g["means"]).max() < 2.5e-4          # 12 fractional bits
        assert np.abs(h["scales"] - g["scales"]).max() < 0.04
        assert np.abs(h["sh0"] - g["sh0"]).max() < 0.03
        assert np.abs(sp.sigmoid(h["opacities"]) - sp.sigmoid(g["opacities"])).max() < 0.004
        dots = np.abs((h["quats"] * g["quats"]).sum(1))           # same rotation up to sign
        assert dots.min() > (0.999 if version == 3 else 0.95)
    ply = tmp_path / "g.ply"
    sp.write_ply(ply, g)
    assert (tmp_path / "v3.spz").stat().st_size < ply.stat().st_size / 4
    back = sp.load(ply)
    assert np.allclose(back["shN"], g["shN"]) and np.allclose(back["quats"], g["quats"])


def _sphere(rng, n, radius, centre, zmin=-1.0, zmax=1.0):
    """n points evenly spread on a sphere band (zmin..zmax on the unit sphere)."""
    z = rng.uniform(zmin, zmax, n)
    a = rng.uniform(0, 2 * np.pi, n)
    r = np.sqrt(1 - z ** 2)
    return np.c_[r * np.cos(a), r * np.sin(a), z] * radius + centre


def test_splat_filters():
    pytest.importorskip("scipy")
    sp = _load("_splat")
    rng = np.random.default_rng(3)
    # an object as training leaves it: small splats on detailed surface, a plain top covered by a few
    # large sparse splats, a table, specks in the air and a small cloud of haze
    surface = _sphere(rng, 4000, 0.5, [0, 0, 0.5], zmax=0.8)
    cap = _sphere(rng, 40, 0.5, [0, 0, 0.5], zmin=0.8)
    table = np.c_[rng.uniform(-1, 1, (6000, 2)), rng.normal(0, 0.002, 6000)]
    specks = rng.uniform(-8, 8, (60, 3))
    haze = rng.normal(size=(15, 3)) * 0.02 + [2, 2, 2]
    means = np.concatenate([surface, cap, table, specks, haze])
    sizes = np.concatenate([np.full(4000, 0.012), np.full(40, 0.05), np.full(6000, 0.012), np.full(60, 0.02),
                            np.full(15, 0.01)])
    scales = np.log(np.c_[sizes, sizes, sizes * 0.2])
    parts = np.cumsum([0, 4000, 40, 6000, 60, 15])
    part = lambda keep, i: keep[parts[i]:parts[i + 1]]
    info = {}
    keep = sp.floaters_mask(means, scales, "normal", info=info)
    assert part(keep, 0).mean() > 0.99 and part(keep, 2).mean() > 0.99
    assert part(keep, 1).all()                        # the plain top's large sparse splats stay
    assert part(keep, 3).mean() < 0.05 and not part(keep, 4).any()
    assert info["floater_groups"] >= 60 and info["smallest_kept_group"] == 101
    light = sp.floaters_mask(means, scales, "light")
    assert part(light, 4).all() and not part(light, 3).any()     # light keeps a group of 15
    keep, info = sp.plane_mask(means)
    assert info["plane"] and abs(abs(info["plane"]["normal"][2]) - 1) < 0.01
    assert part(keep, 2).mean() < 0.02 and part(keep, 0).mean() > 0.98   # only a thin slice of the object
    assert info["plane"]["band"] < 0.012                # the table's own thickness, not 1 % of the specks' spread
    assert sp.crop_mask(means, "sphere", 0.3).sum() < len(means) and sp.crop_mask(means, "none").all()
    with pytest.raises(ValueError):
        sp.crop_mask(means, "box", box=[1, 2, 3])
    g = gaussians(10)
    assert sp.reduce_sh(g, 1)["shN"].shape[1] == 3 and sp.reduce_sh(g, 0)["shN"].shape[1] == 0


# ----------------------------------------------------------------------------- SVG
HOSTILE = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10" onload="alert(1)">
<script>alert(1)</script><style>.a{fill:red}</style><a href="http://x"><rect width="5" height="5"/></a>
<image href="http://evil/x.png"/><foreignObject><div/></foreignObject>
<rect class="a" style="fill:#f00;stroke:blue" width="4" height="4"/><text x="1" y="9" font-family="Arial">Hi</text></svg>"""


def test_svg_sanitiser_keeps_plain_editable_svg():
    sv = _load("_svg")
    out, info, notes = sv.clean_text(HOSTILE, (100, 100), "t")
    for bad in ("script", "onload", "<style", "<image", "foreignObject", "href", "class="):
        assert bad not in out
    assert 'fill="#f00"' in out and 'stroke="blue"' in out and ">Hi</text>" in out
    assert 'width="100mm"' in out and info["texts"] == ["Hi"] and "<title>t</title>" in out
    for broken, msg in (('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 9 9"><path d="L1 2"/></svg>', "moveto"),
                        ('<svg xmlns="http://www.w3.org/2000/svg"><rect width="1" height="1"/></svg>', "viewBox"),
                        ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 9 9"><rect width="1" height="1" fill="none"/></svg>', "nothing is visible"),
                        ('<!DOCTYPE svg [<!ENTITY a "b">]><svg/>', "DOCTYPE"),
                        ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 9 9"><rect></svg>', "well-formed")):
        with pytest.raises(sv.SvgError, match=msg):
            sv.clean_text(broken)


FAKE_LLAMA = '''
import json, os
_replies = json.load(open(os.environ["FAKE_LLM_REPLIES"]))
_seen = []
def llama_supports_gpu_offload():
    return False
__version__ = "fake"
class Llama:
    def __init__(self, model_path, n_ctx, n_gpu_layers, seed, verbose):
        assert model_path.endswith(".gguf")
    def create_chat_completion(self, messages, **kw):
        _seen.append(messages)
        json.dump([m["content"] for m in messages], open(os.environ["FAKE_LLM_SEEN"], "w"))
        text = _replies[min(len(_seen) - 1, len(_replies) - 1)]
        for i in range(0, len(text), 9):
            yield {"choices": [{"delta": {"content": text[i:i + 9]}}]}
'''
GOOD_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 200">
  <g id="background"><rect x="0" y="0" width="400" height="200" rx="16" fill="#1f4e8c"/></g>
  <g id="text"><text x="30" y="120" font-family="Arial, Helvetica, sans-serif" font-size="48" fill="#ffffff">Gallery 3</text></g>
</svg>"""


def test_text_to_svg_repairs_then_writes(tmp_path):
    fake = tmp_path / "fake"
    fake.mkdir()
    (fake / "llama_cpp.py").write_text(textwrap.dedent(FAKE_LLAMA))
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "qwen2.5-coder-7b-instruct-q4_k_m.gguf").write_bytes(b"GGUF")
    broken = GOOD_SVG.replace(' viewBox="0 0 400 200"', "").replace('<rect x="0"', '<path d="L 0 0"/><rect x="0"')
    (tmp_path / "replies.json").write_text(json.dumps([f"```svg\n{broken}\n```", f"Sure:\n```svg\n{GOOD_SVG}\n```"]))
    job = tmp_path / "job"
    spec = {"job_dir": str(job), "step_dir": str(job / "steps" / "draw"), "inputs": {}, "outputs": {},
            "params": {"prompt": "A blue sign saying Gallery 3", "model": "qwen25-coder-7b", "attempts": 3, "ratio": "auto",
                       "width_mm": 300, "height_mm": 150, "max_tokens": 64},
            "models": {"qwen25-coder-7b": str(tmp_path / "m")}}
    ev = run(sys.executable, "text_to_svg", spec, tmp_path,
             env={"PYTHONPATH": str(fake), "FAKE_LLM_REPLIES": str(tmp_path / "replies.json"), "FAKE_LLM_SEEN": str(tmp_path / "seen.json")})
    svg = Path(outputs(ev)["svg_path"])
    text = svg.read_text()
    assert text.startswith('<?xml version="1.0"') and 'width="300mm"' in text and ">Gallery 3</text>" in text
    metrics = {e["key"]: e["value"] for e in ev if e["type"] == "metric"}
    assert metrics["attempts"] == 2 and metrics["groups"] == 2
    seen = json.loads((tmp_path / "seen.json").read_text())
    assert "viewBox" in seen[-1] and "line" not in seen[-1][:0]   # the repair request names the problem


# ----------------------------------------------------------------------------- pipelines
def test_new_pipelines_shape(tmp_path):
    ply = tmp_path / "s.ply"
    _load("_splat").write_ply(ply, gaussians(10))
    mesh = tmp_path / "m.ply"
    mesh.write_text("ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\n"
                    "element face 1\nproperty list uchar int vertex_indices\nend_header\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n")
    assert classify(ply) == "splat" and classify(mesh) == "mesh"
    ex = CATALOG["exhibit_package"]
    prm = ex.resolve_params({})
    assert [s.adapter for s in ex.build({"model": [str(ply)]}, prm)] == ["splat_finish", "exhibit_package"]
    assert [s.adapter for s in ex.build({"model": [str(mesh)]}, prm)] == ["scan_optimise", "exhibit_package"]
    assert [s.adapter for s in ex.build({"model": [str(mesh)]}, ex.resolve_params({"prepare": False}))] == ["exhibit_package"]
    ex.validate({"model": [str(ply)]}, prm)
    ar = CATALOG["archive"]
    other = tmp_path / "notes.xyz"
    other.write_text("x")
    ar.validate({"files": [str(other), str(ply)]}, ar.resolve_params({}))       # "any" input takes every file
    with pytest.raises(StepError):
        CATALOG["splat_finish"].validate({"splat": [str(mesh)]}, {})
    ph = CATALOG["photos_to_splat"]
    for bg, env, req in (("keep", None, []), ("backdrop", "sfm", []), ("ai", "segment", [("segment", ["isnet-general"])])):
        p = ph.resolve_params({"background": bg})
        steps = ph.build({}, p)
        mask = [s for s in steps if s.id == "mask"]
        assert (mask[0].backend if mask else None) == env
        assert [r for r in ph.requirements({}, p) if r[0] == "segment"] == req
    assert {p.workspace for p in CATALOG.values()} >= {"exhibit", "graphics"}


# ----------------------------------------------------------------------------- real environments
def coloured_sphere(path: Path, cad_py: Path) -> None:
    code = ("import numpy as np, trimesh, sys\nm = trimesh.creation.icosphere(subdivisions=5)\n"
            "v = m.vertices; m.vertices = v * (1 + 0.05*np.sin(10*v[:, :1])*np.sin(10*v[:, 1:2]))\n"
            "c = np.zeros((len(v), 4), np.uint8); c[:, 3] = 255; c[:, 0] = (v[:, 0] > 0) * 220 + 20; c[:, 2] = 200\n"
            "m.visual = trimesh.visual.ColorVisuals(m, vertex_colors=c); m.export(sys.argv[1])\n")
    subprocess.run([str(cad_py), "-c", code, str(path)], check=True)


@needs_cad
def test_scan_optimise_makes_light_glbs(tmp_path):
    src = tmp_path / "scan.ply"
    coloured_sphere(src, CAD_PY)
    for draco in (False, True):
        job = tmp_path / f"job{int(draco)}"
        spec = {"job_dir": str(job), "step_dir": str(job / "s"), "inputs": {"mesh": [str(src)]}, "outputs": {},
                "params": {"preset": "custom", "triangles": 1500, "texture_size": 512, "image_format": "webp" if draco else "jpeg",
                           "draco": draco, "lods": 2, "normal_map": True}}
        ev = run(CAD_PY, "scan_optimise", spec, tmp_path)
        glbs = [Path(a["path"]) for a in arts(ev, "mesh")]
        assert len(glbs) == 3 and all(g.read_bytes()[:4] == b"glTF" for g in glbs)
        doc = json.loads(glbs[0].read_bytes()[20:20 + struct.unpack_from("<I", glbs[0].read_bytes(), 12)[0]])
        assert "normalTexture" in doc["materials"][0] and doc["materials"][0]["pbrMetallicRoughness"]["metallicFactor"] == 0
        assert ("KHR_draco_mesh_compression" in doc.get("extensionsRequired", [])) == draco
        rep = json.loads((job / "optimised" / "optimise_report.json").read_text())
        assert [l["triangles"] for l in rep["lods"]][0] <= 1600 and rep["lods"][1]["triangles"] < rep["lods"][0]["triangles"]
        assert rep["lods"][0]["atlas_coverage"] > 0.3 and outputs(ev)["transform"][0][0] == 1.0


@needs_cad
def test_splat_finish_exhibit_and_archive(tmp_path):
    sp = _load("_splat")
    rng = np.random.default_rng(5)
    g = gaussians(5500)
    g["means"][:3500] = (rng.normal(size=(3500, 3)) * 0.2 + [0, 0, 0.7]).astype(np.float32)
    g["means"][3500:5000] = np.c_[rng.uniform(-0.9, 0.9, (1500, 2)), rng.normal(0, 0.003, 1500)].astype(np.float32)  # a table
    g["means"][5000:] = rng.uniform(-6, 6, (500, 3)).astype(np.float32)
    src = tmp_path / "capture" / "scene.ply"
    src.parent.mkdir()
    sp.write_ply(src, g)
    (src.parent / "cameras.json").write_text("[]")
    job = tmp_path / "fin"
    ev = run(CAD_PY, "splat_finish", {"job_dir": str(job), "step_dir": str(job / "s"), "inputs": {"splat": [str(src)]},
                                      "outputs": {}, "params": {"floaters": "normal", "crop": "auto", "remove_plane": True, "spz": True},
                                      "input_meta": {str(src): {"up": "+Y"}}}, tmp_path)
    out = outputs(ev)
    clean, spz = Path(out["splat_path"]), Path(out["spz_path"])
    n_clean = sp.count(sp.load(clean))
    report = json.loads((job / "finished" / "finish_report.json").read_text())
    removed = {f["filter"]: f["removed"] for f in report["filters"]}
    assert removed["plane"] >= 1400 and removed["floaters"] + removed.get("crop", 0) >= 450, removed
    assert 3000 < n_clean < 3700 and (job / "finished" / "cameras.json").exists()
    assert all(a.get("up") == "+Y" for a in arts(ev, "splat"))
    assert spz.stat().st_size < src.stat().st_size / 5 and sp.count(sp.load(spz)) == n_clean
    # exhibit from the SPZ, with a hotspot and narration
    wav = tmp_path / "intro.hi.wav"
    wav.write_bytes(b"RIFF" + struct.pack("<I", 36) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, 8000, 16000, 2, 16) + b"data" + struct.pack("<I", 0))
    ann = {"up": "+Y", "hotspots": [{"id": "h1", "position": [0, 0.2, 0], "normal": [0, 1, 0], "view": None,
                                     "title": {"en": "Top", "kn": "ಮೇಲೆ"}, "text": {"en": "</script><b>x</b>"}, "audio": {}}]}
    ej = tmp_path / "ex"
    ev = run(CAD_PY, "exhibit_package", {"job_dir": str(ej), "step_dir": str(ej / "s"), "inputs": {"model": [str(spz)], "audio": [str(wav)]},
                                         "outputs": {}, "annotations": {str(spz): ann}, "app_version": "2.0.0",
                                         "params": {"title_en": "Test object", "title_kn": "ಪರೀಕ್ಷೆ", "languages": "en+hi+kn",
                                                    "default_language": "en", "single_file": True, "zip": True}}, tmp_path)
    o = outputs(ev)
    html = Path(o["exhibit_html"]).read_text()
    folder = Path(o["exhibit_dir"])
    data = json.loads((folder / "exhibit.json").read_text())
    assert data["format"] == "openlift-exhibit/1" and data["model"]["type"] == "splat" and data["narration"] == {"hi": "audio/intro.hi.wav"}
    assert data["hotspots"][0]["title"]["kn"] == "ಮೇಲೆ" and data["languages"] == ["en", "hi", "kn"]
    assert 'id="asset:assets/scene.spz"' in html and 'id="asset:audio/intro.hi.wav"' in html
    assert "<\\/script><b>" in html and "</script><b>x" not in html          # text cannot break out of the data block
    assert (folder / "index.html").exists() and (folder / "serve.py").exists() and (folder / "assets" / "scene.spz").exists()
    with zipfile.ZipFile(o["exhibit_zip"]) as z:
        assert {f"{folder.name}/exhibit.json", f"{folder.name}/index.html"} <= set(z.namelist())
    # archive the cleaned splat with the job that made it
    aj = tmp_path / "arc"
    source_job = {"id": "20261218-000000-photos_to_splat-abcdef", "title": "Photos → splat · capture", "pipeline": "photos_to_splat",
                  "status": "succeeded", "inputs": {"media": [str(src.parent)]}, "params": {"quality": "preview"},
                  "steps": [{"title": "Train splat (gsplat)", "backend": "gsplat", "status": "succeeded", "metrics": {"psnr": 30.1},
                             "started": 1.0, "ended": 61.0}],
                  "provenance": {"app": "2.0.0", "seconds": 60, "hardware": {"gpu": "Test GPU", "vram_gb": 16},
                                 "engines": {"gsplat": {"title": "gsplat", "recipe": "abc", "sources": {}, "models": {}, "licence": "foss"}}}}
    ev = run(CAD_PY, "archive_package", {"job_dir": str(aj), "step_dir": str(aj / "s"), "inputs": {"files": [str(clean)]},
                                         "outputs": {}, "source_jobs": [source_job], "input_meta": {str(clean): {"up": "+Y", "label": "Cleaned splat"}},
                                         "app_version": "2.0.0",
                                         "params": {"title": "Test object", "identifier": "VITM-T-1", "institution": "VITM", "zip": True}}, tmp_path)
    bag = Path(outputs(ev)["bag_dir"])
    assert (bag / "bagit.txt").read_text().startswith("BagIt-Version: 1.0")
    info = (bag / "bag-info.txt").read_text()
    assert "External-Identifier: VITM-T-1" in info and "Source-Organization: VITM" in info
    lines = (bag / "manifest-sha256.txt").read_text().splitlines()
    payload = sorted(p for p in (bag / "data").rglob("*") if p.is_file())
    assert len(lines) == len(payload) >= 6
    octets = sum(p.stat().st_size for p in payload)
    assert f"Payload-Oxum: {octets}.{len(payload)}" in info
    for line in lines:
        digest, rel = line.split("  ", 1)
        assert hashlib.sha256((bag / rel).read_bytes()).hexdigest() == digest
    meta = json.loads((bag / "data" / "metadata.json").read_text())
    para = json.loads((bag / "data" / "paradata.json").read_text())
    assert meta["dc:identifier"] == "VITM-T-1" and para["jobs"][0]["steps"][0]["seconds"] == 60.0
    report = (bag / "data" / "report.html").read_text()
    assert "Test object" in report and "data:image/png;base64," in report and "Train splat (gsplat)" in report


@needs_vec
def test_image_to_svg_traces_editable_shapes(tmp_path):
    src = tmp_path / "logo.png"
    subprocess.run([str(VEC_PY), "-c", "from PIL import Image, ImageDraw; import sys\n"
                    "img = Image.new('RGB', (300, 200), 'white'); d = ImageDraw.Draw(img)\n"
                    "d.ellipse((20, 20, 140, 140), fill=(220, 40, 40)); d.rectangle((170, 40, 280, 180), fill=(30, 90, 200))\n"
                    "img.save(sys.argv[1])", str(src)], check=True)
    job = tmp_path / "j"
    ev = run(VEC_PY, "image_to_svg", {"job_dir": str(job), "step_dir": str(job / "s"), "inputs": {"image": [str(src)]},
                                      "outputs": {}, "params": {"preset": "logo", "width_mm": 90}}, tmp_path)
    svg = Path(outputs(ev)["svg_path"]).read_text()
    assert svg.count("<path") >= 3 and 'width="90mm"' in svg and "viewBox" in svg and "<script" not in svg
    fills = {f.upper() for f in __import__("re").findall(r'fill="(#[0-9A-Fa-f]{6})"', svg)}
    assert any(f.startswith("#D") or f.startswith("#DC") for f in fills) and len(fills) >= 3


# ----------------------------------------------------------------------------- batch digitisation
class FakeJob:
    def __init__(self, jid, pipeline, inputs, params):
        self.id, self.pipeline, self.inputs, self.params = jid, pipeline, inputs, params
        self.status, self.error, self.artifacts, self.outputs, self.job_dir = "queued", None, [], {}, ""


class FakeEngine:
    def __init__(self):
        self.pipelines = CATALOG
        self.jobs: dict[str, FakeJob] = {}

    def submit_pipeline(self, pid, inputs, params):
        self.pipelines[pid].resolve_params(params)
        j = FakeJob(f"j{len(self.jobs) + 1}", pid, inputs, params)
        self.jobs[j.id] = j
        return j


def test_batch_watches_a_folder(tmp_path):
    from openlift_worker.batch import BatchService
    from openlift_worker.paths import AppPaths
    eng = FakeEngine()
    svc = BatchService(AppPaths(tmp_path / "data"), eng, interval=999)
    watch = tmp_path / "Objects"
    (watch / "VITM-0001").mkdir(parents=True)
    (watch / "_skip").mkdir()
    for i in range(4):
        (watch / "VITM-0001" / f"p{i}.jpg").write_bytes(b"\xff\xd8x" * 10)
    (watch / "empty-one").mkdir()
    csvf = tmp_path / "meta.csv"
    csvf.write_text("folder,title,identifier,date\nVITM-0001,Bronze lamp,VITM-0001,c. 1700\n")
    with pytest.raises(ValueError):
        svc.set_config({"enabled": True, "folder": str(tmp_path / "missing")})
    with pytest.raises(ValueError):
        svc.set_config({"enabled": True, "folder": str(watch), "pipeline": "text_to_cad"})
    svc.set_config({"enabled": True, "folder": str(watch), "metadata_csv": str(csvf), "stable_seconds": 5,
                    "archive_params": {"institution": "VITM"}})
    svc.scan()
    objs = {o["name"]: o for o in svc.objects()}
    assert set(objs) == {"VITM-0001", "empty-one"} and objs["VITM-0001"]["status"] == "waiting" and not eng.jobs
    old = time.time() - 60
    for f in (watch / "VITM-0001").iterdir():
        os.utime(f, (old, old))
    svc.scan()                       # signature changed (mtime) → waits one more pass
    svc.scan()
    o = {o["name"]: o for o in svc.objects()}["VITM-0001"]
    assert o["status"] == "processing" and eng.jobs[o["job_id"]].inputs == {"media": [str(watch / "VITM-0001")]}
    job = eng.jobs[o["job_id"]]
    result = tmp_path / "scene.ply"
    result.write_bytes(b"ply")
    job.status, job.artifacts = "succeeded", [{"kind": "splat", "path": str(result)}, {"kind": "splat", "path": str(result), "preview": True}]
    svc.scan()
    o = {o["name"]: o for o in svc.objects()}["VITM-0001"]
    arch = eng.jobs[o["archive_job_id"]]
    assert o["status"] == "archiving" and arch.pipeline == "archive" and arch.inputs == {"files": [str(result)]}
    assert arch.params["title"] == "Bronze lamp" and arch.params["date"] == "c. 1700" and arch.params["institution"] == "VITM"
    bag = tmp_path / "bag"
    (bag / "data").mkdir(parents=True)
    (bag / "data" / "report.html").write_text("<html>")
    (bag / "bagit.txt").write_text("BagIt-Version: 1.0\n")
    arch.status, arch.outputs = "succeeded", {"bag_dir": str(bag), "report_path": str(bag / "data" / "report.html")}
    svc.scan()
    o = {o["name"]: o for o in svc.objects()}["VITM-0001"]
    assert o["status"] == "done" and o["report"] == str(watch / "OpenLift results" / "VITM-0001" / "data" / "report.html")
    assert (watch / "OpenLift results" / "VITM-0001" / "bagit.txt").exists()
    (watch / "VITM-0001" / "p9.jpg").write_bytes(b"\xff\xd8new")
    svc.scan()
    assert {o["name"]: o for o in svc.objects()}["VITM-0001"]["status"] == "changed"
    svc.retry("VITM-0001")
    assert {o["name"]: o for o in svc.objects()}["VITM-0001"]["status"] == "waiting"
    svc.forget("VITM-0001")
    assert "VITM-0001" not in {o["name"] for o in svc.objects()}


# ----------------------------------------------------------------------------- API: annotations, batch, context
def test_annotations_batch_and_adapter_context_api(tmp_path):
    import shutil as _sh
    from fastapi.testclient import TestClient
    from openlift_worker.jobs import Job
    from openlift_worker.server import build_context, create_app, spec_extras
    ctx = build_context(tmp_path / "data", ADAPTERS, "t0ken", uv=_sh.which("uv"), start_engine=False)
    hdr = {"X-OpenLift-Token": "t0ken"}
    model = tmp_path / "obj.glb"
    model.write_bytes(b"glTF")
    with TestClient(create_app(ctx)) as c:
        assert c.get(f"/api/annotations?path={model}", headers=hdr).json()["data"] == {}
        body = {"path": str(model), "data": {"up": "+Z", "scale_mm_per_unit": 25.4, "hotspots": [
            {"id": "a", "position": [1, 2, 3], "normal": [0, 0, 1], "title": {"en": "A", "fr": "no"}, "text": {}, "audio": {}}]}}
        saved = c.put("/api/annotations", json=body, headers=hdr).json()["data"]
        assert saved["up"] == "+Z" and saved["hotspots"][0]["title"] == {"en": "A"}
        assert c.get(f"/api/annotations?path={model}", headers=hdr).json()["data"] == saved
        assert c.put("/api/annotations", json={"path": str(tmp_path / "nope.glb"), "data": {}}, headers=hdr).status_code == 400
        assert c.put("/api/annotations", json={"path": "relative.glb", "data": {}}, headers=hdr).status_code == 400
        st = c.get("/api/batch", headers=hdr).json()
        assert st["config"]["enabled"] is False and st["objects"] == []
        assert c.put("/api/batch/config", json={"enabled": True, "folder": str(tmp_path / "missing")}, headers=hdr).status_code == 400
        (tmp_path / "w").mkdir()
        assert c.put("/api/batch/config", json={"enabled": True, "folder": str(tmp_path / "w")}, headers=hdr).json()["config"]["enabled"]
        assert c.post("/api/batch/objects/none/retry", headers=hdr).status_code == 404
        svg = tmp_path / "x.svg"
        svg.write_text('<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>')
        r = c.get(f"/api/files?path={svg}", headers=hdr)
        assert r.status_code == 200 and "sandbox" in r.headers["content-security-policy"]
    # what adapters receive: annotations of their inputs, where inputs came from, and source jobs for archives
    made = Job(id="j1", kind="pipeline", pipeline="photos_to_splat", title="t", inputs={}, params={}, steps=[], job_dir=str(tmp_path),
               status="succeeded", artifacts=[{"kind": "mesh", "path": str(model), "label": "Mesh from splat", "up": "+Y"}])
    ctx.engine.jobs[made.id] = made
    arch = Job(id="j2", kind="pipeline", pipeline="archive", title="a", inputs={"files": [str(model)]}, params={}, steps=[], job_dir="")
    ex = spec_extras(ctx.library, ctx.engine, arch)
    assert ex["annotations"][str(model)]["scale_mm_per_unit"] == 25.4
    assert ex["input_meta"][str(model)] == {"kind": "mesh", "label": "Mesh from splat", "up": "+Y"}
    assert [j["id"] for j in ex["source_jobs"]] == ["j1"] and ex["app_version"]
    other = Job(id="j3", kind="pipeline", pipeline="exhibit_package", title="e", inputs={"model": str(model)}, params={}, steps=[], job_dir="")
    assert "source_jobs" not in spec_extras(ctx.library, ctx.engine, other)
