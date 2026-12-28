"""Every tool in the catalogue against the engines, models and adapters it names, in every setting; and the worker's share of
the 2.7 interface (painted parts, motions and scenes in the Library, one copy of shared weights)."""
from __future__ import annotations

import base64
import json
import re
import struct
import zlib
from pathlib import Path

import pytest

from openlift_worker.envs import EnvManager, Reporter
from openlift_worker.jobs import StepError
from openlift_worker.manifest import load_manifests
from openlift_worker.models import ModelManager
from openlift_worker.pipelines import CATALOG, LLM_CHOICES
from openlift_worker.procs import ProcessFailed
from openlift_worker.settings import SettingsStore

from conftest import ADAPTERS, ROOT
from test_layers import manifest
from test_server import client, h  # noqa: F401  (client is a fixture)

M = load_manifests()


def settings(p):
    """The defaults, then every value of every choice and switch, one at a time."""
    yield {}
    for prm in p.params:
        if prm.type == "choice":
            yield from ({prm.id: c["value"]} for c in prm.choices)
        elif prm.type == "bool":
            yield {prm.id: not prm.default}


@pytest.mark.parametrize("tool", sorted(CATALOG))
def test_every_setting_finds_its_engine_models_and_adapter(tool):
    p = CATALOG[tool]
    words = {k: v for k, v in {"prompt": "a brass lamp", "pick": "the lamp"}.items() if any(x.id == k for x in p.params)}
    given = {i.id: (["/x/a.png"] if i.multiple else "/x/a.png") for i in p.inputs if i.required}
    every = {i.id: (["/x/a.png"] if i.multiple else "/x/a.png") for i in p.inputs}
    for s in settings(p):
        for inputs, extra in ((given, {}), (given, words), (every, words)):
            params = p.resolve_params({**extra, **s})
            steps = p.build(inputs, params)
            assert steps, (tool, s)
            for st in steps:
                assert st.backend in M, (tool, s, st.backend)
                assert (ADAPTERS / f"{st.adapter}.py").is_file(), (tool, st.adapter)
                known = {m.id for m in M[st.backend].models}
                named = {q for m in [*st.models, *st.optional] for q in m.split("|")}
                assert named <= known, (tool, s, st.backend, named - known)
            for backend, models in p.requirements(inputs, params):
                assert backend in M and {q for m in models for q in m.split("|")} <= {m.id for m in M[backend].models}, (tool, s, backend)
            # nothing runs that the check before the start did not ask for
            assert {st.backend for st in steps} <= {b for b, _ in p.requirements(inputs, params)}, (tool, s)


def test_every_setting_can_be_seen():
    for p in CATALOG.values():
        ids = {x.id: x for x in p.params}
        assert len(ids) == len(p.params), p.id
        for x in p.params:
            for other, allowed in (x.visible_if or {}).items():
                assert other in ids, (p.id, x.id, other)
                if ids[other].type == "choice" and other != "language":
                    assert set(map(str, allowed)) <= {str(c["value"]) for c in ids[other].choices}, (p.id, x.id, other)
        for i in p.inputs:
            assert not i.paint or i.paint in {j.id for j in p.inputs}, (p.id, i.id)


def test_choices_accept_numbers_as_a_browser_sends_them():
    p = CATALOG["text_to_image"]
    assert p.resolve_params(json.loads('{"megapixels": 1}'))["megapixels"] == 1.0            # JavaScript writes 1.0 as 1
    assert p.resolve_params({"megapixels": "1"})["megapixels"] == 1.0
    assert p.resolve_params({"upscale": 2.0})["upscale"] == 2
    for bad in (3, True, "x"):
        with pytest.raises(StepError, match="is not one of"):
            p.resolve_params({"megapixels": bad})


def steps_of(tool, inputs=None, **params):
    p = CATALOG[tool]
    return [(s.backend, s.adapter) for s in p.build(inputs or {}, p.resolve_params(params))]


def test_the_ways_to_3d():
    img = {"image": "/x/a.png"}
    for tool in ("image_to_mesh", "image_to_mesh_tripo", "image_to_splat", "image_to_mesh_pixal", "image_to_mesh_hunyuan", "image_to_parts"):
        assert ("diffusion", "object_cutout") not in steps_of(tool, img), tool
        assert steps_of(tool, img, pick="the lamp")[0] == ("diffusion", "object_cutout"), tool     # a named object is cut out first
    assert steps_of("text_to_3d", prompt="a lamp") == [("diffusion", "image_generate"), ("trellis2", "trellis2_mesh")]
    assert steps_of("text_to_3d", prompt="a lamp", maker="hunyuan3d", texture="trellis2", export_cad=True, enhance=True) == [
        ("llm", "enhance_prompt"), ("diffusion", "image_generate"), ("hunyuan3d", "hunyuan3d_mesh"), ("trellis2", "trellis2_texture"), ("cad", "mesh_to_cad")]
    assert steps_of("text_to_3d", prompt="a lamp", maker="triposplat", export_cad=True) == [("diffusion", "image_generate"), ("triposplat", "triposplat_run")]
    paint = CATALOG["text_to_3d"].build({}, CATALOG["text_to_3d"].resolve_params({"prompt": "a guard", "subject": "figure"}))[0]
    assert paint.params["for_3d"] == "figure" and paint.params["ratio"] == "2:3" and paint.params["variants"] == 1
    # a picture is given depth as it is; words are painted first, and only then is a model for 360° pictures needed
    assert steps_of("picture_to_scene", img) == [("diffusion", "picture_to_scene")]
    assert [a for _, a in steps_of("picture_to_scene", prompt="a cave")] == ["image_generate", "image_upscale", "picture_to_scene"]
    with pytest.raises(StepError, match="describe the place"):
        CATALOG["picture_to_scene"].validate({}, CATALOG["picture_to_scene"].resolve_params({}))


def test_the_improver_is_always_optional():
    for p in CATALOG.values():
        if not p.enhance:
            continue
        kinds = {c["value"] for c in next(x for x in CATALOG["improve_prompt"].params if x.id == "enhance_kind").choices}
        assert p.enhance in kinds, p.id
        param = next((x for x in p.params if x.id == "enhance"), None)
        if param is not None:
            assert param.default is False and not param.auto_on, p.id  # nothing switches it on but the user
        params = p.resolve_params({"prompt": "a lamp", "enhance": False})
        assert all(s.adapter != "enhance_prompt" for s in p.build({}, params)), p.id
    # drawing with OmniSVG does not take the drawing model for a writing model
    s = CATALOG["text_to_svg"].build({}, CATALOG["text_to_svg"].resolve_params({"prompt": "a leaf", "model": "omnisvg", "enhance": True}))
    assert [x.adapter for x in s] == ["enhance_prompt", "omnisvg_draw"] and s[0].params["llm_model"] in {c["value"] for c in LLM_CHOICES}


def test_layered_engines_fit_their_base():
    for m in M.values():
        if m.base:
            assert m.base in M and M[m.base].python == m.python and not M[m.base].base, m.id
            assert set(m.platforms) <= set(M[m.base].platforms), m.id
            for s in m.steps:
                assert s.type != "pip" or s.no_deps, f"{m.id}: would install its own copy of the base's packages"


# ----------------------------------------------------------------------------- weights kept once
def test_two_engines_share_one_downloaded_file(paths, tmp_path):
    store = SettingsStore(paths)
    mm = ModelManager(paths, store, EnvManager(paths, store), tmp_path)
    spec = {"id": "w", "title": "Weights", "kind": "url", "url": "http://x/w.pth", "sha256": "ab" * 32, "size_gb": 0.1}
    a, b = manifest("one", models=[spec]), manifest("two", models=[spec])
    other = manifest("three", models=[{**spec, "sha256": "cd" * 32}])
    folder = paths.models / "files" / "one" / "w"
    folder.mkdir(parents=True)
    (folder / "w.pth").write_bytes(b"x")
    mm._state[mm.key("one", "w")] = {"status": "ready", "kind": "url", "path": str(folder), "sha256": "ab" * 32, "bytes": 1}
    assert mm.status(b, b.models[0]) == {"state": "ready", "completed_at": None, "bytes": 1, "commit": None, "shared_with": "one/w"}
    assert mm.snapshot_path("two", "w") == str(folder)
    assert mm.status(other, other.models[0])["state"] == "missing"          # another file, even from the same address
    mm.remove(a, a.models[0])
    assert (folder / "w.pth").exists() and mm.status(b, b.models[0])["state"] == "ready"      # still in use
    mm.remove(b, b.models[0])
    assert not folder.exists()


def test_an_optional_step_may_fail(paths):
    store = SettingsStore(paths)
    envs = EnvManager(paths, store)
    broken = {"type": "python", "title": "Compile a helper", "code": "raise SystemExit('no compiler')"}
    lines: list[str] = []
    m = manifest("opt", steps=[{**broken, "optional": True}])
    envs.install(m, Reporter(log=lines.append))
    assert envs.status(m)["state"] == "installed" and any("Compile a helper did not work here" in x for x in lines)
    with pytest.raises(ProcessFailed, match="no compiler"):
        envs.install(manifest("must", steps=[broken]), Reporter())
    # saying "not optional" changes nothing for engines that are installed already
    assert envs.fingerprint(manifest("f", steps=[broken])) == envs.fingerprint(manifest("f", steps=[{**broken, "optional": False}]))


# ----------------------------------------------------------------------------- the interface's helpers
def png(w=2, hgt=2) -> bytes:
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, hgt, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"".join(b"\0" + b"\xff" * w for _ in range(hgt)))) + chunk(b"IEND", b""))


def test_painted_parts_are_kept_once(client):  # noqa: F811
    url = "data:image/png;base64," + base64.b64encode(png()).decode()
    a = client.post("/api/painted", headers=h(), json={"data_url": url}).json()["path"]
    b = client.post("/api/painted", headers=h(), json={"data_url": url}).json()["path"]
    assert a == b and Path(a).read_bytes() == png() and Path(a).parent == client.ctx.paths.root / "painted"
    assert client.get("/api/files", params={"path": a}, headers=h()).status_code == 200
    for bad in ("data:image/png;base64,AAAA", "data:image/svg+xml;base64,AAAA", "", "data:image/png;base64,%%%"):
        assert client.post("/api/painted", headers=h(), json={"data_url": bad}).status_code == 400
    assert client.post("/api/painted", json={"data_url": url}).status_code == 401


def test_library_knows_motions_scenes_and_originals(paths, tmp_path):
    from openlift_worker.library import Library, kind_of
    assert kind_of("walk.bvh") == "motion"
    d = tmp_path / "job"
    d.mkdir()
    for n in ("a.png", "w.bvh", "s.ply"):
        (d / n).write_bytes(b"x")
    job = {"id": "j", "kind": "pipeline", "job_dir": str(d), "status": "succeeded", "artifacts": [
        {"path": str(d / "a.png"), "kind": "image", "before": "/x/a.png"}, {"path": str(d / "w.bvh"), "kind": "motion"},
        {"path": str(d / "s.ply"), "kind": "splat", "up": "+Y", "inside": True}, {"path": str(d), "kind": "storyboard"}]}
    got = {e["name"]: e for e in Library(paths).list([job])}
    assert set(got) == {"a.png", "w.bvh", "s.ply"}                          # a folder is not a library item
    assert got["a.png"]["before"] == "/x/a.png" and got["s.ply"]["inside"] is True and "inside" not in got["w.bvh"]
    assert got["w.bvh"]["kind"] == "motion"


def test_motion_files_reach_the_viewer(client, tmp_path):  # noqa: F811
    f = tmp_path / "w.bvh"
    f.write_text("HIERARCHY\n")
    assert client.get("/api/files", params={"path": str(f)}, headers=h()).text == "HIERARCHY\n"


def test_the_interface_knows_every_workspace_and_section():
    ui = (ROOT / "ui" / "src" / "components")
    common, engines = (ui / "common.tsx").read_text("utf-8"), (ui / "EnginesPage.tsx").read_text("utf-8")
    for p in CATALOG.values():
        assert f'id: "{p.workspace}", label:' in common, f"{p.id}: workspace {p.workspace} is not shown anywhere"
        icon = (ui / "Icon.tsx").read_text("utf-8")
        assert f"\n  {p.icon}: \"" in icon, f"{p.id}: no icon {p.icon}"
    listed = engines[engines.index("const CATEGORY"):engines.index("const FILTERS")]
    for m in M.values():
        assert f"{m.category}:" in listed or f'"{m.category}":' in listed, f"{m.id}: section {m.category} is not shown"


def test_gpu_smoke_script_uses_real_options_and_fetches_what_it_needs():
    """scripts/gpu_smoke_test.sh cannot run here; a wrong option name or a model nobody downloads would only show on a GPU PC."""
    text = (ROOT / "scripts" / "gpu_smoke_test.sh").read_text("utf-8").replace("\\\n", " ")
    fetched: dict[str, set] = {}
    for backend, more in re.findall(r"\bensure ([a-z0-9]+)((?: [a-z0-9][a-z0-9.-]+)*)", text):
        assert backend in M, backend
        assert set(more.split()) <= {m.id for m in M[backend].models}, (backend, more)
        fetched.setdefault(backend, {m.id for m in M[backend].models if m.required or m.default}).update(more.split())
    n = 0
    for label, tool, rest in re.findall(r'\brun "([^"]*)" ([a-z0-9_]+)([^\n]*)', text):
        if tool not in CATALOG:
            continue
        n += 1
        t = CATALOG[tool]
        given = re.findall(r'-i "?([a-z_]+)=', rest)
        assert set(given) <= {i.id for i in t.inputs}, (label, given)
        params = {}
        for a, b, c in re.findall(r"-p (?:\$?[\"']([a-z_0-9]+)=([^\"']*)|([a-z_0-9]+=[^ ;]*))", rest):
            k, v = (a, b) if a else c.split("=", 1)
            assert k in {p.id for p in t.params}, (label, k)
            if "$" not in v:
                params[k] = v
        inputs = {i.id: (["/x.png"] if i.multiple else "/x.png") for i in t.inputs if i.id in given}
        for st in t.build(inputs, t.resolve_params(params)):
            for m in st.models:
                assert set(m.split("|")) & fetched.get(st.backend, set()), f"{label}: nobody downloads {st.backend}/{m}"
    assert n > 60


def test_engines_built_on_non_commercial_parts_say_so():
    """nvdiffrast, diso and the like allow non-commercial use only, whichever engine runs them."""
    for e in M.values():
        parts = [u.name for u in e.upstream if re.search(r"non-commercial|BY-NC|NVIDIA Source Code", u.license or "", re.I)]
        if parts:
            assert e.licence_class in ("non-commercial", "restricted"), (e.id, parts)
            assert re.search("non-commercial", e.license_notes or "", re.I), e.id
    # used at run time through the engine they are built on, checked in the pinned sources
    assert M["trellis2"].licence_class == M["pixal3d"].licence_class == M["triposg"].licence_class == "non-commercial"
    assert all(e.non_commercial == (e.licence_class == "non-commercial") for e in M.values())


def test_what_the_app_says_was_tested_was_tested():
    """‘Tested on …’ needs a recorded run: what was made, how long it took, and with which tool."""
    for e in M.values():
        v = e.validation
        assert (v.status == "validated") == bool(v.runs), e.id
        if v.runs:
            assert v.hardware and v.date and v.tiers, e.id
        for r in v.runs:
            assert r["what"] and r["seconds"] > 0 and set(r.get("pipelines", [])) <= set(CATALOG), (e.id, r)
    # new in 2.7, and not run on a GPU by us
    for i in ("diffusion", "kimodo", "pixal3d", "hunyuan3d", "partcrafter", "pose"):
        assert M[i].validation.status == "untested", i



def test_a_video_from_pictures_of_things(tmp_path):
    from openlift_worker.jobs import StepError
    t = CATALOG["text_to_video"]
    pics = []
    for k in range(4):
        (tmp_path / f"{k}.png").write_bytes(b"x")
        pics.append(str(tmp_path / f"{k}.png"))
    params = t.resolve_params({"prompt": "the toy train goes round the track"})
    steps = t.build({"references": pics[:2]}, params)
    assert [s.adapter for s in steps] == ["image_edit", "video_generate"]
    assert steps[0].params["input_key"] == "references" and steps[0].params["as_first_frame"] and steps[0].params["variants"] == 1
    with pytest.raises(StepError, match="not both"):
        t._validate({"references": pics[:1], "image": pics[3]}, params)
    with pytest.raises(StepError, match="three"):
        t._validate({"references": pics}, params)
    with pytest.raises(StepError, match="Describe"):
        t._validate({"references": pics[:1]}, t.resolve_params({}))
    assert [s.adapter for s in t.build({}, params)][-1] == "video_generate"
