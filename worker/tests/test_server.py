from __future__ import annotations

import shutil

import pytest
from fastapi.testclient import TestClient

from openlift_worker.server import build_context, create_app

from conftest import ADAPTERS

TOKEN = "t0k3n"


@pytest.fixture()
def client(tmp_path):
    ctx = build_context(tmp_path / "data", ADAPTERS, TOKEN, uv=shutil.which("uv"), start_engine=False)
    with TestClient(create_app(ctx)) as c:
        c.ctx = ctx
        yield c


def h():
    return {"X-OpenLift-Token": TOKEN}


def test_token_required(client):
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/pipelines").status_code == 401
    assert client.get("/api/pipelines", headers={"X-OpenLift-Token": "wrong"}).status_code == 401
    assert client.get(f"/api/pipelines?token={TOKEN}").status_code == 200


def test_catalogue_and_backends(client):
    pipes = client.get("/api/pipelines", headers=h()).json()
    ids = {p["id"] for p in pipes}
    assert {"photos_to_splat", "image_to_mesh", "image_to_mesh_tripo", "image_to_splat", "stereo", "video_to_4d",
            "mesh_to_cad", "parametric_cad", "game_ready", "auto_rig"} <= ids
    for p in pipes:
        assert p["missing"], f"{p['id']} should report missing backends on a fresh install"
    backends = client.get("/api/backends", headers=h()).json()
    by_id = {b["id"]: b for b in backends}
    assert by_id["trellis2"]["models"][2]["gated"] is True
    assert by_id["lichtfeld"]["status"]["state"] == "not_configured"
    assert all("fit" in b for b in backends)


def test_settings_hide_token(client):
    r = client.put("/api/settings", headers=h(), json={"hf_token": "hf_secret", "gpu_index": 0, "hf_endpoint": "https://hf-mirror.com/"})
    body = r.json()
    assert r.status_code == 200 and body["hf_token_set"] is True and "hf_token" not in body
    assert body["hf_endpoint"] == "https://hf-mirror.com"
    assert "hf_secret" not in client.get("/api/settings", headers=h()).text
    secrets = client.ctx.paths.secrets_file
    assert oct(secrets.stat().st_mode & 0o777) == "0o600"


def test_job_with_missing_backend_is_rejected_with_reason(client, tmp_path):
    img = tmp_path / "x.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n")
    r = client.post("/api/jobs", headers=h(), json={"pipeline": "image_to_splat", "inputs": {"image": str(img)}, "params": {}})
    assert r.status_code == 409
    assert "TripoSplat" in r.json()["detail"]


def test_check_reports_input_problems(client, tmp_path):
    r = client.post("/api/pipelines/photos_to_splat/check", headers=h(), json={"inputs": {"media": [str(tmp_path)]}})
    assert r.status_code == 200
    assert any("3 overlapping photos" in p for p in r.json()["problems"])
    r = client.post("/api/pipelines/mesh_to_cad/check", headers=h(), json={"inputs": {"mesh": str(tmp_path / "nope.glb")}})
    assert any("not found" in p for p in r.json()["problems"])


def test_file_serving_rules(client, tmp_path):
    ok = tmp_path / "scene.ply"
    ok.write_bytes(b"ply\n")
    bad = tmp_path / "secret.sh"
    bad.write_text("echo hi")
    assert client.get(f"/api/files?path={ok}", headers=h()).status_code == 200
    assert client.get(f"/api/files?path={bad}", headers=h()).status_code == 403
    assert client.get("/api/files?path=relative.ply", headers=h()).status_code == 400
    listing = client.get(f"/api/fs/list?path={tmp_path}", headers=h()).json()
    names = {e["name"]: e["kind"] for e in listing["entries"]}
    assert names["scene.ply"] == "mesh"


def test_system_info(client):
    info = client.get("/api/system", headers=h()).json()
    assert info["platform"] in ("linux", "windows", "macos")
    assert "gpus" in info and "data_dir" in info


def test_pipeline_params_are_unique_and_defaults_resolve():
    from openlift_worker.pipelines import CATALOG
    for p in CATALOG.values():
        ids = [x.id for x in p.params]
        assert len(ids) == len(set(ids)), f"{p.id}: duplicate params"
        resolved = p.resolve_params({})
        assert p.resolve_params(resolved) == resolved, f"{p.id}: resolve_params must be idempotent"
        for st in p.build({}, resolved):
            assert (ADAPTERS / f"{st.adapter}.py").exists(), f"{p.id}: adapter {st.adapter} missing"
        for vis in [x.visible_if for x in p.params if x.visible_if]:
            for key in vis:
                assert key in ids, f"{p.id}: visible_if refers to unknown param {key}"


def test_screenshot_saved_under_output_with_our_name(client):
    import base64
    png = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYGD4DwABBAEAwS2OUAAAAABJRU5ErkJggg==")
    body = {"data_url": "data:image/png;base64," + base64.b64encode(png).decode(), "name": "../../etc/evil name.glb"}
    r = client.post("/api/screenshot", json=body, headers=h())
    assert r.status_code == 200, r.text
    path = r.json()["path"]
    from pathlib import Path
    p = Path(path)
    assert p.parent == client.ctx.paths.jobs / "screenshots" and p.read_bytes() == png
    assert p.name.startswith("evil_name-") and ".." not in p.name
    bad = client.post("/api/screenshot", json={"data_url": "data:image/png;base64,bm90IGEgcG5n"}, headers=h())
    assert bad.status_code == 400
    assert client.post("/api/screenshot", json=body).status_code == 401
