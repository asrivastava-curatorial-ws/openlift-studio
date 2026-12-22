"""Asset library: results of all jobs + added files, favourites, tags, thumbnails (2.0)."""

from __future__ import annotations

import base64

import pytest

from openlift_worker.library import Library, kind_of

PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 64


def jobs(tmp_path):
    jd = tmp_path / "jobs" / "j1"
    (jd / "outputs").mkdir(parents=True, exist_ok=True)
    (jd / "outputs" / "model.glb").write_bytes(b"glTF")
    (jd / "outputs" / "part.step").write_text("ISO-10303-21;")
    return [{"id": "j1", "kind": "pipeline", "title": "Image → mesh · cup.png", "pipeline": "image_to_mesh", "status": "succeeded",
             "job_dir": str(jd), "created": 10, "ended": 20,
             "artifacts": [{"kind": "mesh", "path": str(jd / "outputs" / "model.glb"), "label": "Mesh", "up": "+Y"},
                           {"kind": "cad", "path": str(jd / "outputs" / "part.step"), "label": "STEP"},
                           {"kind": "folder", "path": str(jd / "outputs"), "label": "folder"}]},
            {"id": "i1", "kind": "install", "artifacts": [{"kind": "file", "path": "/x"}]}]


def test_lists_job_results_and_keeps_metadata(paths, tmp_path):
    lib = Library(paths)
    items = lib.list(jobs(tmp_path))
    assert [i["kind"] for i in items] == ["mesh", "cad"] and items[0]["exists"] and items[0]["up"] == "+Y"
    key = items[0]["key"]
    assert key == "job:j1:outputs/model.glb"
    lib.set_meta(key, favourite=True, tags=["museum", "Museum", "kiosk,demo"])
    lib.set_meta(key, note="for the gallery")
    it = next(i for i in lib.list(jobs(tmp_path)) if i["key"] == key)
    assert it["favourite"] and it["tags"] == ["museum", "kiosk demo"] and it["note"] == "for the gallery"
    assert it["source"]["job_title"].startswith("Image → mesh")


def test_added_files_are_copied_renamed_and_removable(paths, tmp_path):
    lib = Library(paths)
    src = tmp_path / "photo.jpg"
    src.write_bytes(b"\xff\xd8jpeg")
    assert lib.add_files([str(src)]) == ["photo.jpg"]
    assert lib.add_files([str(src)]) == ["photo (2).jpg"]
    src.unlink()
    items = lib.list([])
    assert {i["name"] for i in items} == {"photo.jpg", "photo (2).jpg"} and all(i["exists"] for i in items)
    assert items[0]["source"]["type"] == "added" and items[0]["kind"] == "image"
    lib.remove_added("photo.jpg")
    assert [i["name"] for i in lib.list([])] == ["photo (2).jpg"]
    with pytest.raises(ValueError):
        lib.remove_added("../x")
    with pytest.raises(ValueError):
        lib.add_files(["relative.jpg"])


def test_thumbnails(paths, tmp_path):
    lib = Library(paths)
    key = lib.list(jobs(tmp_path))[0]["key"]
    lib.save_thumb(key, "data:image/png;base64," + base64.b64encode(PNG).decode())
    assert lib.list(jobs(tmp_path))[0]["thumb"].endswith(".png")
    with pytest.raises(ValueError):
        lib.save_thumb(key, base64.b64encode(b"not a png").decode())


def test_kinds():
    assert [kind_of(x) for x in ("a.PNG", "b.mp4", "c.glb", "d.step", "e.splat", "f.py", "g.wav", "h.ply", "i.xyz")] == \
        ["image", "video", "mesh", "cad", "splat", "code", "audio", "pointcloud", "file"]
