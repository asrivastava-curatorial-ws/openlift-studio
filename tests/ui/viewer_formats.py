"""Browser test (Playwright + Chrome) for 1.2.0: the viewer opens files made elsewhere — CAD (STEP/IGES/BREP,
converted in the CAD tool's environment), USD/Blender/Alembic (converted with Blender), FBX/Collada/3MF
(drawn directly), OBJ with its .mtl and textures, glTF with external buffers — and the Models page's
Source… dialog (another repository, reset, use files from a folder).

    python tests/ui/viewer_formats.py prepare <data dir> <folder with the test files>
    openlift-worker --data-dir <data dir> serve --port 8765 --token testtoken --ui-dir ui/dist
    python tests/ui/viewer_formats.py run

The data dir needs the cad and blender environments installed. The test files: assembly.step, part.igs,
part.brep, monkey.{fbx,dae,usdz,blend,abc}, box.3mf, objtex/quad.obj (+ quad.mtl, textures/checker.png),
gltfext/model.gltf (+ .bin files) and ico.glb.
"""

from __future__ import annotations

import io
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

URL = os.environ.get("OPENLIFT_UI_URL", "http://127.0.0.1:8765")
TOKEN = os.environ.get("OPENLIFT_UI_TOKEN", "testtoken")
SHOTS = Path(os.environ.get("OPENLIFT_UI_SHOTS", "/tmp/ui-shots"))
CHROME = os.environ.get("CHROME", "/usr/bin/google-chrome")

# label → (file relative to the test folder, kind, rows expected in the info panel)
FILES = {
    "STEP assembly": ("assembly.step", "cad", ["Solids", "Colours"]),
    "IGES part": ("part.igs", "cad", ["CAD faces"]),
    "BREP part": ("part.brep", "cad", ["Size (mm)"]),
    "USDZ monkey": ("monkey.usdz", "mesh", ["Objects"]),
    "Blender monkey": ("monkey.blend", "mesh", ["Objects"]),
    "Alembic monkey": ("monkey.abc", "mesh", ["Objects"]),
    "FBX monkey": ("monkey.fbx", "mesh", ["Meshes"]),
    "Collada monkey": ("monkey.dae", "mesh", ["Meshes"]),
    "3MF box": ("box.3mf", "mesh", ["Meshes"]),
    "OBJ with texture": ("objtex/quad.obj", "mesh", ["Triangles"]),
    "glTF with buffers": ("gltfext/model.gltf", "mesh", ["Meshes"]),
    "GLB sphere": ("ico.glb", "mesh", ["Meshes"]),
}


def prepare(data: Path, folder: Path) -> None:
    jid = "20261203-190000-external-files-vf0001"
    jd = data / "jobs" / jid
    jd.mkdir(parents=True, exist_ok=True)
    now = time.time()
    arts = [{"kind": kind, "path": str(folder / rel), "label": label, "step": "x"} for label, (rel, kind, _) in FILES.items()]
    job = {"id": jid, "kind": "pipeline", "pipeline": "mesh_to_cad", "title": "Files from elsewhere", "inputs": {}, "params": {},
           "steps": [], "job_dir": str(jd), "status": "succeeded", "progress": 1.0, "message": "Done", "created": now,
           "started": now, "ended": now, "error": None, "artifacts": arts, "outputs": {}, "warnings": []}
    (jd / "job.json").write_text(json.dumps(job, indent=1))
    (jd / "log.txt").write_text("test job\n")
    w = data / "manual-unirig"
    for rel in ("skeleton/articulation-xl_quantization_256/model.ckpt", "skin/articulation-xl/model.ckpt"):
        (w / rel).parent.mkdir(parents=True, exist_ok=True)
        (w / rel).write_bytes(b"\0" * 4096)
    print("prepared", jd, "and", w)


def run() -> int:
    from PIL import Image
    from playwright.sync_api import sync_playwright

    SHOTS.mkdir(parents=True, exist_ok=True)
    results: list[tuple[str, bool, str]] = []
    console: list[str] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append((name, ok, detail))
        print(("PASS " if ok else "FAIL ") + name + (f" — {detail}" if detail else ""), flush=True)

    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=CHROME, args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        page = browser.new_page(viewport={"width": 1400, "height": 900})
        page.on("console", lambda m: console.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: console.append(str(e)))
        page.goto(f"{URL}/#token={TOKEN}")
        page.locator(".sidebar .nav", has_text="Viewer").click()
        for label, (rel, _kind, rows) in FILES.items():
            before = len(console)
            sel = page.locator(".topbar select").first
            options = sel.locator("option").all_text_contents()
            idx = next(i for i, t in enumerate(options) if t.startswith(label + " "))
            sel.select_option(index=idx)
            t0 = time.time()
            try:
                page.locator(".viewer .hud .badge", has_text="Mesh").wait_for(timeout=180_000)
                page.wait_for_timeout(1500)
                hud = page.locator(".viewer .hud").inner_text()
                data = page.locator(".viewer canvas").first.screenshot(path=str(SHOTS / f"vf-{Path(rel).name}.png"))
                img = Image.open(io.BytesIO(data)).convert("L").resize((160, 100))
                busy = statistics.pstdev(img.getdata())
                missing = [r for r in rows if r not in hud]
                errs = [c for c in console[before:] if "favicon" not in c]
                check(f"viewer: {label}", busy > 3 and not missing and not errs,
                      f"{time.time() - t0:.1f}s, pixels σ={busy:.1f}" + (f", missing rows {missing}" if missing else "")
                      + (f", console: {errs[:2]}" if errs else ""))
            except Exception as e:  # noqa: BLE001
                err = page.locator(".viewer .callout.err").all_inner_texts()
                check(f"viewer: {label}", False, f"{type(e).__name__}: {err or e}")
        hud = None

        # textured OBJ: the texture from the .mtl must be used (orange/blue checker, not plain grey)
        sel = page.locator(".topbar select").first
        idx = next(i for i, t in enumerate(sel.locator("option").all_text_contents()) if t.startswith("OBJ with texture "))
        sel.select_option(index=idx)
        page.locator(".viewer .hud .badge", has_text="Mesh").wait_for(timeout=60_000)
        page.wait_for_timeout(1500)
        rgb = Image.open(io.BytesIO(page.locator(".viewer canvas").first.screenshot())).convert("RGB").resize((80, 50))
        colourful = sum(1 for r, g, b in rgb.getdata() if abs(r - b) > 60)
        check("viewer: OBJ uses its .mtl texture", colourful > 50, f"{colourful} coloured pixels")

        # ---- Engines → Source…
        page.locator(".sidebar .nav", has_text="Engines").click()
        card = page.locator(".card", has_text="Auto-rigging (UniRig")
        card.locator(".card-head").first.click()
        row = card.locator("tr", has_text="UniRig skeleton + skinning checkpoints")
        row.locator("button[title^='Download source']").click()
        dlg = page.locator(".modal")
        dlg.locator("input").first.fill("https://huggingface.co/someone/UniRig-copy")
        dlg.locator("button", has_text="Save").click()
        row.locator(".badge", has_text="custom source").wait_for(timeout=10_000)
        check("models: custom source saved", "someone/UniRig-copy" in (row.locator(".badge", has_text="custom source").get_attribute("title") or ""))
        row.locator("button[title^='Download source']").click()
        page.locator(".modal button", has_text="Reset to default").click()
        page.wait_for_timeout(1500)
        check("models: source reset", row.locator(".badge", has_text="custom source").count() == 0)
        row.locator("button[title^='Download source']").click()
        page.locator(".modal button", has_text="Use files from a folder").click()
        fs = page.locator(".modal", has_text="Choose a folder")
        fs.locator("button", has_text="OpenLift data").click()
        fs.locator(".fs-row", has_text="manual-unirig").click()
        fs.locator("button", has_text="Select").click()
        try:
            row.locator(".badge", has_text="from a folder").wait_for(timeout=20_000)
            check("models: weights imported from a folder", True, row.inner_text().replace("\n", " ")[:120])
        except Exception as e:  # noqa: BLE001
            check("models: weights imported from a folder", False, str(e)[:200])
        page.screenshot(path=str(SHOTS / "vf-models.png"))
        browser.close()

    bad = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(bad)}/{len(results)} passed")
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "prepare":
        prepare(Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve())
    elif len(sys.argv) >= 2 and sys.argv[1] == "run":
        sys.exit(run())
    else:
        print(__doc__)
        sys.exit(2)
