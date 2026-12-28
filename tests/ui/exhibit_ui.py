"""2.0 exhibit, archive, graphics and batch workflows in the real UI (Playwright + Chrome) against a running worker.

    openlift-worker --data-dir <demo data> serve --port 8765 --token testtoken --ui-dir ui/dist
    python tests/ui/exhibit_ui.py <a coloured mesh, e.g. a .ply scan> <a picture to trace>

The data folder needs the cad and vector environments. The test optimises the mesh, opens the result in the
Viewer, measures and sets the scale, adds and edits hotspots (saved by the worker), packages an exhibit from
the Viewer, opens the packaged one-file exhibit, archives the result, traces a picture to SVG, and sets up
batch digitisation on a watched folder.
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import statistics
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

URL = os.environ.get("OPENLIFT_UI_URL", "http://127.0.0.1:8765")
TOKEN = os.environ.get("OPENLIFT_UI_TOKEN", "testtoken")
SHOTS = Path(os.environ.get("OPENLIFT_UI_SHOTS", "/tmp/ui-shots"))
CHROME = os.environ.get("CHROME", "/usr/bin/google-chrome")


def api(path, body=None, method=None):
    req = urllib.request.Request(f"{URL}{path}", headers={"X-OpenLift-Token": TOKEN, "Content-Type": "application/json"},
                                 data=json.dumps(body).encode() if body is not None else None, method=method)
    return json.loads(urllib.request.urlopen(req).read())


def main() -> int:
    from PIL import Image
    from playwright.sync_api import expect, sync_playwright
    mesh, picture = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    SHOTS.mkdir(parents=True, exist_ok=True)
    results: list[tuple[str, bool, str]] = []
    errors: list[str] = []

    def check(name, ok, detail=""):
        results.append((name, ok, detail))
        print(("PASS " if ok else "FAIL ") + name + (f" — {detail}" if detail else ""), flush=True)

    def wait_job(page, timeout=600) -> str:
        t0 = time.time()
        status = ""
        while time.time() - t0 < timeout:
            status = page.locator(".ws-center .card-head .badge").first.inner_text()
            if status in ("succeeded", "failed", "cancelled"):
                break
            page.wait_for_timeout(1000)
        return status

    def tool(page, workspace, tab):
        page.locator(".sidebar .nav", has_text=workspace).click()
        page.locator(".subbar .seg-item", has_text=tab).click()
        page.wait_for_timeout(300)

    def field(page, label, scope=".ws-right"):
        """The settings field whose label starts with this text (help texts may mention other labels)."""
        return page.locator(f"{scope} .field").filter(has=page.locator("label", has_text=re.compile("^" + re.escape(label))))

    def add_input(page, path):
        page.wait_for_function("p => !window.dispatchEvent(new CustomEvent('openlift-drop', {detail: [p], cancelable: true}))", arg=str(path))
        page.wait_for_timeout(400)

    with sync_playwright() as pw:
        br = pw.chromium.launch(executable_path=CHROME, args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader",
                                                               "--ignore-gpu-blocklist", "--no-sandbox"])
        page = br.new_page(viewport={"width": 1440, "height": 900})
        page.on("console", lambda m: m.type == "error" and errors.append(m.text))
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(f"{URL}/#token={TOKEN}")
        page.locator(".tool-row").first.wait_for(timeout=30_000)

        # ---- workspaces
        page.locator(".sidebar .nav", has_text="Exhibits & Archive").click()
        tabs = page.locator(".subbar .seg-item").all_inner_texts()
        check("Exhibits & Archive workspace has its four tools", len(tabs) == 4, " | ".join(t.strip() for t in tabs))
        page.locator(".sidebar .nav", has_text="Graphics").click()
        check("Graphics workspace has its three tools", page.locator(".subbar .seg-item").count() == 3)

        # ---- scan optimiser
        tool(page, "Exhibits & Archive", "Scan optimiser")
        add_input(page, mesh)
        page.locator(".ws-right select").first.select_option("custom")
        page.wait_for_timeout(200)
        field(page, "Triangles").locator("input").fill("3000")
        field(page, "Texture size").locator("select").select_option("1024")
        start = page.locator(".ws-right button", has_text="Start")
        expect(start).to_be_enabled(timeout=15_000)
        start.click()
        st = wait_job(page)
        check("scan optimiser runs from the UI", st == "succeeded", st)
        page.screenshot(path=str(SHOTS / "ex-01-optimised.png"))
        page.locator(".ws-center .artifact", has_text="Optimised model (Custom").get_by_role("button", name="View").click()
        page.locator(".viewer .hud .badge", has_text="Mesh").wait_for(timeout=60_000)
        page.wait_for_timeout(1500)
        opt_path = [a for a in api("/api/jobs")[0]["artifacts"] if a["label"].startswith("Optimised model (Custom")][0]["path"]

        # ---- measure + scale
        canvas = page.locator(".viewer canvas").first
        box = canvas.bounding_box()
        cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        page.locator(".viewer .tool-bar button", has_text="Measure").click()
        page.mouse.click(cx - 60, cy)
        page.wait_for_timeout(300)
        page.mouse.click(cx + 60, cy)
        page.wait_for_timeout(500)
        res = page.locator(".measure-result")
        check("Measure: two clicks give a distance", res.count() == 1 and "model units" in res.inner_text(), res.inner_text() if res.count() else "")
        page.locator(".annot-panel input[type=number]").fill("250")
        page.locator(".annot-panel button", has_text="Set scale").click()
        page.wait_for_timeout(1500)
        ann = api(f"/api/annotations?path={urllib.request.quote(opt_path)}")["data"]
        check("Set scale: saved with the file", (ann.get("scale_mm_per_unit") or 0) > 0, str(ann.get("scale_mm_per_unit")))
        page.screenshot(path=str(SHOTS / "ex-02-measure.png"))

        # ---- hotspots
        page.locator(".viewer .tool-bar button", has_text="Hotspots").click()
        page.mouse.click(cx, cy)
        page.wait_for_timeout(500)
        check("Hotspots: a click on the model adds a pin", page.locator(".viewer .pins .pin").count() == 1)
        page.locator(".hs-edit input[type=text]").first.fill("Bronze handle")
        page.locator(".hs-edit textarea").fill("Cast in 1890.")
        page.locator(".hs-edit .seg-item", has_text="हिन्दी").click()
        page.locator(".hs-edit input[type=text]").first.fill("कांस्य हैंडल")
        page.locator(".annot-panel button", has_text="Set start view").click()
        page.wait_for_timeout(1800)
        ann = api(f"/api/annotations?path={urllib.request.quote(opt_path)}")["data"]
        h = (ann.get("hotspots") or [{}])[0]
        check("Hotspots: texts in two languages, view and start view saved",
              h.get("title") == {"en": "Bronze handle", "hi": "कांस्य हैंडल"} and h.get("text", {}).get("en") == "Cast in 1890."
              and h.get("view") and ann.get("home_view"), json.dumps(h, ensure_ascii=False)[:160])
        page.screenshot(path=str(SHOTS / "ex-03-hotspots.png"))
        page.reload()                                   # the Viewer starts empty: open the file again
        page.locator(".sidebar").wait_for(timeout=30_000)
        page.locator(".sidebar .nav", has_text="Library").click()
        page.locator(".tile", has_text="Optimised model (Custom").first.dblclick()
        page.locator(".viewer .hud .badge", has_text="Mesh").wait_for(timeout=60_000)
        page.wait_for_timeout(1000)
        check("Hotspots: pins come back when the file is opened again", page.locator(".viewer .pins .pin").count() == 1)

        # ---- package from the Viewer
        page.locator(".viewer .tool-bar button", has_text="Hotspots").click()
        page.locator(".annot-panel button", has_text="Package as exhibit").click()
        expect(page.locator(".seg-item.active")).to_contain_text("Exhibit packager", timeout=5000)
        field(page, "Title (English)").locator("input").fill("Bronze lamp")
        page.locator(".ws-right label.check", has_text="Optimise / clean first").locator("input").uncheck()
        start = page.locator(".ws-right button", has_text="Start")
        expect(start).to_be_enabled(timeout=15_000)
        start.click()
        st = wait_job(page)
        check("exhibit packager runs from the Viewer's button", st == "succeeded", st)
        job = api("/api/jobs")[0]
        html = next(a["path"] for a in job["artifacts"] if a["path"].endswith(".html"))
        check("exhibit: Open button for the one-file exhibit", page.locator(".ws-center .artifact", has_text="one HTML file")
              .get_by_role("button", name="Open").count() == 1)
        page.screenshot(path=str(SHOTS / "ex-04-packaged.png"))
        ex = br.new_page(viewport={"width": 1100, "height": 700})
        ex.goto(Path(html).as_uri())
        ex.wait_for_function("window.__exhibit && window.__exhibit.state !== 'loading'", timeout=60_000)
        check("packaged exhibit starts with the Viewer's hotspot", ex.evaluate("window.__exhibit.state") == "ready"
              and ex.locator(".pin").count() == 1 and ex.locator("#title").inner_text() == "Bronze lamp")
        ex.locator(".pin").first.click()
        ex.wait_for_timeout(600)
        check("packaged exhibit: the hotspot card shows its text", ex.locator("#card h2").inner_text() == "Bronze handle")
        ex.screenshot(path=str(SHOTS / "ex-05-exhibit.png"))
        ex.close()

        # ---- archive from the Library ("Send to")
        page.locator(".sidebar .nav", has_text="Library").click()
        page.locator(".tile", has_text="Optimised model (Custom").first.click()
        page.locator(".lib-detail button", has_text="Send to").click()
        page.locator(".menu-item", has_text="archival package").click()
        expect(page.locator(".seg-item.active")).to_contain_text("Archival package", timeout=5000)
        field(page, "Accession").locator("input").fill("VITM-TEST-7")
        start = page.locator(".ws-right button", has_text="Start")
        expect(start).to_be_enabled(timeout=15_000)
        start.click()
        st = wait_job(page)
        bag = api("/api/jobs")[0]["outputs"].get("bag_dir", "")
        check("archival package from the Library", st == "succeeded" and Path(bag, "manifest-sha256.txt").exists(), bag)
        para = json.loads(Path(bag, "data", "paradata.json").read_text()) if bag else {}
        check("archive: paradata names the job that made the file", any(j.get("tool") == "scan_optimise" for j in para.get("jobs", [])))
        page.screenshot(path=str(SHOTS / "ex-06-archive.png"))

        # ---- Image → SVG
        tool(page, "Graphics", "Image → SVG")
        add_input(page, picture)
        start = page.locator(".ws-right button", has_text="Start")
        expect(start).to_be_enabled(timeout=15_000)
        start.click()
        st = wait_job(page)
        check("Image → SVG runs", st == "succeeded", st)
        page.locator(".ws-center .artifact", has_text="Editable SVG").get_by_role("button", name="View").click()
        page.wait_for_timeout(1500)
        img = page.locator(".viewer img")
        ok = img.count() == 1 and page.evaluate("document.querySelector('.viewer img').naturalWidth") > 0
        check("the SVG shows in the Viewer", ok)
        page.screenshot(path=str(SHOTS / "ex-07-svg.png"))

        # ---- batch digitisation
        watch = Path(tempfile.mkdtemp(prefix="ol-watch-"))
        (watch / "OBJ-0001").mkdir()
        shutil.copy(picture, watch / "OBJ-0001" / "a.png")
        page.locator(".sidebar .nav", has_text="Batch digitisation").click()
        field(page, "Folder to watch", ".batch-grid").locator("input").fill(str(watch))
        field(page, "Institution", ".batch-grid").locator("input").fill("VITM")
        page.locator(".batch-grid button", has_text="Save").click()
        page.wait_for_timeout(800)
        cfg = api("/api/batch")["config"]
        check("Batch: settings saved", cfg["folder"] == str(watch) and cfg["archive_params"].get("institution") == "VITM"
              and cfg["enabled"] is False)
        page.locator(".topbar button", has_text="Check now").click()
        page.wait_for_timeout(1500)
        names = [o["name"] for o in api("/api/batch")["objects"]]
        check("Batch: the object folder is found", names == ["OBJ-0001"], str(names))
        expect(page.locator(".batch-row", has_text="OBJ-0001")).to_be_visible(timeout=5000)
        page.screenshot(path=str(SHOTS / "ex-08-batch.png"))
        job = api("/api/batch")["objects"][0]
        # one photo is not a capture: the job is refused and the reason is shown
        check("Batch: a folder that cannot be processed is marked failed with the reason",
              job["status"] == "failed" and "photos" in (job["error"] or ""), f"{job['status']}: {job['error']}")
        page.locator(".batch-row", has_text="OBJ-0001").locator("button[title^='Forget']").click()
        page.wait_for_timeout(600)
        check("Batch: forget", api("/api/batch")["objects"] == [])
        shutil.rmtree(watch, ignore_errors=True)
        br.close()

    real = [e for e in errors if "favicon" not in e]
    check("no console / page errors", not real, "; ".join(real[:4]))
    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed; screenshots in {SHOTS}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
