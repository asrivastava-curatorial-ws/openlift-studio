"""End-to-end UI test in a real browser (Playwright + Chrome), against a running worker.

    openlift-worker --data-dir <demo data> serve --port 8765 --token testtoken --ui-dir ui/dist
    python tests/ui/ui_smoke.py

The demo data dir must contain finished jobs (photos_to_splat with mesh/CAD/game outputs, stereo,
a 4D sequence and a Godot game export) — tests/ui/make_demo_data.py builds one from the
integration-test outputs. The test drives every page, opens every result type in the viewer,
checks that WebGL actually drew something, changes and restores a setting, and runs one real
job (mesh → CAD) from a workspace to completion (2.0: Home, workspaces, Ctrl+K, Library, Engines).
"""

from __future__ import annotations

import io
import os
import re
import statistics
import sys
import time
from pathlib import Path

from PIL import Image
from playwright.sync_api import Page, expect, sync_playwright

URL = os.environ.get("OPENLIFT_UI_URL", "http://127.0.0.1:8765")
TOKEN = os.environ.get("OPENLIFT_UI_TOKEN", "testtoken")
SHOTS = Path(os.environ.get("OPENLIFT_UI_SHOTS", "/tmp/ui-shots"))
CHROME = os.environ.get("CHROME", "/usr/bin/google-chrome")
SHOTS.mkdir(parents=True, exist_ok=True)

errors: list[str] = []
results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))
    print(("PASS " if ok else "FAIL ") + name + (f" — {detail}" if detail else ""), flush=True)


def shot(page: Page, name: str, el=None) -> Image.Image:
    data = (el or page).screenshot(path=str(SHOTS / f"{name}.png"))
    return Image.open(io.BytesIO(data)).convert("L")


def busy_pixels(img: Image.Image) -> float:
    """Std-dev of luminance; ≈0 for an empty dark canvas."""
    small = img.resize((160, 100))
    return statistics.pstdev(list(small.tobytes()))


def nav(page: Page, label: str) -> None:
    page.locator(".sidebar .nav", has_text=label).click()
    page.wait_for_timeout(300)


def open_recent(page: Page, label_re: str) -> None:
    sel = page.locator(".topbar select").first
    options = sel.locator("option").all_text_contents()
    idx = next(i for i, t in enumerate(options) if re.search(label_re, t))
    sel.select_option(index=idx)


def wait_viewer(page: Page, badge: str, timeout=90_000) -> None:
    page.locator(".viewer .hud .badge", has_text=badge).wait_for(timeout=timeout)
    page.wait_for_timeout(2500)  # let Spark sort / a few frames render


def main() -> int:
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=CHROME, headless=True,
                                     args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist",
                                           "--enable-webgl", "--no-sandbox"])
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.on("console", lambda m: m.type == "error" and errors.append(f"console: {m.text}"))
        page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        page.goto(f"{URL}/#token={TOKEN}")

        # ---------------------------------------------------------------- shell + home
        page.locator(".sidebar").wait_for(timeout=30_000)
        expect(page.locator(".statusbar")).to_contain_text("Ready", timeout=15_000)
        page.locator(".tool-row").first.wait_for(timeout=15_000)
        rows = page.locator(".tool-row").count()
        check("home lists every tool", rows == 49, f"{rows} tools")
        check("home offers a few templates", page.locator(".tpl").count() == 9)
        page.locator(".section-title a", has_text="All 26 templates").click()
        check("and all of them on request", page.locator(".tpl").count() == 26)
        page.locator(".section-title a", has_text="Fewer").click()
        expect(page.locator(".home-side")).to_contain_text("This PC", timeout=10_000)
        shot(page, "01-home")
        page.locator(".hero-search input").fill("step")
        page.wait_for_timeout(300)
        filtered = page.locator(".tool-row").all_inner_texts()
        check("home search filters tools", 0 < len(filtered) < rows and any("CAD" in t for t in filtered), f"{len(filtered)} left")
        page.locator(".hero-search input").fill("")

        # ---------------------------------------------------------------- Ctrl+K and workspaces
        page.keyboard.press("Control+K")
        page.locator(".palette input").fill("text cad")
        page.keyboard.press("Enter")
        expect(page.locator(".seg-item.active")).to_contain_text("Text → CAD part", timeout=5000)
        check("Ctrl+K opens a tool in its workspace", page.locator(".topbar h1").inner_text() == "CAD Studio")
        expect(page.locator(".ws-left textarea")).to_be_visible()
        check("Text → CAD has a description box and Start", page.locator(".ws-right button", has_text="Start").count() == 1)
        shot(page, "01b-cad-studio")
        nav(page, "3D Studio")
        check("3D Studio shows its nine tools", page.locator(".subbar .seg-item").count() == 9)
        nav(page, "Capture & Reconstruct")
        page.locator(".hcard").first.click()
        expect(page.locator(".ws-center .steps")).to_contain_text("Solve cameras", timeout=10_000)
        check("history opens a run in the centre", True)
        shot(page, "01c-reconstruct")

        # ---------------------------------------------------------------- jobs page
        nav(page, "Jobs")
        page.locator(".job-item", has_text="Gaussian splat").first.click()
        expect(page.locator(".steps")).to_contain_text("Solve cameras", timeout=10_000)
        n_steps = page.locator(".steps .step").count()
        check("job detail shows steps", n_steps >= 6, f"{n_steps} steps")
        n_art = page.locator(".artifact").count()
        check("job detail lists results", n_art >= 10, f"{n_art} artifacts")
        shot(page, "02-jobs")
        page.locator(".tab", has_text="Log").click()
        expect(page.locator("pre.log")).to_contain_text("train", timeout=10_000)
        check("job log loads", True)
        page.locator(".tab", has_text="Overview").click()

        # ---------------------------------------------------------------- viewer: splat (from the jobs page)
        page.locator(".artifact", has_text=re.compile(r"Gaussian splat \(")).get_by_role("button", name="View").click()
        wait_viewer(page, "Gaussian splat")
        img = shot(page, "03-viewer-splat", page.locator(".viewer"))
        check("splat renders", busy_pixels(img) > 6, f"std {busy_pixels(img):.1f}")
        cams = page.locator(".viewer .hud", has_text="view 1/").count()
        check("splat opens at a training-camera viewpoint", cams == 1)
        page.locator(".viewer button[title='Next photo viewpoint']").click()
        page.wait_for_timeout(800)
        check("camera stepping", page.locator(".viewer .hud", has_text="view 2/").count() == 1)

        # ---------------------------------------------------------------- viewer: other result types
        cases = [
            (r"Mesh from splat", "Mesh", "04-viewer-mesh"),
            (r"STL \(full resolution\)", "Mesh", "05-viewer-stl"),
            (r"Sparse point cloud", "Point cloud", "06-viewer-points"),
            (r"Game asset for Unity", "Mesh", "07-viewer-unity"),
            (r"Game asset for Godot", "Mesh", "08-viewer-godot"),
            (r"4D splat", "4D splat", "09-viewer-4d"),
        ]
        for label_re, badge, name in cases:
            open_recent(page, label_re)
            wait_viewer(page, badge)
            img = shot(page, name, page.locator(".viewer"))
            check(f"viewer: {label_re.replace(chr(92), '')}", busy_pixels(img) > 6, f"std {busy_pixels(img):.1f}")
            if "Unity" in label_re:
                lod = page.locator(".viewer .bottom select")
                check("unity asset exposes LODs", lod.count() == 1 and lod.locator("option").count() == 3)
                lod.select_option("2")
                page.wait_for_timeout(500)
                tris = page.locator(".viewer .kv").inner_text()
                check("LOD switch updates triangle count", "Triangles" in tris, tris.replace("\n", " "))
            if "Godot" in label_re:
                box = page.locator(".viewer .bottom label", has_text="Collision hulls")
                check("godot asset exposes collision hulls", box.count() == 1)
                box.locator("input").check()
                page.wait_for_timeout(500)
                shot(page, "08b-viewer-godot-hulls", page.locator(".viewer"))
            if "4D" in label_re:
                expect(page.locator(".viewer .bottom")).to_contain_text("frame", timeout=5000)
                f1 = page.locator(".viewer .bottom").inner_text()
                page.wait_for_timeout(1500)
                f2 = page.locator(".viewer .bottom").inner_text()
                check("4D sequence plays", f1 != f2, f"{f1.split('frame')[-1].strip()} → {f2.split('frame')[-1].strip()}")
            if "STL" in label_re:
                up = page.locator(".viewer .hud select").input_value()
                check("STL from CAD opens Z-up", up == "+Z", up)

        open_recent(page, r"(?i)sbs|stereo|_LRF|\.mp4")
        page.locator(".viewer video").wait_for(timeout=10_000)
        try:                                            # the first frame can take a while on a busy CPU
            page.wait_for_function("document.querySelector('.viewer video').readyState >= 2", timeout=15_000)
        except Exception:  # noqa: BLE001
            pass
        ready = page.evaluate("document.querySelector('.viewer video').readyState")
        check("stereo video loads", ready >= 2, f"readyState {ready}")
        shot(page, "10-viewer-video")

        open_recent(page, r"CAD report")
        expect(page.locator("pre.log")).to_contain_text("{", timeout=10_000)
        check("JSON report opens as text", True)

        # screenshot endpoint
        open_recent(page, r"Mesh from splat")
        wait_viewer(page, "Mesh")
        page.locator(".viewer button[title='Save a screenshot']").click()
        toast = page.locator(".toast", has_text="Screenshot saved")
        toast.wait_for(timeout=10_000)
        path = re.search(r"Screenshot saved: (\S+\.png)", toast.inner_text())
        check("viewer screenshot saved", bool(path and Path(path.group(1)).exists()), path.group(1) if path else "")

        # ---------------------------------------------------------------- library
        import json
        import urllib.request

        def get(path):
            req = urllib.request.Request(f"{URL}{path}", headers={"X-OpenLift-Token": TOKEN})
            return json.loads(urllib.request.urlopen(req).read())

        thumbs = [a for a in get("/api/assets") if a["label"].startswith("Mesh from splat") and a["thumb"]]
        check("viewer saved a Library thumbnail for a viewed model", len(thumbs) >= 1)
        nav(page, "Library")
        page.locator(".tile").first.wait_for(timeout=10_000)
        n_tiles = page.locator(".tile").count()
        check("library shows every result", n_tiles >= 10, f"{n_tiles} tiles")
        page.locator(".tile", has_text="Mesh from splat").first.click()
        expect(page.locator(".lib-detail")).to_contain_text("How it was made", timeout=5000)
        page.locator(".lib-detail input[type=text]").fill("gallery 3, kiosk")
        page.keyboard.press("Enter")
        before = next(a for a in get("/api/assets") if a["label"].startswith("Mesh from splat"))["favourite"]
        page.locator(".tile", has_text="Mesh from splat").first.locator(".star").click()
        page.wait_for_timeout(800)
        item = next(a for a in get("/api/assets") if a["label"].startswith("Mesh from splat"))
        check("favourite toggles and tags are saved", item["favourite"] == (not before) and item["tags"] == ["gallery 3", "kiosk"],
              f"{before} → {item['favourite']}, {item['tags']}")
        page.locator(".tile", has_text="Mesh from splat").first.locator(".star").click()   # put it back
        page.locator(".subbar .seg-item", has_text="CAD").click()
        kinds = {t.split("\n")[0] for t in page.locator(".tile").all_inner_texts()}
        check("library filters by kind", page.locator(".tile").count() >= 1, ", ".join(sorted(kinds))[:80])
        shot(page, "10b-library")

        # ---------------------------------------------------------------- engines page
        nav(page, "Engines")
        expect(page.locator(".hw-card")).to_contain_text("This PC", timeout=10_000)
        n_backends = page.locator(".content .card").count() - 1
        check("engine manager lists engines", n_backends >= 22, f"{n_backends} cards")
        check("engines show compatibility and licence", page.locator(".content .card .badge", has_text="FOSS").count() >= 5)
        page.locator(".card-head", has_text="TRELLIS.2").first.click()
        expect(page.locator(".content")).to_contain_text("Weights", timeout=5000)
        shot(page, "11-engines")

        # ---------------------------------------------------------------- settings: change + revert
        nav(page, "Settings")
        jobs_input = page.locator(".field", has_text="Parallel compile jobs").locator("input")
        jobs_input.fill("3")
        page.get_by_role("button", name="Save", exact=True).click()
        page.locator(".toast", has_text="Settings saved").wait_for(timeout=10_000)
        saved = get("/api/settings")
        check("settings persist through the API", saved["max_build_jobs"] == 3)
        jobs_input.fill("0")
        page.get_by_role("button", name="Save", exact=True).click()
        page.wait_for_timeout(800)
        shot(page, "12-settings")

        page.locator(".sidebar .footer a", has_text="About").click()
        page.wait_for_timeout(300)
        expect(page.locator(".content")).to_contain_text("4DGaussians", timeout=5000)
        check("about lists upstream projects", True)
        shot(page, "13-about")

        # ---------------------------------------------------------------- run a real job from the UI
        nav(page, "Jobs")
        page.locator(".job-item", has_text="Gaussian splat").first.click()
        art = page.locator(".artifact", has_text="Mesh from splat")
        art.get_by_role("button", name="Send to…").click()
        page.locator(".menu-item", has_text="Convert a mesh into STEP").click()
        expect(page.locator(".topbar h1")).to_contain_text("CAD Studio", timeout=5000)
        expect(page.locator(".seg-item.active")).to_contain_text("Mesh → CAD", timeout=5000)
        start = page.locator(".ws-right button", has_text="Start")
        expect(start).to_be_enabled(timeout=10_000)
        shot(page, "14-workspace-form")
        start.click()
        page.locator(".toast", has_text="Started").wait_for(timeout=10_000)
        t0 = time.time()
        status = ""
        while time.time() - t0 < 300:
            status = page.locator(".ws-center .card-head .badge").first.inner_text()
            if status in ("succeeded", "failed", "cancelled"):
                break
            page.wait_for_timeout(1000)
        shot(page, "15-job-done")
        check("mesh → CAD job runs to completion from the UI", status == "succeeded", f"{status} in {time.time() - t0:.0f}s")
        step_files = page.locator(".ws-center .artifact", has_text="STEP").count()
        check("CAD job produced a STEP file", step_files >= 1)

        browser.close()

    real_errors = [e for e in errors if "favicon" not in e]
    check("no console / page errors", not real_errors, "; ".join(real_errors[:5]))
    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed; screenshots in {SHOTS}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
