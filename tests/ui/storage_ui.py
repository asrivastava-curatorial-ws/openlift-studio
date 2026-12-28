"""UI test for Settings → Storage, against a running worker in browser mode.

    openlift-worker --data-dir <demo data> serve --port 8766 --token testtoken --ui-dir ui/dist
    python tests/ui/storage_ui.py <empty target folder inside $HOME>

Moves the whole storage (tool environments, weights, caches, job results) to the target through
the UI, opens a moved result in the viewer, runs a new job from the moved tools, then moves
everything back to the default folder.
"""

from __future__ import annotations

import io
import json
import os
import re
import statistics
import sys
import time
import urllib.request
from pathlib import Path

from PIL import Image
from playwright.sync_api import expect, sync_playwright

URL = os.environ.get("OPENLIFT_UI_URL", "http://127.0.0.1:8766")
TOKEN = os.environ.get("OPENLIFT_UI_TOKEN", "testtoken")
SHOTS = Path(os.environ.get("OPENLIFT_UI_SHOTS", "/tmp/storage-shots"))
CHROME = os.environ.get("CHROME", "/usr/bin/google-chrome")
TARGET = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "openlift-storage-test"
SHOTS.mkdir(parents=True, exist_ok=True)
results: list[tuple[str, bool, str]] = []
errors: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))
    print(("PASS " if ok else "FAIL ") + name + (f" — {detail}" if detail else ""), flush=True)


REAL = ("Mesh tools", "Blender", "VTracer")      # engines that are really installed in the demo data


def api(path: str):
    req = urllib.request.Request(URL + path, headers={"X-OpenLift-Token": TOKEN})
    return json.loads(urllib.request.urlopen(req).read())


def nav(page, label: str) -> None:
    page.locator(".sidebar .nav", has_text=label).click()
    page.wait_for_timeout(400)


def wait_storage(path: str, timeout: float = 300) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        st = api("/api/storage?sizes=false")
        if st["path"] == path and not st.get("busy"):
            return st
        time.sleep(1)
    raise TimeoutError(f"storage did not become {path}")


def main() -> int:
    start = api("/api/storage")
    default = start["default"]
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=CHROME, headless=True,
                                     args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--no-sandbox"])
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.on("console", lambda m: m.type == "error" and errors.append(m.text))
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(f"{URL}/#token={TOKEN}")
        page.locator(".sidebar").wait_for(timeout=30_000)

        # ---------------------------------------------------------------- the Storage section
        nav(page, "Settings")
        card = page.locator(".card", has_text="Everything the Models page downloads")
        expect(card).to_contain_text(default, timeout=10_000)
        expect(card).to_contain_text("Job results")
        check("storage section shows the default folder and what uses it", True)
        page.screenshot(path=str(SHOTS / "s01-settings-storage.png"))

        # ---------------------------------------------------------------- move it through the UI
        card.get_by_role("button", name=re.compile("Change")).click()
        fs = page.locator(".modal", has_text="Choose a folder")
        fs.get_by_role("button", name="Home", exact=True).click()
        fs.locator(".fs-row", has_text=TARGET.name).first.click()
        fs.get_by_role("button", name="Select", exact=True).click()
        modal = page.locator(".modal", has_text="New storage folder")
        expect(modal).to_contain_text(str(TARGET), timeout=10_000)
        expect(modal.locator("input[type=radio]").first).to_be_checked()
        check("plan shows the target, a move by default and the sizes", "Job results" in modal.inner_text())
        page.screenshot(path=str(SHOTS / "s02-move-plan.png"))
        modal.get_by_role("button", name="Move", exact=True).click()
        expect(page.locator(".toast", has_text="Moving the storage folder")).to_be_visible(timeout=10_000)
        st = wait_storage(str(TARGET))
        check("storage moved to the new folder", st["custom"] and st["available"], st["path"])
        job = next(j for j in api("/api/jobs") if j["kind"] == "maintenance")
        # the demo data holds placeholders for the GPU engines, which rightly fail their check; the real ones must pass
        broken = [n for n in REAL if any(n in w for w in job["warnings"])]
        check("move job succeeded without real tools needing a reinstall", job["status"] == "succeeded" and not broken,
              f"{job['status']} {job['warnings']}")
        page.wait_for_timeout(1500)
        expect(card).to_contain_text(str(TARGET), timeout=10_000)
        expect(card).to_contain_text("your folder")
        page.screenshot(path=str(SHOTS / "s03-after-move.png"))
        moved = sorted(p.name for p in TARGET.iterdir())
        check("tools, weights, caches and results are in the new folder",
              {"envs", "models", "cache", "jobs"} <= set(moved) and (TARGET / ".openlift-storage.json").exists(), " ".join(moved))
        old_left = sorted(p.name for p in Path(default).iterdir())
        check("the data folder keeps only settings, logs and the job index",
              not ({"models", "cache", "src"} & set(old_left)), " ".join(old_left))

        # ---------------------------------------------------------------- moved results still open
        nav(page, "Jobs")
        page.locator(".job-item", has_text="Gaussian splat").first.click()
        art = page.locator(".artifact", has_text=re.compile(r"Gaussian splat \("))
        expect(art.locator(".path")).to_contain_text(str(TARGET), timeout=10_000)
        art.get_by_role("button", name="View").click()
        page.locator(".viewer .hud .badge", has_text="Gaussian splat").wait_for(timeout=90_000)
        page.wait_for_timeout(2500)
        img = Image.open(io.BytesIO(page.locator(".viewer").screenshot())).convert("L").resize((160, 100))
        spread = statistics.pstdev(img.getdata())
        check("a moved splat opens in the viewer", spread > 6, f"std {spread:.1f}")

        # ---------------------------------------------------------------- a new job uses the moved tools
        nav(page, "Jobs")
        page.locator(".job-item", has_text="Gaussian splat").first.click()
        page.locator(".artifact", has_text="Mesh from splat").get_by_role("button", name="Send to…").click()
        page.locator(".menu-item", has_text="Convert a mesh into STEP").click()
        go = page.locator(".ws-right button", has_text="Start")
        expect(go).to_be_enabled(timeout=10_000)
        go.click()
        page.locator(".toast", has_text="Started").wait_for(timeout=10_000)
        t0, status = time.time(), ""
        while time.time() - t0 < 300:
            status = page.locator(".ws-center .card-head .badge").first.inner_text()
            if status in ("succeeded", "failed", "cancelled"):
                break
            page.wait_for_timeout(1000)
        step = next(a["path"] for j in api("/api/jobs") if j["pipeline"] == "mesh_to_cad"
                    for a in api(f"/api/jobs/{j['id']}")["artifacts"] if a["path"].endswith(".step"))
        check("a new CAD job runs from the moved tools and saves into the new folder",
              status == "succeeded" and str(TARGET) in step, f"{status}: {step.strip()}")

        # ---------------------------------------------------------------- and back to the default
        nav(page, "Settings")
        card.get_by_role("button", name=re.compile("Change")).click()
        fs = page.locator(".modal", has_text="Choose a folder")
        fs.get_by_role("button", name="OpenLift data", exact=True).click()
        page.wait_for_timeout(500)
        fs.get_by_role("button", name="Use this folder").click()
        modal = page.locator(".modal", has_text="Back to the default folder")
        expect(modal).to_be_visible(timeout=10_000)
        modal.get_by_role("button", name="Move back").click()
        st = wait_storage(default)
        check("storage moved back to the default folder", not st["custom"], st["path"])
        check("the temporary storage folder was emptied and removed", not TARGET.exists())
        page.wait_for_timeout(1500)
        page.screenshot(path=str(SHOTS / "s04-back.png"))
        browser.close()
    real = [e for e in errors if "favicon" not in e]
    check("no console errors", not real, "; ".join(real[:3]))
    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed; screenshots in {SHOTS}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
