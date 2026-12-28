"""The packaged exhibit in a real browser (Playwright + Chrome): one-file HTML from file://, and the folder
version from its own serve.py.

    python tests/ui/exhibit_viewer.py <exhibit .html with hotspots> [<splat exhibit .html>] [<animated model exhibit .html>]

Checks: starts offline with no console errors, draws the model, hotspot pins open their card and fly the
camera, the language switch changes every text, narration buttons follow the language, the info panel,
the idle reset (attract loop, panels closed, default language), and the folder version over HTTP.
"""

from __future__ import annotations

import io
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

CHROME = os.environ.get("CHROME", "/usr/bin/google-chrome")
SHOTS = Path(os.environ.get("OPENLIFT_UI_SHOTS", "/tmp/ui-shots"))


def main() -> int:
    from PIL import Image
    from playwright.sync_api import sync_playwright
    SHOTS.mkdir(parents=True, exist_ok=True)
    html = Path(sys.argv[1]).resolve()
    splat_html = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 and sys.argv[2] != "-" else None
    moving_html = Path(sys.argv[3]).resolve() if len(sys.argv) > 3 else None
    results: list[tuple[str, bool, str]] = []

    def check(name, ok, detail=""):
        results.append((name, ok, detail))
        print(("PASS " if ok else "FAIL ") + name + (f" — {detail}" if detail else ""), flush=True)

    def busy(page) -> float:
        img = Image.open(io.BytesIO(page.locator("#stage canvas").screenshot())).convert("L").resize((160, 100))
        return statistics.pstdev(list(img.tobytes()))

    with sync_playwright() as pw:
        br = pw.chromium.launch(executable_path=CHROME, args=["--use-gl=angle", "--use-angle=swiftshader",
                                                               "--enable-unsafe-swiftshader", "--autoplay-policy=no-user-gesture-required"])
        for label, url in (("one file (file://)", html.as_uri() + "?idle=6"),):
            errors: list[str] = []
            page = br.new_page(viewport={"width": 1280, "height": 800})
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(url)
            page.wait_for_function("window.__exhibit && window.__exhibit.state !== 'loading'", timeout=60_000)
            state = page.evaluate("window.__exhibit.state")
            check(f"{label}: starts", state == "ready", state if state == "ready" else page.evaluate("window.__exhibit.error"))
            page.wait_for_timeout(1500)
            check(f"{label}: draws the model", busy(page) > 6, f"σ {busy(page):.1f}")
            page.screenshot(path=str(SHOTS / "exhibit-01-start.png"))
            pins = page.locator(".pin")
            check(f"{label}: one pin per hotspot", pins.count() == 2, f"{pins.count()} pins")
            check(f"{label}: title in the default language", page.locator("#title").inner_text() == "Test mesh")
            cam0 = page.evaluate("window.__exhibit.camera()")
            pins.nth(0).click()
            page.wait_for_timeout(1300)
            check(f"{label}: a pin opens its card", page.locator("#card").is_visible() and
                  page.locator("#card h2").inner_text() == "Red side", page.locator("#card h2").inner_text())
            cam1 = page.evaluate("window.__exhibit.camera()")
            check(f"{label}: the camera flies to the hotspot's view", cam0 != cam1, f"{cam0} → {cam1}")
            check(f"{label}: narration button for the English audio", page.locator("#card .listen").is_visible())
            page.screenshot(path=str(SHOTS / "exhibit-02-card.png"))
            page.locator("#langs button", has_text="हिन्दी").click()
            page.wait_for_timeout(300)
            check(f"{label}: Hindi title and card", page.locator("#title").inner_text() == "परीक्षण" and
                  page.locator("#card h2").inner_text() == "लाल भाग")
            check(f"{label}: no Hindi narration for this hotspot → no button", not page.locator("#card .listen").is_visible())
            page.locator("#langs button", has_text="ಕನ್ನಡ").click()
            page.wait_for_timeout(300)
            check(f"{label}: Kannada card", page.locator("#card h2").inner_text() == "ಕೆಂಪು ಭಾಗ")
            page.screenshot(path=str(SHOTS / "exhibit-03-kannada.png"))
            page.locator("#langs button", has_text="हिन्दी").click()
            page.locator("#btn-info").click()
            page.wait_for_timeout(300)
            check(f"{label}: info panel with the description", page.locator("#about").is_visible())
            check(f"{label}: Hindi intro narration offered", page.locator("#about .listen").is_visible())
            # idle: nothing touched for 6 s → back to the start
            page.wait_for_timeout(8000)
            st = page.evaluate("[window.__exhibit.idle(), window.__exhibit.lang(), window.__exhibit.openSpot()]")
            check(f"{label}: idle reset (attract loop, default language, panels closed)",
                  st[0] is True and st[1] == "en" and st[2] is None and page.locator("#attract").is_visible()
                  and not page.locator("#about").is_visible(), str(st))
            page.screenshot(path=str(SHOTS / "exhibit-04-attract.png"))
            page.mouse.click(640, 400)
            page.wait_for_timeout(300)
            check(f"{label}: a touch ends the attract loop", not page.locator("#attract").is_visible())
            real = [e for e in errors if "favicon" not in e]
            check(f"{label}: no console errors", not real, "; ".join(real[:3]))
            page.close()
        # the folder version over HTTP (serve.py)
        folder = html.with_suffix("")
        if (folder / "serve.py").exists():
            port = 8711
            srv = subprocess.Popen([sys.executable, "-I", str(folder / "serve.py"), str(port)], stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL)
            try:
                time.sleep(1.5)
                errors = []
                page = br.new_page(viewport={"width": 1000, "height": 700})
                page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
                page.goto(f"http://127.0.0.1:{port}/index.html")
                page.wait_for_function("window.__exhibit && window.__exhibit.state !== 'loading'", timeout=60_000)
                check("folder over HTTP: starts and loads assets/ and audio/", page.evaluate("window.__exhibit.state") == "ready")
                page.wait_for_timeout(1200)
                check("folder over HTTP: draws the model", busy(page) > 6)
                real = [e for e in errors if "favicon" not in e]
                check("folder over HTTP: no console errors", not real, "; ".join(real[:3]))
                page.close()
            finally:
                srv.terminate()
        if splat_html:
            errors = []
            page = br.new_page(viewport={"width": 1000, "height": 700})
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(splat_html.as_uri())
            page.wait_for_function("window.__exhibit && window.__exhibit.state !== 'loading'", timeout=60_000)
            check("splat exhibit: starts", page.evaluate("window.__exhibit.state") == "ready", page.evaluate("window.__exhibit.error || ''"))
            page.wait_for_timeout(2500)
            check("splat exhibit: draws the splat (SPZ)", busy(page) > 6, f"σ {busy(page):.1f}")
            page.screenshot(path=str(SHOTS / "exhibit-05-splat.png"))
            real = [e for e in errors if "favicon" not in e]
            check("splat exhibit: no console errors", not real, "; ".join(real[:3]))
        if moving_html:                                  # an animated GLB, e.g. from Video → animated 3D model
            errors = []
            page = br.new_page(viewport={"width": 1000, "height": 700})
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(moving_html.as_uri())
            page.wait_for_function("window.__exhibit && window.__exhibit.state !== 'loading'", timeout=60_000)
            check("animated exhibit: starts", page.evaluate("window.__exhibit.state") == "ready", page.evaluate("window.__exhibit.error || ''"))
            t1 = page.evaluate("window.__exhibit.playing()")
            page.wait_for_timeout(1200)
            t2 = page.evaluate("window.__exhibit.playing()")
            check("animated exhibit: the model moves, in a loop", page.evaluate("window.__exhibit.clips") >= 1 and t2 > t1,
                  f"{page.evaluate('window.__exhibit.clips')} clip(s), {t1:.2f} → {t2:.2f} s")
            check("animated exhibit: draws the model", busy(page) > 6, f"σ {busy(page):.1f}")
            page.screenshot(path=str(SHOTS / "exhibit-06-animated.png"))
            check("animated exhibit: no page errors", not errors, "; ".join(errors[:3]))
        br.close()
    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed; screenshots in {SHOTS}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
