"""Drive the installed desktop app (Linux, WebKitGTK) through tauri-driver.

    cargo install tauri-driver --locked          # once
    sudo apt install webkit2gtk-driver xvfb      # WebKitWebDriver + a virtual display
    OPENLIFT_DATA_DIR=/tmp/ol-app xvfb-run -a python tests/ui/app_webdriver.py /usr/bin/openlift-studio

Checks the real packaged app end to end: first-start bootstrap of the private worker runtime with
the bundled uv, worker start and token hand-over, every page, the viewer drawing a splat with Spark
inside WebKitGTK (CSP, workers and WebAssembly allowed), and a clean shutdown of the worker.
"""

from __future__ import annotations

import io
import os
import shutil
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image
from selenium import webdriver
from selenium.webdriver.common.action_chains import ActionChains
from selenium.common.exceptions import WebDriverException
from selenium.webdriver.common.by import By
from selenium.webdriver.common.options import ArgOptions
from selenium.webdriver.support.ui import WebDriverWait

APP = sys.argv[1] if len(sys.argv) > 1 else "/usr/bin/openlift-studio"
SHOTS = Path(os.environ.get("OPENLIFT_UI_SHOTS", "/tmp/app-shots"))
SHOTS.mkdir(parents=True, exist_ok=True)
results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))
    print(("PASS " if ok else "FAIL ") + name + (f" — {detail}" if detail else ""), flush=True)


def shot(d, name: str) -> Image.Image:
    png = d.get_screenshot_as_png()
    (SHOTS / f"{name}.png").write_bytes(png)
    return Image.open(io.BytesIO(png)).convert("L")


def spread(img: Image.Image) -> float:
    return statistics.pstdev(img.resize((160, 100)).getdata())


def worker_call(d, method: str, path: str, body: dict | None = None):
    """Call the app's own worker from inside the webview (same URL + token the UI uses)."""
    return d.execute_async_script("""
        const [method, path, body, done] = arguments;
        (async () => {
          try {
            const st = await window.__TAURI_INTERNALS__.invoke('worker_status');
            const r = await fetch(st.url + path, {method, headers: {'X-OpenLift-Token': st.token,
              'Content-Type': 'application/json'}, body: body ? JSON.stringify(body) : undefined});
            done({status: r.status, json: await r.json()});
          } catch (e) { done({status: 0, json: {detail: String(e)}}); }
        })();
    """, method, path, body)


def storage_roundtrip(d, nav, target: str) -> None:
    start = worker_call(d, "GET", "/api/storage")["json"]
    default = start["default"]
    nav("Settings")
    WebDriverWait(d, 20).until(lambda x: default in x.execute_script("return document.querySelector('.content').innerText"))
    shot(d, "a05-settings-storage")
    check("settings shows the storage folder and its usage", start["usage"]["envs"] > 0,
          f"{default}: envs {start['usage']['envs'] / 1e9:.2f} GB")
    r = worker_call(d, "POST", "/api/storage/change", {"path": target, "mode": "move", "include_jobs": True})
    check("storage move accepted", r["status"] == 200, str(r["json"])[:200])

    def done(path):
        st = worker_call(d, "GET", "/api/storage?sizes=false")["json"]
        return st["path"] == path and not st.get("busy")
    WebDriverWait(d, 900, poll_frequency=2).until(lambda _x: done(target))
    jobs = worker_call(d, "GET", "/api/jobs")["json"]
    mv = sorted((j for j in jobs if j["kind"] == "maintenance"), key=lambda j: j["created"])[-1]
    check("storage moved by the packaged worker; all tools pass their check",
          mv["status"] == "succeeded" and not mv["warnings"], f"{mv['status']} {mv['warnings']}")
    WebDriverWait(d, 20).until(lambda x: target in x.execute_script("return document.querySelector('.content').innerText"))
    shot(d, "a06-settings-moved")
    check("settings page follows the move (live event)", True)
    backends = {b["id"]: b["status"]["state"] for b in worker_call(d, "GET", "/api/backends")["json"]}
    installed = [k for k, v in backends.items() if v == "installed"]
    check("installed tools are still installed in the new place", bool(installed), ", ".join(installed))
    mesh = os.environ.get("OPENLIFT_APP_TEST_MESH")
    if mesh and "cad" in installed:
        r = worker_call(d, "POST", "/api/jobs", {"pipeline": "mesh_to_cad", "inputs": {"mesh": mesh},
                                                "params": {"target_size_mm": 250}})
        jid = r["json"].get("id")
        WebDriverWait(d, 600, poll_frequency=2).until(
            lambda _x: worker_call(d, "GET", f"/api/jobs/{jid}")["json"]["status"] in ("succeeded", "failed", "cancelled"))
        j = worker_call(d, "GET", f"/api/jobs/{jid}")["json"]
        step = next((a["path"] for a in j["artifacts"] if a["path"].endswith(".step")), "")
        check("a job runs from the moved tools and saves into the new folder",
              j["status"] == "succeeded" and step.startswith(target), f"{j['status']} {step}")
    r = worker_call(d, "POST", "/api/storage/change", {"path": default, "mode": "move", "include_jobs": True})
    WebDriverWait(d, 900, poll_frequency=2).until(lambda _x: done(default))
    check("storage moved back to the default folder", not Path(target).exists(), default)


def main() -> int:
    driver_bin = shutil.which("tauri-driver") or str(Path.home() / ".cargo/bin/tauri-driver")
    td = subprocess.Popen([driver_bin, "--port", "4444"], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    time.sleep(2)
    d = None
    try:
        opts = ArgOptions()
        opts.set_capability("browserName", "wry")
        opts.set_capability("tauri:options", {"application": APP})
        t0 = time.time()
        d = webdriver.Remote(command_executor="http://127.0.0.1:4444", options=opts)
        d.set_window_size(1440, 900)
        wait = WebDriverWait(d, 600, poll_frequency=1)

        # first start: bootstrap screen, then the shell once the worker is up
        try:
            WebDriverWait(d, 30).until(lambda x: x.find_elements(By.CSS_SELECTOR, ".boot, .sidebar"))
            if d.find_elements(By.CSS_SELECTOR, ".boot"):
                shot(d, "a01-boot")
        except WebDriverException:
            pass
        wait.until(lambda x: x.find_elements(By.CSS_SELECTOR, ".sidebar") or x.find_elements(By.CSS_SELECTOR, ".boot .callout.err"))
        err = d.find_elements(By.CSS_SELECTOR, ".boot .callout.err")
        check("worker runtime bootstraps and starts", not err, err[0].text if err else f"{time.time() - t0:.0f}s")
        if err:
            shot(d, "a01-boot-error")
            return 1
        status = lambda x: x.execute_script("const s = document.querySelector('.statusbar'); return s ? s.innerText : ''")  # noqa: E731
        WebDriverWait(d, 30).until(lambda x: "Ready" in status(x))
        check("UI connected to the worker (status bar: Ready)", True)
        WebDriverWait(d, 30).until(lambda x: x.find_elements(By.CSS_SELECTOR, ".tool-row"))
        cards = len(d.find_elements(By.CSS_SELECTOR, ".tool-row"))
        check("home lists all tools", cards == 49, f"{cards}")
        shot(d, "a02-home")

        def nav(label: str):
            for n in d.find_elements(By.CSS_SELECTOR, ".sidebar .nav"):
                if n.text.strip() == label:
                    n.click()
                    time.sleep(0.8)
                    return
            raise AssertionError(label)

        nav("Engines")
        n = len(d.find_elements(By.CSS_SELECTOR, ".content .card")) - 1      # minus the "This PC" card
        check("engines page lists every engine", n >= 22, f"{n}")
        shot(d, "a03-engines")
        nav("Settings")
        check("settings page shows this computer", "Data folder" in d.find_element(By.CSS_SELECTOR, ".content").text)
        d.find_element(By.XPATH, "//*[contains(@class,'sidebar')]//a[normalize-space()='About']").click()
        time.sleep(0.8)
        check("about page", "OpenLift Studio" in d.find_element(By.CSS_SELECTOR, ".content").text)

        # viewer: the first splat result of a demo job, if the data folder has one
        nav("Jobs")
        # WebKitWebDriver's element text skips ellipsis-clipped spans, so match on innerText
        text = lambda el: d.execute_script("return arguments[0].innerText", el)  # noqa: E731
        items = [e for e in d.find_elements(By.CSS_SELECTOR, ".job-item") if "Gaussian splat" in text(e)]
        if items:
            items[0].click()
            time.sleep(1)
            btn = [a for a in d.find_elements(By.CSS_SELECTOR, ".artifact") if "Gaussian splat (" in text(a)]
            btn[0].find_element(By.XPATH, ".//button[contains(., 'View')]").click()
            WebDriverWait(d, 120).until(lambda x: x.find_elements(By.CSS_SELECTOR, ".viewer .hud .badge")
                                        or x.find_elements(By.CSS_SELECTOR, ".viewer .callout.err"))
            time.sleep(4)
            img = shot(d, "a04-viewer-splat")
            errs = d.find_elements(By.CSS_SELECTOR, ".viewer .callout.err")
            check("splat viewer works in the desktop webview", not errs and spread(img) > 6,
                  errs[0].text if errs else f"std {spread(img):.1f}")
            # 2.0: measure / hotspot tools sit under the viewer's controls (placed with ResizeObserver)
            box = d.execute_script("""const r = (s) => { const e = document.querySelector(s); return e && e.getBoundingClientRect(); };
              const c = r('.viewer .hud .panel.row'), t = r('.viewer .tool-bar');
              return c && t ? [Math.round(c.bottom), Math.round(t.top)] : null;""")
            check("viewer tools below the controls, not over them", bool(box) and box[1] >= box[0], str(box))
        else:
            print("(no demo jobs in the data folder: viewer check skipped)")

        # 2.1: a song (tests/ui/audio_ui.py prepare <data dir>) in WebKitGTK: GStreamer plays and decodes it
        nav("Library")
        song = d.execute_script("""const t = [...document.querySelectorAll('.tile')].find((e) => e.innerText.includes('Song 1'));
            if (!t) return false; t.dispatchEvent(new MouseEvent('dblclick', {bubbles: true})); return true;""")
        if song:
            try:
                WebDriverWait(d, 30, poll_frequency=0.5).until(lambda x: x.execute_script(
                    "const a = document.querySelector('.audio-view audio'); return !!a && a.readyState >= 1;"))
                WebDriverWait(d, 30, poll_frequency=0.5).until(lambda x: x.execute_script(
                    "const c = document.querySelector('.audio-view canvas.wave'); return !!c && c.dataset.state !== 'loading';"))
                state = d.execute_script("""return {dur: document.querySelector('.audio-view audio').duration,
                    wave: document.querySelector('.audio-view canvas.wave').dataset.state,
                    lines: document.querySelectorAll('.audio-view .lyric-line').length};""")
                shot(d, "a06-song")
                check("song in the desktop webview: plays, waveform, timed lyrics",
                      abs(state["dur"] - 8.0) < 0.2 and state["wave"] == "ready" and state["lines"] == 4, str(state))
            except Exception as e:  # noqa: BLE001
                shot(d, "a06-song")
                check("song in the desktop webview: plays, waveform, timed lyrics", False, str(e)[:200])
        else:
            print("(no prepared song: see tests/ui/audio_ui.py prepare)")

        # 2.2: narration with WebVTT captions, and a video with an .srt beside it, in WebKitGTK
        nav("Library")
        narr = d.execute_script("""const t = [...document.querySelectorAll('.tile')].find((e) => e.innerText.includes('Narration intro.kn'));
            if (!t) return false; t.dispatchEvent(new MouseEvent('dblclick', {bubbles: true})); return true;""")
        if narr:
            try:
                WebDriverWait(d, 30, poll_frequency=0.5).until(lambda x: x.execute_script(
                    "return document.querySelectorAll('.audio-view .lyric-line').length === 2;"))
                first_line = d.execute_script("return document.querySelector('.audio-view .lyric-line').innerText;")
                check("narration in the desktop webview: Kannada captions from .vtt", "ಸ್ವಾಗತ" in first_line, first_line)
            except Exception as e:  # noqa: BLE001
                check("narration in the desktop webview: Kannada captions from .vtt", False, str(e)[:200])
            nav("Library")
            d.execute_script("""const t = [...document.querySelectorAll('.tile')].find((e) => e.innerText.includes('Talk with subtitles'));
                if (t) t.dispatchEvent(new MouseEvent('dblclick', {bubbles: true}));""")
            try:
                WebDriverWait(d, 30, poll_frequency=0.5).until(lambda x: x.execute_script(
                    "const v = document.querySelector('video[data-subtitles=yes]'); return !!v && v.textTracks.length > 0;"))
                cue = d.execute_async_script("""const done = arguments[arguments.length - 1];
                    const tr = document.querySelector('video').textTracks[0]; tr.mode = 'showing';
                    let n = 0; const tick = () => { if (tr.cues && tr.cues.length) done(tr.cues[0].text);
                      else if (++n > 60) done(''); else setTimeout(tick, 100); }; tick();""")
                shot(d, "a07-subtitles")
                check("video subtitles in the desktop webview (.srt beside it)", "Kalaburagi" in (cue or ""), cue or "")
            except Exception as e:  # noqa: BLE001
                check("video subtitles in the desktop webview (.srt beside it)", False, str(e)[:200])
        else:
            print("(no prepared narration: see tests/ui/audio_ui.py prepare)")

        # 2.7 (tests/ui/studio_ui.py prepare <folder>, then: add <folder> <data dir>): motion, before and after, a place
        # seen from the inside, and the part painter, in WebKitGTK
        def tile(label: str) -> bool:
            nav("Library")
            return d.execute_script("""const t = [...document.querySelectorAll('.tile')].find((e) => e.innerText.includes(arguments[0]));
                if (!t) return false; t.dispatchEvent(new MouseEvent('dblclick', {bubbles: true})); return true;""", label)

        def tried(name: str, picture: str, fn) -> None:
            try:
                ok, detail = fn()
            except Exception as e:  # noqa: BLE001
                ok, detail = False, f"{type(e).__name__}: {str(e)[:200]}"
            shot(d, picture)
            check(name, ok, str(detail))

        js = d.execute_script
        until = lambda expr, s=30: WebDriverWait(d, s, poll_frequency=0.4).until(lambda x: x.execute_script("return " + expr))  # noqa: E731
        if tile("Motion 1"):
            def motion():
                until("[...document.querySelectorAll('.viewer .hud .badge')].some((e) => e.innerText.includes('Body motion'))", 60)
                clock = "[...document.querySelectorAll('.anim-bar span')].pop().innerText"
                until(f"!!document.querySelector('.anim-bar') && {clock}.includes('/')")
                a = js("return " + clock)
                time.sleep(1.2)
                b = js("return " + clock)
                return a != b, f"{a} → {b}"
            tried("body motion plays in the desktop webview", "a08-motion", motion)

            def compared():
                assert tile("Version 1")
                until("!!document.querySelector('.img-stage.cmp .split')")
                until("[...document.querySelectorAll('.img-stage img')].length >= 2 && [...document.querySelectorAll('.img-stage img')].every((i) => i.naturalWidth > 0)")
                r = js("const r = document.querySelector('.img-stage').getBoundingClientRect(); return [r.x, r.y, r.width, r.height]")
                ActionChains(d).move_by_offset(0, 0).perform()
                stage = d.find_element(By.CSS_SELECTOR, ".img-stage")
                ActionChains(d).move_to_element_with_offset(stage, 0, int(-r[3] * 0.2)).click_and_hold().move_by_offset(int(-r[2] * 0.25), 0).release().perform()
                time.sleep(0.4)
                left = js("return parseFloat(document.querySelector('.split').style.left)")
                return 20 < left < 30, f"line at {left:.0f} %"
            tried("before and after by dragging in the desktop webview", "a09-before-after", compared)

            def place():
                assert tile("360° place")
                until("!!document.querySelector('.viewer .hud .badge')", 90)
                time.sleep(4)
                sd = spread(shot(d, "a10-place"))
                hint = js("return document.querySelector('.viewer').innerText")
                return sd > 6 and "look around" in hint, f"std {sd:.1f}"
            tried("a place opens from the inside in the desktop webview", "a10-place", place)

            def painter():
                data = worker_call(d, "GET", "/api/system")
                photo = Path(os.environ.get("OPENLIFT_DATA_DIR") or data["data_dir"]) / "photos" / "yard.png"
                nav("Image Studio")
                next(e for e in d.find_elements(By.CSS_SELECTOR, ".subbar .seg-item") if "Change part" in text(e)).click()
                WebDriverWait(d, 20, poll_frequency=0.4).until(lambda x: x.execute_script(
                    "return !window.dispatchEvent(new CustomEvent('openlift-drop', {detail: [arguments[0]], cancelable: true}));", str(photo)))
                until("!!document.querySelector('.ws-left .previews img')")
                button = lambda label: next(e for e in d.find_elements(By.CSS_SELECTOR, "button") if label in text(e))  # noqa: E731
                button("Paint the part").click()
                until("!!document.querySelector('.painter canvas')")
                time.sleep(0.5)
                c = d.find_element(By.CSS_SELECTOR, ".painter canvas")
                ActionChains(d).move_to_element_with_offset(c, -40, 20).click_and_hold().move_by_offset(40, 6).move_by_offset(40, -6).release().perform()
                time.sleep(0.3)
                shot(d, "a11-painter")
                button("Use it").click()
                until("!document.querySelector('.painter') && document.querySelectorAll('.ws-left .previews img').length >= 2")
                button("Change what is painted").click()                       # opens with what was painted before
                until("!!document.querySelector('.painter canvas') && ![...document.querySelectorAll('.painter button')].find((b) => b.innerText.includes('Use it')).disabled")
                inked = js("""const c = document.querySelector('.painter canvas'), a = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
                    let n = 0; for (let i = 3; i < a.length; i += 4) n += a[i] > 0; return 100 * n / (c.width * c.height);""")
                button("Cancel").click()
                return 0.3 < inked < 20, f"{inked:.1f} % painted"
            tried("painting a part in the desktop webview, and painting on later", "a12-painted", painter)
        else:
            print("(no prepared 2.7 results: see tests/ui/studio_ui.py add)")

        # 1.2.0: Draco/Basis decoders are inside the app; files made elsewhere open in WebKitGTK
        wasm = d.execute_async_script("""
            const done = arguments[arguments.length - 1];
            Promise.all(["draco/draco_decoder.wasm", "basis/basis_transcoder.wasm"].map((u) =>
              fetch(u).then(async (r) => r.ok && new Uint8Array(await r.arrayBuffer()).slice(0, 4).join(",") === "0,97,115,109")))
              .then(done, (e) => done(String(e)));""")
        check("glTF decoders (Draco, KTX2) ship inside the app", wasm == [True, True], str(wasm))
        nav("Jobs")
        items = [e for e in d.find_elements(By.CSS_SELECTOR, ".job-item") if "Files from elsewhere" in text(e)]
        if items:
            items[0].click()
            time.sleep(1)
            labels = [text(a).split("\n")[0] for a in d.find_elements(By.CSS_SELECTOR, ".artifact")]
            for label in labels:
                art = next(a for a in d.find_elements(By.CSS_SELECTOR, ".artifact") if text(a).split("\n")[0] == label)
                art.find_element(By.XPATH, ".//button[contains(., 'View')]").click()
                WebDriverWait(d, 240).until(lambda x: x.find_elements(By.CSS_SELECTOR, ".viewer .hud .badge")
                                            or x.find_elements(By.CSS_SELECTOR, ".viewer .callout.err"))
                time.sleep(2)
                img = shot(d, "a05-" + "".join(c if c.isalnum() else "-" for c in label))
                errs = d.find_elements(By.CSS_SELECTOR, ".viewer .callout.err")
                if errs and d.find_elements(By.XPATH, "//div[contains(@class,'callout')]//button[contains(., 'Open Engines')]"):
                    check(f"viewer, {label}: asks for its tool", "Engines" in errs[0].text, errs[0].text[:120])
                else:
                    check(f"viewer, {label}", not errs and spread(img) > 3, errs[0].text[:160] if errs else f"std {spread(img):.1f}")
                nav("Jobs")
                time.sleep(0.5)
        else:
            print("(no 'Files from elsewhere' job: see tests/ui/viewer_formats.py prepare)")

        # optional: move the storage folder from inside the desktop app and back
        target = os.environ.get("OPENLIFT_APP_STORAGE_TEST")
        if target:
            storage_roundtrip(d, nav, target)
        return 0
    except Exception as e:  # noqa: BLE001 — report, then clean up below
        check("app test ran to the end", False, f"{type(e).__name__}: {str(e).strip()[:300]}")
        if d is not None:
            try:
                shot(d, "zz-failure")
            except WebDriverException:
                pass
        return 1
    finally:
        if d is not None:
            try:
                d.quit()
            except WebDriverException:
                pass
        td.send_signal(signal.SIGTERM)
        td.wait(timeout=10)
        # an AppImage launcher may leave the real app running after WebDriver kills the launcher:
        # end it the way a desktop session would (SIGTERM), then expect the worker to follow
        for pid in subprocess.run(["pgrep", "-x", "openlift-studio"], capture_output=True, text=True).stdout.split():
            os.kill(int(pid), signal.SIGTERM)
        data = os.environ.get("OPENLIFT_DATA_DIR") or str(Path.home() / ".local/share/openlift-studio")
        for _ in range(20):  # the worker notices the app is gone (stdin EOF / parent watch) within seconds
            time.sleep(0.5)
            left = subprocess.run(["pgrep", "-f", f"openlift_worker.*--data-dir {data}"], capture_output=True, text=True).stdout.split()
            if not left:
                break
        check("worker exits with the app", not left, " ".join(left))
        failed = [r for r in results if not r[1]]
        print(f"\n{len(results) - len(failed)}/{len(results)} checks passed; screenshots in {SHOTS}")
        if failed:
            sys.exit(1)


if __name__ == "__main__":
    sys.exit(main())
