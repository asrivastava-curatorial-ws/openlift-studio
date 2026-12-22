"""Jobs → Clean up and the Failed filter, in a real browser against a real worker.

    python3 tests/ui/jobs_cleanup_ui.py prepare /tmp/ol-cleanup      # four jobs: 2 failed-ish, 2 old successes
    (start a worker with --data-dir /tmp/ol-cleanup on port 8769)
    OPENLIFT_UI_URL=http://127.0.0.1:8769 python3 tests/ui/jobs_cleanup_ui.py run /tmp/ol-cleanup
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

URL = os.environ.get("OPENLIFT_UI_URL", "http://127.0.0.1:8769")
TOKEN = os.environ.get("OPENLIFT_UI_TOKEN", "testtoken")
CHROME = os.environ.get("OPENLIFT_CHROME", "/usr/bin/google-chrome")
SHOTS = Path(os.environ.get("OPENLIFT_UI_SHOTS", "/tmp/ui-cleanup"))
DAY = 86400
JOBS = [  # id, pipeline, title, status, days old
    ("20261220-100000-text_to_cad-aaaaaa", "text_to_cad", "Text → CAD · mounting plate", "failed", 1),
    ("20261220-110000-transcribe-bbbbbb", "transcribe", "Speech → Subtitles · talk.mp4", "cancelled", 1),
    ("20261101-090000-image_to_svg-cccccc", "image_to_svg", "Image → SVG · logo.png", "succeeded", 50),
    ("20261101-080000-learn_style-dddddd", "learn_style", "Songs → House style · 3 songs", "succeeded", 50),
]


def prepare(data: Path) -> None:
    jobs = data / "jobs"
    for jid, pipe, title, status, days in JOBS:
        d = jobs / jid
        (d / "out").mkdir(parents=True, exist_ok=True)
        (d / "out" / "result.bin").write_bytes(b"x" * 300_000)
        t = time.time() - days * DAY
        (d / "job.json").write_text(json.dumps({
            "id": jid, "kind": "pipeline", "pipeline": pipe, "title": title, "inputs": {}, "params": {},
            "steps": [], "job_dir": str(d), "status": status, "progress": 1.0 if status == "succeeded" else 0.4,
            "message": "Done" if status == "succeeded" else status, "created": t, "started": t, "ended": t + 60,
            "error": "stopped" if status == "failed" else None, "artifacts": [], "outputs": {}, "warnings": []}))


def run(data: Path) -> int:
    from playwright.sync_api import sync_playwright

    SHOTS.mkdir(parents=True, exist_ok=True)
    results: list[tuple[str, bool]] = []
    dialogs: list[str] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append((name, bool(ok)))
        print(("PASS " if ok else "FAIL ") + name + (f" — {detail}" if detail else ""), flush=True)

    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=CHROME, args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))

        def on_dialog(d):
            dialogs.append(d.message)
            d.accept()
        page.on("dialog", on_dialog)
        page.goto(f"{URL}/#token={TOKEN}")
        page.locator(".sidebar").wait_for(timeout=30_000)
        page.locator(".sidebar .nav", has_text="Jobs").click()
        page.locator(".job-item").first.wait_for(timeout=15_000)
        items = lambda: page.locator(".job-item .title").all_inner_texts()  # noqa: E731
        check("the list shows all four jobs", len(items()) == 4, str(items()))
        failed_btn = page.locator(".topbar button", has_text="Failed (")
        check("a Failed filter counts failed and cancelled jobs", failed_btn.inner_text().strip() == "Failed (2)",
              failed_btn.inner_text())
        failed_btn.click()
        check("the Failed filter shows only those two", sorted(items()) == sorted(t for _, _, t, s, _ in JOBS
                                                                                   if s in ("failed", "cancelled")), str(items()))
        page.get_by_role("button", name="All", exact=True).click()

        page.locator(".topbar button", has_text="Clean up").click()
        menu = page.locator(".menu .menu-item")
        check("Clean up offers failed jobs and three ages", menu.count() == 4 and "Failed, cancelled and interrupted"
              in menu.first.inner_text(), str(menu.all_inner_texts()))
        page.screenshot(path=str(SHOTS / "cleanup-menu.png"))
        menu.first.click()
        page.wait_for_function("document.querySelectorAll('.job-item').length === 2", timeout=15_000)
        check("it asked first, with the count and size", bool(dialogs) and dialogs[-1].startswith(
            "Delete 2 jobs and their folders (") and "Their results" not in dialogs[-1], dialogs[-1] if dialogs else "")
        check("the failed and cancelled jobs are gone from the list and the disk",
              not (data / "jobs" / JOBS[0][0]).exists() and not (data / "jobs" / JOBS[1][0]).exists(), str(items()))

        page.locator(".topbar button", has_text="Clean up").click()
        page.locator(".menu .menu-item", has_text="older than 30 days").click()
        page.wait_for_function("document.querySelectorAll('.job-item').length === 1", timeout=15_000)
        msg = dialogs[-1] if dialogs else ""
        check("old results: the warning says results go and House styles stay",
              msg.startswith("Delete 1 job and its folder (") and "Its results are deleted too." in msg
              and "1 House style job(s) are kept" in msg, msg)
        check("the House style job stays, with its folder", items() == [JOBS[3][2]]
              and (data / "jobs" / JOBS[3][0] / "out" / "result.bin").exists(), str(items()))

        page.locator(".topbar button", has_text="Clean up").click()
        page.locator(".menu .menu-item", has_text="Failed, cancelled").click()
        page.locator(".toast", has_text="Nothing to clean up").wait_for(timeout=10_000)
        check("nothing left to clean up is said, without a question", len(dialogs) == 2)
        page.screenshot(path=str(SHOTS / "after-cleanup.png"))
        check("no page errors", not errors, "; ".join(errors[:3]))
        browser.close()
    passed = sum(ok for _, ok in results)
    print(f"\n{passed}/{len(results)} checks passed; screenshots in {SHOTS}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "prepare":
        prepare(Path(sys.argv[2]))
        sys.exit(0)
    sys.exit(run(Path(sys.argv[2] if len(sys.argv) > 2 else "/tmp/ol-cleanup")))
