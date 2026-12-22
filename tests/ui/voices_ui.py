"""My voices in the browser: the voice picker in Text → Narration and the voice changer, the voice card
(reference, speaker, consent), deleting a voice, and the Clone a voice form.

    python3 tests/ui/voices_ui.py prepare /tmp/ol-voices
    (start a worker with --data-dir /tmp/ol-voices on port 8770)
    OPENLIFT_UI_URL=http://127.0.0.1:8770 python3 tests/ui/voices_ui.py run /tmp/ol-voices
"""

from __future__ import annotations

import json
import math
import os
import re
import struct
import sys
import wave
from pathlib import Path

URL = os.environ.get("OPENLIFT_UI_URL", "http://127.0.0.1:8770")
TOKEN = os.environ.get("OPENLIFT_UI_TOKEN", "testtoken")
CHROME = os.environ.get("OPENLIFT_CHROME", "/usr/bin/google-chrome")
SHOTS = Path(os.environ.get("OPENLIFT_UI_SHOTS", "/tmp/ui-voices"))
VID = "curator-kannada-20261222-120000"


def prepare(data: Path) -> None:
    d = data / "voices" / VID
    d.mkdir(parents=True, exist_ok=True)
    with wave.open(str(d / "reference.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(b"".join(struct.pack("<h", int(6000 * math.sin(2 * math.pi * 160 * i / 24000)))
                               for i in range(24000 * 9)))
    (d / "voice.json").write_text(json.dumps({
        "name": "Curator", "language": "kn", "transcript": "ಈ ಉಗಿ ಎಂಜಿನ್ ತುಂಬಾ ಹಳೆಯದು.", "speaker": "A. Srivastava",
        "consent": {"basis": "self", "speaker": "A. Srivastava", "statement": "own voice", "confirmed": "2026-12-22T12:00:00"},
        "reference_seconds": 9.0, "created": 1798000000}, ensure_ascii=False))


def run(data: Path) -> int:
    from playwright.sync_api import sync_playwright

    SHOTS.mkdir(parents=True, exist_ok=True)
    results: list[tuple[str, bool]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append((name, bool(ok)))
        print(("PASS " if ok else "FAIL ") + name + (f" — {detail}" if detail else ""), flush=True)

    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=CHROME, args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        errs: list[str] = []
        page.on("pageerror", lambda e: errs.append(str(e)))
        page.on("dialog", lambda d: d.accept())
        page.goto(f"{URL}/#token={TOKEN}")
        page.locator(".sidebar").wait_for(timeout=30_000)
        page.locator(".sidebar .nav", has_text="Audio").click()
        tabs = page.locator(".subbar .seg-item").all_inner_texts()
        check("Audio has Clone a voice and the voice changer", any("Clone a voice" in t for t in tabs)
              and any("Another voice" in t for t in tabs), str(tabs))
        field = lambda label: page.locator(".ws .field").filter(  # noqa: E731
            has=page.locator("label", has_text=re.compile("^" + re.escape(label)))).first

        page.locator(".subbar .seg-item", has_text="Text → Narration").click()
        check("built-in voices first: no voice picker yet", page.locator(".voice-field").count() == 0
              and field("Voice").count() == 1)
        field("Engine").locator("select").select_option("clone")
        sel = page.locator(".voice-field select")
        sel.wait_for(timeout=10_000)
        opts = sel.locator("option").all_inner_texts()
        check("My voice lists the cloned voice with its language", "Curator · Kannada" in opts, str(opts))
        check("the male/female choice hides for a cloned voice", page.locator(".ws .field label", has_text=re.compile("^Voice$")).count() == 0)
        sel.select_option(VID)
        card = page.locator(".voice-card")
        card.wait_for(timeout=10_000)
        src = card.locator("audio").get_attribute("src") or ""
        check("the card plays the reference recording", "reference.wav" in src, src[:120])
        check("the card says whose voice and on what consent", "A. Srivastava (own voice)" in card.inner_text(),
              card.inner_text()[:160])
        page.screenshot(path=str(SHOTS / "narration-my-voice.png"))

        page.locator(".subbar .seg-item", has_text="Another voice").click()
        opts = page.locator(".voice-field select option").all_inner_texts()
        check("the voice changer offers the same voices", "Curator · Kannada" in opts, str(opts))
        page.locator(".voice-field select").select_option(VID)
        page.locator(".voice-card button", has_text="Delete voice").click()
        page.locator(".voice-field a", has_text="Clone a voice").wait_for(timeout=10_000)
        check("deleting asks, removes the voice and its folder", not (data / "voices" / VID).exists())
        page.locator(".voice-field a", has_text="Clone a voice").click()
        active = page.locator(".subbar .seg-item.active").inner_text()
        check("‘Clone a voice’ opens the clone tool", "Clone a voice" in active, active)
        consent = field("Consent").locator("option").all_inner_texts()
        check("cloning asks for consent first", consent[:1] == ["Choose…"] and "This is my own voice" in consent
              and "The speaker agreed to have their voice cloned" in consent, str(consent))
        check("the speaker's name is asked only with permission", field("Speaker's name").count() == 0)
        field("Consent").locator("select").select_option("permission")
        check("…and appears for permission", field("Speaker's name").count() == 1)
        page.screenshot(path=str(SHOTS / "clone-a-voice.png"))
        check("no page errors", not errs, "; ".join(errs[:3]))
        browser.close()
    passed = sum(ok for _, ok in results)
    print(f"\n{passed}/{len(results)} checks passed; screenshots in {SHOTS}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "prepare":
        prepare(Path(sys.argv[2]))
        sys.exit(0)
    sys.exit(run(Path(sys.argv[2] if len(sys.argv) > 2 else "/tmp/ol-voices")))
