"""Audio workspace and the song view, in Chrome (Playwright), against a running worker.

    python3 tests/ui/audio_ui.py prepare <data dir>   # before starting the worker: a finished Text → Song job
    OPENLIFT_UI_URL=http://127.0.0.1:8765 python3 tests/ui/audio_ui.py run

The prepared song is an 8-second WAV with a tune, four timed lyric lines (.lrc) and the .json Text → Song writes
beside each song, so the waveform, the lyrics that follow the song and the song's details are checked without
ACE-Step (the GPU smoke test makes real songs).
"""

from __future__ import annotations

import json
import math
import os
import re
import struct
import subprocess
import sys
import time
import wave
from pathlib import Path

URL = os.environ.get("OPENLIFT_UI_URL", "http://127.0.0.1:8765")
TOKEN = os.environ.get("OPENLIFT_UI_TOKEN", "testtoken")
SHOTS = Path(os.environ.get("OPENLIFT_UI_SHOTS", "/tmp/ui-audio"))
CHROME = os.environ.get("OPENLIFT_CHROME", "/usr/bin/google-chrome")
JOB = "20261219-100000-text_to_song-au0001"
LINES = [(0.5, "Clouds roll over the city"), (2.5, "Rain on the tin roof sings"), (4.5, "बारिश की बूँदें"),
         (6.5, "Sleep now, little one")]


def tune(path: Path, seconds: float = 8.0, sr: int = 22050) -> None:
    """A melody whose loudness rises and falls, so the waveform has a shape."""
    notes = [262, 294, 330, 349, 392, 440, 494, 523]
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2), w.setsampwidth(2), w.setframerate(sr)
        frames = bytearray()
        for i in range(int(seconds * sr)):
            t = i / sr
            f = notes[int(t) % len(notes)]
            amp = 0.15 + 0.75 * abs(math.sin(math.pi * t / 4))
            v = int(32767 * amp * math.sin(2 * math.pi * f * t) * 0.8)
            frames += struct.pack("<hh", v, v)
        w.writeframes(bytes(frames))


def prepare(data: Path) -> None:
    jd = data / "jobs" / JOB
    songs = jd / "songs"
    songs.mkdir(parents=True, exist_ok=True)
    song = songs / "monsoon-song-1.wav"
    tune(song)
    song.with_suffix(".lrc").write_text("".join(f"[{int(t // 60):02d}:{t % 60:05.2f}]{s}\n" for t, s in LINES), encoding="utf-8")
    lyrics = "[Verse]\n" + "\n".join(s for _, s in LINES)
    song.with_suffix(".json").write_text(json.dumps({
        "generator": "OpenLift Studio + ACE-Step 1.5 (2e59c9d)", "model": "acestep-v15-turbo",
        "planner": "acestep-5Hz-lm-1.7B (vllm)", "task": "text2music", "caption": "monsoon folk, tabla, soft female vocals",
        "lyrics": lyrics, "instrumental": False, "vocal_language": "hi", "bpm": 96, "keyscale": "A minor",
        "timesignature": "4", "duration": 8.0, "seed": 7, "created": "2026-12-19T10:00:00+0530",
        "licence": "Made with ACE-Step 1.5 (MIT). Its model card allows commercial use of generated music."}, indent=2),
        encoding="utf-8")
    txt = songs / "monsoon-song-lyrics.txt"
    txt.write_text(f"Style: monsoon folk, tabla, soft female vocals\n\n{lyrics}\n", encoding="utf-8")
    now = time.time()
    job = {"id": JOB, "kind": "pipeline", "pipeline": "text_to_song", "title": "Text → Song · monsoon folk",
           "inputs": {}, "params": {"mode": "lyrics", "prompt": "monsoon folk, tabla, soft female vocals"}, "steps": [],
           "job_dir": str(jd), "status": "succeeded", "progress": 1.0, "message": "Done", "created": now, "started": now,
           "ended": now, "error": None, "outputs": {"song_path": str(song), "song_paths": [str(song)], "lyrics_path": str(txt)},
           "artifacts": [{"kind": "audio", "path": str(song), "label": "Song 1 · 0:08 · seed 7", "step": "compose"},
                         {"kind": "file", "path": str(txt), "label": "Lyrics and style", "step": "compose"}],
           "warnings": []}
    (jd / "job.json").write_text(json.dumps(job, indent=1))
    (jd / "log.txt").write_text("test job\n")
    print("prepared", jd)
    prepare_narration_and_video(data)


NARRATION_JOB = "20261219-100500-text_to_speech-au0002"
CUES = [(0.2, 2.6, "ವಿಜ್ಞಾನ ವಸ್ತುಸಂಗ್ರಹಾಲಯಕ್ಕೆ ಸ್ವಾಗತ."), (3.0, 5.6, "ಈ ಎಂಜಿನ್ ೧೯೨೩ರಲ್ಲಿ ನಿರ್ಮಾಣವಾಯಿತು.")]


def vtt(cues) -> str:
    ts = lambda t: f"00:00:{int(t):02d}.{int(round(t % 1 * 1000)):03d}"  # noqa: E731
    return "WEBVTT\n\n" + "\n".join(f"{ts(a)} --> {ts(b)}\n{text}\n" for a, b, text in cues)


def prepare_narration_and_video(data: Path) -> None:
    """A Text → Narration result (captions as .vtt only, no .lrc) and a video with subtitles beside it."""
    jd = data / "jobs" / NARRATION_JOB
    sp = jd / "speech"
    sp.mkdir(parents=True, exist_ok=True)
    wav = sp / "intro.kn.wav"
    tune(wav, 6.0)
    (sp / "intro.kn.vtt").write_text(vtt(CUES), encoding="utf-8")
    vd = jd / "videos"
    vd.mkdir(parents=True, exist_ok=True)
    video = vd / "talk.mp4"
    try:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        ff = "ffmpeg"
    subprocess.run([ff, "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=25", "-t", "6",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video)], check=True)
    (vd / "talk.srt").write_text("1\n00:00:00,500 --> 00:00:04,000\nThis bronze lamp is from Kalaburagi.\n", encoding="utf-8")
    now = time.time()
    job = {"id": NARRATION_JOB, "kind": "pipeline", "pipeline": "text_to_speech", "title": "Text → Narration · ವಿಜ್ಞಾನ",
           "inputs": {}, "params": {"language": "kn"}, "steps": [], "job_dir": str(jd), "status": "succeeded",
           "progress": 1.0, "message": "Done", "created": now + 1, "started": now + 1, "ended": now + 1, "error": None,
           "outputs": {"speech_path": str(wav)},
           "artifacts": [{"kind": "audio", "path": str(wav), "label": "Narration intro.kn · 0:06", "step": "speak"},
                         {"kind": "video", "path": str(video), "label": "Talk with subtitles", "step": "speak"}],
           "warnings": []}
    (jd / "job.json").write_text(json.dumps(job, indent=1))
    (jd / "log.txt").write_text("test job\n")


def run() -> int:
    from playwright.sync_api import sync_playwright

    SHOTS.mkdir(parents=True, exist_ok=True)
    results: list[tuple[str, bool, str]] = []
    console: list[str] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append((name, bool(ok), detail))
        print(("PASS " if ok else "FAIL ") + name + (f" — {detail}" if detail else ""), flush=True)

    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=CHROME, args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader",
                                                                    "--autoplay-policy=no-user-gesture-required"])
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.on("console", lambda m: console.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: console.append(str(e)))
        page.goto(f"{URL}/#token={TOKEN}")
        page.locator(".sidebar").wait_for(timeout=30_000)

        # the Audio workspace and the Text → Song form
        page.locator(".sidebar .nav", has_text="Audio").click()
        tabs = page.locator(".subbar .seg-item").all_inner_texts()
        check("Audio workspace has Text → Song and Song editing", any("Text → Song" in t for t in tabs)
              and any("Song editing" in t for t in tabs), str(tabs))
        page.locator(".subbar .seg-item", has_text="Text → Song").click()
        # a field by the start of its label ("Lyrics" must not match "Timed lyrics"); text boxes sit on the left
        fields = lambda label: page.locator(".ws .field").filter(  # noqa: E731
            has=page.locator("label", has_text=re.compile("^" + re.escape(label))))
        field = lambda label: fields(label).first  # noqa: E731
        check("starts from a description; no lyrics box yet", field("Make it from").locator("select").input_value() == "describe"
              and fields("Lyrics").count() == 0 and fields("Describe the song").locator("textarea").count() == 1)
        langs = field("Vocal language").locator("option").count()
        check("all of ACE-Step's vocal languages are offered", langs == 51, f"{langs} options")
        field("Make it from").locator("select").select_option("lyrics")
        check("‘My lyrics’ shows the lyrics box", field("Lyrics").locator("textarea").count() == 1)
        field("Describe the song").locator("textarea").fill("monsoon folk, tabla, soft female vocals")
        callout = page.locator(".ws-right .callout").all_inner_texts()
        check("says what to install or which GPU is needed first", any("ACE-Step" in c or "NVIDIA" in c for c in callout), " | ".join(callout)[:160])
        page.screenshot(path=str(SHOTS / "au-01-workspace.png"))

        # the song in the Viewer: waveform, player, lyrics that follow, details
        page.locator(".sidebar .nav", has_text="Library").click()
        page.locator(".subbar .seg-item", has_text="Audio").first.click()
        tiles = page.locator(".tile", has_text="Song 1")
        check("Library: the Audio filter shows the song", tiles.count() >= 1)
        tiles.first.dblclick()
        page.locator(".audio-view").wait_for(timeout=20_000)
        page.wait_for_function("() => { const a = document.querySelector('.audio-view audio'); return a && a.readyState >= 1; }",
                               timeout=20_000)
        check("the player loads the song", True)
        page.locator(".audio-view canvas.wave[data-state=ready]").wait_for(timeout=20_000)   # decoded and drawn
        page.wait_for_timeout(300)
        bars = page.evaluate("""() => { const c = document.querySelector('.audio-view canvas.wave');
            const g = c.getContext('2d'), w = c.width, h = c.height, cols = [];
            for (const f of [0.25, 0.5, 0.75]) { const d = g.getImageData(Math.floor(w * f), 0, 1, h).data;
              let n = 0; for (let i = 3; i < d.length; i += 4) if (d[i] > 0) n++; cols.push(n / h); }
            return cols; }""")
        # loudness 0.15 + 0.75·|sin(πt/4)|: loudest at 2 s and 6 s, quietest at 4 s (the middle)
        check("the waveform follows the tune's loudness", bars[0] > 0.7 and bars[2] > 0.7 and bars[1] < 0.3,
              str([round(b, 2) for b in bars]))
        lines = page.locator(".audio-view .lyric-line")
        check("four timed lyric lines, Devanagari too", lines.count() == 4 and "बारिश" in lines.nth(2).inner_text())
        page.evaluate("() => { const a = document.querySelector('.audio-view audio'); a.currentTime = 3.0; }")
        page.wait_for_function("() => (document.querySelector('.audio-view .lyric-line.current') || {}).textContent?.includes('tin roof')",
                               timeout=5_000)
        check("the line being sung is highlighted (at 0:03)", True)
        lines.nth(3).click()
        page.wait_for_timeout(600)
        t = page.evaluate("document.querySelector('.audio-view audio').currentTime")
        check("clicking a line plays from it", 6.4 <= t <= 7.9, f"{t:.2f} s")
        page.evaluate("document.querySelector('.audio-view audio').pause()")
        side = page.locator(".audio-view .audio-side").inner_text()
        check("the song's details: tempo, key, seed, style", all(s in side for s in ("96 BPM", "A minor", "7", "monsoon folk", "Hindi")), side[:120])
        box = page.locator(".audio-view canvas.wave").bounding_box()
        page.mouse.click(box["x"] + box["width"] * 0.25, box["y"] + box["height"] / 2)
        page.wait_for_timeout(400)
        t = page.evaluate("document.querySelector('.audio-view audio').currentTime")
        check("clicking the waveform seeks", 1.6 <= t <= 2.6, f"{t:.2f} s")
        page.screenshot(path=str(SHOTS / "au-02-song.png"))

        # Send to → Song editing
        page.locator(".topbar button[title='Use this file in another tool']").click()
        items = page.locator(".menu .menu-item").all_inner_texts()
        check("Send to offers Song editing", any("Song editing" in i for i in items), " | ".join(items)[:200])
        page.locator(".menu .menu-item", has_text="Song editing").first.click()
        page.wait_for_timeout(800)
        check("Song editing opens with the song as its input", page.locator(".ws-left", has_text="monsoon-song-1.wav").count() == 1)
        field("Change").locator("select").select_option("repaint")
        check("‘Redo a section’ asks for From and To", field("From").count() == 1 and field("To").count() == 1)

        # 2.2: the audio suite's tools in the Audio workspace, and Text → Narration's form
        page.locator(".sidebar .nav", has_text="Audio").click()
        tabs = " | ".join(page.locator(".subbar .seg-item").all_inner_texts())
        wanted = ("Text → Narration", "Speech → Subtitles", "Song → Stems", "Kiosk-ready audio", "Narration + music",
                  "Song → Lyric video", "Sound effects", "House style")
        check("Audio workspace lists the 2.2 tools", all(w in tabs for w in wanted), tabs[:300])
        page.locator(".subbar .seg-item", has_text="Text → Narration").click()
        page.wait_for_timeout(300)
        opts = field("Language").locator("option").all_inner_texts()
        check("narration languages: 21 Indian with English, and 7 others", len(opts) == 28 and any("ಕನ್ನಡ" in o for o in opts),
              f"{len(opts)}")
        field("Language").locator("select").select_option("kn")
        page.wait_for_timeout(400)
        callout = " | ".join(page.locator(".ws-right .callout").all_inner_texts())
        check("Kannada narration asks for Indic Parler-TTS", "Indic Parler-TTS" in callout, callout[:200])
        page.screenshot(path=str(SHOTS / "au-03-narration-form.png"))

        # narration with captions only as WebVTT: the player shows them as lines
        page.locator(".sidebar .nav", has_text="Library").click()
        page.locator(".subbar .seg-item", has_text="Audio").first.click()
        page.locator(".tile", has_text="Narration intro.kn").first.dblclick()
        page.locator(".audio-view canvas.wave[data-state=ready]").wait_for(timeout=20_000)
        lines = page.locator(".audio-view .lyric-line")
        try:
            lines.nth(1).wait_for(timeout=10_000)   # they load on their own, after the sound
        except Exception:
            pass
        check("narration captions (.vtt) show as lines, in Kannada", lines.count() == 2 and "ಸ್ವಾಗತ" in lines.nth(0).inner_text(),
              str(lines.count()))
        page.screenshot(path=str(SHOTS / "au-04-narration.png"))

        # a video with subtitles beside it gets a caption track
        page.locator(".sidebar .nav", has_text="Library").click()
        page.locator(".subbar .seg-item", has_text="Videos").first.click()
        page.locator(".tile", has_text="Talk with subtitles").first.dblclick()
        page.locator("video[data-subtitles=yes] track").wait_for(state="attached", timeout=20_000)
        cue = page.evaluate("""async () => { const v = document.querySelector('video'); const tr = v.textTracks[0];
            tr.mode = 'showing'; for (let i = 0; i < 50 && !(tr.cues && tr.cues.length); i++) await new Promise(r => setTimeout(r, 100));
            return tr.cues && tr.cues.length ? tr.cues[0].text : ''; }""")
        check("video subtitles (.srt beside it) load as a caption track", "Kalaburagi" in cue, cue)
        page.screenshot(path=str(SHOTS / "au-05-video-subtitles.png"))

        # Engines: an Audio section with ACE-Step and the 2.2 engines, licences labelled
        page.locator(".sidebar .nav", has_text="Engines").click()
        page.locator(".section-title", has_text="Audio").wait_for(timeout=10_000)
        check("Engines: Audio section lists ACE-Step", page.locator(".card", has_text="ACE-Step 1.5").count() >= 1)
        names = ("Kokoro TTS", "Indic Parler-TTS", "Whisper", "Demucs", "MMAudio", "Audio & video tools")
        cards = {n: page.locator(".card", has_text=n) for n in names}
        check("Engines: the six 2.2 audio engines are listed", all(c.count() >= 1 for c in cards.values()),
              str({n: c.count() for n, c in cards.items()}))
        mm = cards["MMAudio"].first.inner_text()
        check("MMAudio is labelled non-commercial", "on-commercial" in mm, mm[:200])
        page.screenshot(path=str(SHOTS / "au-06-engines.png"))
        errs = [c for c in console if "favicon" not in c]
        check("no console errors", not errs, " | ".join(errs)[:300])
        browser.close()

    failed = [r for r in results if not r[1]]
    print(f"{len(results) - len(failed)}/{len(results)} checks passed; screenshots in {SHOTS}")
    return 1 if failed else 0


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "prepare":
        prepare(Path(sys.argv[2]))
        sys.exit(0)
    sys.exit(run())
