"""The audio tools engine, run for real: kiosk finishing (loudness, true peak, loops, video sound), the
narration + music mixer (ducking), lyric videos and burned-in captions, and the timed-text formats.

Needs numpy, scipy, soundfile, pyloudnorm, Pillow and ffmpeg (imageio-ffmpeg) — the worker's test extras.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import ADAPTERS

sf = pytest.importorskip("soundfile")
pyloudnorm = pytest.importorskip("pyloudnorm")
pytest.importorskip("PIL")
imageio_ffmpeg = pytest.importorskip("imageio_ffmpeg")
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
sys.path.insert(0, str(ADAPTERS))
import _timedtext  # noqa: E402


def run(tmp: Path, adapter: str, inputs: dict, params: dict, outputs: dict | None = None, ok=True, name="job"):
    job = tmp / name
    step = job / "steps" / adapter
    step.mkdir(parents=True, exist_ok=True)
    spec = {"job_id": name, "step_id": adapter, "job_dir": str(job), "step_dir": str(step), "inputs": inputs,
            "params": params, "outputs": outputs or {}, "models": {}, "paths": {}}
    (step / "spec.json").write_text(json.dumps(spec))
    r = subprocess.run([sys.executable, "-u", str(ADAPTERS / f"{adapter}.py"), str(step / "spec.json")],
                       capture_output=True, text=True, timeout=600, cwd=str(step))
    events = [json.loads(line[5:]) for line in r.stdout.splitlines() if line.startswith("@@OL ")]
    if ok:
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    else:
        assert r.returncode != 0, r.stdout[-2000:]
    return events


def outputs(events):
    return {e["key"]: e["value"] for e in events if e["type"] == "output"}


def lufs(path: Path) -> float:
    x, sr = sf.read(str(path), always_2d=True)
    return pyloudnorm.Meter(sr).integrated_loudness(x if x.shape[1] > 1 else x[:, 0])


def ffmpeg_r128(path: Path) -> tuple[float, float]:
    """Integrated loudness and true peak by ffmpeg's own EBU R128 meter (independent of pyloudnorm)."""
    r = subprocess.run([FFMPEG, "-hide_banner", "-nostats", "-i", str(path), "-af", "ebur128=peak=true", "-f", "null", "-"],
                       capture_output=True, text=True)
    summary = r.stderr.split("Summary:")[-1]
    i = float(summary.split("I:")[1].split("LUFS")[0])
    peak = float(summary.split("Peak:")[1].split("dBFS")[0])
    return i, peak


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    d = tmp_path_factory.mktemp("media")
    sr = 44100
    t = np.arange(int(sr * 12)) / sr
    song = np.zeros((len(t), 2), np.float32)
    for f in (220.0, 277.18, 329.63):
        song[:, 0] += 0.12 * np.sin(2 * np.pi * f * t)
        song[:, 1] += 0.12 * np.sin(2 * np.pi * f * 1.004 * t)
    song[: int(sr * 1.0)] = 0
    song[-int(sr * 1.5):] = 0
    song[int(sr * 5.0)] = 0.99  # one sharp peak the limiter has to catch
    sf.write(str(d / "song.wav"), song, sr)
    # a "voice": 3 bursts of a 200 Hz tone, 1 s each with 1 s pauses, at 24 kHz mono (nothing above 1 kHz,
    # so the music bed can be measured on its own in the 2–8 kHz band)
    vs = 24000
    tv = np.arange(int(vs * 5)) / vs
    voice = (0.3 * np.sin(2 * np.pi * 200 * tv) * ((tv % 2) < 1)).astype(np.float32)
    sf.write(str(d / "voice.wav"), voice, vs)
    # a steady noise bed, so ducking can be measured
    rng = np.random.default_rng(0)
    sf.write(str(d / "bed.wav"), (0.05 * rng.standard_normal((int(sr * 4), 2))).astype(np.float32), sr)
    subprocess.run([FFMPEG, "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=25",
                    "-f", "lavfi", "-i", "sine=frequency=330:sample_rate=48000", "-t", "6", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", str(d / "clip.mp4")], check=True)
    (d / "song.lrc").write_text("[ti:Planets]\n[00:01.00]Welcome to the museum of science\n"
                                "[00:04.00]<00:04.00>विज्ञान <00:04.80>संग्रहालय <00:05.60>में <00:06.10>स्वागत\n"
                                "[00:07.00]ವಿಜ್ಞಾನ ವಸ್ತುಸಂಗ್ರಹಾಲಯಕ್ಕೆ ಸ್ವಾಗತ\n[00:10.00]\n", "utf-8")
    (d / "clip.srt").write_text("1\n00:00:00,500 --> 00:00:02,500\nThis bronze lamp is from Kalaburagi.\n\n"
                                "2\n00:00:03,000 --> 00:00:05,000\nयह कांस्य दीपक है।\n", "utf-8")
    return d


# ----------------------------------------------------------------------------- timed text
def test_timed_text_formats_round_trip():
    lrc = "[ti:T]\n[offset:+200]\n[00:01.00][00:20.00]Chorus line\n[00:05.50]<00:05.50>two <00:06.00>words\n[00:08.00]\n"
    cues = _timedtext.parse_lrc(lrc, duration=30)
    assert [c["text"] for c in cues] == ["Chorus line", "two words", "Chorus line"]
    assert cues[0]["start"] == pytest.approx(0.8) and cues[0]["end"] == pytest.approx(5.3)   # offset moves lyrics earlier
    assert cues[1]["words"] == [[5.3, 5.8, "two"], [5.8, 7.8, "words"]]
    assert cues[2]["end"] == pytest.approx(24.8)                                              # last line: +5 s
    srt = _timedtext.to_srt(cues)
    assert _timedtext.parse_srt(srt)[1]["text"] == "two words"
    vtt = _timedtext.to_vtt(cues, "en")
    back = _timedtext.parse_vtt(vtt)
    assert [round(c["start"], 2) for c in back] == [0.8, 5.3, 19.8]
    again = _timedtext.parse_lrc(_timedtext.to_lrc(cues, "T"))
    assert again[1]["words"][1][2] == "words" and again[0]["text"] == "Chorus line"
    assert _timedtext.lrc_tags(lrc)["ti"] == "T"
    assert _timedtext.split_sentences("One. Two!\nतीन। चार?") == ["One.", "Two!", "तीन।", "चार?"]
    assert "\n" in _timedtext.wrap_caption("a fairly long sentence that certainly needs two subtitle lines", 30)


# ----------------------------------------------------------------------------- finishing
def test_kiosk_finish_levels_files_and_keeps_video_in_step(tmp_path, media):
    ev = run(tmp_path, "audio_finish", {"audio": [str(media / "song.wav"), str(media / "voice.wav"), str(media / "clip.mp4")]},
             {"preset": "kiosk", "trim": True, "fade_in": 0.2, "fade_out": 0.5, "format": "flac", "video_sound": True})
    out = outputs(ev)
    files = [Path(p) for p in out["audio_paths"]]
    assert [f.name for f in files] == ["song.flac", "voice.flac", "clip.flac"]
    for f in files:
        i, peak = ffmpeg_r128(f)
        assert abs(i - (-16.0)) <= 0.3, (f.name, i)       # same loudness by an independent meter
        assert peak <= -0.9, (f.name, peak)                # true peak under the ceiling
    song, sr = sf.read(str(files[0]))
    assert abs(len(song) / sr - 9.5) < 0.2                 # 1 s and 1.5 s of silence trimmed
    vid = Path(out["video_path"])
    dur = lambda p: float(subprocess.run([FFMPEG, "-i", str(p)], capture_output=True, text=True).stderr  # noqa: E731
                          .split("Duration: ")[1].split(",")[0].split(":")[-1])
    assert abs(dur(vid) - dur(media / "clip.mp4")) < 0.05  # the picture is untouched and not trimmed
    report = (tmp_path / "job" / "loudness-report.csv").read_text().splitlines()
    assert report[0].startswith("file,result,seconds,lufs_before") and len(report) == 4


def test_seamless_loop_has_no_jump(tmp_path, media):
    ev = run(tmp_path, "audio_finish", {"audio": [str(media / "song.wav")]},
             {"preset": "gallery", "loop": True, "loop_crossfade": 1.0, "format": "wav", "trim": True})
    x, sr = sf.read(outputs(ev)["audio_path"])
    assert abs(lufs(Path(outputs(ev)["audio_path"])) - (-20.0)) < 0.3
    steps = np.abs(np.diff(x, axis=0)).max(axis=1)
    wrap = float(np.abs(x[0] - x[-1]).max())
    assert wrap <= np.percentile(steps, 99.9) + 1e-4       # the end runs into the start like any two samples
    assert abs(len(x) / sr - 8.5) < 0.2                    # 9.5 s trimmed, minus the 1 s blend


# ----------------------------------------------------------------------------- mixing
def test_mix_ducks_the_music_under_the_voice(tmp_path, media):
    ev = run(tmp_path, "audio_mix", {"voice": [str(media / "voice.wav")], "music": [str(media / "bed.wav")]},
             {"preset": "kiosk", "intro": 2.0, "outro": 2.0, "music_level": -6.0, "duck_depth": 12.0,
              "duck_attack": 0.05, "duck_release": 0.3, "fade_out": 1.0, "format": "wav"})
    x, sr = sf.read(outputs(ev)["mix_path"])
    assert abs(len(x) / sr - 9.0) < 0.1                    # intro + 5 s voice (trimmed to 4.0 s) + outro
    def bed(a, b):  # level of the music alone: the 2–8 kHz band, where the voice has nothing
        seg = x[int(a * sr):int(b * sr)].mean(axis=1)
        spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2 / len(seg)   # power per sample: any length
        f = np.fft.rfftfreq(len(seg), 1 / sr)
        return 10 * math.log10(spec[(f > 2000) & (f < 8000)].mean())
    music_alone = bed(0.8, 1.8)                            # intro: the bed at its own level
    speaking = bed(2.3, 2.9)                               # under the first sentence
    paused = bed(3.5, 3.9)                                 # the first pause: the bed comes back
    assert music_alone - speaking == pytest.approx(12.0, abs=1.5)
    assert abs(paused - music_alone) < 2.0
    assert abs(lufs(Path(outputs(ev)["mix_path"])) - (-16.0)) < 0.5


def test_mix_onto_video_keeps_its_length(tmp_path, media):
    ev = run(tmp_path, "audio_mix", {"voice": [str(media / "voice.wav")], "video": [str(media / "clip.mp4")]},
             {"preset": "kiosk", "voice_start": 0.5, "format": "wav"})
    out = outputs(ev)
    assert Path(out["video_path"]).exists() and Path(out["mix_path"]).exists()
    x, sr = sf.read(out["mix_path"])
    assert abs(len(x) / sr - 6.0) < 0.05


def test_mix_needs_music_or_video(tmp_path, media):
    ev = run(tmp_path, "audio_mix", {"voice": [str(media / "voice.wav")]}, {"preset": "kiosk"}, ok=False)
    assert "music bed" in " ".join(e.get("message", "") for e in ev if e["type"] == "error")


# ----------------------------------------------------------------------------- videos
def frame_at(video: Path, t: float) -> np.ndarray:
    r = subprocess.run([FFMPEG, "-loglevel", "error", "-ss", str(t), "-i", str(video), "-frames:v", "1",
                        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True)
    return np.frombuffer(r.stdout, np.uint8)


def test_lyric_video_renders_lines_and_karaoke_sweep(tmp_path, media):
    ev = run(tmp_path, "lyric_video", {"song": [str(media / "song.wav")]},
             {"mode": "lyrics", "media_key": "song", "size": "640x360", "fps": 25, "theme": "dark",
              "visualiser": True, "progress_bar": True, "subtitle": "VITM"})
    out = outputs(ev)
    video = Path(out["video_path"])
    probe = subprocess.run([FFMPEG, "-i", str(video)], capture_output=True, text=True).stderr
    assert "640x360" in probe and "Audio: aac" in probe and "Duration: 00:00:12" in probe
    metrics = {e["key"]: e["value"] for e in ev if e["type"] == "metric"}
    assert metrics["lines"] == 3 and metrics["frames"] == 300
    hl = np.array([255, 211, 61])                          # the dark theme's highlight colour
    def highlighted(t):  # pixels close to the highlight colour
        px = frame_at(video, t).reshape(-1, 3).astype(int)
        return int((np.abs(px - hl).sum(axis=1) < 60).sum())
    early, mid, late = highlighted(4.05), highlighted(5.0), highlighted(6.9)
    assert early < mid < late                              # the Hindi line fills in word by word


def test_captions_burned_into_video(tmp_path, media):
    ev = run(tmp_path, "lyric_video", {"media": [str(media / "clip.mp4")], "lyrics": [str(media / "clip.srt")]},
             {"mode": "captions", "media_key": "media"})
    video = Path(outputs(ev)["video_path"])
    assert video.name == "clip-captioned.mp4"
    without, with_caption = frame_at(media / "clip.mp4", 1.0), frame_at(video, 1.0)
    h, w = 180, 320
    a = without.reshape(h, w, 3).astype(int)
    b = with_caption.reshape(h, w, 3).astype(int)
    diff = np.abs(a - b).sum(axis=2) > 60
    assert diff[int(h * 0.7):].mean() > 0.05 and diff[: int(h * 0.5)].mean() < 0.02   # text at the bottom only


def test_captions_from_subtitle_map(tmp_path, media):
    vtt = tmp_path / "c.vtt"
    vtt.write_text("WEBVTT\n\n00:00:01.000 --> 00:00:03.000\nHello\n", "utf-8")
    ev = run(tmp_path, "lyric_video", {"media": [str(media / "clip.mp4")]},
             {"mode": "captions", "media_key": "media", "source_output": "subtitle_map"},
             outputs={"subtitle_map": {str(media / "clip.mp4"): str(vtt)}})
    assert Path(outputs(ev)["video_path"]).exists()


def test_lyric_video_without_timed_lyrics_explains(tmp_path, media):
    lone = tmp_path / "lone.wav"
    sf.write(str(lone), np.zeros((44100, 2), np.float32), 44100)
    ev = run(tmp_path, "lyric_video", {"song": [str(lone)]}, {"mode": "lyrics", "media_key": "song"}, ok=False)
    assert ".lrc" in " ".join(e.get("message", "") for e in ev if e["type"] == "error")


def test_indian_scripts_pick_their_fonts():
    import _textlayer as tl
    assert tl.font_file("ಕನ್ನಡ") == "NotoSansKannada-Bold.ttf"
    assert tl.font_file("हिन्दी") == "NotoSansDevanagari-Bold.ttf"
    assert tl.font_file("தமிழ்") == "NotoSansTamil-Bold.ttf"
    assert tl.font_file("Hello") == "NotoSans-Bold.ttf"
    for f in {f for *_, f in tl.SCRIPTS} | {tl.LATIN}:
        assert (tl.FONT_DIR / f).is_file(), f
    layer = tl.render("Welcome स्वागत ಸ್ವಾಗತ", 40, "#ffffff", 2000)
    assert len(layer.boxes) == 3 and layer.rgba[..., 3].max() == 255
    assert (tl.FONT_DIR / "OFL.txt").is_file()
