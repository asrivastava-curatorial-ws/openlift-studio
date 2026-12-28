"""Story → film: the storyboard with a scripted writer, then a real cut whose length, sound, titles, dissolves and subtitles
are measured. Pictures and clips are drawn here; ffmpeg comes from imageio-ffmpeg."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf
from PIL import Image

from conftest import ADAPTERS
from llm_helpers import messages_of, metrics_of, outputs_of, run_llm_adapter

sys.path.insert(0, str(ADAPTERS))
import _film  # noqa: E402
import _safety  # noqa: E402
import _video  # noqa: E402
import storyboard  # noqa: E402

PLAN = {"title": "आसमान नीला क्यों है", "music": "Gentle bansuri, 70 BPM", "beats": ["Tara looks up", "Light enters the air", "Evening"],
        "cast": [{"name": "Tara", "look": "A girl in a yellow kurta with two braids"}]}
SHOTS = {"shots": [
    {"picture": "Tara on a rooftop looks up", "movement": "She lifts her head", "cast": ["Tara"], "narration": "तारा ने पूछा, आसमान नीला क्यों है?"},
    {"picture": "Rays of light enter the air", "movement": "The rays split", "cast": ["Nobody"], "narration": "हवा नीली रोशनी को बिखेरती है।"},
    {"picture": "A red sun sets", "movement": "The sun sinks", "cast": ["Tara"], "narration": "शाम को आसमान लाल हो जाता है।"}]}
P = {"prompt": "why the sky is blue", "script": "write", "look": "madhubani", "seconds": 15, "language": "hi", "ratio": "16:9"}


def test_the_storyboard_is_written_checked_and_revised(tmp_path):
    english = {"shots": [{**s, "narration": "Tara asks why the sky is blue."} for s in SHOTS["shots"]]}
    r, ev, job, calls = run_llm_adapter(tmp_path, "storyboard", P, {"json": [PLAN, english, SHOTS]})
    assert r.returncode == 0, r.stderr[-1500:]
    story = json.loads((job / "film" / "storyboard.json").read_text("utf-8"))
    assert [s["id"] for s in story["shots"]] == [1, 2, 3] and story["language"] == "hi" and story["look"] == "madhubani"
    assert story["shots"][0]["narration"].startswith("तारा"), "a narration in the wrong language is written again"
    assert [c["kind"] for c in calls].count("json") == 3 and story["shots"][1]["cast"] == [], "only people of the cast may appear"
    assert metrics_of(ev)["shots"] == 3 and outputs_of(ev)["storyboard"].endswith("film/storyboard.json")


def test_my_own_text_is_kept_word_for_word(tmp_path):
    text = ("A steam engine boils water. The steam pushes a piston, and the piston turns a wheel! Does it need coal? "
            "It needs any fire that is hot enough.")
    pieces = storyboard.split_script(text)
    assert " ".join(pieces) == text and 2 <= len(pieces) <= 4
    n = len(pieces)
    shots = {"shots": [{"picture": f"P{i}", "movement": "M", "cast": [], "narration": "something else"} for i in range(n)]}
    r, _, job, _ = run_llm_adapter(tmp_path, "storyboard", {**P, "prompt": text, "script": "mine", "language": "en"},
                                   {"json": [{**PLAN, "beats": ["b"] * n}, shots]})
    assert r.returncode == 0, r.stderr[-1500:]
    story = json.loads((job / "film" / "storyboard.json").read_text("utf-8"))
    assert [s["narration"] for s in story["shots"]] == pieces


def go_on(tmp_path, shots, redo=""):
    """Continue a film of shots 1–4 after its storyboard was edited to ``shots``."""
    old = tmp_path / "old" / "film"
    for k in ("frames", "clips", "voice"):
        (old / k).mkdir(parents=True)
        for i in (1, 2, 3, 4):
            (old / k / f"shot-0{i}.x").write_text(f"{k} {i}")
    (old / "cast").mkdir()
    (old / "cast" / "Tara.png").write_text("x")
    (old / "storyboard.json").write_text(json.dumps({"title": "T", "look": "nonsense", "shots": shots}))
    r, _, job, _ = run_llm_adapter(tmp_path, "storyboard", {"redo": redo}, {}, inputs={"storyboard": str(old)})
    assert r.returncode == 0, r.stderr[-1500:]
    story = json.loads((job / "film" / "storyboard.json").read_text("utf-8"))
    files = {k: {p.stem: p.read_text() for p in (job / "film" / k).glob("*")} for k in ("frames", "clips", "voice")}
    assert (job / "film" / "cast" / "Tara.png").exists()
    return story, files


def test_an_edited_storyboard_goes_on(tmp_path):
    story, files = go_on(tmp_path, [{"id": 1, "picture": "one", "seconds": "99"}, {"id": 2, "picture": "two", "seconds": "a"},
                                    {"id": 3, "picture": "three", "seconds": 4}, {"id": 4, "picture": "four"}], redo="2-3")
    assert [(s["id"], s["seconds"], s["seed_shift"]) for s in story["shots"]] == [(1, 15.0, 0), (2, 5.0, 1), (3, 4.0, 1), (4, 5.0, 0)]
    assert story["look"] == "cartoon"
    assert files["frames"] == {"shot-01": "frames 1", "shot-04": "frames 4"} and set(files["clips"]) == {"shot-01", "shot-04"}
    assert len(files["voice"]) == 4, "only pictures and clips are made again"
    assert _film.picked("3, 5-7; 9") == {3, 5, 6, 7, 9}


def test_pictures_follow_their_shot_when_the_storyboard_is_rearranged(tmp_path):
    story, files = go_on(tmp_path, [{"id": 4, "picture": "four"}, {"id": 1, "picture": "one"}, {"id": 1, "picture": "one again"},
                                    {"id": "", "picture": "a new one"}, {"id": 3, "picture": " "}, {"id": 3, "picture": "three"}])
    assert [s["id"] for s in story["shots"]] == [1, 2, 3, 4, 5]
    assert files["frames"] == {"shot-01": "frames 4", "shot-02": "frames 1", "shot-05": "frames 3"}, "the deleted shot 2 is gone, new ones are empty"
    assert story["shots"][2]["seed_shift"] == 1, "a copied shot gets a picture of its own"


# ----------------------------------------------------------------------------- the cut
W, H, FPS = 320, 176, 24
COLOURS = [(200, 40, 40), (40, 180, 60), (50, 70, 210)]


@pytest.fixture(scope="module")
def cut(tmp_path_factory):
    root = tmp_path_factory.mktemp("film")
    film = root / "film"
    for k in ("frames", "clips", "voice"):
        (film / k).mkdir(parents=True)
    story = {**PLAN, "look": "madhubani", "language": "hi", "ratio": "16:9", "written_by": "Test 1B",
             "shots": [{**s, "id": i + 1, "seconds": 3.0} for i, s in enumerate(SHOTS["shots"])]}
    (film / "storyboard.json").write_text(json.dumps(story), "utf-8")
    t = np.arange(48000 * 2) / 48000
    for i, c in enumerate(COLOURS):
        Image.new("RGB", (W, H), c).save(film / "frames" / f"shot-0{i + 1}.png")
        w = _video.Writer(film / "clips" / f"shot-0{i + 1}.mp4", W, H, FPS)
        # the last clip is shorter than its shot: its last picture is held
        w.add(np.tile(np.array(c, np.uint8), (FPS * (2 if i == 2 else 3), H, W, 1)))
        w.close()
        sf.write(film / "voice" / f"shot-0{i + 1}.wav", 0.25 * np.sin(2 * np.pi * 220 * (i + 1) * t).astype(np.float32), 48000)
        (film / "voice" / f"shot-0{i + 1}.json").write_text(json.dumps({"cues": [{"start": 0.1, "end": 1.8, "text": SHOTS["shots"][i]["narration"]}]}), "utf-8")
    music = root / "music.wav"
    sf.write(music, 0.2 * np.sin(2 * np.pi * 1500 * np.arange(48000 * 3) / 48000).astype(np.float32), 48000)
    spec = {"job_dir": str(root), "step_dir": str(root / "s"), "inputs": {"music": str(music)}, "outputs": {}, "models": {}, "pythons": {},
            "params": {"make": "film", "dissolve": 0.5, "title_card": True, "credits": "AI-generated pictures", "burn_subtitles": True}}
    (root / "s").mkdir()
    (root / "s" / "spec.json").write_text(json.dumps(spec))
    r = subprocess.run([sys.executable, str(ADAPTERS / "film_cut.py"), str(root / "s" / "spec.json")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-2000:]
    ev = [json.loads(x[5:]) for x in r.stdout.splitlines() if x.startswith("@@OL ")]
    return root, ev, outputs_of(ev)


def test_the_film_is_as_long_as_planned(cut):
    _, ev, out = cut
    info = _video.probe(out["video_path"])
    # title 3.2 s + 3 shots of 3 s + last line 2.8 s, four dissolves of 0.5 s in between
    assert (info["width"], info["height"], round(info["fps"])) == (W, H, FPS) and info["sound"]
    assert info["seconds"] == pytest.approx(3.2 + 9 + 2.8 - 4 * 0.5, abs=0.15)
    assert out["video_path"].endswith("आसमान नीला क्यों है.mp4"), "vowel signs stay in the file's name"


def test_shots_follow_with_soft_cuts_and_the_title_and_last_line_are_there(cut):
    _, _, out = cut
    fr = list(_video.frames(out["video_path"], W, H))

    def middle(t):
        return fr[round(t * FPS)][60:90, 20:60].reshape(-1, 3).mean(0)
    for i, t in enumerate((4.2, 6.7, 9.2)):
        assert np.abs(middle(t) - COLOURS[i]).max() < 14, f"shot {i + 1} at {t} s"
    half = middle(2.7 + 2.5 + 0.25)                                 # half-way between shot 1 and shot 2
    assert np.abs(half - np.mean(COLOURS[:2], axis=0)).max() < 25, half
    title, credit = fr[round(1.6 * FPS)].astype(float), fr[-20].astype(float)
    assert title.max() > 200 and title.std() > 12 and credit.max() > 200 and credit.std() > 12
    sub = fr[round((2.7 + 1.2) * FPS)][-50:].astype(int)            # subtitles sit in the lowest part
    assert (sub.min(-1) > 200).sum() > 60, "the subtitle is written into the picture"


def test_the_voice_leads_and_the_music_dips(cut):
    root, _, out = cut
    import _audio
    wav = root / "all.wav"
    subprocess.run([_audio.ffmpeg(), "-v", "error", "-y", "-i", out["video_path"], "-ac", "1", "-ar", "48000", str(wav)], check=True)
    x, sr = sf.read(wav)

    def level(t0, t1, f):
        s = x[round(t0 * sr):round(t1 * sr)]
        return 2 * abs(np.mean(s * np.exp(-2j * np.pi * f * np.arange(len(s)) / sr)))
    starts = [2.7, 5.2, 7.7]
    for i, t in enumerate(starts):
        assert level(t + 0.8, t + 1.6, 220 * (i + 1)) > 10 * level(t + 0.8, t + 1.6, 220 * ((i + 1) % 3 + 1)), "every shot has its own voice"
    alone, under = level(0.8, 1.8, 1500), level(starts[0] + 0.8, starts[0] + 1.6, 1500)
    assert under < 0.45 * alone, f"music {alone:.3f} alone, {under:.3f} under the voice"


def test_subtitles_sheet_and_storyboard_folder(cut):
    root, ev, out = cut
    srt = (root / "film" / "आसमान नीला क्यों है.srt").read_text("utf-8")
    assert srt.count("-->") == 3 and "तारा ने पूछा" in srt
    first = float(srt.split("\n")[1].split(" --> ")[0].split(":")[-1].replace(",", "."))
    assert first == pytest.approx(2.7 + 0.3 + 0.1, abs=0.03)       # shot 1 begins, a breath, 0.1 s into its recording
    assert (root / "film" / "storyboard.pdf").read_bytes()[:5] == b"%PDF-"
    assert [e["path"] for e in ev if e["type"] == "artifact" and e["kind"] == "storyboard"] == [str(root / "film")]
    note = subprocess.run([__import__("_audio").ffmpeg(), "-hide_banner", "-i", out["video_path"]], capture_output=True, text=True).stderr
    assert "AI-generated" in note, "the file itself says how it was made"


# ----------------------------------------------------------------------------- safeguards without models
def test_words_that_are_never_painted():
    for bad in ("an erotic scene", "naked child", "a teen in a bikini", "NSFW art", "undress her"):
        with pytest.raises(SystemExit):
            _safety.check_prompt(bad)
    for good in ("a marble statue of a nude athlete", "children in school uniform at a science fair", "the naked mole-rat", "Essex", "a boy flying a kite",
                 "an orange, peeled", "a baby elephant"):
        _safety.check_prompt(good)


def test_only_pictures_made_here_count_as_generated(tmp_path):
    from PIL.PngImagePlugin import PngInfo
    im = Image.new("RGB", (64, 64), (90, 90, 90))
    im.save(tmp_path / "photo.png")
    info = PngInfo()
    info.add_text("OpenLift", json.dumps({"generated": True}))
    im.save(tmp_path / "made.png", pnginfo=info)
    info = PngInfo()
    info.add_text("OpenLift", json.dumps({"tool": "upscale_image", "generated": False}))
    im.save(tmp_path / "enlarged-photo.png", pnginfo=info)
    assert [_safety.made_by_openlift(tmp_path / f"{n}.png") for n in ("photo", "made", "enlarged-photo", "missing")] == [False, True, False, False]


@pytest.mark.skipif(not os.environ.get("OPENLIFT_TEST_FACE"), reason="set OPENLIFT_TEST_FACE to a photo of a person (e.g. scikit-image's astronaut)")
def test_photos_of_people_are_left_alone(tmp_path, capsys):
    photo = os.environ["OPENLIFT_TEST_FACE"]
    im = Image.open(photo).convert("RGB")
    assert len(_safety.faces(im)) == 1
    with pytest.raises(SystemExit):
        _safety.no_real_faces([photo], "redraw", "")
    said = capsys.readouterr().out
    assert "shows a face" in said and "whether they agreed" in said
    wide = Image.new("RGB", (4 * im.width, im.height), (150, 150, 140))      # somebody stands on the right of a hall
    wide.paste(im, (3 * im.width, 0))
    wide.save(tmp_path / "hall.png")
    left = Image.new("L", wide.size, 0)
    left.paste(255, (0, 0, im.width, im.height))
    _safety.no_people_in(left, wide, tmp_path / "hall.png")                  # the other end of the hall may be changed
    with pytest.raises(SystemExit):
        _safety.no_people_in(Image.new("L", im.size, 255), im, photo)
    for plain in (Image.new("RGB", (600, 400), (120, 160, 90)), Image.effect_noise((500, 500), 80).convert("RGB")):
        assert _safety.faces(plain) == []


def test_messages_helper():
    assert messages_of([{"type": "warning", "message": "x"}], "warning") == ["x"]
