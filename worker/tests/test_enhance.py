"""The optional prompt enhancer (2.4+): what it writes for each kind of tool, how it repairs a weak song, that the
user's own words, numbers and choices win, and how its result reaches the next step."""
from __future__ import annotations

import json
import sys

import pytest

from openlift_worker.jobs import StepError
from openlift_worker.pipelines import CATALOG, LLM_FOR
from openlift_worker.manifest import load_manifests

from llm_helpers import ADAPTERS, messages_of, metrics_of, outputs_of, run_llm_adapter

sys.path.insert(0, str(ADAPTERS))
import _cadspec  # noqa: E402
import _llm  # noqa: E402
import _songwriting as song  # noqa: E402

STYLE = ("A bright Hindi children's song in a modern folk-pop style, carried by a bouncing acoustic guitar, light tabla "
         "and a playful bamboo flute that answers every line. A warm young female voice sings clearly and smiles "
         "through the words. The verses stay airy, then hand claps and layered voices lift the chorus, and the song "
         "ends on a gentle flute phrase.")
HINDI = {"title": "ग्रहों की टोली", "style": STYLE, "bpm": 108, "key": "G major", "beats_per_bar": "4", "length_seconds": 0,
         "sections": [
             {"part": "Intro", "manner": "", "lines": []},
             {"part": "Verse", "manner": "playful", "lines": ["सूरज के घर आओ", "बुध पहला मेहमान", "शुक्र चमकता जाए", "धरती मेरी जान"]},
             {"part": "Chorus", "manner": "", "lines": ["घूमो घूमो रे", "ग्रहों की टोली", "सूरज के चारों", "ओर हमजोली"]},
             {"part": "Verse", "manner": "", "lines": ["मंगल लाल सिपाही", "गुरु सबसे महान", "शनि के सुंदर छल्ले", "देखे सारा जहान"]},
             {"part": "Chorus", "manner": "", "lines": []},
             {"part": "Bridge", "manner": "soft", "lines": ["दूर अरुण सोया है", "वरुण नीला गहरा"]},
             {"part": "Final Chorus", "manner": "joyful", "lines": []},
             {"part": "Outro", "manner": "", "lines": []}]}


def enhance(tmp_path, kind, params, replies):
    r, ev, job, calls = run_llm_adapter(tmp_path, "enhance_prompt", {"enhance_kind": kind, "llm_model": "auto", **params},
                                        {"json": replies})
    out = outputs_of(ev).get("enhanced") or {}
    return r, ev, out, calls


def test_a_description_becomes_a_complete_song(tmp_path):
    r, ev, out, calls = enhance(tmp_path, "song", {"mode": "describe", "prompt": "planets song for kids", "language": "hi",
                                                  "duration": 120, "key": "", "bpm": 0}, [HINDI])
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    f = out["fields"]
    assert f["mode"] == "lyrics" and f["prompt"] == STYLE and f["bpm"] == 108 and f["key"] == "G major" and f["duration"] == 120
    ly = f["lyrics"]
    assert ly.startswith("[Intro]\n\n[Verse 1 - playful]\nसूरज के घर आओ") and "[Verse 2]" in ly and "[Outro]" in ly
    assert ly.count("घूमो घूमो रे") == 3                      # an empty chorus repeats the first one
    ask = calls[-1]["messages"][-1]["content"]
    assert "Devanagari" in ask and "120 seconds" in ask and "about 14 sung lines" in ask
    assert out["request"] == "planets song for kids" and "Song brief" in json.dumps(ev, ensure_ascii=False)


def test_a_weak_song_is_revised_once_and_a_better_one_kept(tmp_path):
    latin = json.loads(json.dumps(HINDI))
    latin["style"] = "happy song"
    for s in latin["sections"]:
        s["lines"] = ["suraj ke ghar aao mere dost aaj hum sab milkar gaayenge zor se" for _ in s["lines"]]
    r, ev, out, calls = enhance(tmp_path, "song", {"mode": "describe", "prompt": "planets", "language": "hi", "duration": 120,
                                                  "bpm": 90}, [latin, HINDI])
    assert r.returncode == 0
    fix = calls[-1]["messages"][-1]["content"]
    assert "style is too short" in fix and "Devanagari script" in fix and "too long to sing" in fix
    assert out["fields"]["prompt"] == STYLE and out["fields"]["bpm"] == 90          # the user's tempo wins
    # still weak after the revision: the song is made anyway and the notes say what is left
    r, ev, out, _ = enhance(tmp_path / "b", "song", {"mode": "describe", "prompt": "planets", "language": "hi", "duration": 120},
                            [latin])
    assert r.returncode == 0 and any("Devanagari" in n for n in out["notes"])


def test_own_lyrics_are_never_rewritten(tmp_path):
    words = "Hello little star\nup above the hill\n\nShine shine shine\nall the way home\n\nMorning comes again\n\nShine shine shine\nall the way home"
    style = {k: HINDI[k] for k in ("title", "style", "bpm", "key", "beats_per_bar")}
    r, ev, out, calls = enhance(tmp_path, "song", {"mode": "lyrics", "prompt": "lullaby", "lyrics": words, "language": "en"}, [style])
    assert r.returncode == 0
    got = out["fields"]["lyrics"]
    assert [x for x in got.splitlines() if x and not x.startswith("[")] == [x for x in words.splitlines() if x]
    assert got.count("[Chorus]") == 2 and "[Verse 1]" in got and "[Verse 2]" in got and "mode" not in out["fields"]
    tagged = "[Verse]\n" + words
    r, _, out, _ = enhance(tmp_path / "t", "song", {"mode": "lyrics", "prompt": "lullaby", "lyrics": tagged}, [style])
    assert "lyrics" not in out["fields"]
    r, _, out, calls = enhance(tmp_path / "i", "song", {"mode": "instrumental", "prompt": "calm sitar"}, [style])
    assert "instrumental" in calls[-1]["messages"][-1]["content"] and "lyrics" not in out["fields"]


def test_song_length_follows_the_words():
    secs = song.tidy(HINDI)["sections"]
    n = sum(len(s["lines"]) for s in secs)
    assert n == 22 and song.seconds_for(secs) == 175      # each repeated chorus is sung again
    assert song.lines_for(0) == 24 and song.lines_for(60) == 6 and song.lines_for(200) == 26
    assert [song.syllables(x) for x in ("Walking through the empty streets", "ग्रहों की टोली", "让我们燃烧吧")] == [6, 5, 6]


def test_a_part_gets_a_specification_that_keeps_every_number(tmp_path):
    brief = {"name": "Wall bracket", "overall": "60 × 40 × 45 mm", "body": "Base 60 × 40 × 5 mm and a 5 mm back plate.",
             "features": ["Two 5.5 mm through holes in the back plate at X = ±15"], "edges": "2 mm fillet on the base corners",
             "assumptions": ["Back plate 40 mm above the base", "M5 clearance holes"]}
    r, ev, out, _ = enhance(tmp_path, "cad", {"prompt": "wall bracket 60 mm wide, 5 mm thick, 12 mm slot"}, [brief])
    assert r.returncode == 0
    text = out["fields"]["prompt"]
    assert text.startswith("Wall bracket.\nOverall size: 60 × 40 × 45 mm") and "1. Two 5.5 mm" in text
    assert "Also required by the request: wall bracket 60 mm wide" in text          # the brief had lost the 12 mm slot
    assert out["notes"] == ["Assumed: Back plate 40 mm above the base", "Assumed: M5 clearance holes"]


@pytest.mark.parametrize("kind", ["image", "edit", "video", "svg", "sound", "motion"])
def test_plain_prompts(tmp_path, kind):
    r, ev, out, calls = enhance(tmp_path, kind, {"prompt": "ರಾತ್ರಿ ಡೈನೋಸಾರ್ ಗ್ಯಾಲರಿ"}, [{"prompt": "A dim  dinosaur gallery at night, one warm lamp."}])
    assert r.returncode == 0 and out["fields"] == {"prompt": "A dim dinosaur gallery at night, one warm lamp."}
    assert "Write in English" in calls[-1]["messages"][0]["content"] and metrics_of(ev)["written_by"].startswith("gemma4")


def test_unusable_replies_and_empty_ideas_say_so(tmp_path):
    r, ev, *_ = enhance(tmp_path, "image", {"prompt": "a cat"}, ["not json"])
    assert r.returncode != 0 and "switch the enhancer off" in messages_of(ev, "error")[-1]
    r, ev, *_ = enhance(tmp_path / "b", "image", {"prompt": " "}, [{}])
    assert r.returncode != 0 and "Write your idea first" in messages_of(ev, "error")[-1]


def test_replies_of_thinking_models_and_schema_limits():
    assert _llm.strip_thinking("<|channel>thought\nhm {\"a\": 1}<channel|>{\"b\": 2}") == '{"b": 2}'
    assert _llm.strip_thinking("<think>never finished") == ""
    assert _llm.parse_json("Sure! {\"x\": [1, 2]} done") == {"x": [1, 2]}
    g = _llm.for_grammar(song.SCHEMA)
    assert "maxLength" not in json.dumps(g) and g["properties"]["sections"]["maxItems"] == 14
    assert _llm.clip({"title": "word " * 40, "sections": [{"manner": "x" * 50}]}, song.SCHEMA)["sections"][0]["manner"] == "x" * 28


def test_dimensions_and_comparison():
    assert _cadspec.numbers("Plate 12 cm wide with 4 holes of 5.5mm, M6 bolts, 45° chamfer 2 mm, 3 ribs") == [120.0, 5.5, 2.0]
    built = {"size_mm": [100, 50, 10], "holes": [{"diameter": 5, "count": 2, "segments": 2, "through": False}],
             "cylinders": [], "volume_mm3": 49_000, "solids": 2}
    issues, score = _cadspec.compare({"overall_mm": [100, 60, 10], "holes": [{"diameter_mm": 5, "count": 4, "through": True}],
                                      "round_outsides_mm": [30], "hollow": True}, built, "100 x 60 x 10 mm", "a = 100; b = 60; c = 10")
    text = " ".join(issues)
    assert "100 × 60 × 10 mm, but the part measures 100 × 50 × 10 mm" in text and "the part has 2" in text
    assert "30 mm diameter is described" in text and "hollow, but it is solid" in text and "2 separate solids" in text
    assert score < 0.6


def test_every_tool_with_an_enhancer_keeps_it_optional():
    m = load_manifests()["llm"]
    ids = {x.id for x in m.models}
    assert set(LLM_FOR["code"]) == set(LLM_FOR["write"]) == ids and m.model("gemma4-12b").default
    with_it = [p for p in CATALOG.values() if any(x.id == "enhance" for x in p.params)]
    assert {"text_to_song", "text_to_cad", "text_to_svg"} <= {p.id for p in with_it}
    for p in with_it:
        prm = next(x for x in p.params if x.id == "enhance")
        assert prm.type == "bool" and prm.default is False and p.enhance
        inputs = {}
        base = p.resolve_params({"prompt": "something long enough to pass 50 mm"})
        assert "enhance_prompt" not in [s.adapter for s in p.build(inputs, base)]
        assert p.build(inputs, {**base, "enhance": True})[0].adapter == "enhance_prompt"
    imp = CATALOG["improve_prompt"]
    with pytest.raises(StepError):
        imp.validate({}, imp.resolve_params({"prompt": ""}))


# ------------------------------------------------------------------ videos (2.7)
SHOT = "The locomotive's wheels begin to turn while steam drifts across the platform, a slow push in from the side, morning light."
STILL = "A black steam locomotive stands at a stone platform, seen from the side at eye level, 35 mm lens, soft morning light."


def test_a_video_idea_gives_a_still_first_frame_the_movement_and_the_later_parts(tmp_path):
    r, ev, out, calls = enhance(tmp_path, "video", {"prompt": "old train starts", "seconds": 15},
                                [{"first_frame": STILL, "prompt": SHOT, "next": ["It rolls out.", "It is gone."]}])
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert out["fields"] == {"prompt": SHOT, "first_frame": STILL, "then": "It rolls out.\nIt is gone."}
    schema = calls[-1]["response_format"]["schema"] if "response_format" in calls[-1] else None
    if schema:
        assert schema["properties"]["next"]["minItems"] == 2


def test_a_video_from_a_picture_only_describes_the_movement(tmp_path):
    r, ev, out, _ = enhance(tmp_path, "video", {"prompt": "old train starts", "seconds": 5}, [{"first_frame": STILL, "prompt": SHOT}])
    assert set(out["fields"]) == {"prompt", "first_frame"}
    p = CATALOG["text_to_video"]
    pic = tmp_path / "a.png"
    pic.write_bytes(b"x")
    ids = [s.id for s in p.build({"image": str(pic)}, p.resolve_params({"prompt": "x", "enhance": True}))]
    assert ids == ["enhance", "film"]                          # nothing is painted when a picture is given
    ids = [s.id for s in p.build({}, p.resolve_params({"prompt": "x", "enhance": True, "enlarge": 1080}))]
    assert ids == ["enhance", "keyframe", "film", "enlarge"]


def test_the_chosen_style_reaches_the_writer_and_the_painter(tmp_path):
    r, ev, out, calls = enhance(tmp_path, "image", {"prompt": "an ammonite", "style": "blueprint"}, [{"prompt": "An ammonite drawn from above."}])
    assert "a blueprint" in calls[-1]["messages"][-1]["content"] and out["fields"] == {"prompt": "An ammonite drawn from above."}
