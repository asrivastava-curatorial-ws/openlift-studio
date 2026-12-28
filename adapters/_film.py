"""The storyboard behind ‘Story → Film’: one folder that every step reads and adds to, and that can be edited and
used again.

film/storyboard.json   title, look, cast and shots (picture, movement, narration, seconds)
film/cast/*.png        reference pictures of the characters
film/frames/shot-01.png, film/voice/shot-01.wav, film/clips/shot-01.mp4, film/music.*

Standard library only: read by the llm, speech, diffusion and audio tools environments.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import _ol

LOOKS = {   # key: (name in the menu, words for the picture model)
    "cartoon": ("2D cartoon", "Hand-drawn 2D cartoon, clean ink outlines, flat cel shading, warm bright colours, painted backgrounds"),
    "storybook": ("Storybook watercolour", "Children's storybook illustration in loose watercolour and ink on textured paper, soft edges, gentle light"),
    "3d": ("3D family film", "Stylised 3D animated family film, rounded shapes, soft global illumination, rich materials, shallow depth of field"),
    "clay": ("Clay stop motion", "Stop-motion clay animation, visible fingerprints in the clay, handmade miniature set, soft studio light"),
    "papercut": ("Paper cut-out", "Layered paper cut-out animation, coloured card with visible edges and soft drop shadows, simple shapes"),
    "anime": ("Anime film", "Hand-painted anime film still, detailed background painting, expressive light, clean line work"),
    "madhubani": ("Madhubani folk art", "Madhubani folk painting, double black outlines, fine hatching, natural reds, yellows, greens and indigo, decorative borders of leaves and fish, flat figures in profile"),
    "warli": ("Warli folk art", "Warli tribal painting, white rice-paste stick figures of circles and triangles on a red-brown mud wall, rhythmic patterns"),
    "pattachitra": ("Pattachitra scroll", "Pattachitra scroll painting, bold outlines, vermilion, ochre, white and black, ornate floral border, stylised figures"),
    "sketch": ("Pencil sketch", "Animated pencil sketch on cream paper, confident lines, light cross-hatching, a touch of grey wash"),
    "ink": ("Ink wash", "Ink wash painting on rice paper, flowing brush strokes, soft gradients of grey, one accent colour"),
    "documentary": ("Documentary photograph", "Cinematic documentary photograph, natural light, realistic materials, 35 mm lens, fine film grain"),
}


def folder(spec) -> Path:
    return spec.out_dir("film")


def path(spec) -> Path:
    return folder(spec) / "storyboard.json"


def load(spec) -> dict:
    try:
        return json.loads(path(spec).read_text("utf-8"))
    except (OSError, ValueError) as e:
        _ol.fail(f"The storyboard could not be read ({e}).")


def save(spec, story: dict) -> Path:
    p = path(spec)
    p.write_text(json.dumps(story, indent=1, ensure_ascii=False), "utf-8")
    return p


def name(shot: dict) -> str:
    return f"shot-{int(shot['id']):02d}"


def shot_file(spec, kind: str, shot: dict, ext: str) -> Path:
    d = folder(spec) / kind
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{name(shot)}{ext}"


def picked(text: str) -> set[int]:
    """"3, 5-7" → {3, 5, 6, 7}"""
    out: set[int] = set()
    for part in str(text or "").replace(";", ",").split(","):
        a, _, b = part.strip().partition("-")
        if a.strip().isdigit():
            hi = int(b) if b.strip().isdigit() else int(a)
            out |= set(range(int(a), min(hi, int(a) + 200) + 1))
    return out


def start_from(spec, source: Path, redo: set[int]) -> dict:
    """Continue an earlier storyboard, as somebody left it: shots may be changed, deleted, moved, copied or added in
    storyboard.json. Pictures, clips and recordings follow the shot whose "id" they were made for; the shots to make again
    leave theirs behind. (Pictures and clips whose description changed are made again by the steps that make them.)"""
    src = source if source.is_dir() else source.parent
    if not (src / "storyboard.json").exists():
        found = sorted(src.rglob("storyboard.json"))
        if not found:
            _ol.fail(f"There is no storyboard.json in {src.name}. Choose the ‘film’ folder of an earlier storyboard.")
        src = found[0].parent
    dst = folder(spec)
    for item in src.iterdir():
        if item.is_dir() and item.name == "cast":
            shutil.copytree(item, dst / item.name, dirs_exist_ok=True)
        elif item.is_file() and (item.name == "storyboard.json" or item.stem == "music"):
            shutil.copy2(item, dst / item.name)
    raw = load(spec)
    before = []
    for i, s in enumerate(x for x in raw.get("shots") or [] if isinstance(x, dict)):
        if str(s.get("picture") or "").strip():
            before.append(int(s["id"]) if str(s.get("id") or "").isdigit() else 0 if "id" in s else i + 1)
    story = check(raw)
    taken: set[int] = set()
    for s, old in zip(story["shots"], before):
        again = old in redo
        s["seed_shift"] += 1 if again or old in taken else 0
        if old and old not in taken:              # a copied shot starts afresh
            for kind in ("frames", "clips", "voice"):
                if again and kind != "voice":
                    continue
                for f in (src / kind).glob(f"shot-{old:02d}.*"):
                    (dst / kind).mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, dst / kind / f"{name(s)}{f.name[len(f'shot-{old:02d}'):]}")
        taken.add(old)
    return story


def made_with(f: Path) -> str:
    """The description a picture was painted from (kept inside it), "" when unknown."""
    try:
        from PIL import Image
        with Image.open(f) as im:
            return str(json.loads((getattr(im, "text", None) or im.info or {}).get("OpenLift") or "{}").get("prompt") or "")
    except Exception:  # noqa: BLE001 - no picture or no record
        return ""


def check(story: dict) -> dict:
    """Whatever wrote or edited it: every field there, ids in order, lengths possible."""
    shots = []
    for s in (x for x in story.get("shots") or [] if isinstance(x, dict)):
        words = {k: " ".join(str(s.get(k) or "").split()) for k in ("picture", "movement", "narration", "sound")}
        if not words["picture"]:
            continue
        try:
            sec = float(s.get("seconds") or 5)
        except (TypeError, ValueError):
            sec = 5.0
        shots.append({**words, "id": len(shots) + 1, "seconds": round(max(2.0, min(15.0, sec)), 2),
                      "cast": [str(c) for c in s.get("cast") or []], "seed_shift": int(s.get("seed_shift") or 0)})
    if not shots:
        _ol.fail("The storyboard has no shots.")
    cast = [{"name": " ".join(str(c.get("name") or "").split()), "look": " ".join(str(c.get("look") or "").split())}
            for c in story.get("cast") or [] if isinstance(c, dict) and c.get("name") and c.get("look")]
    names = {c["name"] for c in cast}
    for s in shots:
        s["cast"] = [c for c in s["cast"] if c in names][:3]
    return {"title": " ".join(str(story.get("title") or "Untitled").split()), "idea": str(story.get("idea") or ""),
            "look": story.get("look") if story.get("look") in LOOKS else "cartoon", "look_words": str(story.get("look_words") or ""),
            "ratio": str(story.get("ratio") or "16:9"), "language": str(story.get("language") or "en"),
            "music": str(story.get("music") or ""), "written_by": str(story.get("written_by") or ""), "cast": cast, "shots": shots}


def look_words(story: dict) -> str:
    return (story.get("look_words") or LOOKS[story["look"]][1]).rstrip(".") + "."
