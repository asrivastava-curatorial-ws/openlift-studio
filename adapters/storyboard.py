"""Story → storyboard: title, characters, and for every shot the still picture, the movement and the narration.

Environment: llm. Params: prompt (an idea, or with script = "mine" the exact narration), script (write | mine | none),
look, seconds, language, ratio, llm_model, redo. Inputs: storyboard (folder of an earlier one: nothing is written anew).
Output: storyboard (path of film/storyboard.json)
"""

from __future__ import annotations

import json
import re

import _film
import _ol
import _songwriting as script
import _timedtext

SHOT = 5.0                          # seconds the video model films in one go
PER_CALL = 5                        # shots written per request, so that small models keep the thread
LANG = {"en": "English", "en-gb": "English", "hi": "Hindi", "kn": "Kannada", "ta": "Tamil", "te": "Telugu", "ml": "Malayalam",
        "mr": "Marathi", "bn": "Bengali", "gu": "Gujarati", "or": "Odia", "as": "Assamese", "ur": "Urdu", "ne": "Nepali",
        "sa": "Sanskrit", "kok": "Konkani", "mai": "Maithili", "es": "Spanish", "fr": "French", "it": "Italian",
        "pt": "Portuguese", "ja": "Japanese", "zh": "Mandarin Chinese"}
TEXT = {"type": "string", "maxLength": 900}

DIRECTOR = """You are the director of short, clear, beautiful educational films for museums and schools. You think in shots of a few seconds each. Facts must be right: if you are not sure of a date, a number or a name, leave it out. The films show invented characters, places, objects and processes, never a real living person."""

OUTLINE = """Plan the film.
- title: short.
- music: one sentence for a composer: instruments, mood, tempo. Instrumental only.
- cast: the characters or objects that appear in more than one shot, at most 4. For each a short name and look: one exact description that a painter can repeat every time (age, build, hair, clothes with colours, or for an object its shape, material and colours). An empty list is fine.
- beats: exactly {n} entries, one per shot, in order: what the shot shows and what it is for. The first one makes people curious, the last one closes the thought."""

DETAIL = """Write the shots {a} to {b} of this film, exactly {k} of them.
For each shot:
- picture: the first instant as a still picture for an image model, 40 to 80 words: subject, place, composition, shot size and angle, light, colours. Describe characters only by their name; do not describe their look again. No text in the picture. Do not mention the art style.
- movement: what moves during the shot and what the camera does, 15 to 40 words, one continuous movement that fits {sec} seconds.
- cast: the names of the characters from the list who are in the picture.{voice}
Neighbouring shots differ in size or angle."""

VOICE = """
- narration: what the narrator says during this shot, in {lang}{letters}, at most {words} words, spoken language, one thought. It must not describe the picture; it says what the viewer cannot see. The sentences of all shots together form one flowing text."""


def outline_schema(n: int) -> dict:
    return {"type": "object", "properties": {
        "title": {"type": "string", "maxLength": 80}, "music": {"type": "string", "maxLength": 300},
        "cast": {"type": "array", "maxItems": 4, "items": {"type": "object", "properties": {
            "name": {"type": "string", "maxLength": 40}, "look": {"type": "string", "maxLength": 400}}, "required": ["name", "look"]}},
        "beats": {"type": "array", "minItems": n, "maxItems": n, "items": {"type": "string", "maxLength": 300}}},
        "required": ["title", "music", "cast", "beats"]}


def shots_schema(k: int, voice: bool) -> dict:
    props = {"picture": TEXT, "movement": {"type": "string", "maxLength": 500}, "cast": {"type": "array", "maxItems": 3, "items": {"type": "string"}}}
    if voice:
        props["narration"] = {"type": "string", "maxLength": 400}
    return {"type": "object", "properties": {"shots": {"type": "array", "minItems": k, "maxItems": k, "items": {
        "type": "object", "properties": props, "required": list(props)}}}, "required": ["shots"]}


def split_script(text: str, seconds_per_word: float = 0.42) -> list[str]:
    """The user's own narration in pieces of one shot each: whole sentences, about 4 to 9 seconds."""
    out: list[str] = []
    for para in re.split(r"\n\s*\n", text.strip()):
        cur = ""
        for s in _timedtext.split_sentences(" ".join(para.split())):
            if cur and len((cur + " " + s).split()) * seconds_per_word > 9:
                out.append(cur)
                cur = s
            else:
                cur = f"{cur} {s}".strip()
            if len(cur.split()) * seconds_per_word >= 4.5:
                out.append(cur)
                cur = ""
        if cur:
            if out and len(cur.split()) * seconds_per_word < 2 and len(out[-1].split()) * seconds_per_word < 7:
                out[-1] += " " + cur
            else:
                out.append(cur)
    return out


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    redo = _film.picked(p.get("redo"))
    earlier = spec.input_list("storyboard")
    if earlier:
        story = _film.start_from(spec, earlier[0], redo)
        f = _film.save(spec, story)
        _ol.log(f"Continuing ‘{story['title']}’: {len(story['shots'])} shots" + (f", making {sorted(redo)} again" if redo else ""))
        _ol.output("storyboard", str(f))
        _ol.progress(1.0, "Storyboard ready")
        return

    from _llm import LocalLLM
    idea = str(p.get("prompt") or "").strip()
    mode, lang = str(p.get("script") or "write"), str(p.get("language") or "en")
    mine = split_script(idea) if mode == "mine" else []
    n = len(mine) or max(2, min(36, round(float(p.get("seconds") or 30) / SHOT)))
    if len(mine) > 60:
        _ol.fail(f"This text needs {len(mine)} shots. Make films of at most about six minutes: split it into parts.")
    llm = LocalLLM(spec, wanted=str(p.get("llm_model") or "auto"), seed=int(p.get("enhance_seed", 42)))
    look = str(p.get("look") or "cartoon")
    say = LANG.get(lang, "English")
    letters = f", written in {script.SCRIPT_NAME[lang]} script" if lang in script.SCRIPT_NAME else ""

    _ol.progress(0.08, "Planning the film")
    ask = f"The film lasts about {n * SHOT:.0f} seconds: {n} shots. Look: {_film.LOOKS[look][0]}.\n\n"
    ask += ("The narration is fixed. Each beat shows what belongs to its piece:\n" + "\n".join(f"{i + 1}. {t}" for i, t in enumerate(mine))
            if mine else f"Idea: {idea}")
    plan = llm.chat_json([{"role": "system", "content": DIRECTOR + "\n\n" + OUTLINE.format(n=n)}, {"role": "user", "content": ask}],
                         outline_schema(n), temperature=0.7, max_tokens=700 + 90 * n)
    if not plan or not plan.get("beats"):
        _ol.fail("The language model did not finish the plan. Try again, or choose a larger model.")
    beats = [str(b) for b in plan["beats"]][:n]
    beats += [beats[-1]] * (n - len(beats))
    cast = [c for c in plan.get("cast") or [] if c.get("name") and c.get("look")]

    shots: list[dict] = []
    voice = mode == "write"
    words = 11 if lang in ("en", "en-gb", "es", "fr", "it", "pt") else 10
    for a in range(0, n, PER_CALL):
        b = min(n, a + PER_CALL)
        _ol.progress(0.2 + 0.72 * a / n, f"Writing shots {a + 1}–{b} of {n}")
        system = DIRECTOR + "\n\n" + DETAIL.format(a=a + 1, b=b, k=b - a, sec=int(SHOT),
                                                   voice=VOICE.format(lang=say, letters=letters, words=words) if voice else "")
        context = {"title": plan["title"], "idea": idea[:1500] if not mine else "", "cast": cast,
                   "all beats": [f"{i + 1}. {x}" for i, x in enumerate(beats)]}
        if shots:
            context["shots just before"] = [{k: s[k] for k in ("picture", "narration") if s.get(k)} for s in shots[-2:]]
        if mine:
            context["narration, fixed"] = [f"{i + 1}. {mine[i]}" for i in range(a, b)]
        messages = [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(context, ensure_ascii=False)}]
        got, best = None, (-1, 0)
        for attempt in range(2):
            data = llm.chat_json(messages, shots_schema(b - a, voice), temperature=0.7 if attempt == 0 else 0.5, max_tokens=330 * (b - a) + 200)
            part = [s for s in (data or {}).get("shots") or [] if str(s.get("picture") or "").strip()]
            issues = []
            if len(part) < b - a:
                issues.append(f"There must be exactly {b - a} shots.")
            if voice:
                late = [a + i + 1 for i, s in enumerate(part) if len(str(s.get("narration") or "").split()) > words * 1.6]
                if late:
                    issues.append(f"The narration of shot {', '.join(map(str, late))} is too long: at most {words} words.")
                if letters and part and not script.in_script(" ".join(str(s.get("narration") or "") for s in part), lang):
                    issues.append(f"The narration must be in {say}{letters}.")
            if part and (len(part), -len(issues)) > best:       # complete before anything else, then the one with fewer faults
                got, best = part, (len(part), -len(issues))
            if not issues:
                break
            _ol.log("Revising: " + " ".join(issues))
            messages += [{"role": "assistant", "content": json.dumps(data, ensure_ascii=False)},
                         {"role": "user", "content": "Improve these shots and return them complete:\n- " + "\n- ".join(issues)}]
        if not got:
            _ol.fail(f"The language model did not finish shots {a + 1}–{b}. Try again, or choose a larger model.")
        got += [{**got[-1]} for _ in range(b - a - len(got))]
        for i, s in enumerate(got[: b - a]):
            shots.append({**s, "id": a + i + 1, "seconds": SHOT, "narration": mine[a + i] if mine else (s.get("narration") or "")})

    story = _film.check({"title": plan["title"], "idea": idea, "look": look, "ratio": str(p.get("ratio") or "16:9"), "language": lang,
                         "music": plan.get("music"), "cast": cast, "shots": shots, "written_by": llm.name})
    f = _film.save(spec, story)
    _ol.artifact("file", f, "Storyboard (can be edited and used again)")
    _ol.metric("title", story["title"])
    _ol.metric("shots", len(story["shots"]))
    _ol.metric("written_by", llm.name)
    _ol.output("storyboard", str(f))
    _ol.progress(1.0, f"{story['title']}: {len(story['shots'])} shots")


if __name__ == "__main__":
    main()
