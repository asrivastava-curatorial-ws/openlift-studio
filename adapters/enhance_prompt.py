"""Prompt enhancer (optional): a local language model turns a short idea into what an engine works best with.

Environment: llm. Used as the first step of a tool (‘Improve my prompt first’) and by the ✨ Improve button,
which shows the result in the form so it can be changed before anything is made.

Params: enhance_kind (song | cad | image | object | place | edit | video | svg | sound | motion), prompt, llm_model, and for songs
mode, lyrics, language, duration, bpm, key, time_signature.
Output: enhanced = {"kind", "fields": {parameter id: new value}, "notes": [...]}. The job engine gives
``fields`` to the steps that follow in place of the user's own values.
"""

from __future__ import annotations

import json

import _cadspec
import _ol
import _songwriting as song
from _llm import LocalLLM

PROMPT_SCHEMA = {"type": "object", "properties": {"prompt": {"type": "string", "maxLength": 1400}}, "required": ["prompt"]}
COMMON = ("Write in English whatever language the request is in. Keep every fact, name, number, place and colour the "
          "request gives, and add nothing that contradicts it. Return only the prompt.")

KINDS = {
    "image": """You write prompts for a text-to-image model. Expand the request into one flowing paragraph of 60 to 110 words: the subject with its visible details, what it is doing, the setting, the composition and camera (shot size, angle, lens), the light, the colours, and the medium or style. Be concrete and visual. Words that must appear in the picture go in double quotes exactly as given; ask for no other text. No quality buzzwords such as 8k or masterpiece, no lists. """,
    "object": """You describe one physical object or figure for a picture that will be turned into a 3D model. Write 40 to 80 words: what it is, its overall shape and proportions, its parts and how they join, materials, surface details and colours, all visible from the front at an angle. Only the thing itself: no scene, no background, no other things, no camera or light, no people around it. """,
    "place": """You write prompts for a 360-degree panorama seen from one standing point. Write one paragraph of 80 to 120 words that describes the whole surroundings: what is ahead, to the left, to the right and behind, how far away things are, the floor under the viewer, the ceiling or sky above, and the light and mood. Nothing closer than about one metre. No camera, lens or framing words, no quality buzzwords. """,
    "edit": """You write instructions for an image-editing model. Rewrite the request as one or two precise sentences: what to change, into what (material, colour, light, position), and what must stay exactly as it is (the subject's identity, pose, background, framing) unless the request changes it. """,
    "video": """You write prompts for a video model that makes one continuous shot of about five seconds. Write one paragraph of 70 to 120 words in the present tense: the subject and how it looks, the one main action and how it moves from start to end, the camera (static, slow push-in, pan, orbit, tracking), the setting, and the light and mood. Only movement that fits in five seconds. No cuts, no scene changes, no on-screen text, no sound. """,
    "svg": """You write drawing instructions for someone who draws flat vector graphics from simple shapes. Rewrite the request as clear instructions of 50 to 120 words: the canvas and background, each element from back to front with its basic shape, size and place on the canvas (left, centre, upper third), its colour as a hex value, line weight, and any text in double quotes with its size and weight. Keep it to at most twelve elements and one small colour palette. """,
    "svg-shapes": """You write captions for a model that draws small vector illustrations from a caption. Rewrite the request as one or two sentences, 20 to 50 words: the subject built from basic shapes (round head, triangular ears, curved tail), an explicit colour for each part, where the parts are, and the background colour. At most eight parts. No writing in the picture, no style buzzwords. """,
    "sound": """You write prompts for a sound-effects model. Rewrite the request as one sentence of 12 to 30 words naming the sound sources, what they do, their material, distance and space (close, distant, large hall, open air), and how the sound changes over time. No music unless asked for. """,
    "motion": """You write prompts for a model that animates one human body from text. Rewrite the request as one to three short sentences, 60 words at most, that begin with "A person". Describe only body movement: which limbs move, how, how fast, in which direction, and the end position. Put separate actions in separate sentences, in order. No objects, clothing, scenery, feelings or camera. """,
}
LABEL = {"image": "Improved image prompt", "object": "Improved object description", "place": "Improved place description", "edit": "Improved instruction", "video": "Improved video prompt",
         "svg": "Improved drawing brief", "svg-shapes": "Improved drawing caption", "sound": "Improved sound prompt", "motion": "Improved motion prompt",
         "cad": "Design specification", "song": "Song brief and lyrics"}


def progress(text: str, start: float, end: float, expect: int):
    def on(n, thinking):
        _ol.progress(start + (end - start) * min(1.0, n / expect), "Thinking it through" if thinking else text)
    return on


# ----------------------------------------------------------------------------- songs
def improve_song(llm: LocalLLM, p: dict) -> tuple[dict, list[str], str]:
    mode = str(p.get("mode") or "describe")
    request = " ".join(str(p.get("prompt") or "").split())
    lang = str(p.get("language") or "auto")
    want_s = float(p.get("duration") or 0)
    notes: list[str] = []
    fixed = []
    if int(p.get("bpm") or 0):
        fixed.append(f"tempo {int(p['bpm'])} BPM")
    if str(p.get("key") or "").strip():
        fixed.append(f"key {p['key']}")
    if mode in ("lyrics", "instrumental"):       # the user's words stay exactly as they are
        ask = (f"Request: {request}\n" + (f"Fixed: {', '.join(fixed)}.\n" if fixed else "")
               + ("It is instrumental: describe no voice, and say which instrument carries the melody."
                  if mode == "instrumental" else
                  "The lyrics are already written; the style must fit them:\n" + str(p.get("lyrics") or "")[:1500]))
        data = llm.chat_json([{"role": "system", "content": "You are a music producer.\n\n" + song.STYLE_RULES},
                              {"role": "user", "content": ask}], song.STYLE_SCHEMA, max_tokens=500,
                             on_tokens=progress("Writing the style", 0.2, 0.9, 220))
        if not data:
            _ol.fail("The language model did not return a usable style. Try again, or make the song without the enhancer.")
        data = song.tidy({**data, "sections": []})
        fields = {"prompt": data["style"], "bpm": int(p.get("bpm") or 0) or data["bpm"],
                  "key": str(p.get("key") or "") or data["key"]}
        if str(p.get("time_signature") or "auto") == "auto":
            fields["time_signature"] = data["beats_per_bar"]
        if mode == "lyrics":
            tagged = song.add_tags(str(p.get("lyrics") or ""))
            if tagged != str(p.get("lyrics") or "").strip():
                fields["lyrics"] = tagged
                notes.append("Your words are unchanged; [Verse] and [Chorus] marks were added.")
        return fields, notes, f"Style: {data['style']}\n\n{fields.get('lyrics', '')}".strip() + "\n"

    want = song.lines_for(want_s)
    where = {"auto": "the language of the request"}.get(lang, f"the language with ISO code '{lang}'")
    if lang in song.SCRIPT_NAME:
        where += f", written in {song.SCRIPT_NAME[lang]} script"
    ask = (f"Request: {request}\nLyrics in {where}.\nWrite about {want} sung lines in total"
           + (f" (the song lasts {want_s:.0f} seconds)." if want_s else " (or fewer if the request asks for a short piece).")
           + (f"\nFixed: {', '.join(fixed)}." if fixed else ""))
    messages = [{"role": "system", "content": song.SYSTEM}, {"role": "user", "content": ask}]
    data = llm.chat_json(messages, song.SCHEMA, temperature=0.8, max_tokens=2600,
                         on_tokens=progress("Writing the song", 0.15, 0.6, 900))
    if not data:
        _ol.fail("The language model did not finish the song. Try again, or make it without the enhancer.")
    data = song.tidy(data)
    if not want_s and 0 < int(data.get("length_seconds") or 0) <= 600:
        want_s = float(data["length_seconds"])
        want = song.lines_for(want_s)
    issues = song.problems(data, lang, want)
    if issues:
        _ol.log("Revising: " + " | ".join(issues))
        messages += [{"role": "assistant", "content": json.dumps(data, ensure_ascii=False)},
                     {"role": "user", "content": "Improve this song and return it complete:\n- " + "\n- ".join(issues)}]
        second = llm.chat_json(messages, song.SCHEMA, temperature=0.7, max_tokens=2600,
                               on_tokens=progress("Revising the song", 0.6, 0.95, 900))
        if second:
            second = song.tidy(second)
            left = song.problems(second, lang, want)
            if len(left) <= len(issues):
                data, issues = second, left
        notes += issues
    if not any(s["lines"] for s in data["sections"]):
        _ol.fail("The language model wrote no words for the song. Try again, or make it without the enhancer.")
    lyrics = song.lyrics_text(data["sections"])
    length = int(want_s) or song.seconds_for(data["sections"])
    fields = {"mode": "lyrics", "prompt": data["style"], "lyrics": lyrics[:4000], "duration": length,
              "bpm": int(p.get("bpm") or 0) or data["bpm"], "key": str(p.get("key") or "") or data["key"]}
    if str(p.get("time_signature") or "auto") == "auto":
        fields["time_signature"] = data["beats_per_bar"]
    text = f"{data['title']}\n\nStyle: {data['style']}\n\n{lyrics}\n"
    _ol.metric("title", data["title"])
    return fields, notes, text


# ----------------------------------------------------------------------------- parts
def improve_cad(llm: LocalLLM, p: dict, pictures: list | None = None) -> tuple[dict, list[str], str]:
    request = str(p.get("prompt") or "").strip()
    if pictures and llm.sees:
        _ol.progress(0.08, f"Looking at your {len(pictures)} picture(s)")
        seen = _cadspec.read_references(llm, pictures, request)
        if seen:
            request = f"{request}\n\n{seen}"
    b = llm.chat_json([{"role": "system", "content": _cadspec.BRIEF_SYSTEM}, {"role": "user", "content": request}],
                      _cadspec.BRIEF_SCHEMA, temperature=0.3, max_tokens=1300,
                      on_tokens=progress("Writing the specification", 0.2, 0.9, 500))
    if not b:
        _ol.fail("The language model did not return a usable specification. Try again, or switch the enhancer off.")
    text = _cadspec.brief_text(b)
    if _cadspec.lost_numbers(request, text):            # the user's own numbers always win
        text += "\nAlso required by the request: " + request
    notes = ["Assumed: " + a for a in b.get("assumptions") or []]
    return {"prompt": text}, notes, text + ("\n\nAssumptions:\n- " + "\n- ".join(b["assumptions"]) if b.get("assumptions") else "") + "\n"


STYLE_WORDS = {"photo": "a photograph", "museum": "a museum illustration", "watercolour": "a watercolour painting",
               "oil": "an oil painting", "flat": "a flat vector illustration", "isometric": "an isometric illustration",
               "3d": "a soft 3D render", "comic": "a comic panel", "line": "an ink line drawing", "blueprint": "a blueprint",
               "poster": "a vintage poster"}


def improve_text(llm: LocalLLM, kind: str, p: dict) -> tuple[dict, list[str], str]:
    request = str(p.get("prompt") or "").strip()
    if kind == "image" and str(p.get("ratio")) == "360":
        kind = "place"
    if kind == "svg" and str(p.get("model")) == "omnisvg":
        kind = "svg-shapes"
    if kind == "image" and STYLE_WORDS.get(str(p.get("style"))):
        request += f"\n(The picture is {STYLE_WORDS[p['style']]}.)"
    data = llm.chat_json([{"role": "system", "content": KINDS[kind] + COMMON}, {"role": "user", "content": request}],
                         PROMPT_SCHEMA, temperature=0.7, max_tokens=600,
                         on_tokens=progress("Writing the prompt", 0.2, 0.9, 180))
    prompt = " ".join(str((data or {}).get("prompt") or "").split())
    if len(prompt) < 8:
        _ol.fail("The language model did not return a usable prompt. Try again, or switch the enhancer off.")
    return {"prompt": prompt}, [], prompt + "\n"


def improve_video(llm: LocalLLM, p: dict, picture: str | None) -> tuple[dict, list[str], str]:
    """A shot description; the still first frame when there is no picture; one line per further 5 seconds."""
    request = str(p.get("prompt") or "").strip()
    more = max(0, -(-int(float(p.get("seconds") or 5)) // 5) - 1) if not str(p.get("then") or "").strip() else 0
    props: dict = {"prompt": {"type": "string", "maxLength": 1200}}
    extra = ""
    if not picture:
        props = {"first_frame": {"type": "string", "maxLength": 1200}, **props}
        extra += (" Also write first_frame: the very first instant of the shot as a still picture, for a text-to-image model: "
                  "60 to 100 words on subject, setting, composition, lens, light and colours, without any movement.")
    else:
        extra += (" The shot starts from a given picture: describe the movement and the camera, name the things in the picture "
                  "only briefly, and add nothing that is not in it.")
    if more:
        props["next"] = {"type": "array", "items": {"type": "string", "maxLength": 500}, "minItems": more, "maxItems": more}
        extra += (f" The video goes on for {more} more part(s) of five seconds without a cut: write one sentence for each in next, "
                  "with what happens then; the place, the light and the look stay the same.")
    schema = {"type": "object", "properties": props, "required": list(props)}
    system = KINDS["video"] + COMMON.replace("Return only the prompt.", "") + extra
    ask, data = request or "Bring this picture to life with gentle, natural movement.", None
    on = progress("Writing the shot", 0.2, 0.9, 320)
    if picture and llm.sees:
        data = llm.look([picture], system + "\n\nRequest: " + ask, schema=schema, max_tokens=1000)
    if not data:
        data = llm.chat_json([{"role": "system", "content": system}, {"role": "user", "content": ask}], schema, temperature=0.7,
                             max_tokens=1000, on_tokens=on)
    data = data or {}
    prompt = " ".join(str(data.get("prompt") or "").split())
    if len(prompt) < 8:
        _ol.fail("The language model did not return a usable prompt. Try again, or switch the enhancer off.")
    fields, text = {"prompt": prompt}, prompt + "\n"
    still = " ".join(str(data.get("first_frame") or "").split())
    if still:
        fields["first_frame"] = still
        text = f"First frame: {still}\n\nMovement: {prompt}\n"
    then = [" ".join(str(x).split()) for x in (data.get("next") or []) if str(x).strip()][:more]
    if then:
        fields["then"] = "\n".join(then)
        text += "\nThen:\n- " + "\n- ".join(then) + "\n"
    return fields, [], text


def main() -> None:
    spec = _ol.load_spec()
    p = spec.params
    kind = str(p.get("enhance_kind") or "image")
    if kind not in LABEL:
        _ol.fail(f"Unknown kind of prompt: {kind}")
    picture = next((str(f) for f in spec.input_list("image")), None) if kind == "video" else None
    references = [str(f) for f in spec.input_list("references")[:4]] if kind == "cad" else []
    if len(str(p.get("prompt") or "").strip()) < 3 and not picture:
        _ol.fail("Write your idea first; a few words are enough.")
    llm = LocalLLM(spec, wanted=str(p.get("llm_model") or "auto"), seed=int(p.get("enhance_seed", 42)),
                   vision=bool(picture or references))
    if kind == "song":
        fields, notes, text = improve_song(llm, p)
    elif kind == "cad":
        fields, notes, text = improve_cad(llm, p, references)
    elif kind == "video":
        fields, notes, text = improve_video(llm, p, picture)
    else:
        fields, notes, text = improve_text(llm, kind, p)
    od = spec.out_dir("prompt")
    f = od / "improved.txt"
    f.write_text(text, encoding="utf-8")
    (od / "improved.json").write_text(json.dumps({"kind": kind, "model": llm.name, "request": p.get("prompt"),
                                                  "fields": fields, "notes": notes}, indent=1, ensure_ascii=False),
                                      encoding="utf-8")
    _ol.artifact("file", f, LABEL[kind])
    for n in notes[:6]:
        _ol.log("Note: " + n)
    _ol.metric("written_by", llm.name)
    _ol.output("enhanced", {"kind": kind, "request": str(p.get("prompt") or ""), "fields": fields, "notes": notes,
                            "model": llm.name, "pictures_read": bool(references and llm.sees)})
    _ol.progress(1.0, LABEL[kind] + " ready")


if __name__ == "__main__":
    main()
