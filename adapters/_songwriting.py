"""Turns a language model's song plan into what ACE-Step 1.5 sings well, and checks it first.

The numbers come from ACE-Step's own 200 example songs (examples/text2music, MIT): about 25 sung lines of
7–8 syllables for a song of 200 s, a style written as two to four full sentences, and sections marked
[Intro], [Verse 1], [Chorus], [Bridge], [Outro]. Standard library only.
"""

from __future__ import annotations

import re

PARTS = ["Intro", "Verse", "Pre-Chorus", "Chorus", "Post-Chorus", "Hook", "Bridge", "Instrumental Break", "Build",
         "Drop", "Breakdown", "Final Chorus", "Outro"]
KEYS = [f"{n} {m}" for m in ("major", "minor") for n in ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")]
# main Unicode block of the scripts ACE-Step sings that a model may wrongly romanise
SCRIPTS = {"hi": (0x0900, 0x097F), "mr": (0x0900, 0x097F), "ne": (0x0900, 0x097F), "sa": (0x0900, 0x097F),
           "bn": (0x0980, 0x09FF), "pa": (0x0A00, 0x0A7F), "gu": (0x0A80, 0x0AFF), "ta": (0x0B80, 0x0BFF),
           "te": (0x0C00, 0x0C7F), "kn": (0x0C80, 0x0CFF), "ml": (0x0D00, 0x0D7F), "ur": (0x0600, 0x06FF),
           "ar": (0x0600, 0x06FF), "ru": (0x0400, 0x04FF), "uk": (0x0400, 0x04FF), "el": (0x0370, 0x03FF),
           "th": (0x0E00, 0x0E7F), "ko": (0xAC00, 0xD7AF), "he": (0x0590, 0x05FF)}
SCRIPT_NAME = {"hi": "Devanagari", "mr": "Devanagari", "ne": "Devanagari", "sa": "Devanagari", "bn": "Bengali",
               "pa": "Gurmukhi", "gu": "Gujarati", "ta": "Tamil", "te": "Telugu", "kn": "Kannada", "ml": "Malayalam",
               "ur": "Urdu", "ar": "Arabic", "ru": "Cyrillic", "uk": "Cyrillic", "el": "Greek", "th": "Thai",
               "ko": "Hangul", "he": "Hebrew"}
VIRAMAS = "\u094d\u09cd\u0a4d\u0acd\u0b4d\u0bcd\u0c4d\u0ccd\u0d4d"

SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string", "maxLength": 60},
        "style": {"type": "string", "maxLength": 520},
        "bpm": {"type": "integer"},
        "key": {"type": "string", "enum": KEYS},
        "beats_per_bar": {"type": "string", "enum": ["4", "3", "6"]},
        "length_seconds": {"type": "integer"},
        "sections": {"type": "array", "minItems": 4, "maxItems": 14, "items": {
            "type": "object",
            "properties": {
                "part": {"type": "string", "enum": PARTS},
                "manner": {"type": "string", "maxLength": 28},
                "lines": {"type": "array", "maxItems": 10, "items": {"type": "string", "maxLength": 90}}},
            "required": ["part", "manner", "lines"]}},
    },
    "required": ["title", "style", "bpm", "key", "beats_per_bar", "length_seconds", "sections"],
}
STYLE_SCHEMA = {"type": "object",
                "properties": {k: SCHEMA["properties"][k] for k in ("title", "style", "bpm", "key", "beats_per_bar")},
                "required": ["title", "style", "bpm", "key", "beats_per_bar"]}

STYLE_RULES = """style: two to four full English sentences, 250 to 480 characters, written like a producer's note. Say the genre and era, three to five named instruments and what each one does, the voice (gender, tone, delivery), the mood, the sound of the recording, and how the arrangement grows from verse to chorus and how it ends. Use texture words such as warm, crisp, airy, punchy, lush. Keep one coherent style: never combine genres that fight each other. Do not write numbers, tempo, key, artist names or song titles in it."""

SYSTEM = f"""You are a professional songwriter and producer. You turn a short request into a finished song for a music model that will sing exactly what you write.

{STYLE_RULES}

lyrics, in sections:
- Write in the requested language, in its own script, the way a native lyricist would: natural, idiomatic, singable. Never transliterate and never translate word for word.
- Usual order: Intro (no lines), Verse, Chorus, Verse, Chorus, Bridge, Final Chorus, Outro (no lines or one short line). Use an Instrumental Break without lines where a solo fits the style.
- Each line is one breath: 5 to 9 syllables. Lines in the same place of two verses have the same length.
- The chorus is the hook: four short lines that say the heart of the song, repeated with the same words each time.
- Use concrete pictures and facts from the request, one central image, clear rhymes. Avoid stock phrases about neon, electric hearts, endless dreams or shining stars. Facts must be true.
- Lines contain only words to sing: no directions, no section names, no emoji. Backing vocals may go in (brackets), rarely.
- manner: one or two words on how the part is performed (soft, anthemic, whispered, spoken, call and response), or empty. It must fit the style.

bpm fits the style (ballads 60-80, mid-tempo 85-115, dance 118-130). length_seconds is the length the request asks for, or 0. Everything must agree: instruments, mood and voice in the style are the ones the sections use."""


# ----------------------------------------------------------------------------- measuring
def syllables(line: str) -> int:
    """Roughly how many syllables are sung: vowel groups in Latin, Greek and Cyrillic, aksharas in Indian
    scripts, characters in Chinese, Japanese and Korean."""
    n = 0
    s = re.sub(r"\([^)]*\)", " ", line.lower())
    n += len(re.findall(r"[aeiouyàâäáãåāæèéêëēìíîïīòóôöõōøùúûüūýÿœαεηιουωάέήίόύώаеёиоуыэюяіїє]+", s))
    n -= len(re.findall(r"[bcdfghjklmnpqrstvwxz]e\b", s)) if re.search(r"[a-z]{2}", s) and n > 1 else 0
    prev_virama = False
    for ch in s:
        c = ord(ch)
        if 0x0900 <= c <= 0x0D7F:
            off = (c - 0x0900) % 0x80
            if ch in VIRAMAS:
                n -= 1
                prev_virama = True
                continue
            if 0x05 <= off <= 0x39:          # an independent vowel or a consonant with its vowel
                n += 1
        elif 0x4E00 <= c <= 0x9FFF or 0x3040 <= c <= 0x30FF or 0xAC00 <= c <= 0xD7AF or 0x0E01 <= c <= 0x0E2E:
            n += 1
        prev_virama = False
    del prev_virama
    return max(n, 1 if s.strip() else 0)


def in_script(text: str, language: str) -> bool:
    """False when a language with its own script was written in Latin letters."""
    if language not in SCRIPTS:
        return True
    lo, hi = SCRIPTS[language]
    letters = [c for c in text if c.isalpha()]
    if len(letters) < 12:
        return True
    return sum(lo <= ord(c) <= hi for c in letters) >= 0.5 * len(letters)


def lines_for(seconds: float) -> int:
    """How many sung lines fit a song of this length."""
    return max(4, min(40, round((seconds - 20) / 7.0))) if seconds else 24


def seconds_for(sections: list[dict]) -> int:
    """A length that gives every line room to be sung (too short is what makes songs sound rushed)."""
    sung = sum(len(s["lines"]) for s in sections)
    gaps = sum(1 for s in sections if not s["lines"])
    return int(max(30, min(300, round((5.5 * sung + 12 * gaps + 30) / 5) * 5)))


# ----------------------------------------------------------------------------- the plan
def tidy(data: dict) -> dict:
    """Clean what the model wrote: no directions inside lines, sane tempo, no empty parts that need words."""
    out = dict(data)
    out["style"] = " ".join(str(data.get("style") or "").split())[:510]
    out["title"] = " ".join(str(data.get("title") or "").split()).strip("\"'“”")[:60]
    try:
        out["bpm"] = min(200, max(45, int(data.get("bpm") or 0))) if int(data.get("bpm") or 0) > 0 else 0
    except (TypeError, ValueError):
        out["bpm"] = 0
    if out.get("key") not in KEYS:
        out["key"] = ""
    if str(out.get("beats_per_bar")) not in ("4", "3", "6", "2"):
        out["beats_per_bar"] = "4"
    secs = []
    for s in data.get("sections") or []:
        part = s.get("part") if s.get("part") in PARTS else "Verse"
        lines = []
        for ln in s.get("lines") or []:
            ln = re.sub(r"\[[^\]]*\]", "", str(ln)).strip().strip("\"“”")
            ln = re.sub(r"^\s*(?:verse|chorus|bridge|intro|outro)\s*\d*\s*:\s*", "", ln, flags=re.I)
            if ln and any(c.isalpha() for c in ln):
                lines.append(ln)
        manner = re.sub(r"[\[\]\-]+", " ", str(s.get("manner") or "")).strip().lower()
        manner = "" if manner in ("none", "normal", "empty", "n/a") else " ".join(manner.split()[:4])
        if not lines and part in ("Verse", "Pre-Chorus", "Chorus", "Post-Chorus", "Hook", "Bridge", "Final Chorus"):
            if part == "Chorus" or part == "Final Chorus":      # "repeat the chorus" left empty: repeat it
                first = next((x["lines"] for x in secs if x["part"] in ("Chorus", "Hook") and x["lines"]), [])
                lines = list(first)
            if not lines:
                continue
        secs.append({"part": part, "manner": manner, "lines": lines})
    out["sections"] = secs
    return out


def problems(data: dict, language: str, want_lines: int) -> list[str]:
    """What to send back to the model for one revision."""
    issues = []
    secs = data.get("sections") or []
    sung = [ln for s in secs for ln in s["lines"]]
    if len(data.get("style") or "") < 140:
        issues.append("The style is too short: write two to four full sentences (250 to 480 characters) as described.")
    if not any(s["part"] in ("Chorus", "Hook", "Final Chorus") and s["lines"] for s in secs):
        issues.append("There is no chorus with words.")
    if len(sung) < max(4, 0.6 * want_lines):
        issues.append(f"Only {len(sung)} sung lines: write about {want_lines}.")
    elif len(sung) > 1.6 * want_lines + 4:
        issues.append(f"{len(sung)} sung lines are too many: write about {want_lines}.")
    long_ = [ln for ln in sung if syllables(ln) > 12]
    if len(long_) > max(1, len(sung) // 6):
        issues.append("These lines are too long to sing in one breath; make each 5 to 9 syllables: "
                      + " / ".join(long_[:4]))
    if sung and not in_script(" ".join(sung), language):
        issues.append(f"The lyrics must be written in {SCRIPT_NAME[language]} script, not in Latin letters.")
    return issues


def lyrics_text(sections: list[dict]) -> str:
    """ACE-Step's lyrics format: [Verse 1], [Chorus - anthemic], a blank line between parts."""
    counts: dict[str, int] = {}
    blocks = []
    n_verses = sum(1 for s in sections if s["part"] == "Verse")
    for s in sections:
        name = s["part"]
        if name == "Verse" and n_verses > 1:
            counts[name] = counts.get(name, 0) + 1
            name = f"Verse {counts[s['part']]}"
        tag = f"[{name} - {s['manner']}]" if s["manner"] else f"[{name}]"
        blocks.append("\n".join([tag, *s["lines"]]))
    return "\n\n".join(blocks)


def add_tags(lyrics: str) -> str:
    """Section tags for lyrics pasted without any: a verse that comes back is the chorus."""
    text = lyrics.strip().replace("\r\n", "\n")
    if re.search(r"^\s*\[[^\]]+\]\s*$", text, re.M):
        return text
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    if len(blocks) < 2:
        return f"[Verse]\n{text}" if text else text

    def key(b: str) -> str:
        return re.sub(r"\W+", "", b.lower())

    seen: dict[str, int] = {}
    for b in blocks:
        seen[key(b)] = seen.get(key(b), 0) + 1
    out, verse = [], 0
    n_verses = sum(1 for b in blocks if seen[key(b)] == 1)
    for b in blocks:
        if seen[key(b)] > 1:
            out.append(f"[Chorus]\n{b}")
        else:
            verse += 1
            out.append(f"[Verse{f' {verse}' if n_verses > 1 else ''}]\n{b}")
    return "\n\n".join(out)
