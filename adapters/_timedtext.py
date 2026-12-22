"""Timed text for OpenLift's audio tools: reading and writing LRC (with word timings), SRT and WebVTT.

Standard library only, so every audio environment can use it. A cue is a dict:
    {"start": seconds, "end": seconds, "text": "one line or more", "words": [[start, end, "word"], ...]}
"words" is optional; when present it gives karaoke timing for each word.
"""

from __future__ import annotations

import re
from pathlib import Path

_LRC_TIME = re.compile(r"\[(\d{1,3}):(\d{1,2}(?:[.:]\d{1,3})?)\]")
_LRC_WORD = re.compile(r"<(\d{1,3}):(\d{1,2}(?:[.:]\d{1,3})?)>")
_LRC_TAG = re.compile(r"^\[([a-zA-Z#]+):(.*)\]\s*$")
_CUE_TIME = re.compile(r"(?:(\d+):)?(\d{1,2}):(\d{1,2})[.,](\d{1,3})")
_ARROW = re.compile(r"^\s*(\S+)\s+-->\s+(\S+)")
_HTML_TAG = re.compile(r"</?[a-zA-Z][^>]*>|<\d[\d:.]*>")
TIMED_EXT = {".lrc", ".srt", ".vtt"}


def _mmss(m: str, s: str) -> float:
    return int(m) * 60 + float(s.replace(":", "."))


def _clock(text: str) -> float:
    m = _CUE_TIME.fullmatch(text.strip())
    if not m:
        raise ValueError(f"not a time: {text!r}")
    h, mi, s, ms = m.groups()
    return int(h or 0) * 3600 + int(mi) * 60 + int(s) + int(ms.ljust(3, "0")[:3]) / 1000


def parse_lrc(text: str, duration: float | None = None) -> list[dict]:
    """LRC lines ([mm:ss.xx]text, several stamps per line allowed) with optional <mm:ss.xx> word stamps
    and an [offset:±ms] tag. A line ends where the next one starts (the last after 5 s or at `duration`)."""
    offset = 0.0
    rows: list[tuple[float, str]] = []
    for raw in text.splitlines():
        line = raw.strip()
        tag = _LRC_TAG.match(line)
        if tag and not _LRC_TIME.match(line):
            if tag.group(1).lower() == "offset":
                try:
                    offset = float(tag.group(2).strip()) / 1000.0
                except ValueError:
                    pass
            continue
        stamps = []
        while True:
            m = _LRC_TIME.match(line)
            if not m:
                break
            stamps.append(_mmss(m.group(1), m.group(2)))
            line = line[m.end():]
        for t in stamps:
            rows.append((t, line.strip()))
    rows.sort(key=lambda r: r[0])
    cues: list[dict] = []
    for i, (t, body) in enumerate(rows):
        start = max(0.0, t - offset)  # [offset:+100] shows lyrics 100 ms earlier
        nxt = rows[i + 1][0] - offset if i + 1 < len(rows) else None
        end = nxt if nxt is not None else (min(start + 5.0, duration) if duration else start + 5.0)
        words = []
        if _LRC_WORD.search(body):
            parts = _LRC_WORD.split(body)  # [text0, m, s, text1, m, s, text2, ...]
            plain = parts[0]
            for k in range(1, len(parts), 3):
                wt = max(0.0, _mmss(parts[k], parts[k + 1]) - offset)
                word = parts[k + 2]
                if word.strip():
                    words.append([wt, None, word.strip()])
                plain += word
            for j, w in enumerate(words):
                w[1] = words[j + 1][0] if j + 1 < len(words) else end
            body = re.sub(r"\s+", " ", plain).strip()
        if not body:
            continue  # an empty stamped line clears the screen: the previous line's end already covers it
        cue = {"start": round(start, 3), "end": round(max(end, start + 0.05), 3), "text": body}
        if words:
            cue["words"] = [[round(a, 3), round(b, 3), w] for a, b, w in words]
        cues.append(cue)
    return cues


def _parse_blocks(text: str) -> list[dict]:
    cues: list[dict] = []
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    i = 0
    while i < len(lines):
        m = _ARROW.match(lines[i])
        if not m:
            i += 1
            continue
        try:
            start, end = _clock(m.group(1)), _clock(m.group(2))
        except ValueError:
            i += 1
            continue
        i += 1
        body = []
        while i < len(lines) and lines[i].strip() and not _ARROW.match(lines[i]):
            body.append(_HTML_TAG.sub("", lines[i]).strip())
            i += 1
        # A numeric SRT index directly above the next arrow belongs to the next cue, not to this text
        if body and body[-1].isdigit() and i < len(lines) and _ARROW.match(lines[i]):
            body.pop()
        txt = "\n".join(b for b in body if b)
        if txt:
            cues.append({"start": round(start, 3), "end": round(max(end, start + 0.05), 3), "text": txt})
    return cues


def lrc_tags(text: str) -> dict[str, str]:
    """ID tags of an LRC file: ti (title), ar (artist), al (album), by, offset, length..."""
    tags = {}
    for raw in text.splitlines():
        m = _LRC_TAG.match(raw.strip())
        if m and not _LRC_TIME.match(raw.strip()):
            tags[m.group(1).lower()] = m.group(2).strip()
    return tags


def parse_srt(text: str) -> list[dict]:
    return _parse_blocks(text)


def parse_vtt(text: str) -> list[dict]:
    body = re.sub(r"(?ms)^(NOTE|STYLE|REGION)\b.*?(?:\n\n|\Z)", "", text)
    return _parse_blocks(body)


def parse(text: str, kind: str, duration: float | None = None) -> list[dict]:
    kind = kind.lower().lstrip(".")
    if kind == "lrc":
        return parse_lrc(text, duration)
    if kind == "srt":
        return parse_srt(text)
    if kind == "vtt":
        return parse_vtt(text)
    raise ValueError(f"unknown timed-text format: {kind}")


def read(path: str | Path, duration: float | None = None) -> list[dict]:
    p = Path(path)
    text = p.read_text("utf-8-sig", errors="replace")
    kind = p.suffix.lower().lstrip(".")
    if kind not in ("lrc", "srt", "vtt"):
        kind = "vtt" if text.lstrip().startswith("WEBVTT") else ("srt" if "-->" in text else "lrc")
    return parse(text, kind, duration)


def sibling(path: str | Path) -> Path | None:
    """The timed text that belongs to an audio or video file: same name, .lrc / .vtt / .srt."""
    p = Path(path)
    for ext in (".lrc", ".vtt", ".srt"):
        c = p.with_suffix(ext)
        if c.is_file():
            return c
    return None


def _ts(t: float, sep: str) -> str:
    ms = int(round(max(0.0, t) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def _lrc_ts(t: float) -> str:
    cs = int(round(max(0.0, t) * 100))
    m, cs = divmod(cs, 6000)
    return f"{m:02d}:{cs // 100:02d}.{cs % 100:02d}"


def to_srt(cues: list[dict]) -> str:
    out = []
    for i, c in enumerate(cues, 1):
        out.append(f"{i}\n{_ts(c['start'], ',')} --> {_ts(c['end'], ',')}\n{c['text']}\n")
    return "\n".join(out)


def to_vtt(cues: list[dict], lang: str | None = None) -> str:
    head = "WEBVTT" + (f"\nLanguage: {lang}" if lang else "") + "\n"
    out = [head]
    for c in cues:
        out.append(f"{_ts(c['start'], '.')} --> {_ts(c['end'], '.')}\n{c['text']}\n")
    return "\n".join(out)


def to_lrc(cues: list[dict], title: str = "", words: bool = True) -> str:
    """LRC with one stamp per line; with words, also <mm:ss.xx> before each word (enhanced LRC).
    A blank stamped line is added where a gap of more than 2 s follows a line, so players clear it."""
    out = [f"[ti:{title}]"] if title else []
    for i, c in enumerate(cues):
        text = c["text"].replace("\n", " ")
        if words and c.get("words"):
            text = " ".join(f"<{_lrc_ts(w[0])}>{w[2]}" for w in c["words"])
        out.append(f"[{_lrc_ts(c['start'])}]{text}")
        nxt = cues[i + 1]["start"] if i + 1 < len(cues) else None
        if nxt is None or nxt - c["end"] > 2.0:
            out.append(f"[{_lrc_ts(c['end'])}]")
    return "\n".join(out) + "\n"


def to_text(cues: list[dict]) -> str:
    return "\n".join(c["text"] for c in cues) + ("\n" if cues else "")


def write_all(cues: list[dict], base: Path, kinds=("srt", "vtt", "lrc", "txt"), lang: str | None = None,
              title: str = "") -> dict[str, Path]:
    """Write the cues next to `base` (a path without suffix) in each format; returns {kind: path}."""
    makers = {"srt": to_srt, "vtt": lambda c: to_vtt(c, lang), "lrc": lambda c: to_lrc(c, title), "txt": to_text}
    paths = {}
    for k in kinds:
        p = base.with_name(base.name + "." + k)
        p.write_text(makers[k](cues), "utf-8")
        paths[k] = p
    return paths


def split_sentences(text: str) -> list[str]:
    """Split narration into sentences: . ! ? । ॥ (Devanagari danda) and line breaks; keeps the punctuation."""
    parts = re.split(r"(?<=[.!?।॥؟])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p and p.strip()]


def wrap_caption(text: str, max_chars: int = 42) -> str:
    """Break a sentence into at most two balanced lines of about max_chars (subtitle convention)."""
    t = " ".join(text.split())
    if len(t) <= max_chars:
        return t
    words = t.split(" ")
    best, best_cost = t, 1e9
    for i in range(1, len(words)):
        a, b = " ".join(words[:i]), " ".join(words[i:])
        cost = abs(len(a) - len(b)) + (1000 if max(len(a), len(b)) > max_chars * 1.25 else 0)
        if cost < best_cost:
            best, best_cost = a + "\n" + b, cost
    return best


def chunk_cues(cues: list[dict], max_chars: int = 84, max_seconds: float = 6.0) -> list[dict]:
    """Split long cues that carry word timings into shorter ones (subtitle-sized), at word boundaries."""
    out = []
    for c in cues:
        words = c.get("words") or []
        if not words or (len(c["text"]) <= max_chars and c["end"] - c["start"] <= max_seconds):
            out.append(c)
            continue
        cur: list = []
        for w in words:
            cand = cur + [w]
            text = " ".join(x[2] for x in cand)
            if cur and (len(text) > max_chars or cand[-1][1] - cand[0][0] > max_seconds):
                out.append({"start": cur[0][0], "end": cur[-1][1], "text": " ".join(x[2] for x in cur), "words": cur})
                cur = [w]
            else:
                cur = cand
        if cur:
            out.append({"start": cur[0][0], "end": cur[-1][1], "text": " ".join(x[2] for x in cur), "words": cur})
    return out
