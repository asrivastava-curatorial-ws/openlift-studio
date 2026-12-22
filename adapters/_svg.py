"""Plain, safe, CorelDRAW-friendly SVG: parse, sanitise, check and write.

Used by Text → SVG (to check what the language model wrote, and tell it what to fix) and Image → SVG.
Keeps SVG 1.1 shapes, groups, text and gradients with presentation attributes. Removes everything that
CorelDRAW imports poorly or that is unsafe to open: scripts, event handlers, links, embedded images,
<style>/CSS classes, filters, masks, clip paths, foreignObject. "style" attributes are turned into plain
attributes. Standard library only.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", NS)

SHAPES = {"path", "rect", "circle", "ellipse", "line", "polyline", "polygon", "text"}
ALLOWED = SHAPES | {"svg", "g", "defs", "title", "desc", "tspan", "linearGradient", "radialGradient", "stop"}
DROP_WITH_CHILDREN = {"script", "style", "foreignObject", "image", "filter", "mask", "clipPath", "pattern",
                      "symbol", "use", "marker", "animate", "animateTransform", "animateMotion", "set", "metadata",
                      "a", "switch", "iframe", "audio", "video"}
ATTRS = {
    "id", "x", "y", "x1", "y1", "x2", "y2", "cx", "cy", "r", "rx", "ry", "fx", "fy", "width", "height", "d",
    "points", "fill", "stroke", "stroke-width", "stroke-linecap", "stroke-linejoin", "stroke-miterlimit",
    "stroke-dasharray", "stroke-dashoffset", "fill-opacity", "stroke-opacity", "opacity", "fill-rule",
    "transform", "viewBox", "version", "font-family", "font-size", "font-weight", "font-style", "text-anchor",
    "dominant-baseline", "letter-spacing", "word-spacing", "offset", "stop-color", "stop-opacity",
    "gradientUnits", "gradientTransform", "spreadMethod", "dx", "dy", "preserveAspectRatio", "xml:space",
}
STYLE_TO_ATTR = {a for a in ATTRS if "-" in a or a in ("fill", "stroke", "opacity")}
NUM = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?(px|mm|cm|in|pt|pc|%)?$")
PATH_TOKEN = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[\s,]+")
URL_REF = re.compile(r"^url\(#[A-Za-z_][\w.\-]*\)$")


class SvgError(ValueError):
    def __init__(self, message: str, line: int | None = None):
        super().__init__(message)
        self.line = line


def _local(tag: str) -> str:
    return tag.split("}", 1)[1] if tag.startswith("{") else tag


def parse(text: str) -> ET.Element:
    if re.search(r"<!DOCTYPE|<!ENTITY", text, re.I):
        raise SvgError("Remove the <!DOCTYPE>/<!ENTITY> declarations: plain SVG needs none.")
    text = text.strip().lstrip("\ufeff")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as e:
        line = getattr(e, "position", (None, None))[0]
        raise SvgError(f"The SVG is not well-formed XML: {e}", line) from None
    if _local(root.tag) != "svg":
        raise SvgError("The document must start with an <svg> element.")
    return root


def _path_ok(d: str) -> str | None:
    pos = 0
    toks = []
    for m in PATH_TOKEN.finditer(d):
        if m.start() != pos:
            return f"unexpected text {d[pos:pos + 12]!r}"
        pos = m.end()
        t = m.group(0)
        if not t.strip(" ,\n\t\r"):
            continue
        toks.append(t)
    if pos != len(d):
        return f"unexpected text {d[pos:pos + 12]!r}"
    if not toks:
        return "empty path data"
    if toks[0] not in ("M", "m"):
        return "path data must start with M (moveto)"
    return None


def _num_ok(v: str) -> bool:
    return bool(NUM.match(v.strip()))


def sanitise(root: ET.Element) -> list[str]:
    """Clean in place; returns the notes of what was removed or changed."""
    notes: list[str] = []
    ids = set()

    def walk(el: ET.Element) -> None:
        for child in list(el):
            if not isinstance(child.tag, str):        # comments / processing instructions
                el.remove(child)
                continue
            name = _local(child.tag)
            if name in DROP_WITH_CHILDREN or name not in ALLOWED:
                el.remove(child)
                notes.append(f"removed <{name}>")
                continue
            clean_attrs(child, name)
            walk(child)

    def clean_attrs(el: ET.Element, name: str) -> None:
        style = el.attrib.pop("style", None)
        if style:
            for decl in style.split(";"):
                if ":" in decl:
                    k, v = (x.strip() for x in decl.split(":", 1))
                    if k in STYLE_TO_ATTR and k not in el.attrib:
                        el.set(k, v)
        for k in list(el.attrib):
            local = _local(k) if k.startswith("{") else k
            v = el.attrib[k]
            if k.startswith("{http://www.w3.org/XML/1998/namespace}"):
                continue
            if local not in ATTRS or local.lower().startswith("on"):
                del el.attrib[k]
                notes.append(f"removed attribute {local} from <{name}>")
            elif "url(" in v and not URL_REF.match(v.strip()):
                del el.attrib[k]
                notes.append(f"removed an external reference in {local}")
            elif "javascript:" in v.lower() or "expression(" in v.lower():
                del el.attrib[k]
                notes.append(f"removed unsafe value of {local}")
        if el.get("id"):
            if el.get("id") in ids:
                del el.attrib["id"]
            else:
                ids.add(el.get("id"))

    clean_attrs(root, "svg")
    walk(root)
    return notes


def check(root: ET.Element) -> dict:
    """Raise SvgError with a fixable message, or return a summary of the drawing."""
    vb = root.get("viewBox")
    if not vb:
        w, h = root.get("width"), root.get("height")
        nums = [re.match(r"[\d.]+", x or "") for x in (w, h)]
        if all(nums):
            vb = f"0 0 {float(nums[0].group(0)):g} {float(nums[1].group(0)):g}"
            root.set("viewBox", vb)
        else:
            raise SvgError("The <svg> element needs a viewBox, e.g. viewBox=\"0 0 800 600\".")
    try:
        vbx = [float(x) for x in re.split(r"[\s,]+", vb.strip())]
        assert len(vbx) == 4 and vbx[2] > 0 and vbx[3] > 0
    except (ValueError, AssertionError):
        raise SvgError(f"viewBox {vb!r} must be four numbers: min-x min-y width height (width and height > 0).") from None
    counts: dict[str, int] = {}
    texts: list[str] = []
    visible = 0
    groups = 0
    parents = {c: p for p in root.iter() for c in p}
    for el in root.iter():
        name = _local(el.tag) if isinstance(el.tag, str) else ""
        if name == "g":
            groups += 1
        if name not in SHAPES:
            continue
        counts[name] = counts.get(name, 0) + 1
        for a in ("x", "y", "cx", "cy", "r", "rx", "ry", "width", "height", "x1", "y1", "x2", "y2", "stroke-width"):
            v = el.get(a)
            if v is not None and name != "text" and not _num_ok(v):
                raise SvgError(f"<{name}> has {a}={v!r}, which is not a number.")
        if name == "path":
            err = _path_ok(el.get("d") or "")
            if err:
                raise SvgError(f"A <path> has invalid d data ({err}).")
        if name in ("polyline", "polygon"):
            pts = re.split(r"[\s,]+", (el.get("points") or "").strip())
            if len(pts) < 4 or any(not _num_ok(x) for x in pts if x):
                raise SvgError(f"<{name}> needs points as pairs of numbers.")
        if name == "text":
            t = "".join(el.itertext()).strip()
            if t:
                texts.append(t)
        fill = (el.get("fill") or _inherited(parents, el, "fill") or "black").strip().lower()
        stroke = (el.get("stroke") or _inherited(parents, el, "stroke") or "none").strip().lower()
        if fill not in ("none", "transparent") or stroke not in ("none", "transparent"):
            visible += 1
    if not counts:
        raise SvgError("The drawing contains no shapes or text.")
    if not visible:
        raise SvgError("Every shape has fill=\"none\" and no stroke, so nothing is visible.")
    return {"viewBox": vbx, "shapes": counts, "elements": sum(counts.values()), "groups": groups, "texts": texts}


def _inherited(parents: dict, el: ET.Element, attr: str) -> str | None:
    p = parents.get(el)
    while p is not None:
        if p.get(attr):
            return p.get(attr)
        p = parents.get(p)
    return None


def to_text(root: ET.Element, size_mm: tuple[float, float] | None = None, title: str | None = None) -> str:
    root.set("version", "1.1")
    if size_mm:
        root.set("width", f"{size_mm[0]:g}mm")
        root.set("height", f"{size_mm[1]:g}mm")
    if title and not any(_local(c.tag) == "title" for c in root if isinstance(c.tag, str)):
        t = ET.Element(f"{{{NS}}}title")
        t.text = title
        root.insert(0, t)
    ET.indent(root, space="  ")
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n"


def clean_text(text: str, size_mm=None, title=None) -> tuple[str, dict, list[str]]:
    root = parse(text)
    notes = sanitise(root)
    info = check(root)
    return to_text(root, size_mm, title), info, notes
