"""Numbers in a URDF that are not numbers.

A URDF attribute such as ``<limit upper="0。611"/>`` (an ideographic full stop where ``.`` belongs) makes a
URDF loader reject the file or read a different number. The check modules read numbers with ``float()`` and would raise; this scan
runs first and names each bad value with its line, element, attribute and the characters that are not
part of a number, so the report says what to fix instead of "checks crashed".
"""
from __future__ import annotations

import unicodedata
import xml.parsers.expat
from dataclasses import asdict, dataclass

# URDF attributes that hold one number or a space-separated list of numbers.
NUMERIC: dict[str, tuple[str, ...]] = {
    "limit": ("lower", "upper", "effort", "velocity"),
    "origin": ("xyz", "rpy"),
    "mass": ("value",),
    "inertia": ("ixx", "ixy", "ixz", "iyy", "iyz", "izz"),
    "axis": ("xyz",),
    "mesh": ("scale",),
    "box": ("size",),
    "cylinder": ("radius", "length"),
    "capsule": ("radius", "length"),
    "sphere": ("radius",),
    "dynamics": ("damping", "friction"),
    "safety_controller": ("soft_lower_limit", "soft_upper_limit", "k_position", "k_velocity"),
    "mimic": ("multiplier", "offset"),
    "calibration": ("rising", "falling"),
}

# Attributes that hold a list of numbers; every other attribute in NUMERIC holds exactly one number.
VECTORS: dict[str, tuple[str, ...]] = {"origin": ("xyz", "rpy"), "axis": ("xyz",), "mesh": ("scale",), "box": ("size",)}

_NUMBER_CHARS = set("0123456789+-.eE")
# Punctuation typed on a CJK or full-width keyboard where ASCII belongs.
_LOOKALIKES = str.maketrans({"。": ".", "．": ".", "，": " ", "、": " ", "－": "-", "＋": "+", "　": " "})
_SHOWN = 5


@dataclass
class BadNumber:
    line: int
    element: str
    attribute: str
    value: str
    joint: str
    link: str
    characters: list[str]
    suggestion: str | None


def _readable(token: str) -> bool:
    try:
        float(token)
    except ValueError:
        return False
    return True


def _tokens(value: str) -> list[str]:
    # The check modules split on spaces and commas; a value they read is not flagged here.
    return value.replace(",", " ").split()


def _single_readable(value: str) -> bool:
    # One number: float() must read the whole value. "1,5" and "" (or only spaces) are not numbers,
    # and the check modules raise on them.
    return bool(value.strip()) and _readable(value)


def _characters(value: str, single: bool = False) -> list[str]:
    out: list[str] = []
    for char in dict.fromkeys(value):
        if char in _NUMBER_CHARS or char.isspace() or (char == "," and not single):
            continue
        if char.isascii():
            out.append(repr(char))
        else:
            out.append(f"U+{ord(char):04X} {unicodedata.name(char, 'UNNAMED CHARACTER')}")
    return out


def _suggestion(value: str, single: bool = False) -> str | None:
    if single:
        # A decimal comma ("1,5") in a value that holds one number.
        candidate = unicodedata.normalize("NFKC", value.translate(_LOOKALIKES)).strip()
        if candidate.count(",") == 1:
            candidate = candidate.replace(",", ".")
        return candidate if candidate and candidate.isascii() and _readable(candidate) and "," not in candidate else None
    fixed = " ".join(unicodedata.normalize("NFKC", value.translate(_LOOKALIKES)).replace(",", " ").split())
    tokens = fixed.split()
    if not tokens or not all(_readable(token) and token.isascii() for token in tokens):
        return None
    return fixed


def scan(text: str) -> list[BadNumber]:
    """Every numeric URDF attribute in ``text`` that ``float()`` cannot read, in file order. A file
    that is not well-formed XML gives no findings: the parse row reports that instead."""
    found: list[BadNumber] = []
    parser = xml.parsers.expat.ParserCreate()
    stack: list[tuple[str, str]] = []

    def start(tag: str, attrs: dict[str, str]) -> None:
        stack.append((tag, attrs.get("name", "")))
        for attribute in NUMERIC.get(tag, ()):
            value = attrs.get(attribute)
            if value is None:
                continue
            single = attribute not in VECTORS.get(tag, ())
            if (_single_readable(value) if single else all(_readable(token) for token in _tokens(value))):
                continue
            joint = next((name for kind, name in reversed(stack) if kind == "joint"), "")
            link = next((name for kind, name in reversed(stack) if kind == "link"), "")
            found.append(BadNumber(parser.CurrentLineNumber, tag, attribute, value, joint, link,
                                   _characters(value, single), _suggestion(value, single)))

    parser.StartElementHandler = start
    parser.EndElementHandler = lambda _tag: stack.pop() if stack else None
    try:
        parser.Parse(text, True)
    except xml.parsers.expat.ExpatError:
        return []
    return found


def explanation(found: list[BadNumber]) -> str:
    parts = []
    for bad in found[:_SHOWN]:
        if not bad.value.strip():
            parts.append(f'line {bad.line}: <{bad.element} {bad.attribute}="{bad.value}"> is empty')
            continue
        what = ", ".join(bad.characters) or "no digits"
        hint = f"; probably {bad.suggestion}" if bad.suggestion else ""
        parts.append(f'line {bad.line}: <{bad.element} {bad.attribute}="{bad.value}"> is not a number ({what}{hint})')
    more = f"; and {len(found) - _SHOWN} more" if len(found) > _SHOWN else ""
    return (
        f"{len(found)} value{'s' if len(found) != 1 else ''} in this URDF cannot be read as a number; a URDF loader "
        f"will reject the file or read a different value: " + "; ".join(parts) + more + ". Fix the value and check again."
    )


def parse_row(found: list[BadNumber]) -> dict:
    first = found[0]
    if first.joint:
        where = {"kind": "joint", "name": first.joint, "line": first.line}
    elif first.link:
        where = {"kind": "link", "name": first.link, "line": first.line}
    else:
        where = {"kind": "file", "name": "", "line": first.line}
    return {
        "id": "parse",
        "status": "fail",
        "measured": {"error": "non-numeric value", "bad_numbers": [asdict(bad) for bad in found]},
        "threshold": {"rule": "file parses"},
        "explanation": explanation(found),
        "locations": [where],
    }
