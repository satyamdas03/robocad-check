"""``xml_strict``: a URDF or MJCF that a lenient XML reader loads but a strict one rejects.

MuJoCo reads XML with TinyXML2. TinyXML2 ends a comment at the first ``-->`` and does not object to
``--`` inside one. XML 1.0 forbids ``--`` inside a comment, so strict parsers (expat, which Python and
this checker use; lxml; xmllint; ROS Python tooling) refuse the whole file. The usual cause is a
comment nested in a comment::

    <!-- old <!-- inner --> tail -->

TinyXML2 reads the comment `` old <!-- inner `` and then `` tail -->`` as text, so anything between the
inner ``-->`` and the outer one (an element, an ``<include>``) is live in the model MuJoCo builds.

The lenient reading here does the same, and keeps every byte offset (line numbers do not move):

* the dashes inside each comment body become spaces;
* text that such a comment leaves outside the root element (a tail ending in ``-->``) becomes spaces.

Nothing else is repaired. A file with any other strict error is read exactly as before, and a file
whose repaired text still fails a strict parse is not repaired at all.

While a check runs, ``lenient_reading()`` hands the repaired text to every reader that opens a
``.urdf`` / ``.xml`` / ``.mjcf`` file by path (``ElementTree.parse``, ``Path.read_bytes``,
``Path.read_text``), so the vendored checks see what MuJoCo sees without being edited. It is
re-entrant, restores the originals when the outermost one exits, and is not thread-safe (the CLI runs
one check at a time). Xacro is never repaired: ROS xacro parses strictly, so a nested comment really
does break that build.
"""
from __future__ import annotations

import bisect
import io
import os
import re
import xml.etree.ElementTree as _stdlib_et
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from defusedxml import ElementTree as DET

SUFFIXES = (".urdf", ".xml", ".mjcf")

RULE = {
    "rule": "a model file parses with a strict XML 1.0 parser (no '--' inside a comment, so no comment nested in a comment)",
    "source": "XML 1.0 section 2.5 (Comments); strict parsers: expat, lxml, xmllint",
}


@dataclass
class Problem:
    line: int  # where the strict parser stops, 1-based
    column: int  # 1-based (expat counts from 0; one is added)
    reason: str  # the strict parser's message
    cause: str  # what the lenient reading repaired, in words
    cause_line: int
    cause_column: int


def strict_error(data: bytes) -> tuple[int, int, str] | None:
    """(line, 1-based column, reason) where a strict XML parser stops, or None when it parses.
    A refusal that is not about well-formedness (defusedxml refusing a DTD entity) is None: that is
    not this check's business."""
    try:
        DET.fromstring(data)
    except _stdlib_et.ParseError as exc:
        line, column = getattr(exc, "position", (0, 0))
        reason = str(exc).split(":", 1)[0].strip()
        return int(line), int(column) + 1, reason
    except Exception:
        return None
    return None


_TOKEN = re.compile(rb"<!--|<!\[CDATA\[")
_DECL = re.compile(rb"<[?!][^>]*>")
_ROOT_OPEN = re.compile(rb"<([A-Za-z_:][-A-Za-z0-9_:.]*)")


# A start tag with its attributes, and one attribute glued to the next: ``name="a"pos="0 0 1"``.
_TAG = re.compile(rb"<[A-Za-z_:][-\w:.]*\s+[-\w:.]+\s*=\s*(?:\"[^\"]*\"|'[^']*')(?:\s*[-\w:.]+\s*=\s*(?:\"[^\"]*\"|'[^']*'))+")
_GLUED = re.compile(rb"[-\w:.]+\s*=\s*(?:\"[^\"]*\"|'[^']*')(?=[A-Za-z_:])")
NO_SPACE = "no space between two attributes"


def _position(data: bytes, offset: int) -> tuple[int, int]:
    line = data.count(b"\n", 0, offset) + 1
    start = data.rfind(b"\n", 0, offset) + 1
    return line, len(data[start:offset].decode("utf-8", errors="replace")) + 1


def _inside(offset: int, spans: list[tuple[int, int]]) -> bool:
    return any(start <= offset < end for start, end in spans)


def lenient(data: bytes) -> tuple[bytes, Problem] | None:
    """The text as TinyXML2 reads it, and what was wrong, when a strict parse fails only because of a
    comment problem or two attributes with no space between them. None when the file parses strictly, or when the repair does not make it parse."""
    error = strict_error(data)
    if error is None:
        return None
    out = bytearray(data)
    comments: list[tuple[int, int]] = []
    skipped: list[tuple[int, int]] = []  # CDATA sections
    causes: list[tuple[int, str]] = []
    nested = False
    index = 0
    while True:
        token = _TOKEN.search(data, index)
        if token is None:
            break
        if token.group() != b"<!--":  # a CDATA section: skip it whole, nothing in it is a comment
            end = data.find(b"]]>", token.end())
            if end < 0:
                return None
            index = end + 3
            skipped.append((token.start(), index))
            continue
        start, body = token.start(), token.end()
        end = data.find(b"-->", body)
        if end < 0:
            return None
        text = data[body:end]
        bad = text.find(b"--")
        if bad < 0 and text.endswith(b"-"):
            bad = len(text) - 1
        if bad >= 0:
            inner = b"<!--" in text
            nested = nested or inner
            causes.append((body + bad, "a comment nested in a comment ('--' inside a comment)" if inner else "'--' inside a comment"))
            for k in range(body, end):
                if out[k] == 0x2D:
                    out[k] = 0x20
        comments.append((start, end + 3))
        index = end + 3

    if nested:
        # A nested comment's tail (`` tail -->``) is text; outside the root element that is not XML.
        protected = list(comments) + [(m.start(), m.end()) for m in _DECL.finditer(data) if not _inside(m.start(), comments)]
        root = next((m for m in _ROOT_OPEN.finditer(data) if not _inside(m.start(), protected)), None)
        if root is not None:
            close = None
            for m in re.finditer(rb"</" + re.escape(root.group(1)) + rb"\s*>", data):
                if not _inside(m.start(), protected):
                    close = m.end()
            regions = [(0, root.start())] + ([(close, len(data))] if close is not None else [])
            for begin, finish in regions:
                for run in re.finditer(rb"[^<>]+-->", data[begin:finish]):
                    at = begin + run.start()
                    if _inside(at, protected) or not run.group().strip():
                        continue
                    causes.append((at, "text a nested comment left outside the root element"))
                    for k in range(at, begin + run.end()):
                        if out[k] not in b" \t\r\n":
                            out[k] = 0x20

    spans = sorted(comments + skipped)
    starts = [span[0] for span in spans]
    glued = []
    for tag in _TAG.finditer(out):
        near = bisect.bisect_right(starts, tag.start()) - 1
        if near < 0 or tag.start() >= spans[near][1]:
            glued += [tag.start() + pair.end() for pair in _GLUED.finditer(tag.group())]
    causes += [(at, NO_SPACE) for at in glued]

    if not causes:
        return None
    parts = [bytes(out[begin:end]) for begin, end in zip([0, *glued], [*glued, len(out)])]
    repaired = b" ".join(parts)
    if strict_error(repaired) is not None:
        return None
    first_at, first_cause = min(causes)
    cause_line, cause_column = _position(data, first_at)
    line, column, reason = error
    return repaired, Problem(line, column, reason, first_cause, cause_line, cause_column)


# ------------------------------------------------------------------------------------------------
# Reading model files leniently while a check runs

_ORIGINAL = {
    "read_bytes": Path.read_bytes,
    "read_text": Path.read_text,
    "et_parse": _stdlib_et.ElementTree.parse,
}
_depth = 0
_cache: dict[str, tuple[bytes, Problem] | None] = {}


def _key(path) -> str:
    return os.path.normcase(os.path.abspath(os.fspath(path)))


def _repaired(path) -> tuple[bytes, Problem] | None:
    """The lenient reading of a model file, cached for the outermost ``lenient_reading``."""
    try:
        if Path(path).suffix.lower() not in SUFFIXES:
            return None
        key = _key(path)
    except TypeError:
        return None
    if key not in _cache:
        try:
            data = _ORIGINAL["read_bytes"](Path(path))
        except OSError:
            return None  # the caller's own read reports it
        _cache[key] = lenient(data)
    return _cache[key]


def _read_bytes(self):
    found = _repaired(self)
    return found[0] if found else _ORIGINAL["read_bytes"](self)


def _read_text(self, encoding=None, errors=None, newline=None):
    found = _repaired(self)
    if not found:
        # ``newline`` exists on Path.read_text only from Python 3.13: pass it on only when given.
        extra = {} if newline is None else {"newline": newline}
        return _ORIGINAL["read_text"](self, encoding=encoding, errors=errors, **extra)
    with io.TextIOWrapper(io.BytesIO(found[0]), encoding=io.text_encoding(encoding), errors=errors, newline=newline) as stream:
        return stream.read()


def _et_parse(self, source, parser=None):
    if isinstance(source, (str, os.PathLike)):
        found = _repaired(source)
        if found:
            source = io.BytesIO(found[0])
    return _ORIGINAL["et_parse"](self, source, parser)


@contextmanager
def lenient_reading():
    """Hand the lenient reading of model files to every reader that opens one by path (see module doc)."""
    global _depth
    if _depth == 0:
        _cache.clear()
        Path.read_bytes = _read_bytes
        Path.read_text = _read_text
        _stdlib_et.ElementTree.parse = _et_parse
    _depth += 1
    try:
        yield
    finally:
        _depth -= 1
        if _depth == 0:
            Path.read_bytes = _ORIGINAL["read_bytes"]
            Path.read_text = _ORIGINAL["read_text"]
            _stdlib_et.ElementTree.parse = _ORIGINAL["et_parse"]
            _cache.clear()


def problem(path: Path) -> Problem | None:
    """Why ``path`` needs the lenient reading, or None. Reads the file (cached inside a check)."""
    found = _repaired(path) if _depth else _lenient_file(path)
    return found[1] if found else None


def _lenient_file(path: Path) -> tuple[bytes, Problem] | None:
    if path.suffix.lower() not in SUFFIXES:
        return None
    try:
        return lenient(_ORIGINAL["read_bytes"](path))
    except OSError:
        return None


def row(files: list[tuple[str, Problem, bool]], *, loader: str) -> dict | None:
    """The ``xml_strict`` row for the model file and the files it pulls in, or None when all parse.
    ``files``: (path as shown, problem, True for the model file itself)."""
    if not files:
        return None
    entries = [
        {"file": shown, "line": p.line, "column": p.column, "reason": p.reason,
         "cause": p.cause, "cause_line": p.cause_line, "cause_column": p.cause_column, "main": main}
        for shown, p, main in files
    ]
    first = entries[0]
    where = f"{first['file']} line {first['line']}, column {first['column']}"
    advice = ("Put a space between the two attributes." if first["cause"] == NO_SPACE
              else "Remove the '--' inside the comment (do not nest comments).")
    more = f" (and {len(entries) - 1} more file(s))" if len(entries) > 1 else ""
    return {
        "id": "xml_strict",
        "status": "warn",
        "measured": {"files": entries},
        "threshold": dict(RULE),
        "explanation": (
            f"A strict XML parser rejects this model: {first['reason']} at {where}{more}, from {first['cause']}. "
            f"{loader} loads it, and these checks read it the same way, but lxml, xmllint and ROS Python tooling "
            f"will not. {advice}"
        ),
    }
