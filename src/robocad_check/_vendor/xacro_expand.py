"""xacro to URDF in Python, the same expansion the website does in the browser.

A line-for-line port of ``RoboCAD-web/src/model/xacro.ts`` and what it runs: xacro-parser 0.3.11
(gkjohnson, MIT; vendored with RoboCAD changes in ``src/model/xacro-parser/``: ``XacroParser.js``,
``utils.js``, ``ExpressionParser.js``), expr-eval-fork 3.0.3 (``dist/index.mjs``, the build the site
bundles), and the site's own ``src/model/xacro_python.ts`` (Python-style expressions) and
``src/model/yaml_subset.ts`` (xacro.load_yaml). The same subset, the same quirks and the same
refusal text, so the CLI, the Python checks and the site agree on what a xacro file says. No ROS,
no ``xacro`` package, no Python ``eval``, no YAML library: expressions go through the ported
expr-eval parser or the small grammar below, YAML through the small reader below.

What it reads: properties (local, ``parent`` and ``global`` scope), macros with value, ``*block``
and ``**block`` parameters, ``insert_block``, ``if`` / ``unless``, ``include`` (relative, or under
``$(find pkg)``), ``arg`` defaults and ``$(arg)``. What it refuses, with a named reason, as the
browser does: ``$(find)`` of a package not in the tree, ``$(env)``, ``$(optenv)``, ``$(eval)``,
any other ``$(...)``, an ``$(arg)`` with no default, an include outside the tree or missing,
``xacro:element`` / ``xacro:attribute``, include namespaces, ROS Jade ``^|`` defaults, an
expression neither engine reads (a Python call other than ``dict()``, ``xacro.load_yaml`` and
``.get()``, list literals, lambdas), a missing dict key or list item, a dict or list written into
the robot as text, YAML outside the subset (anchors, tags, block text, multi-line values, odd
number forms), anything left unexpanded, and a runaway expansion (the browser's clone and
evaluation counts).

Python-style expressions read here as in the browser: ``x if c else y`` (only the chosen branch
is evaluated), ``dict()`` / ``dict(k=v)``, ``xacro.load_yaml(path)`` (path resolved like an include,
inside the drop only; the YAML read once per expansion), ``a.b``, ``a['b']``, ``a[0]``,
``a.get(k, default)``, ``and`` / ``or`` / ``not`` / ``in``.

The "drop" is a folder: every file under it (``.git`` and ``node_modules`` left out) keyed by its
path relative to the folder, as a dropped folder is in the browser. ``$(find pkg)`` writes
``/<package folder relative to the drop>``, exactly as the browser does.

One known difference: an included file that is not well-formed XML. The browser's DOMParser hands
back an error document and its message text is pasted into the robot (a half-expanded file); here
the include is refused instead (``<file> is not well-formed XML.``).

Usage::

    from robocad_check._vendor.xacro_expand import expand, XacroRefused
    urdf_text = expand("robots/panda_arm_hand.urdf.xacro")
"""
from __future__ import annotations

import math
import os
import re
import sys
import time
import xml.parsers.expat
from dataclasses import dataclass, field
from pathlib import Path

__all__ = ["XacroRefused", "Expanded", "expand", "expand_detail", "expand_files", "default_root",
           "is_xacro_text", "find_packages", "xacro_entries", "DiskDrop", "MemoryDrop"]

MAX_CLONES = 300_000
MAX_EVALUATIONS = 300_000
MAX_ATTRIBUTE_CHARS = 20_000  # text holding ${...} or $(...)
MAX_EXPRESSION_CHARS = 4_000  # one ${...} or $(...); the longest seen in robot repositories is about 600
# The browser stops after 8 s. Python runs the same steps several times slower, so the wall-clock
# budget here is longer; the clone and evaluation counts (the same as the browser's) stop a runaway.
BUDGET_S = 60.0
MAX_INCLUDES = 200
MAX_INCLUDE_BYTES = 2 * 1024 * 1024
MAX_YAML_BYTES = 2 * 1024 * 1024
SKIP_DIRS = frozenset({".git", "node_modules"})
# Python only (the browser reads only what was dropped): a folder walk stops here, so a root that
# is a whole disk or home folder is refused instead of read.
MAX_DROP_FILES = 100_000


class XacroRefused(Exception):
    """The xacro was not expanded; ``reason`` is the browser's sentence for it."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass
class Expanded:
    urdf: str
    notes: list[str] = field(default_factory=list)  # defaults used, blocks no check reads
    packages: dict[str, str] = field(default_factory=dict)  # package a $(find) resolved -> folder in the drop
    root: Path | None = None  # the drop folder, for files on disk
    sources: list[str] = field(default_factory=list)  # the drop keys read: the entry, then each include


# ================================================================================================
# JavaScript values, as the libraries see them

class _Undefined:
    __slots__ = ()

    def __repr__(self) -> str:
        return "undefined"

    def __bool__(self) -> bool:
        return False


UNDEFINED = _Undefined()


class _JSError(Exception):
    """An error the JavaScript code would throw, with its message."""

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class _Halt(Exception):
    """xacro.ts's halt(): the reason is already recorded; unwind."""


_JS_SPACE = "\t\n\v\f\r                  　﻿"
_S = "[" + re.escape(_JS_SPACE) + "]"
_NOT_LINE_END = "[^\n\r  ]"


def _trim(text: str) -> str:
    return text.strip(_JS_SPACE)


class _JSFunction:
    def __init__(self, name: str, fn, source: str | None = None, allowed: bool = True):
        self.name = name
        self.fn = fn
        self.source = source or f"function {name}() {{ [native code] }}"
        self.allowed = allowed

    def __call__(self, *args):
        return self.fn(*args)


class _PropSet(dict):
    """A property or macro set (a plain JS object) with its PARENT_SCOPE link."""

    __slots__ = ("parent",)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.parent = None


# Inherited names every plain JS object answers `in` with true.
_PROTO_NAMES = frozenset({
    "constructor", "toString", "toLocaleString", "valueOf", "hasOwnProperty", "isPrototypeOf",
    "propertyIsEnumerable", "__proto__", "__defineGetter__", "__defineSetter__", "__lookupGetter__",
    "__lookupSetter__",
})


def _is_num(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _num_str(x) -> str:
    """Number::toString (ECMAScript): shortest digits, 1e21 and 1e-7 cut-offs."""
    x = float(x)
    if x != x:
        return "NaN"
    if math.isinf(x):
        return "Infinity" if x > 0 else "-Infinity"
    if x == 0:
        return "0"
    sign = "-" if x < 0 else ""
    text = repr(abs(x))
    mantissa, _, exponent = text.partition("e")
    whole, _, frac = mantissa.partition(".")
    digits = whole + frac
    n = len(whole) + (int(exponent) if exponent else 0)
    stripped = digits.lstrip("0")
    n -= len(digits) - len(stripped)
    digits = stripped.rstrip("0") or "0"
    k = len(digits)
    if k <= n <= 21:
        out = digits + "0" * (n - k)
    elif 0 < n <= 21:
        out = digits[:n] + "." + digits[n:]
    elif -6 < n <= 0:
        out = "0." + "0" * (-n) + digits
    else:
        e = n - 1
        mark = "+" if e >= 0 else "-"
        out = (digits if k == 1 else digits[0] + "." + digits[1:]) + "e" + mark + str(abs(e))
    return sign + out


def _js_str(value) -> str:
    """String(value)."""
    if isinstance(value, str):
        return value
    if value is None:
        return "null"
    if value is UNDEFINED:
        return "undefined"
    if isinstance(value, bool):
        return "true" if value else "false"
    if _is_num(value):
        return _num_str(value)
    if isinstance(value, list):
        return ",".join("" if item is None or item is UNDEFINED else _js_str(item) for item in value)
    if isinstance(value, _Node):
        return value.object_name
    if isinstance(value, _JSFunction):
        return value.source
    return "[object Object]"


_DECIMAL = re.compile(r"[+-]?(?:(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)")


def _string_to_number(text: str) -> float:
    t = _trim(text)
    if t == "":
        return 0.0
    if t in ("Infinity", "+Infinity"):
        return math.inf
    if t == "-Infinity":
        return -math.inf
    for prefix, base, digits in (("0x", 16, "0-9a-fA-F"), ("0o", 8, "0-7"), ("0b", 2, "01")):
        if t[:2].lower() == prefix and re.fullmatch(f"[{digits}]+", t[2:]):
            return float(int(t[2:], base))
    if _DECIMAL.fullmatch(t):
        return float(t)
    return math.nan


def _to_number(value) -> float:
    """Number(value)."""
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if _is_num(value):
        return float(value)
    if value is None:
        return 0.0
    if value is UNDEFINED:
        return math.nan
    if isinstance(value, str):
        return _string_to_number(value)
    if isinstance(value, list):
        return _string_to_number(_js_str(value))
    return math.nan


_PARSE_FLOAT = re.compile(r"[+-]?(?:Infinity|(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)")


def _parse_float(value) -> float:
    """parseFloat(value)."""
    text = _js_str(value).lstrip(_JS_SPACE)
    match = _PARSE_FLOAT.match(text)
    if not match:
        return math.nan
    found = match.group(0)
    if found.endswith("Infinity"):
        return -math.inf if found.startswith("-") else math.inf
    return float(found)


def _is_number(value) -> bool:
    """xacro-parser utils.isNumber."""
    return not math.isnan(_to_number(value)) and not math.isnan(_parse_float(value))


def _truthy(value) -> bool:
    if value is None or value is UNDEFINED:
        return False
    if isinstance(value, bool):
        return value
    if _is_num(value):
        return not (value == 0 or value != value)
    if isinstance(value, str):
        return value != ""
    return True


def _is_object(value) -> bool:
    """typeof value === 'object' (null included)."""
    return value is None or isinstance(value, (list, dict, _Node))


def _strict_equal(a, b) -> bool:
    if _is_num(a) and _is_num(b):
        return float(a) == float(b)
    if _is_num(a) or _is_num(b):
        return False
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, str) or isinstance(b, str):
        return isinstance(a, str) and isinstance(b, str) and a == b
    return a is b


def _primitive(value):
    return _js_str(value) if isinstance(value, (list, dict, _Node, _JSFunction)) else value


def _compare(a, b, op) -> bool:
    a, b = _primitive(a), _primitive(b)
    if isinstance(a, str) and isinstance(b, str):
        return op(a.encode("utf-16-be"), b.encode("utf-16-be"))
    x, y = _to_number(a), _to_number(b)
    if x != x or y != y:
        return False
    return op(x, y)


def _js_add(a, b):
    a, b = _primitive(a), _primitive(b)
    if isinstance(a, str) or isinstance(b, str):
        return _js_str(a) + _js_str(b)
    return _to_number(a) + _to_number(b)


def _js_div(a, b) -> float:
    x, y = _to_number(a), _to_number(b)
    if y == 0:
        if x != x or x == 0:
            return math.nan
        return math.copysign(math.inf, math.copysign(1.0, x) * math.copysign(1.0, y))
    return x / y


def _js_mod(a, b) -> float:
    x, y = _to_number(a), _to_number(b)
    if x != x or y != y or math.isinf(x) or y == 0:
        return math.nan
    if math.isinf(y) or x == 0:
        return x
    return math.fmod(x, y)


def _js_pow(a, b) -> float:
    x, y = _to_number(a), _to_number(b)
    if y != y:
        return math.nan
    if y == 0:
        return 1.0
    if x != x:
        return math.nan
    if abs(x) == 1 and math.isinf(y):
        return math.nan
    odd = float(y).is_integer() and abs(y) < 2**53 and int(y) % 2 == 1
    if x == 0 and y < 0:
        return -math.inf if (odd and math.copysign(1.0, x) < 0) else math.inf
    try:
        return math.pow(x, y)
    except OverflowError:
        return -math.inf if (x < 0 and odd) else math.inf
    except ValueError:
        return math.nan


def _math1(fn):
    def call(*args):
        x = _to_number(args[0]) if args else math.nan
        try:
            return fn(x)
        except (ValueError, OverflowError):
            return math.nan
    return call


def _js_log(*args) -> float:
    x = _to_number(args[0]) if args else math.nan
    if x != x or x < 0:
        return math.nan
    if x == 0:
        return -math.inf
    if math.isinf(x):
        return math.inf
    return math.log(x)


def _js_atan2(*args) -> float:
    y = _to_number(args[0]) if len(args) > 0 else math.nan
    x = _to_number(args[1]) if len(args) > 1 else math.nan
    return math.atan2(y, x)


def _js_pow_fn(*args) -> float:
    return _js_pow(args[0] if len(args) > 0 else UNDEFINED, args[1] if len(args) > 1 else UNDEFINED)


def _get(obj, key):
    """obj[key], with V8's TypeError for null and undefined."""
    name = _js_str(key)
    if obj is None or obj is UNDEFINED:
        raise _JSError(f"Cannot read properties of {_js_str(obj)} (reading '{name}')")
    if isinstance(obj, dict):
        return obj.get(name, UNDEFINED)
    if isinstance(obj, (str, list)):
        if name == "length":
            return float(len(obj))
        if re.fullmatch(r"0|[1-9]\d*", name) and int(name) < len(obj):
            return obj[int(name)]
        return UNDEFINED
    return UNDEFINED


def _read_property(obj=UNDEFINED, *args):
    current = obj
    for key in args:
        current = _get(current, key)
    return current


def _to_int32(value) -> int:
    x = _to_number(value)
    if x != x or math.isinf(x):
        return 0
    n = int(x) % 2**32
    return n - 2**32 if n >= 2**31 else n


def _same_value_zero(a, b) -> bool:
    if _is_num(a) and _is_num(b) and a != a and b != b:
        return True
    return _strict_equal(a, b)


def _in_operator(a, b):
    if isinstance(b, list):
        return any(_same_value_zero(item, a) for item in b)
    if isinstance(b, str):
        return _js_str(a) in b
    if isinstance(b, dict):
        return _js_str(a) in b
    if isinstance(b, (_Node, _JSFunction)):
        return False
    raise _JSError(f"Cannot use 'in' operator to search for '{_js_str(a)}' in {_js_str(b)}")


# ================================================================================================
# expr-eval-fork 3.0.3 (dist/index.mjs), with xacro-parser's ExpressionParser operators

_TEOF, _TOP, _TNUMBER, _TSTRING, _TPAREN, _TBRACKET, _TCOMMA, _TNAME, _TSEMICOLON = (
    "TEOF", "TOP", "TNUMBER", "TSTRING", "TPAREN", "TBRACKET", "TCOMMA", "TNAME", "TSEMICOLON")
_INUMBER, _IOP1, _IOP2, _IOP3, _IVAR, _IVARNAME, _IFUNCALL, _IFUNDEF, _IEXPR, _IMEMBER, _IENDSTATEMENT, _IARRAY = (
    "INUMBER", "IOP1", "IOP2", "IOP3", "IVAR", "IVARNAME", "IFUNCALL", "IFUNDEF", "IEXPR", "IMEMBER", "IENDSTATEMENT", "IARRAY")


class _Token:
    __slots__ = ("type", "value", "index")

    def __init__(self, type_, value, index):
        self.type, self.value, self.index = type_, value, index

    def __str__(self) -> str:
        return f"{self.type}: {_js_str(self.value)}"


class _Instr:
    __slots__ = ("type", "value")

    def __init__(self, type_, value=None):
        self.type = type_
        self.value = value if value is not None else 0


# URDF elements are never macro calls without the xacro: prefix. ROS 1 xacro still calls an unprefixed macro,
# but a plain <link> beside a macro named "link" is the URDF link (HEBI hebi_description kits, 14 Dec 2026:
# every kit failed "undefined variable: null" when <link name="base_link"/> ran the link macro).
URDF_ELEMENTS = frozenset({
    "robot", "link", "joint", "inertial", "origin", "mass", "inertia", "visual", "collision", "geometry",
    "box", "cylinder", "sphere", "capsule", "mesh", "material", "color", "texture", "parent", "child",
    "axis", "calibration", "dynamics", "limit", "mimic", "safety_controller", "transmission", "actuator",
    "hardwareInterface", "mechanicalReduction", "gazebo", "plugin", "sensor", "ros2_control", "hardware",
    "param", "state_interface", "command_interface",
})


class _ExprEval:
    """An IEXPREVAL value: a sub-expression evaluated when needed."""

    __slots__ = ("tokens",)

    def __init__(self, tokens):
        self.tokens = tokens


def _neg(a):
    return -_to_number(a)


def _not(a):
    return not _truthy(a)


_UNARY = {"-": _neg, "+": _to_number, "!": _not, "not": _not}


def _xacro_plus(a, b):
    if _is_number(a):
        a = _to_number(a)
    if _is_number(b):
        b = _to_number(b)
    return _js_add(a, b)


def _set_var(name, value, variables):
    if variables is not None:
        variables[_js_str(name)] = value
    return value


_BINARY = {
    "+": _xacro_plus,
    "-": lambda a, b: _to_number(a) - _to_number(b),
    "*": lambda a, b: _to_number(a) * _to_number(b),
    "/": _js_div,
    "%": _js_mod,
    "^": _js_pow,
    "||": lambda a, b: _truthy(a) or _truthy(b),
    "==": _strict_equal,
    "!=": lambda a, b: not _strict_equal(a, b),
    ">": lambda a, b: _compare(a, b, lambda x, y: x > y),
    "<": lambda a, b: _compare(a, b, lambda x, y: x < y),
    ">=": lambda a, b: _compare(a, b, lambda x, y: x >= y),
    "<=": lambda a, b: _compare(a, b, lambda x, y: x <= y),
    "and": lambda a, b: _truthy(a) and _truthy(b),
    "or": lambda a, b: _truthy(a) or _truthy(b),
    "in": _in_operator,
    "=": _set_var,
    "[": lambda array, index: _get(array, float(_to_int32(index))),
}
_TERNARY = {"?": lambda c, a, b: a if _truthy(c) else b}
_CONSTS = {"E": math.e, "PI": math.pi, "true": True, "false": False, "pi": math.pi, "tau": 2 * math.pi, "e": math.e}


def _make_functions() -> dict:
    return {
        "sin": _JSFunction("sin", _math1(math.sin)),
        "cos": _JSFunction("cos", _math1(math.cos)),
        "tan": _JSFunction("tan", _math1(math.tan)),
        "asin": _JSFunction("asin", _math1(math.asin)),
        "acos": _JSFunction("acos", _math1(math.acos)),
        "atan": _JSFunction("atan", _math1(math.atan)),
        "log": _JSFunction("log", _js_log),
        "atan2": _JSFunction("atan2", _js_atan2),
        "pow": _JSFunction("pow", _js_pow_fn),
        "radians": _JSFunction("radians", lambda d=UNDEFINED, *_: _to_number(d) * (math.pi / 180), "(degrees) => { return degrees * (Math.PI / 180); }"),
        "degrees": _JSFunction("degrees", lambda r=UNDEFINED, *_: _to_number(r) * (180 / math.pi), "(radians) => { return radians * (180 / Math.PI); }"),
        "__read_property__": _JSFunction("__read_property__", _read_property, "(obj, ...args) => {}"),
    }


class _TokenStream:
    def __init__(self, expression: str):
        self.pos = 0
        self.current: _Token | None = None
        self.expression = expression
        self.saved_position = 0
        self.saved_current = None

    def new_token(self, type_, value, pos=None):
        return _Token(type_, value, self.pos if pos is None else pos)

    def save(self):
        self.saved_position, self.saved_current = self.pos, self.current

    def restore(self):
        self.pos, self.current = self.saved_position, self.saved_current

    def char(self, i: int) -> str:
        return self.expression[i] if 0 <= i < len(self.expression) else ""

    def next(self) -> _Token:
        while True:
            if self.pos >= len(self.expression):
                return self.new_token(_TEOF, "EOF")
            if self.is_whitespace() or self.is_comment():
                continue
            if (self.is_radix_integer() or self.is_number() or self.is_operator() or self.is_string()
                    or self.is_paren() or self.is_bracket() or self.is_comma() or self.is_semicolon()
                    or self.is_named_op() or self.is_const() or self.is_name()):
                return self.current
            self.parse_error(f'Unknown character "{self.char(self.pos)}"')

    def is_string(self) -> bool:
        start = self.pos
        quote = self.char(start)
        if quote in ("'", '"'):
            index = self.expression.find(quote, start + 1)
            while index >= 0 and self.pos < len(self.expression):
                self.pos = index + 1
                if self.char(index - 1) != "\\":
                    raw = self.expression[start + 1:index]
                    self.current = self.new_token(_TSTRING, self.unescape(raw), start)
                    return True
                index = self.expression.find(quote, index + 1)
        return False

    def is_paren(self) -> bool:
        c = self.char(self.pos)
        if c in ("(", ")"):
            self.current = self.new_token(_TPAREN, c)
            self.pos += 1
            return True
        return False

    def is_bracket(self) -> bool:
        c = self.char(self.pos)
        if c in ("[", "]"):
            self.current = self.new_token(_TBRACKET, c)
            self.pos += 1
            return True
        return False

    def is_comma(self) -> bool:
        if self.char(self.pos) == ",":
            self.current = self.new_token(_TCOMMA, ",")
            self.pos += 1
            return True
        return False

    def is_semicolon(self) -> bool:
        if self.char(self.pos) == ";":
            self.current = self.new_token(_TSEMICOLON, ";")
            self.pos += 1
            return True
        return False

    def _word_end(self, allow_dot: bool) -> int:
        i = self.pos
        while i < len(self.expression):
            c = self.expression[i]
            if c.upper() == c.lower():
                if i == self.pos or (c != "_" and not (allow_dot and c == ".") and not ("0" <= c <= "9")):
                    break
            i += 1
        return i

    def is_const(self) -> bool:
        end = self._word_end(True)
        if end > self.pos:
            word = self.expression[self.pos:end]
            if word in _CONSTS:
                self.current = self.new_token(_TNUMBER, _CONSTS[word])
                self.pos += len(word)
                return True
        return False

    def is_named_op(self) -> bool:
        end = self._word_end(False)
        if end > self.pos:
            word = self.expression[self.pos:end]
            if word in _BINARY or word in _UNARY or word in _TERNARY:
                self.current = self.new_token(_TOP, word)
                self.pos += len(word)
                return True
        return False

    def is_name(self) -> bool:
        start = self.pos
        i = start
        has_letter = False
        while i < len(self.expression):
            c = self.expression[i]
            if c.upper() == c.lower():
                if i == self.pos and c in ("$", "_"):
                    if c == "_":
                        has_letter = True
                    i += 1
                    continue
                if i == self.pos or not has_letter or (c != "_" and not ("0" <= c <= "9")):
                    break
            else:
                has_letter = True
            i += 1
        if has_letter:
            word = self.expression[start:i]
            self.current = self.new_token(_TNAME, word)
            self.pos += len(word)
            return True
        return False

    def is_whitespace(self) -> bool:
        found = False
        c = self.char(self.pos)
        while c in (" ", "\t", "\n", "\r") and c != "":
            found = True
            self.pos += 1
            if self.pos >= len(self.expression):
                break
            c = self.char(self.pos)
        return found

    def unescape(self, v: str) -> str:
        index = v.find("\\")
        if index < 0:
            return v
        buffer = v[:index]
        while index >= 0:
            index += 1
            c = v[index] if index < len(v) else ""
            simple = {"'": "'", '"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
            if c in simple and c != "":
                buffer += simple[c]
            elif c == "u":
                code = v[index + 1:index + 5]
                if not re.fullmatch(r"[0-9a-fA-F]{4}", code):
                    self.parse_error("Illegal escape sequence: \\u" + code)
                buffer += chr(int(code, 16))
                index += 4
            else:
                self.parse_error('Illegal escape sequence: "\\' + c + '"')
            index += 1
            backslash = v.find("\\", index)
            buffer += v[index:len(v) if backslash < 0 else backslash]
            index = backslash
        return buffer

    def is_comment(self) -> bool:
        if self.char(self.pos) == "/" and self.char(self.pos + 1) == "*":
            self.pos = self.expression.find("*/", self.pos) + 2
            if self.pos == 1:
                self.pos = len(self.expression)
            return True
        return False

    def is_radix_integer(self) -> bool:
        pos = self.pos
        if pos >= len(self.expression) - 2 or self.char(pos) != "0":
            return False
        pos += 1
        if self.char(pos) == "x":
            radix, valid_digit = 16, re.compile(r"[0-9a-f]", re.I)
            pos += 1
        elif self.char(pos) == "b":
            radix, valid_digit = 2, re.compile(r"[01]")
            pos += 1
        else:
            return False
        valid = False
        start = pos
        while pos < len(self.expression):
            if valid_digit.fullmatch(self.expression[pos]):
                pos += 1
                valid = True
            else:
                break
        if valid:
            self.current = self.new_token(_TNUMBER, float(int(self.expression[start:pos], radix)))
            self.pos = pos
        return valid

    def is_number(self) -> bool:
        valid = False
        pos = self.pos
        start = pos
        reset = pos
        found_dot = False
        found_digits = False
        c = ""
        while pos < len(self.expression):
            c = self.expression[pos]
            if ("0" <= c <= "9") or (not found_dot and c == "."):
                if c == ".":
                    found_dot = True
                else:
                    found_digits = True
                pos += 1
                valid = found_digits
            else:
                break
        if valid:
            reset = pos
        if c in ("e", "E"):
            pos += 1
            accept_sign = True
            valid_exponent = False
            while pos < len(self.expression):
                c = self.expression[pos]
                if accept_sign and c in ("+", "-"):
                    accept_sign = False
                elif "0" <= c <= "9":
                    valid_exponent = True
                    accept_sign = False
                else:
                    break
                pos += 1
            if not valid_exponent:
                pos = reset
        if valid:
            self.current = self.new_token(_TNUMBER, _parse_float(self.expression[start:pos]))
            self.pos = pos
        else:
            self.pos = reset
        return valid

    def is_operator(self) -> bool:
        c = self.char(self.pos)
        nxt = self.char(self.pos + 1)
        if c in ("+", "-", "*", "/", "%", "^", "?", ":", "."):
            self.current = self.new_token(_TOP, c)
        elif c in ("∙", "•"):
            self.current = self.new_token(_TOP, "*")
        elif c in (">", "<"):
            if nxt == "=":
                self.current = self.new_token(_TOP, c + "=")
                self.pos += 1
            else:
                self.current = self.new_token(_TOP, c)
        elif c == "|":
            if nxt == "|":
                self.current = self.new_token(_TOP, "||")
                self.pos += 1
            else:
                return False
        elif c in ("=", "!"):
            if nxt == "=":
                self.current = self.new_token(_TOP, c + "=")
                self.pos += 1
            else:
                self.current = self.new_token(_TOP, c)
        else:
            return False
        self.pos += 1
        return True

    def coordinates(self) -> tuple[int, int]:
        line = 0
        newline = -1
        while True:
            line += 1
            column = self.pos - newline
            newline = self.expression.find("\n", newline + 1)
            if not (newline >= 0 and newline < self.pos):
                break
        return line, column

    def parse_error(self, message: str):
        line, column = self.coordinates()
        raise _JSError(f"parse error [{line}:{column}]: {message}")


class _ParserState:
    def __init__(self, tokens: _TokenStream):
        self.tokens = tokens
        self.current: _Token | None = None
        self.next_token: _Token | None = None
        self.next()
        self.saved_current = None
        self.saved_next = None

    def next(self):
        self.current = self.next_token
        self.next_token = self.tokens.next()
        return self.next_token

    @staticmethod
    def matches(token: _Token, value) -> bool:
        if value is None:
            return True
        if isinstance(value, (list, tuple)):
            return any(_strict_equal(item, token.value) for item in value)
        if callable(value):
            return value(token)
        return _strict_equal(token.value, value)

    def save(self):
        self.saved_current, self.saved_next = self.current, self.next_token
        self.tokens.save()

    def restore(self):
        self.tokens.restore()
        self.current, self.next_token = self.saved_current, self.saved_next

    def accept(self, type_, value=None) -> bool:
        if self.next_token.type == type_ and self.matches(self.next_token, value):
            self.next()
            return True
        return False

    def expect(self, type_, value=None):
        if not self.accept(type_, value):
            line, column = self.tokens.coordinates()
            raise _JSError(f"parse error [{line}:{column}]: Expected {value or type_}")

    @staticmethod
    def _prefix(token: _Token) -> bool:
        return isinstance(token.value, str) and token.value in _UNARY

    def parse_atom(self, instr):
        if self.accept(_TNAME) or self.accept(_TOP, self._prefix):
            instr.append(_Instr(_IVAR, self.current.value))
        elif self.accept(_TNUMBER):
            instr.append(_Instr(_INUMBER, self.current.value))
        elif self.accept(_TSTRING):
            instr.append(_Instr(_INUMBER, self.current.value))
        elif self.accept(_TPAREN, "("):
            self.parse_expression(instr)
            self.expect(_TPAREN, ")")
        elif self.accept(_TBRACKET, "["):
            if self.accept(_TBRACKET, "]"):
                instr.append(_Instr(_IARRAY, 0))
            else:
                instr.append(_Instr(_IARRAY, self.parse_list(instr, _TBRACKET, "]")))
        else:
            raise _JSError(f"unexpected {self.next_token}")

    def parse_expression(self, instr):
        expr_instr: list = []
        if self.parse_until_end_statement(instr, expr_instr):
            return
        self.parse_assignment(expr_instr)
        if self.parse_until_end_statement(instr, expr_instr):
            return
        instr.extend(expr_instr)

    def parse_until_end_statement(self, instr, expr_instr) -> bool:
        if not self.accept(_TSEMICOLON):
            return False
        if self.next_token and self.next_token.type != _TEOF and not (self.next_token.type == _TPAREN and self.next_token.value == ")"):
            expr_instr.append(_Instr(_IENDSTATEMENT))
        if self.next_token.type != _TEOF:
            self.parse_expression(expr_instr)
        instr.append(_Instr(_IEXPR, expr_instr))
        return True

    def parse_list(self, instr, close_type, close) -> int:
        count = 0
        while not self.accept(close_type, close):
            self.parse_expression(instr)
            count += 1
            while self.accept(_TCOMMA):
                self.parse_expression(instr)
                count += 1
        return count

    def parse_assignment(self, instr):
        self.parse_conditional(instr)
        while self.accept(_TOP, "="):
            name = instr.pop()
            value: list = []
            last = len(instr) - 1
            if name.type == _IFUNCALL:
                for i in range(name.value + 1):
                    index = last - i
                    if instr[index].type == _IVAR:
                        instr[index] = _Instr(_IVARNAME, instr[index].value)
                self.parse_assignment(value)
                instr.append(_Instr(_IEXPR, value))
                instr.append(_Instr(_IFUNDEF, name.value))
                continue
            if name.type not in (_IVAR, _IMEMBER):
                raise _JSError("expected variable for assignment")
            self.parse_assignment(value)
            instr.append(_Instr(_IVARNAME, name.value))
            instr.append(_Instr(_IEXPR, value))
            instr.append(_Instr(_IOP2, "="))

    def parse_conditional(self, instr):
        self.parse_or(instr)
        while self.accept(_TOP, "?"):
            yes: list = []
            no: list = []
            self.parse_conditional(yes)
            self.expect(_TOP, ":")
            self.parse_conditional(no)
            instr.extend([_Instr(_IEXPR, yes), _Instr(_IEXPR, no), _Instr(_IOP3, "?")])

    def parse_or(self, instr):
        self.parse_and(instr)
        while self.accept(_TOP, "or"):
            branch: list = []
            self.parse_and(branch)
            instr.extend([_Instr(_IEXPR, branch), _Instr(_IOP2, "or")])

    def parse_and(self, instr):
        self.parse_comparison(instr)
        while self.accept(_TOP, "and"):
            branch: list = []
            self.parse_comparison(branch)
            instr.extend([_Instr(_IEXPR, branch), _Instr(_IOP2, "and")])

    def _binary_level(self, instr, ops, lower):
        lower(instr)
        while self.accept(_TOP, ops):
            op = self.current
            lower(instr)
            instr.append(_Instr(_IOP2, op.value))

    def parse_comparison(self, instr):
        self._binary_level(instr, ["==", "!=", "<", "<=", ">=", ">", "in"], self.parse_add_sub)

    def parse_add_sub(self, instr):
        self._binary_level(instr, ["+", "-", "||"], self.parse_term)

    def parse_term(self, instr):
        self._binary_level(instr, ["*", "/", "%"], self.parse_factor)

    def parse_factor(self, instr):
        self.save()
        if self.accept(_TOP, self._prefix):
            if self.current.value not in ("-", "+"):
                nxt = self.next_token
                if nxt.type == _TPAREN and nxt.value == "(":
                    self.restore()
                    self.parse_exponential(instr)
                    return
                if nxt.type in (_TSEMICOLON, _TCOMMA, _TEOF) or (nxt.type == _TPAREN and nxt.value == ")"):
                    self.restore()
                    self.parse_atom(instr)
                    return
            op = self.current
            self.parse_factor(instr)
            instr.append(_Instr(_IOP1, op.value))
        else:
            self.parse_exponential(instr)

    def parse_exponential(self, instr):
        self.parse_postfix(instr)
        while self.accept(_TOP, "^"):
            self.parse_factor(instr)
            instr.append(_Instr(_IOP2, "^"))

    def parse_postfix(self, instr):
        self.parse_function_call(instr)
        while self.accept(_TOP, "!"):
            instr.append(_Instr(_IOP1, "!"))

    def parse_function_call(self, instr):
        if self.accept(_TOP, self._prefix):
            op = self.current
            self.parse_atom(instr)
            instr.append(_Instr(_IOP1, op.value))
        else:
            self.parse_member(instr)
            while self.accept(_TPAREN, "("):
                if self.accept(_TPAREN, ")"):
                    instr.append(_Instr(_IFUNCALL, 0))
                else:
                    instr.append(_Instr(_IFUNCALL, self.parse_list(instr, _TPAREN, ")")))

    def parse_member(self, instr):
        self.parse_atom(instr)
        while self.accept(_TOP, ".") or self.accept(_TBRACKET, "["):
            op = self.current
            if op.value == ".":
                self.expect(_TNAME)
                instr.append(_Instr(_IMEMBER, self.current.value))
            else:
                self.parse_expression(instr)
                self.expect(_TBRACKET, "]")
                instr.append(_Instr(_IOP2, "["))


_PROTO_ACCESS = re.compile(r"^__proto__|prototype|constructor$")


class _Expressions:
    """One ExpressionParser (xacro-parser keeps one per parse: its functions table is shared)."""

    def __init__(self):
        self.functions = _make_functions()
        self.counter = 0

    def evaluate(self, text: str, values: dict):
        instr: list = []
        state = _ParserState(_TokenStream(text))
        state.parse_expression(instr)
        state.expect(_TEOF, "EOF")
        return self.run(instr, values)

    def allowed(self, f) -> bool:
        return isinstance(f, _JSFunction) and f.allowed and any(f is g for g in self.functions.values())

    def resolve(self, n, values):
        return self.run(n.tokens, values) if isinstance(n, _ExprEval) else n

    def run(self, tokens, values):
        if isinstance(tokens, _ExprEval):
            return self.resolve(tokens, values)
        stack: list = []
        for item in tokens:
            kind = item.type
            if kind in (_INUMBER, _IVARNAME):
                stack.append(item.value)
            elif kind == _IOP2:
                n2 = stack.pop()
                n1 = stack.pop()
                if item.value == "and":
                    stack.append(bool(self.run(n2, values)) if _truthy(n1) else False)
                elif item.value == "or":
                    stack.append(True if _truthy(n1) else _truthy(self.run(n2, values)))
                elif item.value == "=":
                    stack.append(_set_var(n1, self.run(n2, values), values))
                else:
                    stack.append(_BINARY[item.value](self.resolve(n1, values), self.resolve(n2, values)))
            elif kind == _IOP3:
                n3 = stack.pop()
                n2 = stack.pop()
                n1 = stack.pop()
                stack.append(self.run(n2 if _truthy(n1) else n3, values))
            elif kind == _IVAR:
                name = item.value
                if _PROTO_ACCESS.search(name):
                    raise _JSError("prototype access detected")
                if name in self.functions:
                    stack.append(self.functions[name])
                elif name in _PROTO_NAMES:
                    stack.append(_JSFunction(name, lambda *a: UNDEFINED, allowed=False))
                elif name in _UNARY:
                    stack.append(_JSFunction(name, _UNARY[name], allowed=False))
                else:
                    value = values.get(name, UNDEFINED) if isinstance(values, dict) else UNDEFINED
                    if value is UNDEFINED:
                        raise _JSError(f"undefined variable: {name}")
                    if isinstance(value, _JSFunction) and not self.allowed(value):
                        raise _JSError(f"Variable references an unallowed function: {name}")
                    stack.append(value)
            elif kind == _IOP1:
                n1 = stack.pop()
                stack.append(_UNARY[item.value](self.resolve(n1, values)))
            elif kind == _IFUNCALL:
                args = [self.resolve(stack.pop(), values) for _ in range(item.value)][::-1]
                f = stack.pop()
                if not self.allowed(f):
                    raise _JSError("Is not an allowed function.")
                stack.append(f(*args))
            elif kind == _IFUNDEF:
                body = stack.pop()
                names = [stack.pop() for _ in range(item.value)][::-1]
                fname = stack.pop()
                outer = values

                def defined(*call_args, _body=body, _names=names, _outer=outer):
                    scope = dict(_outer)
                    for i, arg_name in enumerate(_names):
                        scope[arg_name] = call_args[i] if i < len(call_args) else UNDEFINED
                    return self.run(_body, scope)

                fn = _JSFunction(_js_str(fname), defined)
                self.functions[f"lambda_{self.counter}"] = fn
                self.counter += 1
                values[_js_str(fname)] = fn
                stack.append(fn)
            elif kind == _IEXPR:
                stack.append(_ExprEval(item.value))
            elif kind == _IMEMBER:
                n1 = stack.pop()
                if _PROTO_ACCESS.search(item.value):
                    raise _JSError("prototype access detected in MEMBER")
                stack.append(_get(n1, item.value))
            elif kind == _IENDSTATEMENT:
                stack.pop()
            elif kind == _IARRAY:
                items = [stack.pop() for _ in range(item.value)][::-1]
                stack.append(items)
            else:
                raise _JSError("invalid Expression")
        if len(stack) > 1:
            raise _JSError("invalid Expression (parity)")
        if not stack:
            return UNDEFINED
        first = stack[0]
        if _is_num(first) and first == 0:
            return 0.0
        return self.resolve(first, values)


# ================================================================================================
# A small DOM: what jsdom's DOMParser gives xacro-parser

class _Node:
    ELEMENT, TEXT, CDATA, PI, COMMENT, DOCUMENT = 1, 3, 4, 7, 8, 9
    node_type = 0
    object_name = "[object Node]"


class _Element(_Node):
    node_type = _Node.ELEMENT
    object_name = "[object Element]"

    def __init__(self, tag: str, attributes: list[list[str]] | None = None):
        self.tag = tag
        self.attributes = attributes if attributes is not None else []
        self.child_nodes: list[_Node] = []

    def get_attribute(self, name: str):
        for key, value in self.attributes:
            if key == name:
                return value
        return None

    def has_attribute(self, name: str) -> bool:
        return any(key == name for key, _ in self.attributes)

    def set_attribute(self, name: str, value: str):
        for pair in self.attributes:
            if pair[0] == name:
                pair[1] = value
                return
        self.attributes.append([name, value])

    def remove_attribute(self, name: str):
        self.attributes = [pair for pair in self.attributes if pair[0] != name]

    @property
    def children(self) -> list[_Element]:
        return [child for child in self.child_nodes if isinstance(child, _Element)]

    def shallow(self):
        return _Element(self.tag, [[k, v] for k, v in self.attributes])


class _Text(_Node):
    node_type = _Node.TEXT
    object_name = "[object Text]"

    def __init__(self, data: str):
        self.data = data

    def shallow(self):
        return _Text(self.data)


class _CData(_Text):
    node_type = _Node.CDATA
    object_name = "[object CDATASection]"

    def shallow(self):
        return _CData(self.data)


class _Comment(_Node):
    node_type = _Node.COMMENT
    object_name = "[object Comment]"

    def __init__(self, data: str):
        self.data = data

    def shallow(self):
        return _Comment(self.data)


class _PI(_Node):
    node_type = _Node.PI
    object_name = "[object ProcessingInstruction]"

    def __init__(self, target: str, data: str):
        self.target, self.data = target, data

    def shallow(self):
        return _PI(self.target, self.data)


class _Document(_Node):
    node_type = _Node.DOCUMENT
    object_name = "[object XMLDocument]"

    def __init__(self):
        self.child_nodes: list[_Node] = []

    @property
    def children(self) -> list[_Element]:
        return [child for child in self.child_nodes if isinstance(child, _Element)]

    @property
    def document_element(self) -> _Element | None:
        found = self.children
        return found[0] if found else None

    def shallow(self):
        return _Document()


def _parse_xml(text: str) -> _Document | None:
    """The DOM of a well-formed XML text, or None (the browser's parsererror). Namespaces are
    checked as the browser's namespace-aware parser checks them (an unbound prefix is an error);
    names are kept as written. Internal DTD entities expand (expat limits amplification); external
    ones are never loaded."""
    data = text.encode("utf-8")
    try:
        checker = xml.parsers.expat.ParserCreate("UTF-8", " ")
        checker.Parse(data, True)
    except xml.parsers.expat.ExpatError:
        return None
    doc = _Document()
    stack: list = [doc]
    cdata: list[str] | None = None

    def append(node):
        parent = stack[-1]
        if isinstance(node, _Text) and type(node) is _Text and parent.child_nodes and type(parent.child_nodes[-1]) is _Text:
            parent.child_nodes[-1].data += node.data
        else:
            parent.child_nodes.append(node)

    def start(name, attrs):
        pairs = [[attrs[i], attrs[i + 1]] for i in range(0, len(attrs), 2)]
        element = _Element(name, pairs)
        append(element)
        stack.append(element)

    def end(_name):
        stack.pop()

    def chars(data_text):
        nonlocal cdata
        if cdata is not None:
            cdata.append(data_text)
        elif len(stack) > 1:
            append(_Text(data_text))

    def start_cdata():
        nonlocal cdata
        cdata = []

    def end_cdata():
        nonlocal cdata
        if len(stack) > 1:
            stack[-1].child_nodes.append(_CData("".join(cdata or [])))
        cdata = None

    def comment(data_text):
        append(_Comment(data_text))

    def pi(target, data_text):
        append(_PI(target, data_text))

    parser = xml.parsers.expat.ParserCreate("UTF-8")
    parser.ordered_attributes = True
    parser.StartElementHandler = start
    parser.EndElementHandler = end
    parser.CharacterDataHandler = chars
    parser.StartCdataSectionHandler = start_cdata
    parser.EndCdataSectionHandler = end_cdata
    parser.CommentHandler = comment
    parser.ProcessingInstructionHandler = pi
    try:
        parser.Parse(data, True)
    except xml.parsers.expat.ExpatError:
        return None
    return doc


def _escape_text(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _escape_attribute(text: str) -> str:
    return (text.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;").replace(">", "&gt;")
            .replace("\t", "&#x9;").replace("\n", "&#xA;").replace("\r", "&#xD;"))


def _serialize(node, out: list[str]) -> None:
    """XMLSerializer (w3c-xmlserializer) for the nodes xacro expansion leaves."""
    if isinstance(node, _Document):
        for child in node.child_nodes:
            _serialize(child, out)
    elif isinstance(node, _Element):
        out.append("<" + node.tag)
        for key, value in node.attributes:
            out.append(f' {key}="{_escape_attribute(value)}"')
        if not node.child_nodes:
            out.append("/>")
            return
        out.append(">")
        for child in node.child_nodes:
            _serialize(child, out)
        out.append(f"</{node.tag}>")
    elif isinstance(node, _CData):
        out.append(f"<![CDATA[{node.data}]]>")
    elif isinstance(node, _Text):
        out.append(_escape_text(node.data))
    elif isinstance(node, _Comment):
        out.append(f"<!--{node.data}-->")
    elif isinstance(node, _PI):
        out.append(f"<?{node.target} {node.data}?>")


# ================================================================================================
# Drops: a folder on disk, or files in memory (paths relative to the drop, "/" separators)

class MemoryDrop:
    def __init__(self, files: dict[str, bytes]):
        self.files = dict(files)

    def keys(self) -> list[str]:
        return list(self.files)

    def has(self, key: str) -> bool:
        return key in self.files

    def read(self, key: str) -> bytes:
        return self.files[key]


class DiskDrop:
    """Every file under ``root`` (``.git`` and ``node_modules`` left out), keyed by its path relative
    to ``root``, in the order a sorted depth-first walk finds them. A file that resolves outside
    ``root`` (a symlink) is never read."""

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self._keys: list[str] | None = None
        self._set: set[str] = set()

    def keys(self) -> list[str]:
        if self._keys is None:
            found: list[str] = []

            def walk(folder: Path, prefix: str):
                try:
                    entries = sorted(os.scandir(folder), key=lambda e: e.name)
                except OSError:
                    return
                for entry in entries:
                    if entry.name in SKIP_DIRS:
                        continue
                    try:
                        is_dir = entry.is_dir(follow_symlinks=False)
                    except OSError:
                        continue
                    if is_dir:
                        walk(Path(entry.path), f"{prefix}{entry.name}/")
                    else:
                        found.append(f"{prefix}{entry.name}")
                        if len(found) > MAX_DROP_FILES:
                            raise XacroRefused(f"the folder holds more than {MAX_DROP_FILES} files, so it was not read. Give the folder that holds the robot's packages.")

            walk(self.root, "")
            self._keys = found
            self._set = set(found)
        return self._keys

    def has(self, key: str) -> bool:
        self.keys()
        return key in self._set

    def inside(self, key: str) -> bool:
        try:
            return (self.root / key).resolve().is_relative_to(self.root)
        except (OSError, RuntimeError):
            return False

    def read(self, key: str) -> bytes:
        return (self.root / key).read_bytes()

    def size(self, key: str) -> int:
        return (self.root / key).stat().st_size


# ================================================================================================
# xacro.ts helpers

def _text(data: bytes) -> str:
    out = data.decode("utf-8", errors="replace")
    return out[1:] if out.startswith("﻿") else out


def _normalise(path: str) -> str | None:
    out: list[str] = []
    for part in path.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            if not out:
                return None
            out.pop()
        else:
            out.append(part)
    return "/".join(out)


def _dir_of(path: str) -> str:
    return path[: path.rfind("/") + 1] if "/" in path else ""


def _base_of(path: str) -> str:
    return path.split("/")[-1]


def is_xacro_text(source: str) -> bool:
    """True for text that uses xacro (an xacro element, or ${...} under the xacro namespace)."""
    body = re.sub(r"<!--[\s\S]*?-->", "", source)
    return bool(re.search(r"<xacro:[A-Za-z_]", body)) or (
        bool(re.search(r"xmlns:xacro" + _S + r"*=", body)) and bool(re.search(r"\$\{[^}]*\}", body)))


def find_packages(files) -> dict[str, str]:
    """Package name -> its root folder in the drop, from each package.xml's <name>."""
    out: dict[str, str] = {}
    for path in files.keys():
        if _base_of(path) != "package.xml":
            continue
        if isinstance(files, DiskDrop) and not files.inside(path):
            continue
        match = re.search(r"<name>" + _S + r"*([^<" + re.escape(_JS_SPACE) + r"]+)" + _S + r"*</name>", _text(files.read(path)))
        if match and match.group(1) not in out:
            folder = _dir_of(path)
            out[match.group(1)] = folder[:-1] if folder.endswith("/") else folder
    return out


def _package_root(files, packages: dict[str, str], name: str) -> str | None:
    """Where a package lives in the drop: its package.xml, else one folder named after it."""
    if name in packages:
        return packages[name]
    roots = set()
    for path in files.keys():
        parts = path.split("/")
        if name in parts:
            at = parts.index(name)
            if at < len(parts) - 1:
                roots.add("/".join(parts[: at + 1]))
    return next(iter(roots)) if len(roots) == 1 else None


_INCLUDE = re.compile(r"<xacro:include" + _S + r"[^>]*filename" + _S + r"*=" + _S + r"*[\"']([^\"']+)[\"']")


def xacro_entries(files) -> list[str]:
    """The xacro files to offer as the robot: every xacro file (or URDF using xacro) no other file
    includes, ``.urdf.xacro`` first."""
    candidates = [name for name in files.keys()
                  if re.search(r"\.xacro$", name, re.I) or (re.search(r"\.urdf$", name, re.I) and is_xacro_text(_text(files.read(name))))]
    included = set()
    for name in candidates:
        for match in _INCLUDE.finditer(_text(files.read(name))):
            included.add(_base_of(match.group(1).replace("\\", "/")))
    top = [name for name in candidates if _base_of(name) not in included]

    def rank(name: str) -> int:
        return 0 if re.search(r"\.urdf\.xacro$", name, re.I) else 1 if re.search(r"\.urdf$", name, re.I) else 2

    def utf16(name: str) -> bytes:
        return name.encode("utf-16-be")

    return sorted(top, key=lambda name: (rank(name), utf16(name)))


# ================================================================================================
# Python-style expressions and xacro.load_yaml: RoboCAD-web src/model/xacro_python.ts and
# src/model/yaml_subset.ts, line for line. x if c else y, dict(), xacro.load_yaml, a.b, a['b'],
# a[0], a.get(); no eval. Anything outside this grammar is refused with the browser's reason.

class _PyDict(dict):
    """A dict made by dict() or read from YAML (a container; never written out as text)."""


class _PyList(list):
    """A list read from YAML (a container; never written out as text)."""


def _is_container(value) -> bool:
    return isinstance(value, (_PyDict, _PyList))


_CONTAINER_OUT = "a dictionary or list (from xacro.load_yaml or dict()) is used where the robot needs text or a number."


def _show(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def _needs_python(contents: str) -> bool:
    bare = re.sub(r"'[^']*'|\"[^\"]*\"", "''", contents)
    return bool(
        re.search(r"\bif\b", bare, re.A)
        or re.search(r"\bdict\s*\(", bare, re.A)
        or re.search(r"\bload_yaml\b", bare, re.A)
        or re.search(r"\b(?:float|int)\s*\(", bare, re.A)  # ${2.0 * float(stroke)} (0.1.27)
        or re.search(r"(?:[A-Za-z_]\w*|['\"\])])\s*\.\s*[A-Za-z_]", bare, re.A)
        or re.search(r"[\w\])'\"]\s*\[", bare, re.A)
        or re.search(r"(?:^|[^\w\])'\"\s])\s*\[", bare, re.A)  # a list literal: ${[]}, ${limits == []}
    )


_PY_OPS = ["**", "//", "==", "!=", "<=", ">=", "<", ">", "+", "-", "*", "/", "%", "(", ")", "[", "]", ",", ".", "="]
_PY_ESCAPES = {"\\": "\\", "'": "'", '"': '"', "n": "\n", "t": "\t", "r": "\r", "0": "\0"}
_PY_NUMBER = re.compile(r"(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", re.A)
_PY_NAME = re.compile(r"[A-Za-z_]\w*", re.A)
_PY_KEYWORDS = frozenset({"if", "else", "and", "or", "not", "in", "is", "lambda", "for", "True", "False", "None"})


def _py_lex(src: str) -> list:
    out: list = []
    i = 0
    while i < len(src):
        c = src[i]
        if c.isspace():
            i += 1
            continue
        number = _PY_NUMBER.match(src, i)
        if number:
            out.append(("num", number.group(0), i))
            i = number.end()
            continue
        if c in "'\"":
            j = i + 1
            text = ""
            while j < len(src) and src[j] != c:
                if src[j] == "\\" and j + 1 < len(src):
                    e = src[j + 1]
                    text += _PY_ESCAPES.get(e, "\\" + e)
                    j += 2
                else:
                    text += src[j]
                    j += 1
            if j >= len(src):
                raise _JSError(f'cannot read the expression "{_show(src)}": a quote is not closed.')
            out.append(("str", text, i))
            i = j + 1
            continue
        name = _PY_NAME.match(src, i)
        if name:
            out.append(("name", name.group(0), i))
            i = name.end()
            continue
        op = next((o for o in _PY_OPS if src.startswith(o, i)), None)
        if op is None:
            raise _JSError(f'cannot read the expression "{_show(src)}": "{c}" is not something the checker reads.')
        out.append(("op", op, i))
        i += len(op)
    out.append(("end", "", len(src)))
    return out


class _PyNode:
    def __init__(self, k: str, s: int, e: int, **fields):
        self.k, self.s, self.e = k, s, e
        self.__dict__.update(fields)


class _PyParser:
    def __init__(self, src: str, toks: list):
        self.src = src
        self.toks = toks
        self.at = 0

    def peek(self):
        return self.toks[self.at]

    def str_len(self, tok) -> int:
        quote = self.src[tok[2]]
        j = tok[2] + 1
        while j < len(self.src) and self.src[j] != quote:
            j += 2 if self.src[j] == "\\" else 1
        return j + 1 - tok[2]

    def end(self) -> int:
        if self.at == 0:
            return 0
        last = self.toks[self.at - 1]
        return last[2] + (self.str_len(last) if last[0] == "str" else len(last[1]))

    def is_(self, t, v=None) -> bool:
        tok = self.peek()
        return tok[0] == t and (v is None or tok[1] == v)

    def next_is(self, t, v) -> bool:
        return self.at + 1 < len(self.toks) and self.toks[self.at + 1][0] == t and self.toks[self.at + 1][1] == v

    def take(self, t, v=None):
        if not self.is_(t, v):
            return None
        tok = self.toks[self.at]
        self.at += 1
        return tok

    def fail(self):
        raise _JSError(f'cannot read the expression "{_show(self.src)}" (at character {self.peek()[2] + 1}).')

    def need(self, t, v=None):
        tok = self.take(t, v)
        if tok is None:
            self.fail()
        return tok

    def parse(self):
        node = self.ternary()
        if not self.is_("end"):
            self.fail()
        return node

    def ternary(self):
        body = self.or_()
        if not self.take("name", "if"):
            return body
        cond = self.or_()
        self.need("name", "else")
        orelse = self.ternary()
        return _PyNode("ifexp", body.s, orelse.e, body=body, cond=cond, orelse=orelse)

    def or_(self):
        a = self.and_()
        while self.take("name", "or"):
            b = self.and_()
            a = _PyNode("bool", a.s, b.e, op="or", a=a, b=b)
        return a

    def and_(self):
        a = self.not_()
        while self.take("name", "and"):
            b = self.not_()
            a = _PyNode("bool", a.s, b.e, op="and", a=a, b=b)
        return a

    def not_(self):
        tok = self.take("name", "not")
        if not tok:
            return self.comparison()
        x = self.not_()
        return _PyNode("not", tok[2], x.e, x=x)

    def comparison(self):
        first = self.arith()
        ops: list = []
        xs = [first]
        while True:
            op = None
            for o in ("==", "!=", "<=", ">=", "<", ">"):
                if self.take("op", o):
                    op = o
            if op is None and self.take("name", "in"):
                op = "in"
            if op is None and self.is_("name", "not") and self.next_is("name", "in"):
                self.at += 2
                op = "not in"
            if op is None:
                break
            ops.append(op)
            xs.append(self.arith())
        return _PyNode("cmp", first.s, xs[-1].e, ops=ops, xs=xs) if ops else first

    def arith(self):
        a = self.term()
        while True:
            op = self.take("op", "+") or self.take("op", "-")
            if not op:
                return a
            b = self.term()
            a = _PyNode("bin", a.s, b.e, op=op[1], a=a, b=b)

    def term(self):
        a = self.factor()
        while True:
            op = self.take("op", "*") or self.take("op", "/") or self.take("op", "//") or self.take("op", "%")
            if not op:
                return a
            b = self.factor()
            a = _PyNode("bin", a.s, b.e, op=op[1], a=a, b=b)

    def factor(self):
        op = self.take("op", "-") or self.take("op", "+")
        if not op:
            return self.power()
        x = self.factor()
        return _PyNode("unary", op[2], x.e, op=op[1], x=x)

    def power(self):
        a = self.postfix()
        if not self.take("op", "**"):
            return a
        b = self.factor()
        return _PyNode("bin", a.s, b.e, op="**", a=a, b=b)

    def postfix(self):
        node = self.atom()
        while True:
            if self.take("op", "."):
                name = self.need("name")
                node = _PyNode("attr", node.s, self.end(), obj=node, name=name[1])
            elif self.take("op", "["):
                key = self.ternary()
                self.need("op", "]")
                node = _PyNode("index", node.s, self.end(), obj=node, key=key)
            elif self.take("op", "("):
                args: list = []
                kw: list = []
                while not self.is_("op", ")"):
                    if self.is_("name") and self.next_is("op", "="):
                        key = self.need("name")[1]
                        self.need("op", "=")
                        kw.append((key, self.ternary()))
                    else:
                        if kw:
                            self.fail()
                        args.append(self.ternary())
                    if not self.take("op", ","):
                        break
                self.need("op", ")")
                node = _PyNode("call", node.s, self.end(), fn=node, args=args, kw=kw)
            else:
                return node

    def atom(self):
        tok = self.peek()
        if tok[0] == "num":
            self.at += 1
            return _PyNode("num", tok[2], self.end(), val=_string_to_number(tok[1]))
        if tok[0] == "str":
            self.at += 1
            return _PyNode("str", tok[2], self.end(), val=tok[1])
        if tok[0] == "name":
            if tok[1] in ("True", "False", "None"):
                self.at += 1
                return _PyNode("const", tok[2], self.end(), val=None if tok[1] == "None" else tok[1] == "True")
            if tok[1] in _PY_KEYWORDS:
                self.fail()
            self.at += 1
            return _PyNode("name", tok[2], self.end(), id=tok[1])
        if self.take("op", "("):
            inner = self.ternary()
            self.need("op", ")")
            return inner
        if self.take("op", "["):  # a list literal (0.1.14: HEBI actuator.xacro limits:=${[]})
            items: list = []
            while not self.is_("op", "]"):
                items.append(self.ternary())
                if not self.take("op", ","):
                    break
            self.need("op", "]")
            return _PyNode("list", tok[2], self.end(), items=items)
        self.fail()


def _bool_literal(value):
    """A macro argument written ``True`` / ``False`` (any case xacro reads: True, true, False, false)
    is the boolean, as ROS xacro's ``_eval_literal`` makes it, so ``${arg == True}`` holds. The
    value is the one the global ``True`` / ``False`` have here (1 / 0). 0.1.13, 13 Dec 2026: a legged
    robot's ``leg.xacro`` passes ``mirror_STL="True"`` and tests ``${(mirror_STL == True)}``."""
    if isinstance(value, str):
        if value in ("True", "true"):
            return 1.0
        if value in ("False", "false"):
            return 0.0
    return value


def _py_truth(value) -> bool:
    """The condition rule xacro:if uses, plus Python's empty dict and list."""
    if value is None or value is UNDEFINED:
        return False
    if isinstance(value, bool):
        return value
    if _is_num(value):
        return value != 0 and value == value
    if isinstance(value, str):
        if value in ("true", "True"):
            return True
        if value in ("false", "False"):
            return False
        number = _parse_float(value)
        if number == number:
            return number != 0
        return value != ""
    if isinstance(value, (_PyList, _PyDict)):
        return len(value) > 0
    return True


PY_LIST_MAX = 10_000  # pieces one .split() may make
_PY_FLOAT_TEXT = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?\Z|[+-]?(?:inf|infinity|nan)\Z", re.I | re.A)
_PY_INT_TEXT = re.compile(r"[+-]?\d+\Z", re.A)


def _py_number(value, kind: str, whole: str):
    """float(x) / int(x), alone or inside map(): a number stays a number, text is read as Python reads it."""
    if _is_num(value) and not isinstance(value, bool):
        return float(value) if kind == "float" else float(math.trunc(value))
    if isinstance(value, str):
        text = value.strip()
        if kind == "float" and _PY_FLOAT_TEXT.match(text):
            return float(text)
        if kind == "int" and _PY_INT_TEXT.match(text):
            return float(int(text))
    raise _JSError(f'"{whole}": {kind}() cannot read {_show(_js_str(value))[:40]!r}.')


def _py_equal(a, b) -> bool:
    """Python == for the lists and dicts built here: same length and equal items; a container is never
    equal to text or a number."""
    if isinstance(a, _PyList) and isinstance(b, _PyList):
        return len(a) == len(b) and all(_py_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, _PyDict) and isinstance(b, _PyDict):
        return a.keys() == b.keys() and all(_py_equal(a[key], b[key]) for key in a)
    if _is_container(a) or _is_container(b):
        return False
    return bool(_BINARY["=="](a, b))


def _py_key(value) -> str:
    if _is_container(value):
        raise _JSError("a dictionary or list cannot be used as a key.")
    return _js_str(value)


class _Python:
    """xacro_python.ts's Python class: evaluate one ${...} body with the host's names and files."""

    def __init__(self, resolve, load_yaml, tick, functions: dict):
        self.resolve = resolve  # name -> (found, value)
        self.load_yaml = load_yaml
        self.tick = tick
        self.functions = functions

    def evaluate(self, contents: str):
        self.tick()
        tree = _PyParser(contents, _py_lex(contents)).parse()
        return self.run(tree, contents)

    @staticmethod
    def text(node, src: str) -> str:
        return _show(src[node.s:node.e])

    @staticmethod
    def plain(value):
        if _is_container(value):
            raise _JSError("a dictionary or list cannot be used in arithmetic or a comparison.")
        return value

    @staticmethod
    def lookup(obj, key, where: str):
        if isinstance(obj, _PyDict):
            name = _py_key(key)
            if name not in obj:
                raise _JSError(f"{where} has no key '{name}'.")
            return obj[name]
        if isinstance(obj, _PyList):
            if not _is_num(key) or not float(key).is_integer():
                raise _JSError(f"{where} is a list; its index must be a whole number.")
            at = int(key) + len(obj) if key < 0 else int(key)
            if at < 0 or at >= len(obj):
                raise _JSError(f"{where} has no item {_num_str(key)} (it has {len(obj)}).")
            return obj[at]
        raise _JSError(f"{where} is not a dictionary or list, so it has no key '{_py_key(key)}'.")

    def call(self, node, src: str):
        fn = node.fn
        whole = self.text(node, src)

        def args():
            return [self.run(a, src) for a in node.args]

        if fn.k == "attr" and fn.name == "get" and not (fn.obj.k == "name" and fn.obj.id == "xacro"):
            obj = self.run(fn.obj, src)
            if not isinstance(obj, _PyDict):
                raise _JSError(f"{self.text(fn.obj, src)} is not a dictionary, so .get() does not apply.")
            if node.kw or len(node.args) < 1 or len(node.args) > 2:
                raise _JSError(f'"{whole}": .get() takes a key and an optional default.')
            values = args()
            name = _py_key(values[0])
            if name in obj:
                return obj[name]
            return values[1] if len(node.args) > 1 else None
        if fn.k == "name":
            name = fn.id
        elif fn.k == "attr" and fn.obj.k == "name" and fn.obj.id == "xacro":
            name = f"xacro.{fn.name}"
        else:
            name = None
        if name == "dict":
            if node.args:
                raise _JSError(f'"{whole}": dict() takes only name=value pairs here.')
            out = _PyDict()
            for key, value in node.kw:
                out[key] = self.run(value, src)
            return out
        if name in ("xacro.load_yaml", "load_yaml"):
            if node.kw or len(node.args) != 1:
                raise _JSError(f'"{whole}": xacro.load_yaml takes one file name.')
            path = args()[0]
            if not isinstance(path, str):
                raise _JSError(f'"{whole}": the file name is not text.')
            if path.strip() == "":
                raise _JSError("it calls xacro.load_yaml with an empty file name.")
            return self.load_yaml(path)
        if fn.k == "attr" and fn.name == "split" and not node.kw and len(node.args) <= 1:
            # str.split() / str.split(sep) (HEBI rigid_body.xacro com_trans.split(' ')): at most
            # PY_LIST_MAX pieces, each a slice of text the file already holds.
            text = self.run(fn.obj, src)
            sep = self.run(node.args[0], src) if node.args else None
            if not isinstance(text, str) or (sep is not None and (not isinstance(sep, str) or sep == "")):
                raise _JSError(f'"{whole}": .split() is read on text, with no separator or a text one.')
            pieces = text.split(sep, PY_LIST_MAX) if sep is not None else text.split(None, PY_LIST_MAX)
            if len(pieces) > PY_LIST_MAX:
                raise _JSError(f'"{whole}" makes more than {PY_LIST_MAX} pieces.')
            return _PyList(pieces)
        if fn.k == "name" and fn.id in ("float", "int") and not node.kw and len(node.args) == 1:
            return _py_number(self.run(node.args[0], src), fn.id, whole)
        if fn.k == "name" and fn.id == "map" and not node.kw and len(node.args) == 2 and node.args[0].k == "name" and node.args[0].id in ("float", "int"):
            items = self.run(node.args[1], src)
            if not isinstance(items, _PyList):
                raise _JSError(f'"{whole}": map() is read over a list.')
            return _PyList(_py_number(item, node.args[0].id, whole) for item in items)
        if fn.k == "name" and fn.id == "list" and not node.kw and len(node.args) == 1:
            items = self.run(node.args[0], src)
            if not isinstance(items, _PyList):
                raise _JSError(f'"{whole}": list() is read on a list.')
            return _PyList(items)
        if fn.k == "attr" and fn.name in ("startswith", "endswith") and not node.kw and len(node.args) == 1:
            # str.startswith / str.endswith with one text argument (HEBI bracket.xacro
            # type.endswith('RightOutside')): a yes/no, nothing is built from the text.
            text, part = self.run(fn.obj, src), self.run(node.args[0], src)
            if not isinstance(text, str) or not isinstance(part, str):
                raise _JSError(f'"{whole}": .{fn.name}() is read on text with one text argument.')
            return text.startswith(part) if fn.name == "startswith" else text.endswith(part)
        if name is not None and fn.k == "name" and name != "__read_property__" and name in self.functions and not node.kw:
            return self.functions[name](*[self.plain(a) for a in args()])
        called = f".{fn.name}" if fn.k == "attr" else fn.id if fn.k == "name" else self.text(fn, src)
        raise _JSError(f'"{whole}" calls {called}(), which the checker does not run.')

    def run(self, node, src: str):
        k = node.k
        if k in ("num", "str", "const"):
            return node.val
        if k == "name":
            found, value = self.resolve(node.id)
            if found:
                return _to_number(value) if isinstance(value, str) and _is_number(value) else value
            if node.id in _CONSTS:
                return _CONSTS[node.id]
            raise _JSError(f"undefined variable: {node.id}")
        if k == "attr":
            if node.obj.k == "name" and node.obj.id == "xacro":
                raise _JSError(f'"{self.text(node, src)}" is not something the checker reads.')
            return self.lookup(self.run(node.obj, src), node.name, self.text(node.obj, src))
        if k == "index":
            return self.lookup(self.run(node.obj, src), self.run(node.key, src), self.text(node.obj, src))
        if k == "call":
            return self.call(node, src)
        if k == "list":
            return _PyList(self.run(item, src) for item in node.items)
        if k == "unary":
            return _UNARY[node.op](self.plain(self.run(node.x, src)))
        if k == "bin":
            a = self.plain(self.run(node.a, src))
            b = self.plain(self.run(node.b, src))
            if node.op == "**":
                return _BINARY["^"](a, b)
            if node.op == "//":
                q = _BINARY["/"](a, b)
                return float(math.floor(q)) if math.isfinite(q) else q
            return _BINARY[node.op](a, b)
        if k == "bool":
            a = self.run(node.a, src)
            if (not _py_truth(a)) if node.op == "and" else _py_truth(a):
                return a
            return self.run(node.b, src)
        if k == "not":
            return not _py_truth(self.run(node.x, src))
        if k == "cmp":
            left = self.run(node.xs[0], src)
            for i, op in enumerate(node.ops):
                right = self.run(node.xs[i + 1], src)
                if op in ("in", "not in"):
                    if isinstance(right, _PyDict):
                        inside = _py_key(left) in right
                    else:
                        inside = bool(_in_operator(self.plain(left), right))
                    ok = inside if op == "in" else not inside
                elif op in ("==", "!=") and (_is_container(left) or _is_container(right)):
                    ok = _py_equal(left, right) == (op == "==")
                else:
                    ok = bool(_BINARY[op](self.plain(left), self.plain(right)))
                if not ok:
                    return False
                left = right
            return True
        # ifexp
        return self.run(node.body, src) if _py_truth(self.run(node.cond, src)) else self.run(node.orelse, src)


# -- YAML (yaml_subset.ts) ------------------------------------------------------------------------

class _YamlRefused(Exception):
    pass


_YAML_MAX_DEPTH = 64
_YAML_NOT_CLOSED = "a [..] or {..} value is not closed on its line (values over several lines are not read)."
_YAML_INDENT = "this line is indented more than the lines above it (values over several lines are not read)."


def _yaml_refuse(no: int, why: str):
    raise _YamlRefused(f"line {no}: {why}")


def _yaml_strip_comment(text: str) -> str:
    quote = ""
    i = 0
    while i < len(text):
        c = text[i]
        if quote:
            if c == quote and quote == "'" and text[i + 1:i + 2] == "'":
                i += 1
            elif c == quote:
                quote = ""
            elif c == "\\" and quote == '"':
                i += 1
        elif c in "'\"" and (i == 0 or text[i - 1] in " \t[{,:-"):
            quote = c
        elif c == "#" and (i == 0 or text[i - 1] in " \t"):
            return text[:i]
        i += 1
    return text


# PyYAML's implicit resolvers (yaml/resolver.py), used to decide what a plain scalar is
_Y_BOOL = re.compile(r"(?:yes|Yes|YES|no|No|NO|true|True|TRUE|false|False|FALSE|on|On|ON|off|Off|OFF)\Z")
_Y_FLOAT = re.compile(r"(?:[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+][0-9]+)?|\.[0-9][0-9_]*(?:[eE][-+][0-9]+)?|[-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+\.[0-9_]*|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN))\Z")
_Y_INT = re.compile(r"(?:[-+]?0b[0-1_]+|[-+]?0[0-7_]+|[-+]?(?:0|[1-9][0-9_]*)|[-+]?0x[0-9a-fA-F_]+|[-+]?[1-9][0-9_]*(?::[0-5]?[0-9])+)\Z")
_Y_NULL = re.compile(r"(?:~|null|Null|NULL|)\Z")
_Y_TIMESTAMP = re.compile(r"(?:[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]|[0-9][0-9][0-9][0-9]-[0-9][0-9]?-[0-9][0-9]?(?:[Tt]|[ \t]+)[0-9][0-9]?:[0-9][0-9]:[0-9][0-9](?:\.[0-9]*)?(?:[ \t]*(?:Z|[-+][0-9][0-9]?(?::[0-9][0-9])?))?)\Z")
# the forms read here; the rest of _Y_INT / _Y_FLOAT is refused
_Y_INT_READ = re.compile(r"[-+]?(?:0|[1-9][0-9]*)\Z")
_Y_FLOAT_READ = re.compile(r"(?:[-+]?[0-9]+\.[0-9]*(?:[eE][-+][0-9]+)?|\.[0-9]+(?:[eE][-+][0-9]+)?)\Z")
_Y_ESCAPES = {"\\": "\\", '"': '"', "/": "/", "n": "\n", "t": "\t", "r": "\r", "0": "\0", " ": " "}


def _yaml_plain(raw: str, no: int):
    text = _trim(raw)
    first = text[:1]
    if first in ("&", "*"):
        _yaml_refuse(no, "anchors and aliases (& and *) are not read.")
    if first == "!":
        _yaml_refuse(no, "YAML tags (!) are not read.")
    if first in ("|", ">"):
        _yaml_refuse(no, "block text (| and >) is not read.")
    if first in ("@", "`", "%", "?"):
        _yaml_refuse(no, f'a plain value cannot start with "{first}".')
    if ": " in text or text.endswith(":") or " #" in text:
        _yaml_refuse(no, f'"{text}" is not one plain value.')
    if _Y_BOOL.match(text):
        return text.lower() in ("yes", "true", "on")
    if _Y_NULL.match(text):
        return None
    if _Y_INT_READ.match(text) or _Y_FLOAT_READ.match(text):
        return _string_to_number(text)
    if re.match(r"[-+]?\.(?:inf|Inf|INF)\Z", text):
        return -math.inf if text.startswith("-") else math.inf
    if re.match(r"\.(?:nan|NaN|NAN)\Z", text):
        return math.nan
    if _Y_INT.match(text) or _Y_FLOAT.match(text):
        _yaml_refuse(no, f'"{text}" is a number form this reader does not read.')
    if _Y_TIMESTAMP.match(text):
        _yaml_refuse(no, f'"{text}" reads as a date in YAML; dates are not read.')
    if text in ("=", "<<"):
        _yaml_refuse(no, f'"{text}" has a special meaning in YAML that is not read.')
    return text


def _yaml_quoted(text: str, no: int):
    quote = text[0]
    out = ""
    i = 1
    while i < len(text):
        c = text[i]
        if c == quote and quote == "'" and text[i + 1:i + 2] == "'":
            out += "'"
            i += 1
        elif c == quote:
            return out, text[i + 1:]
        elif c == "\\" and quote == '"':
            e = text[i + 1:i + 2]
            if e != "" and e in _Y_ESCAPES:
                out += _Y_ESCAPES[e]
                i += 1
            elif e == "u" and re.match(r"[0-9a-fA-F]{4}\Z", text[i + 2:i + 6]):
                out += chr(int(text[i + 2:i + 6], 16))
                i += 5
            else:
                _yaml_refuse(no, f'the escape "\\{e}" is not read.')
        else:
            out += c
        i += 1
    _yaml_refuse(no, "a quoted value is not closed on its line (values over several lines are not read).")


def _yaml_flow(text: str, no: int, depth: int):
    if depth > _YAML_MAX_DEPTH:
        _yaml_refuse(no, "the values nest too deep.")
    is_list = text[0] == "["
    close = "]" if is_list else "}"
    items = _PyList()
    mapping = _PyDict()
    rest = text[1:].lstrip(_JS_SPACE)

    def one(stop: str):
        nonlocal rest
        rest = rest.lstrip(_JS_SPACE)
        if rest[:1] in ("[", "{"):
            value, rest = _yaml_flow(rest, no, depth + 1)
            return value
        if rest[:1] in ("'", '"'):
            value, rest = _yaml_quoted(rest, no)
            return value
        found = re.search(stop, rest)
        if not found:
            _yaml_refuse(no, _YAML_NOT_CLOSED)
        raw = rest[:found.start()]
        rest = rest[found.start():]
        return _yaml_plain(raw, no)

    while rest[:1] != close:
        if is_list:
            items.append(one(r"[,\]}]"))
        else:
            key = one(r":[ ,}]|[,\]}]")
            rest = rest.lstrip(_JS_SPACE)
            if rest[:1] != ":":
                _yaml_refuse(no, "a {..} entry has no ': '.")
            rest = rest[1:]
            mapping["null" if key is None else _js_str(key)] = one(r"[,\]}]")
        rest = rest.lstrip(_JS_SPACE)
        if rest[:1] == ",":
            rest = rest[1:].lstrip(_JS_SPACE)
        elif rest[:1] != close:
            _yaml_refuse(no, _YAML_NOT_CLOSED)
    return (items if is_list else mapping), rest[1:]


def _yaml_inline(text: str, no: int, depth: int):
    t = _trim(text)
    if t[:1] in ("'", '"', "[", "{"):
        value, rest = _yaml_flow(t, no, depth) if t[:1] in ("[", "{") else _yaml_quoted(t, no)
        if _trim(rest) != "":
            _yaml_refuse(no, f'there is text after a value: "{_trim(rest)}".')
        return value
    return _yaml_plain(t, no)


def _yaml_split_key(text: str, no: int):
    if text[:1] in ("'", '"'):
        key, rest = _yaml_quoted(text, no)
        m = re.match(r"[ \t]*:(?:[ \t]+|\Z)", rest)
        if not m:
            return None
        rest = rest[m.end():]
    else:
        m = re.search(r":(?:[ \t]+|\Z)", text)
        if not m or text[:1] in ("[", "{"):
            return None
        if text.startswith("? "):
            _yaml_refuse(no, "complex keys (?) are not read.")
        if _trim(text[:m.start()]) == "<<":
            _yaml_refuse(no, "merge keys (<<) are not read.")
        key = _yaml_plain(text[:m.start()], no)
        rest = text[m.end():]
    return ("null" if key is None else _js_str(key)), rest


def _yaml_is_item(text: str) -> bool:
    return text == "-" or text.startswith("- ")


class _YamlReader:
    def __init__(self, lines: list):
        self.lines = lines  # [indent, text, line number]
        self.at = 0

    def block(self, depth: int):
        indent, text, no = self.lines[self.at]
        if depth > _YAML_MAX_DEPTH:
            _yaml_refuse(no, "the values nest too deep.")
        if _yaml_is_item(text):
            return self.sequence(indent, depth)
        if _yaml_split_key(text, no):
            return self.mapping(indent, depth)
        self.at += 1
        return _yaml_inline(text, no, depth)

    def value(self, rest: str, indent: int, no: int, depth: int, item: bool):
        if _trim(rest) != "":
            return _yaml_inline(rest, no, depth + 1)
        nxt = self.lines[self.at] if self.at < len(self.lines) else None
        if nxt is None or nxt[0] < indent:
            return None
        if nxt[0] == indent and (item or not _yaml_is_item(nxt[1])):
            return None
        return self.block(depth + 1)

    def mapping(self, indent: int, depth: int):
        out = _PyDict()
        while self.at < len(self.lines):
            line_indent, text, no = self.lines[self.at]
            if line_indent < indent:
                break
            if line_indent > indent:
                _yaml_refuse(no, _YAML_INDENT)
            entry = _yaml_split_key(text, no)
            if not entry:
                _yaml_refuse(no, f'expected "key: value", found "{text}".')
            self.at += 1
            out[entry[0]] = self.value(entry[1], indent, no, depth, False)
        return out

    def sequence(self, indent: int, depth: int):
        out = _PyList()
        while self.at < len(self.lines):
            line_indent, text, no = self.lines[self.at]
            if line_indent < indent:
                break
            if line_indent > indent:
                _yaml_refuse(no, _YAML_INDENT)
            if not _yaml_is_item(text):
                break
            body = text[1:].lstrip(_JS_SPACE)
            if _yaml_is_item(body) or (body != "" and _yaml_split_key(body, no)):
                # "- key: value" or "- - x": a block that starts on this line, at the column of its text
                self.lines[self.at] = [indent + len(text) - len(body), body, no]
                out.append(self.block(depth + 1))
            else:
                self.at += 1
                out.append(self.value(body, indent, no, depth, True))
        return out


def _parse_yaml(source: str):
    """parseYamlSubset: the YAML subset into _PyDict / _PyList / float / str / bool / None."""
    lines: list = []
    raw = re.split(r"\r\n|\r|\n", source[1:] if source.startswith("﻿") else source)
    started = False
    for i, line in enumerate(raw):
        no = i + 1
        body = re.sub(r"[ \t]+\Z", "", _yaml_strip_comment(line))
        lead = re.match(r"[ \t]*", body).group(0)
        if len(body) == len(lead):
            continue
        if "\t" in lead:
            _yaml_refuse(no, "tabs in indentation are not read.")
        text = body[len(lead):]
        if lead == "" and text.startswith("%"):
            _yaml_refuse(no, "YAML directives (%) are not read.")
        if lead == "" and re.match(r"---(?:[ \t]|\Z)", text):
            if started or text != "---":
                _yaml_refuse(no, "only one YAML document is read, with nothing after its ---.")
            started = True
            continue
        if lead == "" and re.match(r"\.\.\.(?:[ \t]|\Z)", text):
            _yaml_refuse(no, "only one YAML document is read.")
        started = True
        lines.append([len(lead), text, no])
    if not lines:
        return None
    reader = _YamlReader(lines)
    top = reader.block(0)
    if reader.at < len(lines):
        _yaml_refuse(lines[reader.at][2], "this line is outside the document's structure (check its indentation).")
    return top


# ================================================================================================
# xacro-parser 0.3.11 (src/XacroParser.js, src/utils.js), with xacro.ts's hooks

_SPLIT = re.compile(r"(\$?\$\([^)]+\))|(\$?\$\{[^}]+\})")
_EVALUABLE = re.compile(r"\$[{(]" + _NOT_LINE_END)
_DICT_ACCESS = re.compile(r"\[" + _NOT_LINE_END + r"+\]\Z")
_DICT_REPLACE = re.compile(r"([^\[" + re.escape(_JS_SPACE) + r"]+)(\[[^\[]+\])+")
_OPERATORS = re.compile(r"[()/*+!\-%|&=]")
_IS_OPERATOR = re.compile(r"[()/*+\-%|&=\[\]]+")
_IS_STRING = re.compile(r"('[^']*?')|(\"[^\"]*?\")|(`[^`]*?`)")
_TOKENIZE = re.compile(r"(('[^']*?')|(\"[^\"]*?\")|(`[^`]*?`)|([()/*+\-%|!&=]+?))")
_SPACE_RUN = re.compile(_S + "+")


def _tokenize(text) -> list[str]:
    if not isinstance(text, str):
        raise _JSError("str.replace is not a function")
    spaced = _TOKENIZE.sub(lambda m: f" {m.group(0)} ", text)
    return _SPACE_RUN.split(_trim(spaced))


def _normalize_expression(text: str) -> str:
    def collapse(match):
        positive = True
        for op in match.group(0):
            if op == "-":
                positive = not positive
        return "+" if positive else "-"
    return re.sub(r"[-+]{2,}", collapse, text, count=1)


def _merge(*sets) -> _PropSet:
    out = _PropSet()
    for item in sets:
        out.update(item)
        if getattr(item, "parent", None) is not None:
            out.parent = item.parent
    return out


def _new_scope(properties: _PropSet) -> _PropSet:
    out = _merge(properties)
    out.parent = properties
    return out


def _url_base(url: str) -> str:
    tokens = re.split(r"[\\/]", url)
    tokens.pop()
    return "./" if not tokens else "/".join(tokens) + "/"


def _substring(text: str, start: int, end: int) -> str:
    start, end = max(0, min(start, len(text))), max(0, min(end, len(text)))
    if start > end:
        start, end = end, start
    return text[start:end]


def _message(error: Exception) -> str:
    return error.message if isinstance(error, _JSError) else str(error)


def _reraise_plain(error: BaseException) -> bool:
    return isinstance(error, (_Halt, RecursionError))


class _Macro:
    def __init__(self, name: str, node: _Element, params: dict):
        self.name, self.node, self.params = name, node, params


class _Expansion:
    """One expandXacro() call: xacro.ts's state around one XacroParser.parse()."""

    def __init__(self, files, entry: str, packages: dict[str, str] | None = None):
        self.files = files
        self.entry = entry
        self.packages = dict(packages) if packages is not None else find_packages(files)
        self.used: dict[str, str] = {}
        self.args_used: set[str] = set()
        self.texts: list[str] = []
        self.read_keys: list[str] = []
        self.stop: str | None = None
        self.runaway = False
        self.includes = 0
        self.clones = 0
        self.evaluations = 0
        self.started = time.perf_counter()
        self.expressions = _Expressions()
        self.included_ns: dict[str, str] = {}
        self.global_props = _PropSet({"True": 1.0, "False": 0.0})
        self.global_props.parent = self.global_props
        self.global_macros: dict = _PropSet()
        self.argument_defaults: dict = {}
        self.working = ""
        self.yamls: dict = {}  # xacro.load_yaml: key in the drop -> parsed value, read once

    # -- xacro.ts hooks -------------------------------------------------------------------------

    def halt(self, reason: str):
        if self.stop is None:
            self.stop = reason
        raise _Halt(reason)

    def too_much(self):
        self.runaway = True
        self.halt("the expansion did not finish (a macro or include that repeats without end, or far more output than a robot needs).")

    def elapsed(self) -> float:
        return time.perf_counter() - self.started

    def clone(self, node: _Node):
        self.clones += 1
        if self.clones > MAX_CLONES or (self.clones % 1000 == 0 and self.elapsed() > BUDGET_S):
            self.too_much()
        return node.shallow()

    def deep_clone(self, node: _Node):
        cloned = self.clone(node)
        for child in getattr(node, "child_nodes", ()):
            cloned.child_nodes.append(self.deep_clone(child))
        return cloned

    def evaluate_expression(self, text: str, values: dict):
        self.evaluations += 1
        if self.evaluations > MAX_EVALUATIONS or self.elapsed() > BUDGET_S:
            self.too_much()
        # Python's power sign, which the site's expression library writes ^ (0.1.27: len_x ** 2 in a box inertia)
        return self.expressions.evaluate(re.sub(r"'[^']*'|\"[^\"]*\"|\*\*", lambda m: "^" if m[0] == "**" else m[0], text), values)

    def rospack(self, stem: str, *args: str):
        if stem == "arg":
            result = None
        elif stem == "find":
            name = args[0] if args else "undefined"
            root = _package_root(self.files, self.packages, name)
            if root is None:
                self.halt(f"it uses $(find {name}), and no package named {name} is in what you dropped. Drop the folder (or a zip) that holds {name}/package.xml.")
            self.used[name] = root
            return f"/{root}"
        else:
            self.halt(f"it uses $({' '.join([stem, *args])}), which the browser does not read, so the file was not checked.")
        if result is None and stem == "arg":
            if not args:
                raise _JSError("XacroParser: $(arg) must specify a variable name")
            arg = args[0]
            self.args_used.add(arg)
            result = self.argument_defaults.get(arg, UNDEFINED)
            if result is None or result is UNDEFINED:
                raise _JSError(f"XacroParser: Undefined substitution argument {arg}")
        return result

    def file_contents(self, path: str) -> str:
        key = _normalise(re.sub(r"^\./", "", path.replace("\\", "/"), count=1))
        if key is None:
            self.halt(f"it includes {path}, which is outside what you dropped.")
        if not self.files.has(key):
            key = self.above(key) or self.halt(f"it includes {key}, which is not in what you dropped.")
        if isinstance(self.files, DiskDrop) and not self.files.inside(key):
            self.halt(f"it includes {path}, which is outside what you dropped.")
        self.includes += 1
        if self.includes > MAX_INCLUDES:
            self.halt(f"it includes more than {MAX_INCLUDES} files; the expansion did not finish.")
        data = self.files.read(key)
        if len(data) > MAX_INCLUDE_BYTES:
            self.halt(f"{key} is over 2 MB, which no xacro include needs.")
        body = _text(data)
        self.texts.append(body)
        self.read_keys.append(key)
        return body

    def above(self, key: str) -> str | None:
        """An include written from a folder above the main file, as a tool run there resolves it (xacrodoc reads
        ``xacro/utils.xacro`` in ``xacro/robot.xacro`` from the repository root): the nearest such file, else None."""
        folder, _, _ = self.entry.rpartition("/")
        if not folder or not key.startswith(folder + "/"):
            return None
        rest = key[len(folder) + 1:]
        while folder:
            folder, _, _ = folder.rpartition("/")
            found = f"{folder}/{rest}" if folder else rest
            if self.files.has(found):
                return found
        return None

    def tick(self):
        self.evaluations += 1
        if self.evaluations > MAX_EVALUATIONS or self.elapsed() > BUDGET_S:
            self.too_much()

    def load_yaml(self, path: str):
        """xacro.ts parser.loadYaml: a YAML file from the drop, read once, as data only."""
        key = _normalise(re.sub(r"^\./", "", path.replace("\\", "/"), count=1))
        if key is None:
            self.halt(f"it reads {path} with xacro.load_yaml, which is outside what you dropped.")
        if key in self.yamls:
            return self.yamls[key]
        if not self.files.has(key) or (isinstance(self.files, DiskDrop) and not self.files.inside(key)):
            if self.files.has(key):
                self.halt(f"it reads {path} with xacro.load_yaml, which is outside what you dropped.")
            self.halt(f"it reads {key} with xacro.load_yaml, which is not in what you dropped.")
        data = self.files.read(key)
        if len(data) > MAX_YAML_BYTES:
            self.halt(f"{key} is over 2 MB, which no xacro YAML file needs.")
        try:
            value = _parse_yaml(_text(data))
        except _YamlRefused as error:
            self.halt(f"{key} (read with xacro.load_yaml) was not read: {error}")
        self.yamls[key] = value
        return value

    def python_host(self, properties: _PropSet, stack: list) -> _Python:
        def resolve(name: str):
            if name in properties:
                return True, self.unpack(properties[name], properties, stack)
            return False, None

        def load(path: str):
            absolute = re.match(r"[/\\]", path) or re.match(r"[a-zA-Z]+:[/\\]", path)
            return self.load_yaml(path if absolute else self.working + path)

        return _Python(resolve, load, self.tick, self.expressions.functions)

    # -- evaluation -----------------------------------------------------------------------------

    def evaluate_attribute(self, text, properties: _PropSet, final: bool = False):
        stack: list = []
        all_props = _merge(self.global_props, properties)
        try:
            result = self.unpack(text, all_props, stack)
            if final and _is_container(result):
                raise _JSError(_CONTAINER_OUT)
            if final and isinstance(result, str):
                result = re.sub(r"\$\$([({])", lambda m: "$" + m.group(1), result)
            return result
        except BaseException as error:
            if _reraise_plain(error) or not isinstance(error, _JSError):
                raise
            raise _JSError(f'XacroParser: Failed to process expression "{_js_str(text)}". \n' + _message(error)) from None

    def unpack(self, text, properties: _PropSet, stack: list):
        if not isinstance(text, str):
            return text
        if len(text) > MAX_ATTRIBUTE_CHARS and "$" in text:
            # _SPLIT scans to the end of the text from every unclosed $( or ${ (quadratic time)
            raise _JSError(f"an attribute over {MAX_ATTRIBUTE_CHARS} characters with $ in it is not read.")
        tokens = [t for t in _SPLIT.split(text) if t]
        res: list = []
        for match in tokens:
            if not _EVALUABLE.match(match) or match.startswith("$$"):
                res.append(match)
                continue
            if len(match) > MAX_EXPRESSION_CHARS:
                # the dictionary-accessor patterns below scan a run of brackets in quadratic time
                raise _JSError(f"an expression over {MAX_EXPRESSION_CHARS} characters is not read.")
            is_rospack = match.startswith("$(")
            contents = self.unpack(match[2:-1], properties, stack)
            original = contents  # RoboCAD-web: the text before the dictionary-accessor rewrite
            if _DICT_ACCESS.search(_js_str(contents)):
                def accessor(found):
                    splits = re.split(r"[\[\]]+", found.group(0))
                    splits.pop()
                    return f"__read_property__( {','.join(splits)} )"
                contents = _DICT_REPLACE.sub(accessor, contents)
            if is_rospack:
                command = self.unpack(contents, properties, stack)
                if not isinstance(command, str):
                    raise _JSError("command.split is not a function")
                parts = _SPACE_RUN.split(command)
                stem, args = parts[0], parts[1:]
                try:
                    res.append(self.rospack(stem, *args))
                except BaseException as error:
                    if _reraise_plain(error) or not isinstance(error, _JSError):
                        raise
                    raise _JSError(f'XacroParser: Cannot run rospack command "{_js_str(contents)}".\n' + _message(error)) from None
                continue
            if contents in stack:
                raise _JSError(f"XacroParser: Cannot evaluate infinitely recursive expression: {' > '.join(stack)} > {contents}")
            stack.append(contents)
            # Python-style expressions go to the extended engine (xacro_python.ts)
            if isinstance(original, str) and _needs_python(original):
                res.append(self.python_host(properties, stack).evaluate(original))
                stack.pop()
                continue
            container = False
            mapped = []
            for token in _tokenize(contents):
                if _IS_OPERATOR.fullmatch(token) or _is_number(token) or _IS_STRING.fullmatch(token):
                    mapped.append(token)
                elif token in properties or token in _PROTO_NAMES:
                    raw = properties[token] if token in properties else _JSFunction(token, lambda *a: UNDEFINED, allowed=False)
                    arg = self.unpack(raw, properties, stack)
                    if _is_container(arg):
                        container = True
                        mapped.append("null")
                    elif not _is_number(arg) and not _is_object(arg):
                        quoted = _js_str(arg).replace("\\", "\\\\").replace('"', '\\"')
                        mapped.append(f'"{quoted}"')
                    else:
                        mapped.append(arg)
                else:
                    mapped.append(token)
            spaced = []
            for token in mapped:
                shown = _js_str(token)
                if re.match(r"[^0-9.]", shown) and not _OPERATORS.search(shown):
                    spaced.append(f" {shown} ")
                else:
                    spaced.append(token)
            expr = "".join("" if t is None or t is UNDEFINED else _js_str(t) for t in spaced)
            stack.pop()
            if container:  # a name that holds a dict or list: evaluate on the Python path
                stack.append(contents)
                res.append(self.python_host(properties, stack).evaluate(original))
                stack.pop()
                continue
            if _IS_STRING.fullmatch(expr):
                res.append(expr[1:-1])
            elif _is_number(expr):
                res.append(expr)
            else:
                res.append(self.evaluate_expression(_normalize_expression(expr), properties))
        kept = [t for t in res if not (t is None or t is UNDEFINED or (isinstance(t, str) and _trim(t) == ""))]
        if len(kept) != 1 and any(_is_container(t) for t in res):
            raise _JSError(_CONTAINER_OUT)
        if len(kept) == 1:
            return kept[0]
        return "".join("" if t is None or t is UNDEFINED else _js_str(t) for t in res)

    # -- nodes ----------------------------------------------------------------------------------

    @staticmethod
    def remove_end_comments(results: list):
        while results and not isinstance(results[-1], _Element):
            results.pop()

    def process(self, node, properties: _PropSet, macros: dict, results: list):
        if node is None or node is UNDEFINED:
            raise _JSError(f"Cannot read properties of {_js_str(node)} (reading 'nodeType')")
        if not isinstance(node, _Node):
            raise _JSError("node.cloneNode is not a function")
        if type(node) is _Text:
            res = self.clone(node)
            value = self.evaluate_attribute(res.data, properties, True)
            res.data = "" if value is None else _js_str(value)
            results.append(res)
            return
        if not isinstance(node, _Element):
            results.append(self.clone(node))
            return
        tag = node.tag.lower()
        if tag == "xacro:property":
            self.remove_end_comments(results)
            name = node.get_attribute("name")
            if node.has_attribute("value"):
                value = node.get_attribute("value")
            elif node.has_attribute("default"):
                value = node.get_attribute("default")
            else:
                value = [self.deep_clone(child) for child in list(node.child_nodes)]
            scope = node.get_attribute("scope") or "local"
            if scope != "local":
                value = self.evaluate_attribute(value, properties)
            key = _js_str(name)
            if scope == "global":
                self.global_props[key] = value
            elif scope == "parent":
                if properties.parent is None:
                    raise _JSError(f"Cannot set properties of undefined (setting '{key}')")
                properties.parent[key] = value
            else:
                properties[key] = value
            return
        if tag == "xacro:macro":
            self.remove_end_comments(results)
            macro = self.parse_macro(node)
            macros[macro.name] = macro
            return
        if tag == "xacro:insert_block":
            self.remove_end_comments(results)
            name = _js_str(node.get_attribute("name"))
            nodes = properties[name] if name in properties else UNDEFINED
            if isinstance(nodes, str):
                nodes = list(nodes)
            elif not isinstance(nodes, list):
                raise _JSError("nodes is not iterable")
            for child in list(nodes):
                self.process(child, properties, macros, results)
            return
        if tag in ("xacro:if", "xacro:unless"):
            self.remove_end_comments(results)
            value = self.evaluate_attribute(node.get_attribute("value"), properties, True)
            number = _parse_float(value)
            if not math.isnan(number):
                flag = number != 0
            elif value == "true" or value == "false":
                flag = value == "true"
            else:
                flag = value
            if tag == "xacro:unless":
                flag = not _truthy(flag)
            if _truthy(flag):
                for child in list(node.child_nodes):
                    self.process(child, properties, macros, results)
            return
        if tag == "xacro:include":
            self.remove_end_comments(results)
            if node.has_attribute("ns"):
                raise _JSError("XacroParser: xacro:include name spaces not supported.")
            filename = _js_str(self.evaluate_attribute(node.get_attribute("filename"), properties, True))
            absolute = re.match(r"[/\\]", filename) or re.match(r"[a-zA-Z]+:[/\\]", filename)
            path = filename if absolute else self.working + filename
            previous = self.working
            self.working = _url_base(path)
            content = self.load_include(path)
            # xmlns:* on the included file's root (Drake's iiwa14.xacro declares xmlns:drake there): xacro
            # keeps those declarations on the output root, or a drake:gear_ratio tag has an unbound prefix.
            for key, value in list(content.document_element.attributes):
                if key.startswith("xmlns:") and key != "xmlns:xacro":
                    self.included_ns.setdefault(key, value)
            for child in list(content.document_element.child_nodes):
                self.process(child, properties, macros, results)
            self.working = previous
            return
        if tag == "xacro:arg":
            name = node.get_attribute("name")
            # the first declaration wins, as in ROS xacro (an included kit's default="" does not undo the
            # including file's default="arm/": HEBI rosie.urdf.xacro, 14 Dec 2026)
            if _js_str(name) not in self.argument_defaults:
                self.argument_defaults[_js_str(name)] = self.evaluate_attribute(node.get_attribute("default"), properties, True)
            return
        if tag in ("xacro:attribute", "xacro:element"):
            raise _JSError(f"XacroParser: {tag} tags not supported.")
        if tag.startswith("xacro:") or (tag in macros and tag not in URDF_ELEMENTS):
            self.remove_end_comments(results)
            self.evaluate_macro(node, properties, macros, results)
            return
        res = self.clone(node)
        for pair in list(res.attributes):
            value = self.evaluate_attribute(pair[1], properties, True)
            res.set_attribute(pair[0], _js_str(value))
        children: list = []
        for child in list(node.child_nodes):
            self.process(child, properties, macros, children)
        res.child_nodes.extend(children)
        results.append(res)

    def load_include(self, path: str) -> _Document:
        try:
            text = self.file_contents(path)
        except BaseException as error:
            if _reraise_plain(error) or not isinstance(error, _JSError):
                raise
            raise _JSError(f"XacroParser: Could not load included file: {path}") from None
        doc = _parse_xml(text)
        if doc is None or doc.document_element is None:
            key = _normalise(re.sub(r"^\./", "", path.replace("\\", "/"), count=1)) or path
            self.halt(f"{key} is not well-formed XML.")
        return doc

    def parse_macro(self, node: _Element) -> _Macro:
        name = node.get_attribute("name")
        if name is None:
            raise _JSError("Cannot read properties of null (reading 'replace')")
        name = re.sub(r"^xacro:", "", name, count=1)
        params = node.get_attribute("params")
        inputs: dict = {}
        if params:
            found = [m.group(0) for m in re.finditer(r"[^" + re.escape(_JS_SPACE) + r"']+('[^']*')?", _trim(params))]
            if not found:
                raise _JSError("Cannot read properties of null (reading 'map')")
            for text in found:
                param = self.parse_param(text)
                inputs[param["name"]] = param
        return _Macro(name, self.deep_clone(node), inputs)

    @staticmethod
    def parse_param(text: str) -> dict:
        if text.startswith("**"):
            kind = "MULTI_BLOCK"
        elif text.startswith("*"):
            kind = "BLOCK"
        else:
            kind = "PARAM"
        text = re.sub(r"^\*{1,2}", "", text, count=1)
        if re.search(r":?=", text):
            parts = re.split(r":?=", text)
            name = parts[0]
            default = parts[1] if len(parts) > 1 else UNDEFINED
            shown = _js_str(default)
            if re.match(r"\^", shown) or "|" in shown:
                raise _JSError(f"XacroParser: ROS Jade pass-through notation not supported in macro defaults: {shown}")
            if shown.startswith("'") and shown.endswith("'"):
                default = _substring(shown, 1, len(shown) - 1)
            return {"type": kind, "name": name, "def": default}
        return {"type": kind, "name": text, "def": None}

    def evaluate_macro(self, node: _Element, properties: _PropSet, macros: dict, results: list):
        name = re.sub(r"^xacro:", "", node.tag, count=1)
        macro = macros.get(name)
        if not isinstance(macro, _Macro):
            raise _JSError(f'XacroParser: Cannot find macro "{name}"')
        outer_props, outer_macros = properties, macros
        properties = _new_scope(properties)
        macros = _merge(macros)
        children: list = []
        for child in node.children:
            self.process(child, outer_props, outer_macros, children)
        children = [child for child in children if isinstance(child, _Element)]
        blocks = 0
        for key, param in macro.params.items():
            if node.has_attribute(key):
                properties[key] = self.evaluate_attribute(node.get_attribute(key), outer_props)
            elif param["type"] == "BLOCK":
                properties[key] = [children[blocks] if blocks < len(children) else UNDEFINED]
                blocks += 1
            elif param["type"] == "MULTI_BLOCK":
                named = [child for child in children if child.tag == key]
                if not named:
                    raise _JSError("Cannot read properties of undefined (reading 'childNodes')")
                properties[key] = list(named[0].child_nodes)
            else:
                properties[key] = self.evaluate_attribute(param["def"], outer_props)
            properties[key] = _bool_literal(properties[key])
        for child in list(macro.node.child_nodes):
            nodes: list = []
            self.process(child, properties, macros, nodes)
            results.extend(nodes)

    def parse(self, source: str) -> _Document:
        working = _dir_of(self.entry)
        self.working = working + ("/" if working and not re.search(r"[\\/]$", working) else "")
        content = _parse_xml(source)
        result = self.clone(content)
        for child in content.children:
            out: list = []
            self.process(child, self.global_props, self.global_macros, out)
            if not out:
                raise _JSError("Cannot read properties of undefined (reading 'removeAttribute')")
            root = out[0]
            if isinstance(root, _Element):
                root.remove_attribute("xmlns:xacro")
                for key, value in self.included_ns.items():
                    if not root.has_attribute(key):
                        root.set_attribute(key, value)
            result.child_nodes.append(root)
        return result


def expand_files(files, entry: str, *, packages: dict[str, str] | None = None) -> Expanded:
    """Expand one xacro file of a drop (``MemoryDrop`` or ``DiskDrop``) into URDF text, as the
    browser's ``expandXacro`` does. Raises ``XacroRefused`` with the browser's reason. ``packages``
    (name -> folder in the drop) replaces the package.xml lookup when given."""
    if not files.has(entry):
        raise XacroRefused(f"{entry} is not in the drop.")
    source = _text(files.read(entry))
    if _parse_xml(source) is None:
        raise XacroRefused(f"{_base_of(entry)} is not well-formed XML.")
    run = _Expansion(files, entry, packages)
    run.texts.append(source)
    run.read_keys.append(entry)
    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(max(limit, 20_000))
    try:
        doc = run.parse(source)
    except _Halt:
        raise XacroRefused(run.stop or "the xacro could not be expanded.") from None
    except RecursionError:
        if run.stop is None:
            run.stop = "the expansion did not finish (a macro or include that repeats without end, or far more output than a robot needs)."
        raise XacroRefused(run.stop) from None
    except _JSError as error:
        if run.stop:
            raise XacroRefused(run.stop) from None
        message = error.message
        if run.runaway or re.search(r"call stack|too much recursion", message, re.I):
            raise XacroRefused("the expansion did not finish (a macro or include that repeats without end, or far more output than a robot needs).") from None
        lines = [line for line in re.sub(r"XacroParser:" + _S + "*", "", message).split("\n") if line]
        last = lines[-1] if lines else message
        raise XacroRefused(f"the xacro could not be expanded: {last}") from None
    finally:
        sys.setrecursionlimit(limit)
    if run.stop:
        raise XacroRefused(run.stop)

    root = doc.document_element
    if root is None or root.tag != "robot":
        raise XacroRefused("the expanded file has no <robot> root.")
    parts: list[str] = []
    _serialize(doc, parts)
    urdf = "".join(parts)
    body = re.sub(r"<!--[\s\S]*?-->", "", urdf)
    if "<xacro:" in body or "${" in body or "$(" in body:
        raise XacroRefused("part of the xacro was left unexpanded, so the file was not checked.")

    notes: list[str] = []
    defaults: dict[str, str] = {}
    pattern = re.compile(r"<xacro:arg" + _S + r"[^>]*?name" + _S + r"*=" + _S + r"*[\"']([^\"']+)[\"'][^>]*?default" + _S + r"*=" + _S + r"*[\"']([^\"']*)[\"']")
    for text in run.texts:
        for match in pattern.finditer(text):
            defaults.setdefault(match.group(1), match.group(2))
    for name in sorted(run.args_used, key=lambda n: n.encode("utf-16-be")):
        if name in defaults:
            notes.append(f"arg {name} = {defaults[name]} (its default; the browser has no launch arguments)")

    for key in sorted(run.yamls, key=lambda k: k.encode("utf-16-be")):
        notes.append(f"values read from {key} (xacro.load_yaml)")

    def count(tag: str) -> int:
        return sum(1 for child in root.children if child.tag.split(":")[-1] == tag)

    if count("gazebo"):
        notes.append(f"{count('gazebo')} <gazebo> block(s): simulator settings, not checked")
    if count("transmission"):
        notes.append(f"{count('transmission')} <transmission> block(s): not checked")
    return Expanded(urdf=urdf, notes=notes, packages=dict(run.used), root=getattr(files, "root", None),
                    sources=list(dict.fromkeys(run.read_keys)))


# ================================================================================================
# Files on disk

def default_root(path: str | Path) -> Path:
    """The folder ``$(find)`` searches when none is given: the repository holding the file (the
    nearest folder above it with ``.git``), else the folder above the nearest ROS package (a folder
    with ``package.xml``), else the file's own folder. A home folder kept in git is not taken as the
    repository (nor anything above it)."""
    start = Path(path).resolve().parent
    try:
        home = Path.home().resolve()
    except (OSError, RuntimeError):
        home = None
    for folder in [start, *start.parents]:
        if home is not None and (folder == home or folder in home.parents):
            break
        if (folder / ".git").exists():
            return folder
    for folder in [start, *start.parents]:
        if (folder / "package.xml").is_file():
            return folder.parent
    return start


def expand_detail(path: str | Path, *, package_roots: dict[str, Path] | None = None, root: str | Path | None = None,
                  drop: DiskDrop | None = None) -> Expanded:
    """Expand a xacro file on disk. ``root`` is the drop (see ``default_root``); ``package_roots``
    names package folders for ``$(find)`` beyond the ``package.xml`` files under it (each must be
    inside the drop)."""
    entry_path = Path(path).resolve()
    if drop is None:
        drop = DiskDrop(root if root is not None else default_root(entry_path))
    if not entry_path.is_relative_to(drop.root):
        raise ValueError(f"{path} is not inside the folder {drop.root}")
    entry = entry_path.relative_to(drop.root).as_posix()
    packages = None
    if package_roots:
        packages = find_packages(drop)
        for name, folder in package_roots.items():
            folder = Path(folder).resolve()
            if not folder.is_relative_to(drop.root):
                raise ValueError(f"package {name} at {folder} is not inside the folder {drop.root}")
            packages[name] = folder.relative_to(drop.root).as_posix()
    return expand_files(drop, entry, packages=packages)


def expand(path: str | Path, *, package_roots: dict[str, Path] | None = None, root: str | Path | None = None) -> str:
    """The URDF text a xacro file on disk expands to, exactly as the browser expands it. Raises
    ``XacroRefused(reason)`` with the browser's reason when it cannot be expanded."""
    return expand_detail(path, package_roots=package_roots, root=root).urdf
