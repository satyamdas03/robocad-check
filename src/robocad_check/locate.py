"""Point each finding at a line: the ``<link>`` / ``<joint>`` / ``<body>`` element it names.

The XML readers keep no line numbers, so this scans the text for the opening tag that carries the
name. A name that cannot be found points at line 1. Each check stores names in its own shape, so a
per-check table says where to look in ``measured``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Target:
    kind: str  # "link" | "joint" | "mesh" | "file" | "line" (name is the line number)
    name: str


def _names(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [item for item in value if isinstance(item, str)]
    return []


def _field(rows, key: str) -> list[str]:
    out: list[str] = []
    for row in rows or []:
        if isinstance(row, dict) and isinstance(row.get(key), str):
            out.append(row[key])
    return out


def targets(row: dict) -> list[Target]:
    """Which links / joints / meshes a non-passing row is about. Exempt lists are not findings."""
    m = row.get("measured") or {}
    check = row.get("id")
    link = lambda names: [Target("link", n) for n in names]  # noqa: E731
    joint = lambda names: [Target("joint", n) for n in names]  # noqa: E731
    table = {
        "mesh_missing": lambda: [Target("mesh", n) for n in _names(m.get("missing"))],
        "mesh_path_unsafe": lambda: [Target("mesh", n) for n in _field(m.get("rejected"), "mesh")],
        "mesh_package_unresolved": lambda: [Target("mesh", n) for n in _field(m.get("unresolved"), "mesh")],
        "mass_nonpositive": lambda: link(_names(m.get("nonpositive"))),
        "mass_tiny": lambda: link(_names(m.get("under_1g"))),
        "inertia_pd": lambda: link(_names(m.get("not_positive_definite"))),
        "inertia_triangle": lambda: link(_names(m.get("violations"))),
        "inertia_units": lambda: link(_field(m.get("outside"), "link")),
        "inertia_zeroish": lambda: link(_names(m.get("under_1e-9"))),
        "com_outside": lambda: link(_field(m.get("outside"), "link")),
        "mesh_scale": lambda: link(_field(m.get("suspects"), "link")),
        "axis_invalid": lambda: joint(_names(m.get("zero_axis")) + _field(m.get("not_unit"), "joint")),
        "limits": lambda: joint(_names(m.get("missing")) + _names(m.get("inverted")) + _names(m.get("placeholder"))),
        "effort_velocity": lambda: joint(_names(m.get("joints"))),
        "tree": lambda: link(_names(m.get("duplicates")) + _names(m.get("cycles")) + (_names(m.get("roots")) if len(_names(m.get("roots"))) > 1 else []))
        + joint(_names(m.get("unresolved_joint_ends"))),
        "inertia_too_large": lambda: link(_field(m.get("too_large"), "link")),
        "inertia_repeated": lambda: link([n for g in m.get("groups") or [] if isinstance(g, dict) for n in _names(g.get("links"))]),
        "inertial_missing": lambda: link(_names(m.get("missing"))),
        "rest_outside_limits": lambda: joint(_field(m.get("outside"), "joint")),
        "mass_ratio": lambda: joint(_field(m.get("pairs"), "joint")),
        "limits_zero_range": lambda: joint(_names(m.get("joints"))),
        "inertia_placeholder": lambda: link(_names(m.get("zero_mass_tensor")) + _field(m.get("round_placeholder"), "link") + _field(m.get("below_floor"), "link")),
        "name_chars": lambda: [Target(f["kind"], f["name"]) for f in m.get("bad_names") or []
                               if isinstance(f, dict) and f.get("kind") in ("link", "joint") and isinstance(f.get("name"), str)],
        "inertia_mirror": lambda: link([n for f in m.get("flagged") or [] if isinstance(f, dict) for n in _names([f.get("left"), f.get("right")])]),
        "inertia_frame": lambda: link(_field(m.get("links"), "link")),
        "collision_duplicate": lambda: link(_field(m.get("duplicates"), "link")),
        "range_units": lambda: joint(_field(m.get("suspects"), "joint")),
        "config_limits": lambda: joint(_field(m.get("differ"), "joint")),
        # The strict parser's own line in the model file; an included file's problem points at line 1.
        "xml_strict": lambda: [Target("line", str(f["line"])) for f in m.get("files") or []
                               if isinstance(f, dict) and f.get("main") and isinstance(f.get("line"), int)],
    }
    found = table.get(check, lambda: [])()
    unique: list[Target] = []
    for target in found:
        if target not in unique:
            unique.append(target)
    return unique


class LineIndex:
    """Line of the opening tag for each (tag, name) and of each quoted attribute value."""

    def __init__(self, text: str, fmt: str):
        self.text = text
        self.fmt = fmt
        self._starts = [0]
        for match in re.finditer("\n", text):
            self._starts.append(match.end())
        self._elements: dict[tuple[str, str], int] = {}
        for match in re.finditer(r"<\s*(link|joint|body)\b([^>]*)>", text):
            name = re.search(r"""\bname\s*=\s*(["'])(.*?)\1""", match.group(2))
            if name:
                self._elements.setdefault((match.group(1), name.group(2)), self.line_of(match.start()))

    def line_of(self, offset: int) -> int:
        lo, hi = 0, len(self._starts) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self._starts[mid] <= offset:
                lo = mid
            else:
                hi = mid - 1
        return lo + 1

    def find(self, target: Target) -> int:
        if target.kind == "line":
            return int(target.name) if target.name.isdigit() and int(target.name) > 0 else 1
        if target.kind == "link":
            tag = "body" if self.fmt == "mjcf" else "link"
            return self._elements.get((tag, target.name), 1)
        if target.kind == "joint":
            return self._elements.get(("joint", target.name), 1)
        if target.kind == "mesh":
            for quote in ('"', "'"):
                index = self.text.find(f"{quote}{target.name}{quote}")
                if index >= 0:
                    return self.line_of(index)
        return 1
