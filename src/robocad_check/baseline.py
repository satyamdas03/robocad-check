"""Baseline: a committed file of known findings, so a run fails only on new ones.

A finding is one (file, check, element, status): the element is the ``<link>``, ``<joint>`` or
``<body>`` a fail or warn row points at (kind + name), or the whole file. Line numbers and measured
values are not part of it, so moving lines or nudging a number does not make a finding new; a warn
that becomes a fail does.

File format (``--write-baseline``), sorted so it diffs cleanly::

    {"tool": "robocad-check", "format": 1,
     "findings": [{"path": "...", "check": "...", "kind": "link", "name": "arm", "status": "fail"}]}
"""
from __future__ import annotations

import json
from pathlib import Path

FORMAT = 1
FINDING = ("fail", "warn")
FIELDS = ("path", "check", "kind", "name", "status")


class BaselineError(ValueError):
    pass


def _key(path: str, row: dict, location: dict) -> tuple[str, str, str, str, str]:
    kind = str(location.get("kind") or "file")
    name = "" if kind in ("file", "line") else str(location.get("name") or "")  # a line number moves: not part of the key
    return (path, str(row.get("id")), kind, name, str(row["status"]))


def keys(path: str, row: dict) -> list[tuple[str, str, str, str, str]]:
    """The findings one row stands for: one per element it points at."""
    if row.get("status") not in FINDING:
        return []
    out = []
    for location in row.get("locations") or [{"kind": "file", "name": ""}]:
        key = _key(path, row, location)
        if key not in out:
            out.append(key)
    return out


def collect(files) -> list[tuple]:
    found = {key for item in files if item.status == "checked" for row in item.rows for key in keys(item.path, row)}
    return sorted(found)


def dumps(files) -> str:
    findings = [dict(zip(FIELDS, key)) for key in collect(files)]
    return json.dumps({"tool": "robocad-check", "format": FORMAT, "findings": findings}, indent=2, ensure_ascii=False) + "\n"


def load(path: Path) -> set[tuple]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise BaselineError(f"cannot read the baseline: {exc.strerror or exc}") from None
    except ValueError as exc:
        raise BaselineError(f"the baseline is not JSON: {exc}") from None
    if not isinstance(data, dict) or data.get("format") != FORMAT or not isinstance(data.get("findings"), list):
        raise BaselineError(f"the baseline is not a robocad-check baseline (format {FORMAT})")
    out = set()
    for entry in data["findings"]:
        if not isinstance(entry, dict) or not all(isinstance(entry.get(f), str) for f in FIELDS):
            raise BaselineError(f"a baseline entry needs the string fields {', '.join(FIELDS)}: {entry!r}")
        out.add(tuple(entry[f] for f in FIELDS))
    return out


def apply(files, known: set[tuple], scope: set[str] | None = None) -> dict:
    """Mark each fail/warn row ``baseline: new | unchanged`` (unchanged only when every element it
    points at is known), and each of its locations. Counts cover the files in ``scope`` (default:
    all); known findings in those files that no longer occur come back as ``fixed``. Files outside
    the scope (not selected in a changed-only run) are never called fixed."""
    seen: set[tuple] = set()
    new = unchanged = 0
    for item in files:
        if item.status != "checked":
            continue
        counted = scope is None or item.path in scope
        for row in item.rows:
            row_keys = keys(item.path, row)
            if not row_keys:
                continue
            seen.update(row_keys)
            for location in row.get("locations") or []:
                location["baseline"] = "unchanged" if _key(item.path, row, location) in known else "new"
            row["baseline"] = "unchanged" if all(key in known for key in row_keys) else "new"
            if counted:
                new += row["baseline"] == "new"
                unchanged += row["baseline"] == "unchanged"
    checked = {item.path for item in files if item.status == "checked" and (scope is None or item.path in scope)}
    fixed = sorted(key for key in known - seen if key[0] in checked)
    return {"new": new, "unchanged": unchanged, "fixed": [dict(zip(FIELDS, key)) for key in fixed]}
