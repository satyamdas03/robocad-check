"""``robocad-check maker-values``: a URDF or MJCF against RoboCAD's built-in table of maker-published values.

The comparison is ``datasheet_mismatch`` (vendored): URDF joint ``effort``/``velocity`` and MJCF actuator
``forcerange`` against a servo's stall torque and no-load speed, or an arm maker's joint maximum. Each row
of the table cites its source URL and the date it was read.

Nothing is guessed. A joint is compared only when exactly one group in the table can apply to it: named
with ``--map JOINT=GROUP`` or ``--group GROUP``, or found by name in the file when only one group matches.
When the file names a servo the table lists at more than one voltage (the SO-101's STS3215 is listed at
7.4 V and 12 V), the torque and speed depend on a voltage the file does not state, so every joint is
refused and the summary says how to name the group.

Exit codes: 0 no mismatch, with at least one value compared; 1 at least one mismatch; 2 bad usage, an unreadable
file, or nothing compared (0.1.28: a file refused on every joint used to exit 0).
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from defusedxml import ElementTree as DET

from robocad_check._vendor import datasheet_mismatch as dm
from robocad_check._vendor import maker_values as mv

AMBIGUOUS = "no mapping; name match ambiguous ("
NO_NAME = "no mapping; no servo or arm name in the file."
URDF_SUFFIXES = (".urdf",)
MJCF_SUFFIXES = (".xml", ".mjcf")


class UsageError(ValueError):
    """Bad arguments: the message is shown as is, and the exit code is 2."""


def load_table(overrides: str | None = None) -> mv.Table:
    return mv.load_table(Path(overrides) if overrides else None)


def groups(table: mv.Table) -> list[str]:
    return sorted({row.group for row in table.rows.values()})


def group_lines(table: mv.Table) -> list[str]:
    """One line per group: its name, the quantities it has, and the maker and model of its first row."""
    lines = []
    for group in groups(table):
        rows = table.for_group(group)
        quantities = ", ".join(sorted({row.quantity for row in rows}))
        lines.append(f"{group}  {quantities}  {rows[0].vendor}: {rows[0].model}")
    return lines


def parse_map(entries: list[str], table: mv.Table) -> dict:
    """``JOINT=GROUP`` or ``JOINT=GROUP:KEY`` entries as a ``datasheet_mismatch`` mapping."""
    mapping: dict = {}
    known = set(groups(table))
    for entry in entries:
        target, sep, spec = entry.partition("=")
        if not sep or not target or not spec:
            raise UsageError(f"--map wants JOINT=GROUP or JOINT=GROUP:KEY, got {entry!r}")
        group, _, key = spec.partition(":")
        if group not in known:
            raise UsageError(f"no group {group!r} in the table; robocad-check maker-values --groups lists them")
        mapping[target] = {"group": group, "key": key} if key else group
    return mapping


def _kind(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in URDF_SUFFIXES:
        return "urdf"
    if suffix in MJCF_SUFFIXES:
        return "mjcf"
    raise UsageError(f"{path.name}: maker-values reads a .urdf or an MJCF .xml file")


def targets(path: Path) -> list[str]:
    """What ``datasheet_mismatch`` compares in this file: revolute joints with a limit, or MJCF actuators."""
    root = DET.fromstring(path.read_text(encoding="utf-8"))
    if _kind(path) == "urdf":
        return [j.get("name") or "<unnamed>" for j in root.findall("joint")
                if j.get("type") in dm.REVOLUTE and j.find("limit") is not None]
    actuator = root.find("actuator")
    return [a.get("joint") or a.get("name") or "<unnamed>" for a in (list(actuator) if actuator is not None else [])]


def refusal(findings: list[dm.Finding], table: mv.Table) -> str | None:
    """One plain sentence for the refusals that come from not knowing which group applies; None otherwise."""
    notes = [f.note for f in findings if f.status == "refused"]
    ambiguous = next((n for n in notes if n.startswith(AMBIGUOUS)), None)
    if ambiguous:
        names = ambiguous[len(AMBIGUOUS):].split(")", 1)[0]
        voltages = {row.voltage for g in names.split(", ") for row in table.for_group(g) if row.voltage is not None}
        why = (", because a servo's torque and speed depend on its voltage, which the file does not state"
               if len(voltages) > 1 else "")
        options = ", ".join(f"--group {g}" for g in names.split(", "))
        return (f"Refused: the file names more than one group in the table ({names}), and the check does not pick "
                f"one{why}. Name one: {options}, or --map JOINT=GROUP for each joint.")
    if any(n == NO_NAME for n in notes):
        return ("Refused: the file names no servo or arm in the table, so there is nothing to compare it with. "
                "Name the group: --group GROUP, or --map JOINT=GROUP for each joint.")
    return None


def check(path: Path, table: mv.Table, mapping: dict | None = None, group: str | None = None) -> dict:
    """The findings for one file, a refusal sentence when no group could be chosen, and the exit code."""
    path = Path(path)
    kind = _kind(path)
    explicit = dict(mapping or {})
    mapping = dict(explicit)
    if group is not None:
        if group not in set(groups(table)):
            raise UsageError(f"no group {group!r} in the table; robocad-check maker-values --groups lists them")
        for target in targets(path):
            mapping.setdefault(target, group)  # an explicit --map entry wins over --group
    run = dm.check_urdf if kind == "urdf" else dm.check_mjcf
    findings = run(path, table, mapping or None)
    # check_mjcf also compares the mass of any body whose name is in the mapping; --group maps joint
    # names only, so a body that shares a joint's name is compared only when --map named it
    findings = [f for f in findings if f.quantity != "mass" or f.target in explicit]
    counts = {status: sum(f.status == status for f in findings) for status in ("pass", "mismatch", "refused")}
    return {
        "file": path.name,
        "counts": counts,
        "findings": [asdict(f) for f in findings],
        "refusal": refusal(findings, table),
        "exit_code": 1 if counts["mismatch"] else (0 if counts["pass"] else 2),
    }


def lines(result: dict) -> list[str]:
    counts = result["counts"]
    out = []
    if not counts["pass"] and not counts["mismatch"]:
        why = "" if result["findings"] else (
            f" {result['file']} has no revolute joint with a limit." if _kind(Path(result["file"])) == "urdf" else
            f" {result['file']} has no actuator with a force limit to read.")
        out.append(f"Not compared: no value in {result['file']} was checked against a maker value. This is not a pass.{why}")
    out += [f"model {result['file']}: {len(result['findings'])} findings: {counts['pass']} pass, "
           f"{counts['mismatch']} mismatch, {counts['refused']} refused"]
    for f in result["findings"]:
        head = f"{f['status']:<8} {f['target']:<8} {f['quantity']:<9}"
        if f["status"] == "refused":
            out.append(f"{head} {f['note']}")
            continue
        out.append(f"{head} file {f['file_value']:.6g}, maker {f['maker_value']:.6g} ({f['maker_id']}), "
                   f"ratio {f['ratio']:.3f}, tolerance {f['tolerance']:.2%}")
        if f["fix"]:
            out.append(f"         fix: {f['fix']}")
    if result["refusal"]:
        out.append(result["refusal"])
    out.append(f"exit {result['exit_code']}")
    return out
