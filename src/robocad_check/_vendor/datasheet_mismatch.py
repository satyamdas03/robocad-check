"""datasheet_mismatch: a robot file's joint and actuator limits and link masses against maker values.

Checks (each file target gets one finding per quantity, or a refusal):

* URDF revolute/continuous joints: ``limit effort`` against the maker's stall or joint-max torque, and
  ``limit velocity`` against the maker's no-load or joint-max speed.
* MJCF ``<actuator>`` children: the symmetric ``forcerange`` against the maker's torque.
* MJCF ``<body>`` with a mapped name: its ``<inertial mass>`` against the maker's link mass.

Matching a target to maker rows:

* An explicit mapping (``{target: group}`` or ``{target: {group, key}}``) always wins.
* Without a mapping, the file name and text are searched for each group's match tokens. Exactly one
  candidate group is used. Zero or several candidates is a refusal that says which were ambiguous.
  This is a name match only; the file's own values are never used to pick a row.

Tolerance is the precision the maker printed (half of the last printed digit, relative). A finding
passes when file/maker is inside that tolerance. Ratio is file / maker.

Maker values are stall torque (not rated or continuous), the maker's no-load speed at the named voltage,
or the maker's maximum joint value. The check assumes the servo drives the joint directly; a gear between
them needs an explicit mapping that names the group, not a name match.

Not in the table, so not checked: Unitree Go2 (peak torque is published for the largest motor only, not
per joint), UR per-joint torque (not on the datasheet pages read), xArm7 per-joint speed beyond the series
row.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

from defusedxml import ElementTree as DET

from robocad_check._vendor.maker_values import Row, Table

REVOLUTE = ("revolute", "continuous")
TOLERANCE_FLOOR = 0.0


@dataclass
class Finding:
    file: str
    target: str
    quantity: str  # "torque" | "velocity" | "mass"
    attr: str  # "effort" | "velocity" | "forcerange" | "mass"
    status: str  # "pass" | "mismatch" | "refused"
    note: str
    file_value: float | None = None
    maker_id: str | None = None
    maker_value: float | None = None  # SI
    ratio: float | None = None  # file / maker
    tolerance: float | None = None
    source_url: str | None = None
    retrieved: str | None = None
    fix: str | None = None


@dataclass(frozen=True)
class _Spec:
    group: str
    key: str | None


# ------------------------------------------------------------------------------------------ matching

def normalise_spec(spec) -> _Spec:
    if isinstance(spec, str):
        return _Spec(group=spec, key=None)
    if isinstance(spec, dict) and spec.get("group"):
        key = spec.get("key")
        return _Spec(group=str(spec["group"]), key=(str(key) if key not in (None, "") else None))
    raise ValueError(f"mapping entry must be a group name or {{group, key}}, got {spec!r}")


def candidate_groups(haystack: str, table: Table) -> list[str]:
    text = haystack.lower()
    return sorted({row.group for row in table.rows.values() if any(tok and tok in text for tok in row.match)})


def _spec_for(target: str, mapping: dict | None, candidates: list[str]) -> tuple[_Spec | None, str]:
    if mapping and target in mapping:
        return normalise_spec(mapping[target]), ""
    if len(candidates) == 1:
        return _Spec(group=candidates[0], key=None), f"matched by name to {candidates[0]}. "
    if len(candidates) > 1:
        return None, f"no mapping; name match ambiguous ({', '.join(candidates)}). "
    return None, "no mapping; no servo or arm name in the file. "


def _resolve(table: Table, spec: _Spec, quantity: str, target: str) -> tuple[Row | None, str]:
    rows = [row for row in table.for_group(spec.group) if row.quantity == quantity]
    if not rows:
        return None, f"group {spec.group} has no {quantity} value. "
    keyed = any(row.key is not None for row in rows)
    key = spec.key
    if key is None and keyed:
        key = target  # a keyed group (per joint or link) is matched by the target's own name
    if key is not None:
        rows = [row for row in rows if row.key == key]
    else:
        rows = [row for row in rows if row.key is None]
    if not rows:
        return None, f"group {spec.group} has no {quantity} value for {target!r}. "
    if len(rows) > 1:
        return None, f"group {spec.group} has several {quantity} values; name a key. "
    return rows[0], ""


# ------------------------------------------------------------------------------------------ findings

def _fix_sentence(target: str, attr: str, file_value: float, row: Row, new_value: float) -> str:
    when = f" at {row.voltage:g} V" if row.voltage is not None else ""
    if row.basis == "stall":
        what = f"maker stall torque{when}"
    elif row.basis == "no_load":
        what = f"maker no-load speed{when}"
    elif row.basis == "joint_max":
        what = "maker maximum joint value"
    else:
        what = "maker link mass (DH table)"
    unit = {"effort": "N.m", "forcerange": "N.m", "velocity": "rad/s", "mass": "kg"}[attr]
    label = "forcerange +/-" if attr == "forcerange" else f"{attr} "
    return (f"{target}: {label}{file_value:.6g} -> {new_value:.7g} {unit} "
            f"({what}, {row.model}). Source: {row.source_url} (retrieved {row.retrieved.isoformat()}).")


def _compare(file: str, target: str, quantity: str, attr: str, file_value: float | None,
             spec: _Spec | None, why: str, table: Table) -> Finding:
    if spec is None:
        return Finding(file, target, quantity, attr, "refused", why.strip())
    row, reason = _resolve(table, spec, quantity, target)
    if row is None:
        return Finding(file, target, quantity, attr, "refused", (why + reason).strip())
    if file_value is None:
        return Finding(file, target, quantity, attr, "refused", (why + f"file has no {attr}. ").strip())
    ratio = file_value / row.si
    tolerance = max(row.rel_precision, TOLERANCE_FLOOR)
    passed = abs(ratio - 1.0) <= tolerance
    note = (why + (row.note or "")).strip()
    finding = Finding(
        file=file, target=target, quantity=quantity, attr=attr,
        status="pass" if passed else "mismatch", note=note,
        file_value=file_value, maker_id=row.id, maker_value=row.si, ratio=ratio,
        tolerance=tolerance, source_url=row.source_url, retrieved=row.retrieved.isoformat(),
    )
    if not passed:
        finding.fix = _fix_sentence(target, attr, file_value, row, row.si)
    return finding


def _attr_value(text: str | None) -> float | None:
    if text is None:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def check_urdf(path: Path | str, table: Table, mapping: dict | None = None) -> list[Finding]:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    root = DET.fromstring(text)
    candidates = candidate_groups(path.name + " " + text, table)
    findings: list[Finding] = []
    for joint in root.findall("joint"):
        if joint.get("type") not in REVOLUTE:
            continue
        name = joint.get("name") or "<unnamed>"
        limit = joint.find("limit")
        if limit is None:
            continue
        spec, why = _spec_for(name, mapping, candidates)
        findings.append(_compare(path.name, name, "torque", "effort",
                                 _attr_value(limit.get("effort")), spec, why, table))
        findings.append(_compare(path.name, name, "velocity", "velocity",
                                 _attr_value(limit.get("velocity")), spec, why, table))
    return findings


def _default_classes(root) -> dict[str, dict[str, str]]:
    """Effective attributes of each MJCF default class, with parent classes merged in.

    The top-level <default> (no class name) is "main"; an actuator with no class uses "main".
    """
    classes: dict[str, dict[str, str]] = {}

    def walk(node, inherited: dict[str, str], fallback: str | None) -> None:
        name = node.get("class") or fallback
        merged = dict(inherited)
        for child in node:
            if child.tag != "default":
                merged.update(child.attrib)
        if name:
            classes[name] = merged
        for child in node:
            if child.tag == "default":
                walk(child, merged, None)

    for top in root.findall("default"):
        walk(top, {}, "main")
    return classes


def check_mjcf(path: Path | str, table: Table, mapping: dict | None = None) -> list[Finding]:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    root = DET.fromstring(text)
    candidates = candidate_groups(path.name + " " + text, table)
    findings: list[Finding] = []
    actuator = root.find("actuator")
    classes = _default_classes(root)
    for act in list(actuator) if actuator is not None else []:
        target = act.get("joint") or act.get("name") or "<unnamed>"
        attrs = dict(classes.get(act.get("class") or "main", {}))
        attrs.update(act.attrib)  # the element's own attributes win over its class
        fr = attrs.get("forcerange")
        value = None
        if fr:
            try:
                value = max(abs(float(part)) for part in fr.split())
            except ValueError:
                value = None
        spec, why = _spec_for(target, mapping, candidates)
        findings.append(_compare(path.name, target, "torque", "forcerange", value, spec, why, table))
    if mapping:
        for body in root.iter("body"):
            name = body.get("name")
            if not name or name not in mapping:
                continue
            inertial = body.find("inertial")
            mass = _attr_value(inertial.get("mass")) if inertial is not None else None
            spec = normalise_spec(mapping[name])
            findings.append(_compare(path.name, name, "mass", "mass", mass, spec, "", table))
    return findings


# ------------------------------------------------------------------------------------------ corrected files

def _format(value: float) -> str:
    return f"{value:.7g}"


def corrected_urdf(path: Path | str, table: Table, mapping: dict | None = None) -> str:
    """The URDF with each mismatched effort or velocity set to the maker value. Other content is kept."""
    path = Path(path)
    new = {(f.target, f.attr): f.maker_value for f in check_urdf(path, table, mapping)
           if f.status == "mismatch"}
    root = DET.fromstring(path.read_text(encoding="utf-8"))
    for joint in root.findall("joint"):
        limit = joint.find("limit")
        name = joint.get("name")
        if limit is None:
            continue
        for attr in ("effort", "velocity"):
            if (name, attr) in new:
                limit.set(attr, _format(new[(name, attr)]))
    return ET.tostring(root, encoding="unicode")


def corrected_mjcf(path: Path | str, table: Table, mapping: dict | None = None) -> str:
    path = Path(path)
    findings = [f for f in check_mjcf(path, table, mapping) if f.status == "mismatch"]
    root = DET.fromstring(path.read_text(encoding="utf-8"))
    for finding in findings:
        if finding.attr == "forcerange":
            for act in root.iter():
                if act.get("joint") == finding.target or act.get("name") == finding.target:
                    value = _format(finding.maker_value)
                    act.set("forcerange", f"-{value} {value}")
        elif finding.attr == "mass":
            for body in root.iter("body"):
                if body.get("name") == finding.target and body.find("inertial") is not None:
                    body.find("inertial").set("mass", _format(finding.maker_value))
    return ET.tostring(root, encoding="unicode")

