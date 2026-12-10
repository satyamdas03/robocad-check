"""``urdf_vs_mjcf_joints``: a URDF and an MJCF of the same robot, compared joint by joint.

``urdf_vs_mjcf`` (frozen Tier-1) compares links. This row compares the joints both files name:

* range: URDF ``<limit lower upper>`` against MJCF ``range`` (radians; a degree-mode MJCF is
  converted by the reader), within 2% of the larger span;
* effort: URDF ``<limit effort>`` against the tightest torque or force limit the MJCF states for
  that joint: the joint's ``actuatorfrcrange``, its actuator's ``forcerange`` x gear, or, for an
  actuator whose force is gain x control (``motor``, or a ``general`` with no bias and no dynamics),
  ``ctrlrange`` x gain x gear. A servo's ``ctrlrange`` is a position, never an effort;
* damping and friction: URDF ``<dynamics damping friction>`` against MJCF ``damping`` and
  ``frictionloss`` (the same SI units);
* kp and kv: MJCF position / velocity gains against gains the URDF states explicitly
  (``ros2_control`` joint params named ``kp``, ``kd`` or ``kv``). Register values such as
  "Position P Gain" are not N m/rad and are not read.

Velocity is not compared: MJCF has no joint velocity limit. A value stated in one file only goes in
``one_side`` and never makes a difference; zero counts as not stated. An MJCF value the reader
cannot match to MuJoCo (an asymmetric range, two actuators on one joint, a damping ratio, a default
class mixing actuator types) goes in ``not_read``. When nothing is compared, the row is ``skipped``.

The browser mirrors this in ``RoboCAD-web/src/checks/joints.ts``; goldens come from
``RoboCAD-web/scripts/reference_goldens_joints.py``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from defusedxml import ElementTree as ET

from robocad_check._vendor.mjcf_reader import read_mjcf
from robocad_check._vendor.model_checks import CheckResult, _result

ROW_ID = "urdf_vs_mjcf_joints"
FIELDS = ("range", "effort", "damping", "friction", "kp", "kv")
TOLERANCE = 0.02
RANGE_FLOOR = 1e-9
THRESHOLD = {
    "rule": "per joint, where both files state a value: range within 2% of the larger span; effort, damping, friction, kp and kv within 2%",
    "tolerance": TOLERANCE,
    "not_compared": "velocity: MJCF states no joint velocity limit",
    "matching": "same name, else the same name with case, separators and a 'joint' prefix or suffix ignored, one to one; a name that matches more than one joint is not compared",
}
URDF_KINDS = {"revolute": "rotary", "continuous": "rotary", "prismatic": "linear"}
MJCF_KINDS = {"hinge": "rotary", "slide": "linear"}
_NUMBER = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")


def _number(text: str | None) -> float | None:
    """A plain decimal number, else None (both sides read URDF numbers this strictly)."""
    if text is None:
        return None
    text = text.strip()
    return float(text) if _NUMBER.match(text) else None


def _stated(value: float | None) -> float | None:
    return None if value is None or value == 0.0 else value


def _symmetric(rng: tuple[float, float]) -> float | None:
    low, high = rng
    return high if low == -high else None


@dataclass
class JointsFile:
    """Per joint name: ``kind`` (rotary / linear / None), ``range`` ([lower, upper] or None),
    ``effort``, ``damping``, ``friction``, ``kp``, ``kv`` (a number or None) and ``not_read``."""

    format: str
    joints: dict[str, dict] = field(default_factory=dict)
    error: str | None = None
    unsupported: list[str] = field(default_factory=list)


def _blank(kind: str | None) -> dict:
    return {"kind": kind, "range": None, "effort": None, "damping": None, "friction": None, "kp": None, "kv": None, "not_read": []}


def load_urdf_joints(path: str | Path) -> JointsFile:
    model = JointsFile(format="urdf")
    try:
        root = ET.parse(str(path)).getroot()
    except Exception as exc:  # defusedxml raises several types; all mean the file did not parse
        model.error = f"{type(exc).__name__}: {exc}"
        return model
    if root.tag != "robot":
        model.error = f"root element is <{root.tag}>, not <robot>"
        return model
    gains: dict[str, dict[str, float]] = {}
    for control in root.iter("ros2_control"):
        for joint in control.iter("joint"):
            name = joint.get("name") or ""
            for param in joint.iter("param"):
                key = {"kp": "kp", "kd": "kv", "kv": "kv"}.get(param.get("name") or "")
                value = _stated(_number(param.text))
                if key and value is not None:
                    gains.setdefault(name, {})[key] = value
    for element in root.findall("joint"):
        name = element.get("name") or ""
        if name in model.joints:
            continue
        kind = (element.get("type") or "fixed").lower()
        record = _blank(URDF_KINDS.get(kind))
        limit = element.find("limit")
        if limit is not None:
            low, high = _number(limit.get("lower")), _number(limit.get("upper"))
            if kind in ("revolute", "prismatic") and low is not None and high is not None:
                record["range"] = [low, high]
            record["effort"] = _stated(_number(limit.get("effort")))
        dynamics = element.find("dynamics")
        if dynamics is not None:
            record["damping"] = _stated(_number(dynamics.get("damping")))
            record["friction"] = _stated(_number(dynamics.get("friction")))
        record["kp"] = gains.get(name, {}).get("kp")
        record["kv"] = gains.get(name, {}).get("kv")
        model.joints[name] = record
    return model


def load_mjcf_joints(path: str | Path) -> JointsFile:
    model = JointsFile(format="mjcf")
    doc = read_mjcf(path)
    if doc.error:
        model.error = doc.error
        return model
    model.unsupported = list(doc.unsupported)
    by_joint: dict[str, list] = {}
    for act in doc.actuators:
        if act.joint is not None:
            by_joint.setdefault(act.joint, []).append(act)
    index = 0
    for body in doc.bodies[1:]:
        for joint in body.joints:
            name = joint.name or f"joint_{index}"
            index += 1
            if name in model.joints:
                continue
            record = _blank(MJCF_KINDS.get(joint.type))
            if joint.limited:
                record["range"] = [joint.range[0], joint.range[1]]
            record["damping"] = _stated(joint.damping)
            record["friction"] = _stated(joint.frictionloss)
            acts = by_joint.get(name, [])
            if len(acts) > 1 or any(not act.read for act in acts):
                record["not_read"] = ["effort", "kp", "kv"]
                model.joints[name] = record
                continue
            limits: list[float | None] = []
            if joint.actfrc_limited:
                limits.append(_symmetric(joint.actfrc_range))
            if acts:
                act = acts[0]
                gear = abs(act.gear)
                if act.forcelimited:
                    value = _symmetric(act.forcerange)
                    limits.append(None if value is None else value * gear)
                if act.direct_gain is not None and act.ctrllimited:
                    value = _symmetric(act.ctrlrange)
                    limits.append(None if value is None else abs(act.direct_gain) * value * gear)
                record["kp"] = act.kp
                record["kv"] = act.kv
                if not act.kv_read:
                    record["not_read"].append("kv")
            if any(value is None for value in limits):
                record["not_read"].insert(0, "effort")
            elif limits:
                record["effort"] = _stated(min(limits))
            model.joints[name] = record
    return model


def load_joints(path: str | Path) -> JointsFile:
    return load_mjcf_joints(path) if Path(path).suffix.lower() in (".xml", ".mjcf") else load_urdf_joints(path)


_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Za-z])(?=[0-9])")
_SEPARATORS = re.compile(r"[_\-.\s]+")


def name_key(name: str) -> str:
    """A joint name with case, separators (``_ - .`` and spaces, camelCase and letter-digit
    boundaries) and one leading or trailing ``joint`` word ignored: ``left_hip_pitch_joint``,
    ``LeftHipPitch`` and ``joint-left-hip-pitch`` all give ``lefthippitch``."""
    tokens = [t for t in _SEPARATORS.split(_CAMEL.sub("_", name).lower()) if t]
    if len(tokens) > 1 and tokens[0] == "joint":
        tokens = tokens[1:]
    if len(tokens) > 1 and tokens[-1] == "joint":
        tokens = tokens[:-1]
    return "".join(tokens)


def match_joints(urdf_names, mjcf_names) -> tuple[list[tuple[str, str]], list[dict]]:
    """Pairs (URDF name, MJCF name), sorted by URDF name, and the keys left unmatched because more
    than one joint on a side has them. Same names pair first; the rest pair by ``name_key``, one to
    one."""
    left, right = list(dict.fromkeys(urdf_names)), list(dict.fromkeys(mjcf_names))
    exact = set(left) & set(right)
    pairs = [(name, name) for name in exact]
    by_left: dict[str, list[str]] = {}
    by_right: dict[str, list[str]] = {}
    for name in left:
        if name not in exact:
            by_left.setdefault(name_key(name), []).append(name)
    for name in right:
        if name not in exact:
            by_right.setdefault(name_key(name), []).append(name)
    ambiguous: list[dict] = []
    for key in sorted(set(by_left) & set(by_right)):
        a, b = by_left[key], by_right[key]
        if len(a) == 1 and len(b) == 1:
            pairs.append((a[0], b[0]))
        else:
            ambiguous.append({"key": key, "urdf": sorted(a), "mjcf": sorted(b)})
    return sorted(pairs), ambiguous


def _plural(count: int, word: str) -> str:
    return f"{count} {word}" + ("" if count == 1 else "s")


def _differs(field_name: str, a, b) -> bool:
    if field_name == "range":
        tolerance = TOLERANCE * max(a[1] - a[0], b[1] - b[0]) + RANGE_FLOOR
        return abs(a[0] - b[0]) > tolerance or abs(a[1] - b[1]) > tolerance
    return abs(a - b) > TOLERANCE * max(abs(a), abs(b))


def check_urdf_vs_mjcf_joints(first: JointsFile, second: JointsFile) -> CheckResult:
    """The row, for one URDF and one MJCF in either order."""
    empty = {"examined": 0, "compared": 0, "differences": [], "one_side": [], "not_read": [], "renamed": [], "ambiguous": []}
    if {first.format, second.format} != {"urdf", "mjcf"}:
        return _result(ROW_ID, "skipped", empty, THRESHOLD, "This check needs one URDF and one MJCF, so no joint comparison ran.")
    urdf, mjcf = (first, second) if first.format == "urdf" else (second, first)
    if urdf.error or mjcf.error:
        return _result(ROW_ID, "skipped", empty, THRESHOLD, "One of the two files did not parse, so no joint comparison ran.")
    if mjcf.unsupported:
        return _result(ROW_ID, "skipped", empty, THRESHOLD, f"The MJCF uses {', '.join(mjcf.unsupported)}, which this check does not read, so no joint comparison ran.")
    examined = compared = 0
    differences: list[dict] = []
    one_side: list[dict] = []
    not_read: list[dict] = []
    renamed: list[dict] = []
    pairs, ambiguous = match_joints(urdf.joints, mjcf.joints)
    for name, other in pairs:
        left, right = urdf.joints[name], mjcf.joints[other]
        if left["kind"] is None or left["kind"] != right["kind"]:
            continue
        examined += 1
        named = {"joint": name} if name == other else {"joint": name, "mjcf_joint": other}
        if name != other:
            renamed.append({"urdf": name, "mjcf": other})
        for field_name in FIELDS:
            if field_name in left["not_read"] or field_name in right["not_read"]:
                not_read.append({**named, "field": field_name})
                continue
            a, b = left[field_name], right[field_name]
            if a is None and b is None:
                continue
            if a is None or b is None:
                one_side.append({**named, "field": field_name, "side": "urdf" if a is not None else "mjcf"})
                continue
            compared += 1
            if _differs(field_name, a, b):
                differences.append({**named, "field": field_name, "urdf": a, "mjcf": b})
    measured = {"examined": examined, "compared": compared, "differences": differences, "one_side": one_side, "not_read": not_read, "renamed": renamed, "ambiguous": ambiguous}
    note = ""
    if renamed:
        note += f" {_plural(len(renamed), 'joint')} matched with case, separators and a 'joint' prefix or suffix ignored."
    if ambiguous:
        note += f" Not compared, more than one joint per name: {', '.join(item['key'] for item in ambiguous)}."
    if examined == 0:
        return _result(ROW_ID, "skipped", measured, THRESHOLD, "No joint name appears in both files with the same kind of motion, so no joint comparison ran." + note)
    if compared == 0:
        shared = f"{_plural(examined, 'joint')} {'appears' if examined == 1 else 'appear'} in both files"
        if not_read:
            return _result(ROW_ID, "skipped", measured, THRESHOLD, f"{shared}, but nothing was compared: this check could not read {_plural(len(not_read), 'value')} there, and no other value is stated in both files.{note}")
        return _result(ROW_ID, "skipped", measured, THRESHOLD, f"{shared}, but no value is stated in both, so nothing was compared.{note}")
    if differences:
        return _result(ROW_ID, "warn", measured, THRESHOLD, f"URDF and MJCF disagree above 2% on {len(differences)} of {_plural(compared, 'joint value')} stated in both files.{note}")
    verb = "agrees" if compared == 1 else "agree"
    return _result(ROW_ID, "pass", measured, THRESHOLD, f"{_plural(compared, 'joint value')} stated in both files {verb} within 2%; {len(one_side)} stated in one file only.{note}")


def check_paths(path: str | Path, compare_path: str | Path) -> dict:
    """The row as the website's five-key dict, for the two files the user gave."""
    result = check_urdf_vs_mjcf_joints(load_joints(path), load_joints(compare_path))
    return {"id": result.id, "status": result.status, "measured": result.measured, "threshold": result.threshold, "explanation": result.explanation}
