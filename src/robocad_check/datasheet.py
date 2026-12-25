"""Check a URDF against one cited maker-spec file per robot.

A spec file (``schema: robocad-datasheet/1``) holds each value as ``{"value", "source"}`` where the
source is ``{"url", "retrieved" (YYYY-MM-DD), "quote"}``. The quote is a short excerpt (fewer than 15
words), never copied datasheet prose. A value may be ``null``: that is reported as "needs source" and
never counts as a pass. A value with no source is refused when the spec is loaded.

Checks:

* ``total_mass``: the URDF link masses summed, against the spec total (tolerance 2%).
* ``joint_limits``: each spec joint's effort and velocity against the URDF ``<limit>`` (tolerance 1%).
  A spec joint that is not in the URDF fails.
* ``reach``: the farthest leaf-link origin from the root link origin, sampled over the joint limits by
  forward kinematics (deterministic seed), against the spec reach (tolerance 10%).
* ``payload`` (only when the spec gives ``payload_kg``): with that mass at the origin of ``payload_link``, a link the
  spec names, can every joint hold the arm in its worst pose? A shortfall is a question (info), never a
  fail: makers often rate a payload for less than full reach.

Exit codes match the CLI: 0 no failing row, 1 a failing row, 2 the spec or URDF cannot be read.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
from defusedxml import ElementTree as ET

SCHEMA = "robocad-datasheet/1"
MASS_TOLERANCE = 0.02
LIMIT_TOLERANCE = 0.01
REACH_TOLERANCE = 0.10
MAX_QUOTE_WORDS = 14  # fewer than 15 words
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
ACTUATED = ("revolute", "continuous", "prismatic")


class SpecError(Exception):
    """The spec file is not usable; the message says what to fix."""


# ------------------------------------------------------------------------------------------------
# Spec loading

def _words(quote: str) -> int:
    return sum(1 for token in quote.split() if any(ch.isalnum() for ch in token))


def _value(entry, where: str):
    """``None`` for a missing value (needs source), or the validated ``(value, source)``."""
    if entry is None:
        return None
    if not isinstance(entry, dict):
        raise SpecError(f"{where}: expected an object with value and source, got {type(entry).__name__}")
    if "value" not in entry or entry["value"] is None:
        return None
    value = entry["value"]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise SpecError(f"{where}: value must be a finite number")
    source = entry.get("source")
    if not isinstance(source, dict):
        raise SpecError(f"{where}: a value needs a source object (url, retrieved, quote); none given")
    url = source.get("url")
    if not isinstance(url, str) or not url.startswith("https://"):
        raise SpecError(f"{where}: source url must be an https:// address")
    retrieved = source.get("retrieved")
    if not isinstance(retrieved, str) or not DATE.match(retrieved):
        raise SpecError(f"{where}: source retrieved must be a YYYY-MM-DD date")
    quote = source.get("quote")
    if not isinstance(quote, str) or not quote.strip():
        raise SpecError(f"{where}: source quote is missing")
    if _words(quote) > MAX_QUOTE_WORDS:
        raise SpecError(f"{where}: source quote must be fewer than 15 words (copy a short excerpt, not prose)")
    return {"value": float(value), "source": {"url": url, "retrieved": retrieved, "quote": quote}}


def load_spec(path: Path) -> dict:
    """Validate a spec file. Raises SpecError; never fills a missing value in."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SpecError(f"cannot read the spec file: {type(exc).__name__}: {exc}") from exc
    if not isinstance(data, dict):
        raise SpecError("the spec file must be a JSON object")
    if data.get("schema") != SCHEMA:
        raise SpecError(f"schema must be {SCHEMA!r}")
    robot = data.get("robot")
    if not isinstance(robot, str) or not robot.strip():
        raise SpecError("robot name is missing")
    spec = {
        "robot": robot,
        "total_mass_kg": _value(data.get("total_mass_kg"), "total_mass_kg"),
        "reach_m": _value(data.get("reach_m"), "reach_m"),
        "payload_kg": _value(data.get("payload_kg"), "payload_kg"),
        "payload_link": data.get("payload_link"),
        "joints": {},
    }
    joints = data.get("joints") or {}
    if not isinstance(joints, dict):
        raise SpecError("joints must be an object keyed by joint name")
    for name, entry in joints.items():
        if not isinstance(entry, dict):
            raise SpecError(f"joint {name!r}: expected an object")
        spec["joints"][name] = {
            "effort_nm": _value(entry.get("effort_nm"), f"joint {name!r} effort_nm"),
            "velocity_rad_s": _value(entry.get("velocity_rad_s"), f"joint {name!r} velocity_rad_s"),
        }
    spec["scope"] = str(data.get("scope", ""))
    return spec


# ------------------------------------------------------------------------------------------------
# URDF reading

class Joint:
    __slots__ = ("name", "kind", "parent", "child", "xyz", "rpy", "axis", "effort", "velocity", "lower", "upper")


class Model:
    def __init__(self):
        self.name = ""
        self.masses: dict[str, float] = {}
        self.joints: list[Joint] = []

    @property
    def root(self) -> str | None:
        children = {j.child for j in self.joints}
        candidates = [n for n in self.masses if n not in children]
        return candidates[0] if candidates else None

    @property
    def leaves(self) -> list[str]:
        parents = {j.parent for j in self.joints}
        return [n for n in self.masses if n not in parents]

    @property
    def actuated(self) -> list[Joint]:
        return [j for j in self.joints if j.kind in ACTUATED]


def _floats(text: str | None, count: int, default: float = 0.0) -> np.ndarray:
    if text is None:
        return np.full(count, default)
    parts = [float(p) for p in text.split()]
    if len(parts) != count:
        raise ValueError(f"expected {count} numbers, got {text!r}")
    return np.array(parts)


def read_urdf(path: Path) -> Model:
    root = ET.parse(str(path)).getroot()
    if root.tag != "robot":
        raise ValueError(f"root element is <{root.tag}>, not <robot>")
    model = Model()
    model.name = root.get("name") or Path(path).stem
    for link in root.findall("link"):
        name = link.get("name") or ""
        mass = 0.0
        inertial = link.find("inertial")
        if inertial is not None and inertial.find("mass") is not None:
            mass = float(inertial.find("mass").get("value", "0"))
        model.masses[name] = mass
    for element in root.findall("joint"):
        joint = Joint()
        joint.name = element.get("name") or ""
        joint.kind = element.get("type") or ""
        joint.parent = element.find("parent").get("link") if element.find("parent") is not None else ""
        joint.child = element.find("child").get("link") if element.find("child") is not None else ""
        origin = element.find("origin")
        joint.xyz = _floats(origin.get("xyz") if origin is not None else None, 3)
        joint.rpy = _floats(origin.get("rpy") if origin is not None else None, 3)
        axis = element.find("axis")
        joint.axis = _floats(axis.get("xyz") if axis is not None else None, 3, 0.0) if axis is not None else np.array([1.0, 0.0, 0.0])
        limit = element.find("limit")
        joint.effort = _maybe(limit, "effort")
        joint.velocity = _maybe(limit, "velocity")
        joint.lower = _maybe(limit, "lower")
        joint.upper = _maybe(limit, "upper")
        model.joints.append(joint)
    return model


def _maybe(element, attr: str) -> float | None:
    if element is None or element.get(attr) is None:
        return None
    try:
        return float(element.get(attr))
    except ValueError:
        return None


# ------------------------------------------------------------------------------------------------
# Forward kinematics

def _rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def _axis_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    norm = np.linalg.norm(axis)
    if norm == 0:
        return np.eye(3)
    x, y, z = axis / norm
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * (k @ k)


def _transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = rotation
    t[:3, 3] = translation
    return t


def _joint_motion(joint: Joint, q: float) -> np.ndarray:
    if joint.kind == "prismatic":
        return _transform(np.eye(3), joint.axis / max(np.linalg.norm(joint.axis), 1e-12) * q)
    return _transform(_axis_rotation(joint.axis, q), np.zeros(3))


def sampled_reach(model: Model, *, samples: int = 5000, seed: int = 0) -> float:
    """The largest distance from the root link origin to a leaf link origin, over sampled joint values."""
    root = model.root
    if root is None:
        raise ValueError("the URDF has no root link")
    rng = np.random.default_rng(seed)
    actuated = model.actuated
    lows = np.array([j.lower if j.lower is not None else -math.pi for j in actuated])
    highs = np.array([j.upper if j.upper is not None else math.pi for j in actuated])
    if len(actuated) and np.any(highs < lows):
        raise ValueError("a joint has an upper limit below its lower limit")
    children: dict[str, list[Joint]] = {}
    for joint in model.joints:
        children.setdefault(joint.parent, []).append(joint)
    leaves = model.leaves or [root]
    best = 0.0
    for sample in range(samples):
        q = {}
        if len(actuated):
            values = rng.uniform(lows, highs)
            q = {j.name: float(v) for j, v in zip(actuated, values)}
        poses = {root: np.eye(4)}
        stack = [root]
        while stack:
            link = stack.pop()
            for joint in children.get(link, []):
                origin = _transform(_rpy(*joint.rpy), joint.xyz)
                poses[joint.child] = poses[link] @ origin @ _joint_motion(joint, q.get(joint.name, 0.0))
                stack.append(joint.child)
        for leaf in leaves:
            if leaf in poses:
                best = max(best, float(np.linalg.norm(poses[leaf][:3, 3])))
    return best


# ------------------------------------------------------------------------------------------------
# Checks

def _row(row_id: str, status: str, explanation: str, measured: dict | None = None) -> dict:
    return {"id": row_id, "status": status, "explanation": explanation, "measured": measured or {}}


def _needs(row_id: str, what: str) -> dict:
    return _row(row_id, "skipped", f"needs source: no cited value for {what}")


def check(urdf_path: Path, spec_path: Path, *, samples: int = 5000, seed: int = 0) -> dict:
    """Rows for one URDF against one spec. Returns {"robot", "checks", "exit_code"}."""
    try:
        spec = load_spec(spec_path)
    except SpecError as exc:
        return {"robot": None, "checks": [_row("spec", "error", str(exc))], "exit_code": 2}
    try:
        model = read_urdf(urdf_path)
    except Exception as exc:
        return {"robot": spec["robot"], "checks": [_row("urdf", "error", f"cannot read the URDF: {type(exc).__name__}: {exc}")], "exit_code": 2}

    rows = []
    rows.append(_mass_row(model, spec))
    rows.append(_limits_row(model, spec))
    rows.append(_reach_row(model, spec, samples, seed))
    if spec["payload_kg"] is not None:
        rows.append(_payload_row(urdf_path, spec))
    statuses = {r["status"] for r in rows}
    if "error" in statuses:
        code = 2
    elif "fail" in statuses:
        code = 1
    elif statuses & {"pass", "info"}:
        code = 0
    else:
        code = 2  # every row skipped: nothing was compared (0.1.28; it used to be 0)
    return {"robot": spec["robot"], "checks": rows, "exit_code": code}


def _mass_row(model: Model, spec: dict) -> dict:
    cited = spec["total_mass_kg"]
    total = sum(model.masses.values())
    if cited is None:
        return _needs("total_mass", "total mass")
    value, source = cited["value"], cited["source"]
    off = abs(total - value) / value if value else math.inf
    status = "pass" if off <= MASS_TOLERANCE else "fail"
    return _row(
        "total_mass", status,
        f"URDF link masses sum to {total:.3f} kg; cited total {value:g} kg ({off * 100:.1f}% apart, tolerance 2%).",
        {"urdf_kg": round(total, 6), "cited_kg": value, "source": source},
    )


def _limits_row(model: Model, spec: dict) -> dict:
    by_name = {j.name: j for j in model.actuated}
    problems, compared, unknown = [], 0, []
    needs = []
    for name, entry in spec["joints"].items():
        joint = by_name.get(name)
        if joint is None:
            unknown.append(name)
            continue
        for key, attr, label in (("effort_nm", "effort", "effort"), ("velocity_rad_s", "velocity", "velocity")):
            cited = entry[key]
            if cited is None:
                needs.append(f"{name} {label}")
                continue
            value = cited["value"]
            urdf_value = getattr(joint, attr)
            if urdf_value is None:
                problems.append(f"{name} has no {label} in the URDF (cited {value:g})")
                continue
            compared += 1
            if abs(urdf_value - value) > LIMIT_TOLERANCE * abs(value):
                problems.append(f"{name} {label} {urdf_value:g} in the URDF, cited {value:g}")
    if unknown:
        problems.append("spec joints not in the URDF: " + ", ".join(unknown))
    if problems:
        return _row("joint_limits", "fail", "; ".join(problems), {"compared": compared, "needs_source": needs})
    if compared == 0:
        return _row("joint_limits", "skipped", "needs source: no cited joint limit to compare" + (f" ({', '.join(needs)})" if needs else ""), {"needs_source": needs})
    explanation = f"{compared} cited joint limit(s) match the URDF within 1%."
    if needs:
        explanation += f" Needs source: {', '.join(needs)}."
    return _row("joint_limits", "pass", explanation, {"compared": compared, "needs_source": needs})


def _reach_row(model: Model, spec: dict, samples: int, seed: int) -> dict:
    cited = spec["reach_m"]
    if cited is None:
        return _needs("reach", "reach")
    value, source = cited["value"], cited["source"]
    reach = sampled_reach(model, samples=samples, seed=seed)
    off = abs(reach - value) / value if value else math.inf
    status = "pass" if off <= REACH_TOLERANCE else "fail"
    return _row(
        "reach", status,
        f"sampled forward-kinematics reach {reach:.3f} m; cited {value:g} m ({off * 100:.1f}% apart, tolerance 10%).",
        {"sampled_m": round(reach, 6), "cited_m": value, "source": source, "samples": samples},
    )


def _payload_row(urdf_path: Path, spec: dict) -> dict:
    from robocad_check import hold_limit

    value, source, link = spec["payload_kg"]["value"], spec["payload_kg"]["source"], spec["payload_link"]
    if not isinstance(link, str) or not link:
        return _row("payload", "skipped", "payload_kg is given but not payload_link, the URDF link that carries it")
    try:
        tree = hold_limit.read(urdf_path)
        if link not in tree.mass:
            return _row("payload", "fail", f"payload_link {link} is not a link in the URDF")
        measured = {**hold_limit.judge(tree, {link: value}), "payload_kg": value, "link": link, "source": source}
    except hold_limit.OutOfTime:
        return _row("payload", "skipped", "the search for the worst pose did not finish in its time budget")
    except ValueError as exc:
        return _row("payload", "skipped", f"the links and joints are not one tree ({exc})")
    if not measured["judged"]:
        return _row("payload", "skipped", "no joint has a limit this check can use", measured)
    if not measured["over"]:
        return _row("payload", "pass", f"{measured['judged']} joint(s) can hold the arm with {value:g} kg at {link} in every pose.", measured)
    row = _row("payload", "info", f"With {value:g} kg at {link}, in the worst pose (stretched out), {hold_limit.said(measured['over'])}. "
               "Is the payload rated for less than full reach, or is a limit too low?", measured)
    row["question"] = True
    return row
