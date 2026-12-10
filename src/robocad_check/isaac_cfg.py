"""Isaac Lab ``ArticulationCfg`` for a URDF: generate one, and check one against its URDF.

What is pinned, and what is not:

* Field names follow the Isaac Lab API and how-to pages on the ``main`` branch, fetched 5 Dec 2026
  (https://isaac-sim.github.io/IsaacLab/main/source/how-to/write_articulation_cfg.html and
  https://isaac-sim.github.io/IsaacLab/main/source/api/lab/isaaclab.actuators.html). The generated
  header repeats this, so a user can see which target the file was written for.
* Nothing here imports Isaac Lab or runs the generated file. A generated file is parsed with ``ast``.
  It is NOT tested in Isaac Lab until someone loads it in an Isaac Lab install.
* Gains are never invented silently. ``stiffness`` and ``damping`` come from explicit flags, or from a
  labelled placeholder rule (``gain_rule="effort"``: stiffness = 1.1 x effort, damping = 0.04 x
  stiffness, the convention of a competitor, not a source for Isaac Lab). Without either, generation
  fails.

Checks on a file (``check_cfg``): every actuator has numeric, non-None gains; ``joint_names_expr``
patterns match at least one URDF joint; effort and velocity limits are positive; every actuated joint
has an ``init_state`` entry; and a heuristic flag for limits written in degrees (a revolute bound
beyond 2 pi suggests a degree value in a radian field, a 57.3 factor).
"""
from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from defusedxml import ElementTree as ET

PINNED_TARGET = "Isaac Lab main API (isaac-sim.github.io/IsaacLab/main), fetched 2026-12-05"
NOT_RUN_NOTE = "NOT RUN in Isaac Lab: load this file in an Isaac Lab install before calling it tested."
GAIN_RULE_EFFORT = "placeholder: stiffness = 1.1 x effort, damping = 0.04 x stiffness (a competitor's convention, not an Isaac Lab source)"
ACTUATED = ("revolute", "continuous", "prismatic")
ACTUATOR_NAMES = ("ImplicitActuatorCfg", "IdealPDActuatorCfg", "DCMotorCfg", "DelayedPDActuatorCfg", "RemotizedPDActuatorCfg")
DEGREE_BOUND = 2 * math.pi  # a revolute bound above this in a radian field is suspicious


class CfgError(Exception):
    """The generator cannot write a file; the message says what to fix."""


@dataclass
class Joint:
    name: str
    kind: str
    lower: float | None = None
    upper: float | None = None
    effort: float | None = None
    velocity: float | None = None


@dataclass
class UrdfModel:
    name: str
    joints: list[Joint] = field(default_factory=list)

    @property
    def actuated(self) -> list[Joint]:
        return [j for j in self.joints if j.kind in ACTUATED]

    @property
    def names(self) -> set[str]:
        return {j.name for j in self.joints if j.kind != "fixed"}


def read_urdf(path: Path) -> UrdfModel:
    root = ET.parse(str(path)).getroot()
    if root.tag != "robot":
        raise CfgError(f"{path.name}: root element is <{root.tag}>, not <robot>")
    model = UrdfModel(name=root.get("name") or path.stem)
    for element in root.findall("joint"):
        name = element.get("name") or ""
        kind = element.get("type") or ""
        limit = element.find("limit")
        joint = Joint(name=name, kind=kind)
        if limit is not None:
            joint.lower = _float(limit.get("lower"))
            joint.upper = _float(limit.get("upper"))
            joint.effort = _float(limit.get("effort"))
            joint.velocity = _float(limit.get("velocity"))
        model.joints.append(joint)
    return model


def _float(text: str | None) -> float | None:
    if text is None:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def generate(urdf_path: Path, *, asset_path: str, stiffness: float | None = None, damping: float | None = None,
             gain_rule: str | None = None, fix_base: bool = True, merge_fixed_joints: bool = True) -> str:
    """The text of a Python module defining ``ROBOT_CFG``. Raises CfgError when it cannot be written."""
    model = read_urdf(urdf_path)
    if not model.actuated:
        raise CfgError(f"{urdf_path.name}: no revolute, continuous or prismatic joints to actuate")
    if gain_rule not in (None, "effort"):
        raise CfgError(f"unknown gain rule {gain_rule!r} (use 'effort' or pass --stiffness and --damping)")
    if gain_rule is None and (stiffness is None or damping is None):
        raise CfgError("stiffness and damping are required: pass --stiffness and --damping, or --gain-rule effort (placeholder)")
    if gain_rule == "effort":
        # The effort gain is sized from the effort limit, so a joint without one cannot take that rule.
        no_effort = [j.name for j in model.actuated if not _positive(j.effort)]
        if no_effort:
            raise CfgError(
                f"--gain-rule effort sizes each gain from the effort limit, and {', '.join(no_effort)} "
                "has none in the URDF: pass --stiffness and --damping instead"
            )

    lines = [
        # repr() keeps a file name with a newline or quote inside one string on one line.
        f"# Generated by robocad-check gen-cfg from {urdf_path.name!r} (robot {model.name!r}).",
        f"# Target: {PINNED_TARGET}. Field names are from that page.",
        f"# {NOT_RUN_NOTE}",
    ]
    if gain_rule == "effort":
        lines.append(f"# Gains: {GAIN_RULE_EFFORT}.")
    else:
        lines.append(f"# Gains: stiffness={stiffness} and damping={damping} given on the command line.")
    lines += [
        "from isaaclab.actuators import ImplicitActuatorCfg",
        "from isaaclab.assets import ArticulationCfg",
        "from isaaclab.sim.spawners.from_files import UrdfFileCfg",
        "",
        "ROBOT_CFG = ArticulationCfg(",
        "    spawn=UrdfFileCfg(",
        f"        asset_path={asset_path!r},",
        f"        fix_base={fix_base!r},",
        f"        merge_fixed_joints={merge_fixed_joints!r},",
        "    ),",
        "    init_state=ArticulationCfg.InitialStateCfg(",
        "        pos=(0.0, 0.0, 0.0),",
        "        joint_pos={",
    ]
    for joint in model.actuated:
        start = _start(joint)
        lines.append(f"            {joint.name!r}: {start!r},")
    lines += [
        "        },",
        "    ),",
        "    actuators={",
    ]
    for joint in model.actuated:
        k, d = _gains(joint, stiffness, damping, gain_rule)
        lines += [f"        {joint.name!r}: ImplicitActuatorCfg(", f"            joint_names_expr=[{joint.name!r}],"]
        # A limit the URDF does not state is left out, never invented: Isaac Lab takes it from the asset.
        if _positive(joint.effort):
            lines.append(f"            joint_effort_limit={joint.effort!r},")
        else:
            lines.append("            # no effort limit in the URDF: Isaac Lab takes the value from the asset")
        if _positive(joint.velocity):
            lines.append(f"            joint_velocity_limit={joint.velocity!r},")
        else:
            lines.append("            # no velocity limit in the URDF: Isaac Lab takes the value from the asset")
        lines += [
            f"            stiffness={k!r},",
            f"            damping={d!r},",
            "        ),",
        ]
    lines += ["    },", ")", ""]
    return "\n".join(lines)


def _positive(value: float | None) -> bool:
    return value is not None and value > 0


def _start(joint: Joint) -> float:
    """Initial position: zero, or the middle of the range if zero lies outside the limits."""
    if joint.lower is not None and joint.upper is not None and not (joint.lower <= 0.0 <= joint.upper):
        return round((joint.lower + joint.upper) / 2.0, 6)
    return 0.0


def _gains(joint: Joint, stiffness: float | None, damping: float | None, gain_rule: str | None) -> tuple[float, float]:
    if gain_rule == "effort":
        k = round(1.1 * float(joint.effort), 6)
        return k, round(0.04 * k, 6)
    return float(stiffness), float(damping)


# ------------------------------------------------------------------------------------------------
# Check

def check_cfg(urdf_path: Path, cfg_path: Path) -> dict:
    """Rows for a generated or hand-written ArticulationCfg file against its URDF.

    Returns {"checks": [...], "exit_code": 0|1|2}. Exit 2 when the file or the URDF cannot be read."""
    try:
        model = read_urdf(urdf_path)
    except Exception as exc:
        return _error(f"cannot read the URDF: {type(exc).__name__}: {exc}")
    try:
        source = cfg_path.read_text(encoding="utf-8")
        tree = ast.parse(source)
    except Exception as exc:
        return _error(f"cannot parse the Python file: {type(exc).__name__}: {exc}")

    rows = []
    actuators = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and _call_name(n) in ACTUATOR_NAMES]
    if not actuators:
        rows.append(_row("gains", "fail", "no actuator (for example ImplicitActuatorCfg) found in the file", {}))
    names_seen: set[str] = set()
    gain_problems, limit_problems, name_problems = [], [], []
    for call in actuators:
        values = {kw.arg: _literal(kw.value) for kw in call.keywords if kw.arg}
        patterns = values.get("joint_names_expr")
        if not isinstance(patterns, list) or not patterns or not all(isinstance(p, str) for p in patterns):
            name_problems.append("an actuator has no joint_names_expr list of strings")
            continue
        for pattern in patterns:
            matched = [n for n in model.names if _fullmatch(pattern, n)]
            if not matched:
                name_problems.append(f"joint_names_expr {pattern!r} matches no URDF joint")
            names_seen.update(matched)
        for key in ("stiffness", "damping"):
            if key not in values:
                gain_problems.append(f"{patterns[0]!r} has no {key}")
            elif not _is_number(values[key]):
                gain_problems.append(f"{patterns[0]!r} {key} is {values[key]!r}, not a number")
            elif values[key] < 0:
                gain_problems.append(f"{patterns[0]!r} {key} is negative")
        for key in ("joint_effort_limit", "joint_velocity_limit"):
            if key in values and not (_is_number(values[key]) and values[key] > 0):
                limit_problems.append(f"{patterns[0]!r} {key} is {values[key]!r}, must be positive")
    if actuators:
        rows.append(_row("joint_names", "fail" if name_problems else "pass", "; ".join(name_problems) or "every joint pattern matches a URDF joint", {}))
        rows.append(_row("gains", "fail" if gain_problems else "pass", "; ".join(gain_problems) or "every actuator has numeric stiffness and damping", {}))
        rows.append(_row("limits", "fail" if limit_problems else "pass", "; ".join(limit_problems) or "effort and velocity limits are positive", {}))

    init_keys = _init_keys(tree)
    missing = [j.name for j in model.actuated if init_keys is None or j.name not in init_keys]
    rows.append(_row(
        "init_state", "fail" if (missing or init_keys is None) else "pass",
        ("no joint_pos found in init_state" if init_keys is None else f"joint_pos has no entry for {', '.join(missing)}") if (missing or init_keys is None)
        else "joint_pos covers every actuated joint", {"missing": missing},
    ))

    degrees = [j.name for j in model.actuated if j.kind != "prismatic" and any(b is not None and abs(b) > DEGREE_BOUND for b in (j.lower, j.upper))]
    if degrees:
        rows.append(_row(
            "limits_degrees", "warn",
            f"URDF bound beyond 2 pi on {', '.join(degrees)}: possibly degrees in a radian field (a 57.3 factor). Check the URDF units.",
            {"joints": degrees},
        ))
    else:
        rows.append(_row("limits_degrees", "pass", "no revolute bound looks like a degree value", {}))

    statuses = {r["status"] for r in rows}
    code = 1 if "fail" in statuses else 0
    return {"checks": rows, "exit_code": code, "urdf": model.name}


def _row(row_id: str, status: str, explanation: str, measured: dict) -> dict:
    return {"id": row_id, "status": status, "explanation": explanation, "measured": measured}


def _error(message: str) -> dict:
    return {"checks": [_row("read", "error", message, {})], "exit_code": 2}


def _call_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return None


def _literal(node: ast.AST):
    try:
        return ast.literal_eval(node)
    except Exception:
        return object()  # not a literal: never a number, never a list of strings


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _fullmatch(pattern: str, name: str) -> bool:
    try:
        return re.fullmatch(pattern, name) is not None
    except re.error:
        return pattern == name


def _init_keys(tree: ast.AST) -> list[str] | None:
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "joint_pos" and isinstance(node.value, ast.Dict):
            keys = []
            for key in node.value.keys:
                value = _literal(key) if key is not None else None
                if isinstance(value, str):
                    keys.append(value)
            return keys
    return None
