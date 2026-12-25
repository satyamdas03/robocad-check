"""``robocad-check default-pose MODEL CONFIG``: a model's default joint angles against a training config's.

The model side:

* MJCF: a ``<keyframe><key qpos=...>``, else ``qpos0`` (each joint's ``ref``, 0 when not written; MuJoCo
  starts there). One keyframe is used as it is; with more than one the check refuses until ``--key NAME``
  names one (none is picked). A key whose ``qpos`` length is not the model's ``nq`` is refused (MuJoCo
  refuses it too). Free and ball joints are listed as not compared: they are not single angles. A file
  using something the reader does not follow (``<include>``, ``<frame>``, ...) is refused, since its
  joints are not all known.
* URDF: a URDF has no field for a default pose, so the model side is "not stated" and no value is
  compared. The config's joint names are still checked against the URDF's moving joints.

The config side (read with ``ast``, never run):

* legged_gym style: a ``default_joint_angles = {...}`` dict. Keys are joint names, matched exactly.
* Isaac Lab: ``init_state=ArticulationCfg.InitialStateCfg(joint_pos={...})``. Keys are regular
  expressions, matched in full against the joint names, as Isaac Lab does; a joint that more than one key
  matches is named, not compared.

A file with more than one such dict is refused until ``--line N`` names the line of the one to use.
Values may be numbers or arithmetic on numbers and ``pi`` (``math.pi``, ``np.pi``, ``torch.pi``); any other
expression is named as not a number. Angles are read as radians (metres for slide joints) on both sides.

Per joint the report gives the model value, the config value and the difference (config minus model).
Joints named on one side only are listed by name. The check says where the two differ, not which is right.

Exit codes: 0 no difference, with at least one angle compared; 1 at least one difference; 2 bad usage, an
unreadable file, or no angle compared (0.1.28: a refusal, or a URDF, which states no pose, used to exit 0).
"""
from __future__ import annotations

import ast
import math
import operator
import re
from pathlib import Path

from robocad_check import isaac_cfg
from robocad_check._vendor import mjcf_reader

TOLERANCE = 1e-3  # rad (m for a slide joint): config files round to a few decimals
MJCF_SUFFIXES = (".xml", ".mjcf")
PI_NAMES = {"pi", "math.pi", "np.pi", "numpy.pi", "torch.pi"}


class UsageError(Exception):
    """Bad input: the message says what to pass."""


# ------------------------------------------------------------------------------------------------
# The model side

def model_pose(path: Path, key: str | None = None) -> dict:
    """{"format", "source", "values" {joint: float}, "joints" [moving joint names], "not_compared"
    {joint: why}, "refusal"}. ``values`` is empty for a URDF (``source`` None: not stated)."""
    if path.suffix.lower() not in MJCF_SUFFIXES:
        model = isaac_cfg.read_urdf(path)
        return {"format": "urdf", "source": None, "values": {}, "joints": [j.name for j in model.actuated],
                "not_compared": {}, "refusal": None}
    doc = mjcf_reader.read_mjcf(path)
    if doc.error:
        raise UsageError(f"cannot read {path.name}: {doc.error}")
    layout = mjcf_reader.qpos_layout(doc)
    nq = sum(width for _, _, width in layout)
    joints = {}
    for body in doc.bodies[1:]:
        for joint in body.joints:
            joints[len(joints)] = joint
    out = {"format": "mjcf", "source": None, "values": {}, "joints": [], "not_compared": {}, "refusal": None}
    if doc.unsupported:
        out["refusal"] = (
            f"Refused: {path.name} uses {', '.join(doc.unsupported)}, which the check does not read, so its joints "
            "are not all known and no joint is named as missing."
        )
        return out
    qpos = None
    if key is not None:
        hits = [k for k in doc.keyframes if k["name"] == key]
        if len(hits) != 1:
            names = ", ".join(repr(k["name"]) for k in doc.keyframes) or "none"
            raise UsageError(f"{path.name} has no single keyframe named {key!r} (keyframes: {names})")
        chosen = hits[0]
    elif len(doc.keyframes) > 1:
        names = ", ".join(repr(k["name"] or f"key {i}") for i, k in enumerate(doc.keyframes))
        out["refusal"] = (
            f"Refused: {path.name} has {len(doc.keyframes)} keyframes ({names}), and the check does not pick one. "
            "Name one: --key NAME."
        )
        return out
    else:
        chosen = doc.keyframes[0] if doc.keyframes else None
    if chosen is not None and chosen["qpos"] is not None:
        if len(chosen["qpos"]) != nq:
            label = repr(chosen["name"]) if chosen["name"] else "the keyframe"
            out["refusal"] = (
                f"Refused: {label} in {path.name} has {len(chosen['qpos'])} qpos values and the model has {nq}, "
                "so the values cannot be matched to joints."
            )
            return out
        qpos = chosen["qpos"]
        out["source"] = f"keyframe {chosen['name']!r}" if chosen["name"] else "keyframe (unnamed)"
    else:
        out["source"] = "qpos0 (each joint's ref, 0 when not written)"
    for index, (name, address, width) in enumerate(layout):
        joint = joints[index]
        if joint.type in ("free", "ball"):
            out["not_compared"][name] = f"{joint.type} joint: not a single angle"
            continue
        out["joints"].append(name)
        out["values"][name] = float(qpos[address]) if qpos is not None else float(joint.ref)
    return out


# ------------------------------------------------------------------------------------------------
# The config side

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow}


def _dotted(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value)
        return f"{base}.{node.attr}" if base else None
    return None


def number(node: ast.AST) -> float | None:
    """A number from a literal, ``pi`` and + - * / ** on them; None for anything else."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if _dotted(node) in PI_NAMES:
        return math.pi
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = number(node.operand)
        return None if value is None else (-value if isinstance(node.op, ast.USub) else value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = number(node.left), number(node.right)
        if left is None or right is None:
            return None
        try:
            value = _OPS[type(node.op)](left, right)
        except (ZeroDivisionError, OverflowError):
            return None
        return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else None
    return None


def find_dicts(tree: ast.AST) -> list[dict]:
    """Every default-angle dict in the file: {"kind" legged_gym|isaac_lab, "line", "node"}."""
    found = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, ast.Dict):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any((_dotted(t) or "").split(".")[-1] == "default_joint_angles" for t in targets):
                found.append({"kind": "legged_gym", "line": node.lineno, "node": node.value})
        elif isinstance(node, ast.keyword) and node.arg == "joint_pos" and isinstance(node.value, ast.Dict):
            found.append({"kind": "isaac_lab", "line": node.value.lineno, "node": node.value})
    return sorted(found, key=lambda item: item["line"])


def read_config(path: Path, line: int | None = None) -> dict:
    """{"kind", "line", "entries" [(key, value or None, source text)], "refusal"}."""
    source = path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise UsageError(f"cannot parse {path.name}: {exc}") from exc
    found = find_dicts(tree)
    if line is not None:
        found = [item for item in found if item["line"] == line]
        if not found:
            raise UsageError(f"{path.name} has no default_joint_angles or joint_pos dict at line {line}")
    if not found:
        raise UsageError(f"{path.name} has no default_joint_angles dict and no init_state joint_pos dict")
    if len(found) > 1:
        where = ", ".join(f"line {item['line']} ({'default_joint_angles' if item['kind'] == 'legged_gym' else 'joint_pos'})" for item in found)
        return {"kind": None, "line": None, "entries": [], "refusal": (
            f"Refused: {path.name} has {len(found)} default-angle dicts ({where}), and the check does not pick one. "
            "Name one: --line N."
        )}
    item = found[0]
    entries = []
    for key_node, value_node in zip(item["node"].keys, item["node"].values):
        if not (isinstance(key_node, ast.Constant) and isinstance(key_node.value, str)):
            continue
        entries.append((key_node.value, number(value_node), ast.get_source_segment(source, value_node) or "?"))
    return {"kind": item["kind"], "line": item["line"], "entries": entries, "refusal": None}


def _matches(kind: str, key: str, name: str) -> bool:
    if kind == "legged_gym":
        return key == name
    try:
        return re.fullmatch(key, name) is not None
    except re.error:
        return key == name


# ------------------------------------------------------------------------------------------------
# The comparison

def check(model_path: Path, config_path: Path, *, key: str | None = None, line: int | None = None) -> dict:
    model = model_pose(model_path, key)
    config = read_config(config_path, line)
    result = {
        "model": model_path.name, "config": config_path.name, "model_source": model["source"],
        "config_source": None if config["refusal"] else f"{'default_joint_angles' if config['kind'] == 'legged_gym' else 'init_state joint_pos'} (line {config['line']})",
        "tolerance": TOLERANCE, "joints": [], "config_only": [], "model_only": [], "ambiguous": [],
        "not_a_number": [], "not_compared": [{"joint": k, "why": v} for k, v in model["not_compared"].items()],
        "refusal": model["refusal"] or config["refusal"], "counts": {"compared": 0, "differ": 0}, "exit_code": 2,
    }
    if result["refusal"]:
        return result
    kind = config["kind"]
    names = model["joints"]
    hits: dict[str, list[tuple[str, float | None, str]]] = {}
    for entry in config["entries"]:
        matched = [n for n in names if _matches(kind, entry[0], n)]
        if not matched:
            result["config_only"].append(entry[0])
        for name in matched:
            hits.setdefault(name, []).append(entry)
        if entry[1] is None:
            result["not_a_number"].append({"key": entry[0], "value": entry[2]})
    for name in names:
        entries = hits.get(name)
        if not entries:
            result["model_only"].append(name)
            continue
        if len(entries) > 1:
            result["ambiguous"].append({"joint": name, "keys": [e[0] for e in entries]})
            continue
        key_text, value, _ = entries[0]
        if value is None:
            continue
        stated = model["values"].get(name)
        row = {"joint": name, "key": key_text, "model": stated, "config": value, "difference": None, "differs": None}
        if stated is not None:
            row["difference"] = value - stated
            row["differs"] = abs(value - stated) > TOLERANCE
            result["counts"]["compared"] += 1
            result["counts"]["differ"] += int(row["differs"])
        result["joints"].append(row)
    result["exit_code"] = 1 if result["counts"]["differ"] else (0 if result["counts"]["compared"] else 2)
    return result


def summary(result: dict) -> str:
    if not result["counts"]["compared"]:
        return (f"Not compared: no default angle in {result['model']} was checked against {result['config']}. "
                f"This is not a pass. {_why_nothing(result)}")
    counts = result["counts"]
    if counts["differ"]:
        return (
            f"The model's default pose ({result['model_source']}) and the config's default joint angles "
            f"({result['config_source']}) differ on {counts['differ']} of {counts['compared']} joints compared."
        )
    return (
        f"The model's default pose ({result['model_source']}) and the config's default joint angles "
        f"({result['config_source']}) agree within {TOLERANCE:g} on all {counts['compared']} joints compared."
    )


def _why_nothing(result: dict) -> str:
    if result["refusal"]:
        return result["refusal"]
    if result["model_source"] is None:
        return (
            f"{result['model']} states no default pose (a URDF has no field for one), so no angle was compared. "
            f"The config sets {len(result['joints'])} of the URDF's moving joints."
        )
    if result["ambiguous"] or result["not_a_number"]:
        return "Its values are not numbers the check can read, or more than one key matches a joint (see below)."
    if result["config_only"]:
        return "No joint name in the config matches a joint in the model (see below)."
    return f"{result['config']} sets no joint angle ({result['config_source']})."


def _num(value: float | None) -> str:
    return "not stated" if value is None else f"{value:.6g}"


def lines(result: dict) -> list[str]:
    out = [summary(result)]
    for row in result["joints"]:
        mark = "differs" if row["differs"] else ("same" if row["differs"] is False else "-")
        diff = "" if row["difference"] is None else f"  difference {row['difference']:+.6g}"
        out.append(f"  {mark:<8}{row['joint']}: model {_num(row['model'])}, config {_num(row['config'])}{diff}")
    if result["config_only"]:
        out.append(f"In the config only (no joint of that name in the model): {', '.join(result['config_only'])}")
    if result["model_only"]:
        out.append(f"In the model only (no config entry): {', '.join(result['model_only'])}")
    for item in result["ambiguous"]:
        out.append(f"Not compared, {item['joint']} is matched by more than one key: {', '.join(item['keys'])}")
    for item in result["not_a_number"]:
        out.append(f"Not compared, {item['key']} is not a number the check can read: {item['value']}")
    for item in result["not_compared"]:
        out.append(f"Not compared, {item['joint']}: {item['why']}")
    return out
