"""``robocad-check zero-action TARGETS CONFIG [--model MJCF] [--order FILE]``: the joint targets a
deployment wrapper sends at zero policy action, against the training reference angles.

A policy's action is an offset: the wrapper sends ``reference + scale x action`` to the joints. If the
wrapper's reference is not the one the policy was trained around, every command is offset, even when the
model and the training config agree with each other (unitree_ros issue #157 had this shape). At zero
action the wrapper's targets are its reference, so they can be compared with the training reference
joint by joint.

TARGETS, what the wrapper sends at zero action. The wrapper is never run here:

* a dump recorded by the user in their own environment (``python -m robocad_check.record_zero_action``
  writes one from an array they computed): JSON ``{"joint": value}`` or ``{"joint_names": [...],
  "targets": [...]}``, or CSV ``name,value``;
* a deploy config read statically (unitree_rl_gym ``deploy_mujoco`` style YAML: ``default_angles`` and
  ``action_scale``; target = default + scale x 0). The report says "read from deploy config, not recorded".

A list with no joint names needs an order: ``--order FILE`` (one joint name per line, or a JSON / YAML
list), else the actuator order of the ``--model`` MJCF. The report says which order was used; when the
lengths differ, or there is no order, the check refuses. An order is never guessed.

CONFIG, the training reference: ``default_pose``'s reader (legged_gym ``default_joint_angles``, Isaac Lab
``init_state`` ``joint_pos`` regular expressions; ``--line N``), or a YAML ``default_joint_angles`` map.

With ``--model`` the MJCF keyframe (else qpos0) is a third column, so the report shows which pair
disagrees. Per joint: wrapper target, training reference, difference (wrapper minus training). Joints on
one side only are named. The check says where they differ, not which is right.

Exit codes: 0 no difference, with at least one joint compared; 1 at least one difference; 2 nothing compared (0.1.28), bad usage or an unreadable
file.
"""
from __future__ import annotations

import csv
import io
import json
import math
import re
from pathlib import Path

from robocad_check import default_pose
from robocad_check._vendor import mjcf_reader

TOLERANCE = default_pose.TOLERANCE
RECORDED = "recorded"
DEPLOY = "read from deploy config, not recorded"
ROW_RULE = {
    "rule": f"at zero policy action the wrapper's joint targets equal the training reference (and the model's "
            f"keyframe, with --model) within {TOLERANCE:g} rad",
    "source": "robocad-check zero-action (it says where they differ, not which is right)",
}


class UsageError(Exception):
    """Bad input: the message says what to pass."""


def _number(value) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        found = float(value)
    except (TypeError, ValueError):
        return None
    return found if math.isfinite(found) else None


def _line_of(text: str, pattern: str, start: int = 0) -> int:
    match = re.compile(pattern).search(text, start)
    return text.count("\n", 0, match.start()) + 1 if match else 1


def _load_yaml(text: str, shown: str):
    try:
        import yaml
    except ImportError as exc:
        raise UsageError("YAML files need PyYAML: pip install 'robocad-check[yaml]'") from exc
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise UsageError(f"cannot parse {shown}: {exc}") from exc


# ------------------------------------------------------------------------------------------------
# The wrapper side

def read_targets(path: Path, order: tuple[list[str], str] | None = None) -> dict:
    """{"values" {joint: float}, "lines" {joint: line}, "source", "order", "notes"}. ``order``: (names, how
    the order was found), needed only when the file gives values with no joint names."""
    path = Path(path)
    shown = path.name
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise UsageError(f"cannot read {shown}: {exc.strerror or exc}") from exc
    suffix = path.suffix.lower()
    out = {"values": {}, "lines": {}, "source": RECORDED, "order": None, "notes": []}
    unnamed: list | None = None
    unnamed_line = 1
    if suffix == ".csv":
        for number, row in enumerate(csv.reader(io.StringIO(text)), 1):
            if len(row) < 2 or not row[0].strip() or row[0].strip().startswith("#"):
                continue
            value = _number(row[1].strip())
            if value is None:
                if number == 1:
                    continue  # a header row
                raise UsageError(f"{shown}:{number}: {row[1].strip()!r} is not a number")
            out["values"][row[0].strip()] = value
            out["lines"][row[0].strip()] = number
    elif suffix in (".json", ".yaml", ".yml"):
        data = json.loads(text) if suffix == ".json" else _load_yaml(text, shown)
        if not isinstance(data, dict):
            raise UsageError(f"{shown}: expected a mapping of joint names to targets, or joint_names and targets")
        if "default_angles" in data:  # unitree_rl_gym deploy_mujoco style: target = default + scale x 0
            out["source"] = DEPLOY
            scale = data.get("action_scale")
            out["notes"].append(f"default_angles read from {shown}; at zero action the target is default_angles"
                                + (f" + {scale} x 0" if scale is not None else "") + ".")
            data = {"targets": data["default_angles"], **({"joint_names": data["joint_names"]} if "joint_names" in data else {})}
            key_line = _line_of(text, r"(?m)^\s*default_angles\s*:")
        else:
            key_line = _line_of(text, r"""["']?targets["']?\s*:""")
        if "targets" in data:
            targets, names = data["targets"], data.get("joint_names")
            if isinstance(targets, dict):
                names, targets = list(targets), list(targets.values())
            if not isinstance(targets, list):
                raise UsageError(f"{shown}: targets must be a list")
            if names is None:
                unnamed, unnamed_line = targets, key_line
            else:
                if len(names) != len(targets):
                    raise UsageError(f"{shown}: {len(targets)} targets and {len(names)} joint_names")
                for name, value in zip(names, targets):
                    out["values"][str(name)] = _checked(value, shown, name)
                    out["lines"][str(name)] = _line_of(text, re.escape(json.dumps(str(name))) if suffix == ".json"
                                                       else rf"\b{re.escape(str(name))}\b")
        else:
            for name, value in data.items():
                out["values"][str(name)] = _checked(value, shown, name)
                out["lines"][str(name)] = _line_of(text, re.escape(json.dumps(str(name))) + r"\s*:" if suffix == ".json"
                                                   else rf"(?m)^\s*{re.escape(str(name))}\s*:")
    else:
        raise UsageError(f"{shown}: targets must be .json, .csv, or a deploy .yaml")
    if unnamed is not None:
        values = [_checked(v, shown, f"item {i}") for i, v in enumerate(unnamed)]
        if order is None:
            raise UsageError(
                f"{shown} lists {len(values)} targets with no joint names. Say their order: --order FILE (one joint "
                "name per line), or --model MJCF (its actuator order). The check does not guess an order."
            )
        names, how = order
        if len(names) != len(values):
            raise UsageError(f"{shown} has {len(values)} values and {how} has {len(names)} names, so they cannot be paired")
        out["order"] = how
        for name, value in zip(names, values):
            out["values"][name] = value
            out["lines"][name] = unnamed_line
    return out


def _checked(value, shown: str, name) -> float:
    found = _number(value)
    if found is None:
        raise UsageError(f"{shown}: the target for {name} is not a number: {value!r}")
    return found


def read_order(path: Path) -> list[str]:
    """Joint names, one per line (``#`` comments), or a JSON / YAML list."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise UsageError(f"cannot read {path.name}: {exc.strerror or exc}") from exc
    if path.suffix.lower() == ".json":
        names = json.loads(text)
    elif path.suffix.lower() in (".yaml", ".yml"):
        names = _load_yaml(text, path.name)
    else:
        names = [line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith("#")]
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise UsageError(f"{path.name}: expected a list of joint names")
    return names


def actuator_order(model: Path) -> list[str]:
    """The joints of the MJCF's actuators, in the order MuJoCo numbers them (document order)."""
    if Path(model).suffix.lower() not in default_pose.MJCF_SUFFIXES:
        raise UsageError("a list with no joint names is ordered only by an MJCF's actuators or --order FILE; "
                         "a URDF's joint order need not be the simulator's")
    doc = mjcf_reader.read_mjcf(model)
    if doc.error:
        raise UsageError(f"cannot read {Path(model).name}: {doc.error}")
    if doc.unsupported:
        raise UsageError(f"{Path(model).name} uses {', '.join(doc.unsupported)}, which the check does not read, so its "
                         "actuators are not all known; pass the MJCF that defines them (the included robot file) or --order FILE")
    if not doc.actuators:
        raise UsageError(f"{Path(model).name} has no actuators to give an order; pass --order FILE")
    names = []
    for index, actuator in enumerate(doc.actuators):
        if actuator.joint is None:
            raise UsageError(f"actuator {index} in {Path(model).name} does not drive a joint, so its order is not a joint "
                             "order; pass --order FILE")
        names.append(actuator.joint)
    return names


# ------------------------------------------------------------------------------------------------
# The training side

def read_reference(path: Path, line: int | None = None) -> dict:
    """{"kind", "source", "entries" [(key, value or None, text)], "refusal"}."""
    path = Path(path)
    if path.suffix.lower() == ".py":
        try:
            config = default_pose.read_config(path, line)
        except default_pose.UsageError as exc:
            raise UsageError(str(exc)) from exc
        what = "default_joint_angles" if config["kind"] == "legged_gym" else "init_state joint_pos"
        return {"kind": config["kind"], "entries": config["entries"], "refusal": config["refusal"],
                "source": None if config["refusal"] else f"{path.name} {what} (line {config['line']})"}
    if path.suffix.lower() in (".yaml", ".yml"):
        text = path.read_text(encoding="utf-8-sig")
        data = _load_yaml(text, path.name)
        found: list[dict] = []

        def walk(node) -> None:
            if isinstance(node, dict):
                for key, value in node.items():
                    if key == "default_joint_angles" and isinstance(value, dict):
                        found.append(value)
                    else:
                        walk(value)
            elif isinstance(node, list):
                for item in node:
                    walk(item)

        walk(data)
        lines = [number for number, text_line in enumerate(text.splitlines(), 1)
                 if re.match(r"^\s*default_joint_angles\s*:", text_line)]
        if line is not None:
            if line not in lines:
                raise UsageError(f"{path.name} has no default_joint_angles map at line {line}")
            found, lines = [found[lines.index(line)]], [line]
        if not found:
            raise UsageError(f"{path.name} has no default_joint_angles map")
        if len(found) > 1:
            where = ", ".join(f"line {n}" for n in lines)
            return {"kind": None, "entries": [], "source": None, "refusal": (
                f"Refused: {path.name} has {len(found)} default_joint_angles maps ({where}), and the check does not pick "
                "one. Name one: --line N.")}
        entries = [(str(k), _number(v), repr(v)) for k, v in found[0].items()]
        return {"kind": "isaac_lab", "entries": entries, "refusal": None,
                "source": f"{path.name} default_joint_angles (line {lines[0] if lines else '?'})"}
    raise UsageError(f"{path.name}: the training reference must be a Python config or a YAML file")


# ------------------------------------------------------------------------------------------------
# The comparison

def check(targets: Path, config: Path, *, model: Path | None = None, order: Path | None = None,
          key: str | None = None, line: int | None = None) -> dict:
    targets, config = Path(targets), Path(config)
    for given in (targets, config, *([Path(model)] if model else []), *([Path(order)] if order else [])):
        if not given.is_file():
            raise UsageError(f"{given.name} is not a file")
    order_names = None
    order_problem = ""
    if order is not None:
        order_names = (read_order(Path(order)), f"the order in {Path(order).name}")
    elif model is not None and Path(model).suffix.lower() in default_pose.MJCF_SUFFIXES:
        try:
            order_names = (actuator_order(Path(model)), f"the actuator order of {Path(model).name}")
        except UsageError as exc:
            order_problem = str(exc)  # only needed for an unnamed list; then read_targets' refusal says it
    try:
        wrapper = read_targets(targets, order_names)
    except UsageError as exc:
        raise UsageError(f"{exc} ({order_problem})" if order_problem and order_names is None else str(exc)) from exc
    reference = read_reference(config, line)
    model_side = None
    if model is not None:
        try:
            model_side = default_pose.model_pose(Path(model), key)
        except default_pose.UsageError as exc:
            raise UsageError(str(exc)) from exc
    result = {
        "targets": targets.name, "config": config.name, "model": Path(model).name if model else None,
        "source": wrapper["source"], "order": wrapper["order"], "config_source": reference["source"],
        "model_source": model_side["source"] if model_side else None, "tolerance": TOLERANCE,
        "joints": [], "targets_only": [], "config_only": [], "model_only": [], "ambiguous": [], "not_a_number": [],
        "notes": list(wrapper["notes"]), "lines": wrapper["lines"],
        "refusal": reference["refusal"] or (model_side or {}).get("refusal"),
        "counts": {"compared": 0, "differ": 0}, "model_differ": 0, "exit_code": 2,
    }
    if result["refusal"]:
        return result
    names = list(wrapper["values"])
    hits: dict[str, list] = {}
    for entry in reference["entries"]:
        matched = [n for n in names if default_pose._matches(reference["kind"], entry[0], n)]
        if not matched:
            result["config_only"].append(entry[0])
        for name in matched:
            hits.setdefault(name, []).append(entry)
        if entry[1] is None:
            result["not_a_number"].append({"key": entry[0], "value": entry[2]})
    model_values = (model_side or {}).get("values") or {}
    if model_side:
        result["model_only"] = [j for j in model_side["joints"] if j not in wrapper["values"]]
    for name in names:
        entries = hits.get(name)
        if not entries:
            result["targets_only"].append(name)
            continue
        if len(entries) > 1:
            result["ambiguous"].append({"joint": name, "keys": [e[0] for e in entries]})
            continue
        value = entries[0][1]
        if value is None:
            continue
        sent, stated = wrapper["values"][name], model_values.get(name)

        def apart(a, b):
            return None if a is None or b is None else abs(a - b) > TOLERANCE

        pairs = {"wrapper_vs_training": apart(sent, value), "wrapper_vs_model": apart(sent, stated),
                 "training_vs_model": apart(value, stated)}
        row = {"joint": name, "key": entries[0][0], "wrapper": sent, "training": value, "model": stated,
               "difference": sent - value, "differs": pairs["wrapper_vs_training"], "pairs": pairs}
        result["counts"]["compared"] += 1
        result["counts"]["differ"] += int(row["differs"])
        result["model_differ"] += int(bool(pairs["wrapper_vs_model"] or pairs["training_vs_model"]))
        result["joints"].append(row)
    result["exit_code"] = 1 if result["counts"]["differ"] or result["model_differ"] else (0 if result["counts"]["compared"] else 2)
    return result


def which(pairs: dict) -> str:
    """Which side stands apart, in words."""
    wt, wm, tm = pairs["wrapper_vs_training"], pairs["wrapper_vs_model"], pairs["training_vs_model"]
    if wm is None:
        return "wrapper differs from training" if wt else ""
    if wt and wm and tm:
        return "all three differ"
    if wt and wm:
        return "wrapper differs from training and model"
    if wt and tm:
        return "training differs from wrapper and model"
    if wm and tm:
        return "model differs from wrapper and training"
    return ""


def summary(result: dict) -> str:
    counts = result["counts"]
    if not counts["compared"]:
        if result["refusal"]:
            why = result["refusal"]
        elif result["ambiguous"] or result["not_a_number"]:
            why = "The training values are not numbers the check can read, or more than one key matches a joint."
        else:
            why = "No joint is named in both files."
        return f"Not compared: no target in {result['targets']} was checked against {result['config']}. This is not a pass. {why}"
    head = (f"At zero action, the wrapper's targets ({result['targets']}, {result['source']}) and the training reference "
            f"({result['config_source']}) differ on {counts['differ']} of {counts['compared']} joints compared")
    if result["model"]:
        head += f"; the model ({result['model']}, {result['model_source']}) differs from one of them on {result['model_differ']}"
    return head + ". This says where they differ, not which is right."


def _num(value: float | None) -> str:
    return "not stated" if value is None else f"{value:.6g}"


def lines(result: dict) -> list[str]:
    out = [summary(result)]
    if result["refusal"]:
        return out
    if result["order"]:
        out.append(f"Targets with no joint names were paired in {result['order']}.")
    for note in result["notes"]:
        out.append(f"Note: {note}")
    for row in result["joints"]:
        flagged = row["differs"] or any(row["pairs"].values())
        mark = "differs" if flagged else "same"
        model = f", model {_num(row['model'])}" if result["model"] else ""
        said = which(row["pairs"])
        out.append(f"  {mark:<8}{row['joint']}: wrapper {_num(row['wrapper'])}, training {_num(row['training'])}{model}"
                   f"  difference {row['difference']:+.6g}" + (f"  ({said})" if said else ""))
    if result["targets_only"]:
        out.append(f"In the targets only (no training entry): {', '.join(result['targets_only'])}")
    if result["config_only"]:
        out.append(f"In the training config only (no target): {', '.join(result['config_only'])}")
    if result["model_only"]:
        out.append(f"In the model only (no target): {', '.join(result['model_only'])}")
    for item in result["ambiguous"]:
        out.append(f"Not compared, {item['joint']} is matched by more than one key: {', '.join(item['keys'])}")
    for item in result["not_a_number"]:
        out.append(f"Not compared, {item['key']} is not a number the check can read: {item['value']}")
    return out


def row(result: dict) -> dict:
    """The ``zero_action`` report row: warn when any pair differs, pass when all compared joints agree,
    info when nothing could be compared."""
    flagged = [r for r in result["joints"] if r["differs"] or any(r["pairs"].values())]
    if result["refusal"]:
        status, explanation = "info", summary(result)
    elif flagged:
        status = "warn"
        shown = "; ".join(f"{r['joint']} wrapper {_num(r['wrapper'])} vs training {_num(r['training'])}"
                          + (f" vs model {_num(r['model'])}" if result["model"] else "")
                          + (f" ({which(r['pairs'])})" if which(r["pairs"]) else "") for r in flagged[:6])
        more = f"; and {len(flagged) - 6} more" if len(flagged) > 6 else ""
        explanation = f"{summary(result)} {shown}{more}."
    elif result["counts"]["compared"]:
        status, explanation = "pass", summary(result)
    else:
        status, explanation = "info", summary(result)
    locations = ([{"kind": "joint", "name": r["joint"], "line": result["lines"].get(r["joint"], 1)} for r in flagged]
                 or [{"kind": "file", "name": "", "line": 1}])
    return {
        "id": "zero_action", "status": status, "explanation": explanation, "threshold": dict(ROW_RULE),
        "measured": {"source": result["source"], "order": result["order"], "compared": result["counts"]["compared"],
                     "differ": result["counts"]["differ"], "model_differ": result["model_differ"],
                     "joints": [r["joint"] for r in flagged]},
        "locations": locations,
    }
