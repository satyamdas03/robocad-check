"""``robocad-check limits MODEL CONFIG [CONFIG...]``: per-joint effort and velocity limits, robot file
against training configs (or another robot file).

It says where the files differ, never which is right.

What is read (nothing is run: Python is read with ``ast``, YAML with ``yaml.compose`` on the safe loader):

* URDF: ``<limit effort= velocity=>`` on each revolute, continuous and prismatic joint.
* MJCF (``mjcf_reader``, which follows default classes as MuJoCo does): per joint, the smallest of
  - the joint's ``actuatorfrcrange`` (already in joint units);
  - an actuator's ``forcerange`` times ``|gear|``, when force-limited;
  - for a motor-type actuator (force = gain x control, no bias), ``ctrlrange`` times ``|gear x gain|``.
  A position or velocity actuator's ``ctrlrange`` is a target, not a force, and is never read as one.
  A joint driven by more than one actuator is named and its actuator limits are not combined. MJCF has
  no velocity limit, so velocity is "not stated".
* Python training configs:
  - Isaac Lab actuator configs (any ``...Cfg(...)`` call with ``joint_names_expr``, e.g. ``DCMotorCfg``):
    ``effort_limit`` / ``effort_limit_sim`` / ``velocity_limit`` / ``velocity_limit_sim`` (and the
    ``joint_effort_limit`` / ``joint_velocity_limit`` names ``gen-cfg`` writes). A value may be a number,
    a module constant, or a dict of regular expressions to numbers.
  - dicts of joint name (or regular expression) to number assigned to a name that says effort, torque,
    velocity, vel or speed together with limit or max (``torque_limits = {...}``, legged_gym style).
  - lists of numbers under such a name, paired with a ``joint_names`` list of the same length in the
    same class or module.
  Anything else (a call, a computed value) is listed as not read, with its line.
* YAML (needs ``pip install 'robocad-check[yaml]'``): the same names as keys; a mapping of joint name or
  regular expression to number; or a group with ``joint_names_expr`` / ``joint_names`` and a number.

Matching: a key with regular-expression characters is matched in full against the joint names, as
Isaac Lab does; any other key must equal a joint name. A joint that keys with different values match is
named as ambiguous and not compared. Joints or keys on one side only are named, never guessed.

Per joint and quantity: model value, config value, ratio (config / model). Values differ when the ratio
is off 1 by more than ``TOLERANCE``.

Exit codes: 0 no difference; 1 at least one difference; 2 bad usage or an unreadable file.
"""
from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from robocad_check import default_pose, isaac_cfg, locate
from robocad_check._vendor import mjcf_reader

TOLERANCE = 0.005  # relative: configs round to a few digits
QUANTITIES = ("effort", "velocity")
UNITS = {"effort": "N m (N for a slide joint)", "velocity": "rad/s (m/s for a slide joint)"}
MODEL_SUFFIXES = (".urdf", ".xml", ".mjcf")
YAML_SUFFIXES = (".yaml", ".yml")
ISAAC_FIELDS = {
    "effort_limit": "effort", "effort_limit_sim": "effort", "joint_effort_limit": "effort",
    "velocity_limit": "velocity", "velocity_limit_sim": "velocity", "joint_velocity_limit": "velocity",
}
REGEX_CHARS = set(".*+?[](){}|^$\\")


class UsageError(Exception):
    """Bad input: the message says what to pass."""


@dataclass
class Entry:
    quantity: str
    key: str  # a joint name, or a regular expression when ``regex``
    regex: bool
    value: float
    field: str
    line: int
    group: str = ""  # Python: the top-level statement it sits in (one robot config per group)


@dataclass
class Side:
    file: str  # the column label: the file, plus [group] when one file holds several configs
    kind: str
    entries: list[Entry] = field(default_factory=list)
    not_read: list[dict] = field(default_factory=list)  # {"field", "line", "text", "patterns"}
    notes: list[str] = field(default_factory=list)
    joints: list[str] = field(default_factory=list)  # model files only
    where: dict = field(default_factory=dict)  # model files: (joint, quantity) -> how the value was read
    source: str = ""  # the file as shown, without [group]
    group: str = ""  # Python: the top-level config the values sit in ("" when not one statement)


def quantity_of(name: str) -> str | None:
    """Which limit a config name holds: effort, velocity or None."""
    text = name.lower()
    tokens = re.split(r"[^a-z]+", text)
    if not ("limit" in text or "max" in tokens or text.startswith("max") or "_max" in text):
        return None
    if "effort" in text or "torque" in text:
        return "effort"
    if "velocity" in text or "vel" in tokens or "speed" in text:
        return "velocity"
    return None


def _is_regex(key: str) -> bool:
    return any(ch in REGEX_CHARS for ch in key)


def _matches(entry: Entry, name: str) -> bool:
    if not entry.regex:
        return entry.key == name
    try:
        return re.fullmatch(entry.key, name) is not None
    except re.error:
        return entry.key == name


# ------------------------------------------------------------------------------------------------
# Robot files

def read_model(path: Path, shown: str) -> Side:
    suffix = path.suffix.lower()
    if suffix == ".urdf":
        return _read_urdf(path, shown)
    if suffix in (".xml", ".mjcf"):
        return _read_mjcf(path, shown)
    raise UsageError(f"{shown}: the first file must be a .urdf or an MJCF .xml")


def _lines(path: Path, fmt: str) -> locate.LineIndex:
    return locate.LineIndex(path.read_text(encoding="utf-8", errors="replace"), fmt)


def _read_urdf(path: Path, shown: str) -> Side:
    from robocad_check import xmlstrict

    with xmlstrict.lenient_reading():
        model = isaac_cfg.read_urdf(path)
        index = _lines(path, "urdf")
    side = Side(file=shown, kind="urdf", source=shown)
    for joint in model.actuated:
        side.joints.append(joint.name)
        line = index.find(locate.Target("joint", joint.name))
        for quantity, value in (("effort", joint.effort), ("velocity", joint.velocity)):
            if value is not None:
                side.entries.append(Entry(quantity, joint.name, False, abs(value), f"limit {quantity}", line))
                side.where[(joint.name, quantity)] = f"{shown}:{line} <limit {quantity}>"
    return side


def _read_mjcf(path: Path, shown: str) -> Side:
    from robocad_check import xmlstrict

    with xmlstrict.lenient_reading():
        doc = mjcf_reader.read_mjcf(path)
        index = _lines(path, "mjcf")
    if doc.error:
        raise UsageError(f"cannot read {shown}: {doc.error}")
    side = Side(file=shown, kind="mjcf", source=shown)
    if doc.unsupported:
        side.notes.append(
            f"{shown} uses {', '.join(doc.unsupported)}, which the reader does not follow: a joint defined there is "
            "not read, so a key listed as config-only may name it."
        )
    driving: dict[str, list] = {}
    for actuator in doc.actuators:
        if actuator.joint:
            driving.setdefault(actuator.joint, []).append(actuator)
    for body in doc.bodies[1:]:
        for joint in body.joints:
            if joint.type in ("free", "ball"):
                continue
            side.joints.append(joint.name)
            sources: list[tuple[float, str]] = []
            if joint.actfrc_limited:
                sources.append((max(abs(v) for v in joint.actfrc_range), "joint actuatorfrcrange"))
            actuators = driving.get(joint.name, [])
            if len(actuators) > 1:
                side.notes.append(f"{joint.name} is driven by {len(actuators)} actuators; their limits are not combined.")
            elif actuators:
                act = actuators[0]
                gear = abs(act.gear)
                if act.forcelimited:
                    sources.append((gear * max(abs(v) for v in act.forcerange), f"<{act.tag}> forcerange x |gear {act.gear:g}|"))
                if act.read and act.direct_gain is not None and act.ctrllimited:
                    sources.append((gear * abs(act.direct_gain) * max(abs(v) for v in act.ctrlrange),
                                    f"<{act.tag}> ctrlrange x |gear {act.gear:g} x gain {act.direct_gain:g}|"))
            if sources:
                value = min(v for v, _ in sources)
                line = index.find(locate.Target("joint", joint.name))
                side.entries.append(Entry("effort", joint.name, False, value, "effort", line))
                how = "; ".join(f"{text} = {v:.6g}" for v, text in sources)
                side.where[(joint.name, "effort")] = f"{shown}:{line} " + (how if len(sources) == 1 else f"smallest of {how}")
    return side


# ------------------------------------------------------------------------------------------------
# Python configs

def _call_name(node: ast.Call) -> str:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return ""


def _target_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _constants(tree: ast.AST) -> dict[str, float | None]:
    """Name -> number for simple ``NAME = number`` assignments; None when assigned two different values."""
    out: dict[str, float | None] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            value = default_pose.number(node.value)
            if value is None:
                continue
            name = node.targets[0].id
            out[name] = value if name not in out or out[name] == value else None
    return out


def _strings(node: ast.AST) -> list[str] | None:
    if isinstance(node, (ast.List, ast.Tuple)) and all(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in node.elts):
        return [e.value for e in node.elts]
    return None


def read_python(path: Path, shown: str) -> Side:
    source = path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise UsageError(f"cannot parse {shown}: {exc}") from exc
    side = Side(file=shown, kind="python", source=shown)
    constants = _constants(tree)
    group_of: dict[int, str] = {}
    for statement in getattr(tree, "body", []):
        # A top-level statement that holds a whole robot config (a class, an ArticulationCfg, an
        # ``actuators`` set, or several actuators) is its own column; a lone actuator stays in the
        # file's shared column, so two actuators naming one joint are still caught as ambiguous.
        target = None
        if isinstance(statement, (ast.Assign, ast.AnnAssign)):
            target = statement.targets[0] if isinstance(statement, ast.Assign) else statement.target
        target_text = ast.unparse(target) if target is not None else ""
        calls = [n for n in ast.walk(statement) if isinstance(n, ast.Call)]
        actuators = [c for c in calls if any(k.arg == "joint_names_expr" for k in c.keywords)]
        whole = (isinstance(statement, ast.ClassDef)
                 or any(_call_name(c).endswith("ArticulationCfg") for c in calls)
                 or "actuators" in target_text.lower()
                 or len(actuators) >= 2)
        if not whole:
            continue
        label = statement.name if isinstance(statement, ast.ClassDef) else (target_text or f"line {statement.lineno}")
        for inner in ast.walk(statement):
            group_of[id(inner)] = label

    def value(node: ast.AST) -> float | None:
        found = default_pose.number(node)
        if found is None and isinstance(node, ast.Name):
            found = constants.get(node.id)
        return found

    def text(node: ast.AST) -> str:
        return (ast.get_source_segment(source, node) or "?").replace("\n", " ")[:80]

    def from_dict(node: ast.Dict, quantity: str, name: str, patterns: list[str] | None = None) -> None:
        for key, item in zip(node.keys, node.values):
            if not (isinstance(key, ast.Constant) and isinstance(key.value, str)):
                continue
            number = value(item)
            if number is None:
                side.not_read.append({"field": name, "line": item.lineno, "text": text(item), "patterns": [key.value],
                                      "group": group_of.get(id(item), "")})
            else:
                side.entries.append(Entry(quantity, key.value, _is_regex(key.value), abs(number), name, key.lineno,
                                          group_of.get(id(key), "")))

    used: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _call_name(node).endswith("Cfg") and any(kw.arg == "joint_names_expr" for kw in node.keywords):
            keywords = {kw.arg: kw for kw in node.keywords if kw.arg}
            patterns = _strings(keywords["joint_names_expr"].value) if "joint_names_expr" in keywords else None
            for name, quantity in ISAAC_FIELDS.items():
                if name not in keywords:
                    continue
                kw = keywords[name]
                used.add(id(kw))
                if isinstance(kw.value, ast.Constant) and kw.value.value is None:
                    continue  # None: Isaac Lab takes the value from the asset
                if isinstance(kw.value, ast.Dict):
                    from_dict(kw.value, quantity, name)
                    continue
                number = value(kw.value)
                if number is None or patterns is None:
                    side.not_read.append({"field": name, "line": kw.value.lineno, "text": text(kw.value), "patterns": patterns or [],
                                          "group": group_of.get(id(kw), "")})
                    continue
                for pattern in patterns:
                    side.entries.append(Entry(quantity, pattern, _is_regex(pattern), abs(number), name, kw.value.lineno,
                                              group_of.get(id(kw), "")))

    for scope in ast.walk(tree):
        body = getattr(scope, "body", None)
        if not isinstance(body, list):
            continue
        names_list = None
        for statement in body:
            if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
                target = _target_name(statement.targets[0]) or ""
                strings = _strings(statement.value)
                if strings is not None and "name" in target.lower() and any(w in target.lower() for w in ("joint", "dof", "motor")):
                    names_list = strings
        for statement in body:
            if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
                target, node = _target_name(statement.targets[0]), statement.value
            elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
                target, node = _target_name(statement.target), statement.value
            else:
                continue
            quantity = quantity_of(target or "")
            if quantity is None:
                continue
            if isinstance(node, ast.Dict):
                from_dict(node, quantity, target)
            elif isinstance(node, (ast.List, ast.Tuple)):
                numbers = [value(e) for e in node.elts]
                if names_list is not None and len(names_list) == len(numbers) and None not in numbers:
                    for joint, number in zip(names_list, numbers):
                        side.entries.append(Entry(quantity, joint, False, abs(number), target, node.lineno, group_of.get(id(node), "")))
                else:
                    side.not_read.append({"field": target, "line": node.lineno, "text": text(node), "patterns": [],
                                          "why": "a list not paired with a joint_names list of the same length", "group": group_of.get(id(node), ""),
                                          "values": numbers})
            elif not (target or "").lower().startswith("soft_"):  # legged_gym soft_* limits are fractions
                side.not_read.append({"field": target, "line": node.lineno, "text": text(node), "patterns": [],
                                      "why": "a single value not tied to joints", "group": group_of.get(id(node), "")})
    for node in ast.walk(tree):  # keywords outside actuator configs: torque_limits={...}, replace(cfg, dof_effort_limit_list=[...])
        if not isinstance(node, ast.Call):
            continue
        names_kw = next((_strings(k.value) for k in node.keywords if k.arg and "name" in k.arg.lower()
                         and any(w in k.arg.lower() for w in ("joint", "dof", "motor")) and _strings(k.value) is not None), None)
        for kw in node.keywords:
            if not kw.arg or id(kw) in used:
                continue
            quantity = quantity_of(kw.arg)
            if quantity is None:
                continue
            if isinstance(kw.value, ast.Dict):
                from_dict(kw.value, quantity, kw.arg)
            elif isinstance(kw.value, (ast.List, ast.Tuple)):
                numbers = [value(e) for e in kw.value.elts]
                if names_kw is not None and len(names_kw) == len(numbers) and None not in numbers:
                    for joint, number in zip(names_kw, numbers):
                        side.entries.append(Entry(quantity, joint, False, abs(number), kw.arg, kw.value.lineno, group_of.get(id(kw), "")))
                else:
                    side.not_read.append({"field": kw.arg, "line": kw.value.lineno, "text": text(kw.value), "patterns": [],
                                          "why": "a list not paired with a joint_names list of the same length", "group": group_of.get(id(kw), ""),
                                          "values": numbers})
    return _split(side)


def _split(side: Side) -> list[Side]:
    """One column per top-level config when a Python file holds several (each ``X_CFG.actuators = {...}``
    or ``X = ArticulationCfg(...)`` is its own robot config); one column otherwise."""
    groups = list(dict.fromkeys(e.group for e in sorted(side.entries, key=lambda e: e.line)))
    if len(groups) <= 1:
        side.group = groups[0] if groups else ""
        return [side]
    out = []
    for group in groups:
        part = Side(file=f"{side.file} [{group}]", kind=side.kind, source=side.source, notes=list(side.notes), group=group)
        part.entries = [e for e in side.entries if e.group == group]
        part.not_read = [item for item in side.not_read if item.get("group", "") == group]
        out.append(part)
    stray = [item for item in side.not_read if item.get("group", "") not in groups]
    if stray:
        out[0].not_read += stray
    return out


# ------------------------------------------------------------------------------------------------
# YAML configs

def read_yaml(path: Path, shown: str) -> Side:
    try:
        import yaml
    except ImportError as exc:
        raise UsageError("YAML configs need PyYAML: pip install 'robocad-check[yaml]'") from exc
    try:
        root = yaml.compose(path.read_text(encoding="utf-8"), Loader=yaml.SafeLoader)
    except yaml.YAMLError as exc:
        raise UsageError(f"cannot parse {shown}: {exc}") from exc
    side = Side(file=shown, kind="yaml", source=shown)

    def number(node) -> float | None:
        if not isinstance(node, yaml.ScalarNode) or node.tag.endswith(":str") and node.style:
            return None
        try:
            found = float(node.value)
        except (TypeError, ValueError):
            return None
        return found if math.isfinite(found) else None

    def strings(node) -> list[str] | None:
        if isinstance(node, yaml.SequenceNode) and all(isinstance(n, yaml.ScalarNode) for n in node.value):
            return [n.value for n in node.value]
        return None

    def line(node) -> int:
        return node.start_mark.line + 1

    def walk(node) -> None:
        if isinstance(node, yaml.SequenceNode):
            for child in node.value:
                walk(child)
            return
        if not isinstance(node, yaml.MappingNode):
            return
        pairs = [(k.value, k, v) for k, v in node.value if isinstance(k, yaml.ScalarNode)]
        patterns = next((strings(v) for name, _, v in pairs if name == "joint_names_expr"), None)
        names = next((strings(v) for name, _, v in pairs if name == "joint_names"), None)
        group = patterns if patterns is not None else names
        for name, key, item in pairs:
            quantity = quantity_of(name)
            if quantity is None:
                walk(item)
                continue
            if isinstance(item, yaml.MappingNode):
                for joint_key, joint_value in item.value:
                    found = number(joint_value)
                    if found is None:
                        side.not_read.append({"field": name, "line": line(joint_value), "text": str(joint_value.value)[:80], "patterns": [joint_key.value]})
                    else:
                        side.entries.append(Entry(quantity, joint_key.value, _is_regex(joint_key.value), abs(found), name, line(joint_key)))
            elif isinstance(item, yaml.SequenceNode):
                values = [number(n) for n in item.value]
                if names is not None and len(names) == len(values) and None not in values:
                    for joint, found in zip(names, values):
                        side.entries.append(Entry(quantity, joint, False, abs(found), name, line(key)))
                else:
                    side.not_read.append({"field": name, "line": line(key), "text": "a list", "patterns": [],
                                          "why": "a list not paired with a joint_names list of the same length", "values": values})
            else:
                found = number(item)
                if found is None or group is None:
                    side.not_read.append({"field": name, "line": line(key), "text": str(getattr(item, "value", ""))[:80],
                                          "patterns": group or [], "why": None if group else "a single value not tied to joints"})
                else:
                    for pattern in group:
                        side.entries.append(Entry(quantity, pattern, _is_regex(pattern) and group is patterns, abs(found), name, line(key)))

    if root is not None:
        walk(root)
    return [side]


def read_config(path: Path, shown: str) -> list[Side]:
    """One side per config in the file (a Python file with several robot configs gives several)."""
    suffix = path.suffix.lower()
    if suffix in MODEL_SUFFIXES:
        return [read_model(path, shown)]
    if suffix == ".py":
        return read_python(path, shown)
    if suffix in YAML_SUFFIXES:
        return read_yaml(path, shown)
    raise UsageError(f"{shown}: a config must be .py, .yaml / .yml, .urdf or an MJCF .xml")


# ------------------------------------------------------------------------------------------------
# The comparison

def _model_value(side: Side, joint: str, quantity: str) -> float | None:
    for entry in side.entries:
        if entry.quantity == quantity and entry.key == joint:
            return entry.value
    return None


ORDER_NOTE = "in the model's joint order: the config names no joints"


def _pair_in_model_order(side: Side, model: Side) -> None:
    """A list of limits with no joint names beside it (``motor_effort_limit_list: [...]``) is paired with
    the model's joints in order, but only for an MJCF model (its document order is MuJoCo's) and only
    when the list has exactly one value per joint; the field then says so. Any other unnamed list stays
    not read."""
    kept = []
    for item in side.not_read:
        values = item.get("values")
        quantity = quantity_of(item.get("field") or "")
        if values and model.kind != "mjcf":
            # MJCF document order is MuJoCo's joint order; a URDF's need not be the simulator's.
            item["why"] = "a list with no joint names: read in joint order only against an MJCF model, whose order is MuJoCo's"
            kept.append(item)
        elif quantity and values and None not in values and len(values) == len(model.joints):
            field_name = f"{item['field']} ({ORDER_NOTE})"
            for joint, number in zip(model.joints, values):
                side.entries.append(Entry(quantity, joint, False, abs(number), field_name, item["line"], item.get("group", "")))
            side.notes.append(f"{item['field']} (line {item['line']}) has {len(values)} values and no joint names; "
                              f"read {ORDER_NOTE} ({len(model.joints)} joints).")
        else:
            kept.append(item)
    side.not_read[:] = kept


def check(model_path: Path, config_paths: list[Path], *, names: list[str] | None = None) -> dict:
    """The per-joint table. ``names``: how to show each file (model first); default: the file names."""
    paths = [Path(model_path), *map(Path, config_paths)]
    shown = names or [p.name for p in paths]
    for path, label in zip(paths, shown):
        if not path.is_file():
            raise UsageError(f"{label} is not a file")
    model = read_model(paths[0], shown[0])
    sides = [side for path, label in zip(paths[1:], shown[1:]) for side in read_config(path, label)]
    result = {
        "model": shown[0], "config_files": list(shown[1:]), "tolerance": TOLERANCE, "units": dict(UNITS), "notes": list(model.notes),
        "columns": [], "joints": [], "counts": {"compared": 0, "differ": 0}, "exit_code": 0,
    }
    rows: dict[tuple[str, str], dict] = {}
    for joint in model.joints:
        for quantity in QUANTITIES:
            rows[(joint, quantity)] = {"joint": joint, "quantity": quantity, "values": []}
    for side in sides:
        _pair_in_model_order(side, model)
        column = {"file": side.file, "source": side.source, "config": side.group, "kind": side.kind, "config_only": [], "model_only": {q: [] for q in QUANTITIES},
                  "ambiguous": [], "not_read": side.not_read, "notes": side.notes}
        for entry in side.entries:
            if not any(_matches(entry, joint) for joint in model.joints) and entry.key not in column["config_only"]:
                column["config_only"].append(entry.key)
        for joint in model.joints:
            for quantity in QUANTITIES:
                stated = _model_value(model, joint, quantity)
                cell = {"file": side.file, "model": stated, "model_where": model.where.get((joint, quantity)),
                        "config": None, "where": None, "field": None, "ratio": None, "differs": None}
                hits = [e for e in side.entries if e.quantity == quantity and _matches(e, joint)]
                values = sorted({e.value for e in hits})
                if len(values) > 1:
                    column["ambiguous"].append({"joint": joint, "quantity": quantity, "entries": [
                        {"key": e.key, "value": e.value, "where": f"{side.source or side.file}:{e.line}"} for e in hits]})
                elif hits:
                    first = hits[0]
                    cell.update(config=first.value, where=f"{side.source or side.file}:{first.line}", field=first.field)
                    if stated is not None:
                        cell["ratio"] = first.value / stated if stated else None
                        cell["differs"] = abs(first.value / stated - 1.0) > TOLERANCE if stated else first.value != 0.0
                        result["counts"]["compared"] += 1
                        result["counts"]["differ"] += int(cell["differs"])
                elif stated is not None and not any(_matches_any(item.get("patterns") or [], joint) for item in side.not_read):
                    column["model_only"][quantity].append(joint)
                rows[(joint, quantity)]["values"].append(cell)
        result["columns"].append(column)
    result["joints"] = [row for row in rows.values()
                        if any(cell["model"] is not None or cell["config"] is not None for cell in row["values"])]
    result["exit_code"] = 1 if result["counts"]["differ"] else 0
    return result


def tag(result: dict, walk, model_path: Path, config_paths: list[Path]) -> dict:
    """Tag the model and each config with ``walk``'s training-path tag (``trainpath.Walk``)."""
    result["training_path"] = walk.summary()
    result["model_training_path"] = walk.tag(Path(model_path).resolve())
    from robocad_check import trainpath  # a sibling module; imported here so limits stays usable alone

    by_label = dict(zip(result["config_files"], config_paths))
    for column in result["columns"]:
        path = Path(by_label[column["source"]]).resolve()
        group = column.get("config") or ""
        if group and not group.startswith("line "):
            column["training_path"] = walk.tag_name(path, trainpath._base(ast.parse(group, mode="eval").body)
                                                    if trainpath._parses(group) else group)
        else:
            column["training_path"] = walk.tag(path)
    return result


def _matches_any(patterns: list[str], joint: str) -> bool:
    return any(_matches(Entry("", p, _is_regex(p), 0.0, "", 0), joint) for p in patterns)


def differences(result: dict) -> list[dict]:
    return [
        {"joint": row["joint"], "quantity": row["quantity"], "model": cell["model"], "config": cell["config"],
         "ratio": cell["ratio"], "file": cell["file"], "where": cell["where"], "model_where": cell["model_where"]}
        for row in result["joints"] for cell in row["values"] if cell["differs"]
    ]


def _num(value: float | None) -> str:
    return "not stated" if value is None else f"{value:.6g}"


def summary(result: dict) -> str:
    counts = result["counts"]
    files = ", ".join(c["file"] for c in result["columns"])
    if counts["differ"]:
        return (f"Limits in {result['model']} and {files} differ on {counts['differ']} of {counts['compared']} joint values "
                "compared. This says where they differ, not which is right.")
    if counts["compared"]:
        return f"Limits in {result['model']} and {files} agree within {TOLERANCE:.1%} on all {counts['compared']} joint values compared."
    return f"No joint limit could be compared between {result['model']} and {files}."


def lines(result: dict) -> list[str]:
    out = [summary(result)]
    for note in result["notes"]:
        out.append(f"Note: {note}")
    for column in result["columns"]:
        for note in column["notes"]:
            out.append(f"Note ({column['file']}): {note}")
    if "training_path" in result:
        walk = result["training_path"]
        task = f", --task {walk['task']}" if walk.get("task") else ""
        out.append(f"Training path from --entry {walk['entry']}{task}:")
        out.append(f"  {result['model']}: {result['model_training_path']}")
        for column in result["columns"]:
            out.append(f"  {column['file']}: {column['training_path']}")
        for item in walk["not_followed"]:
            out.append(f"  could not follow: {item['file']}:{item['line']} {item['why']}")
    unstated: dict[tuple[str, str], int] = {}
    for row in result["joints"]:
        for cell in row["values"]:
            if cell["model"] is None:  # nothing to compare against: counted below, not listed
                if cell["config"] is not None:
                    unstated[(cell["file"], row["quantity"])] = unstated.get((cell["file"], row["quantity"]), 0) + 1
                continue
            mark = "differs" if cell["differs"] else ("same" if cell["differs"] is False else "-")
            ratio = "" if cell["ratio"] is None else f"  ratio {cell['ratio']:.3f}"
            where = f" ({cell['where']})" if cell["where"] else ""
            out.append(f"  {mark:<8}{row['joint']} {row['quantity']}: {result['model']} {_num(cell['model'])}, "
                       f"{cell['file']} {_num(cell['config'])}{where}{ratio}")
    for (label, quantity), count in unstated.items():
        out.append(f"{label}: {count} {quantity} values not compared ({result['model']} states no {quantity} limit for those joints)")
    for column in result["columns"]:
        label = column["file"]
        if column["config_only"]:
            out.append(f"In {label} only (matches no joint in {result['model']}): {', '.join(column['config_only'])}")
        for quantity, joints in column["model_only"].items():
            if joints:
                out.append(f"No {quantity} limit for these joints in {label}: {', '.join(joints)}")
        for item in column["ambiguous"]:
            keys = ", ".join(f"{e['key']}={e['value']:g} ({e['where']})" for e in item["entries"])
            out.append(f"Not compared, {item['joint']} {item['quantity']} is matched by keys with different values in {label}: {keys}")
        for item in column["not_read"]:
            why = item.get("why") or "not a number the check can read"
            out.append(f"Not read: {label}:{item['line']} {item['field']} = {item['text']} ({why})")
        for note in column["notes"]:
            out.append(f"Note: {note}")
    out.append(f"exit {result['exit_code']}")
    return out


# ------------------------------------------------------------------------------------------------
# The row in a model report (--limits-config)

ROW_RULE = {
    "rule": "per-joint effort and velocity limits in the robot file and each --limits-config agree within 0.5%",
    "source": "robocad-check limits (it says where they differ, not which is right)",
}


def row(result: dict) -> dict:
    diffs = differences(result)
    files = ", ".join(c["file"] for c in result["columns"])
    counts = result["counts"]
    if diffs:
        shown = "; ".join(f"{d['joint']} {d['quantity']} {_num(d['model'])} here vs {_num(d['config'])} ({d['where']})" for d in diffs[:6])
        more = f"; and {len(diffs) - 6} more" if len(diffs) > 6 else ""
        status = "warn"
        explanation = (f"Joint limits differ from {files} on {len(diffs)} of {counts['compared']} values compared: {shown}{more}. "
                       "This says where they differ, not which is right.")
    elif counts["compared"]:
        status = "pass"
        explanation = f"Joint limits agree with {files} within {TOLERANCE:.1%} on all {counts['compared']} values compared."
    else:
        status = "info"
        explanation = f"No joint limit could be compared with {files}: no joint name or key matched, or no value was stated on both sides."
    return {
        "id": "config_limits",
        "status": status,
        "measured": {
            "configs": list(result["config_files"]),
            "columns": [c["file"] for c in result["columns"]],
            "config_names": {c["file"]: c["config"] for c in result["columns"] if c.get("config")},
            "compared": counts["compared"],
            "differ": diffs,
            "config_only": {c["file"]: c["config_only"] for c in result["columns"] if c["config_only"]},
            "ambiguous": [dict(item, file=c["file"]) for c in result["columns"] for item in c["ambiguous"]],
            "not_read": [dict(item, file=c["file"]) for c in result["columns"] for item in c["not_read"]],
        },
        "threshold": dict(ROW_RULE),
        "explanation": explanation,
    }
