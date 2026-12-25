"""``robocad-check limits MODEL CONFIG [CONFIG...]``: per-joint effort and velocity limits, armature and
drive gains, robot file against training configs (or another robot file).

It says where the files differ, never which is right.

What is read (nothing is run: Python is read with ``ast``, YAML with ``yaml.compose`` on the safe loader):

* URDF: ``<limit effort= velocity=>`` on each revolute, continuous and prismatic joint.
* MJCF (``mjcf_reader``, which follows default classes as MuJoCo does): per joint, the smallest of
  - the joint's ``actuatorfrcrange`` (already in joint units);
  - an actuator's ``forcerange`` times ``|gear|``, when force-limited;
  - for a motor-type actuator (force = gain x control, no bias), ``ctrlrange`` times ``|gear x gain|``.
  A position or velocity actuator's ``ctrlrange`` is a target, not a force, and is never read as one.
  ``<include>`` files are spliced in first, as MuJoCo does (0.1.18); each value names the file it sits in.
  Drive gains (0.1.18): one position-type actuator gives stiffness = kp x gear^2 and damping = the joint's
  damping + kv x gear^2 (Isaac Lab's drive damping is a velocity gain; MuJoCo adds joint damping and kv). A
  ``<motor>`` actuator or none leaves the gains to controller code: not compared, with that reason. A kv from
  ``dampratio`` is not read. ``<option timestep>`` gives the physics step.
  A joint driven by more than one actuator is named and its actuator limits are not combined. MJCF has
  no velocity limit, so velocity is "not stated".
* Python training configs:
  - Isaac Lab actuator configs (any ``...Cfg(...)`` call with ``joint_names_expr``, e.g. ``DCMotorCfg``):
    ``effort_limit`` / ``effort_limit_sim`` / ``velocity_limit`` / ``velocity_limit_sim`` (and the
    ``joint_effort_limit`` / ``joint_velocity_limit`` names ``gen-cfg`` writes). A value may be a number,
    a module constant, or a dict of regular expressions to numbers. ``stiffness`` and ``damping`` are the
    drive's PD gains (0.1.18). ``sim.dt`` / ``SimulationCfg(dt=...)`` and ``decimation`` set as numbers in a
    config give the training physics step and policy period (``--sim-dt`` / ``--decimation`` otherwise).
  - dicts of joint name (or regular expression) to number assigned to a name that says effort, torque,
    velocity, vel or speed together with limit or max (``torque_limits = {...}``, legged_gym style).
  - lists of numbers under such a name, paired with a ``joint_names`` list of the same length in the
    same class or module.
  Values are folded from constants (``pyread``: arithmetic on names, comprehensions over literal lists,
  names imported from modules inside ``root``); a value computed at run time (a call, ``os.environ``) is
  listed as "computed at run time: not read", with its line, never guessed.
  Torque-speed curve actuators (Isaac Lab ``DCMotorCfg`` and its network variants, ``RemotizedPDActuatorCfg``,
  and config classes with ``Y1``/``Y2``/``X1``/``X2`` whose actuator reads them in its own effort clip) give
  three numbers, each on its own row: peak torque (``peak``, against the model's effort), continuous clip
  (effort) and no-load speed (velocity). ``FORMULAS`` says the curve assumed. Any other actuator class with
  its own clip is listed as "curve not read" with its line.
* Limits recorded in the user's own simulator (``record_limits`` writes the JSON): one column, ``--recorded``.
* YAML (needs ``pip install 'robocad-check[yaml]'``): the same names as keys; a mapping of joint name or
  regular expression to number; or a group with ``joint_names_expr`` / ``joint_names`` and a number.

Matching: a key with regular-expression characters is matched in full against the joint names, as
Isaac Lab does; any other key must equal a joint name. A joint that keys with different values match is
named as ambiguous and not compared. Joints or keys on one side only are named, never guessed.

Per joint and quantity: model value, config value, ratio (config / model). Values differ when the ratio
is off 1 by more than ``TOLERANCE``.

Joint range (0.1.28), only where the user names two robot files: the total travel of each joint in both,
since two files can put zero in different places. It differs when one is more than ``RANGE_TOLERANCE`` above
the other. Names match exactly, or after dropping a trailing ``_joint``. Files are never paired automatically:
two hardware versions of one robot differ for good reasons.

Exit codes: 0 no difference; 1 at least one difference; 2 bad usage, an unreadable file, or nothing compared
with one of the files given (0.1.28: an actuator ledger in a layout this does not read used to end in 0).
"""
from __future__ import annotations

import ast
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from robocad_check import default_pose, isaac_cfg, locate, pyread
from robocad_check._vendor import mjcf_reader
from robocad_check._vendor import model_checks_angle

TOLERANCE = 0.005  # relative: configs round to a few digits
RANGE_TOLERANCE = 0.25  # two robot files' joint travel: relative to the smaller
FULL_TURN = 359.0  # degrees of travel a hinge has when its range is only a placeholder (+-pi, rounded)
QUANTITIES = ("effort", "velocity", "armature", "stiffness", "damping")
UNITS = {"effort": "N m (N for a slide joint)", "velocity": "rad/s (m/s for a slide joint)",
         "armature": "kg m^2 (kg for a slide joint): rotor inertia added to the joint",
         "stiffness": "N m/rad (N/m for a slide joint): position gain of the joint's drive",
         "damping": "N m s/rad (N s/m for a slide joint): velocity gain of the drive; in MuJoCo, joint damping plus the actuator's kv"}
GAINS = ("stiffness", "damping")
MODEL_SUFFIXES = (".urdf", ".xml", ".mjcf")
YAML_SUFFIXES = (".yaml", ".yml")
ISAAC_FIELDS = {  # Isaac Lab before and after the actuator_* / joint_* renames
    "effort_limit": "effort", "actuator_effort_limit": "effort", "effort_limit_sim": "effort", "joint_effort_limit": "effort",
    "velocity_limit": "velocity", "actuator_velocity_limit": "velocity", "velocity_limit_sim": "velocity",
    "joint_velocity_limit": "velocity",
    "armature": "armature",
    "stiffness": "stiffness", "damping": "damping",  # 0.1.18: the drive's PD gains
}
# A name that holds armature values: ``armature``, ``dof_armature_list``, ``joint_armature``. Names with more
# words (``armature_range``, ``armature_randomization``, ``apply_dof_armature_in_isaacgym``) are not values.
ARMATURE_NAME = re.compile(r"(dof_|joint_|motor_)?armatures?(_list|_values)?")
ASSET_FIELD = re.compile(r"(urdf|xml|mjcf|usd|asset|model)?_?(file|path)", re.IGNORECASE)
ASSET_SUFFIXES = (".urdf", ".xml", ".mjcf", ".usd", ".usda", ".usdc")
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
    role: str = ""  # a curve actuator's number: "peak", "continuous" or "no_load" (see ROLES)
    origin: str = ""  # "file:line" when the value sits in another file (a class default reached by an import)
    info: bool = False  # shown, never counted: a DC motor's peak (saturation_effort), above its clip by design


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
    curves: list[dict] = field(default_factory=list)  # Python: each torque-speed curve actuator read
    note_groups: dict = field(default_factory=dict)  # Python: note -> the config (group) it belongs to
    # Python: humanoid-gym ``class safety: torque_limit = f`` (training clips each torque at f x the effort
    # of the URDF in ``class asset: file``): {"factor", "line", "group", "asset", "asset_line"}
    scales: list[dict] = field(default_factory=list)
    # MJCF model: joint -> why MuJoCo applies no torque limit to it (one actuator, read, with no force or
    # control bound that limits torque). Compared with a config's cap as a difference (12 Dec 2026, TienKung).
    unbounded: dict = field(default_factory=dict)
    # model files: (joint, quantity) -> why the value is MuJoCo's default (armature not set: 0)
    defaults: dict = field(default_factory=dict)
    # Python: the robot files a config loads ([(field, value, line)]), to compare only the config that loads the model
    assets: list = field(default_factory=list)
    driven: set = field(default_factory=set)  # MJCF: joints an actuator drives (a passive linkage joint is not expected in a config)
    timing: dict = field(default_factory=dict)  # MJCF: {"timestep", "set", "where"}; Python: {"dt", "decimation"} -> (value, where)
    asset_groups: dict = field(default_factory=dict)  # Python, before the split: group -> assets
    ranges: dict = field(default_factory=dict)  # model files: joint -> Travel
    unit_unknown: str = ""  # why this file's hinge ranges have no angle unit of their own


@dataclass
class Travel:
    slide: bool
    ends: tuple[float, float] | None  # rad, or m for a slide; None: the file sets no limit
    where: str


def quantity_of(name: str) -> str | None:
    """Which value a config name holds: effort, velocity, armature or None."""
    text = name.lower()
    if ARMATURE_NAME.fullmatch(text):
        return "armature"
    tokens = re.split(r"[^a-z]+", text)
    if not ("limit" in text or "max" in tokens or text.startswith("max") or "_max" in text):
        return None
    effort_word = "effort" in text or "torque" in text
    speed_word = "velocity" in text or "vel" in tokens or "speed" in text
    if effort_word and speed_word:
        # ``effort_weaken_velocity_limit`` (Leju LejuLab-Train, 13 Dec 2026): the speed where the effort
        # limit starts to fall, neither an effort limit nor a velocity limit, so not compared.
        return None
    if effort_word:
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

def read_model(path: Path, shown: str, allowed: Path | None = None) -> Side:
    """``allowed``: the folder an MJCF's included files must sit in (default: the model's folder)."""
    suffix = path.suffix.lower()
    if suffix == ".urdf":
        return _read_urdf(path, shown)
    if suffix in (".xml", ".mjcf"):
        return _read_mjcf(path, shown, allowed)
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
        ends = None if joint.kind == "continuous" or joint.lower is None and joint.upper is None else (joint.lower or 0.0, joint.upper or 0.0)
        side.ranges[joint.name] = Travel(joint.kind == "prismatic", ends, f"{shown}:{line}")
        for quantity, value in (("effort", joint.effort), ("velocity", joint.velocity)):
            if value is not None:
                side.entries.append(Entry(quantity, joint.name, False, abs(value), f"limit {quantity}", line))
                side.where[(joint.name, quantity)] = f"{shown}:{line} <limit {quantity}>"
    return side


class _FileLines:
    """Joint lines across an MJCF and the files it includes: the first file that defines the joint."""

    def __init__(self, files: list[Path], shown: str):
        self.files = files
        self.shown = shown
        self.indexes: dict[Path, locate.LineIndex] = {}

    def label(self, file: Path) -> str:
        if file == self.files[0]:
            return self.shown
        try:
            return file.relative_to(self.files[0].parent).as_posix()
        except ValueError:
            return file.name

    def find(self, joint: str) -> tuple[str, int]:
        for file in self.files:
            if file not in self.indexes:
                self.indexes[file] = _lines(file, "mjcf")
            index = self.indexes[file]
            if ("joint", joint) in index._elements:
                return self.label(file), index.find(locate.Target("joint", joint))
        return self.shown, 1

    def actuator(self, joint: str) -> str | None:
        """Where the actuator element naming ``joint`` sits ("file:line"), or None."""
        pattern = re.compile(r"<(position|general|motor|velocity|intvelocity|damper|cylinder|muscle|adhesion)\b[^>]*\bjoint\s*=\s*[\"']"
                             + re.escape(joint) + r"[\"']")
        for file in self.files:
            for number, text in enumerate(file.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if pattern.search(text) and not text.lstrip().startswith("<!--"):
                    return f"{self.label(file)}:{number}"
        return None

    def option(self) -> tuple[str, int]:
        """Where the last <option timestep=...> sits."""
        found = (self.shown, 0)
        for file in self.files:
            for number, text in enumerate(file.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if re.search(r"<option\b[^>]*\btimestep\s*=", text) and "<!--" not in text:
                    found = (self.label(file), number)
        return found


def _read_mjcf(path: Path, shown: str, allowed: Path | None = None) -> Side:
    from robocad_check import xmlstrict

    with xmlstrict.lenient_reading():
        doc = mjcf_reader.read_mjcf(path, follow_includes=True, allowed=allowed)
    if doc.error:
        raise UsageError(f"cannot read {shown}: {doc.error}")
    files = [Path(f) for f in doc.files] or [Path(path)]
    finder = _FileLines(files, shown)
    side = Side(file=shown, kind="mjcf", source=shown)
    if len(files) > 1:
        side.notes.append(f"{shown} includes {len(files) - 1} file(s), read as MuJoCo splices them: "
                          + ", ".join(finder.label(f) for f in files[1:]) + ".")
    # A part with no <compiler> takes the angle unit of the file that includes it: read as degrees alone, its
    # ranges would look 57 times too small (0.1.27, found on a published arm).
    includers = [] if doc.compiler else model_checks_angle.radian_includers(path)
    if includers:
        side.notes.append(f'{shown} has no <compiler>; {", ".join(includers)} includes it and sets angle="radian", so its joint ranges are read as radians.')
    elif model_checks_angle.range_units_doc(doc)["status"] in ("warn", "fail"):
        looks = "its joint ranges look like radians, and MuJoCo reads them as degrees unless <compiler> sets angle=\"radian\""
        if doc.compiler:
            side.notes.append(f"{shown}: {looks}. Add it, or name the file that includes this one, if that is what you load.")
        else:
            side.unit_unknown = f"{shown} has no <compiler>: {looks} in the file that includes it. Name that file instead"
    where, line = finder.option()
    side.timing = {"timestep": doc.timestep, "set": doc.timestep_set, "integrator": doc.integrator, "eulerdamp": doc.eulerdamp,
                   "where": f"{where}:{line}" if doc.timestep_set else "no <option timestep>, MuJoCo's default"}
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
            if actuators:
                side.driven.add(joint.name)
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
            if not sources and len(actuators) == 1 and actuators[0].read and not doc.unsupported:
                act = actuators[0]
                if act.direct_gain is not None:  # force = gain x control, and the control has no range
                    side.unbounded[joint.name] = f"one <{act.tag}> actuator, no forcerange or ctrlrange"
                else:
                    side.unbounded[joint.name] = f"one <{act.tag}> actuator, no forcerange, so its torque is not capped"
            file_label, line = finder.find(joint.name)
            unit = 180.0 / math.pi if includers and joint.type != "slide" else 1.0
            side.ranges[joint.name] = Travel(joint.type == "slide", tuple(v * unit for v in joint.range) if joint.limited else None, f"{file_label}:{line}")
            side.entries.append(Entry("armature", joint.name, False, abs(joint.armature), "armature", line))
            if joint.armature_set:
                side.where[(joint.name, "armature")] = f"{file_label}:{line} armature"
            else:
                side.where[(joint.name, "armature")] = f"{file_label}:{line} armature not set (MuJoCo default 0)"
                side.defaults[(joint.name, "armature")] = "not set, MuJoCo default"
            if sources:
                value = min(v for v, _ in sources)
                side.entries.append(Entry("effort", joint.name, False, value, "effort", line))
                how = "; ".join(f"{text} = {v:.6g}" for v, text in sources)
                side.where[(joint.name, "effort")] = f"{file_label}:{line} " + (how if len(sources) == 1 else f"smallest of {how}")
            _mjcf_gains(side, joint, actuators, f"{file_label}:{line}", line,
                        finder.actuator(joint.name) if actuators else None)
    return side


def _mjcf_gains(side: Side, joint, actuators: list, where: str, line: int, act_where: str | None = None) -> None:
    """The drive's PD gains as MuJoCo applies them: one position-type actuator (kp read) gives stiffness
    kp x gear^2 and damping = joint damping + kv x gear^2. A <motor> (force = gain x control) or no
    actuator leaves the gains to controller code outside the MJCF: not stated, with the reason."""
    act = actuators[0] if len(actuators) == 1 else None
    if act is None or not act.read or act.kp is None:
        why = ("no actuator drives it" if not actuators else f"{len(actuators)} actuators drive it" if len(actuators) > 1
               else f"its <{act.tag}> actuator has no position gain" if act.read else f"its <{act.tag}> actuator's defaults were not read")
        for quantity in GAINS:
            side.defaults[(joint.name, quantity)] = f"{why}: PD gains, if any, are in controller code, not the MJCF"
        return
    gear2 = act.gear * act.gear
    side.entries.append(Entry("stiffness", joint.name, False, abs(act.kp) * gear2, "stiffness", line))
    side.where[(joint.name, "stiffness")] = f"{act_where or where} <{act.tag}> kp {act.kp:g}" + (f" x gear^2 {gear2:g}" if gear2 != 1.0 else "")
    if not act.kv_read:
        side.defaults[(joint.name, "damping")] = f"<{act.tag}> kv comes from dampratio (needs the mass matrix): not read"
        return
    kv = (act.kv or 0.0) * gear2
    side.entries.append(Entry("damping", joint.name, False, joint.damping + kv, "damping", line))
    side.where[(joint.name, "damping")] = (f"{where} joint damping {joint.damping:g} + <{act.tag}> kv {kv:g}"
                                           + (f" ({act_where})" if act_where else ""))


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


def _strings(node: ast.AST) -> list[str] | None:
    if isinstance(node, (ast.List, ast.Tuple)) and all(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in node.elts):
        return [e.value for e in node.elts]
    return None


# ------------------------------------------------------------------------------------------------
# Torque-speed curves

CURVE_FIELDS = {"saturation_effort", "Y1", "Y2", "X1", "X2", "joint_parameter_lookup"}
UNBOUNDED = 1e8  # a curve parameter this large (the 1e9 class defaults) states no limit
ROLES = {"peak": "peak torque", "continuous": "continuous clip", "no_load": "no-load speed",
         "unused": "not used by this curve's clip", "safety_clip": "training clip"}
SAFETY_FIELD = "safety.torque_limit"
# Isaac Lab actuator configs by class name: the curve each applies (None: no curve, a plain clip).
KNOWN_ACTUATORS = {
    "ActuatorBaseCfg": None, "ImplicitActuatorCfg": None, "DelayedImplicitActuatorCfg": None,
    "IdealPDActuatorCfg": None, "DelayedPDActuatorCfg": None,
    "DCMotorCfg": "dc_motor", "ActuatorNetMLPCfg": "dc_motor", "ActuatorNetLSTMCfg": "dc_motor",
    "RemotizedPDActuatorCfg": "angle_table",
    "BamActuatorCfg": "unknown",
    # mjlab (13 Dec 2026, pal_mjlab TALOS): built-in MuJoCo actuators; effort_limit becomes the actuator's
    # force range, so it is the clip, like Isaac Lab's implicit actuator.
    "BuiltinPositionActuatorCfg": None, "BuiltinMotorActuatorCfg": None, "BuiltinVelocityActuatorCfg": None,
}
# The keyword that names an actuator's joints: Isaac Lab ``joint_names_expr``, mjlab ``target_names_expr``.
NAMES_EXPR = ("joint_names_expr", "target_names_expr")
FORMULAS = {
    "dc_motor": ("tau_max(v) = min(saturation_effort * (1 - v / velocity_limit), effort_limit); "
                 "tau_min(v) = max(saturation_effort * (-1 - v / velocity_limit), -effort_limit) "
                 "(Isaac Lab DCMotor; peak = saturation_effort, continuous clip = effort_limit, no-load speed = velocity_limit)"),
    "y1_x2": ("|tau| <= Y1 (Y2 when the torque opposes the motion) while |v| < X1, then falling linearly to 0 at |v| = X2 "
              "(the Y1/Y2/X1/X2 torque-speed curve of unitree_rl_lab's UnitreeActuator, assumed because the class reads "
              "cfg.Y1 and cfg.X2 in its own effort clip; peak = Y1, no-load speed = X2; no separate continuous clip: Y1 is "
              "the clip up to X1, and effort_limit is not used by this clip)"),
    "angle_table": ("|tau| <= interp(q, joint_parameter_lookup[:, 0], joint_parameter_lookup[:, 2]) "
                    "(Isaac Lab RemotizedPDActuator; peak = the largest |torque| in the table; it states no no-load speed)"),
}


def _names_keyword(name: str) -> bool:
    # ``dof_names`` / ``joint_names`` list the robot's joints; ``joint_names_expr`` is an actuator's regex
    # selection, so an actuator config is not a robot config of its own.
    text = name.lower()
    return "name" in text and "expr" not in text and any(w in text for w in ("joint", "dof", "motor"))


def _assets(statement: ast.AST, reader: pyread.Reader, module) -> list[tuple[str, str, int]]:
    """The robot files a config statement loads: string values of ``urdf_file=``, ``xml_file=``,
    ``file = ...`` (legged_gym ``class asset``) and similar, that end in a robot-file suffix."""
    found = []
    for node in ast.walk(statement):
        pairs = []
        if isinstance(node, ast.keyword) and node.arg:
            pairs.append((node.arg, node.value))
        elif isinstance(node, ast.Assign) and len(node.targets) == 1:
            pairs.append((_target_name(node.targets[0]) or "", node.value))
        for name, value in pairs:
            if not ASSET_FIELD.fullmatch(name):
                continue
            text = reader.fold(module, value)
            if not isinstance(text, str) and isinstance(value, ast.JoinedStr) and value.values \
                    and isinstance(value.values[-1], ast.Constant) and isinstance(value.values[-1].value, str):
                # f"{ASSET_DIR}/kuavos54/urdf/kuavoS54_mini_col.urdf" (Leju LejuLab-Train, 13 Dec 2026): the
                # prefix is not read, the file name is, and that is what the model is matched on.
                text = value.values[-1].value
            if isinstance(text, str) and text.lower().endswith(ASSET_SUFFIXES):
                found.append((name, text, value.lineno))
    return found


def _base_name(node: ast.AST) -> str:
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value.rsplit(":", 1)[-1].rsplit(".", 1)[-1]
    return ""


def _describe(reader: pyread.Reader, module: pyread.Module, call: ast.Call) -> dict:
    """The actuator class a config call builds: its curve kind and the fields its classes set.
    kind: None (no curve), "dc_motor", "y1_x2", "angle_table", or "unknown" (with ``why``)."""
    name = _call_name(call)
    original = (module.imports.get(name) or (None, None, None))[2] or name
    chain, terminal = reader.chain(module, name, stop=frozenset(KNOWN_ACTUATORS))
    fields: dict[str, tuple] = {}
    for owner_module, cls in chain:
        for statement in cls.body:
            if isinstance(statement, ast.Assign) and len(statement.targets) == 1 and isinstance(statement.targets[0], ast.Name):
                fields.setdefault(statement.targets[0].id, (statement.value, owner_module, statement.lineno, cls.name))
            elif isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name) and statement.value is not None:
                fields.setdefault(statement.target.id, (statement.value, owner_module, statement.lineno, cls.name))
    info = {"class": name, "kind": None, "why": "", "fields": fields, "chain": chain,
            "class_where": f"{chain[0][0].rel}:{chain[0][1].lineno}" if chain else ""}
    if not chain:
        if original in KNOWN_ACTUATORS:
            info["kind"] = KNOWN_ACTUATORS[original]
            if info["kind"] == "unknown":
                info["why"] = f"curve not read: {name} is a motor model whose torque-speed curve the reader does not read"
            return info
        source = reader.imported_from(module, name)
        hint = (f"; it is imported from {source}" + ("; pass --root to follow imports" if reader.root is None else ", not found in --root")
                if source else "")
        info.update(kind="unknown", why=f"curve not read: {name} is not an actuator class the reader knows{hint}")
        return info
    base_kind = KNOWN_ACTUATORS.get(terminal, "unknown")
    if "class_type" in fields:
        value, owner_module, line, owner = fields["class_type"]
        actuator = _base_name(value)
        act_chain, _ = reader.chain(owner_module, actuator)
        methods = {fn.name for _, cls in act_chain for fn in cls.body if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))}
        reads = {n.attr for _, cls in act_chain for n in ast.walk(cls) if isinstance(n, ast.Attribute)}
        if not act_chain:
            info.update(kind="unknown", why=f"curve not read: {name} sets class_type = {actuator} ({owner_module.rel}:{line}), "
                                            "an actuator class not found in the repository")
        elif not methods & {"_clip_effort", "compute"}:
            info["kind"] = base_kind
        elif "_clip_effort" in methods and {"Y1", "X2"} <= set(fields) and {"Y1", "X2"} <= reads:
            info["kind"] = "y1_x2"
        else:
            act_module, act_cls = act_chain[0]
            info.update(kind="unknown", why=f"curve not read: {name} uses actuator class {actuator} ({act_module.rel}:{act_cls.lineno}), "
                                            "whose effort clip the reader does not know")
        return info
    info["kind"] = base_kind
    if base_kind == "unknown":
        info["why"] = f"curve not read: {name}'s base class {terminal or '(none)'} is not an actuator class the reader knows"
    return info


# ------------------------------------------------------------------------------------------------
# Python configs

def read_python(path: Path, shown: str, reader: pyread.Reader | None = None) -> list[Side]:
    source = path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise UsageError(f"cannot parse {shown}: {exc}") from exc
    reader = reader or pyread.Reader(None)
    module = reader.module(path, tree)
    side = Side(file=shown, kind="python", source=shown)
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
        actuators = [c for c in calls if any(k.arg in NAMES_EXPR for k in c.keywords)]
        value = getattr(statement, "value", None)
        # ``t1_23dof = RobotConfig(dof_names=[...], dof_effort_limit_list=[...], ...)`` (holosoma, 13 Dec 2026):
        # a top-level call that names its joints is one robot config, so each is its own column.
        named = isinstance(value, ast.Call) and target is not None and any(
            k.arg and _names_keyword(k.arg) and pyread.strings(reader.fold(module, k.value)) is not None for k in value.keywords)
        whole = (isinstance(statement, ast.ClassDef)
                 or any(_call_name(c).endswith("ArticulationCfg") for c in calls)
                 or "actuators" in target_text.lower()
                 or len(actuators) >= 2
                 or named)
        if not whole:
            continue
        label = statement.name if isinstance(statement, ast.ClassDef) else (target_text or f"line {statement.lineno}")
        for inner in ast.walk(statement):
            group_of[id(inner)] = label
        side.asset_groups[label] = _assets(statement, reader, module)

    def text(node: ast.AST, owner: pyread.Module | None = None) -> str:
        if owner is not None and owner is not module:
            return ast.unparse(node)[:80]
        return (ast.get_source_segment(source, node) or "?").replace("\n", " ")[:80]

    def unread(name: str, node: ast.AST, folded, patterns, group: str, owner: pyread.Module | None = None, **extra) -> None:
        item = {"field": name, "line": node.lineno, "text": text(node, owner), "patterns": patterns or [], "group": group}
        if isinstance(folded, pyread.NotRead):
            item["why"] = folded.why
        same = next((o for o in side.not_read if all(o.get(k) == item.get(k) for k in ("field", "line", "text", "group", "why"))), None)
        if same is not None and loop_env["env"] is not None:
            # one line read once per comprehension item: listed once, with every pattern
            same["patterns"] = list(dict.fromkeys([*same["patterns"], *item["patterns"]]))
            return
        if owner is not None and owner is not module:
            item["where"] = f"{owner.rel}:{node.lineno}"
        item.update(extra)
        side.not_read.append(item)

    def add(node: ast.AST, quantity: str, name: str, patterns: list[str] | None, group: str, *, role: str = "",
            owner: pyread.Module | None = None, label: str | None = None):
        """Read one limit value (a number for every pattern, or a dict of patterns); the folded value back."""
        owner = owner or module
        folded = reader.fold(owner, node, loop_env["env"] if owner is module else None)
        origin = owner is not module

        def where(line: int) -> str:
            return f"{owner.rel}:{line}" if origin else ""

        if isinstance(folded, dict):
            key_lines = ({k.value: k.lineno for k in node.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)}
                         if isinstance(node, ast.Dict) else {})
            for key, item in folded.items():
                line = key_lines.get(key, node.lineno)
                if isinstance(item, float):
                    side.entries.append(Entry(quantity, key, _is_regex(key), abs(item), label or name, line, group, role, where(line)))
                elif not isinstance(item, pyread.Unset):
                    unread(name, node, item, [key], group, owner)
            return folded
        if isinstance(folded, float) and patterns is not None:
            for pattern in patterns:
                side.entries.append(Entry(quantity, pattern, _is_regex(pattern), abs(folded), label or name, node.lineno, group, role,
                                          where(node.lineno)))
            return folded
        if isinstance(folded, pyread.Unset):
            return folded
        unread(name, node, folded, patterns, group, owner)
        return folded

    loop_env: dict = {"env": None}  # a comprehension's loop variables while one of its actuators is read
    comp_of: dict[int, ast.AST] = {}
    for comp in ast.walk(tree):
        if isinstance(comp, (ast.GeneratorExp, ast.ListComp, ast.SetComp)):
            for inner in ast.walk(comp.elt):
                comp_of.setdefault(id(inner), comp)
    used: set[int] = set()
    actuator_classes: set[int] = set()
    actuator_constants: set[str] = set()  # module names an actuator config reads (mjlab ARM_567_EFFORT_LIMIT)
    calls_read = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and any(kw.arg in NAMES_EXPR for kw in node.keywords)):
            continue
        comp = comp_of.get(id(node))
        envs = reader.bindings(module, comp) if comp is not None else None
        # 0.1.13: an actuator built in a comprehension (YAHMP ``for joint_name, stiffness, damping in
        # zip(...)``) is read once per item, its loop variables bound
        calls_read += [(node, env) for env in envs] if envs else [(node, None)]
    for node, loop_env["env"] in calls_read:
        keywords = {kw.arg: kw for kw in node.keywords if kw.arg}
        names_kw = next(keywords[k] for k in NAMES_EXPR if k in keywords)
        used.add(id(names_kw))
        actuator_constants.update(n.id for kw in node.keywords for n in ast.walk(kw.value) if isinstance(n, ast.Name))
        patterns = pyread.strings(reader.fold(module, names_kw.value, loop_env["env"]))
        group = group_of.get(id(node), "")
        info = _describe(reader, module, node)
        actuator_classes |= {id(cls) for _, cls in info["chain"]}
        kind = info["kind"]
        fields = {name: (value, owner, line, f"{name} ({cls} default)") for name, (value, owner, line, cls) in info["fields"].items()}
        for name, kw in keywords.items():
            fields[name] = (kw.value, module, kw.value.lineno, name)
            if name in ISAAC_FIELDS or name in CURVE_FIELDS:
                used.add(id(kw))
        if kind == "unknown":
            side.not_read.append({"field": info["class"], "line": node.lineno, "text": info["class"], "patterns": patterns or [],
                                  "why": info["why"], "group": group})
        for name, quantity in ISAAC_FIELDS.items():
            if name not in fields:
                continue
            value, owner, _, label = fields[name]
            role = ""
            if kind == "dc_motor" and name in ("effort_limit", "actuator_effort_limit"):
                role = "continuous"
            elif kind == "y1_x2" and name in ("effort_limit", "actuator_effort_limit"):
                role = "unused"
            elif kind == "dc_motor" and name in ("velocity_limit", "actuator_velocity_limit"):
                role = "no_load"
            add(value, quantity, name, patterns, group, role=role, owner=owner, label=label)
        if kind not in ("dc_motor", "y1_x2", "angle_table"):
            continue

        def number(name: str) -> dict:
            if name not in fields:
                return {"value": None, "where": "", "note": "not set"}
            value, owner, line, _ = fields[name]
            folded = reader.fold(owner, value)
            where = f"{owner.rel if owner is not module else shown}:{line}"
            if isinstance(folded, float):
                if abs(folded) >= UNBOUNDED:
                    return {"value": None, "where": where, "note": f"unbounded ({name} = {folded:g})"}
                return {"value": abs(folded), "where": where, "note": ""}
            if isinstance(folded, pyread.Unset):
                return {"value": None, "where": where, "note": f"not set ({folded.what})"}
            if isinstance(folded, (dict, list)):
                return {"value": None, "where": where, "note": "per joint (see the rows)" if isinstance(folded, dict) else "a table"}
            return {"value": None, "where": where, "note": getattr(folded, "why", "not read")}

        def curve_value(name: str, quantity: str, role: str, info: bool = False) -> None:
            if name not in fields:
                return
            value, owner, _, label = fields[name]
            folded = reader.fold(owner, value)
            if isinstance(folded, float) and abs(folded) >= UNBOUNDED:
                return  # unbounded: stated in the curve's numbers, not compared
            before = len(side.entries)
            add(value, quantity, name, patterns, group, role=role, owner=owner, label=label)
            for entry in side.entries[before:]:
                entry.info = info

        if kind == "dc_motor":
            numbers = {n: number(n) for n in ("saturation_effort", "effort_limit", "velocity_limit")}
            if "actuator_effort_limit" in fields:
                numbers["effort_limit"] = number("actuator_effort_limit")
            if "actuator_velocity_limit" in fields:
                numbers["velocity_limit"] = number("actuator_velocity_limit")
            curve_value("saturation_effort", "peak", "peak", info=True)  # above the clip by design: shown, not counted
        elif kind == "y1_x2":
            numbers = {n: number(n) for n in ("Y1", "Y2", "X1", "X2", "effort_limit")}
            curve_value("Y1", "peak", "peak")
            curve_value("X2", "velocity", "no_load")
        else:
            numbers = {"joint_parameter_lookup": number("joint_parameter_lookup")}
            if "joint_parameter_lookup" in fields:
                value, owner, line, label = fields["joint_parameter_lookup"]
                table = reader.fold(owner, value)
                rows = table if isinstance(table, list) else None
                torques = ([row[2] for row in rows if isinstance(row, list) and len(row) == 3 and isinstance(row[2], float)]
                           if rows else [])
                if rows and len(torques) == len(rows) and patterns is not None:
                    peak = max(abs(t) for t in torques)
                    numbers["joint_parameter_lookup"] = {"value": peak, "where": f"{owner.rel if owner is not module else shown}:{line}",
                                                         "note": f"largest |torque| of {len(rows)} rows"}
                    for pattern in patterns:
                        side.entries.append(Entry("peak", pattern, _is_regex(pattern), peak, f"{label} (largest |torque|)", value.lineno,
                                                  group, "peak", f"{owner.rel}:{value.lineno}" if owner is not module else ""))
                elif not isinstance(table, pyread.Unset):
                    unread("joint_parameter_lookup", value, table if isinstance(table, pyread.NotRead) else pyread.NotRead(
                        "a table the reader cannot read as rows of (angle, ratio, torque)"), patterns, group, owner)
        continuous = numbers.get("effort_limit")
        if kind == "dc_motor" and continuous and continuous["value"] is None and continuous["note"].startswith("not set"):
            note = (f"{info['class']} ({shown}:{node.lineno}) sets no effort_limit: Isaac Lab then uses the robot file's "
                    "effort limit as the continuous clip, so there is nothing of the config's own to compare.")
            side.notes.append(note)
            side.note_groups[note] = group
        side.curves.append({"class": info["class"], "kind": kind, "where": f"{shown}:{node.lineno}", "class_where": info["class_where"],
                            "formula": FORMULAS[kind], "joints": patterns or [], "group": group, "numbers": numbers})

    _read_safety(tree, reader, module, side, group_of)
    loop_env["env"] = None
    for scope in ast.walk(tree):
        body = getattr(scope, "body", None)
        if isinstance(scope, ast.ClassDef) and scope.name.lower() == "safety":
            continue  # its torque_limit is a fraction of the robot file's effort: _read_safety
        if not isinstance(body, list) or id(scope) in actuator_classes:
            continue
        names_list = None
        for statement in body:
            if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
                target = _target_name(statement.targets[0]) or ""
                strings = pyread.strings(reader.fold(module, statement.value))
                if strings is not None and "name" in target.lower() and any(w in target.lower() for w in ("joint", "dof", "motor")):
                    names_list = strings
        for statement in body:
            if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
                target_node, node = statement.targets[0], statement.value
            elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
                target_node, node = statement.target, statement.value
            else:
                continue
            target = _target_name(target_node)
            if isinstance(target_node, ast.Attribute) and target in CURVE_FIELDS:
                unread(target, node, pyread.NotRead("set after the actuator is built: which actuator it changes is not read"),
                       [], group_of.get(id(node), ""))
                continue
            quantity = quantity_of(target or "")
            if quantity is None:
                continue
            group = group_of.get(id(node), "")
            folded = reader.fold(module, node)
            if isinstance(folded, dict):
                add(node, quantity, target, None, group)
            elif isinstance(folded, list):
                numbers = [v if isinstance(v, float) else None for v in folded]
                if names_list is not None and len(names_list) == len(numbers) and None not in numbers:
                    for joint, number in zip(names_list, numbers):
                        side.entries.append(Entry(quantity, joint, False, abs(number), target, node.lineno, group))
                else:
                    unread(target, node, None, [], group, why="a list not paired with a joint_names list of the same length",
                           values=numbers)
            elif isinstance(folded, pyread.Runtime):
                unread(target, node, folded, [], group)
            elif scope is tree and target in actuator_constants:
                continue  # read through the actuator config that uses it (pal_mjlab talos_constants.py)
            elif not (target or "").lower().startswith("soft_"):  # legged_gym soft_* limits are fractions
                unread(target, node, None, [], group, why="a single value not tied to joints")
    for node in ast.walk(tree):  # keywords outside actuator configs: torque_limits={...}, replace(cfg, dof_effort_limit_list=[...])
        if not isinstance(node, ast.Call):
            continue
        names_kw = next((pyread.strings(reader.fold(module, k.value)) for k in node.keywords if k.arg and "name" in k.arg.lower()
                         and any(w in k.arg.lower() for w in ("joint", "dof", "motor"))
                         and pyread.strings(reader.fold(module, k.value)) is not None), None)
        for kw in node.keywords:
            if not kw.arg or id(kw) in used:
                continue
            quantity = quantity_of(kw.arg)
            if quantity is None:
                continue
            group = group_of.get(id(kw), "")
            folded = reader.fold(module, kw.value)
            if isinstance(folded, dict):
                add(kw.value, quantity, kw.arg, None, group)
            elif isinstance(folded, list):
                numbers = [v if isinstance(v, float) else None for v in folded]
                if names_kw is not None and len(names_kw) == len(numbers) and None not in numbers:
                    for joint, number in zip(names_kw, numbers):
                        side.entries.append(Entry(quantity, joint, False, abs(number), kw.arg, kw.value.lineno, group))
                else:
                    unread(kw.arg, kw.value, None, [], group, why="a list not paired with a joint_names list of the same length",
                           values=numbers)
    return _split(side)


def _read_safety(tree: ast.AST, reader: pyread.Reader, module, side: Side, group_of: dict) -> None:
    """humanoid-gym (12 Dec 2026, XBot-L): ``class safety: torque_limit = 0.85`` scales the robot file's effort
    into the training clip (``legged_robot.py``: ``torque_limits[i] = props["effort"][i] * cfg.safety.torque_limit``).
    The robot file is the ``file`` of the ``asset`` class in the same config."""
    for config in ast.walk(tree):
        if not isinstance(config, ast.ClassDef):
            continue
        inner = {c.name.lower(): c for c in config.body if isinstance(c, ast.ClassDef)}
        safety = inner.get("safety")
        if safety is None:
            continue
        factor = line = None
        for statement in safety.body:
            if (isinstance(statement, ast.Assign) and len(statement.targets) == 1
                    and _target_name(statement.targets[0]) == "torque_limit"):
                folded = reader.fold(module, statement.value)
                if isinstance(folded, float) and 0.0 < folded:
                    factor, line = folded, statement.lineno
        if factor is None or abs(factor - 1.0) <= TOLERANCE:
            continue
        asset = asset_line = None
        for statement in getattr(inner.get("asset"), "body", []):
            if (isinstance(statement, ast.Assign) and len(statement.targets) == 1
                    and _target_name(statement.targets[0]) == "file"):
                value = reader.fold(module, statement.value)
                if isinstance(value, str):
                    asset, asset_line = value, statement.lineno
        side.scales.append({"factor": factor, "line": line, "group": group_of.get(id(safety), group_of.get(id(config), "")),
                            "asset": asset, "asset_line": asset_line})


def _asset_path(asset: str | None, config_path: Path, root: Path | None, model_path: Path | None = None) -> Path | None:
    """The robot file an ``asset.file`` names: ``{LEGGED_GYM_ROOT_DIR}/...`` (or any ``{...}`` prefix) is
    looked for under the folders above the config. The file found, symlinks resolved, must sit inside
    ``root``; with no root, inside the folder the config and the model file share (never above it)."""
    if not asset:
        return None
    rest = re.sub(r"^\{[^}]*\}/*", "", asset.replace("\\", "/"))
    if not rest or Path(rest).is_absolute() or ".." in Path(rest).parts:
        return None
    config = Path(config_path).resolve()
    if root is not None:
        stop = Path(root).resolve()
    elif model_path is not None:
        try:
            stop = Path(os.path.commonpath([config.parent, Path(model_path).resolve().parent]))
        except ValueError:  # different drives on Windows: nothing is shared, stay in the config's folder
            stop = config.parent
    else:
        stop = config.parent
    for folder in config.parents:
        if not folder.is_relative_to(stop):
            break
        try:
            candidate = (folder / rest).resolve()
        except OSError:
            continue
        if candidate.is_relative_to(stop) and candidate.is_file():
            return candidate
    return None


def _apply_safety(side: Side, config_path: Path, model: Side, model_path: Path, root: Path | None) -> None:
    """Training clip entries (factor x the asset URDF's effort) for a column with ``scales``, or a note why not."""
    for scale in side.scales:
        if scale["group"] and side.group and scale["group"] != side.group:
            continue
        where = f"{side.source}:{scale['line']}"
        target = _asset_path(scale["asset"], config_path, root, model_path)
        factor = scale["factor"]
        if target is None:
            note = (f"{SAFETY_FIELD} = {factor:g} ({where}): training clips each joint's torque at {factor:g} x the effort in the "
                    f"robot file it loads ({scale['asset'] or 'asset.file not set'}), which was not found, so the clip is not shown.")
        else:
            itself = target.resolve() == Path(model_path).resolve()
            base = model if itself else read_model(target, target.name)
            joints = 0
            for joint in base.joints:
                effort = _model_value(base, joint, "effort")
                if effort is None or any(e.quantity == "effort" and _matches(e, joint) for e in side.entries):
                    continue
                side.entries.append(Entry("effort", joint, False, factor * effort, SAFETY_FIELD, scale["line"], side.group,
                                          role="safety_clip", info=itself))
                joints += 1
            note = (f"{SAFETY_FIELD} = {factor:g} ({where}): training clips each joint's torque at {factor:g} x the effort in "
                    f"{target.name}, the asset.file it loads (humanoid-gym legged_robot.py), so this column's effort for "
                    f"{joints} joint(s) is that product.")
            if itself:  # 0.1.11: against the same file the clip is the design (ratio = the factor), never a difference
                note += (f" That is the file checked here, so each ratio is {factor:g} by design: shown as info, "
                         "not counted.")
        side.notes.append(note)


def _places(value: float) -> int:
    """Decimal places of the shortest text that reads back as ``value`` (``repr``): 2.5 -> 1, 85.0 -> 0, 1e-05 -> 5."""
    text = repr(float(value)).lower()
    if "e" in text:
        mantissa, exponent = text.split("e")
        digits = len(mantissa.split(".")[1]) if "." in mantissa else 0
        return max(0, digits - int(exponent))
    whole, _, frac = text.partition(".")
    return 0 if frac in ("", "0") else len(frac)


def _rounding(model: float, config: float) -> dict | None:
    """0.1.11: when the value written to fewer decimal places is the other rounded to that many places
    (half up or half to even), the two differ only by how they were written: ``{"value": the more precise
    value, "places": n}``. A label only; the row still counts as a difference. None when rounding gives 0
    (any small value rounds to 0) or the places are equal."""
    from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal

    a, b = (float(model), _places(model)), (float(config), _places(config))
    (precise, many), (coarse, few) = (a, b) if a[1] > b[1] else (b, a)
    if many == few or coarse == 0.0:
        return None
    step = Decimal(1).scaleb(-few)
    exact = Decimal(repr(precise))
    if any(float(exact.quantize(step, rounding=mode)) == coarse for mode in (ROUND_HALF_UP, ROUND_HALF_EVEN)):
        return {"value": precise, "places": few}
    return None


def _split(side: Side) -> list[Side]:
    """One column per top-level config when a Python file holds several (each ``X_CFG.actuators = {...}``
    or ``X = ArticulationCfg(...)`` is its own robot config); one column otherwise."""
    groups = list(dict.fromkeys(e.group for e in sorted(side.entries, key=lambda e: e.line)))
    if len(groups) <= 1:
        side.group = groups[0] if groups else ""
        side.assets = side.asset_groups.get(side.group, [])
        return [side]
    out = []
    for group in groups:
        part = Side(file=f"{side.file} [{group}]", kind=side.kind, source=side.source, group=group,
                    notes=[n for n in side.notes if side.note_groups.get(n, group) == group])
        part.entries = [e for e in side.entries if e.group == group]
        part.not_read = [item for item in side.not_read if item.get("group", "") == group]
        part.curves = [c for c in side.curves if c.get("group", "") == group]
        part.scales = [c for c in side.scales if c.get("group", "") in ("", group)]
        part.assets = side.asset_groups.get(group, [])
        out.append(part)
    stray = [item for item in side.not_read if item.get("group", "") not in groups]
    if stray:
        out[0].not_read += stray
    out[0].curves += [c for c in side.curves if c.get("group", "") not in groups]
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
        patterns = next((strings(v) for name, _, v in pairs if name in NAMES_EXPR), None)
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


def read_timing(path: Path, shown: str) -> dict:
    """A Python training config's physics step and decimation, when the file sets them as numbers:
    ``decimation = 4`` / ``self.decimation = 4``, ``self.sim.dt = 0.005`` / ``sim.dt = ...``, or
    ``SimulationCfg(dt=0.005)``. {"dt": (value, where), "decimation": (value, where)}; a key is absent
    when the file does not set it (Isaac Lab then takes it from the env base class)."""
    found: dict = {}
    if path.suffix.lower() != ".py":
        return found
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except SyntaxError:
        return found

    def number(node) -> float | None:
        try:
            value = ast.literal_eval(node)
        except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
            return None
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0 else None

    for node in ast.walk(tree):
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) and node.value else []
        for target in targets:
            name = target.attr if isinstance(target, ast.Attribute) else target.id if isinstance(target, ast.Name) else ""
            owner = target.value.attr if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Attribute) else (
                target.value.id if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) else "")
            value = number(node.value)
            if value is None:
                continue
            if name == "decimation":
                found["decimation"] = (value, f"{shown}:{node.lineno}")
            elif name == "dt" and owner == "sim":
                found["dt"] = (value, f"{shown}:{node.lineno}")
        if isinstance(node, ast.Call) and _call_name(node).endswith("SimulationCfg"):
            for kw in node.keywords:
                if kw.arg == "dt" and number(kw.value) is not None:
                    found["dt"] = (number(kw.value), f"{shown}:{kw.value.lineno}")
    return found


def read_config(path: Path, shown: str, reader: pyread.Reader | None = None) -> list[Side]:
    """One side per config in the file (a Python file with several robot configs gives several)."""
    suffix = path.suffix.lower()
    if suffix in MODEL_SUFFIXES:
        return [read_model(path, shown)]
    if suffix == ".py":
        return read_python(path, shown, reader)
    if suffix in YAML_SUFFIXES:
        return read_yaml(path, shown)
    raise UsageError(f"{shown}: a config must be .py, .yaml / .yml, .urdf or an MJCF .xml")


# ------------------------------------------------------------------------------------------------
# Limits recorded in the user's own simulator (python -m robocad_check.record_limits)

def read_recorded(path: Path, shown: str) -> Side:
    """``{"joint_names": [...], "effort": [...] | null, "velocity": [...] | null, "source": "..."}``."""
    import json

    text = path.read_text(encoding="utf-8-sig")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise UsageError(f"cannot parse {shown}: {exc}") from exc
    names = data.get("joint_names") if isinstance(data, dict) else None
    if not (isinstance(names, list) and all(isinstance(n, str) for n in names)):
        raise UsageError(f"{shown}: expected joint_names and effort and/or velocity (python -m robocad_check.record_limits writes it)")
    side = Side(file=f"{shown} (recorded)", kind="recorded", source=shown)
    lines = text.splitlines()

    def line_of(name: str) -> int:
        needle = json.dumps(name)
        return next((i for i, line in enumerate(lines, 1) if needle in line), 1)

    found = False
    for quantity in QUANTITIES:
        values = data.get(quantity)
        if values is None:
            continue
        if not (isinstance(values, list) and len(values) == len(names)):
            raise UsageError(f"{shown}: {quantity} must be a list with one value per joint name ({len(names)})")
        found = True
        for name, value in zip(names, values):
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and abs(value) < UNBOUNDED:
                side.entries.append(Entry(quantity, name, False, abs(float(value)), f"recorded {quantity}", line_of(name)))
            else:
                side.not_read.append({"field": f"recorded {quantity}", "line": line_of(name), "text": repr(value)[:80],
                                      "patterns": [name], "why": "unlimited (inf, null or 1e8 and above): not compared"})
    if not found:
        raise UsageError(f"{shown} has no effort or velocity values")
    where = data.get("source") or "the user's simulator"
    side.notes.append(f"Recorded from {where} ({shown}); the simulator's values as loaded, not a config file.")
    return side


# ------------------------------------------------------------------------------------------------
# The comparison

ROWS = ("effort", "velocity", "peak", "armature", "stiffness", "damping")  # "peak": a curve's peak torque, vs the robot file's effort
MODEL_QUANTITY = {"effort": "effort", "velocity": "velocity", "peak": "effort", "armature": "armature",
                  "stiffness": "stiffness", "damping": "damping"}
OPTIONAL = ("peak", "armature", "stiffness", "damping")  # rows shown only when a config states them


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


MJLAB_ROBOT = re.compile(r"\b(EntityArticulationInfoCfg|EntityCfg)\b")


def _is_mjlab_robot_config(path: Path, model_path: Path) -> bool:
    """An mjlab robot config: a Python file that names this MJCF (``G1_XML = ... / "g1.xml"``) and builds
    the robot's articulation. mjlab writes its actuators' effort limit, armature and gains into the MJCF
    when it builds the robot, so for a joint the MJCF states nothing for, this file's value is the model's
    (0.1.13, 13 Dec 2026: mjlab ``g1_constants.py`` and YAHMP's G1 training config)."""
    if path.suffix != ".py" or model_path.suffix.lower() != ".xml":
        return False
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return False
    quoted = re.search(r"[\"'/]" + re.escape(model_path.name) + r"[\"']", text)
    return bool(quoted and MJLAB_ROBOT.search(text))


def _fill_from_robot_config(model: Side, side: Side) -> list[tuple[str, str]]:
    """Give the model the values an mjlab robot config sets where the MJCF states none (or only MuJoCo's
    default armature 0). One value per joint and quantity, or nothing. The keys filled come back."""
    done = []
    for joint in model.joints:
        for quantity in ("effort", "velocity", "armature", "stiffness", "damping"):
            if _model_value(model, joint, quantity) is not None and (joint, quantity) not in model.defaults:
                continue
            hits = [e for e in side.entries if e.quantity == quantity and not e.info and not e.role and _matches(e, joint)]
            values = {e.value for e in hits}
            if len(values) != 1:
                continue
            first = hits[0]
            model.entries = [e for e in model.entries if not (e.quantity == quantity and e.key == joint)]
            model.entries.append(Entry(quantity, joint, False, first.value, first.field, first.line))
            model.where[(joint, quantity)] = f"{first.origin or f'{side.source or side.file}:{first.line}'} {first.field}"
            model.defaults[(joint, quantity)] = f"set by {side.source or side.file}, which mjlab applies to the MJCF"
            done.append((joint, quantity))
    return done


def check(model_path: Path, config_paths: list[Path], *, names: list[str] | None = None, root: Path | None = None,
          recorded: list[Path] | None = None, sim_dt: float | None = None, decimation: float | None = None,
          mujoco_decimation: float | None = None, ranges: bool = True) -> dict:
    """The per-joint table. ``names``: how to show each file (model first); default: the file names.
    ``root``: the repository a Python config's imports are followed in (None: not followed).
    ``recorded``: JSON files of limits recorded in the user's own simulator. ``ranges``: compare joint travel
    between two robot files; False in a folder scan, where the user did not name the pair."""
    paths = [Path(model_path), *map(Path, config_paths)]
    shown = names or [p.name for p in paths]
    recorded = [Path(p) for p in recorded or []]
    for path, label in [*zip(paths, shown), *((p, p.name) for p in recorded)]:
        if not path.is_file():
            raise UsageError(f"{label} is not a file")
    allowed = None
    if root is not None and paths[0].resolve().is_relative_to(Path(root).resolve()):
        allowed = Path(root)  # included files may sit anywhere in the repository, never outside it
    model = read_model(paths[0], shown[0], allowed)
    reader = pyread.Reader(root)
    sides = []
    by_file: list[tuple[str, Path, list[Side]]] = []  # what each file given yielded
    skipped: list[str] = []
    filled: dict[tuple[str, str], int] = {}  # (joint, quantity) the model takes from an mjlab robot config -> that column
    for path, label in zip(paths[1:], shown[1:]):
        found = read_config(path, label, reader)
        loads = [s for s in found if any(Path(v.replace("\\", "/")).name == paths[0].name for _, v, _ in s.assets)]
        if len(found) > 1 and loads:
            # one file, several robot configs: compare the ones that load this model (13 Dec 2026, holosoma robot.py)
            for side in found:
                if side not in loads and side.assets:
                    named = ", ".join(f"{v} ({side.source}:{line})" for _, v, line in side.assets)
                    skipped.append(f"{side.file} loads {named}, not {paths[0].name}: not compared.")
            found = [s for s in found if s in loads or not s.assets]
        for side in found:
            if side.scales:
                _apply_safety(side, path, model, paths[0], root)
            sides.append(side)
        by_file.append((label, path, found))
        if _is_mjlab_robot_config(path, paths[0]):
            filled.update({key: id(side) for side in found for key in _fill_from_robot_config(model, side)})
    for path in recorded:
        side = read_recorded(path, path.name)
        sides.append(side)
        by_file.append((path.name, path, [side]))
    settled: set[int] = set()  # columns with at least one value held against the model's, or known to be the model's own
    result = {
        "model": shown[0], "config_files": list(shown[1:]), "recorded_files": [p.name for p in recorded], "tolerance": TOLERANCE,
        "units": dict(UNITS), "notes": [*model.notes, *skipped], "columns": [], "joints": [], "curves": [], "ranges": [],
        "counts": {"compared": 0, "differ": 0}, "exit_code": 0,
    }
    rows: dict[tuple[str, str], dict] = {}
    for joint in model.joints:
        for quantity in ROWS:
            rows[(joint, quantity)] = {"joint": joint, "quantity": quantity, "values": []}
    for side in sides:
        _pair_in_model_order(side, model)
        column = {"file": side.file, "source": side.source, "config": side.group, "kind": side.kind, "config_only": [], "model_only": {q: [] for q in QUANTITIES},
                  "ambiguous": [], "not_read": side.not_read, "notes": side.notes}
        result["curves"] += [dict(curve, file=side.file) for curve in side.curves]
        if ranges and side.kind in ("urdf", "mjcf"):
            found = _compare_ranges(model, side)
            result["ranges"] += found
            if any(r["differs"] is not None for r in found):
                settled.add(id(side))
            result["counts"]["compared"] += sum(1 for r in found if r["differs"] is not None)
            result["counts"]["differ"] += sum(1 for r in found if r["differs"])
        clips: dict[str, float] = {}  # joint -> this column's effort (continuous clip), filled before the peak row
        for entry in side.entries:
            if not any(_matches(entry, joint) for joint in model.joints) and entry.key not in column["config_only"]:
                column["config_only"].append(entry.key)
        for joint in model.joints:
            for quantity in ROWS:
                stated = _model_value(model, joint, MODEL_QUANTITY[quantity])
                cell = {"file": side.file, "model": stated, "model_where": model.where.get((joint, MODEL_QUANTITY[quantity])),
                        "model_note": model.defaults.get((joint, MODEL_QUANTITY[quantity])),
                        "config": None, "where": None, "field": None, "role": None, "ratio": None, "differs": None, "kind": "compare"}
                hits = [e for e in side.entries if e.quantity == quantity and _matches(e, joint)]
                if hits and filled.get((joint, MODEL_QUANTITY[quantity])) == id(side):
                    cell["kind"] = "info"  # the model's own value, set by this file: shown, not compared
                if hits and all(e.info for e in hits):
                    clip = clips.get(joint)
                    if (quantity == "peak" and clip is not None and len({e.value for e in hits}) == 1
                            and abs(hits[0].value - clip) <= TOLERANCE * max(clip, 1e-9)):
                        hits = []  # peak equals the clip: one row per joint, the clip's
                    else:
                        cell["kind"] = "info"
                values = sorted({e.value for e in hits})
                if len(values) > 1:
                    column["ambiguous"].append({"joint": joint, "quantity": quantity, "entries": [
                        {"key": e.key, "value": e.value, "where": e.origin or f"{side.source or side.file}:{e.line}"} for e in hits]})
                elif hits:
                    first = hits[0]
                    cell.update(config=first.value, where=first.origin or f"{side.source or side.file}:{first.line}", field=first.field,
                                role=ROLES.get(first.role))
                    if quantity == "effort":
                        clips[joint] = first.value
                    if cell["kind"] == "info":
                        cell["ratio"] = first.value / stated if stated else None  # shown, never counted
                    elif stated is None and quantity == "effort" and joint in model.unbounded:
                        # the MJCF lets MuJoCo apply any torque here; the config caps it
                        cell.update(differs=True, unbounded=model.unbounded[joint])
                        result["counts"]["compared"] += 1
                        result["counts"]["differ"] += 1
                    elif stated is not None:
                        cell["ratio"] = first.value / stated if stated else None
                        cell["differs"] = abs(first.value / stated - 1.0) > TOLERANCE if stated else first.value != 0.0
                        if cell["differs"]:
                            cell["rounding"] = _rounding(stated, first.value)
                        result["counts"]["compared"] += 1
                        result["counts"]["differ"] += int(cell["differs"])
                elif (stated is not None and quantity in QUANTITIES
                      and (quantity not in OPTIONAL or (any(e.quantity == quantity for e in side.entries)
                                                        and (not model.driven or joint in model.driven)))
                      and not any(_matches_any(item.get("patterns") or [], joint) for item in side.not_read)):
                    column["model_only"][quantity].append(joint)
                if cell["differs"] is not None or (cell["kind"] == "info" and (
                        first.role == "safety_clip" or filled.get((joint, MODEL_QUANTITY[quantity])) == id(side))):
                    settled.add(id(side))
                rows[(joint, quantity)]["values"].append(cell)
        column["compared"] = id(side) in settled
        result["columns"].append(column)
    result["joints"] = [row for row in rows.values()
                        if any(cell["config"] is not None or (cell["model"] is not None and row["quantity"] not in OPTIONAL)
                               for cell in row["values"])]
    if filled:
        base = next(side for side in sides if id(side) == next(iter(filled.values())))
        result["robot_config"] = {"file": base.file, "count": len(filled)}
    result["timing"] = _timing(model, [(p, n) for p, n in zip(paths[1:], shown[1:])], sim_dt, decimation, mujoco_decimation)
    if result["timing"].get("differs"):
        result["counts"]["differ"] += 1
    _mark_tuned(result, model)
    result["not_compared"] = _not_compared(result, model, by_file, settled, bool(filled))
    result["exit_code"] = 1 if result["counts"]["differ"] else (2 if result["not_compared"] else 0)
    return result


def _not_compared(result: dict, model: Side, by_file: list, settled: set[int], robot_config: bool) -> list[dict]:
    """The files given from which nothing was compared, each with the reason: never a silent all-clear."""
    period = "differs" in result["timing"]  # the policy period was asked for and compared
    out = []
    for label, path, sides in by_file:
        if any(id(side) in settled for side in sides):
            continue
        entries = [e for side in sides for e in side.entries]
        if not entries and (settled or period) and read_timing(path, label):
            continue  # gives the physics step or decimation
        if not entries and robot_config and path.suffix.lower() == ".py":
            continue  # an mjlab task config with no limit of its own: the robot config's apply (summary() says so)
        if any(note.startswith(f"{label} loads ") for note in result["notes"]) and not sides:
            why = f"it loads another robot file, not {result['model']}"
        elif not model.joints:
            why = f"no joint was found in {result['model']}"
        elif sides and all(side.kind in ("urdf", "mjcf") for side in sides):
            why = f"no joint has an effort, velocity or range stated in both it and {result['model']}"
        elif entries and all(e.info for e in entries):
            why = "it gives only a motor's peak torque, which is shown as info and not held against the robot file's effort"
        elif not entries and any(side.not_read for side in sides):
            why = "its values are unlimited or could not be read as numbers (see the 'Not read' lines)"
        elif not entries:
            why = f"no limit, armature or gain was found in {label} in a layout this command reads"
        elif not any(_matches(e, joint) for e in entries for joint in model.joints):
            names = list(dict.fromkeys(e.key for e in entries))
            shown = ", ".join(names[:4]) + (f" and {len(names) - 4} more" if len(names) > 4 else "")
            why = f"the names it gives values for ({shown}) match no joint in {result['model']}; it may use a layout this command does not read"
        else:
            why = f"{result['model']} states no value to compare with for the joints it names, or its keys disagree"
        out.append({"file": label, "why": why})
    return out


def _not_compared_text(result: dict) -> str:
    return "; ".join(f"{item['file']} ({item['why']})" for item in result.get("not_compared", []))


def _compared_files(result: dict) -> str:
    """The columns something was compared with, for a sentence that says they agree or differ."""
    return ", ".join(c["file"] for c in result["columns"] if c.get("compared")) or ", ".join(c["file"] for c in result["columns"])


TUNED_MIN = 4  # joints, with at least two different stiffnesses: fewer can follow the rule by chance


def _follows_rule(pairs: list[tuple[float, float]]) -> bool:
    """(stiffness, damping) per joint: every damping is 2 x sqrt(stiffness) within 1%."""
    return all(k > 0.0 and abs(d / (2.0 * math.sqrt(k)) - 1.0) <= 0.01 for k, d in pairs)


def _mark_tuned(result: dict, model: Side) -> None:
    """Damping set per simulator on purpose is shown as info, not counted (0.1.27, 21 Dec 2026).

    A public humanoid's team confirmed that its MuJoCo damping is tuned for stability; the check had called
    all 12 values mismatches and failed. Both sides have to look chosen: the training damping follows
    2 x sqrt(stiffness) on every joint, over at least two stiffnesses, and the MJCF writes one damping of its
    own, above 0, on every joint. And nothing else may differ between the two files, so a changed effort,
    armature or stiffness, a slip in one damping, or a damping nobody set still counts."""
    if model.kind != "mjcf" or result["timing"].get("differs"):
        return
    for column in result["columns"]:
        name = column["file"]
        if any(r["differs"] for r in result["ranges"] if r["file"] == name):
            continue
        cells = [(row["joint"], row["quantity"], cell) for row in result["joints"] for cell in row["values"] if cell["file"] == name]
        damping = {joint: cell for joint, quantity, cell in cells if quantity == "damping" and cell["differs"] is not None}
        stiffness = {joint: cell["config"] for joint, quantity, cell in cells
                     if quantity == "stiffness" and cell["differs"] is False and cell["config"]}
        if len(damping) < TUNED_MIN or not all(cell["differs"] for cell in damping.values()) or not set(damping) <= set(stiffness):
            continue
        if any(cell["differs"] for _, quantity, cell in cells if quantity != "damping"):
            continue
        if len({stiffness[joint] for joint in damping}) < 2 or not _follows_rule([(stiffness[j], c["config"]) for j, c in damping.items()]):
            continue
        stated = [cell["model"] for cell in damping.values()]
        if any((joint, "damping") in model.defaults for joint in damping) or min(stated) <= 0.0 or max(stated) / min(stated) > 1.01:
            continue
        ratios = [cell["ratio"] for cell in damping.values()]
        for cell in damping.values():
            cell.update(kind="info", differs=None, tuned=True)
            cell.pop("rounding", None)
        item = {"file": name, "quantity": "damping", "joints": list(damping), "model_value": stated[0],
                "ratio_min": min(ratios), "ratio_max": max(ratios)}
        result.setdefault("tuned", []).append(item)
        result["counts"]["differ"] -= len(damping)
        result["counts"]["tuned"] = result["counts"].get("tuned", 0) + len(damping)


def _tuned_text(result: dict, item: dict) -> str:
    return (f"Damping looks tuned on purpose for each simulator on {len(item['joints'])} joints, so it is shown as info and not counted: "
            f"{item['file']} has {_ratio_text(item['ratio_min'], item['ratio_max'])} the damping of {result['model']}. There it is "
            f"2 x sqrt(stiffness) on every joint (the critical-damping rule for a unit mass), {result['model']} holds "
            f"{_num(item['model_value'])} on every joint, and nothing else that was compared differs. If it is not on purpose, a policy "
            "trained with one damping meets another.")


def _short(name: str) -> str:
    return re.sub(r"_joint$", "", name.lower())


def _compare_ranges(model: Side, side: Side) -> list[dict]:
    """One dict per joint both robot files have. ``differs`` is None, with ``why``, where travel cannot be compared."""
    def by_short(names) -> dict[str, list[str]]:
        table: dict[str, list[str]] = {}
        for name in names:
            table.setdefault(_short(name), []).append(name)
        return table

    ours, theirs = by_short(model.ranges), by_short(side.ranges)
    out = []
    for joint, here in model.ranges.items():
        other = joint if joint in side.ranges else None
        if other is None:
            short = _short(joint)
            if len(ours[short]) != 1 or len(theirs.get(short, [])) != 1:
                continue
            other = theirs[short][0]
        there = side.ranges[other]
        scale = 1000.0 if here.slide else 180.0 / math.pi
        item = {"joint": joint, "other_joint": other, "file": side.file, "unit": "mm" if here.slide else "deg",
                "model": None, "other": None, "model_travel": None, "other_travel": None, "ratio": None, "differs": None,
                "model_where": here.where, "where": there.where}
        out.append(item)
        if here.slide != there.slide:
            item["why"] = "one file has a slide joint, the other a hinge"
            continue
        for key, travel in (("model", here), ("other", there)):
            if travel.ends is not None:
                item[key] = [travel.ends[0] * scale, travel.ends[1] * scale]
                item[f"{key}_travel"] = item[key][1] - item[key][0]
        spans = (item["model_travel"], item["other_travel"])
        if None in spans:
            item["why"] = "neither file sets a limit" if spans == (None, None) else f"{model.file if spans[0] is None else side.file} sets no limit"
        elif not here.slide and (model.unit_unknown or side.unit_unknown):
            item["why"] = model.unit_unknown or side.unit_unknown
        elif min(spans) <= 0:
            item["why"] = f"{model.file if spans[0] <= 0 else side.file} has 0 travel or less"
        elif not here.slide and max(spans) >= FULL_TURN:
            files = [file for file, span in zip((model.file, side.file), spans) if span >= FULL_TURN]
            item["why"] = f"a full turn or more in {' and '.join(files)}, so no real limit there"
        else:
            item["ratio"] = spans[1] / spans[0]
            item["differs"] = max(spans) / min(spans) > 1.0 + RANGE_TOLERANCE + 1e-9
    return out


def _timing(model: Side, configs: list[tuple[Path, str]], sim_dt, decimation, mujoco_decimation) -> dict:
    """The physics step and policy period on each side, when known. Only a different policy period
    counts as a difference; a different physics step alone is shown with a question."""
    if model.kind != "mjcf" or not model.timing:
        return {}
    out = {"model_timestep": model.timing["timestep"], "model_where": model.timing["where"],
           "integrator": model.timing.get("integrator", "Euler"), "eulerdamp": model.timing.get("eulerdamp", True)}
    read: dict = {}
    for path, label in configs:
        for key, item in read_timing(path, label).items():
            read.setdefault(key, item)
    for key, flag in (("dt", sim_dt), ("decimation", decimation)):
        if flag is not None:
            read[key] = (float(flag), f"--{'sim-dt' if key == 'dt' else 'decimation'}")
    if "dt" in read:
        out["train_dt"], out["train_dt_where"] = read["dt"]
    if "decimation" in read:
        out["decimation"], out["decimation_where"] = read["decimation"]
    if "train_dt" in out and "decimation" in out:
        out["train_period"] = out["train_dt"] * out["decimation"]
    if mujoco_decimation is not None:
        out["mujoco_decimation"] = float(mujoco_decimation)
        out["mujoco_period"] = out["model_timestep"] * float(mujoco_decimation)
        if "train_period" in out:
            out["differs"] = abs(out["mujoco_period"] / out["train_period"] - 1.0) > TOLERANCE
    return out


def tag(result: dict, walk, model_path: Path, config_paths: list[Path]) -> dict:
    """Tag the model and each config with ``walk``'s training-path tag (``trainpath.Walk``)."""
    result["training_path"] = walk.summary()
    result["model_training_path"] = walk.tag(Path(model_path).resolve())
    from robocad_check import trainpath  # a sibling module; imported here so limits stays usable alone

    by_label = dict(zip(result["config_files"], config_paths))
    for column in result["columns"]:
        if column["kind"] == "recorded":
            column["training_path"] = "recorded in the simulator, not a file on the training path"
            continue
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
        {"joint": row["joint"], "quantity": row["quantity"], "role": cell.get("role"), "model": cell["model"], "config": cell["config"],
         "ratio": cell["ratio"], "file": cell["file"], "where": cell["where"], "model_where": cell["model_where"],
         **({"unbounded": cell["unbounded"]} if cell.get("unbounded") else {})}
        for row in result["joints"] for cell in row["values"] if cell["differs"]
    ] + [
        {"joint": r["joint"], "quantity": "range", "role": None, "model": r["model_travel"], "config": r["other_travel"], "ratio": r["ratio"],
         "file": r["file"], "where": r["where"], "model_where": r["model_where"], "unit": r["unit"], "other_joint": r["other_joint"],
         "model_range": r["model"], "config_range": r["other"]}
        for r in result.get("ranges", []) if r["differs"]
    ]


RISK = {  # (quantity, config above the model?) -> what it can do when the policy meets the model's value
    ("damping", True): "a policy trained with more damping than it meets can overshoot or oscillate, in the other simulator "
                       "or on drives that damp less",
    ("damping", False): "a policy trained with less damping than it meets can lag its targets and feel sluggish",
    ("stiffness", True): "a policy trained on stiffer drives than it meets can sag under load and track its targets loosely",
    ("stiffness", False): "a policy trained on softer drives than it meets can overshoot and ring around its targets",
}


def _ratio_text(lo: float, hi: float) -> str:
    return f"{lo:.3g}x" if abs(hi / lo - 1.0) <= TOLERANCE else f"{lo:.3g}x to {hi:.3g}x"


def questions(result: dict) -> list[str]:
    """One plain question per file and gain that differs, with the ratio range and what it can do; then
    the timing. Worded as questions: a different value may be deliberate (PD gains tuned per simulator)."""
    out = []
    by: dict[tuple[str, str, bool], list[dict]] = {}
    for d in differences(result):
        if d["quantity"] in GAINS and (d["ratio"] or d["model"] == 0.0):
            by.setdefault((d["file"], d["quantity"], not d["ratio"] or d["ratio"] > 1.0), []).append(d)
    for (file, quantity, above), diffs in by.items():
        ratios = [d["ratio"] if above else 1.0 / d["ratio"] for d in diffs if d["ratio"]]
        joints = ", ".join(d["joint"] for d in diffs[:4]) + (f" and {len(diffs) - 4} more" if len(diffs) > 4 else "")
        more_less = "more" if above else "less"
        if ratios:
            amount = f"{_ratio_text(min(ratios), max(ratios))} {more_less} {quantity} than {result['model']}"
        else:
            amount = f"{quantity} where {result['model']} has none"
        zero = len(diffs) - len(ratios)
        text = (f"{quantity.capitalize()}: {file} has {amount} on {len(diffs)} joint(s) ({joints})"
                + (f"; {result['model']} has 0 on {zero} of them" if zero and ratios else "")
                + f". Sim-to-real risk: {RISK[(quantity, above)]}. Is the difference deliberate?")
        if quantity == "damping" and result["model"].lower().endswith((".xml", ".mjcf")):
            integrator = (result.get("timing") or {}).get("integrator", "Euler")
            eulerdamp = (result.get("timing") or {}).get("eulerdamp", True)
            if integrator == "Euler" and eulerdamp:
                text += (" If not, give the MJCF the trained value as the joint's damping: this model uses the Euler integrator, "
                         "which integrates joint damping implicitly but an actuator's kv explicitly, so a kv this large can stop "
                         "the drive tracking at this timestep (or switch to integrator=\"implicitfast\" and use kv).")
            elif integrator in ("implicit", "implicitfast"):
                text += (f" If not, give the MJCF the trained value: with integrator=\"{integrator}\", MuJoCo integrates kv "
                         "implicitly, so set the position actuator's kv to the trained damping minus the joint damping.")
            else:
                text += (f" If not, give the MJCF the trained value; with integrator=\"{integrator}\" (explicit), a large damping "
                         "can be unstable at this timestep, so check the result in simulation.")
        out.append(text)
    out += [_tuned_text(result, item) for item in result.get("tuned", [])]
    for column in result["columns"]:
        pairs = []
        for row in result["joints"]:
            if row["quantity"] != "damping":
                continue
            for cell in row["values"]:
                if cell["file"] != column["file"] or cell["config"] is None:
                    continue
                k = next((c["config"] for r in result["joints"] if r["joint"] == row["joint"] and r["quantity"] == "stiffness"
                          for c in r["values"] if c["file"] == column["file"]), None)
                if k:
                    pairs.append((cell["config"], 2.0 * math.sqrt(k)))
        if any(item["file"] == column["file"] for item in result.get("tuned", [])):
            continue  # said in its own line above
        if len(pairs) > 1 and all(abs(d / c - 1.0) <= 0.01 for d, c in pairs):
            out.append(f"Note ({column['file']}): damping is 2 x sqrt(stiffness) on all {len(pairs)} joints, the critical-damping "
                       "rule for a unit mass, so the trained value looks chosen rather than copied.")
    t = result.get("timing") or {}
    if t:
        step = f"Physics step: {result['model']} {t['model_timestep']:g} s ({t['model_where']}), integrator {t['integrator']}"
        if "train_dt" in t:
            step += f", training {t['train_dt']:g} s ({t['train_dt_where']})"
            if abs(t["train_dt"] / t["model_timestep"] - 1.0) > TOLERANCE:
                step += f": {max(t['train_dt'], t['model_timestep']) / min(t['train_dt'], t['model_timestep']):.3g}x apart"
        out.append(step + ".")
        if "train_period" in t:
            period = (f"Policy period in training: {t['train_dt']:g} s x decimation {t['decimation']:g} "
                      f"({t['decimation_where']}) = {t['train_period']:g} s")
            if "mujoco_period" in t:
                period += (f"; in MuJoCo: {t['model_timestep']:g} s x {t['mujoco_decimation']:g} = {t['mujoco_period']:g} s"
                           + (". They differ: each action is held for a different time than in training. Is that deliberate?"
                              if t.get("differs") else ", the same."))
            else:
                period += (f". Does the MuJoCo runner step the policy every {t['train_period']:g} s "
                           f"(decimation {t['train_period'] / t['model_timestep']:g} at {t['model_timestep']:g} s)? "
                           "Pass --mujoco-decimation to compare.")
            out.append(period + ("" if period.endswith(("?", ".")) else "."))
        elif "train_dt" not in t or "decimation" not in t:
            missing = " and ".join(k for k, key in (("sim dt", "train_dt"), ("decimation", "decimation")) if key not in t)
            out.append(f"Training {missing} not set in the config files given: Isaac Lab and mjlab then take them from the env base class "
                       "the task inherits, which changes between versions. Pass --sim-dt and --decimation to compare the "
                       "physics step and the policy period.")
    return out


def _num(value: float | None) -> str:
    return "not stated" if value is None else f"{value:.6g}"


def _what(quantity: str, role: str | None) -> str:
    """How a row's value is named: "effort", "velocity (no-load speed)", "peak torque (vs effort)"."""
    if quantity == "peak":
        return "peak torque (vs effort)"
    return f"{quantity} ({role})" if role else quantity


def _subject(result: dict) -> str:
    stated = {r["quantity"] for r in result["joints"] if any(cell["config"] is not None for cell in r["values"])}
    if any(r["differs"] is not None for r in result.get("ranges", [])):
        return "Joint values" if stated else "Joint ranges"
    if stated & set(GAINS):
        return "Limits, armature and gains" if "armature" in stated else "Limits and gains"
    return "Limits and armature" if "armature" in stated else "Limits"


def summary(result: dict) -> str:
    counts = result["counts"]
    files = _compared_files(result)
    if result.get("not_compared") and not counts["compared"] and not counts["differ"]:
        return f"Not compared: no joint limit in {result['model']} was checked against {_not_compared_text(result)}. This is not a pass."
    if counts["differ"]:
        return (f"{_subject(result)} in {result['model']} and {files} differ on {counts['differ']} of {counts['compared']} joint values "
                "compared. This says where they differ, not which is right.")
    if counts["compared"]:
        ranged = f" (joint travel within {RANGE_TOLERANCE:.0%})" if any(r["differs"] is False for r in result.get("ranges", [])) else ""
        tuned = counts.get("tuned", 0)
        if tuned:
            return (f"{_subject(result)} in {result['model']} and {files} agree within {TOLERANCE:.1%}{ranged} on {counts['compared'] - tuned} of "
                    f"{counts['compared']} joint values compared; the other {tuned} are damping that looks tuned on purpose, shown as info.")
        return f"{_subject(result)} in {result['model']} and {files} agree within {TOLERANCE:.1%}{ranged} on all {counts['compared']} joint values compared."
    info = sum(1 for row in result["joints"] for cell in row["values"] if cell.get("kind") == "info" and cell["config"] is not None)
    robot = result.get("robot_config")
    if robot:
        others = [c["file"] for c in result["columns"] if c["file"] != robot["file"]]
        if others:
            return (f"Nothing differs: {', '.join(others)} set{'s' if len(others) == 1 else ''} no limit of {'its' if len(others) == 1 else 'their'} own "
                    f"for {result['model']}'s joints, so the {robot['count']} value(s) {robot['file']} sets apply (mjlab writes them into the MJCF).")
    if info:
        return (f"No joint limit could be compared between {result['model']} and {files}; {info} value(s) are shown as info, "
                "not counted (by design, see the info rows).")
    return f"No joint limit could be compared between {result['model']} and {files}."


def _ends(ends: list[float], unit: str) -> str:
    low, high = (f"{round(v, 1) + 0.0:.10g}" for v in ends)
    return f"{low} to {high} {unit} ({round(ends[1] - ends[0], 1):.10g} of travel)"


def _range_lines(result: dict) -> list[str]:
    out = []
    for r in result.get("ranges", []):
        other = r["file"] + (f" {r['other_joint']}" if r["other_joint"] != r["joint"] else "")
        if r["differs"] is None:
            out.append(f"  {'-':<8}{r['joint']} range: not compared with {other} ({r['why']})")
            continue
        out.append(f"  {'differs' if r['differs'] else 'same':<8}{r['joint']} range: {result['model']} {_ends(r['model'], r['unit'])}, "
                   f"{other} {_ends(r['other'], r['unit'])} ({r['where']})")
    for file in dict.fromkeys(r["file"] for r in result.get("ranges", []) if r["differs"]):
        mine = [r for r in result["ranges"] if r["file"] == file and r["differs"] is not None]
        out.append(f"Range: {sum(r['differs'] for r in mine)} of {len(mine)} joints have travel more than {RANGE_TOLERANCE:.0%} apart in "
                   f"{result['model']} and {file}. Are these the same hardware version? A policy or plan made on the wider one can ask "
                   "the other for a position it cannot reach.")
    if any(r["other_joint"] != r["joint"] for r in result.get("ranges", [])):
        out.append("Range: some names were matched after dropping a trailing _joint; every other value needs the same name in both files.")
    return out


def lines(result: dict) -> list[str]:
    out = [summary(result)]
    if result.get("not_compared") and not out[0].startswith("Not compared"):
        out.append(f"Not compared: {_not_compared_text(result)}. Nothing in this result covers it.")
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
            if cell["model"] is None and not cell.get("unbounded"):  # nothing to compare against: counted below, not listed
                if cell["config"] is not None:
                    unstated[(cell["file"], row["quantity"])] = unstated.get((cell["file"], row["quantity"]), 0) + 1
                continue
            if row["quantity"] == "peak" and cell["config"] is None:
                continue  # no curve in this column
            mark = "info" if cell.get("kind") == "info" else ("differs" if cell["differs"] else ("same" if cell["differs"] is False else "-"))
            ratio = "" if cell["ratio"] is None else f"  ratio {cell['ratio']:.3f}"
            field_text = f"{cell['field']}, " if cell.get("role") and cell.get("field") else ""
            where = f" ({field_text}{cell['where']})" if cell["where"] else ""
            stated = f"no limit ({cell['unbounded']})" if cell.get("unbounded") else _num(cell["model"])
            if cell.get("model_note"):
                stated += f" ({cell['model_note']})"
            rounded = ""
            if cell.get("rounding"):
                places = cell["rounding"]["places"]
                coarse = cell["config"] if cell["rounding"]["value"] == cell["model"] else cell["model"]
                rounded = (f"  ({_num(cell['rounding']['value'])} rounded to {places} decimal place{'s' if places != 1 else ''} "
                           f"is {_num(coarse)})")
            out.append(f"  {mark:<8}{row['joint']} {_what(row['quantity'], cell.get('role'))}: {result['model']} {stated}, "
                       f"{cell['file']} {_num(cell['config'])}{where}{ratio}{rounded}")
    out += _range_lines(result)
    info_roles = {cell.get("role") for row in result["joints"] for cell in row["values"] if cell.get("kind") == "info"}
    if ROLES["peak"] in info_roles:
        out.append("info rows: a DC motor's peak torque (saturation_effort) is shown, not counted: a peak above the clip is by design.")
    if result.get("robot_config"):
        out.append(f"info rows: {result['robot_config']['file']} sets these values and mjlab writes them into {result['model']}, "
                   "so they are the model's: shown, not compared with themselves.")
    if ROLES["safety_clip"] in info_roles:
        out.append(f"info rows: a training clip ({SAFETY_FIELD}) on the file it scales is shown, not counted: its ratio is the clip factor by design.")
    for curve in result.get("curves", []):
        numbers = ", ".join(f"{name} {_num(item['value'])}" + (f" ({item['note']})" if item.get("note") else "")
                            for name, item in curve["numbers"].items())
        cls = f", class at {curve['class_where']}" if curve.get("class_where") else ""
        out.append(f"Curve ({curve['file']}): {curve['class']} at {curve['where']}{cls}, joints {', '.join(curve['joints']) or '?'}: {numbers}")
        out.append(f"  read as {curve['formula']}")
    out += questions(result)
    for (label, quantity), count in unstated.items():
        if quantity in GAINS:
            out.append(f"{label}: {count} {quantity} values not compared ({result['model']} has no position gain for those joints: "
                       "PD gains, if any, are in controller code, not the model file)")
        elif quantity == "armature":
            out.append(f"{label}: {count} armature values not compared ({result['model']} is a URDF: URDF has no armature element, "
                       "so the simulator takes armature from the config)")
        else:
            hint = ("; for an mjlab robot, also give the robot config that builds this MJCF (its *_constants.py), whose limits mjlab applies"
                    if result["model"].lower().endswith(".xml") and not result.get("robot_config") else "")
            out.append(f"{label}: {count} {quantity} values not compared ({result['model']} states no {quantity} limit for those joints{hint})")
    for column in result["columns"]:
        label = column["file"]
        if column["config_only"]:
            out.append(f"In {label} only (matches no joint in {result['model']}): {', '.join(column['config_only'])}")
        for quantity, joints in column["model_only"].items():
            if joints:
                what = "armature" if quantity == "armature" else f"{quantity} limit"
                out.append(f"No {what} for these joints in {label}: {', '.join(joints)}")
        for item in column["ambiguous"]:
            keys = ", ".join(f"{e['key']}={e['value']:g} ({e['where']})" for e in item["entries"])
            out.append(f"Not compared, {item['joint']} {item['quantity']} is matched by keys with different values in {label}: {keys}")
        for item in column["not_read"]:
            why = item.get("why") or "not a number the check can read"
            where = item.get("where") or f"{column.get('source') or label}:{item['line']}"
            out.append(f"Not read: {where} {item['field']} = {item['text']} ({why})")
    out.append(f"exit {result['exit_code']}")
    return out


# ------------------------------------------------------------------------------------------------
# The row in a model report (--limits-config)

ROW_RULE = {
    "rule": "per-joint effort and velocity limits (and armature and drive stiffness and damping, where a config states them) in the robot file and each --limits-config agree within 0.5%; between two robot files, joint travel within 25%",
    "source": "robocad-check limits (it says where they differ, not which is right)",
}


def row(result: dict) -> dict:
    diffs = differences(result)
    files = _compared_files(result)
    counts = result["counts"]
    if diffs:
        def shown_value(d: dict, key: str) -> str:
            return f"{d[key]:.1f} {d['unit']}" if d["quantity"] == "range" else _num(d[key])

        shown = "; ".join(f"{d['joint']} {_what(d['quantity'], d.get('role'))} {shown_value(d, 'model')} here vs {shown_value(d, 'config')} ({d['where']})"
                          for d in diffs[:6])
        more = f"; and {len(diffs) - 6} more" if len(diffs) > 6 else ""
        status = "warn"
        explanation = (f"Joint limits differ from {files} on {len(diffs)} of {counts['compared']} values compared: {shown}{more}. "
                       "This says where they differ, not which is right.")
    elif result.get("tuned"):
        status = "info"
        explanation = summary(result) + " " + " ".join(_tuned_text(result, item) for item in result["tuned"])
    elif counts["compared"]:
        status = "pass"
        explanation = f"Joint limits agree with {files} within {TOLERANCE:.1%} on all {counts['compared']} values compared."
    else:
        status = "info"
        files = files or ", ".join(result["config_files"])
        explanation = f"No joint limit could be compared with {files}: no joint name or key matched, or no value was stated on both sides."
    if result.get("not_compared"):
        explanation += f" Not compared: {_not_compared_text(result)}."
    return {
        "id": "config_limits",
        "status": status,
        "measured": {
            "configs": list(result["config_files"]),
            "columns": [c["file"] for c in result["columns"]],
            "config_names": {c["file"]: c["config"] for c in result["columns"] if c.get("config")},
            "compared": counts["compared"],
            **({"not_compared": result["not_compared"]} if result.get("not_compared") else {}),
            **({"tuned": [{"file": item["file"], "quantity": item["quantity"], "joint": joint} for item in result["tuned"] for joint in item["joints"]]}
               if result.get("tuned") else {}),
            "differ": diffs,
            "config_only": {c["file"]: c["config_only"] for c in result["columns"] if c["config_only"]},
            "ambiguous": [dict(item, file=c["file"]) for c in result["columns"] for item in c["ambiguous"]],
            "not_read": [dict(item, file=c["file"]) for c in result["columns"] for item in c["not_read"]],
            "curves": result.get("curves", []),
        },
        "threshold": dict(ROW_RULE),
        "explanation": explanation,
    }
