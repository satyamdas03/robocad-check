"""A plain-XML reader for MJCF, written so the website can mirror it rule for rule.

The Tier-1 MJCF reader (``model_checks.load_mjcf``) goes through MuJoCo's compiler. The browser has
no MuJoCo, so anything the website must agree with is read here from the XML itself: default
classes and ``childclass``, ``compiler angle`` / ``eulerseq`` / ``meshdir``, every orientation form
(``quat``, ``euler``, ``axisangle``, ``xyaxes``, ``zaxis``), ``fromto``, mesh assets with ``scale``,
inertials, joints, ``ref`` and keyframes, joint damping / frictionloss / armature / actuatorfrcrange, and joint
actuators. ``RoboCAD-web/src/model/mjcf.ts`` is the TypeScript mirror.

``tests/test_mjcf_reader.py`` checks this reader against MuJoCo's compiled model (body frames,
geom sizes and placements, masses, inertias, joint ranges, start values), so a reading mistake here
shows up as a failing test, not as a wrong number on the page.

``read_mjcf(path, follow_includes=True)`` first splices every ``<include file=...>`` in, as MuJoCo does
(the file is looked up from the main file's folder, then from the including file's, which is what
MuJoCo 3.11 does; a loop, a missing file, a file outside the allowed folder or more than
``MAX_INCLUDES`` files is an error, not a guess). ``MjcfDoc.files`` then lists every file read. The
default stays ``follow_includes=False``: the website reads one dropped file and must agree.

What the reader does not follow is listed in ``MjcfDoc.unsupported`` (``<include>``, ``<frame>``,
``<replicate>``, ``<attach>``, ``<composite>``, ``<flexcomp>`` and the compiler options that rewrite
masses or frames). A caller that needs a number from a file with any of those must skip, not guess.

Actuators: MuJoCo keeps one actuator default per class, shared by every actuator element type
(``<position>``, ``<motor>``, ...). The reader follows a class chain that uses one element type; a
chain that mixes types (a ``<velocity>`` default under a ``<position>`` actuator leaks its kv) is
marked ``read=False``, and a damping ratio (kv from the mass matrix) leaves kv unread. Common
attributes (gear, force and control ranges and their ``limited`` flags) are read either way.
``tests/test_model_checks_joints.py`` checks every value read against MuJoCo's compiled model.

Body names follow ``load_mjcf``: the name, or ``body_<index>`` with MuJoCo's depth-first index.
"""
from __future__ import annotations

import contextlib
import contextvars
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path

from defusedxml import ElementTree as ET

UNSUPPORTED_ELEMENTS = ("include", "frame", "replicate", "attach", "composite", "flexcomp")
UNSUPPORTED_COMPILER = {
    "boundmass": None,
    "boundinertia": None,
    "balanceinertia": "true",
    "fusestatic": "true",
    "inertiafromgeom": "true",
    "alignfree": "true",
    "fitaabb": "true",
}
SIZED_TYPES = ("box", "sphere", "capsule", "cylinder", "ellipsoid", "mesh")
ACTUATOR_TAGS = ("general", "motor", "position", "velocity", "intvelocity", "damper", "cylinder", "muscle", "adhesion", "plugin")


# ------------------------------------------------------------------------------------------------
# Small vector helpers (quaternions are w, x, y, z, as MuJoCo writes them)

def _mulquat(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def _normquat(q):
    n = math.sqrt(sum(v * v for v in q))
    return (1.0, 0.0, 0.0, 0.0) if n < 1e-15 else tuple(v / n for v in q)


def quat_to_mat(q) -> list[list[float]]:
    w, x, y, z = _normquat(q)
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]


def _mat_to_quat(m) -> tuple[float, float, float, float]:
    """Rotation matrix to quaternion (any sign; only the rotation is used)."""
    trace = m[0][0] + m[1][1] + m[2][2]
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        return _normquat(((s / 4), (m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s))
    if m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        s = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2
        return _normquat(((m[2][1] - m[1][2]) / s, s / 4, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s))
    if m[1][1] > m[2][2]:
        s = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2
        return _normquat(((m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s, s / 4, (m[1][2] + m[2][1]) / s))
    s = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2
    return _normquat(((m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, s / 4))


def z_to_quat(vec) -> tuple[float, float, float, float]:
    """MuJoCo's mjuu_z2quat: the rotation taking +z to ``vec``."""
    axis = [-vec[1], vec[0], 0.0]  # (0, 0, 1) x vec
    s = math.sqrt(axis[0] ** 2 + axis[1] ** 2)
    if s < 1e-10:
        axis = [1.0, 0.0, 0.0]
    else:
        axis = [axis[0] / s, axis[1] / s, 0.0]
    angle = math.atan2(s, vec[2])
    half = math.sin(angle / 2)
    return (math.cos(angle / 2), axis[0] * half, axis[1] * half, axis[2] * half)


def _rotate(m, v):
    return tuple(m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2] for i in range(3))


def place_box(low, high, pos, quat):
    """Axis-aligned box, in the parent frame, around a local box placed by ``pos`` / ``quat``."""
    rot = quat_to_mat(quat)
    centre = [(low[i] + high[i]) / 2.0 for i in range(3)]
    half = [(high[i] - low[i]) / 2.0 for i in range(3)]
    out_low, out_high = [], []
    for i in range(3):
        c = pos[i] + sum(rot[i][j] * centre[j] for j in range(3))
        h = sum(abs(rot[i][j]) * half[j] for j in range(3))
        out_low.append(c - h)
        out_high.append(c + h)
    return tuple(out_low), tuple(out_high)


def union(a, b):
    if a is None:
        return b
    return (tuple(min(a[0][i], b[0][i]) for i in range(3)), tuple(max(a[1][i], b[1][i]) for i in range(3)))


# ------------------------------------------------------------------------------------------------
# Mesh bounds, read the way RoboCAD-web/src/model/mesh.ts reads them

def mesh_file_bounds(data: bytes):
    """Box around the vertices of a binary STL, ASCII STL or OBJ; None when none were read."""
    if len(data) >= 84:
        triangles = struct.unpack_from("<I", data, 80)[0]
        if triangles and len(data) == 84 + triangles * 50:
            low = [math.inf] * 3
            high = [-math.inf] * 3
            for t in range(triangles):
                base = 84 + t * 50 + 12
                for v in range(3):
                    xyz = struct.unpack_from("<fff", data, base + v * 12)
                    for i in range(3):
                        low[i] = min(low[i], xyz[i])
                        high[i] = max(high[i], xyz[i])
            return (tuple(low), tuple(high)) if low[0] <= high[0] else None
    if len(data) > 64 * 1024 * 1024:
        return None
    text = data.decode("utf-8", errors="replace")
    low = [math.inf] * 3
    high = [-math.inf] * 3
    seen = 0
    for line in text.replace("\r\n", "\n").split("\n"):
        words = line.strip().split()
        if not words or words[0] not in ("v", "vertex"):
            continue
        try:
            xyz = [float(w) for w in words[1:4]]
        except ValueError:
            continue
        if len(xyz) != 3 or not all(math.isfinite(v) for v in xyz):
            continue
        for i in range(3):
            low[i] = min(low[i], xyz[i])
            high[i] = max(high[i], xyz[i])
        seen += 1
    return (tuple(low), tuple(high)) if seen else None


# ------------------------------------------------------------------------------------------------
# The document

@dataclass
class MjGeom:
    type: str
    size: tuple[float, ...]
    pos: tuple[float, float, float]
    quat: tuple[float, float, float, float]
    mesh: str | None = None
    has_mass: bool = True
    contype: int = 1  # MuJoCo collides two geoms when (contype1 & conaffinity2) | (contype2 & conaffinity1)
    conaffinity: int = 1


@dataclass
class MjJoint:
    name: str
    type: str  # hinge, slide, ball, free
    limited: bool
    range: tuple[float, float]
    ref: float
    damping: float = 0.0
    frictionloss: float = 0.0
    armature: float = 0.0  # MuJoCo's default when no attribute or class sets it
    armature_set: bool = False  # the file (or a default class) states armature
    actfrc_limited: bool = False
    actfrc_range: tuple[float, float] = (0.0, 0.0)
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0)  # the stated axis (default 0 0 1), normalised as MuJoCo compiles it
    stated_range: tuple[float, float] | None = None  # the range as written, before the compiler's angle unit (None: no range)


@dataclass
class MjActuator:
    """One actuator as MuJoCo would compile it, for the values the joint comparison needs.

    ``joint`` is the target of a joint transmission (``joint`` / ``jointinparent``), else None.
    ``read`` is False when the reader cannot follow MuJoCo for the type-specific values (an element
    type other than motor / position / velocity / general, or a default chain mixing types); then
    ``direct_gain``, ``kp`` and ``kv`` are None and say nothing. ``direct_gain`` is set when the
    force is gain x control (no bias, no dynamics). ``kv_read`` is False when kv comes from a
    damping ratio."""

    tag: str
    joint: str | None
    gear: float = 1.0
    forcelimited: bool = False
    forcerange: tuple[float, float] = (0.0, 0.0)
    ctrllimited: bool = False
    ctrlrange: tuple[float, float] = (0.0, 0.0)
    read: bool = False
    direct_gain: float | None = None
    kp: float | None = None
    kv: float | None = None
    kv_read: bool = True
    name: str = ""


@dataclass
class MjBody:
    index: int
    name: str
    parent: int
    pos: tuple[float, float, float]
    quat: tuple[float, float, float, float]
    joints: list[MjJoint] = field(default_factory=list)
    geoms: list[MjGeom] = field(default_factory=list)
    inertial: dict | None = None
    world_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    world_quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)


@dataclass
class MjcfDoc:
    bodies: list[MjBody] = field(default_factory=list)  # index 0 is the world body
    meshes: dict[str, dict] = field(default_factory=dict)  # name -> {"file", "scale"}
    keyframes: list[dict] = field(default_factory=list)  # {"name", "qpos"}
    meshdir: str = ""
    unsupported: list[str] = field(default_factory=list)
    error: str | None = None
    actuators: list[MjActuator] = field(default_factory=list)
    files: list[Path] = field(default_factory=list)  # follow_includes: the main file, then each file spliced in
    timestep: float = 0.002  # <option timestep>, MuJoCo's default 0.002 s when no option sets it
    timestep_set: bool = False
    integrator: str = "Euler"  # <option integrator>, MuJoCo's default Euler
    eulerdamp: bool = True  # <option><flag eulerdamp>: Euler integrates joint damping implicitly unless disabled
    # <equality>: (kind, first, second) for connect / weld (body names; "" = the world body) and joint
    # (joint names; "" = none). A connect or weld given by sites is kept as ("site", "", "").
    equality: list[tuple[str, str, str]] = field(default_factory=list)
    angle_degree: bool = True  # <compiler angle>: MuJoCo's default is degree
    compiler: bool = False  # the file (with its includes) has a <compiler> element

    def body_name(self, index: int) -> str:
        return self.bodies[index].name or f"body_{index}"


def _floats(text: str | None) -> list[float] | None:
    if text is None:
        return None
    try:
        return [float(v) for v in text.split()]
    except ValueError:
        return None


def _num(text: str | None, default: float) -> float:
    """One number, or ``default`` when the text is missing or is not exactly one number."""
    values = _floats(text)
    return values[0] if values is not None and len(values) == 1 else default


class _Defaults:
    def __init__(self) -> None:
        self.classes: dict[str, dict[str, dict[str, str]]] = {}
        # per class, every actuator-type default element from the root class down, in file order
        self.actuators: dict[str, list[tuple[str, dict[str, str]]]] = {}

    def read(self, element, parent: str | None) -> None:
        name = element.get("class") or ("main" if parent is None else "")
        inherited = {tag: dict(attrs) for tag, attrs in self.classes.get(parent, {}).items()} if parent else {}
        own = inherited
        chain = list(self.actuators.get(parent, [])) if parent else []
        for child in element:
            if not isinstance(child.tag, str) or child.tag == "default":
                continue
            own.setdefault(child.tag, {}).update(child.attrib)
            if child.tag in ACTUATOR_TAGS:
                chain.append((child.tag, dict(child.attrib)))
        self.classes[name] = own
        self.actuators[name] = chain
        for child in element:
            if isinstance(child.tag, str) and child.tag == "default":
                self.read(child, name)

    def attrs(self, element, cls: str) -> dict[str, str]:
        merged = dict(self.classes.get(element.get("class") or cls, {}).get(element.tag, {}))
        merged.update(element.attrib)
        return merged


def _limited(flag: str | None, rng: tuple[float, float], autolimits: bool) -> bool:
    """MuJoCo's ``limited`` rule for actuator and joint force ranges: ``auto`` means limited when
    autolimits is on and the range is not 0 0."""
    if flag == "true":
        return True
    if flag == "false":
        return False
    return autolimits and not (rng[0] == 0.0 and rng[1] == 0.0)


def _pair(text: str | None) -> tuple[float, float] | None:
    values = _floats(text)
    return (values[0], values[1]) if values is not None and len(values) == 2 else None


def _actuator(tag: str, attrs: dict[str, str], chain: list[tuple[str, dict[str, str]]], autolimits: bool) -> MjActuator:
    """Apply the class chain, then the element, as MuJoCo's parser does for the fields read here."""
    steps = [*chain, (tag, attrs)]
    gear, force, ctrl, force_flag, ctrl_flag = 1.0, (0.0, 0.0), (0.0, 0.0), "auto", "auto"
    for _, step in steps:
        values = _floats(step.get("gear"))
        if values:
            gear = values[0]
        force = _pair(step.get("forcerange")) or force
        ctrl = _pair(step.get("ctrlrange")) or ctrl
        force_flag = step.get("forcelimited", force_flag)
        ctrl_flag = step.get("ctrllimited", ctrl_flag)
    act = MjActuator(
        tag=tag,
        name=attrs.get("name") or "",
        joint=attrs.get("joint") or attrs.get("jointinparent") or None,
        gear=gear,
        forcelimited=_limited(force_flag, force, autolimits),
        forcerange=force,
        ctrllimited=_limited(ctrl_flag, ctrl, autolimits),
        ctrlrange=ctrl,
    )
    if tag == "motor":  # motor sets unit gain, no bias, no dynamics, whatever the defaults said
        act.read, act.direct_gain = True, 1.0
        return act
    if tag not in ("position", "velocity", "general") or {t for t, _ in steps} != {tag}:
        return act
    act.read = True
    if tag == "position":
        kp, kv, ratio = 1.0, 0.0, 0.0
        for _, step in steps:
            if "kp" in step:
                kp = _num(step["kp"], kp)
            if "kv" in step:
                kv, ratio = _num(step["kv"], 0.0), 0.0
            if "dampratio" in step:
                kv, ratio = 0.0, _num(step["dampratio"], 0.0)
        act.kp = kp if kp != 0.0 else None
        act.kv = kv if kv != 0.0 else None
        act.kv_read = ratio == 0.0
        return act
    if tag == "velocity":
        kv = 1.0
        for _, step in steps:
            if "kv" in step:
                kv = _num(step["kv"], kv)
        act.kv = kv if kv != 0.0 else None
        return act
    gaintype, biastype, dyntype = "fixed", "none", "none"
    gain = [1.0] + [0.0] * 9
    bias = [0.0] * 10
    for _, step in steps:
        gaintype = step.get("gaintype", gaintype)
        biastype = step.get("biastype", biastype)
        dyntype = step.get("dyntype", dyntype)
        for key, target in (("gainprm", gain), ("biasprm", bias)):
            values = _floats(step.get(key))
            if values:
                target[: min(len(values), 10)] = values[:10]
    if dyntype == "none" and gaintype == "fixed" and biastype == "none":
        act.direct_gain = gain[0]
    elif gaintype == "fixed" and biastype == "affine" and gain[0] != 0.0 and bias[0] == 0.0 and bias[1] == -gain[0] and dyntype in ("none", "filterexact"):
        act.kp = gain[0]
        act.kv = -bias[2] if bias[2] < 0.0 else None
        act.kv_read = bias[2] <= 0.0  # a positive bias[2] is a damping ratio
    elif gaintype == "fixed" and biastype == "affine" and gain[0] != 0.0 and bias[0] == 0.0 and bias[1] == 0.0 and bias[2] == -gain[0] and dyntype == "none":
        act.kv = gain[0]
    else:
        act.read = False
    return act


MAX_INCLUDES = 200


class IncludeError(Exception):
    """An <include> the reader will not splice in: the message says which and why."""


def _inside(path: Path, folder: Path) -> bool:
    try:
        path.relative_to(folder)
        return True
    except ValueError:
        return False


def expand_includes(path: str | Path, allowed: str | Path | None = None):
    """The XML root of ``path`` with every ``<include file=...>`` replaced by the children of the file's
    ``<mujoco>`` root, recursively, and the list of files read (main file first). A name is looked up
    from the main file's folder, then from the including file's (MuJoCo 3.11). ``allowed``: the folder
    every file must sit in (default: the main file's folder). Raises IncludeError."""
    main = Path(path).resolve()
    base = main.parent
    limit = Path(allowed).resolve() if allowed is not None else base
    files = [main]

    def resolve(name: str, including: Path) -> Path:
        name = name.replace("\\", "/")
        for folder in (base, including.parent):
            candidate = (folder / name).resolve()
            if candidate.is_file():
                if not _inside(candidate, limit):
                    raise IncludeError(f"{including.name}: included file {name} is outside {limit.name}/: not read")
                return candidate
        raise IncludeError(f"{including.name}: included file {name} not found")

    def splice(element, source: Path, stack: tuple[Path, ...]) -> None:
        i = 0
        while i < len(element):
            child = element[i]
            if child.tag != "include":
                splice(child, source, stack)
                i += 1
                continue
            name = child.get("file")
            if not name:
                raise IncludeError(f"{source.name}: an <include> has no file attribute")
            target = resolve(name, source)
            if target in stack:
                raise IncludeError(f"{source.name}: {name} includes itself through {' -> '.join(p.name for p in stack)}")
            if len(files) >= MAX_INCLUDES:
                raise IncludeError(f"more than {MAX_INCLUDES} included files: not read")
            try:
                sub = ET.parse(str(target)).getroot()
            except Exception as exc:
                raise IncludeError(f"{name}: {type(exc).__name__}: {exc}") from None
            if sub.tag != "mujoco":
                raise IncludeError(f"{name}: root element is <{sub.tag}>, not <mujoco>")
            files.append(target)
            splice(sub, target, (*stack, target))
            parts = list(sub)
            element.remove(child)
            for offset, part in enumerate(parts):
                element.insert(i + offset, part)
            i += len(parts)

    root = ET.parse(str(main)).getroot()
    splice(root, main, (main,))
    return root, files


def read_mjcf(path: str | Path, *, follow_includes: bool = False, allowed: str | Path | None = None) -> MjcfDoc:
    """Read an MJCF file's bodies, geoms, inertials, joints, meshes and keyframes from its XML.
    ``follow_includes``: splice ``<include>`` files in first (see ``expand_includes``)."""
    doc = MjcfDoc()
    try:
        if follow_includes:
            root, doc.files = expand_includes(path, allowed)
        else:
            root = ET.parse(str(path)).getroot()
            doc.files = [Path(path)]
    except IncludeError as exc:
        doc.error = str(exc)
        return doc
    except Exception as exc:
        doc.error = f"{type(exc).__name__}: {exc}"
        return doc
    return _read_root(root, doc)


def read_mjcf_text(text: str) -> MjcfDoc:
    doc = MjcfDoc()
    try:
        root = ET.fromstring(text)
    except Exception as exc:
        doc.error = f"{type(exc).__name__}: {exc}"
        return doc
    return _read_root(root, doc)


def _read_root(root, doc: MjcfDoc) -> MjcfDoc:
    if root.tag != "mujoco":
        doc.error = f"root element is <{root.tag}>, not <mujoco>"
        return doc
    for tag in UNSUPPORTED_ELEMENTS:
        if root.find(f".//{tag}") is not None:
            doc.unsupported.append(f"<{tag}>")
    angle_degree = True
    eulerseq = "xyz"  # an invalid sequence (MuJoCo refuses it) is read as xyz
    autolimits = True
    for compiler in root.findall("compiler"):
        doc.compiler = True
        if compiler.get("angle") is not None:
            angle_degree = compiler.get("angle") != "radian"
        if compiler.get("eulerseq") is not None:
            seq = compiler.get("eulerseq")
            eulerseq = seq if len(seq) == 3 and all(c in "xyzXYZ" for c in seq) else "xyz"
        if compiler.get("autolimits") is not None:
            autolimits = compiler.get("autolimits") == "true"
        if compiler.get("meshdir") is not None:
            doc.meshdir = compiler.get("meshdir")
        elif compiler.get("assetdir") is not None and not doc.meshdir:
            doc.meshdir = compiler.get("assetdir")
        for attr, bad in UNSUPPORTED_COMPILER.items():
            value = compiler.get(attr)
            if value is not None and (bad is None or value == bad):
                doc.unsupported.append(f'compiler {attr}="{value}"')
    angle = (math.pi / 180.0) if angle_degree else 1.0
    doc.angle_degree = angle_degree
    for option in root.findall("option"):  # a later <option> overrides an earlier one, as in MuJoCo
        if option.get("timestep") is not None:
            doc.timestep = _num(option.get("timestep"), doc.timestep)
            doc.timestep_set = True
        if option.get("integrator") is not None:
            doc.integrator = option.get("integrator")
        for flag in option.findall("flag"):
            if flag.get("eulerdamp") is not None:
                doc.eulerdamp = flag.get("eulerdamp") != "disable"

    defaults = _Defaults()
    defaults.classes["main"] = {}
    for element in root.findall("default"):
        defaults.read(element, None)

    for asset in root.findall("asset"):
        for mesh in asset.findall("mesh"):
            attrs = defaults.attrs(mesh, "main")
            file = attrs.get("file")
            name = attrs.get("name") or (Path(file.replace("\\", "/")).stem if file else "")
            scale = _floats(attrs.get("scale")) or [1.0, 1.0, 1.0]
            doc.meshes[name] = {"file": file, "scale": tuple(scale) if len(scale) == 3 else (1.0, 1.0, 1.0)}

    def orientation(attrs) -> tuple[float, float, float, float]:
        if attrs.get("quat") is not None:
            q = _floats(attrs["quat"]) or [1, 0, 0, 0]
            return _normquat(tuple(q[:4])) if len(q) == 4 else (1.0, 0.0, 0.0, 0.0)
        if attrs.get("axisangle") is not None:
            v = _floats(attrs["axisangle"]) or []
            if len(v) != 4:
                return (1.0, 0.0, 0.0, 0.0)
            n = math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2) or 1.0
            a = v[3] * angle
            s = math.sin(a / 2)
            return (math.cos(a / 2), v[0] / n * s, v[1] / n * s, v[2] / n * s)
        if attrs.get("euler") is not None:
            e = _floats(attrs["euler"]) or []
            if len(e) != 3:
                return (1.0, 0.0, 0.0, 0.0)
            q = (1.0, 0.0, 0.0, 0.0)
            for i in range(3):
                a = e[i] * angle
                tmp = [math.cos(a / 2), 0.0, 0.0, 0.0]
                tmp[1 + "xyz".index(eulerseq[i].lower())] = math.sin(a / 2)
                q = _mulquat(q, tmp) if eulerseq[i].islower() else _mulquat(tmp, q)
            return _normquat(q)
        if attrs.get("xyaxes") is not None:
            v = _floats(attrs["xyaxes"]) or []
            if len(v) != 6:
                return (1.0, 0.0, 0.0, 0.0)
            x = v[:3]
            nx = math.sqrt(sum(c * c for c in x)) or 1.0
            x = [c / nx for c in x]
            y = v[3:6]
            d = sum(x[i] * y[i] for i in range(3))
            y = [y[i] - d * x[i] for i in range(3)]
            ny = math.sqrt(sum(c * c for c in y)) or 1.0
            y = [c / ny for c in y]
            z = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]]
            return _mat_to_quat([[x[i], y[i], z[i]] for i in range(3)])
        if attrs.get("zaxis") is not None:
            v = _floats(attrs["zaxis"]) or []
            if len(v) != 3:
                return (1.0, 0.0, 0.0, 0.0)
            n = math.sqrt(sum(c * c for c in v)) or 1.0
            return _normquat(z_to_quat([c / n for c in v]))
        return (1.0, 0.0, 0.0, 0.0)

    def vec3(text, default=(0.0, 0.0, 0.0)):
        v = _floats(text)
        return tuple(v[:3]) if v and len(v) >= 3 else default

    worldbody = root.find("worldbody")
    doc.bodies.append(MjBody(index=0, name="world", parent=-1, pos=(0.0, 0.0, 0.0), quat=(1.0, 0.0, 0.0, 0.0)))

    def read_body(element, parent: int, cls: str) -> None:
        index = len(doc.bodies)
        child_cls = element.get("childclass") or cls
        body = MjBody(
            index=index,
            name=element.get("name") or "",
            parent=parent,
            pos=vec3(element.get("pos")),
            quat=orientation(element.attrib),
        )
        doc.bodies.append(body)
        parent_body = doc.bodies[parent]
        rot = quat_to_mat(parent_body.world_quat)
        offset = _rotate(rot, body.pos)
        body.world_pos = tuple(parent_body.world_pos[i] + offset[i] for i in range(3))
        body.world_quat = _normquat(_mulquat(parent_body.world_quat, body.quat))
        for child in element:
            if not isinstance(child.tag, str):
                continue
            if child.tag == "inertial":
                attrs = child.attrib
                body.inertial = {
                    "mass": _num(attrs.get("mass"), 0.0),
                    "pos": vec3(attrs.get("pos")),
                    "diaginertia": _floats(attrs.get("diaginertia")),
                    "fullinertia": _floats(attrs.get("fullinertia")),
                    "quat": orientation(attrs),  # the frame diaginertia is stated in (every MuJoCo orientation form)
                }
            elif child.tag == "freejoint":
                body.joints.append(MjJoint(name=child.get("name") or "", type="free", limited=False, range=(0.0, 0.0), ref=0.0))
            elif child.tag == "joint":
                attrs = defaults.attrs(child, child_cls)
                kind = attrs.get("type", "hinge")
                rng = _floats(attrs.get("range"))
                has_range = rng is not None and len(rng) == 2
                limited_attr = attrs.get("limited", "auto")
                limited = limited_attr == "true" or (limited_attr == "auto" and autolimits and has_range)
                scale = angle if kind in ("hinge", "ball") else 1.0
                low, high = (rng[0] * scale, rng[1] * scale) if has_range else (0.0, 0.0)
                ref = _num(attrs.get("ref"), 0.0) * (angle if kind == "hinge" else 1.0)
                actfrc = _pair(attrs.get("actuatorfrcrange")) or (0.0, 0.0)
                raw_axis = _floats(attrs.get("axis"))
                axis = raw_axis if raw_axis is not None and len(raw_axis) == 3 else [0.0, 0.0, 1.0]
                norm = math.sqrt(sum(v * v for v in axis))
                body.joints.append(
                    MjJoint(
                        name=attrs.get("name") or "",
                        type=kind,
                        limited=limited,
                        range=(low, high),
                        ref=ref,
                        damping=_num(attrs.get("damping"), 0.0),
                        frictionloss=_num(attrs.get("frictionloss"), 0.0),
                        armature=_num(attrs.get("armature"), 0.0),
                        armature_set=attrs.get("armature") is not None,
                        actfrc_limited=_limited(attrs.get("actuatorfrclimited", "auto"), actfrc, autolimits),
                        actfrc_range=actfrc,
                        axis=tuple(v / norm for v in axis) if norm > 0 else (0.0, 0.0, 0.0),
                        stated_range=(rng[0], rng[1]) if has_range else None,
                    )
                )
            elif child.tag == "geom":
                body.geoms.append(_geom(defaults.attrs(child, child_cls), orientation))
            elif child.tag == "body":
                read_body(child, index, child_cls)

    if worldbody is not None:
        for child in worldbody:
            if isinstance(child.tag, str) and child.tag == "body":
                read_body(child, 0, "main")

    for section in root.findall("equality"):
        for child in section:
            if not isinstance(child.tag, str):
                continue
            if child.tag in ("connect", "weld"):
                if child.get("body1") is not None:
                    doc.equality.append((child.tag, child.get("body1") or "", child.get("body2") or ""))
                else:
                    doc.equality.append(("site", "", ""))
            elif child.tag == "joint":
                doc.equality.append(("joint", child.get("joint1") or "", child.get("joint2") or ""))
    for keyframe in root.findall("keyframe"):
        for key in keyframe.findall("key"):
            doc.keyframes.append({"name": key.get("name") or "", "qpos": _floats(key.get("qpos"))})
    for section in root.findall("actuator"):
        for child in section:
            if isinstance(child.tag, str) and child.tag in ACTUATOR_TAGS:
                chain = defaults.actuators.get(child.get("class") or "main", [])
                doc.actuators.append(_actuator(child.tag, dict(child.attrib), chain, autolimits))
    return doc


def _geom(attrs: dict[str, str], orientation) -> MjGeom:
    kind = attrs.get("type", "sphere")
    size = list(_floats(attrs.get("size")) or [])
    while len(size) < 3:
        size.append(0.0)
    raw_pos = _floats(attrs.get("pos")) or []
    pos = tuple(raw_pos[:3]) if len(raw_pos) >= 3 else (0.0, 0.0, 0.0)
    quat = orientation(attrs)
    fromto = _floats(attrs.get("fromto"))
    if fromto is not None and len(fromto) == 6 and kind in ("capsule", "cylinder", "box", "ellipsoid"):
        start, end = fromto[:3], fromto[3:]
        vec = [start[i] - end[i] for i in range(3)]
        length = math.sqrt(sum(v * v for v in vec))
        pos = tuple((start[i] + end[i]) / 2.0 for i in range(3))
        quat = _normquat(z_to_quat(vec)) if length > 0 else (1.0, 0.0, 0.0, 0.0)
        if kind in ("capsule", "cylinder"):
            size[1] = length / 2.0
        else:
            size[1] = size[0]
            size[2] = length / 2.0
    # MuJoCo gives a geom mass from ``mass``, else from ``density`` (default 1000) x volume
    has_mass = _num(attrs.get("mass"), 1.0) != 0.0 if attrs.get("mass") is not None else _num(attrs.get("density"), 1000.0) != 0.0
    return MjGeom(type=kind, size=tuple(size[:3]), pos=pos, quat=quat, mesh=attrs.get("mesh"), has_mass=has_mass,
                  contype=int(_num(attrs.get("contype"), 1.0)), conaffinity=int(_num(attrs.get("conaffinity"), 1.0)))


def geom_half_extents(geom: MjGeom) -> tuple[float, float, float] | None:
    s = geom.size
    if geom.type in ("box", "ellipsoid"):
        return (abs(s[0]), abs(s[1]), abs(s[2]))
    if geom.type == "sphere":
        return (abs(s[0]),) * 3
    if geom.type == "capsule":
        return (abs(s[0]), abs(s[0]), abs(s[1]) + abs(s[0]))
    if geom.type == "cylinder":
        return (abs(s[0]), abs(s[0]), abs(s[1]))
    return None


# The folder a mesh path may climb to with ``..`` (``mesh_root``). None: the model's own folder.
MESH_ROOT: contextvars.ContextVar[Path | None] = contextvars.ContextVar("mjcf_mesh_root", default=None)


@contextlib.contextmanager
def mesh_root(root: str | Path | None):
    """Within the block, ``mesh_path`` follows ``..`` above the model's folder as far as ``root``
    (a repository whose MJCF sits in ``mjcf/`` with ``meshdir="../meshes"``). The caller vouches for
    ``root`` (robocad_check passes the repository it screened); nothing outside it is touched."""
    token = MESH_ROOT.set(Path(root).resolve() if root is not None else None)
    try:
        yield
    finally:
        MESH_ROOT.reset(token)


def mesh_path(model_path: str | Path, doc: MjcfDoc, file: str) -> Path | None:
    """Where MuJoCo would look for a mesh file (``meshdir`` beside the model), or None when the
    file names a place outside the model's folder: an absolute path, a drive, a UNC share, a
    ``:`` stream, or ``..`` above the folder. The file's text decides these names, so nothing
    outside the folder is ever touched (a UNC path would make Windows send credentials).

    Inside ``mesh_root(root)`` the folder is ``root`` instead: ``..`` may climb from the model's
    folder up to ``root`` and no further."""
    rel = f"{doc.meshdir}/{file}" if doc.meshdir else file
    rel = rel.replace("\\", "/")
    if rel.startswith("/"):
        return None
    base = Path(model_path).parent
    parts: list[str] = []
    root = MESH_ROOT.get()
    if root is not None:
        try:
            parts = list(base.resolve().relative_to(root).parts)
        except ValueError:
            return None
        base = root
    for part in rel.split("/"):
        if part in ("", "."):
            continue
        if ":" in part:
            return None
        if part == "..":
            if not parts:
                return None
            parts.pop()
        else:
            parts.append(part)
    if not parts:
        return None
    return base.joinpath(*parts)


def body_boxes(doc: MjcfDoc, mesh_boxes: dict[str, tuple] | None = None) -> dict[str, tuple]:
    """Per body (``load_mjcf`` name), the box in the body frame around all its geoms, each placed by
    its ``pos`` / ``quat`` (``fromto`` already turned into both). ``mesh_boxes`` maps a mesh asset
    name to the raw box of its file's vertices; the asset ``scale`` is applied here.

    A body is sized only when every geom in it can be sized: a missing mesh file or a plane, height
    field or SDF geom drops the whole body, because a box around some of its parts is too small and
    would make the inertia bound fail a correct body. A file with anything in ``unsupported`` gives
    ``{}``."""
    if doc.error or doc.unsupported:
        return {}
    mesh_boxes = mesh_boxes or {}
    out: dict[str, tuple] = {}
    for body in doc.bodies[1:]:
        box = None
        sized = True
        for geom in body.geoms:
            if geom.type == "mesh":
                asset = doc.meshes.get(geom.mesh or "")
                raw = mesh_boxes.get(geom.mesh or "") if asset else None
                if raw is None:
                    sized = False
                    break
                scale = asset["scale"]
                a = [raw[0][i] * scale[i] for i in range(3)]
                b = [raw[1][i] * scale[i] for i in range(3)]
                low = tuple(min(a[i], b[i]) for i in range(3))
                high = tuple(max(a[i], b[i]) for i in range(3))
            else:
                half = geom_half_extents(geom)
                if half is None or not all(math.isfinite(h) for h in half) or max(half) <= 0.0:
                    sized = False
                    break
                low, high = tuple(-h for h in half), half
            box = union(box, place_box(low, high, geom.pos, geom.quat))
        if sized and box is not None:
            out[doc.body_name(body.index)] = box
    return out


def read_mesh_boxes(model_path: str | Path, doc: MjcfDoc) -> dict[str, tuple]:
    """Raw vertex boxes of the mesh assets whose files sit where the MJCF says (``meshdir``)."""
    out: dict[str, tuple] = {}
    for name, asset in doc.meshes.items():
        if not asset.get("file"):
            continue
        path = mesh_path(model_path, doc, asset["file"])
        if path is None or not path.is_file():
            continue
        box = mesh_file_bounds(path.read_bytes())
        if box is not None:
            out[name] = box
    return out


def inferred_mass_bodies(doc: MjcfDoc) -> list[str]:
    """Bodies with no ``<inertial>`` whose mass MuJoCo infers from their geoms."""
    return [doc.body_name(b.index) for b in doc.bodies[1:] if b.inertial is None and any(g.has_mass for g in b.geoms)]


def welded_bodies(doc: MjcfDoc) -> list[str]:
    """Bodies nested inside another body with no joint: MuJoCo welds them to their parent."""
    return [doc.body_name(b.index) for b in doc.bodies[1:] if b.parent != 0 and not b.joints]


def principal_moments(full) -> tuple[float, float, float]:
    """Eigenvalues of ``fullinertia`` (Ixx Iyy Izz Ixy Ixz Iyz), largest first, as MuJoCo stores
    them in ``body_inertia``. Cyclic Jacobi, mirrored in the website."""
    a = [[full[0], full[3], full[4]], [full[3], full[1], full[5]], [full[4], full[5], full[2]]]
    for _ in range(50):
        off = a[0][1] ** 2 + a[0][2] ** 2 + a[1][2] ** 2
        if off == 0.0:
            break
        for p, q in ((0, 1), (0, 2), (1, 2)):
            if a[p][q] == 0.0:
                continue
            theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q])
            t = (1.0 if theta >= 0 else -1.0) / (abs(theta) + math.sqrt(theta * theta + 1.0))
            c = 1.0 / math.sqrt(t * t + 1.0)
            s = t * c
            for k in range(3):
                akp, akq = a[k][p], a[k][q]
                a[k][p] = c * akp - s * akq
                a[k][q] = s * akp + c * akq
            for k in range(3):
                apk, aqk = a[p][k], a[q][k]
                a[p][k] = c * apk - s * aqk
                a[q][k] = s * apk + c * aqk
    return tuple(sorted((a[0][0], a[1][1], a[2][2]), reverse=True))


def body_inertia(body: MjBody) -> tuple[float, float, float] | None:
    """The diagonal MuJoCo stores for an explicit ``<inertial>``; None when it has neither form."""
    if body.inertial is None:
        return None
    if body.inertial["diaginertia"] is not None and len(body.inertial["diaginertia"]) == 3:
        return tuple(body.inertial["diaginertia"])
    if body.inertial["fullinertia"] is not None and len(body.inertial["fullinertia"]) == 6:
        return principal_moments(body.inertial["fullinertia"])
    return None


def tensor_in_frame(diag, quat) -> tuple[float, float, float, float, float, float]:
    """R diag(d) R^T for the rotation of ``quat``: a diagonal tensor stated in a rotated frame, as
    (Ixx, Iyy, Izz, Ixy, Ixz, Iyz) in the frame the quaternion is given in."""
    r = quat_to_mat(quat)
    t = [[sum(r[i][k] * diag[k] * r[j][k] for k in range(3)) for j in range(3)] for i in range(3)]
    return (t[0][0], t[1][1], t[2][2], t[0][1], t[0][2], t[1][2])


def body_tensor(body: MjBody) -> tuple[float, float, float, float, float, float] | None:
    """An explicit ``<inertial>``'s tensor in the body frame, (Ixx, Iyy, Izz, Ixy, Ixz, Iyz):
    ``diaginertia`` turned by the inertial's orientation, or ``fullinertia`` as written (MuJoCo
    refuses an orientation with it). None when the inertial states neither."""
    if body.inertial is None:
        return None
    if body.inertial["diaginertia"] is not None and len(body.inertial["diaginertia"]) == 3:
        return tensor_in_frame(body.inertial["diaginertia"], body.inertial.get("quat") or (1.0, 0.0, 0.0, 0.0))
    if body.inertial["fullinertia"] is not None and len(body.inertial["fullinertia"]) == 6:
        return tuple(float(v) for v in body.inertial["fullinertia"])
    return None


def qpos_layout(doc: MjcfDoc) -> list[tuple[str, int, int]]:
    """(joint name, qpos address, width) in MuJoCo's order; unnamed joints read ``joint_<i>``."""
    out = []
    address = 0
    index = 0
    for body in doc.bodies[1:]:
        for joint in body.joints:
            width = {"free": 7, "ball": 4}.get(joint.type, 1)
            out.append((joint.name or f"joint_{index}", address, width))
            address += width
            index += 1
    return out
