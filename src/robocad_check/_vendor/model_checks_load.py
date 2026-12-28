"""com_far: a link whose centre of mass sits far outside the link, and the gravity load it puts on the
joints above it at the zero pose.

Found 17 Dec 2026 on a URDF in the style of a published 7-axis arm: a link COM written ``-000009`` and
``000002`` (metres) where ``-0.000009`` and ``0.000002`` were meant. The file parses, every inertia row
can pass, and ``com_outside`` only runs when the mesh files are present, so a check on every push
without meshes said nothing. At the zero pose the joint above that link needs about 94 N m against a
30 N m limit. A policy trained on that robot learns a body that does not exist.

The row needs no mesh files. It reads the URDF text only:

* A link's extent is the box around its own origin, the origins of the joints it carries, and the
  sphere around each ``box`` / ``cylinder`` / ``sphere`` geometry of its visuals and collisions. Mesh
  geometry is not read, so the margin is wide: a COM is far when it lies more than
  ``max(1.0 m, 2 x the extent's diagonal)`` outside that box.
* A link whose visuals and collisions are all boxes, cylinders and spheres has a known size (28 Dec 2026):
  its extent is the box around those shapes as placed, and far is more than ``max(0.3 m, half its diagonal)``.
  Before, a root COM 2 m off a 0.6 m box base passed. On 1,891 public URDFs (1,942 such links) the tighter
  margin reports 3 links in 2 files, each with a COM 0.75 to 1 m off a part 0.7 m across or less.
* The zero pose: every moving joint at 0, moved into its limits when 0 is outside them; a mimic joint
  follows its source. The base is fixed upright, gravity 9.81 m/s^2 along -z of the root link.
* The load on a joint is the gravity torque about its axis (force along it, for a prismatic joint) of
  every link beyond it, at the zero pose. Joints with no effort limit above 0, and mimic joints, are
  not judged.

Status: ``fail`` when a far COM lies beyond a joint whose load at the zero pose is above its effort
limit (``--fail-on fail``, the default, fails CI on it); ``warn`` when a COM is far and no joint above
it is overloaded; ``pass`` when no COM is far; ``skipped`` on an MJCF (not built yet), on a file that
does not parse, and when no link has a mass. The site (RoboCAD-web src/checks/load.ts) gives the same
row, word for word.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

from defusedxml import ElementTree as ET

LOAD_ID = "com_far"
G = 9.81  # m/s^2
FAR_FLOOR_M = 1.0
FAR_DIAGONALS = 2.0
SHAPE_FLOOR_M = 0.3  # a link made only of box / cylinder / sphere shapes: its size is known
SHAPE_DIAGONALS = 0.5
NUMBER = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")  # the site's strictNumber
MOVING = ("revolute", "continuous", "prismatic")

THRESHOLD = {
    "rule": "COM more than max(1.0 m, 2 x the link's extent diagonal) outside the box around the link origin, "
    "its child joint origins and its box / cylinder / sphere geometry, or more than max(0.3 m, half the diagonal) "
    "when the link has only such geometry; fail when a joint above it needs more than its effort limit to hold the robot at the zero pose",
    "pose": "every moving joint at 0 (moved into its limits), mimic joints follow their source, base fixed upright",
    "gravity_m_s2": G,
}

NOT_URDF = "This row reads URDF files (and expanded xacro); an MJCF is not checked here yet."
NOT_PARSED = "The file did not parse, so the centre of mass placement and gravity load were not checked."
NO_MASS = "No link states a positive mass, so the centre of mass placement was not checked."
ALL_NEAR = "Every link's centre of mass lies within its link's extent (joint origins and primitive geometry), allowing 1 m or twice the extent, or 0.3 m or half the extent for a link made only of boxes, cylinders and spheres."
FAR_WARN = (
    "{n} link(s) put the centre of mass far outside the link: {first} is {out} m outside it. No joint above it "
    "is held above its effort limit at the zero pose, but check the <inertial> origin: a COM written as "
    "-000009 where -0.000009 was meant puts it metres away."
)
FAR_FAIL = (
    "{n} link(s) put the centre of mass far outside the link: {first} is {out} m outside it. At the zero pose, "
    "gravity on it needs {need} {unit} at {joint} against an effort limit of {effort} {unit}. A policy trained "
    "on this file learns a body that does not exist. Check the <inertial> origin: a COM written as -000009 "
    "where -0.000009 was meant puts it metres away."
)


def fixed(value: float, digits: int) -> str:
    """``value`` rounded half up to ``digits`` decimals, written with exactly that many (the site's
    ``fixed``): the same text in Python and JavaScript."""
    scale = 10 ** digits
    rounded = math.floor(value * scale + 0.5) / scale
    text = f"{rounded:.{digits}f}"
    return "0" + text[2:] if text.startswith("-0") and float(text) == 0.0 else text


def _num(text: str | None) -> float | None:
    if text is None:
        return None
    value = text.strip()
    return float(value) if NUMBER.match(value) else None


def _vec(text: str | None, default: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> tuple[float, float, float] | None:
    if text is None:
        return default
    parts = text.split()
    if len(parts) != 3:
        return None
    values = [_num(p) for p in parts]
    if any(v is None for v in values):
        return None
    return (values[0], values[1], values[2])


def _origin(element) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
    origin = element.find("origin") if element is not None else None
    if origin is None:
        return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    xyz, rpy = _vec(origin.get("xyz")), _vec(origin.get("rpy"))
    if xyz is None or rpy is None:
        return None
    return xyz, rpy


def _rpy(rpy) -> list[list[float]]:
    """URDF rotation: R = Rz(yaw) Ry(pitch) Rx(roll)."""
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]


def _axis_angle(axis, angle: float) -> list[list[float]]:
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    t = 1.0 - c
    return [
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ]


def _mul(a, b) -> list[list[float]]:
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def _apply(m, v) -> tuple[float, float, float]:
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def _add(a, b) -> tuple[float, float, float]:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _sub(a, b) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _norm(v) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _geometry_radius(geometry) -> float | None:
    if geometry is None:
        return None
    box, cylinder, sphere = geometry.find("box"), geometry.find("cylinder"), geometry.find("sphere")
    if box is not None:
        size = _vec(box.get("size"))
        return None if size is None else 0.5 * _norm(size)
    if cylinder is not None:
        radius, length = _num(cylinder.get("radius")), _num(cylinder.get("length"))
        if radius is None or length is None:
            return None
        return math.sqrt(radius * radius + 0.25 * length * length)
    if sphere is not None:
        return _num(sphere.get("radius"))
    return None


def _geometry_half(geometry) -> tuple[float, float, float] | None:
    """Half the size of a box, cylinder or sphere along its own axes."""
    if geometry is None:
        return None
    box, cylinder, sphere = geometry.find("box"), geometry.find("cylinder"), geometry.find("sphere")
    if box is not None:
        size = _vec(box.get("size"))
        return None if size is None else (0.5 * abs(size[0]), 0.5 * abs(size[1]), 0.5 * abs(size[2]))
    if cylinder is not None:
        radius, length = _num(cylinder.get("radius")), _num(cylinder.get("length"))
        return None if radius is None or length is None else (abs(radius), abs(radius), 0.5 * abs(length))
    if sphere is not None:
        radius = _num(sphere.get("radius"))
        return None if radius is None else (abs(radius), abs(radius), abs(radius))
    return None


def _row(status: str, measured: dict, explanation: str) -> dict:
    return {"id": LOAD_ID, "status": status, "measured": measured, "threshold": THRESHOLD, "explanation": explanation}


def _empty() -> dict:
    return {"far": [], "overloaded": []}


def com_far_text(text: str) -> dict:
    """The com_far row for URDF ``text``."""
    try:
        root = ET.fromstring(text)
    except Exception:
        return _row("skipped", _empty(), NOT_PARSED)
    if root.tag != "robot":
        return _row("skipped", _empty(), NOT_URDF if root.tag == "mujoco" else NOT_PARSED)

    links: dict[str, dict] = {}
    for link in root.findall("link"):
        name = link.get("name")
        if not name or name in links:
            continue
        entry = {"mass": 0.0, "com": None, "points": [(0.0, 0.0, 0.0)], "joints": [(0.0, 0.0, 0.0)], "shapes": []}
        inertial = link.find("inertial")
        if inertial is not None:
            mass_el = inertial.find("mass")
            mass = _num(mass_el.get("value")) if mass_el is not None else None
            placed = _origin(inertial)
            if mass is not None and mass > 0.0 and placed is not None:
                entry["mass"], entry["com"] = mass, placed[0]
        for part in [*link.findall("visual"), *link.findall("collision")]:
            half, at = _geometry_half(part.find("geometry")), _origin(part)
            if half is None or at is None:
                entry["shapes"] = None  # a mesh, or a shape that does not read: the size is not known
            elif entry["shapes"] is not None:
                turn = _rpy(at[1])
                reach = tuple(abs(turn[i][0]) * half[0] + abs(turn[i][1]) * half[1] + abs(turn[i][2]) * half[2] for i in range(3))
                entry["shapes"] += [_sub(at[0], reach), _add(at[0], reach)]
            radius = _geometry_radius(part.find("geometry"))
            placed = _origin(part)
            if radius is None or placed is None or radius < 0.0:
                continue
            centre = placed[0]
            entry["points"].append(_sub(centre, (radius, radius, radius)))
            entry["points"].append(_add(centre, (radius, radius, radius)))
        links[name] = entry

    joints: list[dict] = []
    for joint in root.findall("joint"):
        parent, child = joint.find("parent"), joint.find("child")
        if parent is None or child is None:
            continue
        p_name, c_name = parent.get("link"), child.get("link")
        if p_name not in links or c_name not in links:
            continue
        placed = _origin(joint)
        if placed is None:
            continue
        axis_el = joint.find("axis")
        axis = _vec(axis_el.get("xyz") if axis_el is not None else None, (1.0, 0.0, 0.0))
        if axis is None:
            axis = (1.0, 0.0, 0.0)
        length = _norm(axis)
        axis = (axis[0] / length, axis[1] / length, axis[2] / length) if length > 0.0 else (1.0, 0.0, 0.0)
        limit = joint.find("limit")
        lower = _num(limit.get("lower")) if limit is not None else None
        upper = _num(limit.get("upper")) if limit is not None else None
        effort = _num(limit.get("effort")) if limit is not None else None
        mimic = joint.find("mimic")
        joints.append({
            "name": joint.get("name") or f"{p_name}->{c_name}",
            "type": joint.get("type") or "fixed",
            "parent": p_name,
            "child": c_name,
            "xyz": placed[0],
            "rpy": placed[1],
            "axis": axis,
            "lower": lower,
            "upper": upper,
            "effort": effort,
            "mimic": None if mimic is None else {
                "joint": mimic.get("joint"),
                "multiplier": _num(mimic.get("multiplier")) if mimic.get("multiplier") is not None else 1.0,
                "offset": _num(mimic.get("offset")) if mimic.get("offset") is not None else 0.0,
            },
        })
        links[p_name]["points"].append(placed[0])
        links[p_name]["joints"].append(placed[0])

    if not any(entry["com"] is not None for entry in links.values()):
        return _row("skipped", _empty(), NO_MASS)

    # Far COMs, each judged in its own link frame.
    far: list[dict] = []
    for name, entry in links.items():
        if entry["com"] is None:
            continue
        known = bool(entry["shapes"])  # every visual and collision is a box, cylinder or sphere
        points = [*entry["joints"], *entry["shapes"]] if known else entry["points"]
        low = tuple(min(p[i] for p in points) for i in range(3))
        high = tuple(max(p[i] for p in points) for i in range(3))
        diagonal = _norm(_sub(high, low))
        com = entry["com"]
        excess = tuple(low[i] - com[i] if com[i] < low[i] else com[i] - high[i] if com[i] > high[i] else 0.0 for i in range(3))
        outside = _norm(excess)
        limit = max(SHAPE_FLOOR_M, SHAPE_DIAGONALS * diagonal) if known else max(FAR_FLOOR_M, FAR_DIAGONALS * diagonal)
        if outside > limit:
            far.append({"link": name, "com_m": list(com), "outside_m": outside, "extent_diagonal_m": diagonal, "limit_m": limit})
    if not far:
        return _row("pass", _empty(), ALL_NEAR)

    # Zero pose: each moving joint at 0 moved into its limits; mimic joints follow their source.
    def clamp(joint, value: float) -> float:
        if joint["type"] in ("revolute", "prismatic") and joint["lower"] is not None and joint["upper"] is not None and joint["lower"] <= joint["upper"]:
            return min(max(value, joint["lower"]), joint["upper"])
        return value

    angle: dict[str, float] = {}
    for joint in joints:
        if joint["type"] in MOVING and joint["mimic"] is None:
            angle[joint["name"]] = clamp(joint, 0.0)
    for joint in joints:
        if joint["type"] in MOVING and joint["mimic"] is not None:
            mimic = joint["mimic"]
            source = angle.get(mimic["joint"] or "", 0.0)
            multiplier = mimic["multiplier"] if mimic["multiplier"] is not None else 1.0
            offset = mimic["offset"] if mimic["offset"] is not None else 0.0
            angle[joint["name"]] = clamp(joint, multiplier * source + offset)

    by_parent: dict[str, list[dict]] = {}
    has_parent: set[str] = set()
    for joint in joints:
        if joint["child"] in has_parent:
            continue  # a second parent: the tree row reports it; the first joint wins here
        has_parent.add(joint["child"])
        by_parent.setdefault(joint["parent"], []).append(joint)

    identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    pose: dict[str, tuple] = {}  # link -> (position, rotation) in the root frame
    placed_joint: dict[str, dict] = {}  # joint -> {"at", "axis", "subtree"}
    order: list[str] = []
    stack = [name for name in links if name not in has_parent]
    for name in stack:
        pose[name] = ((0.0, 0.0, 0.0), identity)
    while stack:
        name = stack.pop(0)
        order.append(name)
        position, rotation = pose[name]
        for joint in by_parent.get(name, []):
            child = joint["child"]
            if child in pose:
                continue  # a loop: the tree row reports it
            at = _add(position, _apply(rotation, joint["xyz"]))
            frame = _mul(rotation, _rpy(joint["rpy"]))
            axis_world = _apply(frame, joint["axis"])
            q = angle.get(joint["name"], 0.0)
            if joint["type"] in ("revolute", "continuous"):
                frame = _mul(frame, _axis_angle(joint["axis"], q))
            elif joint["type"] == "prismatic":
                at = _add(at, (axis_world[0] * q, axis_world[1] * q, axis_world[2] * q))
            pose[child] = (at, frame)
            placed_joint[joint["name"]] = {"joint": joint, "at": at, "axis": axis_world}
            stack.append(child)

    children: dict[str, list[str]] = {}
    for joint in joints:
        children.setdefault(joint["parent"], []).append(joint["child"])

    def subtree(start: str) -> list[str]:
        seen, todo = [], [start]
        while todo:
            name = todo.pop(0)
            if name in seen:
                continue
            seen.append(name)
            todo.extend(children.get(name, []))
        return seen

    far_names = {item["link"] for item in far}
    overloaded: list[dict] = []
    for joint in joints:
        if joint["name"] not in placed_joint or joint["type"] not in MOVING or joint["mimic"] is not None:
            continue
        effort = joint["effort"]
        if effort is None or effort <= 0.0:
            continue
        beyond = [name for name in subtree(joint["child"]) if name in pose]
        far_beyond = [name for name in beyond if name in far_names]
        if not far_beyond:
            continue
        where = placed_joint[joint["name"]]
        axis = where["axis"]
        if joint["type"] == "prismatic":
            total = sum(links[name]["mass"] for name in beyond if links[name]["com"] is not None)
            need = abs(axis[2] * -G * total)
            unit = "N"
        else:
            moment = (0.0, 0.0, 0.0)
            for name in beyond:
                entry = links[name]
                if entry["com"] is None:
                    continue
                position, rotation = pose[name]
                arm = _sub(_add(position, _apply(rotation, entry["com"])), where["at"])
                force = (0.0, 0.0, -G * entry["mass"])
                moment = _add(moment, (
                    arm[1] * force[2] - arm[2] * force[1],
                    arm[2] * force[0] - arm[0] * force[2],
                    arm[0] * force[1] - arm[1] * force[0],
                ))
            need = abs(moment[0] * axis[0] + moment[1] * axis[1] + moment[2] * axis[2])
            unit = "N m"
        if need > effort:
            overloaded.append({"joint": joint["name"], "need": need, "effort": effort, "unit": unit, "far_links": far_beyond})

    far.sort(key=lambda item: -item["outside_m"])
    measured = {"far": far, "overloaded": overloaded}
    first = far[0]
    if overloaded:
        worst = max(overloaded, key=lambda item: item["need"] / item["effort"])
        return _row("fail", measured, FAR_FAIL.format(
            n=len(far), first=first["link"], out=fixed(first["outside_m"], 2), need=fixed(worst["need"], 1),
            unit=worst["unit"], joint=worst["joint"], effort=fixed(worst["effort"], 1),
        ))
    return _row("warn", measured, FAR_WARN.format(n=len(far), first=first["link"], out=fixed(first["outside_m"], 2)))


def check_com_far(path: str | Path) -> dict:
    """The com_far row for the URDF at ``path`` (an MJCF is skipped)."""
    try:
        text = Path(path).read_bytes().decode("utf-8-sig", errors="replace")  # as the site's TextDecoder reads it
    except Exception:
        return _row("skipped", _empty(), NOT_PARSED)
    return com_far_text(text)
