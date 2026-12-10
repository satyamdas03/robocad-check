"""collision_duplicate: a link (URDF) or body (MJCF) that carries the same collision shape twice.

A simulator makes contacts for every collision shape, so a shape written twice in one place doubles
every contact there. The anchor is google-deepmind/mujoco_menagerie#379 (open on 10 Dec 2026): in
``unitree_a1/a1.xml`` FL_hip has its hip cylinder once through ``class="hip_left"`` and once written
out, and the other three hips have it once. On that file the rule flags FL_hip and nothing else; on the
304 scout and robot_descriptions MJCFs that compile it fires on none, and on 1,745 URDFs on two Drake
parser test files (10 Dec 2026).

Same shape means: the same type; the same size for the numbers that type reads (sphere 1, capsule and
cylinder 2, box and ellipsoid 3, plane 2; a mesh compares its asset name and no size); the same
position; the same rotation as compiled (MJCF quaternions up to sign; a shape's own symmetry, such as a
capsule turned end for end, is not used). Numbers are equal within 1e-9. On a URDF the
shape is ``<geometry>``'s box / cylinder / sphere / capsule / mesh (filename and scale) with its
``<origin>`` (missing means zero); a number that is not a plain number leaves that shape out.

MJCF: shapes are a body's ``<geom>`` children, through their default classes, as ``mjcf_reader`` reads
them; a geom collides when ``contype`` or ``conaffinity`` is not 0. ``shapes`` in a duplicate are the
indices of the body's ``<geom>`` elements (all of them, visual ones too), so they can be counted in the
file. Geoms written straight in ``<worldbody>`` are not read. A file with ``<include>``, ``<frame>``,
``<replicate>``, ``<attach>``, ``<composite>`` or ``<flexcomp>`` is not compared (skipped).

The row is ``warn`` when any link or body has a duplicate, ``pass`` when none does, and ``skipped``
when the file does not parse or has no collision shapes. The site (RoboCAD-web
src/checks/collision.ts) gives the same row, word for word.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

from defusedxml import ElementTree as ET

COLLISION_ID = "collision_duplicate"
NUMBER = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")  # the site's strictNumber
TOL = 1e-9
SIZE_DIMS = {"sphere": 1, "capsule": 2, "cylinder": 2, "box": 3, "ellipsoid": 3, "plane": 2, "mesh": 0}
URDF_SHAPES = {"box": ("size",), "cylinder": ("radius", "length"), "sphere": ("radius",), "capsule": ("radius", "length"), "mesh": ("scale",)}
NOT_READ_ELEMENTS = ("include", "frame", "replicate", "attach", "composite", "flexcomp")

ISSUE = "https://github.com/google-deepmind/mujoco_menagerie/issues/379"
DUPLICATED = "{n} {noun} the same collision shape twice: {names}. A simulator makes contacts for each copy, so contacts there are doubled (as in mujoco_menagerie#379)."
NONE_FOUND = "No link or body carries the same collision shape twice."
NO_SHAPES = "The file has no collision shapes to compare."
NOT_PARSED = "The file did not parse, so collision shapes were not compared."
NOT_READ = "The file uses {elements}, which this check does not read, so collision shapes were not compared."
THRESHOLD = {
    "rule": "two collision shapes in one link or body with the same type, size (or mesh) and placement, within 1e-9",
    "source": "mujoco_menagerie#379",
}
NOUNS = {"link": ("link carries", "links carry"), "body": ("body carries", "bodies carry")}


def _row(status: str, measured: dict, explanation: str) -> dict:
    return {"id": COLLISION_ID, "status": status, "measured": measured, "threshold": dict(THRESHOLD), "explanation": explanation}


def _strict_vector(text: str | None, count: int, default: tuple[float, ...] | None) -> tuple[float, ...] | None:
    """``count`` plain numbers, ``default`` when the attribute is missing, None when it is malformed."""
    if text is None:
        return default
    parts = text.split()
    if len(parts) != count or not all(NUMBER.match(part) for part in parts):
        return None
    return tuple(float(part) for part in parts)


def _close(a, b) -> bool:
    return len(a) == len(b) and all(abs(x - y) <= TOL for x, y in zip(a, b))


def _unit(q) -> tuple[float, ...]:
    norm = math.sqrt(sum(v * v for v in q))
    return tuple(v / norm for v in q) if norm > 0 else tuple(q)


def _groups(shapes: list[tuple[int, object]], same) -> list[list[int]]:
    """Indices of shapes equal to an earlier one, grouped with that first shape, in file order."""
    groups: list[list[int]] = []
    firsts: list[object] = []
    for index, shape in shapes:
        for group, first in zip(groups, firsts):
            if same(first, shape):
                group.append(index)
                break
        else:
            groups.append([index])
            firsts.append(shape)
    return [group for group in groups if len(group) > 1]


def _urdf_shape(collision):
    origin = collision.find("origin")
    xyz = _strict_vector(origin.get("xyz") if origin is not None else None, 3, (0.0, 0.0, 0.0))
    rpy = _strict_vector(origin.get("rpy") if origin is not None else None, 3, (0.0, 0.0, 0.0))
    geometry = collision.find("geometry")
    if xyz is None or rpy is None or geometry is None:
        return None
    for child in geometry:
        if not isinstance(child.tag, str) or child.tag not in URDF_SHAPES:
            continue
        numbers: list[float] = []
        for attr in URDF_SHAPES[child.tag]:
            if attr == "scale":
                value = _strict_vector(child.get(attr), 3, (1.0, 1.0, 1.0))
            else:  # required: a missing size, radius or length leaves the shape out
                value = _strict_vector(child.get(attr), 3 if attr == "size" else 1, None)
            if value is None:
                return None
            numbers.extend(value)
        return (child.tag, child.get("filename") if child.tag == "mesh" else None, tuple(numbers), xyz, rpy)
    return None


def _urdf_same(a, b) -> bool:
    return a[0] == b[0] and a[1] == b[1] and _close(a[2], b[2]) and _close(a[3], b[3]) and _close(a[4], b[4])


def _urdf(root) -> tuple[list[dict], int]:
    duplicates: list[dict] = []
    count = 0
    for link in root.findall("link"):
        shapes = []
        for index, collision in enumerate(link.findall("collision")):
            count += 1
            shape = _urdf_shape(collision)
            if shape is not None:
                shapes.append((index, shape))
        for group in _groups(shapes, _urdf_same):
            duplicates.append({"link": link.get("name") or "", "shapes": group})
    return duplicates, count


def _mjcf_shape(geom):
    if geom.type not in SIZE_DIMS:
        return None
    if geom.type == "mesh" and not geom.mesh:
        return None
    return (geom.type, geom.mesh if geom.type == "mesh" else None, tuple(geom.size[: SIZE_DIMS[geom.type]]), tuple(geom.pos), _unit(geom.quat))


def _mjcf_same(a, b) -> bool:
    if a[0] != b[0] or a[1] != b[1] or not _close(a[2], b[2]) or not _close(a[3], b[3]):
        return False
    return _close(a[4], b[4]) or _close(a[4], tuple(-v for v in b[4]))


def _mjcf(text: str) -> tuple[list[dict], int] | None:
    from robocad_check._vendor import mjcf_reader

    doc = mjcf_reader.read_mjcf_text(text)
    if doc.error:
        return None
    duplicates: list[dict] = []
    count = 0
    for body in doc.bodies[1:]:
        shapes = []
        for index, geom in enumerate(body.geoms):
            if geom.contype == 0 and geom.conaffinity == 0:
                continue
            count += 1
            shape = _mjcf_shape(geom)
            if shape is not None:
                shapes.append((index, shape))
        for group in _groups(shapes, _mjcf_same):
            duplicates.append({"link": doc.body_name(body.index), "shapes": group})
    return duplicates, count


def collision_duplicate_text(text: str) -> dict:
    """The collision_duplicate row for a URDF or MJCF given as text."""
    try:
        root = ET.fromstring(text)
    except Exception:
        return _row("skipped", {"duplicates": [], "shapes": 0}, NOT_PARSED)
    if root.tag == "robot":
        duplicates, count = _urdf(root)
        noun = "link"
    elif root.tag == "mujoco":
        used = [f"<{tag}>" for tag in NOT_READ_ELEMENTS if root.find(f".//{tag}") is not None]
        if used:
            return _row("skipped", {"duplicates": [], "shapes": 0}, NOT_READ.format(elements=", ".join(used)))
        read = _mjcf(text)
        if read is None:
            return _row("skipped", {"duplicates": [], "shapes": 0}, NOT_PARSED)
        duplicates, count = read
        noun = "body"
    else:
        return _row("skipped", {"duplicates": [], "shapes": 0}, NOT_PARSED)
    measured = {"duplicates": duplicates, "shapes": count}
    if count == 0:
        return _row("skipped", measured, NO_SHAPES)
    if not duplicates:
        return _row("pass", measured, NONE_FOUND)
    n = len(duplicates)
    words = NOUNS[noun][0 if n == 1 else 1]
    explanation = DUPLICATED.format(n=n, noun=words, names=", ".join(d["link"] for d in duplicates))
    return _row("warn", measured, explanation)


def check_collision_duplicate(path: str | Path) -> dict:
    """The collision_duplicate row for the URDF or MJCF at ``path``."""
    try:
        text = Path(path).read_bytes().decode("utf-8-sig", errors="replace")  # as the site's TextDecoder reads it
    except Exception:
        return _row("skipped", {"duplicates": [], "shapes": 0}, NOT_PARSED)
    return collision_duplicate_text(text)
