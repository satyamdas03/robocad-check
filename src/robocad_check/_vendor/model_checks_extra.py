"""Extra model checks from the 3 Dec 2026 evidence report.

Each rule answers a dated public defect:

* ``inertia_too_large``  - IsaacSim #961 (29 Nov 2026): a 5 g caster carrying a placeholder inertia
  of 0.001 kg m^2. No body that fits inside its bounding box can have a moment of inertia above
  ``mass x diagonal^2``, so a tensor above that bound is physically impossible, not merely odd.
* ``inertia_repeated``   - copied default tensors on links of very different size.
* ``inertial_missing``   - moving links with no ``<inertial>``, which PhysX silently gives a mass of its own.
* ``rest_outside_limits`` - IsaacSim #962 (29 Nov 2026): a joint whose start value lies outside its
  own limits, so the simulation starts in violation.
* ``mass_ratio``         - very light links joined to very heavy ones, a common cause of solver
  blow-ups.

Why a separate module: ``model_checks.py`` is frozen by hash for audit-1 (35 of 92, prereg
``PREREG_AUDIT.1.md``). Editing it would stop that audit from reproducing. These rows use the same
five-key contract (``id``, ``status``, ``measured``, ``threshold``, ``explanation``) and the website
port in ``RoboCAD-web/src/checks/extra.ts`` is diffed against ``checks_extra``.

A check that examined nothing returns ``skipped``, never ``pass``.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from defusedxml import ElementTree as ET

from robocad_check._vendor.model_checks import CheckResult, RobotModel, _result, load_mjcf, load_urdf

ORDER = ("inertia_too_large", "inertia_repeated", "inertial_missing", "rest_outside_limits", "mass_ratio")

BOUND_FACTOR = 1.1  # slack on mass x diagonal^2 for mesh-vs-mass mismatch
REPEAT_REL_TOL = 1e-9
REPEAT_MIN_GROUP = 3
REPEAT_SIZE_SPREAD = 2.0
LIMIT_TOL = 1e-9
MASS_RATIO_MAX = 100.0
COM_BOX_SLACK = 0.10  # fraction of the diagonal, as com_outside uses
AXIS_FACTOR = 3.0  # per-axis bound about the CoM (0.1.28): fail from 3x; a simplified visual mesh can make the box small, and at 2x
# 2,500 public files gave borderline hits (2.0 to 2.6x) on sensor frames, grip inserts and hands
AXES = ("x", "y", "z")


# ------------------------------------------------------------------------------------------------
# Inputs the checks need that the Tier-1 reader does not keep

def _local_half_extents(geometry) -> tuple[float, float, float] | None:
    """Half extents of a URDF primitive in its own frame, centred on its origin."""
    box = geometry.find("box")
    if box is not None and box.get("size"):
        x, y, z = (float(v) for v in box.get("size").split())
        return (abs(x) / 2.0, abs(y) / 2.0, abs(z) / 2.0)
    sphere = geometry.find("sphere")
    if sphere is not None and sphere.get("radius"):
        r = float(sphere.get("radius"))
        return (r, r, r) if r > 0.0 else None
    cylinder = geometry.find("cylinder")
    if cylinder is not None and cylinder.get("radius") and cylinder.get("length"):
        r = float(cylinder.get("radius"))
        length = float(cylinder.get("length"))
        return (abs(r), abs(r), abs(length) / 2.0)
    return None


def _origin(element) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    origin = element.find("origin")
    def vec(text):
        try:
            values = tuple(float(v) for v in (text or "").replace(",", " ").split())
        except ValueError:
            return (0.0, 0.0, 0.0)
        return values if len(values) == 3 else (0.0, 0.0, 0.0)
    if origin is None:
        return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    return vec(origin.get("xyz")), vec(origin.get("rpy"))


def _rotation(rpy) -> list[list[float]]:
    """URDF fixed-axis roll-pitch-yaw: R = Rz(yaw) Ry(pitch) Rx(roll)."""
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]


def place_box(low, high, xyz, rpy) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Axis-aligned box, in the link frame, around a local box [low, high] placed by ``xyz`` / ``rpy``."""
    rot = _rotation(rpy)
    centre = [(low[i] + high[i]) / 2.0 for i in range(3)]
    half = [(high[i] - low[i]) / 2.0 for i in range(3)]
    out_low, out_high = [], []
    for i in range(3):
        c = xyz[i] + sum(rot[i][j] * centre[j] for j in range(3))
        h = sum(abs(rot[i][j]) * half[j] for j in range(3))
        out_low.append(c - h)
        out_high.append(c + h)
    return tuple(out_low), tuple(out_high)


def _union(a, b):
    if a is None:
        return b
    return (tuple(min(a[0][i], b[0][i]) for i in range(3)), tuple(max(a[1][i], b[1][i]) for i in range(3)))


def _diagonal(box) -> float:
    return math.sqrt(sum((box[1][i] - box[0][i]) ** 2 for i in range(3)))


def shape_boxes(path: str | Path) -> dict[str, tuple[tuple[float, ...], tuple[float, ...]]]:
    """Per link, the axis-aligned box (link frame) around all its URDF box / sphere / cylinder
    shapes, visual and collision, each placed by its own ``<origin>``. Meshes are not read here.
    Non-URDF or unreadable files give ``{}``."""
    try:
        root = ET.parse(str(path)).getroot()
    except Exception:
        return {}
    if root.tag != "robot":
        return {}
    out: dict[str, tuple] = {}
    for link in root.findall("link"):
        name = link.get("name") or ""
        box = None
        for tag in ("visual", "collision"):
            for element in link.findall(tag):
                geometry = element.find("geometry")
                if geometry is None:
                    continue
                try:
                    half = _local_half_extents(geometry)
                except ValueError:
                    half = None
                if half is None or not all(math.isfinite(h) for h in half) or max(half) <= 0.0:
                    continue
                xyz, rpy = _origin(element)
                box = _union(box, place_box(tuple(-h for h in half), half, xyz, rpy))
        if box is not None:
            out[name] = box
    return out


def primitive_diagonals(path: str | Path) -> dict[str, float]:
    """Per link, the diagonal of the box around all its primitive shapes (see ``shape_boxes``)."""
    return {name: _diagonal(box) for name, box in shape_boxes(path).items()}


def start_values(path: str | Path) -> dict[str, float]:
    """Joint start values: 0 for every URDF joint (URDF has no initial pose); MuJoCo's ``qpos0``
    for MJCF hinge and slide joints. Unreadable files give ``{}``."""
    suffix = Path(path).suffix.lower()
    if suffix in (".xml", ".mjcf"):
        try:
            import mujoco

            mj = mujoco.MjModel.from_xml_path(str(path))
        except Exception:
            return {}
        out: dict[str, float] = {}
        for index in range(mj.njnt):
            if int(mj.jnt_type[index]) not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                continue
            name = mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_JOINT, index) or f"joint_{index}"
            out[name] = float(mj.qpos0[int(mj.jnt_qposadr[index])])
        return out
    model = load_urdf(path)
    return {joint.name: 0.0 for joint in model.joints}


def _scale(text: str | None) -> tuple[float, float, float]:
    try:
        values = [float(v) for v in (text or "").replace(",", " ").split()]
    except ValueError:
        return (1.0, 1.0, 1.0)
    if len(values) == 1:
        return (values[0], values[0], values[0])
    return tuple(values) if len(values) == 3 else (1.0, 1.0, 1.0)


def mesh_bounds(path: str | Path, package_root: str | Path) -> tuple[dict[str, float], dict[str, tuple]]:
    """Per link: (diagonal, (low, high, diagonal)) of the box, in the link frame, around all its
    visual meshes, each with the URDF ``scale`` applied and placed by its ``<origin>``.
    ``package://pkg/rest`` and relative paths resolve under ``package_root`` (``rest`` is tried
    under the root and under ``root/pkg``, then with its leading folders dropped, longest first). A mesh that cannot be found or read is left out."""
    import numpy as np
    import trimesh

    try:
        tree = ET.parse(str(path)).getroot()
    except Exception:
        return {}, {}
    root = Path(package_root)
    diagonals: dict[str, float] = {}
    boxes: dict[str, tuple] = {}
    for link in tree.findall("link"):
        name = link.get("name") or ""
        box = None
        for visual in link.findall("visual"):
            mesh_el = visual.find("geometry/mesh")
            if mesh_el is None or not mesh_el.get("filename"):
                continue
            filename = mesh_el.get("filename")
            if filename.startswith("package://"):
                package, _, rest = filename[len("package://"):].partition("/")
                candidates = [root / rest, root / package / rest, root.parent / package / rest]
                # the same fallback as meshes.candidates: leading folders dropped, longest suffix first
                folders = [part for part in rest.replace("\\", "/").split("/") if part not in ("", ".")]
                if ".." not in folders:
                    candidates += [root.joinpath(*folders[drop:]) for drop in range(1, len(folders))]
            else:
                candidates = [Path(path).parent / filename, root / filename]
            found = next((c for c in candidates if c.is_file()), None)
            if found is None:
                continue
            try:
                mesh = trimesh.load(str(found), force="mesh")
                low, high = (np.asarray(mesh.bounds, dtype=float) * np.asarray(_scale(mesh_el.get("scale")), dtype=float))
            except Exception:
                continue
            local_low = tuple(float(v) for v in np.minimum(low, high))
            local_high = tuple(float(v) for v in np.maximum(low, high))
            xyz, rpy = _origin(visual)
            box = _union(box, place_box(local_low, local_high, xyz, rpy))
        if box is not None:
            diagonal = _diagonal(box)
            diagonals[name] = diagonal
            boxes[name] = (box[0], box[1], diagonal)
    return diagonals, boxes


# ------------------------------------------------------------------------------------------------
# The checks

def _moving_children(model: RobotModel) -> list[str]:
    seen: list[str] = []
    for joint in model.joints:
        if joint.kind != "fixed" and joint.child in model.links and joint.child not in seen:
            seen.append(joint.child)
    return seen


def _axis_bound(link, low, high) -> list[float] | None:
    """Per axis, the most inertia any body inside the box [low, high] with its CoM at ``c`` can have
    about that CoM: Ixx <= m ((hi_y - c_y)(c_y - lo_y) + (hi_z - c_z)(c_z - lo_z)), the same per axis
    (the variance of a mass spread on [lo, hi] with mean c is at most (hi - c)(c - lo)). None when
    the CoM is outside the box."""
    com = tuple(link.com_m) if len(link.com_m) == 3 else (0.0, 0.0, 0.0)
    if any(com[i] < low[i] or com[i] > high[i] for i in range(3)):
        return None
    spread = [(high[i] - com[i]) * (com[i] - low[i]) for i in range(3)]
    m = link.mass_kg
    return [m * (spread[1] + spread[2]), m * (spread[0] + spread[2]), m * (spread[0] + spread[1])]


def _frame_explains(link, bound: list[float]) -> bool:
    """The tensor fits the bound on every axis once the parallel-axis term for the stated CoM is
    removed: it was likely written about the link origin, which ``inertia_frame`` reports."""
    m = link.mass_kg
    dx, dy, dz = tuple(link.com_m) if len(link.com_m) == 3 else (0.0, 0.0, 0.0)
    ixx, iyy, izz = link.inertia_diag
    corrected = [ixx - m * (dy * dy + dz * dz), iyy - m * (dx * dx + dz * dz), izz - m * (dx * dx + dy * dy)]
    return all(0.0 < corrected[i] <= bound[i] for i in range(3))


def _arm_base(model: RobotModel) -> str | None:
    """The root link when it carries exactly one moving joint, on itself or on links welded to it: the
    base of a single arm, normally bolted down, where its inertia does nothing (SO-100: 1 kg and 0.01
    on every axis, 24 Dec 2026). A legged or wheeled body carries several."""
    children = {joint.child for joint in model.joints}
    roots = [name for name in model.links if name not in children]
    if len(roots) != 1:
        return None
    group, grew = {roots[0]}, True
    while grew:
        welded = {joint.child for joint in model.joints if joint.kind == "fixed" and joint.parent in group} - group
        group |= welded
        grew = bool(welded)
    carried = [joint for joint in model.joints if joint.kind != "fixed" and joint.parent in group]
    return roots[0] if len(carried) == 1 else None


def check_inertia_too_large(
    model: RobotModel,
    diagonals: dict[str, float] | None,
    boxes: dict[str, tuple] | None,
    axis_links: set[str] | frozenset[str] | None = None,
) -> CheckResult:
    """``axis_links`` (URDF, 0.1.28): links whose box is trusted and whose inertial is not rotated, so
    the exact per-axis bound about the CoM also applies (LAAS Bolt body, 21 Dec 2026: a tensor copied
    from a larger robot, 4.4x over that bound and under the m x d^2 one)."""
    threshold = {
        "rule": "largest diagonal inertia term <= 1.1 x mass x (bounding-box diagonal)^2; on URDF links that are the root or moved by a non-fixed joint, "
                f"with an unrotated inertial and a measured size, each diagonal term < {AXIS_FACTOR:g} x the per-axis bound about the CoM, unless the tensor fits once taken about the CoM (inertia_frame); that bound only warns on the base of a single arm",
        "source": "physical bounds: no body inside its box exceeds m x d^2, nor m x (hi - c)(c - lo) summed over the two other axes",
    }
    diagonals = diagonals or {}
    boxes = boxes or {}
    axis_links = axis_links or frozenset()
    if axis_links:  # only links that move on their own: the root, or the child of a joint that is not fixed
        children = {joint.child for joint in model.joints}
        moving = {joint.child for joint in model.joints if joint.kind != "fixed"}
        axis_links = frozenset(name for name in axis_links if name in moving or name not in children)
    arm_base = _arm_base(model) if axis_links else None
    examined = 0
    too_large: list[dict] = []
    skipped_com: list[str] = []
    for name, link in model.links.items():
        diagonal = diagonals.get(name)
        if not link.has_inertial or link.mass_kg <= 0.0 or diagonal is None or diagonal <= 0.0:
            continue
        if name in boxes:
            low, high, box_diagonal = boxes[name]
            slack = COM_BOX_SLACK * box_diagonal
            if any(c < lo - slack or c > hi + slack for c, lo, hi in zip(link.com_m, low, high)):
                skipped_com.append(name)
                continue
        examined += 1
        bound = link.mass_kg * diagonal * diagonal
        largest = max(link.inertia_diag)
        ratio = largest / bound
        if ratio > BOUND_FACTOR:
            too_large.append({"link": name, "largest_kg_m2": largest, "bound_kg_m2": bound, "ratio": ratio})
            continue
        if name not in axis_links or name not in boxes:
            continue
        axis = _axis_bound(link, boxes[name][0], boxes[name][1])
        if axis is None or _frame_explains(link, axis):
            continue
        ratios = [link.inertia_diag[i] / axis[i] if axis[i] > 0.0 else 0.0 for i in range(3)]
        worst = max(range(3), key=lambda i: ratios[i])
        if ratios[worst] >= AXIS_FACTOR:
            too_large.append({"link": name, "largest_kg_m2": link.inertia_diag[worst], "bound_kg_m2": axis[worst],
                              "ratio": ratios[worst], "axis": AXES[worst], "bound": "per_axis",
                              **({"arm_base": True} if name == arm_base else {})})
    measured = {"examined": examined, "too_large": too_large, "skipped_com_outside": skipped_com}
    if examined == 0:
        return _result("inertia_too_large", "skipped", measured, threshold, "No link had both a positive mass and a known size, so the inertia bound was not checked.")
    if too_large and all(item.get("arm_base") for item in too_large):
        return _result("inertia_too_large", "warn", measured, threshold, f"The base link {too_large[0]['link']} carries more inertia than any body of that size and mass can have, often a placeholder. It does nothing while the base is bolted down; recompute it from the CAD solid if the arm rides on something that moves.")
    if too_large:
        return _result("inertia_too_large", "fail", measured, threshold, f"{len(too_large)} link(s) carry more inertia than any body of that size and mass can have, often a copied placeholder; recompute it from the CAD solid.")
    return _result("inertia_too_large", "pass", measured, threshold, "Every examined link's inertia fits its size and mass.")


def _same(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    return all(abs(x - y) <= REPEAT_REL_TOL * max(abs(x), abs(y), 1e-300) for x, y in zip(a, b))


def check_inertia_repeated(model: RobotModel, diagonals: dict[str, float] | None) -> CheckResult:
    threshold = {"rule": "3+ links with the same mass and tensor whose sizes differ by more than 2x", "source": "copied default values"}
    diagonals = diagonals or {}
    sized = [
        (name, (link.mass_kg, *link.inertia_diag, *link.inertia_offdiag), diagonals[name])
        for name, link in model.links.items()
        if link.has_inertial and link.mass_kg > 0.0 and diagonals.get(name, 0.0) > 0.0
    ]
    groups: list[list[tuple[str, tuple, float]]] = []
    for item in sized:
        for group in groups:
            if _same(group[0][1], item[1]):
                group.append(item)
                break
        else:
            groups.append([item])
    flagged = []
    for group in groups:
        if len(group) < REPEAT_MIN_GROUP:
            continue
        sizes = [diagonal for _, _, diagonal in group]
        spread = max(sizes) / min(sizes)
        if spread > REPEAT_SIZE_SPREAD:
            flagged.append({"links": [name for name, _, _ in group], "size_spread": spread})
    measured = {"examined": len(sized), "groups": flagged}
    if not sized:
        return _result("inertia_repeated", "skipped", measured, threshold, "No link had both a stated tensor and a known size, so repeated tensors were not checked.")
    if flagged:
        return _result("inertia_repeated", "warn", measured, threshold, f"{len(flagged)} group(s) of differently sized links share one copied tensor; give each link its own CAD inertia.")
    return _result("inertia_repeated", "pass", measured, threshold, "No copied tensor across differently sized links.")


def check_inertial_missing(model: RobotModel) -> CheckResult:
    threshold = {"rule": "every link that can move states an <inertial>", "source": "PhysX gives an unstated body a mass of its own"}
    moving = _moving_children(model)
    missing = [name for name in moving if not model.links[name].has_inertial]
    measured = {"examined": len(moving), "missing": missing}
    if not moving:
        return _result("inertial_missing", "skipped", measured, threshold, "No moving links, so missing inertials were not checked.")
    if missing:
        return _result("inertial_missing", "warn", measured, threshold, f"{len(missing)} moving link(s) state no inertial; simulators will invent a mass of their own. Add the CAD mass and inertia.")
    return _result("inertial_missing", "pass", measured, threshold, "Every moving link states an inertial.")


def check_rest_outside_limits(model: RobotModel, starts: dict[str, float] | None) -> CheckResult:
    threshold = {"rule": "start value inside [lower, upper]", "source": "simulators start every joint at its start value (IsaacSim #962)"}
    starts = starts or {}
    examined = 0
    outside: list[dict] = []
    for joint in model.joints:
        if joint.kind not in ("revolute", "prismatic") or joint.lower is None or joint.upper is None or joint.name not in starts:
            continue
        examined += 1
        start = starts[joint.name]
        if start < joint.lower - LIMIT_TOL or start > joint.upper + LIMIT_TOL:
            outside.append({"joint": joint.name, "start": start, "lower": joint.lower, "upper": joint.upper})
    measured = {"examined": examined, "outside": outside}
    if examined == 0:
        return _result("rest_outside_limits", "skipped", measured, threshold, "No limited revolute or prismatic joints, so start values were not checked.")
    if outside:
        return _result("rest_outside_limits", "warn", measured, threshold, f"{len(outside)} joint(s) start outside their own limits; add an initial pose or keyframe inside the limits.")
    return _result("rest_outside_limits", "pass", measured, threshold, "Every limited joint starts inside its limits.")


def check_mass_ratio(model: RobotModel) -> CheckResult:
    threshold = {"rule": "heavier / lighter link across a moving joint <= 100", "source": "solver stability, stated threshold"}
    examined = 0
    pairs: list[dict] = []
    for joint in model.joints:
        if joint.kind == "fixed" or joint.parent not in model.links or joint.child not in model.links:
            continue
        a = model.links[joint.parent].mass_kg
        b = model.links[joint.child].mass_kg
        if a <= 0.0 or b <= 0.0:
            continue
        examined += 1
        ratio = max(a, b) / min(a, b)
        if ratio > MASS_RATIO_MAX:
            pairs.append({"joint": joint.name, "parent": joint.parent, "child": joint.child, "ratio": ratio})
    measured = {"examined": examined, "pairs": pairs}
    if examined == 0:
        return _result("mass_ratio", "skipped", measured, threshold, "No moving joint joins two links with positive mass, so mass ratios were not checked.")
    if pairs:
        return _result("mass_ratio", "warn", measured, threshold, f"{len(pairs)} moving joint(s) join links more than 100x apart in mass, which can make a simulator unstable; check both masses.")
    return _result("mass_ratio", "pass", measured, threshold, "No moving joint joins links more than 100x apart in mass.")


def run_extra(
    model: RobotModel,
    *,
    diagonals: dict[str, float] | None = None,
    boxes: dict[str, tuple] | None = None,
    starts: dict[str, float] | None = None,
    axis_links: set[str] | frozenset[str] | None = None,
) -> list[CheckResult]:
    if model.parse_error:
        return [
            _result(check_id, "skipped", {"examined": 0}, {"rule": "file parses"}, "The file did not parse, so this check did not run.")
            for check_id in ORDER
        ]
    return [
        check_inertia_too_large(model, diagonals, boxes, axis_links),
        check_inertia_repeated(model, diagonals),
        check_inertial_missing(model),
        check_rest_outside_limits(model, starts),
        check_mass_ratio(model),
    ]


def mjcf_body_boxes(path: str | Path) -> dict[str, tuple]:
    """Per MJCF body, the box in the body frame around all its geoms (see ``mjcf_reader.body_boxes``):
    primitives from their sizes, ``fromto`` and pose; meshes from their files (found under the
    compiler's ``meshdir``, beside the model) with the asset ``scale``. A body with a geom that
    cannot be sized is left out, so it is not examined."""
    from robocad_check._vendor import mjcf_reader

    doc = mjcf_reader.read_mjcf(path)
    return mjcf_reader.body_boxes(doc, mjcf_reader.read_mesh_boxes(path, doc))


def size_boxes(
    path: str | Path,
    *,
    mesh_diagonals: dict[str, float] | None = None,
    mesh_boxes: dict[str, tuple] | None = None,
) -> tuple[dict[str, tuple], dict[str, float]]:
    """(boxes, diagonals) per link, as the extra rules size links. The box is around all of a link's
    shapes: for URDF the primitive shapes in the file (placed by their origins) joined with the mesh
    boxes given here; for MJCF every geom of the body (``mjcf_body_boxes``). A link with a mesh
    diagonal but no mesh box takes the larger of that diagonal and its primitive one (no box)."""
    is_mjcf = Path(path).suffix.lower() in (".xml", ".mjcf")
    joined: dict[str, tuple] = dict(mjcf_body_boxes(path)) if is_mjcf else dict(shape_boxes(path))
    for name, (low, high, _diagonal_given) in (mesh_boxes or {}).items():
        joined[name] = _union(joined.get(name), (tuple(low), tuple(high)))
    diagonals = {name: _diagonal(box) for name, box in joined.items()}
    for name, value in (mesh_diagonals or {}).items():
        if name not in (mesh_boxes or {}):
            diagonals[name] = max(value, diagonals.get(name, 0.0))
    return joined, diagonals


def axis_ready_links(path: str | Path, mesh_boxes: dict[str, tuple] | None) -> frozenset[str]:
    """URDF links the per-axis bound may judge: an ``<inertial>`` whose origin has no rotation, and
    every visual mesh measured (a mesh that was not found would leave the box too small)."""
    try:
        tree = ET.parse(str(path)).getroot()
    except Exception:
        return frozenset()
    mesh_boxes = mesh_boxes or {}
    ready = set()
    for link in tree.findall("link"):
        name = link.get("name") or ""
        inertial = link.find("inertial")
        if inertial is None:
            continue
        origin = inertial.find("origin")
        rpy = (origin.get("rpy") if origin is not None else None) or "0 0 0"
        try:
            if any(float(v) != 0.0 for v in rpy.split()):
                continue
        except ValueError:
            continue
        if link.find("visual") is None:
            continue
        if any(v.find("geometry/mesh") is not None for v in link.findall("visual")) and name not in mesh_boxes:
            continue
        ready.add(name)
    return frozenset(ready)


def checks_extra(
    path: str | Path,
    *,
    mesh_diagonals: dict[str, float] | None = None,
    mesh_boxes: dict[str, tuple] | None = None,
) -> list[dict]:
    """The website contract for the extra rows: one path in, plain dicts out.

    Links are sized by ``size_boxes``: URDF from its primitive shapes plus the mesh boxes given
    here, MJCF from every geom of each body (since 4 Dec 2026; before that MJCF was not sized and
    the two size rules skipped)."""
    is_mjcf = Path(path).suffix.lower() in (".xml", ".mjcf")
    model = load_mjcf(path) if is_mjcf else load_urdf(path)
    joined, diagonals = size_boxes(path, mesh_diagonals=mesh_diagonals, mesh_boxes=mesh_boxes)
    boxes = {name: (box[0], box[1], diagonals[name]) for name, box in joined.items()}
    axis = None if is_mjcf else axis_ready_links(path, mesh_boxes)
    results = run_extra(model, diagonals=diagonals, boxes=boxes, starts=start_values(path), axis_links=axis)
    return [
        {"id": r.id, "status": r.status, "measured": r.measured, "threshold": r.threshold, "explanation": r.explanation}
        for r in results
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extra physics checks for a URDF or MJCF.")
    parser.add_argument("model")
    parser.add_argument("--package", help="folder that holds the meshes (package:// root)")
    args = parser.parse_args(argv)
    diagonals = boxes = None
    if args.package and Path(args.model).suffix.lower() == ".urdf":
        diagonals, boxes = mesh_bounds(args.model, args.package)
    rows = checks_extra(args.model, mesh_diagonals=diagonals, mesh_boxes=boxes)
    json.dump(rows, sys.stdout, indent=2)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
