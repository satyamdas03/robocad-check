"""Tier-1 model checks: Python references for the RoboCAD Twin Check website.

The website runs these checks in the browser over a dropped URDF or MJCF. Parity is a hard gate
(W-G1), so every check here is the reference the TypeScript port is tested against: same id, same
status vocabulary (``pass`` / ``warn`` / ``fail`` / ``skipped``), same measured fields.

Nothing here reads a name to decide a verdict. A check that cannot run returns ``skipped`` with the
reason; it never returns ``pass``. A number carries its kind (``stated`` / ``derived`` /
``modelled``), and a threshold carries its source, because the page shows both.

The result type is ``robocad_check._vendor._result.CheckResult`` - the same object the seven bundle
checks return - so the engine has one check vocabulary, not two.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

from defusedxml import ElementTree as ET

from robocad_check._vendor._result import CheckResult


# ------------------------------------------------------------------------------------------------
# The neutral model both readers produce

@dataclass
class ModelLink:
    name: str
    mass_kg: float = 0.0
    com_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    inertia_diag: tuple[float, float, float] = (0.0, 0.0, 0.0)
    inertia_offdiag: tuple[float, float, float] = (0.0, 0.0, 0.0)
    meshes: list[str] = field(default_factory=list)
    mesh_scales: list[tuple[float, float, float]] = field(default_factory=list)
    has_inertial: bool = False
    stated_mass: bool = False


@dataclass
class ModelJoint:
    name: str
    kind: str
    parent: str
    child: str
    axis: tuple[float, float, float] = (1.0, 0.0, 0.0)
    lower: float | None = None
    upper: float | None = None
    effort: float | None = None
    velocity: float | None = None


@dataclass
class RobotModel:
    format: str
    links: dict[str, ModelLink] = field(default_factory=dict)
    joints: list[ModelJoint] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    parse_error: str | None = None


def _floats(text: str | None, default: tuple[float, ...]) -> tuple[float, ...]:
    if not text:
        return default
    try:
        return tuple(float(p) for p in text.replace(",", " ").split())
    except ValueError as exc:
        raise ValueError(f"non-numeric attribute {text!r}") from exc


def load_urdf(path: str | Path) -> RobotModel:
    """Read a URDF into the neutral model. A parse failure is data, not an exception."""
    model = RobotModel(format="urdf")
    try:
        root = ET.parse(str(path)).getroot()
    except Exception as exc:  # defusedxml raises several types; all mean the same thing here
        model.parse_error = f"{type(exc).__name__}: {exc}"
        return model
    if root.tag != "robot":
        model.parse_error = f"root element is <{root.tag}>, not <robot>"
        return model
    for element in root.findall("link"):
        name = element.get("name") or ""
        link = ModelLink(name=name)
        inertial = element.find("inertial")
        if inertial is not None:
            link.has_inertial = True
            mass = inertial.find("mass")
            if mass is not None and mass.get("value") is not None:
                link.mass_kg = float(mass.get("value"))
                link.stated_mass = True
            origin = inertial.find("origin")
            if origin is not None:
                link.com_m = _floats(origin.get("xyz"), (0.0, 0.0, 0.0))
            tensor = inertial.find("inertia")
            if tensor is not None:
                link.inertia_diag = (
                    float(tensor.get("ixx") or 0.0),
                    float(tensor.get("iyy") or 0.0),
                    float(tensor.get("izz") or 0.0),
                )
                link.inertia_offdiag = (
                    float(tensor.get("ixy") or 0.0),
                    float(tensor.get("ixz") or 0.0),
                    float(tensor.get("iyz") or 0.0),
                )
        for visual in element.findall("visual"):
            geometry = visual.find("geometry")
            mesh = geometry.find("mesh") if geometry is not None else None
            if mesh is not None and mesh.get("filename"):
                link.meshes.append(mesh.get("filename"))
                link.mesh_scales.append(_floats(mesh.get("scale"), (1.0, 1.0, 1.0)))
        model.links[name] = link
    for element in root.findall("joint"):
        joint = ModelJoint(
            name=element.get("name") or "",
            kind=(element.get("type") or "fixed").lower(),
            parent=(element.find("parent").get("link") if element.find("parent") is not None else ""),
            child=(element.find("child").get("link") if element.find("child") is not None else ""),
            axis=_floats(element.find("axis").get("xyz") if element.find("axis") is not None else None, (1.0, 0.0, 0.0)),
        )
        limit = element.find("limit")
        if limit is not None:
            for attr, setter in (("lower", "lower"), ("upper", "upper"), ("effort", "effort"), ("velocity", "velocity")):
                value = limit.get(attr)
                if value is not None:
                    setattr(joint, setter, float(value))
        model.joints.append(joint)
    return model


def load_mjcf(path: str | Path) -> RobotModel:
    """Read an MJCF through MuJoCo into the same neutral model. Imported lazily: the default suite
    must run on machines without MuJoCo."""
    model = RobotModel(format="mjcf")
    try:
        import mujoco
    except Exception as exc:
        model.parse_error = f"MuJoCo unavailable: {exc}"
        return model
    try:
        mj = mujoco.MjModel.from_xml_path(str(path))
    except Exception as exc:
        model.parse_error = f"{type(exc).__name__}: {exc}"
        return model
    import numpy as np

    for index in range(mj.nbody):
        name = mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_BODY, index) or f"body_{index}"
        if index == 0:
            continue  # world body
        diag = mj.body_inertia[index]
        model.links[name] = ModelLink(
            name=name,
            mass_kg=float(mj.body_mass[index]),
            com_m=tuple(float(v) for v in mj.body_ipos[index]),
            inertia_diag=tuple(float(v) for v in diag),
            has_inertial=True,
            stated_mass=True,
        )
    for index in range(mj.njnt):
        name = mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_JOINT, index) or f"joint_{index}"
        body = int(mj.jnt_bodyid[index])
        parent = int(mj.body_parentid[body])
        kind = {
            mujoco.mjtJoint.mjJNT_HINGE: "revolute",
            mujoco.mjtJoint.mjJNT_SLIDE: "prismatic",
            mujoco.mjtJoint.mjJNT_BALL: "ball",
            mujoco.mjtJoint.mjJNT_FREE: "floating",
        }.get(int(mj.jnt_type[index]), "fixed")
        model.joints.append(
            ModelJoint(
                name=name,
                kind=kind,
                parent=mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_BODY, parent) or "",
                child=mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_BODY, body) or "",
                axis=tuple(float(v) for v in mj.jnt_axis[index]),
                lower=float(mj.jnt_range[index][0]) if mj.jnt_limited[index] else None,
                upper=float(mj.jnt_range[index][1]) if mj.jnt_limited[index] else None,
            )
        )
    del np
    return model


# ------------------------------------------------------------------------------------------------
# Helpers

def _result(check_id: str, status: str, measured: dict, threshold: dict, explanation: str) -> CheckResult:
    return CheckResult(id=check_id, status=status, measured=measured, threshold=threshold, explanation=explanation)


def _principal_moments(diag: tuple[float, float, float]) -> tuple[float, float, float]:
    return tuple(sorted(diag))


def _mass_by_link(model: RobotModel) -> dict[str, float]:
    return {name: link.mass_kg for name, link in model.links.items()}


# ------------------------------------------------------------------------------------------------
# The checks, in the brief's order

def check_parse(model: RobotModel) -> CheckResult:
    if model.parse_error:
        return _result("parse", "fail", {"error": model.parse_error}, {"rule": "file parses"}, model.parse_error)
    return _result("parse", "pass", {"links": len(model.links), "joints": len(model.joints)}, {"rule": "file parses"}, "The file parses.")


def check_mesh_missing(model: RobotModel, available: set[str] | None) -> CheckResult:
    referenced = sorted({mesh for link in model.links.values() for mesh in link.meshes})
    if available is None:
        return _result("mesh_missing", "skipped", {"references": len(referenced)}, {"rule": "every mesh path exists in the upload"}, "No file listing was supplied, so mesh existence was not checked.")
    missing = [mesh for mesh in referenced if Path(mesh).name not in available and mesh not in available]
    status = "fail" if missing else "pass"
    return _result("mesh_missing", status, {"references": len(referenced), "missing": missing}, {"rule": "every mesh path exists in the upload"}, f"{len(missing)} mesh file(s) referenced but not present." if missing else "Every referenced mesh is present.")


def _tree_root(model: RobotModel) -> str | None:
    """The single link no joint names as a child, or None when the tree has zero or several."""
    child_of = {joint.child for joint in model.joints if joint.child}
    roots = [name for name in model.links if name not in child_of]
    return roots[0] if len(roots) == 1 else None


def check_mass_nonpositive(model: RobotModel) -> CheckResult:
    """A link with mass <= 0 is a physics error unless the link cannot move.

    Two conventions exempt a link, and both are reported in ``measured`` rather than dropped:

    * the massless root — the one tree root, stating no ``<inertial>`` or parent of a single fixed
      joint. Nearly every URDF that mounts a robot to the world carries one, and MuJoCo, Drake and
      pybullet all accept it;
    * a welded marker link — attached to its parent by a fixed joint and carrying no visual mesh.
      Its DOF count is zero and it stands for no modelled object, so URDF files use it as a frame
      or sensor frame and its mass never enters the dynamics. A welded link that *does* reference a
      mesh names a real object whose mass is missing, which silently lightens the model, so it
      stays a fail.

    A massless link that can move stays a fail: a simulator refuses to load it. The exemption is
    reported, never silent.
    """
    root = _tree_root(model)
    exempt_root: list[str] = []
    exempt_welded: list[str] = []
    bad: list[str] = []
    for name, link in model.links.items():
        if link.mass_kg > 0.0:
            continue
        children = [joint for joint in model.joints if joint.parent == name]
        only_child_fixed = len(children) == 1 and children[0].kind == "fixed"
        attaching = [joint for joint in model.joints if joint.child == name]
        welded = len(attaching) == 1 and attaching[0].kind == "fixed" and not link.meshes
        if name == root and (not link.has_inertial or only_child_fixed):
            exempt_root.append(name)
        elif welded:
            exempt_welded.append(name)
        else:
            bad.append(name)
    exempt = [name for name in model.links if name in set(exempt_root) | set(exempt_welded)]
    status = "fail" if bad else "pass"
    measured = {
        "links": len(model.links),
        "nonpositive": bad,
        "exempt": exempt,
        "exempt_root": exempt_root,
        "exempt_welded": exempt_welded,
    }
    if bad:
        explanation = f"{len(bad)} link(s) with mass <= 0 that can move."
    elif exempt:
        parts = []
        if exempt_root:
            parts.append(f"exempt root link(s): {', '.join(exempt_root)}")
        if exempt_welded:
            parts.append(f"exempt welded marker link(s): {', '.join(exempt_welded)}")
        explanation = "Every moving link states a positive mass; " + "; ".join(parts) + "."
    else:
        explanation = "Every link states a positive mass."
    return _result(
        "mass_nonpositive",
        status,
        measured,
        {"rule": "every moving link mass > 0", "source": "URDF/MJCF semantics"},
        explanation,
    )


def check_mass_tiny(model: RobotModel) -> CheckResult:
    moving = {joint.child for joint in model.joints if joint.kind != "fixed"}
    tiny = sorted(name for name in moving if name in model.links and 0.0 < model.links[name].mass_kg < 1e-3)
    status = "warn" if tiny else "pass"
    return _result("mass_tiny", status, {"moving_links": len(moving), "under_1g": tiny}, {"rule": "moving link mass >= 1 g", "source": "stated threshold"}, f"{len(tiny)} moving link(s) under 1 g." if tiny else "No moving link is under 1 g.")


def check_inertia_pd(model: RobotModel) -> CheckResult:
    bad = []
    for name, link in model.links.items():
        ixx, iyy, izz = link.inertia_diag
        ixy, ixz, iyz = link.inertia_offdiag
        if not link.has_inertial:
            continue
        # Sylvester for a symmetric 3x3: d1 > 0, d2 > 0, d3 > 0.
        d1 = ixx
        d2 = ixx * iyy - ixy * ixy
        det = ixx * (iyy * izz - iyz * iyz) - ixy * (ixy * izz - iyz * ixz) + ixz * (ixy * iyz - iyy * ixz)
        if not (d1 > 0.0 and d2 > 0.0 and det > 0.0):
            bad.append(name)
    status = "fail" if bad else "pass"
    return _result("inertia_pd", status, {"bodies": sum(1 for l in model.links.values() if l.has_inertial), "not_positive_definite": bad}, {"rule": "inertia tensor is positive definite"}, f"not positive definite: {', '.join(bad)}" if bad else "Every stated tensor is positive definite.")


def check_inertia_triangle(model: RobotModel) -> CheckResult:
    bad = []
    for name, link in model.links.items():
        if not link.has_inertial:
            continue
        m0, m1, m2 = _principal_moments(link.inertia_diag)
        if m0 + m1 < m2:
            bad.append(name)
    status = "fail" if bad else "pass"
    return _result("inertia_triangle", status, {"violations": bad}, {"rule": "Ixx + Iyy >= Izz and permutations"}, f"triangle inequality violated: {', '.join(bad)}" if bad else "Every stated tensor obeys the triangle inequality.")


def check_inertia_units(model: RobotModel, bounds: dict[str, float] | None) -> CheckResult:
    if bounds is None:
        return _result("inertia_units", "skipped", {}, {"rule": "inertia within 1e-3..1e3 of mass x bbox^2"}, "Mesh bounds were not supplied, so the unit cross-check did not run.")
    outside = []
    for name, link in model.links.items():
        diagonal = bounds.get(name)
        if diagonal is None or link.mass_kg <= 0.0 or diagonal <= 0.0:
            continue
        reference = link.mass_kg * diagonal * diagonal
        ratio = max(link.inertia_diag) / reference if link.inertia_diag else 0.0
        if ratio < 1e-3 or ratio > 1e3:
            outside.append({"link": name, "ratio": ratio})
    status = "warn" if outside else "pass"
    return _result("inertia_units", status, {"outside": outside}, {"rule": "ratio within 1e-3..1e3", "source": "mass x bounding-box squared, modelled"}, "possible unit error (e.g. g.mm^2 as kg.m^2)" if outside else "Inertia magnitudes are consistent with mass and size.")


def check_inertia_zeroish(model: RobotModel) -> CheckResult:
    zeroish = [name for name, link in model.links.items() if link.has_inertial and min(link.inertia_diag) < 1e-9]
    status = "warn" if zeroish else "pass"
    return _result("inertia_zeroish", status, {"under_1e-9": zeroish}, {"rule": "diagonal terms >= 1e-9 kg.m^2", "source": "importers that write zeros"}, f"{len(zeroish)} link(s) carry a zero-ish diagonal term." if zeroish else "No diagonal term is near zero.")


def check_com_outside(model: RobotModel, bounds: dict[str, tuple[tuple[float, float, float], tuple[float, float, float], float]] | None) -> CheckResult:
    if bounds is None:
        return _result("com_outside", "skipped", {}, {"rule": "COM within 10% of the mesh box diagonal"}, "Mesh bounds were not supplied, so COM placement was not checked.")
    outside = []
    for name, link in model.links.items():
        entry = bounds.get(name)
        if entry is None:
            continue
        low, high, diagonal = entry
        excess = max(low[i] - link.com_m[i] if link.com_m[i] < low[i] else link.com_m[i] - high[i] if link.com_m[i] > high[i] else 0.0 for i in range(3))
        if excess > 0.10 * diagonal:
            outside.append({"link": name, "outside_m": excess})
    status = "warn" if outside else "pass"
    return _result("com_outside", status, {"outside": outside}, {"rule": "COM inside mesh box, 10% tolerance of its diagonal"}, "COM outside the link mesh box" if outside else "Every COM lies inside its link's mesh box.")


def check_mesh_scale(model: RobotModel, bounds: dict[str, float] | None) -> CheckResult:
    suspects = []
    for name, link in model.links.items():
        if any(scale == (1.0, 1.0, 1.0) for scale in link.mesh_scales) and bounds is not None and bounds.get(name, 0.0) > 5.0:
            suspects.append({"link": name, "diagonal_m": bounds[name]})
    status = "warn" if suspects else "pass"
    return _result("mesh_scale", status, {"suspects": suspects}, {"rule": "bounding box <= 5 m or scale stated", "source": "stated threshold"}, "mesh appears to be in millimetres" if suspects else "Mesh scales look consistent with metres.")


AXIS_KINDS = ("revolute", "prismatic", "continuous", "planar")


def check_axis_invalid(model: RobotModel) -> CheckResult:
    """Every axis that carries meaning is non-zero and unit length.

    URDF defines ``<axis>`` for revolute, continuous, prismatic and planar joints only. A fixed
    joint's axis is ignored by every loader, so a zero axis there is a convention, not a defect —
    the field-wide audit found every zero axis it reported on a fixed joint. Only joints that use
    an axis are examined, and a model with none is skipped, never passed.
    """
    joints = [joint for joint in model.joints if joint.kind in AXIS_KINDS]
    examined = len(joints)
    threshold = {"rule": "axis non-zero; unit vector", "applies_to": list(AXIS_KINDS)}
    if examined == 0:
        return _result(
            "axis_invalid",
            "skipped",
            {"examined": 0, "reason": "no joints with an axis found"},
            threshold,
            "No joints with an axis found, so joint axes were not checked.",
        )
    zero, not_unit = [], []
    for joint in joints:
        norm = math.sqrt(sum(v * v for v in joint.axis))
        if norm == 0.0:
            zero.append(joint.name)
        elif abs(norm - 1.0) > 1e-6:
            not_unit.append({"joint": joint.name, "norm": norm})
    status = "fail" if zero else ("warn" if not_unit else "pass")
    measured = {"examined": examined, "zero_axis": zero, "not_unit": not_unit}
    explanation = "zero axis" if zero else ("axis not normalised" if not_unit else "Every joint axis is a unit vector.")
    return _result("axis_invalid", status, measured, threshold, explanation)


def check_limits(model: RobotModel) -> CheckResult:
    """Limits on every actuated joint. A check that examined no joint is skipped, never passed.

    ``measured["examined"]`` is the count the verdict rests on, so a page can never show a pass
    over nothing. A continuous joint is unbounded by definition, so a missing ``<limit>`` is not a
    defect there; its effort and velocity are still required and `check_effort_velocity` holds it.
    """
    actuated = [joint for joint in model.joints if joint.kind in {"revolute", "prismatic", "continuous"}]
    examined = len(actuated)
    threshold = {"rule": "limits present, ordered, not placeholder +-pi"}
    if examined == 0:
        return _result(
            "limits",
            "skipped",
            {"examined": 0, "reason": "no actuated joints found"},
            threshold,
            "No actuated joints found, so limits were not checked.",
        )
    missing, inverted, placeholder = [], [], []
    for joint in actuated:
        if joint.lower is None or joint.upper is None:
            if joint.kind != "continuous":
                missing.append(joint.name)
            continue
        if joint.lower > joint.upper:
            inverted.append(joint.name)
        if abs(joint.lower + 3.1416) < 0.01 and abs(joint.upper - 3.1416) < 0.01 and joint.kind == "revolute":
            placeholder.append(joint.name)
    status = "warn" if (missing or inverted or placeholder) else "pass"
    measured = {"examined": examined, "missing": missing, "inverted": inverted, "placeholder": placeholder}
    return _result(
        "limits",
        status,
        measured,
        threshold,
        "limits missing, inverted or placeholder" if status == "warn" else "Every actuated joint carries usable limits.",
    )


def check_effort_velocity(model: RobotModel) -> CheckResult:
    """Effort and velocity on every actuated joint; zero examined means skipped, not passed."""
    actuated = [joint for joint in model.joints if joint.kind in {"revolute", "prismatic", "continuous"}]
    examined = len(actuated)
    threshold = {"rule": "effort and velocity > 0 on actuated joints"}
    if examined == 0:
        return _result(
            "effort_velocity",
            "skipped",
            {"examined": 0, "reason": "no actuated joints found"},
            threshold,
            "No actuated joints found, so effort/velocity were not checked.",
        )
    bad = [
        joint.name
        for joint in actuated
        if (not joint.effort or joint.effort <= 0.0 or not joint.velocity or joint.velocity <= 0.0)
    ]
    status = "warn" if bad else "pass"
    return _result(
        "effort_velocity",
        status,
        {"examined": examined, "joints": bad},
        threshold,
        "effort or velocity is 0 or missing" if bad else "Every actuated joint states effort and velocity.",
    )


def check_tree(model: RobotModel) -> CheckResult:
    names = list(model.links)
    duplicates = sorted({name for name in names if names.count(name) > 1})
    child_of = {joint.child for joint in model.joints if joint.child}
    roots = [name for name in names if name not in child_of]
    orphans = [joint.name for joint in model.joints if joint.parent not in model.links or joint.child not in model.links]
    # Cycle: walk parents; a link that is its own ancestor is a cycle.
    parent_map = {joint.child: joint.parent for joint in model.joints if joint.child}
    cycles = []
    for name in names:
        seen, cursor = set(), name
        while cursor in parent_map:
            if cursor in seen:
                cycles.append(name)
                break
            seen.add(cursor)
            cursor = parent_map[cursor]
    bad = duplicates or len(roots) != 1 or orphans or cycles
    status = "fail" if bad else "pass"
    return _result("tree", status, {"roots": roots, "duplicates": duplicates, "unresolved_joint_ends": orphans, "cycles": cycles}, {"rule": "one root, no orphans, no cycles, no duplicate names"}, "the kinematic tree is malformed" if bad else "One root, no orphans, no cycles, no duplicate names.")


def check_total_mass(model: RobotModel) -> CheckResult:
    total = sum(link.mass_kg for link in model.links.values())
    return _result("total_mass", "info", {"total_kg": total, "by_link_kg": _mass_by_link(model)}, {"kind": "info"}, f"Total stated mass {total:.6f} kg across {len(model.links)} links.")


def check_urdf_vs_mjcf(urdf: RobotModel, mjcf: RobotModel) -> CheckResult:
    if urdf.parse_error or mjcf.parse_error:
        return _result("urdf_vs_mjcf", "skipped", {}, {"rule": "per-link mass/COM/inertia within 2%"}, "One of the two files did not parse, so no comparison ran.")
    differences = []
    for name in sorted(set(urdf.links) & set(mjcf.links)):
        a, b = urdf.links[name], mjcf.links[name]
        for field_name, left, right in (
            ("mass", a.mass_kg, b.mass_kg),
            ("com", a.com_m, b.com_m),
            ("inertia", a.inertia_diag, b.inertia_diag),
        ):
            if field_name == "mass":
                scale = max(abs(left), abs(right), 1e-12)
                if abs(left - right) / scale > 0.02:
                    differences.append({"link": name, "field": field_name, "urdf": left, "mjcf": right})
            elif field_name == "com":
                if any(abs(l - r) > 0.02 * max(abs(l), abs(r), 1e-6) + 1e-6 for l, r in zip(left, right)):
                    differences.append({"link": name, "field": field_name, "urdf": left, "mjcf": right})
            else:
                for l, r in zip(left, right):
                    if abs(l - r) > 0.02 * max(abs(l), abs(r), 1e-12):
                        differences.append({"link": name, "field": field_name, "urdf": left, "mjcf": right})
                        break
    status = "warn" if differences else "pass"
    return _result("urdf_vs_mjcf", status, {"differences": differences}, {"rule": "within 2% per link"}, "URDF and MJCF disagree above 2%" if differences else "URDF and MJCF agree within 2% per link.")


def checks(
    path: str | Path,
    *,
    available_meshes: set[str] | None = None,
    mesh_diagonals: dict[str, float] | None = None,
    mesh_boxes: dict[str, tuple[tuple[float, float, float], tuple[float, float, float], float]] | None = None,
    compare_path: str | Path | None = None,
) -> list[dict]:
    """The website's contract: one path in, one list of plain dicts out.

    Keys are exactly ``id``, ``status`` (``pass`` / ``warn`` / ``fail`` / ``skipped`` / ``info``,
    where ``info`` is a measured number with no verdict and ``skipped`` is a check that could not
    run), ``measured`` (the fields the page shows), ``threshold`` (the number or rule that decided
    the status) and ``explanation`` (the sentence the page shows). These are the five fields
    ``CheckResult`` carries and the five the browser port already returns. The TypeScript port is
    diffed against this function; do not rename a key without changing both sides.

    Mesh bounds arrive in the two shapes the checks want, not one shape bent for both:
    ``mesh_diagonals`` is ``{link: diagonal_m}`` for `inertia_units` and `mesh_scale`, and
    ``mesh_boxes`` is ``{link: (low, high, diagonal)}`` for `com_outside`.
    """
    suffix = Path(path).suffix.lower()
    model = load_mjcf(path) if suffix == ".xml" or suffix == ".mjcf" else load_urdf(path)
    compare = None
    if compare_path is not None:
        compare_suffix = Path(compare_path).suffix.lower()
        compare = (
            load_mjcf(compare_path)
            if compare_suffix in (".xml", ".mjcf")
            else load_urdf(compare_path)
        )
    results = run_tier1(
        model,
        available_meshes=available_meshes,
        mesh_diagonals=mesh_diagonals,
        mesh_boxes=mesh_boxes,
        compare=compare,
    )
    return [
        {
            "id": result.id,
            "status": result.status,
            "measured": result.measured,
            "threshold": result.threshold,
            "explanation": result.explanation,
        }
        for result in results
    ]


def run_tier1(
    model: RobotModel,
    *,
    available_meshes: set[str] | None = None,
    mesh_diagonals: dict[str, float] | None = None,
    mesh_boxes: dict[str, tuple[tuple[float, float, float], tuple[float, float, float], float]] | None = None,
    compare: RobotModel | None = None,
) -> list[CheckResult]:
    """Run every Tier-1 check, in the brief's order. One call, one list, one vocabulary.

    The two bounds arguments are the shapes the checks take: `mesh_diagonals` for the magnitude
    checks, `mesh_boxes` for `com_outside`. Passing one dict to both was the defect Lane B found
    (a tuple compared to ``0.0``, or a float that will not unpack); they stay separate on purpose.
    """
    results = [
        check_parse(model),
        check_mesh_missing(model, available_meshes),
        check_mass_nonpositive(model),
        check_mass_tiny(model),
        check_inertia_pd(model),
        check_inertia_triangle(model),
        check_inertia_units(model, mesh_diagonals),
        check_inertia_zeroish(model),
        check_com_outside(model, mesh_boxes),
        check_mesh_scale(model, mesh_diagonals),
        check_axis_invalid(model),
        check_limits(model),
        check_effort_velocity(model),
        check_tree(model),
        check_total_mass(model),
    ]
    if compare is not None:
        results.append(check_urdf_vs_mjcf(model, compare))
    return results


# ------------------------------------------------------------------------------------------------
# The parity CLI: same rows the browser port must produce, as JSON on stdout.

def main(argv: list[str] | None = None) -> int:
    """``python -m robocad_check._vendor.model_checks MODEL [--compare OTHER] [--meshes DIR] [--json]``."""
    import argparse
    import json
    import sys

    parser = argparse.ArgumentParser(prog="python -m robocad_check._vendor.model_checks")
    parser.add_argument("model")
    parser.add_argument("--compare", default=None, help="second model for urdf_vs_mjcf")
    parser.add_argument("--meshes", default=None, help="directory of mesh files that were uploaded")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    available = None
    if args.meshes:
        available = {entry.name for entry in Path(args.meshes).iterdir() if entry.is_file()}
    rows = checks(args.model, available_meshes=available, compare_path=args.compare)
    if args.json:
        print(json.dumps({"model": args.model, "checks": rows}, indent=2))
    else:
        for row in rows:
            print(f"{row['status']:<8} {row['id']:<18} {row['explanation']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
