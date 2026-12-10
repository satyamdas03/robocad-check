"""Read an OpenUSD robot (.usd / .usda / .usdc / .usdz) into the neutral model the checks use.

The checks in ``model_checks.py`` (frozen for audit-1) and ``model_checks_extra.py`` take a
``RobotModel`` plus per-link sizes and joint start values. This module builds exactly that from a USD
stage through ``pxr`` (Pixar's ``usd-core``), so USD files go through the same math as URDF and MJCF.

What a USD file means differs from URDF in ways the reader keeps visible instead of hiding:

* A link is a prim with ``UsdPhysics.RigidBodyAPI``. A joint's ``body0`` / ``body1`` target resolves
  to its nearest rigid-body ancestor-or-self; an empty target (or one with no rigid body above it)
  attaches the joint to the world.
* ``physics:mass`` unset or 0 means "the engine computes it" (PhysX: from colliders and density, or a
  default). Such a body is recorded as having no authored mass; the checks report it as
  ``inertial_missing`` rather than failing it as a massless link. The same holds for
  ``physics:diagonalInertia`` (0, 0, 0) and for ``physics:centerOfMass`` at its (-inf) fallback.
* ``physics:diagonalInertia`` holds principal moments in the frame ``physics:principalAxes`` names.
  They are stored as the diagonal with zero off-diagonal terms: positive-definiteness, the triangle
  inequality and the m x d^2 bound do not depend on the frame, so this is exact for every check.
* Revolute limits, joint-state positions and joint velocities are in degrees; lengths are in
  ``metersPerUnit``, masses in ``kilogramsPerUnit``. Everything here comes out in SI (rad, m, kg).
* A link's size is the box, in the link's own frame, around every boundable prim under it (visual and
  collision, any purpose, instance proxies included), stopping at nested rigid bodies.

``usd-core`` is optional: without it ``read_usd`` returns a model whose ``parse_error`` says how to
install it. Nothing here imports ``pxr`` at module load.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

from robocad_check._vendor.model_checks import ModelJoint, ModelLink, RobotModel

USD_SUFFIXES = (".usd", ".usda", ".usdc", ".usdz")
INSTALL_HINT = (
    "usd-core is not installed, so USD files cannot be read: run `pip install usd-core` "
    "(Pixar OpenUSD, licence TOST-1.0)."
)
UNLIMITED = 1e30  # USD writes "no limit" as inf or FLT_MAX (3.4e38); anything this large is no limit
_AXES = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}


def is_usd(path: str | Path) -> bool:
    return Path(path).suffix.lower() in USD_SUFFIXES


@dataclass
class UsdRead:
    """A USD stage reduced to what the checks consume, plus the USD facts they report."""

    model: RobotModel
    diagonals: dict[str, float] = field(default_factory=dict)
    boxes: dict[str, tuple] = field(default_factory=dict)
    starts: dict[str, float] = field(default_factory=dict)
    start_source: dict[str, str] = field(default_factory=dict)
    mass_authored: dict[str, bool] = field(default_factory=dict)
    inertia_authored: dict[str, bool] = field(default_factory=dict)
    com_authored: dict[str, bool] = field(default_factory=dict)
    density_authored: dict[str, bool] = field(default_factory=dict)
    principal_axes: dict[str, tuple] = field(default_factory=dict)
    paths: dict[str, str] = field(default_factory=dict)
    drives: dict[str, dict] = field(default_factory=dict)
    world_joints: list[str] = field(default_factory=list)
    loop_joints: list[str] = field(default_factory=list)
    disabled_joints: list[str] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)
    meters_per_unit: float = 1.0
    kilograms_per_unit: float = 1.0


# ------------------------------------------------------------------------------------------------
# small helpers

def _authored(attr):
    """The authored value of an attribute, or None."""
    if attr is None or not attr.IsValid() or not attr.HasAuthoredValue():
        return None
    return attr.Get()


def _finite(value) -> bool:
    try:
        return value is not None and math.isfinite(float(value)) and abs(float(value)) < UNLIMITED
    except (TypeError, ValueError):
        return False


def _unique_names(prims) -> dict[str, str]:
    """Prim path -> display name: the prim name where it is unique, else the full path."""
    counts: dict[str, int] = {}
    for prim in prims:
        counts[prim.GetName()] = counts.get(prim.GetName(), 0) + 1
    return {str(prim.GetPath()): (prim.GetName() if counts[prim.GetName()] == 1 else str(prim.GetPath())) for prim in prims}


def _union(a, b):
    if a is None:
        return b
    return (tuple(min(a[0][i], b[0][i]) for i in range(3)), tuple(max(a[1][i], b[1][i]) for i in range(3)))


def _composition_problems(stage) -> list[str]:
    """Layers or assets the stage asked for and could not resolve, as short strings."""
    problems: list[str] = []
    getter = getattr(stage, "GetCompositionErrors", None)
    if getter is None:
        return problems
    for error in getter():
        text = str(error).strip()
        if not text or "object at 0x" in text:
            text = type(error).__name__
        problems.append(text.splitlines()[0][:300])
    return sorted(set(problems))


# ------------------------------------------------------------------------------------------------
# the reader

def read_usd(path: str | Path) -> UsdRead:
    """Open ``path`` as a USD stage (all payloads loaded) and reduce it to a ``UsdRead``.

    A failure to import ``pxr`` or to open the stage is data: ``model.parse_error`` is set and the
    rest stays empty, so the checks can report it instead of raising."""
    model = RobotModel(format="usd")
    read = UsdRead(model=model)
    try:
        from pxr import Gf, Usd, UsdGeom, UsdPhysics
    except ImportError:
        model.parse_error = INSTALL_HINT
        return read
    try:
        stage = Usd.Stage.Open(str(path), Usd.Stage.LoadAll)
    except Exception as exc:  # pxr raises Tf.ErrorException for unreadable layers
        model.parse_error = f"{type(exc).__name__}: {str(exc).strip()[:500]}"
        return read
    if stage is None:
        model.parse_error = "the file did not open as a USD stage"
        return read

    mpu = float(UsdGeom.GetStageMetersPerUnit(stage) or 1.0)
    kgpu = float(UsdPhysics.GetStageKilogramsPerUnit(stage) or 1.0)
    read.meters_per_unit, read.kilograms_per_unit = mpu, kgpu
    read.unresolved = _composition_problems(stage)

    everything = list(Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()))
    bodies = [prim for prim in everything if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
    body_paths = {str(prim.GetPath()) for prim in bodies}
    body_name = _unique_names(bodies)

    # ---- links: mass properties
    inertia_scale = kgpu * mpu * mpu
    for prim in bodies:
        key = str(prim.GetPath())
        name = body_name[key]
        api = UsdPhysics.MassAPI(prim)
        mass = _authored(api.GetMassAttr())
        inertia = _authored(api.GetDiagonalInertiaAttr())
        com = _authored(api.GetCenterOfMassAttr())
        density = _authored(api.GetDensityAttr())
        axes = _authored(api.GetPrincipalAxesAttr())
        has_mass = mass is not None and _finite(mass) and float(mass) != 0.0
        has_tensor = inertia is not None and all(_finite(v) for v in inertia) and any(float(v) != 0.0 for v in inertia)
        has_com = com is not None and all(_finite(v) for v in com)
        link = ModelLink(name=name)
        if has_mass:
            link.mass_kg = float(mass) * kgpu
            link.stated_mass = True
        if has_tensor:
            link.inertia_diag = tuple(float(v) * inertia_scale for v in inertia)
        if has_com:
            link.com_m = tuple(float(v) * mpu for v in com)
        link.has_inertial = has_mass and has_tensor
        model.links[name] = link
        read.paths[name] = key
        read.mass_authored[name] = has_mass
        read.inertia_authored[name] = has_tensor
        read.com_authored[name] = has_com
        read.density_authored[name] = density is not None and _finite(density) and float(density) > 0.0
        if axes is not None:
            read.principal_axes[name] = (float(axes.GetReal()), *(float(v) for v in axes.GetImaginary()))

    # ---- links: size boxes in each link's own frame
    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    for prim in bodies:
        name = body_name[str(prim.GetPath())]
        to_body = xform_cache.GetLocalToWorldTransform(prim).GetInverse()
        box = None
        walk = iter(Usd.PrimRange(prim, Usd.TraverseInstanceProxies()))
        for child in walk:
            if child != prim and child.HasAPI(UsdPhysics.RigidBodyAPI):
                walk.PruneChildren()
                continue
            if not child.IsA(UsdGeom.Boundable):
                continue
            relative = xform_cache.GetLocalToWorldTransform(child) * to_body
            extent = UsdGeom.Boundable.ComputeExtentFromPlugins(UsdGeom.Boundable(child), Usd.TimeCode.Default(), relative)
            if extent is None or len(extent) != 2:
                local = _authored(UsdGeom.Boundable(child).GetExtentAttr())
                if local is None or len(local) != 2:
                    continue
                aligned = Gf.BBox3d(Gf.Range3d(Gf.Vec3d(*local[0]), Gf.Vec3d(*local[1])), relative).ComputeAlignedRange()
                extent = (aligned.GetMin(), aligned.GetMax())
            low = tuple(float(v) * mpu for v in extent[0])
            high = tuple(float(v) * mpu for v in extent[1])
            if not all(math.isfinite(v) for v in low + high) or any(h < l for l, h in zip(low, high)):
                continue
            box = _union(box, (low, high))
        if box is not None:
            diagonal = math.sqrt(sum((box[1][i] - box[0][i]) ** 2 for i in range(3)))
            if diagonal > 0.0:
                read.diagonals[name] = diagonal
                read.boxes[name] = (box[0], box[1], diagonal)

    # ---- joints
    def body_of(rel) -> str | None:
        for target in rel.GetTargets():
            cursor = stage.GetPrimAtPath(target)
            while cursor and cursor.IsValid() and not cursor.IsPseudoRoot():
                if str(cursor.GetPath()) in body_paths:
                    return body_name[str(cursor.GetPath())]
                cursor = cursor.GetParent()
        return None

    joints = [prim for prim in everything if prim.IsA(UsdPhysics.Joint)]
    joint_name = _unique_names(joints)
    for prim in joints:
        name = joint_name[str(prim.GetPath())]
        base = UsdPhysics.Joint(prim)
        if base.GetJointEnabledAttr().Get() is False:
            read.disabled_joints.append(name)
            continue
        parent, child = body_of(base.GetBody0Rel()), body_of(base.GetBody1Rel())
        if parent is None or child is None:
            read.world_joints.append(name)
            continue
        if base.GetExcludeFromArticulationAttr().Get():
            read.loop_joints.append(name)
            continue
        joint = ModelJoint(name=name, kind="d6", parent=parent, child=child)
        drive = None
        if prim.IsA(UsdPhysics.RevoluteJoint):
            typed, drive, unit = UsdPhysics.RevoluteJoint(prim), "angular", math.radians(1.0)
        elif prim.IsA(UsdPhysics.PrismaticJoint):
            typed, drive, unit = UsdPhysics.PrismaticJoint(prim), "linear", mpu
        elif prim.IsA(UsdPhysics.FixedJoint):
            joint.kind = "fixed"
        elif prim.IsA(UsdPhysics.SphericalJoint):
            joint.kind = "ball"
        elif prim.IsA(UsdPhysics.DistanceJoint):
            joint.kind = "distance"
        if drive is not None:
            joint.kind = "revolute" if drive == "angular" else "prismatic"
            joint.axis = _AXES.get(str(typed.GetAxisAttr().Get() or "X"), (1.0, 0.0, 0.0))
            lower, upper = typed.GetLowerLimitAttr().Get(), typed.GetUpperLimitAttr().Get()
            joint.lower = float(lower) * unit if _finite(lower) else None
            joint.upper = float(upper) * unit if _finite(upper) else None
            if drive == "angular" and joint.lower is None and joint.upper is None:
                joint.kind = "continuous"
            force_scale = kgpu * mpu * mpu if drive == "angular" else kgpu * mpu
            max_force = _authored(prim.GetAttribute(f"drive:{drive}:physics:maxForce"))
            joint.effort = float(max_force) * force_scale if _finite(max_force) else None
            velocity = _authored(prim.GetAttribute("physxJoint:maxJointVelocity"))
            joint.velocity = float(velocity) * unit if _finite(velocity) else None
            settings = {}
            for attr in ("stiffness", "damping", "maxForce", "targetPosition", "type"):
                value = _authored(prim.GetAttribute(f"drive:{drive}:physics:{attr}"))
                if value is not None:
                    settings[attr] = value if isinstance(value, str) else float(value)
            if settings:
                read.drives[name] = settings
            state = _authored(prim.GetAttribute(f"state:{drive}:physics:position"))
            if _finite(state):
                read.starts[name] = float(state) * unit
                read.start_source[name] = "joint_state"
            else:
                read.starts[name] = 0.0
                read.start_source[name] = "default_zero"
        model.joints.append(joint)
    return read
