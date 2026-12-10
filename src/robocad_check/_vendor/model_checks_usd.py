"""The URDF/MJCF physics checks, run on an OpenUSD robot.

``checks_usd(path)`` returns rows in the same five-key contract as ``model_checks.checks`` and
``model_checks_extra.checks_extra`` (``id``, ``status``, ``measured``, ``threshold``,
``explanation``). The verdicts come from the same check functions, imported, so the bounds and
thresholds are the ones URDF and MJCF files get; this module only decides which USD bodies each check
may judge.

Where USD meaning differs from URDF, each check sees the view of the model that is true for it:

* ``physics:mass`` unset or 0 means the engine computes a mass. Those bodies are reported by
  ``inertial_missing`` ("no authored mass", unless a density is authored), which looks at every rigid
  body because a USD rigid body is never a massless frame, and listed in ``total_mass``;
  ``mass_nonpositive`` fails only an authored negative mass.
* ``physics:diagonalInertia`` unset or (0, 0, 0) means the engine computes the tensor. Those bodies
  are not judged by the tensor checks (``inertia_pd``, ``inertia_triangle``, ``inertia_units``,
  ``inertia_zeroish``, ``inertia_too_large``, ``inertia_repeated``).
* An unauthored ``physics:centerOfMass`` is computed too, so it is not placed in a box.
* A joint to the world (empty ``body0`` / ``body1``) and a joint excluded from the articulation
  (a loop closure) are not tree edges; ``parse`` lists both.

``joint_range_zero`` is USD only: a revolute or prismatic joint whose finite limits leave it no
motion (upper - lower <= 1e-6 rad or m). USD writes "no limit" as +-inf, so such a range was authored;
URDF defaults omitted limits to 0, so the same row there would judge files that never set them.

``references_missing`` is the USD counterpart of ``mesh_missing``: a layer, payload or reference the
stage could not resolve. A check that examined nothing is ``skipped``, never ``pass``.

CLI: ``python -m robocad_check._vendor.model_checks_usd MODEL.usd [--json]`` prints the same shapes as
``python -m robocad_check._vendor.model_checks`` (frozen for audit-1, so it cannot route USD itself).
"""
from __future__ import annotations

import copy
from pathlib import Path

from robocad_check._vendor.model_checks import (
    CheckResult,
    RobotModel,
    _result,
    check_axis_invalid,
    check_com_outside,
    check_effort_velocity,
    check_inertia_pd,
    check_inertia_triangle,
    check_inertia_units,
    check_inertia_zeroish,
    check_limits,
    check_mass_tiny,
    check_total_mass,
    check_tree,
)
from robocad_check._vendor.model_checks_extra import (
    ORDER as EXTRA_ORDER,
    check_inertia_repeated,
    check_inertia_too_large,
    check_mass_ratio,
    check_rest_outside_limits,
)
from robocad_check._vendor.usd_model import USD_SUFFIXES, UsdRead, is_usd, read_usd

TIER1_ORDER = (
    "parse",
    "references_missing",
    "mass_nonpositive",
    "mass_tiny",
    "inertia_pd",
    "inertia_triangle",
    "inertia_units",
    "inertia_zeroish",
    "com_outside",
    "axis_invalid",
    "limits",
    "effort_velocity",
    "tree",
    "total_mass",
)
USD_ONLY_ORDER = ("joint_range_zero",)
ORDER = TIER1_ORDER + tuple(EXTRA_ORDER) + USD_ONLY_ORDER

RANGE_FLOOR = 1e-6  # rad for revolute, m for prismatic: below this a "moving" joint cannot move

__all__ = ["ORDER", "RANGE_FLOOR", "USD_SUFFIXES", "checks_usd", "is_usd", "main", "run_usd"]


# ------------------------------------------------------------------------------------------------
# Views: one model per meaning, so each imported check judges only what the file states

def _view(read: UsdRead, *, has_inertial, keep_mass) -> RobotModel:
    model = RobotModel(format="usd", joints=list(read.model.joints), warnings=list(read.model.warnings))
    for name, link in read.model.links.items():
        copied = copy.copy(link)
        copied.has_inertial = bool(has_inertial(name))
        if not keep_mass(name):
            copied.mass_kg = 0.0
        model.links[name] = copied
    return model


def _views(read: UsdRead) -> tuple[RobotModel, RobotModel, RobotModel]:
    """(mass view, tensor view, inertial-presence view)."""
    mass = _view(read, has_inertial=lambda n: read.mass_authored[n], keep_mass=lambda n: True)
    tensor = _view(
        read,
        has_inertial=lambda n: read.mass_authored[n] and read.inertia_authored[n],
        keep_mass=lambda n: read.mass_authored[n] and read.inertia_authored[n],
    )
    present = _view(read, has_inertial=lambda n: read.mass_authored[n] or read.density_authored[n], keep_mass=lambda n: True)
    return mass, tensor, present


# ------------------------------------------------------------------------------------------------
# USD-specific rows

def _parse(read: UsdRead) -> CheckResult:
    measured = {
        "links": len(read.model.links),
        "joints": len(read.model.joints),
        "world_joints": list(read.world_joints),
        "loop_joints": list(read.loop_joints),
        "disabled_joints": list(read.disabled_joints),
        "meters_per_unit": read.meters_per_unit,
        "kilograms_per_unit": read.kilograms_per_unit,
    }
    if not read.model.links:
        explanation = "The stage opens but has no rigid bodies (UsdPhysics.RigidBodyAPI), so there is nothing to check."
    else:
        explanation = f"The stage opens: {len(read.model.links)} rigid bodies, {len(read.model.joints)} joints between them."
    return _result("parse", "pass", measured, {"rule": "stage opens with usd-core"}, explanation)


def _references(read: UsdRead) -> CheckResult:
    threshold = {"rule": "every layer, payload and reference the stage asks for resolves"}
    if read.unresolved:
        return _result(
            "references_missing",
            "warn",
            {"unresolved": list(read.unresolved)},
            threshold,
            f"{len(read.unresolved)} composition problem(s): part of the robot may be missing, so sizes and masses may be incomplete.",
        )
    return _result("references_missing", "pass", {"unresolved": []}, threshold, "Every referenced layer and asset resolves.")


def _mass_nonpositive(read: UsdRead) -> CheckResult:
    authored = [name for name in read.model.links if read.mass_authored[name]]
    negative = [name for name in authored if read.model.links[name].mass_kg < 0.0]
    computed = [name for name in read.model.links if not read.mass_authored[name]]
    measured = {"links": len(read.model.links), "authored": len(authored), "nonpositive": negative, "computed_by_engine": computed}
    threshold = {
        "rule": "every authored physics:mass > 0",
        "source": "UsdPhysics MassAPI: 0 or unset means the engine computes the mass",
    }
    if not authored:
        return _result("mass_nonpositive", "skipped", measured, threshold, "No body authors a mass, so authored masses were not checked.")
    if negative:
        return _result("mass_nonpositive", "fail", measured, threshold, f"{len(negative)} body(ies) author a negative mass.")
    return _result("mass_nonpositive", "pass", measured, threshold, "Every authored mass is positive.")


def _inertial_missing(present: RobotModel) -> CheckResult:
    """``inertial_missing`` for USD examines every rigid body, not only the children of moving joints.

    In URDF a link with no ``<inertial>`` under a fixed joint is a massless frame and harmless. A USD
    prim with ``RigidBodyAPI`` never is: PhysX gives it a mass whatever joins it, and that mass loads
    its parent (an ``ee_tcp`` body, for example). So the URDF rule's "moving" filter does not carry over."""
    examined = list(present.links)
    missing = [name for name in examined if not present.links[name].has_inertial]
    measured = {"examined": len(examined), "missing": missing}
    threshold = {
        "rule": "every rigid body authors physics:mass (or physics:density)",
        "source": "PhysX fills in a mass for a body with none",
    }
    if not examined:
        return _result("inertial_missing", "skipped", measured, threshold, "No rigid bodies, so missing masses were not checked.")
    if missing:
        return _result(
            "inertial_missing",
            "warn",
            measured,
            threshold,
            f"{len(missing)} rigid body(ies) have no authored mass (physics:mass unset or 0, no density); "
            "PhysX fills in a mass of its own. Author the CAD mass and inertia.",
        )
    return _result("inertial_missing", "pass", measured, threshold, "Every rigid body authors a mass or a density.")


def _joint_range_zero(read: UsdRead) -> CheckResult:
    """A revolute or prismatic joint whose own limits leave it no motion (hand and tcp
    joints exported as revolute with limits 0 .. 5.7e-13 deg, which should be fixed joints).

    USD only, on purpose. In UsdPhysics an unset limit is +-inf (the reader makes that joint
    continuous), so a finite near-zero range was written into the file. In URDF, ``lower`` and
    ``upper`` default to 0 when left out, so 0 / 0 there cannot be told apart from "never filled in"
    without the source; URDF and MJCF are not judged by this row."""
    examined = 0
    hits: list[dict] = []
    for joint in read.model.joints:
        if joint.kind not in ("revolute", "prismatic") or joint.lower is None or joint.upper is None:
            continue
        examined += 1
        span = joint.upper - joint.lower
        if abs(span) <= RANGE_FLOOR:  # a clearly negative span is inverted limits, which ``limits`` reports
            hits.append({
                "joint": joint.name,
                "kind": joint.kind,
                "lower": joint.lower,
                "upper": joint.upper,
                "range": span,
                "child": joint.child,
                "child_mass_authored": bool(read.mass_authored.get(joint.child)),
                "drive": dict(read.drives.get(joint.name, {})),
            })
    measured = {"examined": examined, "zero_range": hits}
    threshold = {
        "rule": f"upper - lower > {RANGE_FLOOR:g} (rad for revolute, m for prismatic) on every limited moving joint",
        "source": "a moving joint that cannot move is a fixed joint written as a moving one",
    }
    if examined == 0:
        return _result("joint_range_zero", "skipped", measured, threshold, "No limited revolute or prismatic joints, so joint ranges were not checked.")
    if hits:
        return _result(
            "joint_range_zero",
            "warn",
            measured,
            threshold,
            f"{len(hits)} revolute or prismatic joint(s) have limits that leave them no motion. "
            "If the part is rigidly attached, make it a fixed joint; if it should move, fix the limits.",
        )
    return _result("joint_range_zero", "pass", measured, threshold, "Every limited moving joint has room to move.")


def _total_mass(mass_view: RobotModel, read: UsdRead) -> CheckResult:
    result = check_total_mass(mass_view)
    unauthored = [name for name in read.model.links if not read.mass_authored[name]]
    result.measured = dict(result.measured, no_authored_mass=unauthored)
    total = result.measured["total_kg"]
    tail = f"; {len(unauthored)} more with no authored mass (the engine computes those)" if unauthored else ""
    result.explanation = f"Total authored mass {total:.6f} kg across {len(read.model.links) - len(unauthored)} bodies{tail}."
    return result


def _skipped_all(first: CheckResult, reason: str) -> list[CheckResult]:
    return [first] + [
        _result(check_id, "skipped", {"examined": 0}, {"rule": "needs a readable stage with rigid bodies"}, reason)
        for check_id in ORDER[1:]
    ]


# ------------------------------------------------------------------------------------------------
# Entry points

def run_usd(read: UsdRead) -> list[CheckResult]:
    """Every row for one read stage, in ``ORDER``."""
    if read.model.parse_error:
        parse = _result("parse", "fail", {"error": read.model.parse_error}, {"rule": "stage opens with usd-core"}, read.model.parse_error)
        return _skipped_all(parse, "The file did not open as a USD stage, so this check did not run.")
    if not read.model.links:
        return _skipped_all(_parse(read), "The stage has no rigid bodies, so this check did not run.")
    mass_view, tensor_view, present = _views(read)
    com_boxes = {name: box for name, box in read.boxes.items() if read.com_authored.get(name)}
    tensor_diagonals = {name: d for name, d in read.diagonals.items() if tensor_view.links[name].has_inertial}
    return [
        _parse(read),
        _references(read),
        _mass_nonpositive(read),
        check_mass_tiny(mass_view),
        check_inertia_pd(tensor_view),
        check_inertia_triangle(tensor_view),
        check_inertia_units(tensor_view, tensor_diagonals),
        check_inertia_zeroish(tensor_view),
        check_com_outside(mass_view, com_boxes),
        check_axis_invalid(mass_view),
        check_limits(mass_view),
        check_effort_velocity(mass_view),
        check_tree(mass_view),
        _total_mass(mass_view, read),
        check_inertia_too_large(tensor_view, tensor_diagonals, com_boxes),
        check_inertia_repeated(tensor_view, tensor_diagonals),
        _inertial_missing(present),
        check_rest_outside_limits(mass_view, read.starts),
        check_mass_ratio(mass_view),
        _joint_range_zero(read),
    ]


def checks_usd(path: str | Path) -> list[dict]:
    """The website contract for a USD file: one path in, plain dicts out, in ``ORDER``."""
    return [
        {"id": r.id, "status": r.status, "measured": r.measured, "threshold": r.threshold, "explanation": r.explanation}
        for r in run_usd(read_usd(path))
    ]


def main(argv: list[str] | None = None) -> int:
    """``python -m robocad_check._vendor.model_checks_usd MODEL.usd [--json]``: same output shapes as the
    Tier-1 CLI in ``model_checks``."""
    import argparse
    import json

    parser = argparse.ArgumentParser(prog="python -m robocad_check._vendor.model_checks_usd")
    parser.add_argument("model", help="a .usd, .usda, .usdc or .usdz robot")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    rows = checks_usd(args.model)
    if args.json:
        print(json.dumps({"model": args.model, "checks": rows}, indent=2, default=list))
    else:
        for row in rows:
            print(f"{row['status']:<8} {row['id']:<20} {row['explanation']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
