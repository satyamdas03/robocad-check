"""``com_on_joint``: a moving URDF link whose centre of mass is exactly the joint it turns on. Command line only.

An ``<inertial>`` with no ``<origin>``, or one left at ``0 0 0``, puts all of the link's mass on its own joint.
Gravity then puts no torque on that joint from this link, so the model needs less strength than the robot does.
A link can really balance there, so this is a question (status info, ``question`` true), and only when all hold:

* the COM is 0 0 0 to within ``ZERO``, the link weighs more than ``HEAVY`` and a joint moves it;
* the link carries another moving joint more than ``REACH`` away, so it spans more than a motor block;
* it stands out: at most ``SHARE`` of the file's heavy links are written so, and at least ``OTHERS`` are not
  (a file that leaves every COM at the origin does it as a habit, which this row does not judge).

Calibrated 28 Dec 2026 on 1,891 public URDFs: 7 files, 3 different links, each a torso or chest link.
"""
from __future__ import annotations

import math

from defusedxml import ElementTree as ET

from robocad_check._vendor.model_checks_load import MOVING, _num, _origin

ROW_ID = "com_on_joint"
ZERO = 1e-6  # m
HEAVY = 0.05  # kg
REACH = 0.1  # m
SHARE = 0.25
OTHERS = 3
RULE = {"rule": f"no moving link over {HEAVY:g} kg that reaches more than {REACH:g} m to its next joint has its centre of mass exactly on its own "
                f"joint, when at most {SHARE * 100:g}% of the file's links do (a question: shown, not counted)"}


def _row(status: str, explanation: str, measured: dict) -> dict:
    return {"id": ROW_ID, "status": status, "measured": measured, "threshold": dict(RULE), "explanation": explanation}


def row(text: str) -> dict:
    """The row for URDF ``text``."""
    try:
        root = ET.fromstring(text)
    except Exception:
        return _row("skipped", "The file did not parse, so no centre of mass was read.", {})
    at_zero: dict[str, float] = {}
    placed = 0
    seen: set[str] = set()
    for link in root.findall("link"):
        name, inertial = link.get("name"), link.find("inertial")
        if not name or name in seen or inertial is None or inertial.find("mass") is None:
            continue
        seen.add(name)
        mass, origin = _num(inertial.find("mass").get("value")), _origin(inertial)
        if mass is None or mass <= HEAVY or origin is None:
            continue
        if max(abs(v) for v in origin[0]) < ZERO:
            at_zero[name] = mass
        else:
            placed += 1
    if placed < OTHERS:
        return _row("info", f"Not judged: fewer than {OTHERS} links place a centre of mass away from their joint, so a link left on its joint does not stand out.", {})
    moved_by: dict[str, str] = {}
    reach: dict[str, float] = {}
    for joint in root.findall("joint"):
        parent, child, origin = joint.find("parent"), joint.find("child"), _origin(joint)
        if joint.get("type") not in MOVING or parent is None or child is None or origin is None:
            continue
        moved_by.setdefault(child.get("link"), joint.get("name") or "")
        carrier = parent.get("link")
        reach[carrier] = max(reach.get(carrier, 0.0), math.hypot(*origin[0]))
    found = []
    if len(at_zero) <= SHARE * (len(at_zero) + placed):
        found = [{"link": name, "mass_kg": mass, "joint": moved_by[name], "next_joint_m": reach[name]}
                 for name, mass in at_zero.items() if name in moved_by and reach.get(name, 0.0) > REACH]
    measured = {"links": found, "at_zero": len(at_zero), "placed": placed}
    if not found:
        return _row("pass", "No moving link stands out with its centre of mass exactly on its own joint.", measured)
    found.sort(key=lambda item: -item["mass_kg"])
    said = "; ".join(f"{i['link']} ({i['mass_kg']:.3g} kg) on {i['joint'] or 'its joint'}, though its next joint is {i['next_joint_m']:.2f} m away" for i in found[:6])
    more = f"; and {len(found) - 6} more" if len(found) > 6 else ""
    out = _row("info", f"{len(found)} link(s) have their centre of mass exactly on the joint that moves them: {said}{more}. There, the link's weight puts no "
                       "torque on that joint. Was the <inertial> origin left out, or does the link really balance there?", measured)
    out["question"] = True
    return out
