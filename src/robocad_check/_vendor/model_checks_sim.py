"""sim_notes: constructs in a URDF or MJCF that a named simulator version is known to mishandle.

Each note comes from an upstream issue that was open when checked (10 Dec 2026) and fires only when
its construct is in the file. The file itself is valid, so a note is ``info``, never a warning: the
row is ``info`` when any note applies, ``pass`` when none does, and ``skipped`` when the file does not
parse. The site (RoboCAD-web src/checks/sim.ts) gives the same row, word for word.

* Isaac Sim 6.1 and 6.2, joint friction (isaac-sim/IsaacSim#967, open). The URDF and MJCF importers
  (``urdf_to_mjc_physx_conversion_utils.py`` / ``mjc_to_physx_conversion_utils.py``, read at tags
  v6.1.0 and v6.2.0) copy a
  joint's friction torque (URDF ``<dynamics friction>``, MJCF ``frictionloss``, both in N m) into
  PhysX ``jointFriction``, a unitless coefficient that scales the force the joint carries. On the
  xArm7 a value of 1.0 held joints 1 to 5 against their drives; 0.01 did not. NVIDIA says the next
  release writes a friction torque instead. Moving joints only (URDF revolute / continuous /
  prismatic; MJCF hinge / slide / ball), friction read strictly and > 0; MJCF through its default
  classes, as ``mjcf_reader`` reads joints.
* Newton, MJCF ``<frame>`` (newton-physics/newton#5922, open; main and 1.8.0). A ``joint``,
  ``freejoint`` or ``inertial`` written inside a frame is dropped: the body is welded, or keeps only
  the mass its geoms give.
* Newton, ``<compiler settotalmass>`` (newton-physics/newton#3689, open; main and 1.8.0): ignored, so
  masses stay as written where MuJoCo rescales them. Fires when the value is > 0 (MuJoCo's off value is
  -1).

``<include>``: the files it names are not read; the row lists them in ``not_read``.

Not built, and why: Genesis zero effort (genesis-world#3502) is fixed in v1.5.0; MuJoCo's URDF import
dropping the inertial rotation (mujoco#3559) is fixed in 3.14.0; PyBullet computing a tensor from the
collision shapes unless loaded with URDF_USE_INERTIA_FROM_FILE is documented default behaviour, not a
bug, and differs from the file on 169 of 196 links of the scout URDFs (PyBullet 3.2.7), so a rule
would fire on nearly every URDF (the fix sentences keep their PyBullet note instead).
"""
from __future__ import annotations

import re
from pathlib import Path

from defusedxml import ElementTree as ET

SIM_ID = "sim_notes"
NUMBER = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")  # the site's strictNumber
URDF_MOVING = ("revolute", "continuous", "prismatic")
MJCF_MOVING = ("hinge", "slide", "ball")

ISAAC_ISSUE = "https://github.com/isaac-sim/IsaacSim/issues/967"
FRAME_ISSUE = "https://github.com/newton-physics/newton/issues/5922"
TOTAL_ISSUE = "https://github.com/newton-physics/newton/issues/3689"

ISAAC_FRICTION = (
    "Isaac Sim 6.1 and 6.2 import joint friction, a torque in N m, as PhysX jointFriction, a unitless "
    "coefficient, so it can hold a joint against its drive: on the xArm7, 1.0 held joints and 0.01 "
    "did not (IsaacSim#967; a fix is announced for the next release). {n} joint(s) here have friction."
)
NEWTON_FRAME = (
    "Newton 1.8 drops a joint, free joint or inertial written inside an MJCF <frame>, so the body is "
    "welded or loses its stated mass (newton#5922). {n} such element(s) here."
)
NEWTON_TOTALMASS = "Newton 1.8 ignores <compiler settotalmass>, so masses stay as written where MuJoCo rescales them (newton#3689)."
NONE_APPLIES = "None of the listed simulator issues applies here (Isaac Sim 6.1 and 6.2 joint friction; Newton 1.8 MJCF frames and settotalmass)."
INCLUDE_NOT_READ = "Files named by <include> were not read."
NOT_PARSED = "The file did not parse, so simulator notes were not checked."
THRESHOLD = {
    "rule": "a construct that a named simulator version mishandles, from an upstream issue open on 10 Dec 2026",
    "source": "IsaacSim#967, newton#5922, newton#3689",
}


def _strict(text: str | None) -> float | None:
    if text is None:
        return None
    trimmed = text.strip()
    return float(trimmed) if NUMBER.match(trimmed) else None


def _row(status: str, measured: dict, explanation: str) -> dict:
    return {"id": SIM_ID, "status": status, "measured": measured, "threshold": dict(THRESHOLD), "explanation": explanation}


def _urdf_friction(root) -> list[dict]:
    where = []
    for joint in root.findall("joint"):
        if joint.get("type") not in URDF_MOVING:
            continue
        dynamics = joint.find("dynamics")
        value = _strict(dynamics.get("friction")) if dynamics is not None else None
        if value is not None and value > 0:
            where.append({"joint": joint.get("name") or "", "friction": value})
    return where


def _mjcf_friction(text: str) -> list[dict]:
    from robocad_check._vendor import mjcf_reader

    doc = mjcf_reader.read_mjcf_text(text)
    if doc.error:
        return []
    return [{"joint": joint.name, "friction": joint.frictionloss}
            for body in doc.bodies for joint in body.joints
            if joint.type in MJCF_MOVING and joint.frictionloss > 0]


def _framed(root) -> list[dict]:
    """Every joint, freejoint or inertial with a <frame> between it and its body, in file order."""
    found: list[dict] = []

    def walk(element, body: str, in_frame: bool) -> None:
        for child in element:
            if not isinstance(child.tag, str):
                continue
            if child.tag == "body":
                walk(child, child.get("name") or "", False)
            elif child.tag == "frame":
                walk(child, body, True)
            elif child.tag in ("joint", "freejoint", "inertial") and in_frame:
                found.append({"element": child.tag, "name": child.get("name") or "", "body": body})

    for worldbody in root.findall("worldbody"):
        walk(worldbody, "world", False)
    return found


def sim_notes_text(text: str) -> dict:
    """The sim_notes row for a URDF or MJCF given as text."""
    try:
        root = ET.fromstring(text)
    except Exception:
        return _row("skipped", {"notes": []}, NOT_PARSED)
    notes: list[dict] = []
    sentences: list[str] = []
    not_read: list[str] = []
    if root.tag == "robot":
        friction = _urdf_friction(root)
    elif root.tag == "mujoco":
        friction = _mjcf_friction(text)
    else:
        return _row("skipped", {"notes": []}, NOT_PARSED)
    if friction:
        notes.append({"simulator": "Isaac Sim", "versions": "6.1 and 6.2", "construct": "joint friction", "where": friction, "issue": ISAAC_ISSUE})
        sentences.append(ISAAC_FRICTION.format(n=len(friction)))
    if root.tag == "mujoco":
        framed = _framed(root)
        if framed:
            notes.append({"simulator": "Newton", "versions": "1.8.0 and main", "construct": "joint, free joint or inertial inside <frame>", "where": framed, "issue": FRAME_ISSUE})
            sentences.append(NEWTON_FRAME.format(n=len(framed)))
        totals = [value for compiler in root.findall("compiler") if (value := _strict(compiler.get("settotalmass"))) is not None and value > 0]
        if totals:
            notes.append({"simulator": "Newton", "versions": "1.8.0 and main", "construct": "<compiler settotalmass>", "where": [{"settotalmass": totals[-1]}], "issue": TOTAL_ISSUE})
            sentences.append(NEWTON_TOTALMASS)
        not_read = [include.get("file") or "" for include in root.iter("include")]
    measured: dict = {"notes": notes}
    if not_read:
        measured["not_read"] = not_read
    explanation = " ".join(sentences) if sentences else NONE_APPLIES
    if not_read:
        explanation += " " + INCLUDE_NOT_READ
    return _row("info" if notes else "pass", measured, explanation)


def check_sim_notes(path: str | Path) -> dict:
    """The sim_notes row for the URDF or MJCF at ``path``."""
    try:
        text = Path(path).read_bytes().decode("utf-8-sig", errors="replace")  # as the site's TextDecoder reads it
    except Exception:
        return _row("skipped", {"notes": []}, NOT_PARSED)
    return sim_notes_text(text)
