"""range_units: MJCF hinge and ball joint ranges written in radians in a file MuJoCo reads in degrees.

MuJoCo's ``<compiler angle>`` defaults to ``degree``, and it applies to joint ``range`` (and ``ref``,
``springref``, euler and axisangle orientations), never to an actuator's ``ctrlrange``. A file written
in radians with no ``angle="radian"`` loads without a warning, and every joint range shrinks 57 times:
``range="0 1.7453"`` (100 degrees, in radians) stops the joint at 1.7453 degrees.

Found 17 Dec 2026 on a published dexterous hand: a ``<compiler>`` with no angle, 21 hinges whose ranges
all lie within 1.75, and position actuators commanding the same numbers in radians. MuJoCo compiles
every hinge to a stop within 1.75 degrees of its start, so the hand cannot close. Its mirror file turns
every limit off (``limited="false"``) instead, so its joints have no limits at all.

The row reads the XML only (no mesh files, no compile). A model is judged as written in radians when it
is in degree mode and every hinge / ball range MuJoCo applies lies within plus or minus 2 pi (6.29): a
robot whose every joint moves at most 6 degrees is not one anyone builds. A model with one range past
2 pi reads as degrees and passes, so a file that mixes units is not caught here.

Status: ``fail`` when a ``<compiler>`` is present and every applied range is that small; ``warn`` when
the file has no ``<compiler>`` at all (a piece meant to be included in a model that may set radians),
and when the small ranges are written but not applied (``limited="false"``, or ``autolimits="false"``
with no ``limited``); ``pass`` in radian mode, when a range reads as degrees, or when no hinge / ball
joint states a range; ``skipped`` on a URDF (radians by definition) and on a file that does not parse.
An MJCF report carries this row; a URDF report does not. The site mirrors it word for word.
"""
from __future__ import annotations

import math
from pathlib import Path

from robocad_check._vendor import mjcf_reader

RANGE_ID = "range_units"
SMALL = 2.0 * math.pi + 0.01  # radians written as degrees: no applied range goes past this
SHOWN = 12  # suspects listed in measured

THRESHOLD = {
    "rule": "degree mode (MuJoCo's default, no <compiler angle=\"radian\">) and every applied hinge / ball range "
    "within plus or minus 2 pi: the numbers are radians that MuJoCo reads as degrees",
    "small": round(SMALL, 4),
}

NOT_MJCF = "A URDF states joint limits in radians, so this row only reads MJCF files."
NOT_PARSED = "The file did not parse, so the joint range units were not checked."
NO_RANGES = "No hinge or ball joint states a range, so there is no angle unit to check."
RADIAN = '<compiler angle="radian">: joint ranges are read as radians.'
DEGREES = ("Joint ranges are read as degrees (MuJoCo's default) and {first} range {lo} {hi} goes past 2 pi, "
           "so the file is written in degrees.")
FAIL = ('{n} hinge joint range(s) are written in radians, but <compiler> sets no angle="radian", so MuJoCo reads '
        "them as degrees: {first} range {lo} {hi} stops at {top} degrees ({rad} rad).")
FRAGMENT = ('{n} hinge joint range(s) look like radians, and this file has no <compiler>, so on its own MuJoCo reads '
            "them as degrees: {first} range {lo} {hi} stops at {top} degrees ({rad} rad). If a file that includes it "
            'sets angle="radian", they are right.')
IDLE = ('{n} hinge joint range(s) are written in radians in a degree-mode file, but limited="false" means MuJoCo '
        "applies none of them: the joints have no limits at all. Turning limits on as written would stop {first} "
        'at {top} degrees ({rad} rad). Add angle="radian" to <compiler> and turn the limits on.')
TARGETS = (" {k} position actuator(s) command the same numbers in radians (ctrlrange is never converted): {act} "
           "drives toward {top} rad against a {stop} rad stop.")
FIX = ' Add angle="radian" to <compiler>.'


def _row(status: str, measured: dict, explanation: str) -> dict:
    return {"id": RANGE_ID, "status": status, "measured": measured, "threshold": dict(THRESHOLD), "explanation": explanation}


def _empty(angle: str | None = None, compiler: bool = False) -> dict:
    return {"angle": angle, "compiler": compiler, "joints": 0, "applied": 0, "not_applied": 0,
            "suspects": [], "position_targets": []}


def _n(value: float) -> str:
    return f"{value:g}"


def _small(rng: tuple[float, float]) -> bool:
    return abs(rng[0]) <= SMALL and abs(rng[1]) <= SMALL


def range_units_doc(doc: mjcf_reader.MjcfDoc) -> dict:
    """The range_units row for a read MJCF document."""
    if doc.error is not None:
        return _row("skipped", _empty(), NOT_PARSED)
    angle = "degree" if doc.angle_degree else "radian"
    stated = [j for body in doc.bodies for j in body.joints
              if j.type in ("hinge", "ball") and j.stated_range is not None and j.stated_range != (0.0, 0.0)]
    measured = _empty(angle, doc.compiler)
    applied = [j for j in stated if j.limited]
    idle = [j for j in stated if not j.limited]
    measured.update(joints=len(stated), applied=len(applied), not_applied=len(idle))
    if not stated:
        return _row("pass", measured, NO_RANGES)
    if not doc.angle_degree:
        return _row("pass", measured, RADIAN)
    judged = applied or idle
    if not all(_small(j.stated_range) for j in judged):
        wide = next(j for j in judged if not _small(j.stated_range))
        return _row("pass", measured, DEGREES.format(first=wide.name, lo=_n(wide.stated_range[0]), hi=_n(wide.stated_range[1])))

    measured["suspects"] = [
        {"joint": j.name, "stated": [j.stated_range[0], j.stated_range[1]], "read_rad": [j.range[0], j.range[1]], "applied": j.limited}
        for j in judged[:SHOWN]
    ]
    by_joint = {j.name: j for j in judged}
    targets = []
    for act in doc.actuators:
        j = by_joint.get(act.joint or "")
        if act.tag != "position" or j is None or not act.ctrllimited:
            continue
        if all(abs(a - b) <= 1e-6 for a, b in zip(act.ctrlrange, j.stated_range)):
            targets.append({"actuator": act.name, "joint": j.name, "ctrlrange": [act.ctrlrange[0], act.ctrlrange[1]]})
    measured["position_targets"] = targets[:SHOWN]

    first = judged[0]
    top = max(first.stated_range, key=abs)
    fields = dict(n=len(judged), first=first.name, lo=_n(first.stated_range[0]), hi=_n(first.stated_range[1]),
                  top=_n(top), rad=f"{math.radians(abs(top)):.4f}")
    if not applied:
        return _row("warn", measured, IDLE.format(**fields))
    text = (FAIL if doc.compiler else FRAGMENT).format(**fields)
    if targets:
        t = targets[0]
        stop = by_joint[t["joint"]]
        text += TARGETS.format(k=len(targets), act=t["actuator"] or t["joint"], top=_n(max(t["ctrlrange"], key=abs)),
                               stop=f"{max(abs(stop.range[0]), abs(stop.range[1])):.4f}")
    if doc.compiler:
        text += FIX
    return _row("fail" if doc.compiler else "warn", measured, text)


def check_range_units(path: str | Path) -> dict:
    """The range_units row for the MJCF at ``path`` (with its includes); a URDF is skipped."""
    path = Path(path)
    if path.suffix.lower() in (".urdf", ".xacro"):
        return _row("skipped", _empty(), NOT_MJCF)
    return range_units_doc(mjcf_reader.read_mjcf(path, follow_includes=True))
