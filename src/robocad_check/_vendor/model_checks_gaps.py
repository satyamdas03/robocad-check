"""Checker gaps, Tier A (8 Dec 2026): rows for what public threads report and the checker missed.

Shipped (``ORDER``):

* ``limits_zero_range``   - a revolute or prismatic joint whose stated lower and upper limits are equal,
  so as written it has no range (a fixed joint written as a moving one, or a range never filled in).
  The joint is actuated (effort > 0), or left at the all-zero exporter default (lower, upper, effort
  and velocity all 0, no ``<mimic>``; AlohaMini, liyiteng/AlohaMini#20, 8 Dec). MuJoCo drops equal
  limits on import and reads the joint as unlimited (3.11.0, checked 8 Dec). A joint that states a
  real range is examined whatever its effort (12 Dec: a hand with effort 0 on every joint was
  skipped though every range was read), so the row is pass there, not skipped.
* ``inertia_placeholder`` - (a) a link with mass <= 0 that still states a non-zero tensor; (b) a link
  above 1 g that names a visual mesh and whose tensor is a round placeholder: products zero, the
  three diagonal terms equal, and that value a power of ten no larger than 1e-2. A (b) tensor below
  what any body of that mass can have (``inertia_floor``: trace under a solid osmium ball's) is ``fail``,
  not ``warn`` (0.1.17, 15 Dec 2026: HEBI's rigid-body default 0.001 on 5 to 30 kg bodies). (c) (0.1.26)
  any other tensor below that floor, on a link above 1 g: ``fail`` when a joint moves the link, the link can
  turn (a point mass on slides alone cannot: its inertia does nothing) and the trace is at least ``FLOOR_FAIL`` times under the floor (an ankle link in one case, 34 of 1,659 public URDFs
  have one), else ``warn``.
* ``name_chars``          - a link or joint name holding a quote mark, ``<``, ``>``, ``&``, a backtick, a
  control character, or leading / trailing spaces: usually an XML escape that went wrong (0.1.17,
  HEBI arm kits ``J2A_shoulder1&quot;``). A space inside a name is left alone (MuJoCo reads it).

Off (``OFF``, kept behind their tests, not emitted; spec call 1, see
``benchmarks/gaps_precision/REVIEW.md``):

* ``inertia_mirror``      - left/right link pairs found by name tokens whose products of inertia no
  mirror or turn of one side gives (spec call 3).
* ``inertia_frame``       - a tensor larger than any body inside the link's size box can have about
  its centre of mass, that fits once the parallel-axis term for the stated CoM offset is removed.

Why a separate module: ``model_checks.py`` is frozen by hash for audit-1 (35 of 92). These rows use
the same five-key contract; ``model_checks_v2.checks`` appends them after the extra rows, and the
website port in ``RoboCAD-web/src/checks/gaps.ts`` is diffed against ``checks_gaps``.

Thresholds (the spec leaves them to the builder; set on the R5 scan, no held-out set):

* zero range: ``|upper - lower| <= 1e-9`` on actuated revolute and prismatic joints that state both
  bounds, plus joints at the all-zero default (``lower = upper = effort = velocity = 0``) that have no
  ``<mimic>`` child. A joint whose stated range is wider than that, with an effort stated (any value,
  0 included), counts as examined and can only pass; a passive joint (effort 0) with equal limits off
  the default is the "no limit" habit and is not judged. The default is read from the raw XML (``urdf_frames``), because the frozen reader
  does not see ``<mimic>``. A ``<limit>`` with no ``lower`` / ``upper`` is the ``limits`` row's finding,
  not this one. The MJCF reader keeps no effort, so on MJCF this row is skipped.
* placeholder (a) is mass <= 0 only. The spec also named masses under ``mass_tiny``; a small real
  part with a real tensor would trip that, and ``mass_tiny`` already reports tiny moving links.
  (b) needs a visual mesh and mass above 1 g: frame, sensor and contact-marker links (primitive
  stand-ins, the 1 g "massless" convention) carry round tensors on purpose. The MJCF reader keeps no
  mesh list, so (b) is URDF only.
* mirror and frame run on URDF only: the MJCF reader keeps principal moments and no joint frames.

A check that examined nothing returns ``skipped``, never ``pass``.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

from robocad_check._vendor.model_checks import CheckResult, ModelJoint, ModelLink, RobotModel, _result, load_mjcf, load_urdf

# Rows that ship. ``OFF`` rows stay in code behind their tests but are not emitted (spec call 1):
# on the R5 precision run each flagged a real file that could not be called wrong from the file
# alone (benchmarks/gaps_precision/REVIEW.md). ``include_off=True`` runs them.
ORDER = ("limits_zero_range", "inertia_placeholder", "name_chars")
OFF = ("inertia_mirror", "inertia_frame")

RANGE_TOL = 1e-9  # rad for revolute, m for prismatic
ROUND_MAX = 1e-2  # largest round placeholder value, kg m^2
PART_MASS_MIN = 1e-3  # kg: (b) applies to links above 1 g (mass_tiny's line) that name a visual mesh
EQUAL_REL = 1e-12  # diagonal terms equal within this, relative
# (c): a moving link this many times under the floor fails; nearer, or welded, it warns. 10 until 0.1.27, when a
# wheel 4 times under the lightest any real part could be was still only a warn (2 of 652 public URDFs change).
FLOOR_FAIL = 2.0
DENSEST = 22590.0  # kg/m^3, osmium: the densest element, so the floor below holds for any real part
NAME_BAD = re.compile(r"[\"'<>&`\x00-\x1f\x7f]")


def inertia_floor(mass: float) -> float:
    """The smallest trace (Ixx + Iyy + Izz about the centre of mass) any body of this mass can have:
    a solid ball of the densest element. trace = 2 * integral(r^2 dm), least for a ball, 6/5 m R^2."""
    radius = (3.0 * mass / (4.0 * math.pi * DENSEST)) ** (1.0 / 3.0)
    return 1.2 * mass * radius * radius


def _is_mjcf(path: str | Path) -> bool:
    return Path(path).suffix.lower() in (".xml", ".mjcf")


def _mass(value: float) -> float:
    """An unstated or non-finite mass reads as 0, as the browser reads it."""
    return value if math.isfinite(value) else 0.0


# ------------------------------------------------------------------------------------------------
# limits_zero_range

def _all_zero_default(joint) -> bool:
    """The exporter default: lower = upper = effort = velocity = 0, all stated."""
    return joint.lower == 0.0 and joint.upper == 0.0 and joint.effort == 0.0 and joint.velocity == 0.0


def check_limits_zero_range(model: RobotModel, mimic: frozenset[str] = frozenset()) -> CheckResult:
    threshold = {
        "rule": (
            "upper - lower > 1e-9 on every revolute or prismatic joint that states both limits and is actuated "
            "(effort > 0) or left at the all-zero default (lower, upper, effort, velocity = 0, no mimic); "
            "joints that state a wider range and an effort are examined too and pass"
        ),
        "source": "a joint with equal limits has no range as written",
    }
    examined = 0
    unjudged = 0
    zero: list[str] = []
    all_zero: list[str] = []
    actuated_zero = False
    for joint in model.joints:
        if joint.kind not in ("revolute", "prismatic") or joint.lower is None or joint.upper is None:
            continue
        has_range = abs(joint.upper - joint.lower) > RANGE_TOL
        effort_stated = joint.effort is not None and math.isfinite(joint.effort)
        default = _all_zero_default(joint)
        if has_range:
            # Can only pass. Needs a stated effort so the MJCF reader (no effort) stays skipped.
            if effort_stated:
                examined += 1
            continue
        if default:
            if joint.name in mimic:
                continue
        elif not effort_stated or joint.effort <= 0.0:
            if effort_stated:
                unjudged += 1
            continue
        examined += 1
        zero.append(joint.name)
        if default:
            all_zero.append(joint.name)
        else:
            actuated_zero = True
    measured = {"examined": examined, "joints": zero, "all_zero": all_zero}
    if examined == 0:
        return _result("limits_zero_range", "skipped", measured, threshold, "No revolute or prismatic joint states both limits and an effort, so zero ranges were not checked.")
    if actuated_zero:
        return _result(
            "limits_zero_range",
            "fail",
            measured,
            threshold,
            f"{len(zero)} joint(s) that are actuated or left at the all-zero default state equal lower and upper limits, so as written they have no range (MuJoCo instead drops equal limits and lets them move freely). Give each its real range from the design; if a revolute joint has no limit, make it continuous; if it should not move, make it fixed.",
        )
    if all_zero:
        return _result(
            "limits_zero_range",
            "warn",
            measured,
            threshold,
            f"{len(all_zero)} joint(s): every limit value is 0, which is the exporter default, so as written they have no range (MuJoCo instead drops equal limits and lets them move freely). If the joint moves, give it its range, effort and velocity from the design; if it is passive and swings freely, make it continuous; if it should not move, make it fixed.",
        )
    text = f"All {examined} revolute or prismatic joint(s) checked have room to move between their stated limits."
    if unjudged:
        text += f" {unjudged} passive joint(s) (effort 0) state equal limits, often meant as no limit; not judged."
    return _result("limits_zero_range", "pass", measured, threshold, text)


# ------------------------------------------------------------------------------------------------
# inertia_placeholder

def _round_placeholder(diag: tuple[float, float, float], offdiag: tuple[float, float, float]) -> float | None:
    """The value when the tensor is a round placeholder (products zero, diagonal equal, a power of
    ten <= 1e-2), else None."""
    if any(value != 0.0 for value in offdiag):
        return None
    a, b, c = diag
    if not (a > 0.0 and math.isfinite(a)):
        return None
    if abs(b - a) > EQUAL_REL * a or abs(c - a) > EQUAL_REL * a:
        return None
    if a > ROUND_MAX * (1.0 + EQUAL_REL):
        return None
    exponent = math.log10(a)
    if abs(exponent - round(exponent)) > 1e-9:
        return None
    return a


def slides_only(model: RobotModel) -> set[str]:
    """Links that joints move but never turn: every joint between the link and its root is a slide or fixed,
    with at least one slide. No torque ever acts on their inertia in the file's own world."""
    above: dict[str, list] = {}
    for joint in model.joints:
        above.setdefault(joint.child, []).append(joint)
    out: set[str] = set()
    for name in model.links:
        kinds: set[str] = set()
        seen: set[str] = set()
        todo = [name]
        while todo:
            link = todo.pop()
            if link in seen:
                continue
            seen.add(link)
            for joint in above.get(link, ()):
                kinds.add(joint.kind)
                todo.append(joint.parent)
        if "prismatic" in kinds and kinds <= {"prismatic", "fixed"}:
            out.add(name)
    return out


def check_inertia_placeholder(model: RobotModel) -> CheckResult:
    """(a) a tensor on a link with mass <= 0; (b) a round placeholder on a link that stands for a
    real part: mass above 1 g and at least one visual mesh. Frame, sensor and contact-marker links
    (no mesh, or the 1 g "massless" stand-in) with tiny round tensors are a common, harmless
    convention and are not flagged. MJCF bodies carry no mesh list in the reader, so (b) is URDF
    only."""
    threshold = {
        "rule": "no tensor on a link with mass <= 0; no round placeholder (products 0, diagonal equal, a power of ten <= 1e-2) on a link above 1 g that names a visual mesh; fail when that placeholder's trace is below a solid osmium ball's of the same mass",
        "source": "placeholder values left in exported files",
    }
    examined = 0
    zero_mass: list[str] = []
    round_values: list[dict] = []
    below: list[dict] = []
    moved = {joint.child for joint in model.joints if joint.kind != "fixed"}
    sliding = slides_only(model)
    for name, link in model.links.items():
        if not link.has_inertial:
            continue
        examined += 1
        mass = _mass(link.mass_kg)
        tensor = (*link.inertia_diag, *link.inertia_offdiag)
        if mass <= 0.0:
            if any(value != 0.0 for value in tensor):
                zero_mass.append(name)
            continue
        if mass <= PART_MASS_MIN:
            continue
        floor = inertia_floor(mass)
        value = _round_placeholder(link.inertia_diag, link.inertia_offdiag) if link.meshes else None
        if value is None:
            trace = sum(link.inertia_diag)
            if all(math.isfinite(term) and term > 0.0 for term in link.inertia_diag) and trace < floor:  # zeros are inertia_pd's
                below.append({"link": name, "mass_kg": mass, "floor_trace_kg_m2": floor, "times_below": floor / trace, "moves": name in moved,
                              **({"slides_only": True} if name in sliding else {})})
        else:
            item = {"link": name, "value": value}
            if 3.0 * value < floor:
                item.update({"mass_kg": mass, "floor_trace_kg_m2": floor, "times_below": floor / (3.0 * value)})
            round_values.append(item)
    measured = {"examined": examined, "zero_mass_tensor": zero_mass, "round_placeholder": round_values}
    if below:
        measured["below_floor"] = below
        threshold["below_floor"] = (f"fail: a joint moves the link, the link can turn, and its trace is {FLOOR_FAIL:g} times or more below a solid osmium "
                                    "ball's of the same mass; else warn")
    if examined == 0:
        return _result("inertia_placeholder", "skipped", measured, threshold, "No link states an inertial, so placeholder inertia was not checked.")
    flagged = len(zero_mass) + len(round_values)
    impossible = [item for item in round_values if "times_below" in item]
    failing = [item for item in below if item["moves"] and "slides_only" not in item and item["times_below"] >= FLOOR_FAIL]
    if below:
        worst = sorted(below, key=lambda item: -item["times_below"])[:5]
        listed = ", ".join(f"{item['link']} ({item['mass_kg']:g} kg, {item['times_below']:.3g}x too small)" for item in worst)
        more = f" and {len(below) - 5} more" if len(below) > 5 else ""
        text = (f"{len(below)} link(s) state an inertia smaller than any body of that mass can have, even a solid ball of the densest "
                f"metal: {listed}{more}. Recompute it from the CAD solid.")
        still = sum("slides_only" in item for item in below)
        if still:
            text += f" {still} of them can only slide in this file, never turn, so there it changes nothing while the base is fixed."
        if impossible:
            text += f" {len(impossible)} round placeholder(s) too: {', '.join(item['link'] for item in impossible)}."
        if flagged > len(impossible):
            text += (f" {flagged - len(impossible)} more link(s) carry a placeholder inertia: a tensor on a link with no mass, or one round "
                     "value on every axis.")
        return _result("inertia_placeholder", "fail" if failing or impossible else "warn", measured, threshold, text)
    if impossible:
        listed = ", ".join(f"{item['link']} ({item['mass_kg']:g} kg, {item['times_below']:.3g}x too small)" for item in impossible)
        return _result(
            "inertia_placeholder",
            "fail",
            measured,
            threshold,
            f"{flagged} link(s) carry a placeholder inertia; {len(impossible)} of them less than any body of that mass can have, "
            f"even a solid ball of the densest metal: {listed}. Recompute it from the CAD solid.",
        )
    if flagged:
        return _result(
            "inertia_placeholder",
            "warn",
            measured,
            threshold,
            f"{flagged} link(s) carry a placeholder inertia: a tensor on a link with no mass, or one round value on every axis. Recompute it from the CAD solid.",
        )
    return _result("inertia_placeholder", "pass", measured, threshold, "No link carries a placeholder inertia.")


# ------------------------------------------------------------------------------------------------
# name_chars

def check_name_chars(model: RobotModel) -> CheckResult:
    """A link or joint name with a quote mark, ``<``, ``>``, ``&``, a backtick, a control character, or
    leading / trailing whitespace. Such a name parses, but tools that write it back into XML, a TF
    frame or a Python string (xacro, ROS, exporters) break on it; it is usually an escape gone wrong."""
    threshold = {
        "rule": "no link or joint name holds a quote mark, <, >, &, a backtick, a control character, or leading or trailing spaces",
        "source": "names that survive parsing but break tools that write them back out",
    }
    names = [("link", name) for name in model.links] + [("joint", joint.name) for joint in model.joints]
    bad = [{"kind": kind, "name": name} for kind, name in names if NAME_BAD.search(name) or name != name.strip()]
    measured = {"examined": len(names), "bad_names": bad}
    if not names:
        return _result("name_chars", "skipped", measured, threshold, "No named link or joint, so names were not checked.")
    if bad:  # the names stay in measured: echoed into a sentence they could carry markup into a report
        return _result(
            "name_chars",
            "warn",
            measured,
            threshold,
            f"{len(bad)} link or joint name(s) hold a quote mark, angle bracket, ampersand, backtick, control character or edge space. "
            "Often an XML escape gone wrong (&quot; left in a name); rename them so tools that write names back out do not break.",
        )
    return _result("name_chars", "pass", measured, threshold, f"All {len(names)} link and joint names are plain.")


# ------------------------------------------------------------------------------------------------
# What the frozen reader does not keep: joint frames, inertial orientation, meshes (URDF)

def _vec3(text: str | None) -> tuple[float, float, float]:
    """Three numbers, or (0, 0, 0) when the text is missing or not three finite numbers (the
    browser's ``vec3``)."""
    parts = (text or "").split()
    if len(parts) != 3:
        return (0.0, 0.0, 0.0)
    try:
        values = tuple(float(p) for p in parts)
    except ValueError:
        return (0.0, 0.0, 0.0)
    return values if all(math.isfinite(v) for v in values) else (0.0, 0.0, 0.0)


def urdf_frames(path: str | Path) -> dict | None:
    """Per joint its origin (``xyz``, ``rpy``), per link its inertial ``rpy``, and the links whose
    visual or collision geometry names a mesh. None for a file that is not a readable URDF."""
    from defusedxml import ElementTree as ET

    try:
        root = ET.parse(str(path)).getroot()
    except Exception:
        return None
    if root.tag != "robot":
        return None
    joints = []
    for element in root.findall("joint"):
        origin = element.find("origin")
        parent = element.find("parent")
        child = element.find("child")
        joints.append({
            "name": element.get("name") or "",
            "parent": parent.get("link") if parent is not None else "",
            "child": child.get("link") if child is not None else "",
            "xyz": _vec3(origin.get("xyz") if origin is not None else None),
            "rpy": _vec3(origin.get("rpy") if origin is not None else None),
            "mimic": element.find("mimic") is not None,
        })
    inertial_rpy: dict[str, tuple[float, float, float]] = {}
    names_mesh: set[str] = set()
    for element in root.findall("link"):
        name = element.get("name") or ""
        origin = element.find("inertial/origin")
        inertial_rpy[name] = _vec3(origin.get("rpy") if origin is not None else None)
        for tag in ("visual", "collision"):
            for shape in element.findall(tag):
                if shape.find("geometry/mesh") is not None:
                    names_mesh.add(name)
    return {"joints": joints, "inertial_rpy": inertial_rpy, "names_mesh": names_mesh}


def _rotation(rpy) -> list[list[float]]:
    """URDF fixed-axis roll-pitch-yaw: R = Rz(yaw) Ry(pitch) Rx(roll)."""
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]


def _matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def _apply(m, v):
    return [sum(m[i][k] * v[k] for k in range(3)) for i in range(3)]


# ------------------------------------------------------------------------------------------------
# inertia_mirror

MIRROR_REL = 0.02  # mass, diagonal, placement and CoM agree within 2%
PLACE_ABS = 1e-6  # m: a coordinate this small reads as zero
FRAME_TOL = 1e-3  # rotation-matrix entries agree within this
COM_FREE = 1e-3  # m: CoM components this small fit any sign
PRODUCT_FREE_REL = 1e-2  # products under 1% of the largest diagonal term fit any sign (CAD noise)
AXES = ("x", "y", "z")
# the products of inertia (ixy, ixz, iyz) that involve each mirror axis flip sign; the third keeps it
FLIPS = {0: (True, True, False), 1: (True, False, True), 2: (False, True, True)}
PRODUCT_INDEX = ((0, 1), (0, 2), (1, 2))
SIGNED_PERMUTATIONS = tuple(
    (perm, signs)
    for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))
    for signs in ((1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1), (-1, 1, 1), (-1, 1, -1), (-1, -1, 1), (-1, -1, -1))
)

_SIDE_WORDS = {"left": "l", "right": "r", "l": "l", "r": "r"}
_LEG_FIRST = set("fhbrm")  # front, hind, back, rear, middle: FL / FR, HL / HR, RL / RR, ...
_LEG_SECOND = set("fhbm")  # LF / RF, LH / RH, LB / RB, LM / RM


def _side(token: str) -> tuple[str, str] | None:
    """(side, rest) when a name token marks a left or right side, else None. ``rest`` keeps the
    front/back letter, so FL and RL never pair (only left/right tokens pair)."""
    low = token.lower()
    if low in _SIDE_WORDS:
        return _SIDE_WORDS[low], ""
    if len(low) == 2 and low[0] in _LEG_FIRST and low[1] in "lr":
        return low[1], low[0]
    if len(low) == 2 and low[0] in "lr" and low[1] in _LEG_SECOND:
        return low[0], "~" + low[1]
    return None


def _pair_key(name: str) -> tuple[str, tuple] | None:
    """(side, key) for a name with exactly one side token; links with equal keys and opposite sides
    form a pair."""
    tokens = re.split(r"[^A-Za-z0-9]+", name)
    hits = [(i, _side(token)) for i, token in enumerate(tokens) if _side(token) is not None]
    if len(hits) != 1:
        return None
    index, (side, rest) = hits[0]
    key = tuple(("<side>" + rest) if i == index else token.lower() for i, token in enumerate(tokens))
    return side, key


def mirror_pairs(names: list[str]) -> list[tuple[str, str]]:
    """Left/right pairs in file order of the left link. A key with more than one link on a side
    is ambiguous and pairs nothing."""
    sides: dict[tuple, dict[str, list[str]]] = {}
    for name in names:
        found = _pair_key(name)
        if found is None:
            continue
        side, key = found
        sides.setdefault(key, {"l": [], "r": []})[side].append(name)
    pairs = []
    for name in names:
        found = _pair_key(name)
        if found is None or found[0] != "l":
            continue
        group = sides[found[1]]
        if len(group["l"]) == 1 and len(group["r"]) == 1:
            pairs.append((group["l"][0], group["r"][0]))
    return pairs


def _chain(link: str, attach: dict[str, list[dict]]) -> list[str] | None:
    """The link and its ancestors, link first; None when a link on the way is attached by more
    than one joint or the walk loops."""
    out = [link]
    while True:
        joints = attach.get(out[-1], [])
        if not joints:
            return out
        if len(joints) != 1 or joints[0]["parent"] in out or len(out) > 10000:
            return None
        out.append(joints[0]["parent"])


def _pose_in(ancestor: str, chain: list[str], attach: dict[str, list[dict]]):
    """(rotation, position) of ``chain[0]``'s frame in ``ancestor``'s frame at zero joint values."""
    rot = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    pos = [0.0, 0.0, 0.0]
    path = chain[: chain.index(ancestor)]
    for name in reversed(path):
        joint = attach[name][0]
        offset = _apply(rot, joint["xyz"])
        pos = [pos[i] + offset[i] for i in range(3)]
        rot = _matmul(rot, _rotation(joint["rpy"]))
    return rot, pos


def _close(a: float, b: float, rel: float, floor: float) -> bool:
    return abs(a - b) <= rel * max(abs(a), abs(b)) + floor


def _mirror_axis(pl, pr) -> int | None:
    """The one coordinate whose sign flips at equal magnitude (2%) while the other two match."""
    found = []
    for k in range(3):
        big = max(abs(pl[k]), abs(pr[k]))
        flips = big > PLACE_ABS and abs(pl[k] + pr[k]) <= MIRROR_REL * big
        others = all(_close(pl[i], pr[i], MIRROR_REL, PLACE_ABS) for i in range(3) if i != k)
        if flips and others:
            found.append(k)
    return found[0] if len(found) == 1 else None


def _tensor(link) -> list[list[float]]:
    ixx, iyy, izz = link.inertia_diag
    ixy, ixz, iyz = link.inertia_offdiag
    return [[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]]


def _com(link) -> tuple[float, float, float]:
    return tuple(link.com_m) if len(link.com_m) == 3 else (0.0, 0.0, 0.0)


def _differ(left, right) -> list[str]:
    """Mass or diagonal (in any order) differing by more than 2%: the two sides are not one part."""
    fields = []
    ml, mr = _mass(left.mass_kg), _mass(right.mass_kg)
    if abs(ml - mr) > MIRROR_REL * max(ml, mr):
        fields.append("mass")
    if any(abs(a - b) > MIRROR_REL * max(abs(a), abs(b)) for a, b in zip(sorted(left.inertia_diag), sorted(right.inertia_diag))):
        fields.append("diagonal")
    return fields


def _sign_rule_fails(left, right, axis: int, free: float) -> bool:
    """The spec rule: across a mirror on ``axis`` the two products that involve it flip sign and
    the third keeps it. Products within ``free`` of zero are not compared."""
    for flip, a, b in zip(FLIPS[axis], left.inertia_offdiag, right.inertia_offdiag):
        if abs(a) <= free or abs(b) <= free:
            continue
        if ((a > 0) == (b > 0)) == flip:
            return True
    return False


def _some_symmetry_fits(left, right, free: float) -> bool:
    """True when a mirror or quarter/half turn of the left side (one of the 48 signed axis
    permutations) gives the right side's CoM and full tensor: an identical or mirrored part,
    placed some axis-aligned way. CoM components under 1 mm and products within ``free`` fit any
    sign."""
    cl, cr = _com(left), _com(right)
    jl, jr = _tensor(left), _tensor(right)
    for perm, signs in SIGNED_PERMUTATIONS:
        if not all(_close(signs[i] * cl[perm[i]], cr[i], MIRROR_REL, COM_FREE) for i in range(3)):
            continue
        if not all(abs(jl[perm[i]][perm[i]] - jr[i][i]) <= MIRROR_REL * max(abs(jl[perm[i]][perm[i]]), abs(jr[i][i])) for i in range(3)):
            continue
        if all(_close(signs[i] * signs[j] * jl[perm[i]][perm[j]], jr[i][j], MIRROR_REL, free) for i, j in PRODUCT_INDEX):
            return True
    return False


def check_inertia_mirror(model: RobotModel, frames: dict | None) -> CheckResult:
    threshold = {
        "rule": "a left/right pair placed as mirror images, with the same mass and diagonal (2%), has products of inertia that follow the mirror (the two that involve the mirror axis flip sign, the third keeps it) or that some mirror or quarter/half turn of one side gives together with its CoM",
        "source": "a mirrored or identical part has mirrored or turned inertia",
        "not_flagged": "mass or diagonal differences (listed in differ: the file cannot tell design from error)",
        "pairing": "name tokens left/right, l/r, FL/FR, RL/RR, HL/HR, LF/RF, LH/RH; front/back never pair",
    }
    if frames is None:
        return _result("inertia_mirror", "skipped", {"pairs": 0, "flagged": [], "differ": [], "unjudged": []}, threshold, "Mirror symmetry is checked on URDF files only, so this file was not checked.")
    attach: dict[str, list[dict]] = {}
    for joint in frames["joints"]:
        attach.setdefault(joint["child"], []).append(joint)
    judged = 0
    flagged: list[dict] = []
    differ: list[dict] = []
    unjudged: list[dict] = []
    for left_name, right_name in mirror_pairs(list(model.links)):
        left, right = model.links[left_name], model.links[right_name]

        def skip(reason: str) -> None:
            unjudged.append({"left": left_name, "right": right_name, "reason": reason})

        if not (left.has_inertial and right.has_inertial and _mass(left.mass_kg) > 0.0 and _mass(right.mass_kg) > 0.0):
            skip("no mass on one side")
            continue
        if any(v != 0.0 for v in (*frames["inertial_rpy"].get(left_name, (0.0, 0.0, 0.0)), *frames["inertial_rpy"].get(right_name, (0.0, 0.0, 0.0)))):
            skip("inertia not in the link frame")
            continue
        chain_l, chain_r = _chain(left_name, attach), _chain(right_name, attach)
        common = None
        if chain_l is not None and chain_r is not None:
            common = next((name for name in chain_r if name in chain_l), None)
        if common is None or common in (left_name, right_name):
            skip("no shared parent")
            continue
        rot_l, pos_l = _pose_in(common, chain_l, attach)
        rot_r, pos_r = _pose_in(common, chain_r, attach)
        axis = _mirror_axis(pos_l, pos_r)
        if axis is None:
            skip("no single mirror axis")
            continue
        sign = [-1.0 if i == axis else 1.0 for i in range(3)]
        mirrored = [[sign[i] * rot_l[i][j] * sign[j] for j in range(3)] for i in range(3)]
        if any(abs(mirrored[i][j] - rot_r[i][j]) > FRAME_TOL for i in range(3) for j in range(3)):
            skip("frames not mirrored")
            continue
        fields = _differ(left, right)
        if fields:
            differ.append({"left": left_name, "right": right_name, "axis": AXES[axis], "fields": fields})
            continue
        judged += 1
        free = PRODUCT_FREE_REL * max(*left.inertia_diag, *right.inertia_diag)
        if _sign_rule_fails(left, right, axis, free) and not _some_symmetry_fits(left, right, free):
            flagged.append({"left": left_name, "right": right_name, "axis": AXES[axis], "fields": ["products"]})
    measured = {"pairs": judged, "flagged": flagged, "differ": differ, "unjudged": unjudged}
    if judged == 0:
        return _result("inertia_mirror", "skipped", measured, threshold, "No left/right link pair placed as mirror images with the same mass and diagonal was found, so mirror symmetry was not checked.")
    if flagged:
        return _result(
            "inertia_mirror",
            "warn",
            measured,
            threshold,
            f"{len(flagged)} left/right pair(s) have the same mass and diagonal but products of inertia that no mirror or turn of one side gives, so one side is likely wrong; check both against the CAD.",
        )
    return _result("inertia_mirror", "pass", measured, threshold, "Every left/right pair placed as mirror images with the same mass and diagonal has products of inertia that fit a mirror or turn of the other side.")


# ------------------------------------------------------------------------------------------------
# inertia_frame

FRAME_SLACK = 1.5  # the stated tensor must pass the bound by this factor before it is judged


def _positive_definite(t) -> bool:
    ixx, iyy, izz, ixy, ixz, iyz = t
    d2 = ixx * iyy - ixy * ixy
    det = ixx * (iyy * izz - iyz * iyz) - ixy * (ixy * izz - iyz * ixz) + ixz * (ixy * iyz - iyy * ixz)
    return ixx > 0.0 and d2 > 0.0 and det > 0.0


def _triangle(t) -> bool:
    a, b, c = sorted(t[:3])
    return a + b >= c


def check_inertia_frame(model: RobotModel, frames: dict | None, boxes: dict | None, mesh_boxes: dict | None = None) -> CheckResult:
    """A tensor no body inside its size box can have about its CoM, that fits once the
    parallel-axis term for the stated CoM offset ``d`` is removed (J_com = J - m (|d|^2 I - d d^T)).

    The bound is one no body inside the box [lo, hi] can pass about its CoM ``c``:
    Ixx <= m ((hi_y - c_y)(c_y - lo_y) + (hi_z - c_z)(c_z - lo_z)), and the same per axis. A link is
    flagged only when its stated tensor passes that bound by 1.5x on some axis, and the corrected
    tensor is inside the bound on every axis, positive definite and obeys the triangle inequality.
    Links that name a mesh with no measured mesh box are not examined (a primitive-only box would
    under-cover them), nor links whose CoM lies outside the box or whose inertial is rotated."""
    threshold = {
        "rule": "stated tensor > 1.5 x the bound about the CoM on some axis, and the tensor about the CoM (parallel-axis term removed) is inside the bound on every axis",
        "source": "bound: no body inside its box exceeds m x (hi - c)(c - lo) summed over the two other axes",
    }
    measured: dict = {"examined": 0, "links": [], "skipped_mesh_unsized": [], "skipped_com_outside": [], "skipped_rotated": []}
    if frames is None:
        return _result("inertia_frame", "skipped", measured, threshold, "The inertia frame is checked on URDF files only, so this file was not checked.")
    boxes = boxes or {}
    mesh_boxes = mesh_boxes or {}
    for name, link in model.links.items():
        mass = _mass(link.mass_kg)
        if not link.has_inertial or mass <= 0.0:
            continue
        if name in frames["names_mesh"] and name not in mesh_boxes:
            measured["skipped_mesh_unsized"].append(name)
            continue
        box = boxes.get(name)
        if box is None:
            continue
        if any(v != 0.0 for v in frames["inertial_rpy"].get(name, (0.0, 0.0, 0.0))):
            measured["skipped_rotated"].append(name)
            continue
        com = tuple(link.com_m) if len(link.com_m) == 3 else (0.0, 0.0, 0.0)
        low, high = box[0], box[1]
        if any(com[i] < low[i] or com[i] > high[i] for i in range(3)):
            measured["skipped_com_outside"].append(name)
            continue
        measured["examined"] += 1
        spread = [(high[i] - com[i]) * (com[i] - low[i]) for i in range(3)]
        bound = [mass * (spread[1] + spread[2]), mass * (spread[0] + spread[2]), mass * (spread[0] + spread[1])]
        stated = [*link.inertia_diag, *link.inertia_offdiag]
        if not any(stated[i] > FRAME_SLACK * bound[i] for i in range(3)):
            continue
        dx, dy, dz = com
        corrected = [
            stated[0] - mass * (dy * dy + dz * dz),
            stated[1] - mass * (dx * dx + dz * dz),
            stated[2] - mass * (dx * dx + dy * dy),
            stated[3] + mass * dx * dy,
            stated[4] + mass * dx * dz,
            stated[5] + mass * dy * dz,
        ]
        if all(corrected[i] <= bound[i] for i in range(3)) and _positive_definite(corrected) and _triangle(corrected):
            measured["links"].append({"link": name, "offset_m": list(com), "stated": stated, "corrected": corrected, "bound": bound})
    if measured["examined"] == 0:
        return _result("inertia_frame", "skipped", measured, threshold, "No link had a positive mass, a known size and its centre of mass inside that size, so the inertia frame was not checked.")
    if measured["links"]:
        return _result(
            "inertia_frame",
            "warn",
            measured,
            threshold,
            f"{len(measured['links'])} link(s) state an inertia too large for their size about the centre of mass that fits once taken about the link origin: the tensor was likely computed about the link origin. Write the tensor about the centre of mass.",
        )
    return _result("inertia_frame", "pass", measured, threshold, "Every examined link's inertia fits its size about its centre of mass.")


# ------------------------------------------------------------------------------------------------
# Running

# ------------------------------------------------------------------------------------------------
# MJCF without all its mesh files (9 Dec 2026). MuJoCo cannot compile such a file, so every row that
# reads the compiled model skips. The XML still states each body's explicit <inertial>, and the
# urdf_vs_mjcf compare reads those from the file (``mjcf_reader``). A body whose mass MuJoCo would
# infer from a geom is not checked, and is named per body. Nothing is guessed.

NOT_CHECKED_MESH = "not checked: mesh missing"
NOT_CHECKED_GEOMS = "not checked: mass inferred from geoms"
NOT_CHECKED_TENSOR = "not checked: inertial has no tensor"
NOT_RUN_NOMESH = "Not run: MuJoCo cannot compile this MJCF without its mesh files, and this row needs the compiled model."
# Tier-1 rows that read the compiled model: they are skipped on an MJCF with missing mesh files.
NOMESH_COMPILED = (
    "mass_nonpositive", "mass_tiny", "inertia_pd", "inertia_triangle", "inertia_units", "inertia_zeroish",
    "com_outside", "mesh_scale", "axis_invalid", "limits", "effort_velocity", "tree", "total_mass",
)


def mjcf_missing_meshes(path: str | Path) -> list[str]:
    """Mesh files the MJCF names that are not on disk, as the file writes them (sorted). Empty when
    every file is present, when the XML does not read, and when the file uses an element the reader
    does not follow (``<include>`` and the like): such a file is not judged here."""
    from robocad_check._vendor import mjcf_reader

    if not _is_mjcf(path):
        return []
    doc = mjcf_reader.read_mjcf(path)
    if doc.error or doc.unsupported:
        return []
    missing: set[str] = set()
    for asset in doc.meshes.values():
        file = asset.get("file")
        if not file:
            continue
        where = mjcf_reader.mesh_path(path, doc, file)
        if where is not None and not where.is_file():
            missing.add(file)
    return sorted(missing)


def mjcf_stated_model(path: str | Path) -> tuple[RobotModel, dict[str, str]]:
    """The MJCF's bodies as the file states them, with no compile. A body with an explicit
    ``<inertial>`` keeps its stated mass, centre and principal moments (MuJoCo uses these as written).
    A body with no ``<inertial>`` and a geom that carries mass has its mass inferred by MuJoCo, so it
    is left out of the model and named in the second value: ``NOT_CHECKED_MESH`` when one of those
    geoms names a mesh file that is not on disk, else ``NOT_CHECKED_GEOMS``. A body with no mass geom
    is massless, as MuJoCo makes it."""
    from robocad_check._vendor import mjcf_reader

    model = RobotModel(format="mjcf")
    doc = mjcf_reader.read_mjcf(path)
    if doc.error:
        model.parse_error = doc.error
        return model, {}
    missing_files = set(mjcf_missing_meshes(path))
    missing_assets = {name for name, asset in doc.meshes.items() if asset.get("file") in missing_files}
    not_checked: dict[str, str] = {}
    for body in doc.bodies[1:]:
        name = doc.body_name(body.index)
        if body.inertial is not None:
            tensor = mjcf_reader.body_inertia(body)
            if tensor is None:
                not_checked[name] = NOT_CHECKED_TENSOR
                continue
            pos = body.inertial["pos"] or (0.0, 0.0, 0.0)
            model.links[name] = ModelLink(
                name=name,
                mass_kg=float(body.inertial["mass"]),
                com_m=tuple(float(v) for v in pos),
                inertia_diag=tuple(float(v) for v in tensor),
                has_inertial=True,
                stated_mass=True,
            )
            continue
        massive = [g for g in body.geoms if g.has_mass]
        if not massive:
            model.links[name] = ModelLink(name=name)
            continue
        if any(g.type == "mesh" and g.mesh in missing_assets for g in massive):
            not_checked[name] = NOT_CHECKED_MESH
        else:
            not_checked[name] = NOT_CHECKED_GEOMS
    return model, not_checked


# ------------------------------------------------------------------------------------------------
# A single MJCF without all its mesh files (10 Dec 2026). Before this every physics row skipped. The
# rows now run on the model the file states, read the way ``load_mjcf`` reads MuJoCo's compiled model
# (the site's ``toParsedModel``): every body, mass / centre / principal moments from its explicit
# ``<inertial>``, every joint with its stated axis and range. Mass and inertia rows leave out the
# bodies MuJoCo would infer a mass for, and name them; rows that compare against mesh sizes do not run.

NOT_RUN_SIZES = "Not run: mesh files are missing, so the mesh sizes this row compares against are not known."
NOMESH_SIZED = ("inertia_units", "com_outside", "mesh_scale")
_KIND = {"hinge": "revolute", "slide": "prismatic", "ball": "ball", "free": "floating"}


def stated_robot_model(doc) -> tuple[RobotModel, dict[str, float]]:
    """(model, starts): the neutral model of an ``mjcf_reader`` document with no compile, every body
    in, and each hinge / slide joint's start value (MuJoCo's ``qpos0`` is the joint's ``ref``)."""
    from robocad_check._vendor import mjcf_reader

    model = RobotModel(format="mjcf")
    if doc.error:
        model.parse_error = doc.error
        return model, {}
    for body in doc.bodies[1:]:
        name = doc.body_name(body.index)
        inertia = mjcf_reader.body_inertia(body) or (0.0, 0.0, 0.0)
        pos = body.inertial["pos"] if body.inertial is not None and body.inertial["pos"] else (0.0, 0.0, 0.0)
        model.links[name] = ModelLink(
            name=name,
            mass_kg=float(body.inertial["mass"]) if body.inertial is not None else 0.0,
            com_m=tuple(float(v) for v in pos),
            inertia_diag=tuple(float(v) for v in inertia),
            has_inertial=True,  # load_mjcf: every compiled body has an inertial
            stated_mass=True,
        )
    starts: dict[str, float] = {}
    index = 0
    for body in doc.bodies[1:]:
        parent = doc.bodies[body.parent]
        for joint in body.joints:
            name = joint.name or f"joint_{index}"
            model.joints.append(ModelJoint(
                name=name,
                kind=_KIND.get(joint.type, "fixed"),
                parent="world" if parent.index == 0 else parent.name,
                child=body.name,
                axis=tuple(joint.axis),
                lower=joint.range[0] if joint.limited else None,
                upper=joint.range[1] if joint.limited else None,
            ))
            if joint.type in ("hinge", "slide"):
                starts[name] = float(joint.ref)
            index += 1
    return model, starts


def stated_structure(doc) -> dict:
    """``model_checks_v2.mjcf_structure`` read from the file: parents, top-level and welded bodies."""
    from robocad_check._vendor import mjcf_reader

    return {
        "parents": {doc.body_name(b.index): doc.body_name(b.parent) if b.parent else "world" for b in doc.bodies[1:]},
        "top": [doc.body_name(b.index) for b in doc.bodies[1:] if b.parent == 0],
        "welded": mjcf_reader.welded_bodies(doc),
        "static": [doc.body_name(b.index) for b in doc.bodies[1:] if b.parent == 0 and not b.joints],
        "world": "world",
    }


NOT_RUN_INFERRED = "Not run: no body states its inertial, and MuJoCo would infer every mass from mesh files that are missing or from geoms."


def not_checked_note(row: dict, not_checked: dict[str, str], *, examined: int | None = None) -> dict:
    """A row run without the not-checked bodies lists them in ``measured`` and in its sentence. With
    ``examined`` 0 (every body not checked) the row did not run: it is skipped, never a pass."""
    if not not_checked:
        return row
    if examined == 0:
        measured = {"not_checked": [{"body": name, "note": not_checked[name]} for name in sorted(not_checked)]}
        return {**row, "status": "skipped", "measured": measured, "explanation": NOT_RUN_INFERRED}
    listed = "; ".join(f"{name}: {not_checked[name]}" for name in sorted(not_checked))
    measured = {**row["measured"], "not_checked": [{"body": name, "note": not_checked[name]} for name in sorted(not_checked)]}
    return {**row, "measured": measured, "explanation": f"{row['explanation']} Not checked, {len(not_checked)} body(ies): {listed}."}


# ------------------------------------------------------------------------------------------------
# urdf_vs_mjcf with each tensor in its link frame (10 Dec 2026)
#
# The frozen row compares the URDF's ixx/iyy/izz with the MJCF's diaginertia term by term. An MJCF
# exported from the same URDF states principal moments in a turned frame (``quat``), so the numbers
# match only after the turn: Go2W hip and thigh (unitree_ros#157) were flagged with the same tensor.
# This rule compares what a simulator sees: both tensors in the link frame.

INERTIA_RULE = "principal moments within 2% each, and the tensor in the link frame within 2% of its largest moment, term by term"
ZERO_TENSOR = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def rotate_tensor(full, rotation) -> tuple[float, float, float, float, float, float]:
    """R J R^T for J given as (Ixx, Iyy, Izz, Ixy, Ixz, Iyz)."""
    ixx, iyy, izz, ixy, ixz, iyz = full
    j = [[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]]
    t = [[sum(rotation[i][k] * j[k][l] * rotation[m][l] for k in range(3) for l in range(3)) for m in range(3)] for i in range(3)]
    return (t[0][0], t[1][1], t[2][2], t[0][1], t[0][2], t[1][2])


def urdf_tensors(path: str | Path, model: RobotModel) -> dict[str, tuple]:
    """Per URDF link, its tensor in the link frame: the file's six terms turned by the inertial
    ``rpy``. A link with no ``<inertial>`` gives zeros (the frozen reader's reading)."""
    frames = urdf_frames(path) or {"inertial_rpy": {}}
    out: dict[str, tuple] = {}
    for name, link in model.links.items():
        full = (*link.inertia_diag, *link.inertia_offdiag)
        out[name] = rotate_tensor(full, _rotation(frames["inertial_rpy"].get(name, (0.0, 0.0, 0.0))))
    return out


def mjcf_compiled_tensors(path: str | Path) -> dict[str, tuple] | None:
    """Per MJCF body (``load_mjcf`` names), MuJoCo's compiled tensor in the body frame:
    R(body_iquat) diag(body_inertia) R^T. None when MuJoCo cannot load the file."""
    from robocad_check._vendor import mjcf_reader

    try:
        import mujoco

        mj = mujoco.MjModel.from_xml_path(str(path))
    except Exception:
        return None
    out: dict[str, tuple] = {}
    for index in range(1, mj.nbody):
        name = mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_BODY, index) or f"body_{index}"
        quat = tuple(float(v) for v in mj.body_iquat[index])
        out[name] = mjcf_reader.tensor_in_frame(tuple(float(v) for v in mj.body_inertia[index]), quat)
    return out


def mjcf_stated_tensors(path: str | Path, *, explicit_only: bool = False) -> dict[str, tuple]:
    """Per MJCF body with an explicit ``<inertial>``, its stated tensor in the body frame
    (``mjcf_reader.body_tensor``); other bodies give zeros, or are left out with ``explicit_only``."""
    from robocad_check._vendor import mjcf_reader

    doc = mjcf_reader.read_mjcf(path)
    if doc.error:
        return {}
    out: dict[str, tuple] = {}
    for body in doc.bodies[1:]:
        tensor = mjcf_reader.body_tensor(body)
        if tensor is not None or not explicit_only:
            out[doc.body_name(body.index)] = tensor or ZERO_TENSOR
    return out


def ascending_moments(full) -> tuple[float, float, float]:
    from robocad_check._vendor import mjcf_reader

    return tuple(sorted(mjcf_reader.principal_moments(full)))


def inertia_difference(left, right) -> dict | None:
    """The ``urdf_vs_mjcf`` inertia finding for two link-frame tensors, or None when they agree:
    ``inertia`` (principal moments, smallest first) when a moment differs by more than 2%, else
    ``inertia_axes`` (the six terms) when a term differs by more than 2% of the larger tensor's
    largest moment (same moments, turned differently)."""
    a, b = ascending_moments(left), ascending_moments(right)
    if any(abs(x - y) > 0.02 * max(abs(x), abs(y), 1e-12) for x, y in zip(a, b)):
        return {"field": "inertia", "urdf": list(a), "mjcf": list(b)}
    scale = max(abs(a[2]), abs(b[2]), 1e-12)
    if any(abs(x - y) > 0.02 * scale for x, y in zip(left, right)):
        return {"field": "inertia_axes", "urdf": list(left), "mjcf": list(right)}
    return None


def check_urdf_vs_mjcf_tensors(urdf: RobotModel, urdf_t: dict, mjcf: RobotModel, mjcf_t: dict) -> CheckResult:
    """``urdf_vs_mjcf``: mass and CoM as the frozen rule judges them, inertia by ``inertia_difference``."""
    threshold = {"rule": "within 2% per link", "inertia": INERTIA_RULE}
    if urdf.parse_error or mjcf.parse_error:
        return _result("urdf_vs_mjcf", "skipped", {}, {"rule": "per-link mass/COM/inertia within 2%"}, "One of the two files did not parse, so no comparison ran.")
    differences = []
    for name in sorted(set(urdf.links) & set(mjcf.links)):
        a, b = urdf.links[name], mjcf.links[name]
        scale = max(abs(a.mass_kg), abs(b.mass_kg), 1e-12)
        if abs(a.mass_kg - b.mass_kg) / scale > 0.02:
            differences.append({"link": name, "field": "mass", "urdf": a.mass_kg, "mjcf": b.mass_kg})
        if any(abs(l - r) > 0.02 * max(abs(l), abs(r), 1e-6) + 1e-6 for l, r in zip(a.com_m, b.com_m)):
            differences.append({"link": name, "field": "com", "urdf": a.com_m, "mjcf": b.com_m})
        found = inertia_difference(urdf_t.get(name, ZERO_TENSOR), mjcf_t.get(name, ZERO_TENSOR))
        if found is not None:
            differences.append({"link": name, **found})
    status = "warn" if differences else "pass"
    return _result("urdf_vs_mjcf", status, {"differences": differences}, threshold, "URDF and MJCF disagree above 2%" if differences else "URDF and MJCF agree within 2% per link.")


# Lumped, tree-matched compare (10 Dec 2026, second pass). The rule above pairs links by name only:
# Go2W (unitree_ros#157) names the wheel FL_foot in the URDF and FL_wheel_link in the MJCF, and the
# URDF hangs a fixed FL_foot_motor (0.646 kg) under the calf, so the wheel mass (0.520 vs 0.980 kg)
# and the calf/motor split were never compared. Here both files are read as a simulator reads them:
# every fixed-joint child (URDF ``fixed``, MJCF body with no joint) is lumped into its moving parent
# (mass summed, centre of mass combined, tensor moved to the combined centre by the parallel-axis
# rule, all in the parent frame; MuJoCo's ``fusestatic`` gives the same numbers). Groups are then
# paired down the tree from the root: same link name first, then same joint name
# (``model_checks_joints.name_key``), then the one moving child left on each side with the same kind
# of joint. More than one left on a side is ambiguous: that subtree is not compared, and named. The
# whole-robot mass is compared too. ``RoboCAD-web/src/checks/lumped.ts`` is the mirror.

LUMP_KINDS = {"revolute": "rotary", "continuous": "rotary", "prismatic": "linear", "hinge": "rotary", "slide": "linear"}


def _compose(a, b):
    """(R, p) of b's frame in a's parent frame, given a = (R1, p1) and b = (R2, p2) relative to a."""
    (r1, p1), (r2, p2) = a, b
    return _matmul(r1, r2), tuple(sum(r1[i][k] * p2[k] for k in range(3)) + p1[i] for i in range(3))


_IDENTITY = ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], (0.0, 0.0, 0.0))


def urdf_tree(path: str | Path, model: RobotModel) -> dict[str, dict] | None:
    """Per URDF link: ``parent`` (None at a root), ``joints`` (the joint names into it), ``kind``
    (``fixed``, ``rotary``, ``linear`` or ``other``) and ``frame`` ((R, p) in the parent link frame)."""
    frames = urdf_frames(path)
    if frames is None or model.parse_error:
        return None
    origin = {item["child"]: item for item in frames["joints"]}
    tree = {name: {"parent": None, "joints": [], "kind": "fixed", "frame": _IDENTITY} for name in model.links}
    for joint in model.joints:
        if joint.child not in tree:
            continue
        item = origin.get(joint.child)
        frame = (_rotation(item["rpy"]), tuple(item["xyz"])) if item else _IDENTITY
        kind = "fixed" if joint.kind == "fixed" else LUMP_KINDS.get(joint.kind, "other")
        tree[joint.child] = {"parent": joint.parent if joint.parent in tree else None, "joints": [joint.name], "kind": kind, "frame": frame}
    for name in tree:  # a loop of joints has no root to lump into: the name-only rule stands
        seen = {name}
        node = tree[name]["parent"]
        while node is not None:
            if node in seen:
                return None
            seen.add(node)
            node = tree[node]["parent"]
    return tree


def mjcf_tree(path: str | Path) -> dict[str, dict] | None:
    """Per MJCF body (``load_mjcf`` names), as ``urdf_tree``: a body with no joint is ``fixed`` (welded
    to its parent; a top-level one to the world), a free joint is ``other``."""
    from robocad_check._vendor import mjcf_reader

    doc = mjcf_reader.read_mjcf(path)
    if doc.error or doc.unsupported:
        return None
    tree: dict[str, dict] = {}
    index = 0
    if len({doc.body_name(body.index) for body in doc.bodies[1:]}) != len(doc.bodies) - 1:
        return None  # repeated body names (MuJoCo refuses them): no tree to walk by name
    for body in doc.bodies[1:]:
        names = []
        for joint in body.joints:
            names.append(joint.name or f"joint_{index}")
            index += 1
        kinds = {LUMP_KINDS.get(joint.type, "other") for joint in body.joints}
        kind = "fixed" if not body.joints else (kinds.pop() if len(kinds) == 1 else "other")
        tree[doc.body_name(body.index)] = {
            "parent": None if body.parent == 0 else doc.body_name(body.parent),
            "joints": names, "kind": kind,
            "frame": (mjcf_reader.quat_to_mat(body.quat), tuple(float(v) for v in body.pos)),
        }
    return tree


def lump_groups(tree: dict[str, dict], links: dict[str, ModelLink], tensors: dict[str, tuple], skip=frozenset()) -> dict[str, dict]:
    """Per moving link (a root, or a link whose joint moves): ``members`` (the link, then the fixed
    links lumped into it, in file order), ``mass``, ``com`` and ``tensor`` (about the combined centre)
    in its frame, ``children`` (the moving links under it), ``joints``, ``kind``, and ``unchecked``
    (a member in ``skip``: its mass is not known)."""
    def head(name: str) -> str:
        seen = {name}
        while tree[name]["kind"] == "fixed" and tree[name]["parent"] is not None:
            name = tree[name]["parent"]
            if name in seen:  # the tree builders refuse loops; this guard keeps a bad tree from spinning
                raise ValueError("loop in the link tree")
            seen.add(name)
        return name

    groups: dict[str, dict] = {}
    relative: dict[str, tuple] = {}
    for name in tree:
        h = head(name)
        group = groups.setdefault(h, {"members": [], "parts": [], "children": [], "joints": tree[h]["joints"], "kind": tree[h]["kind"], "unchecked": False})
        group["members"].append(name)
    for name in tree:
        h = head(name)
        if name == h:
            relative[name] = _IDENTITY
        if tree[name]["parent"] is not None and head(tree[name]["parent"]) != h:
            groups[head(tree[name]["parent"])]["children"].append(h)
    for h, group in groups.items():
        group["members"].sort(key=lambda n: (n != h, list(tree).index(n)))
        for name in group["members"]:
            if name not in relative:
                chain = []
                node = name
                while node != h:
                    chain.append(node)
                    node = tree[node]["parent"]
                frame = _IDENTITY
                for node in reversed(chain):
                    frame = _compose(frame, tree[node]["frame"])
                relative[name] = frame
            if name in skip:
                group["unchecked"] = True
                continue
            link = links.get(name)
            if link is not None:
                group["parts"].append((name, link.mass_kg, link.com_m, tensors.get(name, ZERO_TENSOR), relative[name]))
    for h, group in groups.items():
        massive = [part for part in group["parts"] if part[1] > 0.0]
        if not massive or (len(massive) == 1 and massive[0][0] == h):
            own = next((part for part in group["parts"] if part[0] == h), None)
            group["mass"] = own[1] if own else 0.0
            group["com"] = tuple(own[2]) if own else (0.0, 0.0, 0.0)
            group["tensor"] = tuple(own[3]) if own else ZERO_TENSOR
            group["lumped"] = []
            continue
        total = sum(part[1] for part in massive)
        centres = []
        for _, mass, com, _, (r, p) in massive:
            centres.append(tuple(sum(r[i][k] * com[k] for k in range(3)) + p[i] for i in range(3)))
        com = tuple(sum(part[1] * c[i] for part, c in zip(massive, centres)) / total for i in range(3))
        j = [0.0] * 6
        for (_, mass, _, tensor, (r, _)), c in zip(massive, centres):
            turned = rotate_tensor(tensor, r)
            d = [c[i] - com[i] for i in range(3)]
            dd = d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
            shift = (mass * (dd - d[0] * d[0]), mass * (dd - d[1] * d[1]), mass * (dd - d[2] * d[2]), -mass * d[0] * d[1], -mass * d[0] * d[2], -mass * d[1] * d[2])
            j = [j[k] + turned[k] + shift[k] for k in range(6)]
        group["mass"], group["com"], group["tensor"] = total, com, tuple(j)
        group["lumped"] = [part[0] for part in massive if part[0] != h]
    return groups


def _member_names(group: dict) -> list[str]:
    return group["members"]


def match_groups(left: dict[str, dict], right: dict[str, dict]) -> tuple[list[tuple[str, str, str]], list[dict], list[str], list[str]] | None:
    """Pairs (URDF head, MJCF head, how) down the two trees from their roots; ``how`` is ``name``,
    ``joint`` or ``position``. Also the ambiguous sets (not compared) and the groups found on one side
    only. None when the roots do not pair (more than one top-level group, none named alike)."""
    from robocad_check._vendor.model_checks_joints import match_joints, name_key

    roots_l = [h for h in left if not any(h in g["children"] for g in left.values())]
    roots_r = [h for h in right if not any(h in g["children"] for g in right.values())]
    if len(roots_l) == 1 and len(roots_r) == 1:
        start = [(roots_l[0], roots_r[0], "root")]
    else:
        start = [(a, b, "name") for a, b in _pair_by_name(roots_l, roots_r, left, right)]
        if not start:
            return None
    pairs: list[tuple[str, str, str]] = []
    ambiguous: list[dict] = []
    only_l: list[str] = []
    only_r: list[str] = []
    queue = list(start)
    while queue:
        a, b, how = queue.pop(0)
        pairs.append((a, b, how))
        rest_l, rest_r = list(left[a]["children"]), list(right[b]["children"])
        found = [(x, y, "name") for x, y in _pair_by_name(rest_l, rest_r, left, right)]
        rest_l = [x for x in rest_l if x not in {p[0] for p in found}]
        rest_r = [y for y in rest_r if y not in {p[1] for p in found}]
        joint_l = {j: x for x in rest_l for j in left[x]["joints"]}
        joint_r = {j: y for y in rest_r for j in right[y]["joints"]}
        by_joint, _ = match_joints(list(joint_l), list(joint_r))
        seen_l: dict[str, set] = {}
        for jl, jr in by_joint:
            seen_l.setdefault(joint_l[jl], set()).add(joint_r[jr])
        seen_r: dict[str, set] = {}
        for x, ys in seen_l.items():
            for y in ys:
                seen_r.setdefault(y, set()).add(x)
        for x, ys in sorted(seen_l.items()):
            y = next(iter(ys))
            if len(ys) == 1 and len(seen_r[y]) == 1:
                found.append((x, y, "joint"))
        rest_l = [x for x in rest_l if x not in {p[0] for p in found}]
        rest_r = [y for y in rest_r if y not in {p[1] for p in found}]
        if len(rest_l) == 1 and len(rest_r) == 1 and left[rest_l[0]]["kind"] == right[rest_r[0]]["kind"]:
            found.append((rest_l[0], rest_r[0], "position"))
            rest_l, rest_r = [], []
        if rest_l and rest_r:
            ambiguous.append({"under": a, "urdf": sorted(rest_l), "mjcf": sorted(rest_r)})
        else:
            only_l.extend(rest_l)
            only_r.extend(rest_r)
        queue.extend(found)
    return pairs, ambiguous, sorted(only_l), sorted(only_r)


def _pair_by_name(rest_l: list[str], rest_r: list[str], left: dict, right: dict) -> list[tuple[str, str]]:
    """Groups sharing a member link name, exactly, else by ``name_key``; one to one only."""
    from robocad_check._vendor.model_checks_joints import name_key

    out: list[tuple[str, str]] = []
    for key in (lambda n: n, name_key):
        names_l = {x: {key(n) for n in left[x]["members"]} for x in rest_l if x not in {p[0] for p in out}}
        names_r = {y: {key(n) for n in right[y]["members"]} for y in rest_r if y not in {p[1] for p in out}}
        for x, keys in names_l.items():
            hits = [y for y, other in names_r.items() if keys & other]
            if len(hits) == 1 and [z for z, mine in names_l.items() if mine & names_r[hits[0]]] == [x]:
                out.append((x, hits[0]))
    return out


def _group_label(group: dict, head: str) -> str:
    return " + ".join([head, *group["lumped"]]) if group["lumped"] else head


def check_lumped_compare(
    urdf_tree_: dict, urdf_links: dict, urdf_t: dict,
    mjcf_tree_: dict, mjcf_links: dict, mjcf_t: dict, not_checked: dict[str, str] | None = None, inferred: list[str] | None = None,
) -> dict | None:
    """``urdf_vs_mjcf`` on lumped groups paired down the tree (see above), or None when the roots do
    not pair (the name-only rule stands). ``measured``: ``differences`` (each names ``link``, and
    ``mjcf_link`` when the MJCF names it otherwise; a whole-robot mass difference has ``link``
    ``(whole robot)``; not compared when a body takes its mass from geoms), ``total_mass``, ``lumped`` (per side, the groups that took in a link with
    mass), ``matched`` (pairs found by joint or position), ``ambiguous``, ``one_side``, ``compared_links``."""
    not_checked = not_checked or {}
    left = lump_groups(urdf_tree_, urdf_links, urdf_t)
    right = lump_groups(mjcf_tree_, mjcf_links, mjcf_t, skip=frozenset(not_checked))
    matched = match_groups(left, right)
    if matched is None:
        return None
    pairs, ambiguous, only_l, only_r = matched
    differences: list[dict] = []
    total_l = sum(link.mass_kg for link in urdf_links.values())
    # the MJCF total is compared only when every body states its mass (no body takes it from geoms)
    total_r = None if not_checked or inferred else sum(link.mass_kg for link in mjcf_links.values())
    if total_r is not None and abs(total_l - total_r) / max(abs(total_l), abs(total_r), 1e-12) > 0.02:
        differences.append({"link": "(whole robot)", "field": "total_mass", "urdf": total_l, "mjcf": total_r})
    compared = 0
    unchecked: list[str] = []
    for a, b, _ in sorted(pairs, key=lambda p: p[0]):
        ga, gb = left[a], right[b]
        if gb["unchecked"]:
            unchecked.append(b)
            continue
        compared += 1
        named = {"link": a}
        if b != a:
            named["mjcf_link"] = b
        if ga["lumped"]:
            named["urdf_lumped"] = list(ga["lumped"])
        if gb["lumped"]:
            named["mjcf_lumped"] = list(gb["lumped"])
        ma, mb = ga["mass"], gb["mass"]
        if abs(ma - mb) / max(abs(ma), abs(mb), 1e-12) > 0.02:
            differences.append({**named, "field": "mass", "urdf": ma, "mjcf": mb})
        ca, cb = ga["com"], gb["com"]
        if any(abs(l - r) > 0.02 * max(abs(l), abs(r), 1e-6) + 1e-6 for l, r in zip(ca, cb)):
            differences.append({**named, "field": "com", "urdf": ca, "mjcf": cb})
        found = inertia_difference(ga["tensor"], gb["tensor"])
        if found is not None:
            differences.append({**named, **found})
    lumped = {
        "urdf": {h: _group_label(g, h) for h, g in sorted(left.items()) if g["lumped"]},
        "mjcf": {h: _group_label(g, h) for h, g in sorted(right.items()) if g["lumped"]},
    }
    renamed = [{"urdf": a, "mjcf": b, "by": how} for a, b, how in sorted(pairs) if how in ("joint", "position") and a != b]
    measured = {
        "differences": differences,
        "total_mass": {"urdf": total_l, "mjcf": total_r},
        "compared_links": compared,
        "lumped": lumped,
        "matched": renamed,
        "ambiguous": ambiguous,
        "one_side": {"urdf": only_l, "mjcf": only_r},
        "not_checked": [{"body": name, "note": not_checked[name]} for name in sorted(not_checked)],
    }
    threshold = {"rule": "within 2% per link, fixed links lumped into their moving parent, links paired down the tree", "inertia": INERTIA_RULE}
    if compared == 0:
        return {"id": "urdf_vs_mjcf", "status": "skipped", "measured": measured, "threshold": threshold,
                "explanation": "No link pairs between the two trees with a stated mass, so no comparison ran."}
    text = "URDF and MJCF disagree above 2%" if differences else "URDF and MJCF agree within 2% per link."
    notes = []
    groups = [*lumped["urdf"].values(), *(f"{v} (MJCF)" for v in lumped["mjcf"].values())]
    if groups:
        notes.append(f"Fixed links lumped into their moving parent: {'; '.join(groups)}.")
    if renamed:
        notes.append("Paired by place in the tree: " + "; ".join(f"{item['urdf']} = {item['mjcf']} (MJCF)" for item in renamed) + ".")
    if ambiguous:
        notes.append("Not compared, more than one way to pair: " + "; ".join(f"under {item['under']}, {', '.join(item['urdf'])} vs {', '.join(item['mjcf'])} (MJCF)" for item in ambiguous) + ".")
    if only_l or only_r:
        notes.append(f"In one file only: {len(only_l)} URDF link(s), {len(only_r)} MJCF body(ies).")
    if not_checked:
        listed = "; ".join(f"{name}: {not_checked[name]}" for name in sorted(not_checked))
        notes.append(f"Not checked, {len(not_checked)} body(ies): {listed}.")
    return {"id": "urdf_vs_mjcf", "status": "warn" if differences else "pass", "measured": measured, "threshold": threshold,
            "explanation": " ".join([text, *notes])}


def _lumped_row(urdf_path, urdf: RobotModel, urdf_t: dict, mjcf_path, mjcf_links: dict, mjcf_t: dict, not_checked: dict | None = None) -> dict | None:
    from robocad_check._vendor import mjcf_reader

    left, right = urdf_tree(urdf_path, urdf), mjcf_tree(mjcf_path)
    if left is None or right is None:
        return None
    inferred = mjcf_reader.inferred_mass_bodies(mjcf_reader.read_mjcf(mjcf_path))
    try:
        return check_lumped_compare(left, urdf.links, urdf_t, right, mjcf_links, mjcf_t, not_checked, inferred)
    except ValueError:
        return None


def compiled_compare_row(row: dict, path: str | Path, compare_path: str | Path) -> dict:
    """The frozen ``urdf_vs_mjcf`` row of a URDF / MJCF pair that compiles, judged again with each
    tensor in its link frame. A changed row keeps the frozen verdict in ``tier1_status``; a skipped
    row (a file the frozen rule could not read) stays as it is."""
    if row["status"] == "skipped":
        return row
    urdf_path, mjcf_path = (compare_path, path) if _is_mjcf(path) else (path, compare_path)
    urdf, mjcf = load_urdf(urdf_path), load_mjcf(mjcf_path)
    compiled = mjcf_compiled_tensors(mjcf_path)
    if urdf.parse_error or mjcf.parse_error or compiled is None:
        return row
    # MuJoCo uses an explicit <inertial> as written: read it from the file (the site reads the same
    # numbers), and take MuJoCo's tensor only for a body whose inertia it infers from geoms.
    mjcf_t = {**compiled, **mjcf_stated_tensors(mjcf_path, explicit_only=True)}
    urdf_t = urdf_tensors(urdf_path, urdf)
    lumped = _lumped_row(urdf_path, urdf, urdf_t, mjcf_path, mjcf.links, mjcf_t)
    if lumped is not None:
        result = _result(lumped["id"], lumped["status"], lumped["measured"], lumped["threshold"], lumped["explanation"])
    else:
        # the name-only rule: with no link named in both files it would "agree" on nothing (24 Dec 2026)
        result = check_urdf_vs_mjcf_tensors(urdf, urdf_t, mjcf, mjcf_t)
        common = len(set(urdf.links) & set(mjcf.links))
        counted = {**result.measured, "compared_links": common}
        if common:
            result = _result(result.id, result.status, counted, result.threshold, result.explanation)
        else:
            result = _result(result.id, "skipped", counted, result.threshold, "No link is named in both files, so no comparison ran.")
    measured = dict(result.measured)
    # compared as JSON (a tuple and a list of the same numbers are the same finding), as the site compares
    if result.status != row["status"] or json.dumps(result.measured) != json.dumps(row["measured"]):
        measured["tier1_status"] = row["status"]
    return {"id": result.id, "status": result.status, "measured": measured, "threshold": result.threshold, "explanation": result.explanation}


def same_format_row(row: dict, path: str | Path, compare_path: str | Path) -> dict:
    """The frozen ``urdf_vs_mjcf`` row when both files are URDF, or both MJCF: it holds links of one name against
    each other. The row says how many there were; with none it is skipped, where the frozen rule says they agree
    (24 Dec 2026: two URDFs with no link in common passed)."""
    if row["status"] == "skipped":
        return row
    load = load_mjcf if _is_mjcf(path) else load_urdf
    common = len(set(load(path).links) & set(load(compare_path).links))
    if not common:
        status, text = "skipped", "No link is named in both files, so no comparison ran."
    elif row["measured"].get("differences"):
        status, text = row["status"], f"The two files disagree above 2% on the {common} link(s) named in both."
    else:
        status, text = row["status"], f"The two files agree within 2% on the {common} link(s) named in both."
    return {**row, "status": status, "measured": {**row["measured"], "compared_links": common}, "explanation": text}


def check_urdf_vs_stated_mjcf(urdf: RobotModel, mjcf: RobotModel, not_checked: dict[str, str], urdf_t: dict | None = None, mjcf_t: dict | None = None) -> CheckResult:
    """``urdf_vs_mjcf`` on the stated MJCF (``check_urdf_vs_mjcf_tensors``) with the not-checked
    bodies left out. The row names every body it did not check, and counts the links it compared;
    when none could be compared it is skipped, never a pass."""
    trimmed = RobotModel(format="mjcf", links={k: v for k, v in mjcf.links.items() if k not in not_checked}, parse_error=mjcf.parse_error)
    result = check_urdf_vs_mjcf_tensors(urdf, urdf_t or {}, trimmed, mjcf_t or {})
    compared = sorted(set(urdf.links) & set(trimmed.links))
    measured = dict(result.measured)
    measured["compared_links"] = len(compared)
    measured["not_checked"] = [{"body": name, "note": not_checked[name]} for name in sorted(not_checked)]
    status, explanation = result.status, result.explanation
    if not urdf.parse_error and not mjcf.parse_error and not compared:
        status, explanation = "skipped", "No link is named in both files with a stated mass, so no comparison ran."
    if not_checked and status != "skipped":
        listed = "; ".join(f"{name}: {not_checked[name]}" for name in sorted(not_checked))
        explanation = f"{explanation} Not checked, {len(not_checked)} body(ies): {listed}."
    return _result("urdf_vs_mjcf", status, measured, result.threshold, explanation)


def _stated_compare_row(path: str | Path, compare_path: str | Path) -> dict:
    """``urdf_vs_mjcf`` for a URDF and an MJCF of which the MJCF has missing meshes."""
    urdf_path, mjcf_path = (compare_path, path) if _is_mjcf(path) else (path, compare_path)
    mjcf, not_checked = mjcf_stated_model(mjcf_path)
    urdf = load_urdf(urdf_path)
    if not urdf.parse_error and not mjcf.parse_error:
        lumped = _lumped_row(urdf_path, urdf, urdf_tensors(urdf_path, urdf), mjcf_path, mjcf.links, mjcf_stated_tensors(mjcf_path), not_checked)
        if lumped is not None:
            return lumped
    result = check_urdf_vs_stated_mjcf(urdf, mjcf, not_checked, urdf_tensors(urdf_path, urdf), mjcf_stated_tensors(mjcf_path))
    return {"id": result.id, "status": result.status, "measured": result.measured, "threshold": result.threshold, "explanation": result.explanation}


def nomesh_rows(rows: list[dict], path: str | Path, compare_path: str | Path | None = None, stated: dict[str, dict] | None = None) -> list[dict]:
    """Rewrite the frozen Tier-1 rows of a file whose MJCF cannot compile for missing meshes (the file
    at ``path``, or the ``compare_path`` MJCF). Only these change: ``parse`` (warn: the XML reads),
    ``mesh_missing`` (fail, with the files named), the rows that read the compiled model (the row in
    ``stated`` when given, see ``model_checks_v2.stated_tier1_rows``; else skipped with
    ``NOT_RUN_NOMESH``), and ``urdf_vs_mjcf`` (the stated compare). Any other file comes back unchanged."""
    missing = mjcf_missing_meshes(path)
    compare_missing = mjcf_missing_meshes(compare_path) if compare_path is not None else []
    if not missing and not compare_missing:
        return rows
    pair = compare_path is not None and _is_mjcf(path) != _is_mjcf(compare_path)  # only a URDF / MJCF pair has a stated compare
    out: list[dict] = []
    for row in rows:
        rid = row["id"]
        if rid == "parse" and missing:
            out.append({
                "id": rid, "status": "warn", "measured": {"missing_meshes": missing, "compiled": False},
                "threshold": row.get("threshold", {}),
                "explanation": (
                    f"The XML reads, but MuJoCo cannot compile it: {len(missing)} mesh file(s) missing. Rows run on the inertials the file states; bodies whose mass MuJoCo would infer are not checked."
                    if stated is not None
                    else f"The XML reads, but MuJoCo cannot compile it: {len(missing)} mesh file(s) missing. Rows that need the compiled model do not run; explicit inertials are compared."
                ),
            })
        elif rid == "mesh_missing" and missing:
            out.append({
                "id": rid, "status": "fail", "measured": {"missing": missing},
                "threshold": row.get("threshold", {}), "explanation": f"{len(missing)} mesh file(s) referenced but not present.",
            })
        elif rid in NOMESH_COMPILED and missing and stated is not None and rid in stated:
            out.append(stated[rid])
        elif rid in NOMESH_COMPILED and missing:
            out.append({"id": rid, "status": "skipped", "measured": {}, "threshold": row.get("threshold", {}), "explanation": NOT_RUN_NOMESH})
        elif rid == "urdf_vs_mjcf" and pair and (missing or compare_missing):
            out.append(_stated_compare_row(path, compare_path))
        else:
            out.append(row)
    return out


def with_nomesh_note(row: dict) -> dict:
    """A skipped row of a file that cannot compile for missing meshes says why it did not run."""
    if row.get("status") != "skipped":
        return row
    return {**row, "explanation": NOT_RUN_NOMESH}


def run_gaps(
    model: RobotModel,
    *,
    frames: dict | None = None,
    boxes: dict | None = None,
    mesh_boxes: dict | None = None,
    include_off: bool = False,
) -> list[CheckResult]:
    """The rows in ``ORDER`` (and ``OFF`` after them when ``include_off``). ``frames``
    (``urdf_frames``) is None on MJCF."""
    ids = ORDER + (OFF if include_off else ())
    if model.parse_error:
        return [
            _result(check_id, "skipped", {"examined": 0}, {"rule": "file parses"}, "The file did not parse, so this check did not run.")
            for check_id in ids
        ]
    mimic = frozenset(item["name"] for item in (frames or {}).get("joints", []) if item.get("mimic"))
    rows = [check_limits_zero_range(model, mimic), check_inertia_placeholder(model), check_name_chars(model)]
    if include_off:
        rows += [check_inertia_mirror(model, frames), check_inertia_frame(model, frames, boxes, mesh_boxes)]
    return rows


def checks_gaps(
    path: str | Path,
    *,
    mesh_diagonals: dict[str, float] | None = None,
    mesh_boxes: dict | None = None,
    include_off: bool = False,
) -> list[dict]:
    """The website contract for the gap rows: one path in, plain dicts out, in ``ORDER``. Mesh
    bounds are the extra rows' pair (``model_checks_extra.size_boxes``); only the off rows use them."""
    is_mjcf = _is_mjcf(path)
    model = load_mjcf(path) if is_mjcf else load_urdf(path)
    frames = None if is_mjcf else urdf_frames(path)
    boxes = None
    if include_off and not model.parse_error:
        from robocad_check._vendor import model_checks_extra

        boxes, _ = model_checks_extra.size_boxes(path, mesh_diagonals=mesh_diagonals, mesh_boxes=mesh_boxes)
    results = run_gaps(model, frames=frames, boxes=boxes, mesh_boxes=mesh_boxes, include_off=include_off)
    return [
        {"id": r.id, "status": r.status, "measured": r.measured, "threshold": r.threshold, "explanation": r.explanation}
        for r in results
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Checker-gap rows for a URDF or MJCF.")
    parser.add_argument("model")
    parser.add_argument("--package", help="URDF: folder that holds the meshes (package:// root)")
    parser.add_argument("--include-off", action="store_true", help="also run the rows that are switched off")
    args = parser.parse_args(argv)
    diagonals = boxes = None
    if args.package and not _is_mjcf(args.model):
        from robocad_check._vendor import model_checks_extra

        diagonals, boxes = model_checks_extra.mesh_bounds(args.model, args.package)
    json.dump(checks_gaps(args.model, mesh_diagonals=diagonals, mesh_boxes=boxes, include_off=args.include_off), sys.stdout, indent=2)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
