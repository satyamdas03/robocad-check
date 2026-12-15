"""What a finding costs, in one plain sentence: the ``cost`` key on fail and warn rows.

Rules for every sentence here:

* Numbers come from the row's own ``measured`` values (the file's numbers) and one named physical
  law (angular acceleration = torque / inertia, I grows with mass x size squared), never from running a
  simulation. A sentence never says a fix makes a robot better.
* "MuJoCo refuses to load it" is said only where MuJoCo 3.11 was seen refusing that defect, with its
  own error text in quotes (``tests/test_robocad_check_cost.py`` loads each case and checks the text).
* Info and pass rows get no cost. A fail or warn row this module does not know gets ``None``; the
  caller shows nothing rather than a made-up cost.
"""
from __future__ import annotations

import math
from typing import Any, Callable

MINVAL = "mass and inertia of moving bodies must be larger than mjMINVAL"
TRIANGLE = "inertia must satisfy A + B >= C; use 'balanceinertia' to fix"
EIGEN = "inertia must have positive eigenvalues"
AXIS = "axis too small in joint"
RANGE = "range[0] should be smaller than range[1] in joint"
REPEATED = "repeated URDF name"
MISSING_END = "URDF joint parent or child missing"
NO_FILE = "Error opening file"


def _n(value: float) -> str:
    """A ratio or amount people read at a glance: 3 significant figures, no exponent below a million."""
    if not math.isfinite(value):
        return "?"
    if abs(value) >= 1e6:
        return f"{value:.1e}".replace("e+0", "e").replace("e+", "e")
    if abs(value) >= 100:
        return f"{value:,.0f}"
    return f"{value:.3g}"


def _plural(count: int, word: str) -> str:
    return f"{count} {word}" + ("" if count == 1 else "s")


def _worst(items: list[dict], key: str) -> dict | None:
    finite = [i for i in items if isinstance(i.get(key), (int, float)) and math.isfinite(i[key])]
    return max(finite, key=lambda i: i[key]) if finite else None


def _parse(m: dict, fmt: str) -> str:
    if fmt == "mjcf":
        return "MuJoCo cannot load the file as it stands, so every run that uses it stops at load."
    return "A loader cannot read a file it cannot parse, so every run that uses it stops at load."


def _mesh_missing(m: dict, fmt: str) -> str | None:
    missing = len(m.get("missing", []))
    if not missing:
        return None
    return (f"{missing} of {m.get('references', missing)} mesh files are not there. MuJoCo stops at load "
            f"(\"{NO_FILE} ...\"); a loader that skips them leaves those links with no collision shape, "
            "so nothing touches them.")


def _mass_nonpositive(m: dict, fmt: str) -> str:
    count = len(m.get("nonpositive", []))
    return (f"MuJoCo refuses to load a moving body with no mass (\"{MINVAL}\"); "
            f"{_plural(count, 'link')} here.")


def _mass_tiny(m: dict, fmt: str) -> str:
    return ("A link under 1 g spins up fast for any torque (angular acceleration = torque / inertia), "
            "so the time step that keeps it stable gets small or it jitters.")


def _inertia_pd(m: dict, fmt: str) -> str:
    return (f"MuJoCo refuses to load it: \"{EIGEN}\" for a full tensor, \"{MINVAL}\" for a zero or "
            "negative diagonal.")


def _inertia_triangle(m: dict, fmt: str) -> str:
    return (f"MuJoCo refuses to load it (\"{TRIANGLE}\"). balanceinertia makes it load by changing the "
            "inertia, so the part then turns differently from the real one.")


def _inertia_units(m: dict, fmt: str) -> str | None:
    items = [i for i in m.get("outside", []) if isinstance(i.get("ratio"), (int, float)) and i["ratio"] > 0]
    if not items:
        return None
    worst = max(items, key=lambda i: abs(math.log10(i["ratio"])))
    r = worst["ratio"]
    if r > 1:
        return (f"Worst: {worst['link']}'s inertia is {_n(r)} times mass x size squared, more than any solid "
                f"of that mass and size has, so the same torque turns it at least {_n(r)} times slower than "
                "the real part (angular acceleration = torque / inertia).")
    return (f"Worst: {worst['link']}'s inertia is {_n(1 / r)} times below mass x size squared, so the same "
            "torque turns it up to that many times faster than a solid part of that size would "
            "(angular acceleration = torque / inertia).")


def _inertia_zeroish(m: dict, fmt: str) -> str:
    return ("Under 1e-9 kg m2, 1 N m of torque would give over 1e9 rad/s2 (angular acceleration = torque / "
            "inertia). MuJoCo loads it, but the step that stays stable gets very small.")


def _com_outside(m: dict, fmt: str) -> str | None:
    worst = _worst(m.get("outside", []), "outside_m")
    if not worst:
        return None
    mm = worst["outside_m"] * 1000
    return (f"Worst: {worst['link']}'s centre of mass sits {_n(mm)} mm outside its part, so gravity pulls on "
            f"a lever up to {_n(mm)} mm longer than the part allows and the torque to hold that joint "
            f"is off by up to mass x g x {_n(mm)} mm.")


def _mesh_scale(m: dict, fmt: str) -> str | None:
    worst = _worst(m.get("suspects", []), "diagonal_m")
    if not worst:
        return None
    d = worst["diagonal_m"]
    return (f"{worst['link']}'s mesh is {_n(d)} m across. If it is in millimetres the part is 1,000 times too "
            f"big: it collides {_n(d)} m out, and an inertia estimated from it is 1,000,000 times too large "
            "(inertia grows with size squared).")


def _axis_invalid(m: dict, fmt: str) -> str | None:
    if m.get("zero_axis"):
        return f"MuJoCo refuses to load a zero joint axis (\"{AXIS}\")."
    items = [i for i in m.get("not_unit", []) if isinstance(i.get("norm"), (int, float))]
    if not items:
        return None
    worst = max(items, key=lambda i: abs(i["norm"] - 1))
    off = abs(worst["norm"] - 1) * 100
    return (f"{worst['joint']}'s axis has length {_n(worst['norm'])}. MuJoCo rescales it to 1; a tool that "
            f"uses the axis as written is off by {_n(off)}%.")


def _limits(m: dict, fmt: str) -> str | None:
    parts = []
    if m.get("inverted"):
        if fmt == "mjcf":
            parts.append(f"MuJoCo refuses an inverted range (\"{RANGE}\")")
        else:
            parts.append(f"{_plural(len(m['inverted']), 'joint')} with lower above upper")
    if m.get("missing") or m.get("unlimited"):
        n = len(m.get("missing", [])) + len(m.get("unlimited", []))
        parts.append(f"{_plural(n, 'joint')} with no stop turn past where the real joint stops, so a policy "
                     "trained on it can learn poses the robot cannot reach")
    if m.get("placeholder"):
        parts.append(f"{_plural(len(m['placeholder']), 'joint')} at +-3.1416, an exporter default rather "
                     "than the part's stop, so in simulation it turns past where the real joint stops")
    return ("; ".join(parts) + ".") if parts else None


def _effort_velocity(m: dict, fmt: str) -> str:
    return ("With no torque or speed limit the simulator gives any torque the controller asks for, so a "
            "policy trained on it can rely on torque the motor does not have.")


def _tree(m: dict, fmt: str) -> str | None:
    if fmt == "urdf" and m.get("duplicates"):
        return f"MuJoCo refuses to load it (\"{REPEATED}\")."
    if fmt == "urdf" and m.get("unresolved_joint_ends"):
        return f"MuJoCo refuses to load it (\"{MISSING_END}\")."
    if len(m.get("roots", [])) > 1:
        return (f"{len(m['roots'])} separate parts with no joint between them: the file loads as "
                "pieces, not as one robot.")
    if m.get("cycles"):
        return "A loop of links is not a tree: URDF and MJCF loaders cannot build it as written."
    return None


def _inertia_too_large(m: dict, fmt: str) -> str | None:
    worst = _worst(m.get("too_large", []), "ratio")
    if not worst:
        return None
    r = worst["ratio"]
    return (f"Worst: {worst['link']}'s largest inertia is {_n(r)} times the most a solid of its mass and size "
            f"can have, so the same torque turns it at least {_n(r)} times slower than the real part "
            "(angular acceleration = torque / inertia).")


def _inertia_repeated(m: dict, fmt: str) -> str | None:
    worst = _worst(m.get("groups", []), "size_spread")
    if not worst:
        return None
    s = worst["size_spread"]
    return (f"{len(worst.get('links', []))} links share one tensor though their sizes differ {_n(s)} times. "
            f"For parts of like shape inertia grows with size squared ({_n(s * s)} times), so at least one "
            f"of them is off by {_n(s)} times or more.")


def _inertial_missing(m: dict, fmt: str) -> str:
    count = len(m.get("missing", []))
    return (f"{_plural(count, 'moving link')} with no mass stated: each loader picks its own "
            "(measured 9 Dec: PyBullet gives 1 kg, MuJoCo infers one from the shapes), so the same file "
            "moves differently in each simulator.")


def _rest_outside(m: dict, fmt: str) -> str | None:
    best = None
    for item in m.get("outside", []):
        start, lo, hi = item.get("start"), item.get("lower"), item.get("upper")
        if not all(isinstance(v, (int, float)) for v in (start, lo, hi)):
            continue
        over = lo - start if start < lo else start - hi
        if best is None or over > best[1]:
            best = (item.get("joint", "?"), over)
    for key in m.get("keyframes_outside", []):
        for item in key.get("joints", []):
            value, lo, hi = item.get("value"), item.get("lower"), item.get("upper")
            if not all(isinstance(v, (int, float)) for v in (value, lo, hi)):
                continue
            over = lo - value if value < lo else value - hi
            if best is None or over > best[1]:
                best = (item.get("joint", "?"), over)
    if best is None:
        return None
    deg = f" ({_n(math.degrees(best[1]))} degrees if it is a hinge)"
    return (f"Worst: {best[0]} starts {_n(best[1])} past its limit{deg}. On the first step the limit "
            "pushes it back: a jump the real robot never makes, in every episode that starts from this pose.")


def _mass_ratio(m: dict, fmt: str) -> str | None:
    worst = _worst(m.get("pairs", []), "ratio")
    if not worst:
        return None
    return (f"Worst: across {worst['joint']} one side is {_n(worst['ratio'])} times the other's mass. "
            "Ratios this large make the joint hard to solve: the stable step shrinks or the light side jitters.")


def _limits_zero_range(m: dict, fmt: str) -> str | None:
    joints = m.get("joints", [])
    if not joints:
        return None
    return (f"{_plural(len(joints), 'driven joint')} with no range cannot move in simulation, so a policy "
            "gets nothing from that motor.")


def _inertia_placeholder(m: dict, fmt: str) -> str | None:
    impossible = [i for i in m.get("round_placeholder", []) if isinstance(i.get("times_below"), (int, float))]
    if impossible:
        worst = max(impossible, key=lambda i: i["times_below"])
        return (f"Worst: {worst['link']}'s inertia is {_n(worst['times_below'])} times below what even a solid "
                "osmium ball (the densest metal) of its mass can have, so the same torque turns it at least "
                f"{_n(worst['times_below'])} times faster than any real part.")
    if m.get("round_placeholder"):
        return ("A round number on every axis is a typed-in placeholder, so how fast the joint turns for a "
                "given torque (torque / inertia) is set by that guess, not the part.")
    if m.get("zero_mass_tensor"):
        return ("A tensor on a link with no mass does nothing on its own; the mass the loader picks decides "
                "how the link moves.")
    return None


def _name_chars(m: dict, fmt: str) -> str:
    return ("A quote, < or & in a name breaks any tool that writes the name back into XML or a command "
            "line without escaping it.")


def _collision_duplicate(m: dict, fmt: str) -> str | None:
    groups = m.get("duplicates", [])
    if not groups:
        return None
    extra = sum(max(len(g.get("shapes", [])) - 1, 0) for g in groups)
    copies = "1 extra copy" if extra == 1 else f"{extra} extra copies"
    return (f"{copies} of the same collision shape: each copy makes the same contacts again, extra work "
            "every step and stacked contacts the solver has to share force among.")


def _contact_at_rest(m: dict, fmt: str) -> str | None:
    worst = None
    for pose in m.get("poses", []):
        for pair in pose.get("pairs", []):
            if pair.get("thrown") and isinstance(pair.get("speed"), (int, float)):
                if worst is None or pair["speed"] > worst[1]["speed"]:
                    worst = (pose.get("pose", "?"), pair)
    if worst is None:
        return None
    body = " / ".join(worst[1].get("bodies", []))
    return (f"From pose {worst[0]}, MuJoCo throws {body} at {_n(worst[1]['speed'])} m/s in the first steps "
            "(measured in this check), so an episode that starts there begins with a launch, not a stand.")


def _xml_strict(m: dict, fmt: str) -> str:
    return "A strict XML parser stops on this file, so a tool built on one cannot read it at all."


COSTS: dict[str, Callable[[dict, str], str | None]] = {
    "parse": _parse,
    "mesh_missing": _mesh_missing,
    "mass_nonpositive": _mass_nonpositive,
    "mass_tiny": _mass_tiny,
    "inertia_pd": _inertia_pd,
    "inertia_triangle": _inertia_triangle,
    "inertia_units": _inertia_units,
    "inertia_zeroish": _inertia_zeroish,
    "com_outside": _com_outside,
    "mesh_scale": _mesh_scale,
    "axis_invalid": _axis_invalid,
    "limits": _limits,
    "effort_velocity": _effort_velocity,
    "tree": _tree,
    "inertia_too_large": _inertia_too_large,
    "inertia_repeated": _inertia_repeated,
    "inertial_missing": _inertial_missing,
    "rest_outside_limits": _rest_outside,
    "mass_ratio": _mass_ratio,
    "limits_zero_range": _limits_zero_range,
    "inertia_placeholder": _inertia_placeholder,
    "name_chars": _name_chars,
    "collision_duplicate": _collision_duplicate,
    "xml_strict": _xml_strict,
    "contact_at_rest": _contact_at_rest,
    "mesh_path_unsafe": lambda m, fmt: (
        f"{_plural(len(m.get('rejected', [])), 'path')} not read: a path outside the repository (absolute, a drive, "
        "a share, or climbing out) does not exist on another machine, so there the model loads without "
        "those meshes or not at all."),
}


def cost(row: dict[str, Any], fmt: str) -> str | None:
    """The cost sentence for one fail or warn row, or None (info/pass rows, unknown ids, nothing measured)."""
    if row.get("status") not in ("fail", "warn"):
        return None
    fn = COSTS.get(str(row.get("id")))
    if fn is None:
        return None
    measured = row.get("measured")
    try:
        return fn(measured if isinstance(measured, dict) else {}, fmt)
    except (TypeError, ValueError, ZeroDivisionError, KeyError):  # a malformed measured never breaks a report
        return None


def attach(rows: list[dict], fmt: str) -> list[dict]:
    """Add ``cost`` to every fail/warn row that has one (in place; returns the list)."""
    for row in rows:
        sentence = cost(row, fmt)
        if sentence:
            row["cost"] = sentence
    return rows
