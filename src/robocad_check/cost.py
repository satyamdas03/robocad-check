"""What a finding costs, in one plain sentence: the ``cost`` key on fail and warn rows.

Rules for every sentence here:

* Numbers come from the row's own ``measured`` values (the file's numbers) and one named physical
  law (angular acceleration = torque / inertia, I grows with mass x size squared), never from running a
  simulation. A sentence never says a fix makes a robot better.
* "MuJoCo refuses to load it" is said only where MuJoCo 3.11 was seen refusing that defect, with its
  own error text in quotes (``tests/test_robocad_check_cost.py`` loads each case and checks the text).
* Info and pass rows get no cost. A fail or warn row this module does not know gets ``None``; the
  caller shows nothing rather than a made-up cost.
* Every known row also names what it could cost, one of three outcomes (``impact``, founder 15 Dec
  2026): a wasted training run (the run stops, explodes or learns on a broken robot), a bad hardware
  session (the policy asks the real robot for poses, torque or speed it does not have), or a result that
  won't carry over (the run trains, on dynamics another simulator or the real robot does not share).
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


def _com_far(m: dict, fmt: str) -> str | None:
    def listed(key: str) -> list[dict]:
        value = m.get(key)
        return [i for i in value if isinstance(i, dict)] if isinstance(value, list) else []

    over = [o for o in listed("overloaded") if o.get("effort")]
    if over:
        worst = max(over, key=lambda o: o["need"] / o["effort"])
        return (f"At the zero pose {worst['joint']} needs {_n(worst['need'])} {worst.get('unit', 'N m')} to hold the robot "
                f"against its {_n(worst['effort'])} {worst.get('unit', 'N m')} limit ({_n(worst['need'] / worst['effort'])}x), "
                "so a policy trained on this file learns to hold a body the real motors cannot hold.")
    worst = _worst(listed("far"), "outside_m")
    if not worst:
        return None
    mm = worst["outside_m"] * 1000
    return (f"{worst['link']}'s centre of mass sits {_n(mm)} mm outside its part, so gravity pulls on a lever "
            f"{_n(mm)} mm longer than the part allows and every joint above it is loaded by mass x g x that lever.")


def _range_units(m: dict, fmt: str) -> str | None:
    suspects = [s for s in m.get("suspects", []) if isinstance(s, dict) and s.get("stated")]
    if not suspects:
        return None
    first = suspects[0]
    top = max((abs(v) for v in first["stated"]), default=0.0)
    if not any(s.get("applied") for s in suspects):
        return (f"No limit is applied to these joints, so in contact they bend past their real stops; turning the limits "
                f"on as written would stop {first['joint']} at {_n(top)} degrees ({_n(math.radians(top))} rad) instead "
                f"of {_n(top)} rad.")
    return (f"{first['joint']} moves {_n(top)} degrees where {_n(top)} rad ({_n(math.degrees(top))} degrees) was meant, "
            "so the robot trains and is judged with joints that barely move.")


def _export_limits(m: dict, fmt: str) -> str | None:
    zero = [j for j in m.get("all_zero", []) if isinstance(j, str)]
    if zero:
        return (f"{zero[0]} cannot move as written (range 0 to 0), so a simulation or controller built on this file "
                "starts with a robot that does not move, or one with no torque or speed limit at all.")
    slow = [j for j in m.get("velocity_zero", []) if isinstance(j, str)]
    if slow:
        return (f"A ros2_control setup that enforces limits holds {slow[0]} still, while MoveIt plans it at any speed: "
                "the same file behaves two ways.")
    return None


def _com_frame(m: dict, fmt: str) -> str | None:
    links = [i for i in m.get("links", []) if isinstance(i, dict) and "outside_m" in i]
    worst = _worst(links, "outside_m")
    if not worst:
        return None
    return (f"The simulator puts {worst['link']}'s mass {_n(worst['outside_m'])} m from where the part is, so the "
            "robot's balance, joint loads and any controller tuned on it are wrong.")


def _mesh_folder(m: dict, fmt: str) -> str | None:
    missing = [i for i in m.get("missing", []) if isinstance(i, dict) and i.get("folder")]
    if not missing:
        return None
    files = sum(int(i.get("files", 0)) for i in missing)
    return (f"{files} mesh file(s) do not load from this repository, so the robot has no visual or collision shape "
            "there: no contacts, and nothing to see.")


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
        names = [*m.get("missing", []), *m.get("unlimited", [])]
        wheels = [j for j in names if isinstance(j, str) and "wheel" in j.lower()]
        n = len(names) - len(wheels)
        if n:
            parts.append(f"{_plural(n, 'joint')} with no stop turn past where the real joint stops, so a policy "
                         "trained on it can learn poses the robot cannot reach")
        if wheels:  # a wheel has no stop (Upkie, 21 Dec 2026): only the URDF type is at issue
            if fmt == "mjcf":
                parts.append(f"{_plural(len(wheels), 'joint')} named as a wheel with no range, which is right for a wheel")
            else:
                parts.append(f"{_plural(len(wheels), 'joint')} named as a wheel with no limit: right for a wheel, but URDF "
                             "requires a limit on a revolute joint, so write a wheel as continuous")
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
    if worst.get("arm_base"):
        return (f"{worst['link']}'s largest inertia is {_n(r)} times the most a solid of its mass and size can have. "
                "Nothing changes while it is bolted down; on a moving base it resists turning that much more.")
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


SMALL_EXCESS = 0.01  # rad or m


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
    if best[1] < SMALL_EXCESS:  # too small to throw anything, but Isaac Lab compares with no tolerance
        return (f"Worst: {best[0]} starts {_n(best[1])} past its limit{deg}. Too small to push the robot, but Isaac Lab stops at "
                "start when a joint's default position is outside its limits by any amount, unless the config sets another start pose.")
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
    impossible = [i for i in [*m.get("round_placeholder", []), *m.get("below_floor", [])] if isinstance(i.get("times_below"), (int, float))]
    turning = [i for i in impossible if not i.get("slides_only")]
    if impossible and not turning:
        return ("These links only slide, so nothing changes while the base is fixed. It starts to matter when the base "
                "is free to turn, or a joint that turns is added above them.")
    impossible = turning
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


def _urdf_vs_mjcf(m: dict, fmt: str) -> str | None:
    diffs = m.get("differences", [])
    if not diffs:
        return None
    links = sorted({str(d.get("link")) for d in diffs})
    return (f"{_plural(len(diffs), 'value')} differ between the URDF and the MJCF ({_plural(len(links), 'link')}), "
            "so a result from one simulator is not a result for the same robot in the other.")


def _references_missing(m: dict, fmt: str) -> str | None:
    missing = m.get("unresolved", [])
    if not missing:
        return None
    return (f"{_plural(len(missing), 'reference')} do not resolve, so the stage loads with part of the robot "
            "missing: its mass, shape and joints are not in the run.")


def _joint_range_zero(m: dict, fmt: str) -> str | None:
    hits = m.get("zero_range", [])
    if not hits:
        return None
    return (f"{_plural(len(hits), 'joint')} with no room to move: the simulator holds them still, so a policy "
            "cannot use them and learns to do without.")


def _zero_action(m: dict, fmt: str) -> str | None:
    joints = m.get("joints", [])
    if not joints:
        return None
    return (f"At zero action {_plural(len(joints), 'joint')} get a different target from the wrapper than in "
            "training, so the robot starts from a pose the policy never saw.")


def _ratio(a, b) -> float | None:
    if not isinstance(a, (int, float)) or not isinstance(b, (int, float)) or a <= 0 or b <= 0:
        return None
    return max(a, b) / min(a, b)


def _config_limits(m: dict, fmt: str) -> str | None:
    diffs = [d for d in m.get("differ", []) if isinstance(d, dict)]
    if not diffs:
        return None
    rated = [(r, d) for d in diffs if (r := _ratio(d.get("model"), d.get("config"))) is not None]
    if all(d.get("quantity") == "range" for d in diffs):
        r, d = max(((_ratio(d.get("model"), d.get("config")) or 0.0, d) for d in diffs), key=lambda x: x[0])
        unit = str(d.get("unit", ""))
        return (f"The two robot files give different travel on {_plural(len(diffs), 'joint')}; the largest is {d.get('joint')} range "
                f"{_n(d['model'])} vs {_n(d['config'])} {unit}, so a motion planned on one file can ask the other for a position it cannot reach.")
    head = f"The training config and the model differ on {_plural(len(diffs), 'value')}"
    if not rated:
        return head + ": what the policy learned on is not what the model gives it."
    r, d = max(rated, key=lambda x: x[0])
    what = str(d.get("quantity", "value"))
    if what in ("effort", "velocity"):
        tail = ("so the policy learns to use torque or speed one side does not have (torque = what the motor "
                "can give, not what the controller asks)")
    else:
        tail = ("so the same command moves the joint differently on each side (acceleration = torque / "
                "inertia; the drive's gains set how hard it pulls)")
    return f"{head}; the largest is {d.get('joint')} {what} {_n(d['model'])} vs {_n(d['config'])} ({_n(r)}x), {tail}."


def _tree_any(m: dict, fmt: str) -> str | None:
    return _tree(m, fmt) or ("The file does not load as one connected robot here, so a run on it starts "
                             "from the wrong body tree.")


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
    "com_far": _com_far,
    "export_limits": _export_limits,
    "com_frame": _com_frame,
    "mesh_folder": _mesh_folder,
    "range_units": _range_units,
    "mesh_scale": _mesh_scale,
    "axis_invalid": _axis_invalid,
    "limits": _limits,
    "effort_velocity": _effort_velocity,
    "tree": _tree_any,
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
    "urdf_vs_mjcf": _urdf_vs_mjcf,
    "references_missing": _references_missing,
    "joint_range_zero": _joint_range_zero,
    "zero_action": _zero_action,
    "config_limits": _config_limits,
    "mesh_path_unsafe": lambda m, fmt: (
        f"{_plural(len(m.get('rejected', [])), 'path')} not read: a path outside the repository (absolute, a drive, "
        "a share, or climbing out) does not exist on another machine, so there the model loads without "
        "those meshes or not at all."),
}


WASTED = "a wasted training run"
HARDWARE = "a bad hardware session"
CARRY = "a result that won't carry over"
IMPACT: dict[str, str] = {
    **{rid: WASTED for rid in (
        "parse", "mesh_missing", "mass_nonpositive", "mass_tiny", "inertia_pd", "inertia_triangle", "axis_invalid",
        "tree", "xml_strict", "mesh_path_unsafe", "inertial_missing", "collision_duplicate", "contact_at_rest",
        "references_missing", "joint_range_zero", "limits_zero_range", "name_chars", "com_far", "range_units",
        "export_limits", "mesh_folder")},
    **{rid: HARDWARE for rid in ("limits", "effort_velocity", "rest_outside_limits", "zero_action")},
    **{rid: CARRY for rid in (
        "inertia_units", "inertia_zeroish", "inertia_too_large", "inertia_repeated", "inertia_placeholder",
        "com_outside", "mesh_scale", "mass_ratio", "urdf_vs_mjcf", "com_frame")},
}


def impact(row: dict[str, Any]) -> str | None:
    """What a fail or warn finding could cost: one of WASTED, HARDWARE, CARRY (None for unknown rows). A
    training-config gap is HARDWARE when an effort, velocity or range differs, CARRY when only gains or armature do."""
    rid = str(row.get("id"))
    if rid == "config_limits":
        measured = row.get("measured") if isinstance(row.get("measured"), dict) else {}
        kinds = {str(d.get("quantity")) for d in measured.get("differ", []) if isinstance(d, dict)}
        return HARDWARE if kinds & {"effort", "velocity", "peak", "range"} or not kinds else CARRY
    return IMPACT.get(rid)


def cost(row: dict[str, Any], fmt: str) -> str | None:
    """The cost sentence for one fail or warn row, or None (info/pass rows, unknown ids, nothing measured)."""
    if row.get("status") not in ("fail", "warn"):
        return None
    fn = COSTS.get(str(row.get("id")))
    if fn is None:
        return None
    measured = row.get("measured")
    if measured is not None and not isinstance(measured, dict):
        return None  # malformed: say nothing rather than guess
    try:
        return fn(measured or {}, fmt)
    except (TypeError, ValueError, ZeroDivisionError, KeyError):  # a malformed measured never breaks a report
        return None


def attach(rows: list[dict], fmt: str) -> list[dict]:
    """Add ``cost`` (the sentence, then "Could cost: <outcome>.") and ``impact`` to every fail/warn row
    that has one (in place; returns the list)."""
    for row in rows:
        sentence = cost(row, fmt)
        if sentence:
            outcome = impact(row)
            row["cost"] = sentence + (f" Could cost: {outcome}." if outcome else "")
            if outcome:
                row["impact"] = outcome
    return rows
