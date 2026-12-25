"""``gain_below_limit``: can a position servo ever reach the force limit written beside it? MJCF, command line only.

A gripper servo with gain 200 N/m and 0.05 m of travel pushes with gain x (target - position), so it squeezes with
at most 10 N, whatever a 500 N limit beside it says.

For each position servo on a hinge or slide joint, the largest force over its control range and its joint's range
(``gain x ctrl + bias0 + bias1 x gear x q``) against ``forcerange``, which MuJoCo applies before the gear. Reported
when neither direction reaches ``SHARE`` of the limit. A soft gain may be deliberate, so a hit is a question (status
info, ``question`` true): shown, never counted. Not judged: a servo with no force limit, control range or joint range.
"""
from __future__ import annotations

ROW_ID = "gain_below_limit"
SHARE = 0.10
RULE = {"rule": f"a position servo can reach at least {SHARE * 100:g}% of its force limit somewhere in its control range and joint range "
                "(a question: shown, not counted)"}


def _row(status: str, explanation: str, measured: dict) -> dict:
    return {"id": ROW_ID, "status": status, "measured": measured, "threshold": dict(RULE), "explanation": explanation}


def skipped_row(note: str) -> dict:
    return _row("skipped", note, {})


def row(m, mujoco) -> dict:
    from robocad_check.dynamics import _name, _servos

    judged, left_out, short = 0, 0, []
    for a, j in _servos(m, mujoco):
        if not (m.actuator_forcelimited[a] and m.actuator_ctrllimited[a] and m.jnt_limited[j]):
            left_out += 1
            continue
        judged += 1
        gain, gear = float(m.actuator_gainprm[a, 0]), float(m.actuator_gear[a, 0])
        bias0, bias1 = float(m.actuator_biasprm[a, 0]), float(m.actuator_biasprm[a, 1])
        forces = [gain * float(c) + bias0 + bias1 * gear * float(q) for c in m.actuator_ctrlrange[a] for q in m.jnt_range[j]]
        low, high = (float(v) for v in m.actuator_forcerange[a])
        ways = [(reach, limit) for reach, limit in ((max(forces), high), (-min(forces), -low)) if limit > 0]
        if not ways:
            continue
        reach, limit = max(ways, key=lambda way: way[0] / way[1])
        if 0 <= reach < SHARE * limit:
            hinge = int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_HINGE)
            joint = _name(m, mujoco, mujoco.mjtObj.mjOBJ_JOINT, j, f"joint {j}")
            short.append({"actuator": _name(m, mujoco, mujoco.mjtObj.mjOBJ_ACTUATOR, a, f"on {joint}"), "joint": joint, "reach": reach,
                          "limit": limit, "gain": gain, "unit": "N m" if hinge else "N"})
    measured = {"judged": judged, "not_judged": left_out, "short": short}
    beside = f" Not judged: {left_out} position servo(s) with no force limit, control range or joint range." if left_out else ""
    if not judged:
        return _row("info", f"Not judged: no position servo here states a force limit, a control range and a joint range.{beside}", measured)
    if not short:
        return _row("pass", f"{judged} position servo(s) can reach a fair part of their force limit.{beside}", measured)
    short.sort(key=lambda hit: hit["reach"] / hit["limit"])
    said = "; ".join(f"{h['actuator']} gives at most {h['reach']:.3g} {h['unit']} (gain {h['gain']:.3g} over its full range) and its limit says "
                     f"{h['limit']:.3g} {h['unit']}" for h in short[:6]) + (f"; and {len(short) - 6} more" if len(short) > 6 else "")
    out = _row("info", f"{said}.{beside} Is the gain meant to be this soft, or was the limit meant to be the force it can give?", measured)
    out["question"] = True
    return out
