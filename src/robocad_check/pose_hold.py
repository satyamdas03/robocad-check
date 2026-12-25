"""``pose_hold``: with the gains in this MJCF, how far does each joint sag under gravity from the pose its
position servo is told to hold? Simulated, so command line only, like the other rows in ``dynamics``.

For each start pose (each ``<key>``, or ``qpos0`` when the file has none), per hinge joint:

1. Predicted sag: the gravity torque at the joint over the stiffness of its position servos (kp x gear^2,
   plus the joint's own spring). Gravity compensation and springs in the file are taken off the torque
   first. The joint moves opposite to MuJoCo's ``qfrc_bias``, so the signed sag is minus torque / stiffness.
   A torque above the servo's force limit cannot be held at all, so it counts as above ``SAG`` at any stiffness.
2. Simulated sag, only for a pose where some prediction is above ``SAG``: the base held still, contacts off,
   every servo aimed at the pose, ``HOLD`` seconds; the mean offset over the last ``TAIL`` seconds.

A joint is reported only when both are above ``SAG``. The prediction alone misjudges legs that fold
together; the simulation alone blames a finger coupled to another joint. The base is held by removing its
free joint: putting the base back every step leaves it in free fall, which hides gravity from the arms.

A hit is a question (status info, ``question`` true): shown, never counted, never a warn or a fail, because
a soft gain may be deliberate. Not judged, and said so: joints whose gains are not in the file (motors, or
a motor beside the servo), slide joints, and a start pose outside the joint's or the servo's own range
(``rest_outside_limits`` covers those). A URDF has no gains at all.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

HOLD_ID = "pose_hold"
SAG = math.radians(10.0)
HOLD = 4.0  # s
TAIL = 1.0  # s: the mean over the last second, so a lightly damped joint is judged on where it swings about
MAX_SIMULATED = 3  # poses simulated per file, the largest predicted sag first
WALL_BUDGET = 60.0  # s of real time for the whole row; the worker's own limit would lose the other rows too
EDGE = 1e-3  # rad a start pose may sit past a range

HOLD_RULE = (f"each hinge joint with a position servo, at each start pose (every <key>, else qpos0): gravity torque / stiffness (or a "
             "force limit below that torque), and "
             f"{HOLD:g} s simulated with the base held, contacts off and every servo at the pose; reported when both are above "
             f"{math.degrees(SAG):g} degrees (a question: shown, not counted)")
URDF_NOTE = "Not judged: a URDF has no drive gains, so how far a joint sags under gravity depends on the simulator's or the controller's."


class _OutOfTime(Exception):
    pass


def _row(status: str, explanation: str, measured: dict) -> dict:
    return {"id": HOLD_ID, "status": status, "measured": measured, "threshold": {"rule": HOLD_RULE}, "explanation": explanation}


def skipped_row(note: str) -> dict:
    return _row("skipped", note, {})


def urdf_row() -> dict:
    return _row("info", URDF_NOTE, {"judged": 0})


def _drives(m, mujoco) -> tuple[dict[int, list[int]], list[int]]:
    """``{joint: its position servos}`` for the hinges this row can judge, and the other actuated joints."""
    from robocad_check.dynamics import _servos

    direct = {int(mujoco.mjtDyn.mjDYN_NONE), int(mujoco.mjtDyn.mjDYN_FILTER), int(mujoco.mjtDyn.mjDYN_FILTEREXACT)}
    servos: dict[int, list[int]] = {}
    for a, j in _servos(m, mujoco):
        if int(m.actuator_dyntype[a]) in direct:  # an <intvelocity>'s control is a speed, not a target
            servos.setdefault(j, []).append(a)
    other = set()
    transmissions = {int(mujoco.mjtTrn.mjTRN_JOINT), int(mujoco.mjtTrn.mjTRN_JOINTINPARENT)}
    for a in range(m.nu):
        if int(m.actuator_trntype[a]) not in transmissions:
            continue
        j = int(m.actuator_trnid[a, 0])
        if int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE) or a in servos.get(j, []):
            continue
        velocity = (int(m.actuator_biastype[a]) == int(mujoco.mjtBias.mjBIAS_AFFINE) and float(m.actuator_biasprm[a, 1]) == 0.0
                    and float(m.actuator_biasprm[a, 2]) < 0.0)
        if not (velocity and j in servos):  # a <velocity> beside a servo only damps it
            other.add(j)
    other |= {j for j in servos if int(m.jnt_type[j]) != int(mujoco.mjtJoint.mjJNT_HINGE)}
    return {j: acts for j, acts in servos.items() if j not in other}, sorted(other)


def _in_range(m, joint: int, actuators: list[int], q: float) -> bool:
    if m.jnt_limited[joint] and not (float(m.jnt_range[joint, 0]) - EDGE <= q <= float(m.jnt_range[joint, 1]) + EDGE):
        return False
    for a in actuators:
        if m.actuator_ctrllimited[a]:
            gear, kp = float(m.actuator_gear[a, 0]), float(m.actuator_gainprm[a, 0])
            ctrl = -(float(m.actuator_biasprm[a, 0]) + float(m.actuator_biasprm[a, 1]) * gear * q) / kp
            edge = EDGE * abs(gear)
            if not (float(m.actuator_ctrlrange[a, 0]) - edge <= ctrl <= float(m.actuator_ctrlrange[a, 1]) + edge):
                return False
    return True


def _load(m, d, joint: int) -> float:
    """The torque the servo must hold: gravity, less what the file's springs and gravity compensation carry."""
    v = int(m.jnt_dofadr[joint])
    load = float(d.qfrc_bias[v]) - float(d.qfrc_passive[v])
    if m.jnt_actgravcomp[joint]:  # then MuJoCo applies the compensation through the actuator, not as a passive force
        load -= float(d.qfrc_gravcomp[v])
    return load


def _spring(m, joint: int) -> float:
    import numpy as np

    return float(np.ravel(m.jnt_stiffness[joint])[0])


def _limit(m, joint: int, actuators: list[int], torque: float) -> float:
    """The most torque the servos can give against ``torque`` (infinite when the file sets no force limit)."""
    total = 0.0
    for a in actuators:
        if not m.actuator_forcelimited[a]:
            total = math.inf
            break
        gear = float(m.actuator_gear[a, 0])
        ends = [gear * float(m.actuator_forcerange[a, 0]), gear * float(m.actuator_forcerange[a, 1])]
        total += max(ends) if torque > 0 else -min(ends)
    if m.jnt_actfrclimited[joint]:
        low, high = float(m.jnt_actfrcrange[joint, 0]), float(m.jnt_actfrcrange[joint, 1])
        total = min(total, high if torque > 0 else -low)
    return total


def _fixed_base(path: Path, m, qpos, mujoco):
    """The same model with every free joint removed and those bodies held where ``qpos`` puts them, or None
    when this MuJoCo cannot edit a model (older than 3.2)."""
    free = int(mujoco.mjtJoint.mjJNT_FREE)
    loose = [j for j in range(m.njnt) if int(m.jnt_type[j]) == free]
    if not loose:
        return mujoco.MjModel.from_xml_path(str(path))
    if not hasattr(mujoco, "MjSpec"):
        return None
    spec = mujoco.MjSpec.from_file(str(path))

    def remove(element) -> None:
        if hasattr(spec, "delete"):
            spec.delete(element)
        else:  # MuJoCo 3.2 to 3.3
            element.delete()

    for joint in list(spec.joints):
        if int(joint.type) == free:
            remove(joint)
    for key in list(spec.keys):  # sized for the model with its base
        remove(key)
    held = spec.compile()
    if held.njnt != m.njnt - len(loose) or held.nbody != m.nbody or held.nu != m.nu:
        return None
    for j in loose:
        body, adr = int(m.jnt_bodyid[j]), int(m.jnt_qposadr[j])
        held.body_pos[body] = qpos[adr:adr + 3]
        held.body_quat[body] = qpos[adr + 3:adr + 7]
    return held


def _simulate(path: Path, m, qpos, mujoco, deadline: float) -> dict[int, float] | None:
    """``{joint of m: mean offset over the last TAIL seconds}``, None when the base cannot be held, {} when the
    simulation went non-finite."""
    import numpy as np

    from robocad_check.dynamics import _hold, _servos

    held = _fixed_base(path, m, qpos, mujoco)
    if held is None:
        return None
    held.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    d = mujoco.MjData(held)
    free = int(mujoco.mjtJoint.mjJNT_FREE)
    joints = [j for j in range(m.njnt) if int(m.jnt_type[j]) != free]  # in the order the held model keeps them
    width = {free: 7, int(mujoco.mjtJoint.mjJNT_BALL): 4}
    for new, old in enumerate(joints):
        size = width.get(int(m.jnt_type[old]), 1)
        here, there = int(held.jnt_qposadr[new]), int(m.jnt_qposadr[old])
        d.qpos[here:here + size] = qpos[there:there + size]
    start = d.qpos.copy()
    servos = _servos(held, mujoco)
    _hold(held, d, servos, start)
    for a, _ in servos:
        if int(held.actuator_actadr[a]) >= 0:  # a filtered servo starts at its target, not at zero
            d.act[int(held.actuator_actadr[a])] = d.ctrl[a]
    steps = max(1, int(round(HOLD / held.opt.timestep)))
    tail = max(1, min(steps, int(round(TAIL / held.opt.timestep))))
    total = np.zeros(held.nq)
    for i in range(steps):
        if i % 50 == 0 and time.monotonic() >= deadline:
            raise _OutOfTime
        mujoco.mj_step(held, d)
        if not np.isfinite(d.qpos).all():
            return {}
        if i >= steps - tail:
            total += d.qpos - start
    return {old: float(total[int(held.jnt_qposadr[new])]) / tail for new, old in enumerate(joints)}


def hold_row(path: Path, m, mujoco) -> dict:
    from robocad_check.dynamics import _name, _start_poses

    deadline = time.monotonic() + WALL_BUDGET
    drives, other = _drives(m, mujoco)

    def joint_name(j: int) -> str:
        return _name(m, mujoco, mujoco.mjtObj.mjOBJ_JOINT, j, f"joint {j}")

    d = mujoco.MjData(m)
    poses, judged = [], set()
    for pose, key in _start_poses(m, mujoco):
        mujoco.mj_resetData(m, d)
        if key is not None:
            mujoco.mj_resetDataKeyframe(m, d, key)
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        found = []
        for j, actuators in drives.items():
            q = float(d.qpos[m.jnt_qposadr[j]])
            if not _in_range(m, j, actuators, q):
                continue
            judged.add(j)
            stiffness = sum(float(m.actuator_gainprm[a, 0]) * float(m.actuator_gear[a, 0]) ** 2 for a in actuators)
            if stiffness <= 0:
                continue
            torque = _load(m, d, j)
            predicted = -torque / (stiffness + _spring(m, j))
            limit = _limit(m, j, actuators, torque)
            too_weak = abs(torque) > limit
            if abs(predicted) > SAG or too_weak:
                found.append({**({"limit": round(limit, 4)} if too_weak else {}), "joint": joint_name(j), "index": j, "pose": pose, "torque": round(torque, 4), "stiffness": stiffness,
                              "predicted_deg": round(math.degrees(predicted), 1)})
        if found:
            poses.append((max(math.inf if "limit" in f else abs(f["predicted_deg"]) for f in found), d.qpos.copy(), found))
    left_out = sorted({*other, *(j for j in drives if j not in judged)})
    measured = {"judged": len(judged), "not_judged": [joint_name(j) for j in left_out], "sagging": [], "unconfirmed": []}
    if not judged:
        why = ("no joint here has an actuator" if not left_out else
               "no hinge joint here has a position servo that starts inside its range, so this file does not say how stiffly a pose is held "
               "(gains in controller code, or slide joints)")
        return _row("info", f"Not judged: {why}.", measured)
    poses.sort(key=lambda item: -item[0])
    done = 0
    for _, qpos, found in poses[:MAX_SIMULATED]:
        try:
            sag = _simulate(path, m, qpos, mujoco, deadline)
        except _OutOfTime:
            break
        done += 1
        if sag is None:
            return _row("skipped", "Not judged: this MuJoCo cannot hold the base still (it needs to remove the free joint; MuJoCo 3.2 or newer).", measured)
        for item in found:
            angle = sag.get(item.pop("index"))
            item["simulated_deg"] = None if angle is None else round(math.degrees(angle), 1)
            confirmed = angle is not None and abs(angle) > SAG
            measured["sagging" if confirmed else "unconfirmed"].append(item)
    measured["poses_not_simulated"] = [found[0]["pose"] for _, _, found in poses[done:]]
    if not measured["sagging"] and done < min(len(poses), MAX_SIMULATED):
        return _row("skipped", f"Not judged: the simulation did not finish in its time budget ({WALL_BUDGET:g} s).", measured)
    beside = f" Not judged: {len(left_out)} joint(s) whose gains are not in the file, that slide, or that start outside their range." if left_out else ""
    if not measured["sagging"]:
        return _row("pass", f"{len(judged)} joint(s) with a position servo hold their start pose within {math.degrees(SAG):g} degrees under gravity.{beside}",
                    measured)
    worst: dict[str, dict] = {}
    for item in measured["sagging"]:
        if item["joint"] not in worst or abs(item["simulated_deg"]) > abs(worst[item["joint"]]["simulated_deg"]):
            worst[item["joint"]] = item
    top = sorted(worst.values(), key=lambda item: -abs(item["simulated_deg"]))
    said = "; ".join(f"{i['joint']} sags {abs(i['simulated_deg']):.1f} degrees at {i['pose']} ("
                     + (f"it can give {i['limit']:.3g} N m" if "limit" in i else f"stiffness {i['stiffness']:.3g} N m/rad")
                     + f" against {abs(i['torque']):.3g} N m of gravity)" for i in top[:6])
    more = f"; and {len(top) - 6} more" if len(top) > 6 else ""
    row = _row("info", f"With the base held, {said}{more}.{beside} Is this meant to match the hardware, or is gravity compensated outside "
               "this file?", measured)
    row["question"] = True
    return row
