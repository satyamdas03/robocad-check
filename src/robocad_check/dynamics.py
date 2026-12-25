"""MJCF rows that need the compiled model and a few simulated steps, so they run only on the command
line (the browser checker does not run MuJoCo).

``contact_at_rest``: the pose MuJoCo starts from (each ``<key>``, or ``qpos0`` when the file has none) has
geoms inside each other, and holding that pose throws the bodies in contact. For each start pose, after
``mj_forward``: every contact deeper than ``DEPTH`` between geoms that are not both fixed to the world.
Then ``HOLD`` seconds with every position servo aimed at the pose it starts in; a deep contact whose moving
body reaches ``SPEED`` is "thrown". warn when a keyframe throws a body (the file's own start pose explodes);
info when the contacts are deep but nothing is thrown, or when the only start pose is ``qpos0`` (no
keyframe: the file never claimed it as a pose); pass otherwise.

``servo_chatter``: a position servo (``<position>``, or a ``general`` actuator with an affine bias of
``-kp`` on the joint) that, nudged ``NUDGE`` off its target with gravity off, keeps flipping its velocity
sign at the step rate and never settles: a limit cycle, typically a force limit (``forcerange``) so far
below ``kp`` x error that the servo is bang-bang. All servos are nudged together in one run. info only:
shown, not counted (calibration, 13 Dec 2026: 368 MJCFs, 2921 servos; every hit was a servo whose force
limit is reached within about 0.01 rad, and removing the force limit stops it).
Calibration (13 Dec 2026, 368 MJCFs, 313 compiled; 275 of them MuJoCo Menagerie): contact_at_rest warn on 5
files, none in Menagerie (a stand key with both soles 66 mm in the floor, a z1 scene key that starts 12 free
objects 155 mm in the floor, retargeting scenes that start the feet inside boxes), info on 20 (11 Menagerie: deep contacts such
as go1/go2 home calves 18 mm that throw nothing); servo_chatter info on 15 (14 Menagerie: panda, fr3, rby1).

``pose_hold`` (how far each joint sags under gravity) is the third row; see ``pose_hold.py``.
``load_over_limit`` (``hold_limit.py``) and ``gain_below_limit`` (``gain_reach.py``) read the compiled model too.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

DEPTH = 0.010  # m: a contact deeper than this at the start pose
SPEED = 2.0  # m/s: a body in such a contact reaching this within HOLD is thrown (a 0.1 s fall reaches about 1 m/s)
HOLD = 0.1  # s
NUDGE = {"hinge": 0.01, "slide": 0.0005}  # rad, m
CHATTER_TIME = 0.25  # s simulated after the nudge; the second half is judged
MAX_KEYS = 10

CONTACT_ID = "contact_at_rest"
CHATTER_ID = "servo_chatter"
CONTACT_RULE = (f"each start pose (every <key>, else qpos0): contacts deeper than {DEPTH * 1000:g} mm between geoms not both fixed to "
                f"the world; held for {HOLD:g} s with position servos at the pose, a body in such a contact reaching {SPEED:g} m/s is "
                "thrown (warn at a keyframe, info at qpos0)")
CHATTER_RULE = (f"each position servo nudged {NUDGE['hinge']:g} rad ({NUDGE['slide'] * 1000:g} mm for a slide) off target, gravity off, "
                f"{CHATTER_TIME:g} s: in the second half its velocity flips sign on more than half the steps, it moves at least 2% "
                "of the nudge per step, and it stays more than 10% of the nudge off target (info: shown, not counted)")


def _row(row_id: str, status: str, explanation: str, measured: dict, rule: str) -> dict:
    return {"id": row_id, "status": status, "measured": measured, "threshold": {"rule": rule}, "explanation": explanation}


def skipped_rows(why: str) -> list[dict]:
    from robocad_check import gain_reach, hold_limit, pose_hold

    note = f"Not judged: {why}"
    return [_row(CONTACT_ID, "skipped", note, {}, CONTACT_RULE), _row(CHATTER_ID, "skipped", note, {}, CHATTER_RULE), pose_hold.skipped_row(note),
            hold_limit.skipped_row(note), gain_reach.skipped_row(note)]


def _servos(m, mujoco) -> list[tuple[int, int]]:
    """(actuator, joint) for each actuator that holds a hinge or slide joint at ``ctrl``: gain kp > 0 and an
    affine bias of -kp on the joint position (``<position>``, or ``general`` written the same way)."""
    out = []
    for a in range(m.nu):
        if m.actuator_trntype[a] != mujoco.mjtTrn.mjTRN_JOINT or m.actuator_biastype[a] != mujoco.mjtBias.mjBIAS_AFFINE:
            continue
        kp = float(m.actuator_gainprm[a, 0])
        if kp <= 0 or abs(float(m.actuator_biasprm[a, 1]) + kp) > 1e-9 * max(1.0, kp):
            continue
        j = int(m.actuator_trnid[a, 0])
        # int(): on Linux a MuJoCo enum does not equal a numpy integer, so a bare `in` is always False there
        if int(m.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            out.append((a, j))
    return out


def _hold(m, d, servos, qpos) -> None:
    """Aim every servo at the joint value in ``qpos``: gain x ctrl + bias0 + bias1 x gear x q = 0."""
    for a, j in servos:
        gear = float(m.actuator_gear[a, 0]) or 1.0
        target = gear * float(qpos[m.jnt_qposadr[j]])
        d.ctrl[a] = -(float(m.actuator_biasprm[a, 0]) + float(m.actuator_biasprm[a, 1]) * target) / float(m.actuator_gainprm[a, 0])


def _name(m, mujoco, kind, index: int, fallback: str) -> str:
    return mujoco.mj_id2name(m, kind, index) or fallback


def _start_poses(m, mujoco):
    if m.nkey:
        return [(_name(m, mujoco, mujoco.mjtObj.mjOBJ_KEY, k, f"key {k}"), k) for k in range(min(m.nkey, MAX_KEYS))]
    return [("qpos0", None)]


def contact_row(m, mujoco) -> dict:
    import numpy as np

    d = mujoco.MjData(m)
    servos = _servos(m, mujoco)
    poses = []
    for pose, key in _start_poses(m, mujoco):
        mujoco.mj_resetData(m, d)
        if key is not None:
            mujoco.mj_resetDataKeyframe(m, d, key)
        _hold(m, d, servos, d.qpos.copy())
        mujoco.mj_forward(m, d)
        deep = []
        for c in d.contact[: d.ncon]:
            if -c.dist <= DEPTH:
                continue
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            if m.body_weldid[b1] == 0 and m.body_weldid[b2] == 0:
                continue  # both fixed to the world: nothing moves
            pair = tuple(sorted((b1, b2)))
            if all(p["bodies"] != pair for p in deep):
                deep.append({"bodies": pair, "depth": float(-c.dist)})
        if not deep:
            continue
        moving = {b for p in deep for b in p["bodies"] if m.body_weldid[b] != 0}
        speed = {b: 0.0 for b in moving}
        vel = np.zeros(6)
        exploded = False
        for _ in range(max(1, int(round(HOLD / m.opt.timestep)))):
            mujoco.mj_step(m, d)
            if not np.isfinite(d.qvel).all():
                exploded = True
                break
            for b in moving:
                mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b, vel, 0)
                speed[b] = max(speed[b], float(np.linalg.norm(vel[3:])))
        pairs = []
        for p in sorted(deep, key=lambda p: -p["depth"]):
            fastest = max((speed[b] for b in p["bodies"] if b in speed), default=0.0)
            pairs.append({"bodies": [_name(m, mujoco, mujoco.mjtObj.mjOBJ_BODY, b, "world" if b == 0 else f"body {b}") for b in p["bodies"]],
                          "depth_mm": round(p["depth"] * 1000, 1), "speed": round(fastest, 2),
                          "thrown": exploded or fastest >= SPEED})
        poses.append({"pose": pose, "keyframe": key is not None, "exploded": exploded, "pairs": pairs})
    measured = {"poses_checked": len(_start_poses(m, mujoco)), "keyframes": int(m.nkey), "poses": poses}
    if not poses:
        return _row(CONTACT_ID, "pass", f"No contact deeper than {DEPTH * 1000:g} mm at the start pose(s).", measured, CONTACT_RULE)
    thrown_keys = [p for p in poses if p["keyframe"] and any(x["thrown"] for x in p["pairs"])]
    parts = []
    for p in poses:
        top = p["pairs"][:3]
        said = "; ".join(f"{a} / {b} {x['depth_mm']:g} mm deep, " + (f"thrown at {x['speed']:g} m/s" if x["thrown"] else f"{x['speed']:g} m/s")
                         for x in top for a, b in [x["bodies"]])
        more = f" and {len(p['pairs']) - 3} more" if len(p["pairs"]) > 3 else ""
        parts.append(f"{'Keyframe ' + p['pose'] if p['keyframe'] else 'qpos0 (the file has no keyframe)'}: {said}{more}"
                     + (" (the simulation went non-finite)" if p["exploded"] else "") + ".")
    if thrown_keys:
        lead = (f"{len(thrown_keys)} keyframe(s) start with geoms inside each other and holding the pose throws a body: MuJoCo "
                "pushes the contact apart on the first steps. ")
        tail = " Raise the key's base or change its joint angles until those geoms no longer overlap, or exclude the pair if it should never touch."
        status = "warn"
    else:
        lead = "Start pose(s) with deep contacts; held, nothing is thrown (info). "
        tail = ""
        status = "info"
    return _row(CONTACT_ID, status, lead + " ".join(parts) + tail, measured, CONTACT_RULE)


def chatter_row(m, mujoco) -> dict:
    import numpy as np

    servos = _servos(m, mujoco)
    measured = {"servos": len(servos), "chattering": []}
    if not servos:
        return _row(CHATTER_ID, "pass", "No position servo to nudge.", measured, CHATTER_RULE)
    import copy

    model = copy.copy(m)  # gravity is switched off on a copy, never on the caller's model
    model.opt.gravity[:] = 0
    d = mujoco.MjData(model)
    mujoco.mj_resetData(model, d)
    if model.nkey:
        mujoco.mj_resetDataKeyframe(model, d, 0)
    start = d.qpos.copy()
    _hold(model, d, servos, start)
    nudges = {}
    for a, j in servos:
        nudge = NUDGE["hinge"] if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE else NUDGE["slide"]
        nudges[j] = nudge
        d.qpos[model.jnt_qposadr[j]] += nudge
    steps = max(4, int(round(CHATTER_TIME / model.opt.timestep)))
    joints = sorted(nudges)
    vel = np.zeros((steps, len(joints)))
    off = np.zeros((steps, len(joints)))
    exploded = False
    for i in range(steps):
        mujoco.mj_step(model, d)
        if not np.isfinite(d.qvel).all():
            exploded = True
            vel, off = vel[:i], off[:i]
            break
        for k, j in enumerate(joints):
            vel[i, k] = d.qvel[model.jnt_dofadr[j]]
            off[i, k] = d.qpos[model.jnt_qposadr[j]] - start[model.jnt_qposadr[j]]
    hits = []
    half = len(vel) // 2
    for k, j in enumerate(joints):
        tail_v, tail_q = vel[half:, k], off[half:, k]
        if len(tail_v) < 3:
            continue
        flips = float(np.mean(np.sign(tail_v[1:]) != np.sign(tail_v[:-1])))
        step_move = float(np.max(np.abs(tail_v))) * model.opt.timestep
        stays = float(np.max(np.abs(tail_q)))
        if flips > 0.5 and step_move >= 0.02 * nudges[j] and stays > 0.1 * nudges[j]:
            hits.append({"joint": _name(model, mujoco, mujoco.mjtObj.mjOBJ_JOINT, j, f"joint {j}"),
                         "flips": round(flips, 2), "off": stays, "speed": float(np.max(np.abs(tail_v)))})
    measured["chattering"] = hits
    measured["exploded"] = exploded
    if exploded:
        return _row(CHATTER_ID, "info", f"Nudging every servo by {NUDGE['hinge']:g} rad with gravity off made the simulation "
                    "non-finite: a servo gain this model's time step cannot hold.", measured, CHATTER_RULE)
    if not hits:
        return _row(CHATTER_ID, "pass", f"{len(servos)} position servo(s) settle after a {NUDGE['hinge']:g} rad nudge.", measured, CHATTER_RULE)
    names = ", ".join(h["joint"] for h in hits[:8]) + (f" and {len(hits) - 8} more" if len(hits) > 8 else "")
    return _row(CHATTER_ID, "info",
                f"{len(hits)} of {len(servos)} position servo(s) chatter: nudged {NUDGE['hinge']:g} rad off target, their velocity "
                f"flips sign at the step rate and they do not settle ({names}). A force limit reached within a few mrad of "
                "error (forcerange well below kp x error) makes the servo bang-bang; a lower kp, a larger forcerange or joint "
                "damping settles it. Shown, not counted.", measured, CHATTER_RULE)


WORKER = ("import sys, os; sys.path[:] = sys.argv[2].split(os.pathsep); import json; from robocad_check import dynamics; "
          "print('\\n' + dynamics.MARK + json.dumps(dynamics.simulate(sys.argv[1])))")
MARK = "robocad-check-rows:"
WORKER_TIMEOUT = 300  # s


def worker_command(path: str | Path) -> list[str]:
    """The child Python that runs ``simulate``, with this process's import path (not the current folder's)."""
    return [sys.executable, "-c", WORKER, str(path), os.pathsep.join(entry for entry in sys.path if entry)]


def rows(path: str | Path) -> list[dict]:
    """``simulate`` in a child process: some models make MuJoCo end the whole process (a stack overflow
    in ``mj_forward``, 0.1.26), which no ``except`` catches and which lost the report of every other file."""
    if not sys.executable:
        return simulate(path)
    try:
        done = subprocess.run(worker_command(path), capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=WORKER_TIMEOUT)
    except subprocess.TimeoutExpired:
        return skipped_rows(f"the simulation did not finish in {WORKER_TIMEOUT} s.")
    except OSError:  # no second process here
        return simulate(path)
    for line in reversed(done.stdout.splitlines()):
        if line.startswith(MARK):
            return json.loads(line[len(MARK):])
    return skipped_rows(f"MuJoCo stopped the process while simulating this file (exit code {done.returncode}). "
                        "The other rows are not affected.")


def simulate(path: str | Path) -> list[dict]:
    """Every simulated row for the MJCF at ``path``; skipped when MuJoCo is missing or the file does not compile."""
    try:
        import mujoco
    except ImportError:
        return skipped_rows('MuJoCo is not installed (pip install "robocad-check[mjcf]").')
    try:
        m = mujoco.MjModel.from_xml_path(str(path))
    except Exception as exc:  # the other rows already say why it does not compile
        return skipped_rows(f"MuJoCo did not compile the file ({type(exc).__name__}).")
    out = []
    for build in (contact_row, chatter_row):
        try:
            out.append(build(m, mujoco))
        except Exception as exc:
            row_id = CONTACT_ID if build is contact_row else CHATTER_ID
            out.append(_row(row_id, "skipped", f"Not judged: the simulation failed ({type(exc).__name__}: {exc}).", {},
                            CONTACT_RULE if build is contact_row else CHATTER_RULE))
    from robocad_check import gain_reach, hold_limit, pose_hold

    try:
        out.append(pose_hold.hold_row(Path(path), m, mujoco))
    except Exception as exc:
        out.append(pose_hold.skipped_row(f"Not judged: the simulation failed ({type(exc).__name__}: {exc})."))
    for build, module in ((hold_limit.mjcf_row, hold_limit), (gain_reach.row, gain_reach)):
        try:
            out.append(build(m, mujoco))
        except Exception as exc:
            out.append(module.skipped_row(f"Not judged: the check failed ({type(exc).__name__}: {exc})."))
    return out
