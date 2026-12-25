"""Write the per-joint effort and velocity limits your simulator actually loaded, for
``robocad-check limits MODEL --recorded FILE``.

robocad-check never runs or imports your code. Read the limits in your own environment, then hand the
arrays and the joint names to this helper (it only writes JSON). Isaac Lab, after the scene is built::

    from robocad_check.record_limits import write

    robot = env.unwrapped.scene["robot"]
    effort = robot.data.joint_effort_limits          # (num_envs, num_joints): the limits given to the solver
    velocity = robot.data.joint_vel_limits
    write(robot.joint_names, "limits_recorded.json",
          effort=getattr(effort, "torch", effort)[0].tolist(), velocity=getattr(velocity, "torch", velocity)[0].tolist(),
          source="Isaac Lab ArticulationData")

MuJoCo, from the compiled model (an actuator's forcerange is in actuator units, so times |gear|; the smaller of
that and the joint's actuatorfrcrange)::

    import mujoco
    m = mujoco.MjModel.from_xml_path("robot.xml")
    names, effort = [], []
    for a in range(m.nu):
        if m.actuator_trntype[a] != mujoco.mjtTrn.mjTRN_JOINT:
            continue
        j, bounds = m.actuator_trnid[a, 0], []
        if m.actuator_forcelimited[a]:
            bounds.append(max(abs(m.actuator_forcerange[a])) * abs(m.actuator_gear[a, 0]))
        if m.jnt_actfrclimited[j]:  # the joint's own actuatorfrcrange, already in joint units
            bounds.append(max(abs(m.jnt_actfrcrange[j])))
        if bounds:
            names.append(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j))
            effort.append(min(bounds))
    write(names, "limits_recorded.json", effort=effort, source="MuJoCo actuator_forcerange x |gear|")

From a shell, with the values already known::

    python -m robocad_check.record_limits --names FL_hip,FL_calf --effort 23.7,45.43 --out limits_recorded.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


def _row(values, what: str, count: int) -> list[float]:
    """One value per joint. A 2-D array (one row per environment) is accepted only when every row is
    the same; randomized limits differ across environments and have no single answer."""
    items = values.tolist() if hasattr(values, "tolist") else list(values)
    if items and all(isinstance(r, (list, tuple)) for r in items):
        rows = [[float(v) for v in r] for r in items]
        if any(r != rows[0] for r in rows[1:]):
            raise ValueError(f"{what} limits differ across environments (randomized?); pass one environment's row")
        items = rows[0]
    out = [float(v) for v in items]
    if len(out) != count:
        raise ValueError(f"{len(out)} {what} values and {count} joint names")
    if any(math.isnan(v) for v in out):
        raise ValueError(f"a {what} value is not a number")
    return out


def write(names, path, *, effort=None, velocity=None, source: str = "") -> Path:
    """Write ``{"joint_names", "effort", "velocity", "source"}``. ``effort`` / ``velocity``: any sequence of
    numbers (a list, a NumPy array, a CPU tensor's ``.tolist()``). An unlimited joint (inf) is written as
    null and not compared."""
    names = [str(n) for n in names]
    if not names:
        raise ValueError("no joint names were given, so there is nothing to record")
    if effort is None and velocity is None:
        raise ValueError("give effort or velocity limits (or both)")
    data: dict = {"joint_names": names}
    for what, values in (("effort", effort), ("velocity", velocity)):
        data[what] = None if values is None else [v if math.isfinite(v) else None for v in _row(values, what, len(names))]
    data["source"] = source
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m robocad_check.record_limits",
        description="Write a limits file for robocad-check limits --recorded from values your simulator loaded. "
                    "Nothing of yours is imported or run.",
    )
    parser.add_argument("--names", required=True, help="joint names, comma-separated")
    parser.add_argument("--effort", default=None, help="effort limits, comma-separated, in the order of --names")
    parser.add_argument("--velocity", default=None, help="velocity limits, comma-separated, in the order of --names")
    parser.add_argument("--source", default="", help="where the values came from (e.g. 'Isaac Lab ArticulationData')")
    parser.add_argument("--out", required=True, help="the JSON file to write")
    args = parser.parse_args(argv)

    def parse(text):
        return None if text is None else [float(v) for v in text.split(",") if v.strip()]

    try:
        write([n.strip() for n in args.names.split(",") if n.strip()], args.out, effort=parse(args.effort),
              velocity=parse(args.velocity), source=args.source)
    except ValueError as exc:
        print(f"record_limits: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
