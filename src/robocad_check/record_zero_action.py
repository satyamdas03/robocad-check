"""Write the joint targets a deployment wrapper sends at zero policy action, for ``robocad-check zero-action``.

robocad-check never runs or imports your wrapper. Compute the targets in your own environment, then hand
the array and the joint names to this helper (it only writes JSON)::

    import numpy as np
    from robocad_check.record_zero_action import write

    wrapper = build_wrapper_as_deployed()            # your code, unchanged
    action = np.zeros(wrapper.num_actions)           # zero policy action
    targets = wrapper.compute_joint_targets(action)  # whatever your wrapper sends to the sim or robot
    write(wrapper.joint_names, targets, "zero_action.json")

From a shell, with the values already known::

    python -m robocad_check.record_zero_action --names FL_hip,FL_thigh --targets 0.1,0.8 --out zero_action.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


def write(names, targets, path) -> Path:
    """Write ``{"joint_names": [...], "targets": [...]}``. ``targets`` may be any sequence of numbers (a
    list, a NumPy array, a CPU tensor's ``.tolist()``)."""
    names = [str(n) for n in names]
    if not names:
        raise ValueError("no joint names were given, so there is nothing to record")
    values = [float(v) for v in list(targets)]
    if len(names) != len(values):
        raise ValueError(f"{len(values)} targets and {len(names)} joint names")
    if not all(math.isfinite(v) for v in values):
        raise ValueError("a target is not a finite number")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"joint_names": names, "targets": values}, indent=1) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m robocad_check.record_zero_action",
        description="Write a zero-action targets file for robocad-check zero-action from values you already computed. "
                    "Nothing of yours is imported or run.",
    )
    parser.add_argument("--names", required=True, help="joint names, comma-separated, in the order of --targets")
    parser.add_argument("--targets", required=True, help="the joint targets your wrapper sent at zero action, comma-separated")
    parser.add_argument("--out", required=True, help="the JSON file to write")
    args = parser.parse_args(argv)
    try:
        write([n.strip() for n in args.names.split(",") if n.strip()],
              [float(v) for v in args.targets.split(",") if v.strip()], args.out)
    except ValueError as exc:
        print(f"record_zero_action: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
