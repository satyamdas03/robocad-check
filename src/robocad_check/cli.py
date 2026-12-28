"""``robocad-check``: run RoboCAD's robot-model checks over files in a repository.

Exit codes: 0 no blocking findings; 1 a row at or above ``--fail-on`` (with ``--baseline``: one
not in the baseline); 2 a file could not be checked, or bad usage. ``--fix`` does not change the exit code: it is set by the findings in the
files as they are, not by the corrected copies.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import inspect
import io
import re
import sys
import textwrap
from pathlib import Path

from robocad_check import __version__, baseline, core, datasheet, default_pose, engine, fixer, init_ci, isaac_cfg, limits, maker, meshes, one_change, report, trainpath, zero_action



# Above this many model files, a run says how many before it starts.
MANY_FILES = 200

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="robocad-check",
        description=textwrap.fill(
            "Physics checks for URDF, MJCF and USD robot models (mass, inertia, joints, meshes, tree). "
            "USD needs the [usd] extra: pip install 'robocad-check[usd]'.", 79,
        ),
        epilog=_subcommand_help(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("paths", nargs="*", help="files, folders or globs relative to --root (default: the whole root)")
    parser.add_argument("--root", default=".", help="repository root; output paths are relative to it (default: .)")
    parser.add_argument("--mesh-root", action="append", default=[], help="extra folder to search for meshes (repeatable)")
    parser.add_argument("--allow-skipped", action="store_true", help="exit 0 when no matched file had anything to check, instead of 2 (for a commit hook, which passes only the files you changed)")
    parser.add_argument("--exclude", action="append", default=[], help="glob of root-relative paths to leave out (repeatable)")
    parser.add_argument("--changed-since", default=None, metavar="REF", help="only models changed since REF, or whose meshes changed")
    parser.add_argument("--fail-on", choices=("fail", "warn", "never"), default="fail", help="lowest row status that fails the run (default: fail)")
    parser.add_argument("--json", dest="json_out", default=None, metavar="PATH", help="write the JSON report here")
    parser.add_argument("--sarif", default=None, metavar="PATH", help="write SARIF 2.1.0 here")
    parser.add_argument("--markdown", default=None, metavar="PATH", help="write the Markdown summary here")
    parser.add_argument(
        "--sarif-uri-prefix", default="", metavar="FOLDER",
        help="repository-relative folder put in front of SARIF paths, when --root is a subfolder of the repository",
    )
    parser.add_argument("--junit", default=None, metavar="PATH", help="write JUnit XML here (one testcase per check row)")
    parser.add_argument(
        "--baseline", default=None, metavar="PATH",
        help="a baseline file (from --write-baseline): findings in it are reported but do not fail the run",
    )
    parser.add_argument(
        "--write-baseline", default=None, metavar="PATH",
        help="write every current fail and warn finding to PATH as the new baseline, then judge the run against it",
    )
    parser.add_argument("-q", "--quiet", action="store_true", help="print nothing but errors")
    parser.add_argument(
        "--compare", default=None, metavar="PATH",
        help="the same robot in the other format (MJCF for a URDF, URDF for an MJCF), inside --root; adds the "
             "urdf_vs_mjcf and urdf_vs_mjcf_joints rows. Needs exactly one model file",
    )
    parser.add_argument(
        "--limits-config", action="append", default=[], metavar="PATH",
        help="a training config (.py, .yaml, or another robot file) inside --root (repeatable); adds a config_limits "
             "row comparing each URDF / MJCF's per-joint effort and velocity limits with it (see 'robocad-check limits')",
    )
    parser.add_argument(
        "--cad", action="store_true",
        help="CAD export check: add rows for a URDF (or xacro) straight out of a CAD exporter, before anyone "
             "simulates: joints left at the exporter's zero limits (a question, never a fail), centres of mass "
             "written in the root link's frame, and mesh paths into folders the repository does not have",
    )
    parser.add_argument(
        "--entry", default=None, metavar="PATH",
        help="the training script (inside --root): tag each file and its xml_strict / config_limits rows as on the "
             "training path or not reached; Python is read, never run",
    )
    parser.add_argument("--task", default=None, metavar="NAME", help="with --entry: the registered task the run trains")
    # Corrected-file output. Fixers register under the robocad_check.fixers entry-point group as
    # fix(path: Path, rows: list[dict], out_dir: Path, *, mesh_boxes=None) -> {"written", "diff",
    # "sentences"}; the built-in one (robocad_check.fixer) always runs.
    parser.add_argument("--fix", action="store_true", help="write a corrected copy and a .diff for each file with a fix that can be computed")
    parser.add_argument("--fix-dir", default="robocad-fixed", help="where --fix writes, mirroring the folders under --root (default: robocad-fixed)")
    parser.add_argument("--version", action="version", version=f"robocad-check {__version__}")
    return parser


def _write(path: str | None, text: str) -> None:
    if path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")


def gen_cfg_main(argv: list[str]) -> int:
    """``robocad-check gen-cfg ROBOT.urdf``: write an Isaac Lab ArticulationCfg module."""
    parser = argparse.ArgumentParser(prog="robocad-check gen-cfg", description="Write an Isaac Lab ArticulationCfg for a URDF. Not run in Isaac Lab: see the file header.")
    parser.add_argument("urdf")
    parser.add_argument("--out", default=None, metavar="PATH", help="write here (default: print to stdout)")
    parser.add_argument("--stiffness", type=float, default=None, help="actuator stiffness for every joint (required unless --gain-rule)")
    parser.add_argument("--damping", type=float, default=None, help="actuator damping for every joint (required unless --gain-rule)")
    parser.add_argument("--gain-rule", choices=("effort",), default=None, help="placeholder gains from the effort limit; labelled in the file")
    parser.add_argument("--asset-path", default=None, help="URDF path written into the spawn config (default: the URDF file name)")
    parser.add_argument("--floating-base", action="store_true", help="do not fix the base link")
    parser.add_argument("--keep-fixed-joints", action="store_true", help="do not merge fixed joints")
    args = parser.parse_args(argv)
    urdf = Path(args.urdf)
    if not urdf.is_file():
        print(f"robocad-check gen-cfg: {args.urdf!r} is not a file", file=sys.stderr)
        return 2
    try:
        text = isaac_cfg.generate(
            urdf,
            asset_path=args.asset_path or urdf.name,
            stiffness=args.stiffness,
            damping=args.damping,
            gain_rule=args.gain_rule,
            fix_base=not args.floating_base,
            merge_fixed_joints=not args.keep_fixed_joints,
        )
    except isaac_cfg.CfgError as exc:
        print(f"robocad-check gen-cfg: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"robocad-check gen-cfg: cannot read {args.urdf!r}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    if args.out:
        _write(args.out, text)
    else:
        sys.stdout.write(text)
    return 0


def check_cfg_main(argv: list[str]) -> int:
    """``robocad-check check-cfg ROBOT.urdf ROBOT_cfg.py``: check an ArticulationCfg file against its URDF."""
    parser = argparse.ArgumentParser(prog="robocad-check check-cfg", description="Check an Isaac Lab ArticulationCfg file against its URDF.")
    parser.add_argument("urdf")
    parser.add_argument("cfg")
    parser.add_argument("--json", dest="json_out", default=None, metavar="PATH", help="write the rows as JSON here")
    parser.add_argument("-q", "--quiet", action="store_true")
    args = parser.parse_args(argv)
    result = isaac_cfg.check_cfg(Path(args.urdf), Path(args.cfg))
    if args.json_out:
        _write(args.json_out, json.dumps(result, indent=2) + "\n")
    if not args.quiet:
        for row in result["checks"]:
            print(f"{row['status']:<6} {row['id']:<14} {row['explanation']}")
        print(f"exit {result['exit_code']}")
    return result["exit_code"]


def datasheet_main(argv: list[str]) -> int:
    """``robocad-check datasheet ROBOT.urdf SPEC.json``: a URDF against one cited maker-spec file."""
    parser = argparse.ArgumentParser(prog="robocad-check datasheet", description="Check a URDF against a cited maker-spec file (mass, joint limits, reach, and a rated payload).")
    parser.add_argument("urdf")
    parser.add_argument("spec")
    parser.add_argument("--json", dest="json_out", default=None, metavar="PATH", help="write the rows as JSON here")
    parser.add_argument("-q", "--quiet", action="store_true")
    args = parser.parse_args(argv)
    result = datasheet.check(Path(args.urdf), Path(args.spec))
    if args.json_out:
        _write(args.json_out, json.dumps(result, indent=2, default=str) + "\n")
    if not args.quiet:
        if result["exit_code"] == 2 and {row["status"] for row in result["checks"]} == {"skipped"}:
            print(f"Not compared: no value in {Path(args.urdf).name} was checked against {Path(args.spec).name}, which cites none that applies. This is not a pass.")
        print(f"robot {result['robot'] or '?'}")
        for row in result["checks"]:
            print(f"{row['status']:<7} {row['id']:<12} {row['explanation']}")
        print(f"exit {result['exit_code']}")
    return result["exit_code"]


def maker_values_main(argv: list[str]) -> int:
    """``robocad-check maker-values MODEL``: joint and actuator limits against RoboCAD's sourced maker table."""
    parser = argparse.ArgumentParser(
        prog="robocad-check maker-values",
        description=(
            "Compare a URDF's joint effort and velocity, or an MJCF's actuator forcerange, with maker-published "
            "servo and arm values (each with its source URL). A joint is compared only when one group applies; "
            "otherwise it is refused, and the summary says why."
        ),
    )
    parser.add_argument("model", nargs="?", help="a .urdf or MJCF .xml file")
    parser.add_argument("--group", default=None, help="use this table group for every joint (see --groups)")
    parser.add_argument("--map", action="append", default=[], metavar="JOINT=GROUP[:KEY]", help="name the group for one joint (repeatable; wins over --group)")
    parser.add_argument("--table", default=None, metavar="PATH", help="extra or replacement rows (CSV, JSON, or YAML with the [yaml] extra; same columns as the built-in table)")
    parser.add_argument("--groups", action="store_true", help="list the table's groups and exit")
    parser.add_argument("--json", dest="json_out", default=None, metavar="PATH", help="write the findings as JSON here")
    parser.add_argument("-q", "--quiet", action="store_true")
    args = parser.parse_args(argv)
    try:
        table = maker.load_table(args.table)
        if args.groups:
            print("\n".join(maker.group_lines(table)))
            return 0
        if not args.model:
            raise maker.UsageError("name a .urdf or MJCF .xml file, or pass --groups")
        result = maker.check(Path(args.model), table, maker.parse_map(args.map, table), args.group)
    except maker.UsageError as exc:
        print(f"robocad-check maker-values: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - an unreadable file or table is reported, not raised
        print(f"robocad-check maker-values: cannot check {args.model or args.table!r}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    if args.json_out:
        _write(args.json_out, json.dumps(result, indent=2, default=str) + "\n")
    if not args.quiet:
        print("\n".join(maker.lines(result)))
    return result["exit_code"]


def default_pose_main(argv: list[str]) -> int:
    """``robocad-check default-pose MODEL CONFIG``: a model's default joint angles against a training config's."""
    parser = argparse.ArgumentParser(
        prog="robocad-check default-pose",
        description=(
            "Compare a model's default joint angles (MJCF keyframe, else qpos0; a URDF states none) with a training "
            "config's default angles (legged_gym default_joint_angles, or Isaac Lab init_state joint_pos). "
            "Per joint: model value, config value, difference. It says where they differ, not which is right."
        ),
    )
    parser.add_argument("model", help="a .urdf or MJCF .xml file")
    parser.add_argument("config", help="a Python training config (read, never run)")
    parser.add_argument("--key", default=None, metavar="NAME", help="the MJCF keyframe to use when the file has more than one")
    parser.add_argument("--line", type=int, default=None, metavar="N", help="the line of the dict to use when the config has more than one")
    parser.add_argument("--json", dest="json_out", default=None, metavar="PATH", help="write the result as JSON here")
    parser.add_argument("-q", "--quiet", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = default_pose.check(Path(args.model), Path(args.config), key=args.key, line=args.line)
    except default_pose.UsageError as exc:
        print(f"robocad-check default-pose: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - an unreadable file is reported, not raised
        print(f"robocad-check default-pose: cannot read the files: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    if args.json_out:
        _write(args.json_out, json.dumps(result, indent=2) + "\n")
    if not args.quiet:
        print("\n".join(default_pose.lines(result)))
    return result["exit_code"]


def zero_action_main(argv: list[str]) -> int:
    """``robocad-check zero-action TARGETS CONFIG``: a deploy wrapper's joint targets at zero action against the training reference."""
    parser = argparse.ArgumentParser(
        prog="robocad-check zero-action",
        description=(
            "Compare the joint targets a deployment wrapper sends at zero policy action (a dump you record with "
            "python -m robocad_check.record_zero_action, a name,value CSV, or a deploy YAML's default_angles) with the "
            "training reference angles (legged_gym default_joint_angles, Isaac Lab init_state joint_pos, or a YAML "
            "default_joint_angles map), and with the model's keyframe when --model is given. Nothing of yours is run. "
            "It says where they differ, not which is right."
        ),
    )
    parser.add_argument("targets", help="the wrapper's targets at zero action: .json, .csv, or a deploy .yaml")
    parser.add_argument("config", help="the training config: Python (read, never run) or YAML")
    parser.add_argument("--model", default=None, metavar="MJCF", help="add the model's keyframe (else qpos0) as a third column; "
                        "its actuator order pairs a target list that has no joint names")
    parser.add_argument("--order", default=None, metavar="FILE", help="joint names for a target list with no names: one per line, or a JSON/YAML list")
    parser.add_argument("--key", default=None, metavar="NAME", help="the MJCF keyframe to use when the model has more than one")
    parser.add_argument("--line", type=int, default=None, metavar="N", help="the line of the dict to use when the config has more than one")
    parser.add_argument("--json", dest="json_out", default=None, metavar="PATH", help="write the result (with its report row) as JSON here")
    parser.add_argument("--sarif", dest="sarif_out", default=None, metavar="PATH", help="write the zero_action row as SARIF here")
    parser.add_argument("-q", "--quiet", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = zero_action.check(Path(args.targets), Path(args.config), model=Path(args.model) if args.model else None,
                                   order=Path(args.order) if args.order else None, key=args.key, line=args.line)
    except zero_action.UsageError as exc:
        print(f"robocad-check zero-action: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - an unreadable file is reported, not raised
        print(f"robocad-check zero-action: cannot read the files: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    row = zero_action.row(result)
    if args.json_out:
        _write(args.json_out, json.dumps({**result, "row": row}, indent=2) + "\n")
    if args.sarif_out:
        item = core.FileReport(path=Path(args.targets).as_posix(), format="zero_action", status="checked", rows=[row])
        _write(args.sarif_out, report.dumps(report.to_sarif([item])))
    if not args.quiet:
        print("\n".join(zero_action.lines(result)))
    return result["exit_code"]


def one_change_main(argv: list[str]) -> int:
    """``robocad-check one-change A B --out DIR``: one copy of B per pair-compare difference, each with one value from A."""
    parser = argparse.ArgumentParser(
        prog="robocad-check one-change",
        description=(
            "Compare a URDF and an MJCF as --compare does; for each difference, write a copy of file B with only that "
            "one value set from file A, plus index.json and index.md listing each copy and its one change. The inputs "
            "are never written. A difference with no single element to set is listed with the reason."
        ),
    )
    parser.add_argument("a", help="file A: the values come from here")
    parser.add_argument("b", help="file B: the copies are of this file")
    parser.add_argument("--out", required=True, metavar="DIR", help="a new or empty folder for the copies and the index")
    parser.add_argument("--json", dest="json_out", default=None, metavar="PATH", help="also write the index as JSON here")
    parser.add_argument("-q", "--quiet", action="store_true")
    args = parser.parse_args(argv)
    try:
        index = one_change.run(Path(args.a), Path(args.b), Path(args.out))
    except one_change.UsageError as exc:
        print(f"robocad-check one-change: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - an unreadable file is reported, not raised
        print(f"robocad-check one-change: cannot read the files: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    if args.json_out:
        _write(args.json_out, json.dumps(index, indent=2, default=list) + "\n")
    if not args.quiet:
        print("\n".join(one_change.index_lines(index)[2:]))
        print(f"Index: {Path(args.out) / 'index.md'}")
    return index["exit_code"]


def limits_main(argv: list[str]) -> int:
    """``robocad-check limits MODEL CONFIG [CONFIG...]``: per-joint effort and velocity limits, robot file vs training configs (and joint travel, robot file vs robot file)."""
    parser = argparse.ArgumentParser(
        prog="robocad-check limits",
        description=(
            "Compare a URDF's or MJCF's per-joint effort and velocity limits with training configs (Isaac Lab actuator "
            "configs, legged_gym-style dicts, YAML) or another robot file. Per joint: model value, config value, ratio. "
            "Configs are read, never run. It says where they differ, not which is right."
        ),
    )
    parser.add_argument("model", help="a .urdf or MJCF .xml file")
    parser.add_argument("configs", nargs="*", metavar="CONFIG", help=".py, .yaml / .yml, .urdf or MJCF .xml")
    parser.add_argument("--recorded", action="append", default=[], metavar="FILE",
                        help="limits recorded in your own simulator (python -m robocad_check.record_limits writes it); repeatable")
    parser.add_argument("--entry", default=None, metavar="PATH", help="the training script: tag each file on the training path or not (read, never run)")
    parser.add_argument("--task", default=None, metavar="NAME", help="with --entry: the registered task the run trains (Isaac Lab id or legged_gym name)")
    parser.add_argument("--root", default=".", help="the repository a config's imports and the --entry walk stay inside (default: .)")
    parser.add_argument("--sim-dt", type=float, default=None, metavar="S",
                        help="the training physics step in seconds, when the config files do not set it (Isaac Lab env base class)")
    parser.add_argument("--decimation", type=float, default=None, metavar="N",
                        help="physics steps per policy step in training, when the config files do not set it")
    parser.add_argument("--mujoco-decimation", type=float, default=None, metavar="N",
                        help="physics steps per policy step in your MuJoCo runner (an MJCF model's timestep times this is its policy period)")
    parser.add_argument("--json", dest="json_out", default=None, metavar="PATH", help="write the result as JSON here")
    parser.add_argument("--markdown", dest="markdown_out", default=None, metavar="PATH",
                        help="write the config_limits row (with its cost) as a Markdown section here (the Action adds it to the PR comment)")
    parser.add_argument("-q", "--quiet", action="store_true")
    args = parser.parse_args(argv)
    if not args.configs and not args.recorded:
        print("robocad-check limits: give at least one CONFIG or --recorded FILE", file=sys.stderr)
        return 2
    shown_model, shown_configs = args.model, list(args.configs)  # pkg: names stay as written in reports
    try:
        args.model = str(_package_path(args.model))
        args.configs = [str(_package_path(c)) for c in args.configs]
    except FileNotFoundError as exc:
        print(f"robocad-check limits: {exc}", file=sys.stderr)
        return 2
    try:
        result = limits.check(Path(args.model), [Path(c) for c in args.configs], root=Path(args.root),
                              recorded=[Path(r) for r in args.recorded], sim_dt=args.sim_dt, decimation=args.decimation,
                              mujoco_decimation=args.mujoco_decimation)
        if args.entry:
            walk = trainpath.walk(Path(args.entry), Path(args.root), args.task)
            limits.tag(result, walk, Path(args.model), [Path(c) for c in args.configs])
    except (limits.UsageError, trainpath.UsageError) as exc:
        print(f"robocad-check limits: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - an unreadable file is reported, not raised
        print(f"robocad-check limits: cannot read the files: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    from robocad_check import cost

    row = cost.attach([limits.row(result)], "limits")[0]
    result["row"] = row
    if args.json_out:
        _write(args.json_out, json.dumps(result, indent=2) + "\n")
    if args.markdown_out:
        _write(args.markdown_out, report.training_markdown(row, shown_model, shown_configs, result["exit_code"]))
    if not args.quiet:
        print("\n".join(limits.lines(result)))
        if row.get("cost"):
            print(f"cost: {row['cost']}")
    return result["exit_code"]


def _package_path(text: str) -> Path:
    """``pkg:NAME/rel/path``: a file inside an installed Python package (the robot file a training repo takes
    from a library, such as an asset zoo). The package is found, never imported. Any other text is a path."""
    if not text.startswith("pkg:"):
        return Path(text)
    import importlib.machinery
    import sys as _sys

    name, _, rest = text[4:].partition("/")
    for entry in _sys.path:
        spec = importlib.machinery.PathFinder.find_spec(name, [entry or "."])
        if spec is not None and spec.submodule_search_locations:
            path = Path(list(spec.submodule_search_locations)[0]) / rest
            if path.is_file():
                return path
            raise FileNotFoundError(f"{text}: no file {rest} in the installed package {name} ({path.parent})")
    raise FileNotFoundError(f"{text}: no installed package named {name} (install it, or give the file's path)")



def init_ci_main(argv: list[str]) -> int:
    """``robocad-check init-ci``: set up the GitHub Action in one command (workflow, optional baseline, badge)."""
    return init_ci.main(argv, main)


SUBCOMMANDS = {
    "gen-cfg": gen_cfg_main, "check-cfg": check_cfg_main, "datasheet": datasheet_main, "maker-values": maker_values_main,
    "default-pose": default_pose_main, "one-change": one_change_main, "limits": limits_main,
    "zero-action": zero_action_main, "init-ci": init_ci_main,
}


def _subcommand_help() -> str:
    """The top-level --help epilog: each subcommand and the first line of its docstring."""
    width = max(len(name) for name in SUBCOMMANDS)
    lines = ["subcommands (run 'robocad-check NAME --help' for each):"]
    for name, run in SUBCOMMANDS.items():
        summary = (run.__doc__ or "").strip().splitlines()[0] if run.__doc__ else ""
        summary = summary.split(": ", 1)[1] if summary.startswith("``") and ": " in summary else summary
        lines.append(f"  {name:<{width}}  {summary}")
    return "\n".join(lines)


def _fixers() -> dict:
    """name -> callable. The built-in fixer is always there (also when run from source, with no
    entry points installed) and is looked up at call time; plugins add to it."""
    found = {"builtin": lambda *a, **k: fixer.fix(*a, **k)}
    for name, entry in core._plugins("robocad_check.fixers").items():
        if name != "builtin":
            found[name] = entry.load()
    return found


def _accepts(func, name: str) -> bool:
    """True when ``func`` takes keyword ``name`` (or **kwargs)."""
    try:
        params = inspect.signature(func).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == name or p.kind is inspect.Parameter.VAR_KEYWORD for p in params)


def _run_fixers(fixers: dict, files: list, root: Path, mesh_roots: list[Path], fix_dir: Path) -> dict[str, list[str]]:
    """Run every fixer on each checked file; corrected copies go to ``fix_dir`` under the file's
    root-relative folder. Returns the fix sentences per file. The note names the copy relative to
    ``--fix-dir`` so no local path lands in the reports."""
    sentences: dict[str, list[str]] = {}
    for item in files:
        if item.status != "checked" or not item.rows:
            continue
        if item.format == "mjcf" and any(row.get("id") == "mesh_path_unsafe" for row in item.rows):
            continue  # MuJoCo was not run on it; the fixer would read the same paths
        if any(row.get("id") == "xml_strict" for row in item.rows):
            # A corrected copy is written by a strict XML parser, which rejects this file.
            item.note = (item.note + " " if item.note else "") + (
                "No corrected copy: a strict XML parser rejects this file (see xml_strict); remove the nested comment first.")
            continue
        path = root / item.path
        boxes = frame_boxes = None
        if item.format == "urdf":
            measured = meshes.measure(path, engine.extra_module(), mesh_roots, root)
            boxes = measured.extra_boxes or None
            frame_boxes = measured.frame_boxes or None  # the frame-shift gate's boxes (first visual, raw)
        out_dir = fix_dir.joinpath(*Path(item.path).parent.parts)
        for name, run_fix in fixers.items():
            try:
                kwargs = {"mesh_boxes": boxes}
                if _accepts(run_fix, "frame_mesh_boxes"):  # plugin fixers written before 9 Dec lack it
                    kwargs["frame_mesh_boxes"] = frame_boxes
                result = run_fix(path, item.rows, out_dir, **kwargs)
            except Exception as exc:
                print(f"robocad-check: fixer {name} failed on {item.path}: {type(exc).__name__}: {exc}", file=sys.stderr)
                item.note = (item.note + " " if item.note else "") + f"Fixer {name} failed: {type(exc).__name__}."
                continue
            sentences.setdefault(item.path, []).extend(result.get("sentences") or [])
            if result.get("written"):
                shown = item.path
                item.note = (item.note + " " if item.note else "") + f"Fixed copy in --fix-dir: {shown} and {shown}.diff."
    return sentences


def _had_a_verdict(item) -> bool:
    """True when some check judged this file. Reading it is not one: a USD stage with no physics reads fine and
    every check on it is skipped."""
    return any(row.get("status") in ("fail", "warn") or (row.get("status") == "pass" and row.get("id") not in ("parse", "xml_strict"))
               for row in item.rows)


def _nothing_done(files: list, every: list, compare: str | None, limits_configs: list[tuple[str, str]], allow_skipped: bool) -> list[str]:
    """What this run was asked to check or compare and did not, one sentence each: never a silent pass (0.1.28).
    ``files``: the files judged; ``every``: each file matched, so a change that touches no model is still a pass. ``limits_configs``:
    (as given, root-relative)."""
    if any(item.status == "error" for item in files):
        return []  # said per file, and exit 2 already: ``files``, the ones judged, set the exit code
    checked = [item for item in every if item.status == "checked" and _had_a_verdict(item)]
    if not checked:
        if allow_skipped:
            return []
        first = next((item for item in every if item.status == "error"), every[0])
        why = first.note.rstrip(".") or "it states no mass, inertia or joint to check"
        return [f"nothing was checked: none of the {len(every)} file(s) matched had anything to check ({first.path}: {why})."]
    out = []
    if compare and not any(core.pair_compared(item.rows) for item in checked):
        out.append(f"--compare {compare}: nothing was compared: no link or joint of the two files could be paired.")
    for given, name in limits_configs:
        used = False
        for row in (row for item in checked for row in item.rows if row.get("id") == "config_limits"):
            measured = row.get("measured") or {}
            used = used or ("compared" in measured and name not in {skip["file"] for skip in measured.get("not_compared", [])})
        if not used:
            out.append(f"--limits-config {given}: nothing was compared: no limit in it could be held against a model file.")
    return out


def _compare_path(text: str, root: Path, mesh_roots: list[Path], candidates: list[Path]) -> tuple[Path | None, str]:
    """The --compare file, or the reason it cannot be used. It must sit inside --root (it comes from
    the same pull request as the model), be a URDF or MJCF, and pair with exactly one model file."""
    given = Path(text)
    path = given if given.is_absolute() else root / given
    try:
        resolved = path.resolve()
        resolved.relative_to(root.resolve())
    except (OSError, ValueError):
        return None, "the file must be inside --root"
    if not resolved.is_file():
        return None, "file not found"
    if resolved.suffix.lower() not in (".urdf", ".xml", ".mjcf"):
        return None, "must be a URDF or MJCF file"
    if len(candidates) != 1:
        return None, f"needs exactly one model file to compare with; {len(candidates)} matched"
    if candidates[0].suffix.lower() in core.USD_SUFFIXES:
        return None, "works with URDF, MJCF and xacro models, not USD"
    if resolved.suffix.lower() in (".xml", ".mjcf") and core.mjcf_unsafe_paths(resolved, root, mesh_roots):
        return None, "the MJCF names paths outside the repository, so MuJoCo was not run on it"
    return resolved, ""


def _limits_config_path(text: str, root: Path) -> tuple[Path | None, str]:
    """A --limits-config file, or the reason it cannot be used. Like --compare, it must sit inside --root."""
    given = Path(text)
    path = given if given.is_absolute() else root / given
    try:
        resolved = path.resolve()
        resolved.relative_to(root.resolve())
    except (OSError, ValueError):
        return None, "the file must be inside --root"
    if not resolved.is_file():
        return None, "file not found"
    if resolved.suffix.lower() not in (".py", *limits.YAML_SUFFIXES, *limits.MODEL_SUFFIXES):
        return None, "must be .py, .yaml / .yml, .urdf or an MJCF .xml"
    return resolved, ""


def _console_safe() -> None:
    """A model file may hold any character (``upper="0。611"``) and reports quote it. A console that
    cannot show a character (Windows cp1252) prints it as ``\\u3002`` instead of crashing."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="backslashreplace")
        except (AttributeError, ValueError, io.UnsupportedOperation):
            pass


class _LogSafe:
    """A text stream that a robot file cannot use to give orders to a CI log or a terminal (28 Dec 2026).

    Link, joint and mesh names are printed, and an XML name can hold a line break (``&#10;``). GitHub Actions
    runs a log line that starts with ``::`` as a command, so a name could add a false error or hide text. A
    line that starts so, whatever printed it, gets a space between the colons; ``##[`` gets one too, and
    control characters other than tab and line ends (a terminal's escape codes) are dropped."""

    _CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
    _COMMAND = re.compile(r"(^|[\r\n])(\s*):(?=:)")

    def __init__(self, stream):
        self._stream = stream
        self._line = ""  # what this line holds so far

    def write(self, text: str) -> int:
        clean = self._CONTROL.sub("", text)
        joined = self._COMMAND.sub(r"\1\2: ", (self._line if not self._line.strip() else "x") + clean)
        clean = joined[len(self._line) if not self._line.strip() else 1:].replace("##[", "## [")
        self._line = re.split(r"[\r\n]", self._line + clean)[-1]
        self._stream.write(clean)
        return len(text)

    def __getattr__(self, name):
        return getattr(self._stream, name)


def main(argv: list[str] | None = None) -> int:
    _console_safe()
    with contextlib.redirect_stdout(_LogSafe(sys.stdout)), contextlib.redirect_stderr(_LogSafe(sys.stderr)):
        return _main(argv)


def _main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] in SUBCOMMANDS:
        return SUBCOMMANDS[raw[0]](raw[1:])
    args = build_parser().parse_args(argv)
    root = Path(args.root)
    core.forget_xacro_drops()  # a new run reads the folder again
    if not root.is_dir():
        print(f"robocad-check: root {args.root!r} is not a folder", file=sys.stderr)
        return 2
    fixers = _fixers() if args.fix else {}
    mesh_roots = [Path(p) if Path(p).is_absolute() else root / p for p in args.mesh_root]

    # A typo or a non-model path must not pass silently: every explicit path has to name a model file.
    unmatched = [item for item in args.paths if not any(core.is_model(p) for p in core.collect([item], root, args.exclude))]
    if unmatched:
        for item in unmatched:
            print(f"robocad-check: no model file matched: {item}", file=sys.stderr)
        return 2
    prefix = args.sarif_uri_prefix.replace("\\", "/")
    parts = [p for p in prefix.split("/") if p not in ("", ".")]
    if prefix.startswith("/") or any(p == ".." or ":" in p for p in parts):
        print(f"robocad-check: --sarif-uri-prefix {args.sarif_uri_prefix!r} must be a relative folder inside the repository", file=sys.stderr)
        return 2
    known = None
    if args.baseline and not args.write_baseline:
        try:
            known = baseline.load(Path(args.baseline))
        except baseline.BaselineError as exc:
            print(f"robocad-check: --baseline {args.baseline}: {exc}", file=sys.stderr)
            return 2
    candidates = [p for p in core.collect(args.paths, root, args.exclude) if core.is_model(p)]
    if not candidates:
        print(f"robocad-check: no model file found under --root {args.root}", file=sys.stderr)
        return 2
    selection = {"mode": "all", "base": None, "note": "", "sarif_covers": "all matched files"}
    selected = candidates
    if args.changed_since:
        changed = core.changed_since(args.changed_since, root)
        if changed is None:
            selection.update(base=args.changed_since, note=f"Could not diff against {args.changed_since}; checked every matching file.")
        else:
            # A model is selected when it changed, or when any path one of its meshes could live at
            # changed: that includes a mesh deleted or renamed away, which no longer resolves.
            selected = [p for p in candidates if core.rel(p, root) in changed or core.mesh_paths(p, root, mesh_roots) & changed]
            selection.update(
                mode="changed", base=args.changed_since,
                note=f"Checked {len(selected)} of {len(candidates)} model file(s): those changed since {args.changed_since[:12]} or using a changed mesh.",
            )

    if len(candidates) > MANY_FILES:
        # A bare run in a big repository checks every model under it; say so before the wait.
        print(f"robocad-check: checking {len(candidates)} model files under {args.root} "
              "(pass a file or folder to check fewer)", file=sys.stderr, flush=True)

    # Every matched file is checked, because code scanning treats each SARIF upload as the whole
    # picture for its category: a SARIF holding only the changed files would mark the alerts on
    # every other model as fixed. The exit code, Markdown and JSON cover the selected files only.
    compare = None
    if args.compare:
        compare, problem = _compare_path(args.compare, root, mesh_roots, candidates)
        if problem:
            print(f"robocad-check: --compare {args.compare}: {problem}", file=sys.stderr)
            return 2
    limits_configs, limits_given = [], []
    for text in args.limits_config:
        config, problem = _limits_config_path(text, root)
        if problem:
            print(f"robocad-check: --limits-config {text}: {problem}", file=sys.stderr)
            return 2
        limits_configs.append(config)
        limits_given.append((text, core.rel(config, root)))
    walk = None
    if args.entry:
        try:
            walk = trainpath.walk(Path(args.entry), root, args.task)
        except trainpath.UsageError as exc:
            print(f"robocad-check: {exc}", file=sys.stderr)
            return 2
    every = [r for r in (core.check_file(p, root, mesh_roots, compare=compare, limits_configs=limits_configs, cad=args.cad) for p in candidates) if r is not None]
    core.sibling_rows(every)
    if walk is not None:
        for item in every:
            trainpath.tag_report(item, walk, root)
    keep = {core.rel(p, root) for p in selected}
    files = [r for r in every if r.path in keep]

    fix_sentences: dict[str, list[str]] = {}
    if fixers:
        fix_sentences = _run_fixers(fixers, files, root, mesh_roots, Path(args.fix_dir))

    if args.write_baseline:
        # Every matched file, as the SARIF: a changed-only run must not drop the other files' entries.
        _write(args.write_baseline, baseline.dumps(every))
        known = baseline.load(Path(args.write_baseline))
    baseline_info = baseline.apply(every, known, scope=keep) if known is not None else None

    blocking = {"fail": {"fail"}, "warn": {"fail", "warn"}, "never": set()}[args.fail_on]
    statuses = {row.get("status") for item in files for row in item.rows if row.get("baseline") != "unchanged"}
    if any(item.status == "error" for item in files):
        code = 2
    elif statuses & blocking:
        code = 1
    else:
        code = 0
    undone = _nothing_done(files, every, args.compare, limits_given, args.allow_skipped)
    # for the Action, which must not judge by the words on stderr: a file name is on stderr too
    nothing_checked = any(text.startswith("nothing was checked: ") for text in undone) and all(item.status != "error" for item in every)
    if undone:
        code = code or 2
        said = " ".join(text[0].upper() + text[1:] for text in undone) + " This is not a pass."
        selection["note"] = f"{selection['note']} {said}".strip()
        for text in undone:
            print(f"robocad-check: {text}", file=sys.stderr)

    engine_info = {"mode": engine.MODE, "sha256": core.engine_hashes()}
    _write(args.json_out, report.dumps(report.to_json(files, nothing_checked=nothing_checked, exit_code=code, fail_on=args.fail_on, selection=selection, engine=engine_info, baseline=baseline_info,
                                                      training_path=walk.summary() if walk is not None else None)))
    _write(args.sarif, report.dumps(report.to_sarif(every, uri_prefix="/".join(parts))))
    _write(args.junit, report.to_junit(files, fail_on=args.fail_on))
    markdown = report.to_markdown(files, exit_code=code, fail_on=args.fail_on, selection=selection, baseline=baseline_info)
    _write(args.markdown, markdown)
    if not args.quiet:
        for item in files:
            if item.status != "checked":
                print(f"{item.status:<8} {item.path}: {item.note}")
                continue
            print(f"checked  {item.path}: {item.count('fail')} fail, {item.count('warn')} warn, {item.count('pass')} pass")
            for row in item.rows:
                if row.get("status") in ("fail", "warn"):
                    locations = row.get("locations", [])[:5]
                    if item.format == "usd":  # a prim has no line number in the console: name it only
                        where = ", ".join(loc["name"] or "file" for loc in locations)
                    else:
                        where = ", ".join(f"{loc['name'] or 'file'}:{loc['line']}" for loc in locations)
                    print(f"  {row['status']:<5} {row['id']:<20} {row.get('explanation', '')} [{where}]")
                    if row.get("cost"):
                        print(f"  {'':<5} {'cost':<20} {row['cost']}")
                elif row.get("question"):
                    print(f"  question, not counted: {row['id']}: {row.get('explanation', '')}")
            for sentence in fix_sentences.get(item.path, []):
                print(f"  fix   {sentence}")
        if selection["note"]:
            print(selection["note"])
        if baseline_info is not None:
            print(f"baseline: {baseline_info['new']} new, {baseline_info['unchanged']} known, {len(baseline_info['fixed'])} no longer found")
        print(f"exit {code}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
