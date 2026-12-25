"""``robocad-check init-ci``: set up the robocad-check GitHub Action in one command.

Writes ``.github/workflows/robocad-check.yml``: every pull request (and push to main or master) that
touches a robot model or a mesh is checked, one summary comment is posted on the pull request and
updated in place, and the check fails at ``--fail-on``. With ``--baseline`` it also records today's
findings in ``.robocad-baseline.json`` so that only new findings block. It never overwrites a file
without ``--force``. It prints the badge for the README, which links to the repository's live
report page: the site fetches the public files at that commit and runs the same checks in the browser.
"""
from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

WORKFLOW = Path(".github") / "workflows" / "robocad-check.yml"
BASELINE = ".robocad-baseline.json"
SITE = "https://robocad-twin-check.netlify.app"
BADGE_IMG = "https://img.shields.io/badge/checked%20with-RoboCAD-0070a8"
PATHS = ('["**/*.urdf", "**/*.xacro", "**/*.xml", "**/*.mjcf", "**/*.usd", "**/*.usda", "**/*.usdc", "**/*.usdz", '
         '"**/*.stl", "**/*.obj", "**/*.dae", ".robocad-baseline.json"]')

TEMPLATE = """\
# Written by `robocad-check init-ci`. Checks the URDF, MJCF and USD files each pull request touches,
# and their meshes, and posts one summary comment on the pull request. Docs:
# https://github.com/satyamdas03/robocad-check#github-action
name: Robot model check

on:
  pull_request:{paths}
  push:
    branches: [main, master]{paths}

permissions:
  contents: read
  pull-requests: write     # the summary comment
  security-events: write   # findings as code-scanning alerts on the changed line (skipped where code scanning is off)

jobs:
  robot-model-check:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
        with:
          fetch-depth: 0   # lets the check see what changed
      - uses: satyamdas03/robocad-check@v1
        with:
          fail-on: {fail_on}   # lowest row status that fails the check: fail, warn or never
          comment: "true"
          usd: "{usd}"
{cad}{baseline}{training}"""


def github_slug(remote: str) -> str | None:
    """``owner/name`` from a github.com remote URL (https or ssh), else None."""
    m = re.match(r"^(?:https?://(?:[^@/]+@)?github\.com/|git@github\.com:|ssh://git@github\.com/)([^/\s]+)/([^/\s]+?)(?:\.git)?/?$",
                 remote.strip())
    return f"{m.group(1)}/{m.group(2)}" if m else None


def _origin(root: Path) -> str | None:
    try:
        out = subprocess.run(["git", "remote", "get-url", "origin"], cwd=root, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def badge(slug: str | None) -> str:
    repo = slug or "OWNER/NAME"
    return f"[![Checked with RoboCAD]({BADGE_IMG})]({SITE}/#/repo?repo={repo})"


def workflow_text(fail_on: str = "fail", usd: bool = True, baseline: bool = False,
                  training: list[str] | None = None, packages: list[str] | None = None, cad: bool = False) -> str:
    """The workflow. With training lines it also checks each training setup against its robot file, and runs
    on every change (no paths filter), since a pull request may touch only a training config."""
    extra = f"          baseline: {BASELINE}   # findings recorded here are reported but do not fail\n" if baseline else ""
    train = ""
    if training:
        train = ("          # robot file vs training config: motor limits, plus gains, armature and timing where both state them\n"
                 "          training: |\n" + "".join(f"            {line}\n" for line in training))
        if packages:
            train += "          training-packages: |\n" + "".join(f"            {pkg}\n" for pkg in packages)
        train += "          training-fail-on: warn   # a training setup that differs from its robot file fails the check\n"
    paths = "" if training else f"\n    paths: {PATHS}"
    text = TEMPLATE
    if training:
        text = text.replace("# and their meshes, and posts one summary comment on the pull request. Docs:",
                            "# and their meshes, and each training setup below against its robot file on every change, and\n"
                            "# posts one summary comment on the pull request. Docs:", 1)
    return text.format(paths=paths, fail_on=fail_on, usd="true" if usd else "false", baseline=extra, training=train,
                       cad='          cad: "true"   # CAD export check on URDF and xacro files\n' if cad else "")


def main(argv: list[str], run_check) -> int:
    """``robocad-check init-ci``: set up the GitHub Action (workflow file, optional baseline, badge).

    ``run_check`` is the main ``robocad-check`` entry point, used to write the baseline."""
    parser = argparse.ArgumentParser(prog="robocad-check init-ci", description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", default=".", help="repository root (default: .)")
    parser.add_argument("--fail-on", choices=("fail", "warn", "never"), default="fail",
                        help="lowest row status that fails the pull request check (default: fail)")
    parser.add_argument("--baseline", action="store_true",
                        help=f"record today's findings in {BASELINE} so only new findings fail")
    parser.add_argument("--no-usd", action="store_true", help="do not check USD files (skips installing usd-core in CI)")
    parser.add_argument("--cad", action="store_true", help="also run the CAD export check on URDF and xacro files (robocad-check --cad)")
    parser.add_argument("--force", action="store_true", help="overwrite an existing workflow or baseline file")
    parser.add_argument("--training", action="append", default=[], metavar='"MODEL CONFIG..."',
                        help="also check a training setup against its robot file on every change (as robocad-check limits "
                             "MODEL CONFIG...; pkg:NAME/path for a file in an installed package); repeatable")
    parser.add_argument("--training-package", action="append", default=[], metavar="NAME",
                        help="a package a --training line reads with pkg: (installed in CI with --no-deps); repeatable")
    args = parser.parse_args(argv)

    root = Path(args.root)
    target = root / WORKFLOW
    base = root / BASELINE
    clash = [p for p in (target, base if args.baseline else None) if p is not None and p.exists()]
    if clash and not args.force:
        names = ", ".join(p.relative_to(root).as_posix() for p in clash)
        print(f"robocad-check init-ci: {names} already exists; nothing written. Run again with --force to replace it.",
              file=__import__("sys").stderr)
        return 2
    if args.baseline:
        code = run_check(["--root", str(root), "--write-baseline", str(base), "--fail-on", "never", "-q"]
                         + (["--cad"] if args.cad else []))
        if code == 2 or not base.is_file():
            print("robocad-check init-ci: could not write the baseline (a file could not be checked, or there was nothing to check); nothing else written.",
                  file=__import__("sys").stderr)
            return 2
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(workflow_text(args.fail_on, not args.no_usd, args.baseline,
                                           [t.strip() for t in args.training if t.strip()], args.training_package, args.cad), encoding="utf-8", newline="\n")

    slug = github_slug(_origin(root) or "")
    lines = [f"Wrote {WORKFLOW.as_posix()}" + (f" and {BASELINE}" if args.baseline else "") + ".",
             ("Commit and push it; every push and pull request now gets a check (robot files and training setup) and one comment."
              if args.training else
              "Commit and push it; the next pull request that touches a robot model gets a check and one comment."),
             "",
             "Badge for your README (links to the live report for this repository):",
             "",
             badge(slug)]
    if slug is None:
        lines.append("(Replace OWNER/NAME with the GitHub repository; the report page reads public repositories only.)")
    print("\n".join(lines))
    return 0
