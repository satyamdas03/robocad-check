"""Smoke-test an installed robocad-check (from a wheel or PyPI) in the current interpreter.

    python -I packages/robocad_check/tools/smoke_installed.py SAMPLE_ROBOT_DIR OUT_DIR [--require-mjcf]

Run it with the venv's python, from a folder outside the RoboCAD repo, so nothing but the installed
package can be imported. SAMPLE_ROBOT_DIR is action/test-robot. Checks: --help and --version, a
whole-folder run with SARIF, JUnit, JSON and Markdown, --fix, --compare (needs MuJoCo), the baseline,
and that the installed package imports only the standard library, itself and its declared
dependencies. Exits 1 on the first failed check. Not shipped in the package.
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ElementTree
from pathlib import Path

# Top-level modules the package may import besides the standard library: itself, its dependencies
# (defusedxml, numpy, trimesh) and its extras (mujoco for [mjcf], pxr from usd-core for [usd],
# yaml from pyyaml for [yaml]: maker-values --table with a .yaml file).
ALLOWED_IMPORTS = {"robocad_check", "defusedxml", "numpy", "trimesh", "mujoco", "pxr", "yaml"}


def say(text: str) -> None:
    print(f"smoke: {text}", flush=True)


def fail(text: str) -> None:
    print(f"smoke: FAIL {text}", file=sys.stderr, flush=True)
    raise SystemExit(1)


def expect(condition: bool, text: str) -> None:
    if not condition:
        fail(text)
    say(f"ok   {text}")


def cli(*args: str, cwd: Path) -> subprocess.CompletedProcess:
    exe = shutil.which("robocad-check", path=str(Path(sys.executable).parent))
    if exe is None:
        fail(f"robocad-check is not installed next to {sys.executable}")
    return subprocess.run([exe, *args], cwd=cwd, capture_output=True, text=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("sample")
    parser.add_argument("out")
    parser.add_argument("--require-mjcf", action="store_true", help="fail (not skip) when MuJoCo is missing")
    args = parser.parse_args()
    out = Path(args.out).resolve()
    if out.exists():
        shutil.rmtree(out)
    work = out / "robot"
    shutil.copytree(Path(args.sample), work)

    # 1. the package is the installed one, and it imports nothing it does not declare
    spec = importlib.util.find_spec("robocad_check")
    expect(spec is not None and spec.origin is not None, "robocad_check is importable")
    package_dir = Path(spec.origin).parent
    say(f"installed at {package_dir}")
    expect("site-packages" in package_dir.as_posix() or "dist-packages" in package_dir.as_posix(), "robocad_check comes from site-packages, not a source tree")
    bad = []
    for path in package_dir.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module else []
            tops = {n.split(".")[0] for n in names}
            bad += [f"{path.name}: {t}" for t in sorted(tops - ALLOWED_IMPORTS) if t not in sys.stdlib_module_names]
    expect(bad == [], f"the installed package imports only the standard library, itself and its declared dependencies ({len(list(package_dir.rglob('*.py')))} files scanned) {bad}")
    probe = subprocess.run(
        [sys.executable, "-I", "-c", "import robocad_check.cli, robocad_check.engine as e; e.load(); e.xacro(); e.usd(); e.fixes(); "
         "import robocad_check._vendor as v, sys; print(sorted({m.split('.')[0] for m in sys.modules if m.startswith('robocad_check')}))"],
        capture_output=True, text=True,
    )
    expect(probe.returncode == 0 and probe.stdout.strip() == "['robocad_check']", f"a fresh process loads every check module ({probe.stdout.strip() or probe.stderr.strip()[-200:]})")

    # 2. help and version
    helped = cli("--help", cwd=work)
    expect(helped.returncode == 0 and all(f in helped.stdout for f in ("--baseline", "--write-baseline", "--junit", "--sarif", "--fix", "--compare")), "--help lists the flags")
    from robocad_check import __version__

    version = cli("--version", cwd=work)
    expect(version.returncode == 0 and version.stdout.strip() == f"robocad-check {__version__}", f"--version is {__version__}")

    # 3. a whole-folder run with every output
    has_mujoco = importlib.util.find_spec("mujoco") is not None
    if args.require_mjcf and not has_mujoco:
        fail("MuJoCo is not installed but --require-mjcf was given")
    reports = out / "reports"
    run = cli("--root", ".", "--json", str(reports / "report.json"), "--sarif", str(reports / "results.sarif"),
              "--junit", str(reports / "junit.xml"), "--markdown", str(reports / "summary.md"), cwd=work)
    print(run.stdout)
    expected_code = 1 if has_mujoco else 2  # without MuJoCo the MJCF file is an error (exit 2)
    expect(run.returncode == expected_code, f"whole-folder run exits {expected_code} (caster fails{'' if has_mujoco else '; MJCF needs MuJoCo'})")
    report = json.loads((reports / "report.json").read_text(encoding="utf-8"))
    expect(report["engine"]["mode"] == "vendored", "JSON names the vendored engine")
    caster = next(f for f in report["files"] if f["path"] == "urdf/caster.urdf")
    expect(any(r["id"] == "inertia_too_large" and r["status"] == "fail" for r in caster["checks"]), "caster.urdf fails inertia_too_large")
    arm = next(f for f in report["files"] if f["path"] == "urdf/arm.urdf")
    expect(arm["status"] == "checked" and not any(r["status"] in ("fail", "warn") for r in arm["checks"]), "arm.urdf is clean (its mesh resolves through package.xml)")
    sarif = json.loads((reports / "results.sarif").read_text(encoding="utf-8"))
    results = sarif["runs"][0]["results"]
    expect(sarif["version"] == "2.1.0" and sarif["runs"][0]["tool"]["driver"]["name"] == "robocad-check", "SARIF 2.1.0 from robocad-check")
    expect(any(r["ruleId"] == "inertia_too_large" and r["locations"][0]["physicalLocation"]["artifactLocation"]["uri"] == "urdf/caster.urdf"
               and r["locations"][0]["physicalLocation"]["region"]["startLine"] >= 1 for r in results), "SARIF points inertia_too_large at caster.urdf with a line")
    rules = sarif["runs"][0]["tool"]["driver"]["rules"]
    expect(all(0 <= r["ruleIndex"] < len(rules) and rules[r["ruleIndex"]]["id"] == r["ruleId"] for r in results), "every SARIF result's ruleIndex names its rule")
    suites = ElementTree.parse(reports / "junit.xml").getroot()
    expect(suites.tag == "testsuites" and int(suites.get("failures")) >= 1, f"JUnit parses: {suites.get('tests')} tests, {suites.get('failures')} failures")
    expect((reports / "summary.md").read_text(encoding="utf-8").startswith("<!-- robocad-check -->"), "Markdown summary written")

    # 4. --fix writes a corrected copy and a diff; the original is untouched; the copy passes
    original = (work / "urdf" / "caster.urdf").read_bytes()
    fixed = out / "fixed"
    fixing = cli("--root", ".", "--fix", "--fix-dir", str(fixed), "urdf/caster.urdf", cwd=work)
    expect(fixing.returncode == 1, "--fix keeps the exit code of the findings (1)")
    expect((fixed / "urdf" / "caster.urdf").is_file() and (fixed / "urdf" / "caster.urdf.diff").is_file(), "--fix wrote caster.urdf and caster.urdf.diff")
    expect((work / "urdf" / "caster.urdf").read_bytes() == original, "--fix left the original file unchanged")
    again = cli("--root", str(fixed), "-q", "urdf/caster.urdf", cwd=work)
    expect(again.returncode == 0, "the corrected copy passes")

    # 5. --compare (MuJoCo)
    if has_mujoco:
        compared_json = out / "compare.json"
        compared = cli("--root", ".", "--compare", "mjcf/pair.xml", "--json", str(compared_json), "urdf/pair.urdf", cwd=work)
        rows = {r["id"]: r for r in json.loads(compared_json.read_text(encoding="utf-8"))["files"][0]["checks"]}
        expect(compared.returncode == 0 and rows["urdf_vs_mjcf_joints"]["status"] == "warn", "--compare reports j1's limit mismatch (urdf_vs_mjcf_joints warn)")
    else:
        say("skip --compare: MuJoCo is not installed (install robocad-check[mjcf])")

    # 6. baseline: the committed one passes; a new finding fails
    if has_mujoco:
        baselined = cli("--root", ".", "-q", "--baseline", ".robocad-baseline.json", cwd=work)
        expect(baselined.returncode == 0, "the committed baseline passes the known findings")
    (work / "urdf" / "arm.urdf").write_text((work / "urdf" / "arm.urdf").read_text(encoding="utf-8").replace('<mass value="0.5"/>', '<mass value="0"/>'), encoding="utf-8")
    new = cli("--root", ".", "-q", "--baseline", ".robocad-baseline.json", "urdf", cwd=work)
    expect(new.returncode == 1, "a new finding (zero mass on arm) fails against the baseline")
    say("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
