"""robocad-check --baseline / --write-baseline and --junit.

Baseline: a committed JSON file of known findings. A run fails only on findings that are not in it.
A finding is keyed by file, check, the element it points at (kind + name) and its status, never by
line number or measured value, so moving lines or changing a number does not make it new.

JUnit: one <testsuite> per model file, one <testcase> per check row, mirroring the exit code.
"""
from __future__ import annotations

import json
import shutil
import sys
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# The same file runs in the RoboCAD repo (package in packages/robocad_check, Action in action/) and in
# the public robocad-check repo (both at the root).
PACKAGE = ROOT / "packages" / "robocad_check" if (ROOT / "packages" / "robocad_check").is_dir() else ROOT
ACTION_DIR = ROOT / "action" if (ROOT / "action" / "action.yml").is_file() else ROOT
SRC = PACKAGE / "src"
FIXTURES = ROOT / "tests" / "fixtures" / "robocad_check"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from robocad_check import cli, core, report  # noqa: E402

CLEAN = (FIXTURES / "clean_bot" / "urdf" / "clean.urdf").read_text(encoding="utf-8")
ZERO_ARM = CLEAN.replace('<mass value="0.5"/>', '<mass value="0"/>')  # mass_nonpositive fail on link arm


def repo(tmp_path: Path, files: dict[str, str]) -> Path:
    root = tmp_path / "repo"
    if root.exists():
        shutil.rmtree(root)
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    meshes = root / "clean_bot" / "meshes"
    meshes.mkdir(parents=True, exist_ok=True)
    shutil.copy(FIXTURES / "clean_bot" / "meshes" / "arm.stl", meshes / "arm.stl")
    (root / "clean_bot" / "package.xml").write_text((FIXTURES / "clean_bot" / "package.xml").read_text(encoding="utf-8"), encoding="utf-8")
    return root


def run(tmp_path: Path, root: Path, *args: str) -> tuple[int, dict, dict, str]:
    out = tmp_path / "out"
    code = cli.main([
        "--root", str(root), "-q",
        "--json", str(out / "report.json"), "--sarif", str(out / "results.sarif"), "--markdown", str(out / "summary.md"),
        *args,
    ])
    read = lambda name: (out / name).read_text(encoding="utf-8")  # noqa: E731
    return code, json.loads(read("report.json")), json.loads(read("results.sarif")), read("summary.md")


def row(data: dict, path: str, check: str) -> dict:
    entry = next(f for f in data["files"] if f["path"] == path)
    return next(r for r in entry["checks"] if r["id"] == check)


# ------------------------------------------------------------------------------------------------
# Baseline

def test_known_fail_in_the_baseline_passes(tmp_path):
    root = repo(tmp_path, {"clean_bot/urdf/robot.urdf": ZERO_ARM})
    baseline = tmp_path / "robocad-baseline.json"
    assert cli.main(["--root", str(root), "-q", "--write-baseline", str(baseline)]) == 0
    code, data, _, summary = run(tmp_path, root, "--baseline", str(baseline))
    assert code == 0
    found = row(data, "clean_bot/urdf/robot.urdf", "mass_nonpositive")
    assert found["status"] == "fail" and found["baseline"] == "unchanged"  # still reported, not hidden
    assert data["baseline"]["new"] == 0 and data["baseline"]["unchanged"] >= 1
    assert "in the baseline" in summary


def test_new_fail_not_in_the_baseline_fails(tmp_path):
    root = repo(tmp_path, {"clean_bot/urdf/robot.urdf": CLEAN})
    baseline = tmp_path / "robocad-baseline.json"
    assert cli.main(["--root", str(root), "-q", "--write-baseline", str(baseline)]) == 0
    (root / "clean_bot" / "urdf" / "robot.urdf").write_text(ZERO_ARM, encoding="utf-8")
    code, data, _, _ = run(tmp_path, root, "--baseline", str(baseline))
    assert code == 1
    assert row(data, "clean_bot/urdf/robot.urdf", "mass_nonpositive")["baseline"] == "new"
    assert row(data, "clean_bot/urdf/robot.urdf", "inertia_placeholder")["baseline"] == "new"  # the zero mass also flags the tensor
    assert data["baseline"] == {"new": 2, "unchanged": 0, "fixed": []}


def test_moving_lines_keeps_a_finding_baselined(tmp_path):
    root = repo(tmp_path, {"clean_bot/urdf/robot.urdf": ZERO_ARM})
    baseline = tmp_path / "robocad-baseline.json"
    cli.main(["--root", str(root), "-q", "--write-baseline", str(baseline)])
    moved = ZERO_ARM.replace('<robot name="clean">', '<robot name="clean">\n\n\n<!-- moved -->\n')
    (root / "clean_bot" / "urdf" / "robot.urdf").write_text(moved, encoding="utf-8")
    code, data, _, _ = run(tmp_path, root, "--baseline", str(baseline))
    assert code == 0
    assert row(data, "clean_bot/urdf/robot.urdf", "mass_nonpositive")["locations"][0]["line"] > 13


def test_a_warn_that_becomes_a_fail_is_new(tmp_path):
    """The key includes the status: a known warn does not cover the same element failing."""
    root = repo(tmp_path, {"clean_bot/urdf/robot.urdf": ZERO_ARM})
    baseline = tmp_path / "robocad-baseline.json"
    cli.main(["--root", str(root), "-q", "--write-baseline", str(baseline)])
    data = json.loads(baseline.read_text(encoding="utf-8"))
    for entry in data["findings"]:
        if entry["check"] == "mass_nonpositive":
            entry["status"] = "warn"
    baseline.write_text(json.dumps(data), encoding="utf-8")
    code, report_data, _, _ = run(tmp_path, root, "--baseline", str(baseline))
    assert code == 1
    assert row(report_data, "clean_bot/urdf/robot.urdf", "mass_nonpositive")["baseline"] == "new"


def test_write_baseline_round_trips_byte_for_byte(tmp_path):
    root = repo(tmp_path, {"clean_bot/urdf/robot.urdf": ZERO_ARM, "clean_bot/urdf/b.urdf": ZERO_ARM.replace('"clean"', '"b"')})
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    assert cli.main(["--root", str(root), "-q", "--write-baseline", str(first)]) == 0
    assert cli.main(["--root", str(root), "-q", "--baseline", str(first), "--write-baseline", str(second)]) == 0
    assert first.read_bytes() == second.read_bytes()
    data = json.loads(first.read_text(encoding="utf-8"))
    assert data["tool"] == "robocad-check" and data["format"] == 1
    keys = [(e["path"], e["check"], e["kind"], e["name"], e["status"]) for e in data["findings"]]
    assert keys == sorted(keys) and len(keys) == len(set(keys))
    assert all(set(e) == {"path", "check", "kind", "name", "status"} for e in data["findings"])  # no lines, no values


def test_a_baselined_finding_that_is_gone_is_reported_not_failed(tmp_path):
    root = repo(tmp_path, {"clean_bot/urdf/robot.urdf": ZERO_ARM})
    baseline = tmp_path / "robocad-baseline.json"
    cli.main(["--root", str(root), "-q", "--write-baseline", str(baseline)])
    (root / "clean_bot" / "urdf" / "robot.urdf").write_text(CLEAN, encoding="utf-8")
    code, data, _, summary = run(tmp_path, root, "--baseline", str(baseline))
    assert code == 0
    gone = data["baseline"]["fixed"]
    assert any(e["check"] == "mass_nonpositive" and e["name"] == "arm" for e in gone)
    assert "no longer found" in summary and "--write-baseline" in summary


def test_a_file_that_cannot_be_checked_exits_2_whatever_the_baseline(tmp_path):
    bad = '<?xml version="1.0"?>\n<robot name="r" xmlns:xacro="http://www.ros.org/wiki/xacro">\n  <link name="$(env HOME)"/>\n</robot>\n'
    root = repo(tmp_path, {"clean_bot/urdf/robot.urdf": ZERO_ARM, "arm.urdf.xacro": bad})
    baseline = tmp_path / "robocad-baseline.json"
    assert cli.main(["--root", str(root), "-q", "--write-baseline", str(baseline)]) == 2
    code, data, _, _ = run(tmp_path, root, "--baseline", str(baseline))
    assert code == 2


def test_changed_only_does_not_call_unselected_entries_fixed(tmp_path):
    import subprocess

    root = repo(tmp_path, {"clean_bot/urdf/robot.urdf": ZERO_ARM, "other/o.urdf": ZERO_ARM.replace("clean_bot", "other")})
    git = lambda *a: subprocess.run(["git", *a], cwd=root, check=True, capture_output=True)  # noqa: E731
    git("init", "-q")
    git("-c", "user.email=t@example.com", "-c", "user.name=t", "add", "-A")
    git("-c", "user.email=t@example.com", "-c", "user.name=t", "commit", "-qm", "one")
    baseline = tmp_path / "robocad-baseline.json"
    cli.main(["--root", str(root), "-q", "--write-baseline", str(baseline)])
    (root / "clean_bot" / "urdf" / "robot.urdf").write_text(ZERO_ARM + "\n", encoding="utf-8")
    git("-c", "user.email=t@example.com", "-c", "user.name=t", "commit", "-qam", "two")
    code, data, _, _ = run(tmp_path, root, "--baseline", str(baseline), "--changed-since", "HEAD~1")
    assert code == 0
    assert [f["path"] for f in data["files"]] == ["clean_bot/urdf/robot.urdf"]
    assert not any(e["path"] == "other/o.urdf" for e in data["baseline"]["fixed"])


def test_sarif_marks_baseline_state(tmp_path):
    root = repo(tmp_path, {"clean_bot/urdf/robot.urdf": CLEAN})
    baseline = tmp_path / "robocad-baseline.json"
    cli.main(["--root", str(root), "-q", "--write-baseline", str(baseline)])
    (root / "clean_bot" / "urdf" / "robot.urdf").write_text(ZERO_ARM.replace('effort="5.0"', 'effort="0"'), encoding="utf-8")
    _, _, sarif, _ = run(tmp_path, root, "--baseline", str(baseline))
    states = {r["ruleId"]: r["baselineState"] for r in sarif["runs"][0]["results"]}
    assert states["mass_nonpositive"] == "new"
    plain = run(tmp_path / "plain", root)[2]
    assert all("baselineState" not in r for r in plain["runs"][0]["results"])  # only when a baseline is given


def test_unreadable_baseline_is_a_usage_error(tmp_path):
    root = repo(tmp_path, {"clean_bot/urdf/robot.urdf": CLEAN})
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert cli.main(["--root", str(root), "-q", "--baseline", str(bad)]) == 2
    assert cli.main(["--root", str(root), "-q", "--baseline", str(tmp_path / "missing.json")]) == 2


# ------------------------------------------------------------------------------------------------
# JUnit

def _junit(tmp_path: Path, root: Path, *args: str) -> tuple[int, ElementTree.Element, dict]:
    path = tmp_path / "junit.xml"
    code, data, _, _ = run(tmp_path, root, "--junit", str(path), *args)
    return code, ElementTree.parse(path).getroot(), data


def _counts(element: ElementTree.Element) -> dict:
    return {k: int(element.get(k)) for k in ("tests", "failures", "errors", "skipped")}


def test_junit_counts_match_the_rows(tmp_path):
    root = repo(tmp_path, {"clean_bot/urdf/robot.urdf": ZERO_ARM})
    code, suites, data = _junit(tmp_path, root)
    assert code == 1 and suites.tag == "testsuites"
    rows = [r for f in data["files"] for r in f["checks"]]
    expected = {
        "tests": len(rows),
        "failures": sum(r["status"] == "fail" for r in rows),
        "errors": 0,
        "skipped": sum(r["status"] == "skipped" for r in rows),
    }
    assert _counts(suites) == expected
    suite = suites.find("testsuite")
    assert suite.get("name") == "clean_bot/urdf/robot.urdf" and _counts(suite) == expected
    case = next(c for c in suite.iter("testcase") if c.get("name") == "mass_nonpositive")
    assert case.get("classname") == "clean_bot/urdf/robot.urdf"
    assert case.find("failure") is not None and "arm" in case.find("failure").text


def test_junit_warn_fails_only_with_fail_on_warn(tmp_path):
    root = repo(tmp_path, {"clean_bot/urdf/robot.urdf": CLEAN.replace('effort="5.0"', 'effort="0"')})
    _, default, _ = _junit(tmp_path, root)
    case = next(c for c in default.iter("testcase") if c.get("name") == "effort_velocity")
    assert case.find("failure") is None and case.find("system-out") is not None
    _, strict, _ = _junit(tmp_path / "strict", root, "--fail-on", "warn")
    case = next(c for c in strict.iter("testcase") if c.get("name") == "effort_velocity")
    assert case.find("failure") is not None


def test_junit_baselined_fail_is_skipped(tmp_path):
    root = repo(tmp_path, {"clean_bot/urdf/robot.urdf": ZERO_ARM})
    baseline = tmp_path / "robocad-baseline.json"
    cli.main(["--root", str(root), "-q", "--write-baseline", str(baseline)])
    code, suites, _ = _junit(tmp_path, root, "--baseline", str(baseline))
    assert code == 0 and int(suites.get("failures")) == 0
    case = next(c for c in suites.iter("testcase") if c.get("name") == "mass_nonpositive")
    assert "baseline" in case.find("skipped").get("message")


def test_junit_file_error_is_an_error(tmp_path):
    bad = '<?xml version="1.0"?>\n<robot name="r" xmlns:xacro="http://www.ros.org/wiki/xacro">\n  <link name="$(env HOME)"/>\n</robot>\n'
    root = repo(tmp_path, {"arm.urdf.xacro": bad})
    code, suites, _ = _junit(tmp_path, root)
    assert code == 2 and int(suites.get("errors")) == 1
    assert next(suites.iter("testcase")).find("error") is not None


def test_junit_names_from_the_model_cannot_break_the_xml(tmp_path):
    """Names and messages come from the pull request: XML-special text is escaped and characters
    XML 1.0 cannot carry are dropped."""
    evil = "a]]><x/>&b\x01\x1b￾"
    item = core.FileReport(
        f"robots/{evil}.urdf", "urdf", "checked", f"note {evil}",
        [{"id": "mass_nonpositive", "status": "fail", "measured": {}, "threshold": {"rule": "m > 0"},
          "explanation": f"bad {evil}", "locations": [{"kind": "link", "name": evil, "line": 3}]}],
    )
    text = report.to_junit([item], fail_on="fail")
    parsed = ElementTree.fromstring(text.encode("utf-8"))  # must parse
    case = parsed.find("testsuite/testcase")
    assert case.get("classname") == "robots/a]]><x/>&b.urdf"
    assert "a]]><x/>&b" in case.find("failure").text
    assert "\x01" not in text and "\x1b" not in text and "￾" not in text
    assert parsed.find(".//x") is None  # the name did not become an element


# ------------------------------------------------------------------------------------------------
# SARIF paths when the run's root is a subfolder of the repository

def test_sarif_uri_prefix_keeps_paths_repo_relative(tmp_path):
    root = repo(tmp_path, {"clean_bot/urdf/robot.urdf": ZERO_ARM})
    _, data, sarif, _ = run(tmp_path, root, "--sarif-uri-prefix", "robots/sub")
    uris = {r["locations"][0]["physicalLocation"]["artifactLocation"]["uri"] for r in sarif["runs"][0]["results"]}
    assert uris == {"robots/sub/clean_bot/urdf/robot.urdf"}
    assert [f["path"] for f in data["files"]] == ["clean_bot/urdf/robot.urdf"]  # other outputs stay root-relative


@pytest.mark.parametrize("prefix", ["../up", "/abs", "C:/x", "a/../../b"])
def test_sarif_uri_prefix_must_stay_inside_the_repository(tmp_path, prefix):
    root = repo(tmp_path, {"clean_bot/urdf/robot.urdf": CLEAN})
    assert cli.main(["--root", str(root), "-q", "--sarif-uri-prefix", prefix]) == 2
