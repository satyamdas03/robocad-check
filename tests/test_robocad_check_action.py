"""action/action.yml: its shell steps run for real on a temp git repo; its `uses:` steps do not.

What runs here: the "Check robot models" and "Pass or fail" bash steps, exactly as written in
action.yml, with the env GitHub would give them, and the PR-comment script under node with a mocked
GitHub client. What does not: actions/setup-python, the pip install step (the heavy test below runs
it in a fresh venv), actions/github-script itself and github/codeql-action/upload-sarif. `act` is
not installed on this machine, so no container run.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
# The same file runs in the RoboCAD repo (package in packages/robocad_check, Action in action/) and in
# the public robocad-check repo (both at the root).
PACKAGE = ROOT / "packages" / "robocad_check" if (ROOT / "packages" / "robocad_check").is_dir() else ROOT
ACTION_DIR = ROOT / "action" if (ROOT / "action" / "action.yml").is_file() else ROOT
SRC = PACKAGE / "src"
ACTION = ACTION_DIR / "action.yml"
FIXTURES = ROOT / "tests" / "fixtures" / "robocad_check"


def _bash() -> str | None:
    for candidate in (os.environ.get("ROBOCAD_TEST_BASH"), r"C:\Program Files\Git\bin\bash.exe", shutil.which("bash")):
        if candidate and Path(candidate).is_file() and "system32" not in candidate.lower():
            return candidate
    return None


BASH = _bash()
needs_bash = pytest.mark.skipif(BASH is None, reason="no POSIX bash (Git Bash on Windows)")


def action() -> dict:
    return yaml.safe_load(ACTION.read_text(encoding="utf-8"))


def step(name: str) -> dict:
    return next(s for s in action()["runs"]["steps"] if s.get("name") == name)


# ------------------------------------------------------------------------------------------------
# Static shape

def test_action_is_composite_with_pinned_majors():
    data = action()
    assert data["runs"]["using"] == "composite"
    uses = [s["uses"] for s in data["runs"]["steps"] if "uses" in s]
    assert uses == ["actions/setup-python@v7", "actions/github-script@v9", "github/codeql-action/upload-sarif@v4"]
    assert set(data["outputs"]) == {"verdict", "violations", "sarif-path", "exit-code", "fails", "warns", "json", "sarif", "markdown", "junit"}
    assert {"version", "working-directory", "baseline", "package"} <= set(data["inputs"])
    assert data["branding"]["icon"] and data["branding"]["color"]


def test_no_expression_is_pasted_into_a_shell_script():
    """Inputs and event fields reach run: blocks through env only (no script injection)."""
    for s in action()["runs"]["steps"]:
        if "run" in s:
            assert "${{" not in s["run"], s["name"]
            assert s["shell"] == "bash"


def test_comment_and_upload_cannot_fail_the_job_and_skip_forks():
    comment = step("Comment on the pull request")
    upload = step("Upload SARIF")
    assert comment["continue-on-error"] is True and upload["continue-on-error"] is True
    assert "head.repo.full_name == github.repository" in comment["if"]
    assert "pull_request_target" not in (ACTION_DIR / "examples" / "robot-ci.yml").read_text(encoding="utf-8")


def test_example_workflow_parses_and_grants_the_permissions_used():
    example = yaml.safe_load((ACTION_DIR / "examples" / "robot-ci.yml").read_text(encoding="utf-8"))
    assert example["permissions"] == {"contents": "read", "security-events": "write", "pull-requests": "write"}
    steps = example["jobs"]["robot-model-check"]["steps"]
    assert steps[0]["uses"] == "actions/checkout@v7" and steps[0]["with"]["fetch-depth"] == 0


def test_action_installs_the_pinned_pypi_release_and_nothing_from_a_sibling_folder():
    """The Action lives in its own repository: it installs robocad-check from PyPI at the version
    it pins, never from a path next to it."""
    data = action()
    assert re.fullmatch(r"\d+\.\d+\.\d+", data["inputs"]["version"]["default"])
    install = step("Install robocad-check")["run"]
    assert "GITHUB_ACTION_PATH" not in install and "packages/robocad_check" not in install
    version = data["inputs"]["version"]["default"]
    pyproject = (PACKAGE / "pyproject.toml").read_text(encoding="utf-8")
    assert f'version = "{version}"' in pyproject  # the pin is the version this repo builds


@needs_bash
@pytest.mark.parametrize("package,mjcf,expected", [
    ("", "true", "robocad-check[mjcf]==0.1.0"),
    ("", "false", "robocad-check==0.1.0"),
    ("./dist/robocad_check-0.1.0-py3-none-any.whl", "true", "./dist/robocad_check-0.1.0-py3-none-any.whl[mjcf]"),
])
def test_install_step_asks_pip_for_the_pinned_requirement(tmp_path, package, mjcf, expected):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "pip_args"
    shim = ["#!/usr/bin/env bash", f'printf "%s\\n" "$@" > "{log.as_posix()}"', ""]
    (bin_dir / "python").write_text("\n".join(shim), encoding="utf-8", newline="\n")
    (bin_dir / "robocad-check").write_text("#!/usr/bin/env bash\necho 'robocad-check 0.1.0'\n", encoding="utf-8", newline="\n")
    for shim_file in bin_dir.iterdir():
        shim_file.chmod(0o755)  # without the exec bit, Linux and macOS bash fall through to the real python
    env = {**os.environ, "PATH": os.pathsep.join([str(bin_dir), os.environ.get("PATH", "")]),
           "RC_PACKAGE": package, "RC_MJCF": mjcf, "RC_VERSION": "0.1.0"}
    work = tmp_path / "work"
    work.mkdir()
    result = _run_step("Install robocad-check", env, work)
    assert result.returncode == 0, result.stderr
    assert log.read_text(encoding="utf-8").splitlines()[-1] == expected


# ------------------------------------------------------------------------------------------------
# The shell steps, run

def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
        cwd=cwd, check=True, capture_output=True, text=True,
    ).stdout.strip()


def _run_step(name: str, env: dict, cwd: Path) -> subprocess.CompletedProcess:
    script = cwd.parent / f"{name.replace(' ', '_')}.sh"
    script.write_text(step(name)["run"], encoding="utf-8", newline="\n")
    return subprocess.run([BASH, "-e", str(script)], cwd=cwd, env=env, capture_output=True, text=True)


@pytest.fixture
def workspace(tmp_path):
    work = tmp_path / "workspace"
    shutil.copytree(FIXTURES / "clean_bot", work / "clean_bot")
    _git(work, "init", "-q")
    _git(work, "add", ".")
    _git(work, "commit", "-q", "-m", "base")
    before = _git(work, "rev-parse", "HEAD")
    bad = work / "clean_bot" / "urdf" / "defective.urdf"
    bad.write_text(bad.read_text(encoding="utf-8").replace("<robot", "<!-- touched -->\n<robot", 1), encoding="utf-8")
    _git(work, "commit", "-q", "-am", "touch the defective model")
    # robocad-check on PATH, as the install step leaves it
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    shim = bin_dir / "robocad-check"
    shim.write_text(f'#!/usr/bin/env bash\nexec "{Path(sys.executable).as_posix()}" -m robocad_check "$@"\n', encoding="utf-8", newline="\n")
    shim.chmod(0o755)
    outputs = tmp_path / "github_output"
    summary = tmp_path / "step_summary.md"
    outputs.write_text("", encoding="utf-8")
    summary.write_text("", encoding="utf-8")
    runner_temp = tmp_path / "runner_temp"
    runner_temp.mkdir()
    env = {
        **os.environ,
        "PATH": os.pathsep.join([str(bin_dir), str(Path(sys.executable).parent), os.environ.get("PATH", "")]),
        "PYTHONPATH": str(SRC),
        "GITHUB_OUTPUT": outputs.as_posix(),
        "GITHUB_STEP_SUMMARY": summary.as_posix(),
        "RUNNER_TEMP": runner_temp.as_posix(),
        # the action's defaults, as `with:` would pass them
        "RC_PATHS": ".", "RC_CHANGED_ONLY": "true", "RC_FAIL_ON": "fail", "RC_MESH_ROOTS": "", "RC_EXCLUDE": "",
        "RC_WORKDIR": ".", "RC_BASELINE": "",
        "RC_EVENT": "push", "RC_PR_BASE": "", "RC_PUSH_BEFORE": before,
    }
    return {"cwd": work, "env": env, "outputs": outputs, "summary": summary, "runner_temp": runner_temp}


def _outputs(path: Path) -> dict:
    return dict(line.split("=", 1) for line in path.read_text(encoding="utf-8").splitlines() if "=" in line)


@needs_bash
def test_push_checks_the_changed_model_and_fails_the_job(workspace):
    result = _run_step("Check robot models", workspace["env"], workspace["cwd"])
    assert result.returncode == 0, result.stderr  # the check step records the code, never fails itself
    out = _outputs(workspace["outputs"])
    assert out["exit-code"] == "1" and out["fails"] == "3" and out["warns"] == "2"  # effort_velocity, inertia_placeholder (gap row, 8 Dec)
    report = json.loads(Path(out["json"]).read_text(encoding="utf-8"))
    assert [f["path"] for f in report["files"]] == ["clean_bot/urdf/defective.urdf"]
    sarif = json.loads(Path(out["sarif"]).read_text(encoding="utf-8"))
    assert {r["ruleId"] for r in sarif["runs"][0]["results"]} == {"mesh_missing", "mass_nonpositive", "axis_invalid", "effort_velocity", "inertia_placeholder"}
    summary = workspace["summary"].read_text(encoding="utf-8")
    assert summary.startswith("<!-- robocad-check -->") and "Checked 1 of 3 model file" in summary
    final = _run_step("Pass or fail", {**workspace["env"], "RC_CODE": out["exit-code"]}, workspace["cwd"])
    assert final.returncode == 1 and "::error::" in final.stdout


@needs_bash
def test_junit_is_written_and_named_in_the_outputs(workspace):
    import xml.etree.ElementTree as ElementTree

    assert _run_step("Check robot models", workspace["env"], workspace["cwd"]).returncode == 0
    out = _outputs(workspace["outputs"])
    suites = ElementTree.parse(out["junit"]).getroot()
    assert suites.tag == "testsuites" and int(suites.get("failures")) == 3


@needs_bash
def test_baseline_input_passes_known_findings(workspace):
    """A committed baseline holding the defective file's findings: the job passes; a new finding
    elsewhere would still fail it."""
    env = {**workspace["env"], "RC_CHANGED_ONLY": "false"}
    subprocess.run([sys.executable, "-m", "robocad_check", "--root", ".", "-q", "--write-baseline", ".robocad-baseline.json"],
                   cwd=workspace["cwd"], env=env, check=False)
    env["RC_BASELINE"] = ".robocad-baseline.json"
    assert _run_step("Check robot models", env, workspace["cwd"]).returncode == 0
    out = _outputs(workspace["outputs"])
    assert out["exit-code"] == "0" and out["fails"] == "3"  # still reported, not blocking
    report = json.loads(Path(out["json"]).read_text(encoding="utf-8"))
    assert report["baseline"]["new"] == 0


@needs_bash
def test_missing_baseline_file_is_an_error_not_a_pass(workspace):
    env = {**workspace["env"], "RC_BASELINE": "nope.json"}
    assert _run_step("Check robot models", env, workspace["cwd"]).returncode == 0
    assert _outputs(workspace["outputs"])["exit-code"] == "2"


@needs_bash
def test_working_directory_checks_a_subfolder_with_paths_relative_to_it(workspace):
    env = {**workspace["env"], "RC_CHANGED_ONLY": "false", "RC_WORKDIR": "clean_bot"}
    assert _run_step("Check robot models", env, workspace["cwd"]).returncode == 0
    report = json.loads(Path(_outputs(workspace["outputs"])["json"]).read_text(encoding="utf-8"))
    assert sorted(f["path"] for f in report["files"]) == ["urdf/clean.urdf", "urdf/defective.urdf", "urdf/fragment.urdf"]


@needs_bash
def test_working_directory_with_changed_only_selects_the_changed_model(workspace):
    env = {**workspace["env"], "RC_WORKDIR": "clean_bot"}
    assert _run_step("Check robot models", env, workspace["cwd"]).returncode == 0
    out = _outputs(workspace["outputs"])
    report = json.loads(Path(out["json"]).read_text(encoding="utf-8"))
    assert [f["path"] for f in report["files"]] == ["urdf/defective.urdf"]
    sarif = json.loads(Path(out["sarif"]).read_text(encoding="utf-8"))
    uris = {r["locations"][0]["physicalLocation"]["artifactLocation"]["uri"] for r in sarif["runs"][0]["results"]}
    assert uris == {"clean_bot/urdf/defective.urdf"}  # repo-relative for code scanning


@needs_bash
def test_new_branch_push_checks_everything(workspace):
    env = {**workspace["env"], "RC_PUSH_BEFORE": "0" * 40}
    assert _run_step("Check robot models", env, workspace["cwd"]).returncode == 0
    report = json.loads(Path(_outputs(workspace["outputs"])["json"]).read_text(encoding="utf-8"))
    assert report["selection"]["mode"] == "all" and len(report["files"]) == 3


@needs_bash
def test_fail_on_never_and_a_clean_path_pass(workspace):
    env = {**workspace["env"], "RC_FAIL_ON": "never", "RC_CHANGED_ONLY": "false", "RC_PATHS": "clean_bot/urdf/clean.urdf\nclean_bot/urdf/defective.urdf"}
    assert _run_step("Check robot models", env, workspace["cwd"]).returncode == 0
    out = _outputs(workspace["outputs"])
    assert out["exit-code"] == "0"
    assert len(json.loads(Path(out["json"]).read_text(encoding="utf-8"))["files"]) == 2
    final = _run_step("Pass or fail", {**env, "RC_CODE": "0"}, workspace["cwd"])
    assert final.returncode == 0


@needs_bash
def test_exclude_and_mesh_roots_are_passed_through(workspace):
    env = {**workspace["env"], "RC_CHANGED_ONLY": "false", "RC_EXCLUDE": "clean_bot/urdf/defective.urdf\n", "RC_MESH_ROOTS": "clean_bot\n"}
    assert _run_step("Check robot models", env, workspace["cwd"]).returncode == 0
    out = _outputs(workspace["outputs"])
    report = json.loads(Path(out["json"]).read_text(encoding="utf-8"))
    assert "clean_bot/urdf/defective.urdf" not in [f["path"] for f in report["files"]]
    assert out["exit-code"] == "0"


# ------------------------------------------------------------------------------------------------
# The PR comment script, under node with a mocked client

NODE_HARNESS = r"""
const fs = require('fs');
const calls = [];
const existing = JSON.parse(process.argv[3]);
const github = {
  rest: { issues: {
    listComments: 'listComments',
    createComment: async (a) => { calls.push(['create', a.issue_number, a.body.slice(0, 22)]); },
    updateComment: async (a) => { calls.push(['update', a.comment_id, a.body.slice(0, 22)]); },
  } },
  paginate: async () => existing,
};
const context = { repo: { owner: 'o', repo: 'r' }, payload: { pull_request: { number: 7 } } };
(async () => {
  const run = new Function('require', 'github', 'context', 'process', `return (async () => { ${fs.readFileSync(process.argv[2], 'utf8')} })();`);
  await run(require, github, context, process);
  console.log(JSON.stringify(calls));
})().catch((e) => { console.error(e); process.exit(1); });
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
@pytest.mark.parametrize("existing,expected", [
    ([], [["create", 7, "<!-- robocad-check -->"]]),
    ([{"id": 5, "body": "unrelated"}, {"id": 9, "body": "<!-- robocad-check -->\nold"}], [["update", 9, "<!-- robocad-check -->"]]),
])
def test_comment_script_creates_once_then_updates(tmp_path, existing, expected):
    script = tmp_path / "comment.js"
    script.write_text(step("Comment on the pull request")["with"]["script"], encoding="utf-8")
    harness = tmp_path / "harness.js"
    harness.write_text(NODE_HARNESS, encoding="utf-8")
    markdown = tmp_path / "summary.md"
    markdown.write_text("<!-- robocad-check -->\n## RoboCAD model check\n", encoding="utf-8")
    result = subprocess.run(
        ["node", str(harness), str(script), json.dumps(existing)],
        env={**os.environ, "RC_MARKDOWN": str(markdown)}, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1]) == expected


# ------------------------------------------------------------------------------------------------
# The install step, in a fresh venv (network: pip fetches defusedxml, numpy, trimesh)

_WHEEL = None  # set ROBOCAD_CHECK_WHEEL to install a built wheel instead of the PyPI release


@pytest.mark.heavy
@needs_bash
@pytest.mark.skipif(not os.environ.get("ROBOCAD_CHECK_WHEEL"), reason="robocad-check is not on PyPI yet: set ROBOCAD_CHECK_WHEEL to a built wheel")
def test_install_step_in_a_fresh_venv(tmp_path):
    global _WHEEL
    _WHEEL = Path(os.environ["ROBOCAD_CHECK_WHEEL"]).resolve().as_posix()
    venv = tmp_path / "venv"
    subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)
    scripts = venv / ("Scripts" if os.name == "nt" else "bin")
    env = {
        **{k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
        "PATH": os.pathsep.join([str(scripts), os.environ.get("PATH", "")]),
        "RC_PACKAGE": str(_WHEEL) if _WHEEL else "", "RC_MJCF": "false", "RC_VERSION": "0.1.0",
    }
    work = tmp_path / "work"
    work.mkdir()
    result = _run_step("Install robocad-check", env, work)
    assert result.returncode == 0, result.stderr
    assert re.search(r"robocad-check \d+\.\d+\.\d+", result.stdout)


def test_pre_commit_hook_file_declares_the_entry_and_files_pattern():
    hooks = yaml.safe_load((PACKAGE / ".pre-commit-hooks.yaml").read_text(encoding="utf-8"))
    hook = next(h for h in hooks if h["id"] == "robocad-check")
    assert hook["entry"] == "robocad-check"
    assert hook["language"] == "python"
    assert hook["pass_filenames"] is True
    assert r"urdf" in hook["files"] and r"usd" in hook["files"]
