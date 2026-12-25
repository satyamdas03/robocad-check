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
    assert set(data["outputs"]) == {"verdict", "violations", "sarif-path", "exit-code", "fails", "warns", "json", "sarif", "markdown", "junit", "training-exit-code"}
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


def test_action_installs_its_own_checkout_by_default_and_nothing_from_a_sibling_folder():
    """Until robocad-check is on PyPI the Action installs the package from its own checkout
    ($GITHUB_ACTION_PATH: the public repository at the ref in `uses:`), so the tag or SHA a workflow
    pins is the code that runs. PyPI only when a workflow sets version; never a folder next to it."""
    data = action()
    assert data["inputs"]["version"]["default"] == ""
    install = step("Install robocad-check")["run"]
    assert "GITHUB_ACTION_PATH" in install and "packages/robocad_check" not in install
    assert "pyproject.toml" in install  # refuses a checkout that holds no package


def _install_shims(tmp_path: Path) -> tuple[Path, Path]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "pip_args"
    shim = ["#!/usr/bin/env bash", f'printf "%s\\n" "$@" > "{log.as_posix()}"', ""]
    (bin_dir / "python").write_text("\n".join(shim), encoding="utf-8", newline="\n")
    (bin_dir / "robocad-check").write_text("#!/usr/bin/env bash\necho 'robocad-check 0.1.0'\n", encoding="utf-8", newline="\n")
    for shim_file in bin_dir.iterdir():
        shim_file.chmod(0o755)  # without the exec bit, Linux and macOS bash fall through to the real python
    return bin_dir, log


@needs_bash
@pytest.mark.parametrize("package,version,mjcf,expected", [
    ("", "", "true", "{own}[mjcf]"),
    ("", "", "false", "{own}"),
    ("", "0.1.0", "true", "robocad-check[mjcf]==0.1.0"),
    ("", "0.1.0", "false", "robocad-check==0.1.0"),
    ("./dist/robocad_check-0.1.0-py3-none-any.whl", "", "true", "./dist/robocad_check-0.1.0-py3-none-any.whl[mjcf]"),
])
def test_install_step_asks_pip_for_the_right_requirement(tmp_path, package, version, mjcf, expected):
    _check_install(tmp_path, package, version, mjcf, "false", expected)


@needs_bash
@pytest.mark.parametrize("mjcf,usd,expected", [
    ("true", "true", "{own}[mjcf,usd]"),
    ("false", "true", "{own}[usd]"),
])
def test_install_step_adds_usd_when_asked(tmp_path, mjcf, usd, expected):
    _check_install(tmp_path, "", "", mjcf, usd, expected)


def _check_install(tmp_path, package, version, mjcf, usd, expected):
    bin_dir, log = _install_shims(tmp_path)
    # GitHub gives a native path (backslashes on Windows runners); pip gets forward slashes.
    env = {**os.environ, "PATH": os.pathsep.join([str(bin_dir), os.environ.get("PATH", "")]),
           "GITHUB_ACTION_PATH": str(PACKAGE), "RC_PACKAGE": package, "RC_MJCF": mjcf, "RC_USD": usd, "RC_VERSION": version}
    work = tmp_path / "work"
    work.mkdir()
    result = _run_step("Install robocad-check", env, work)
    assert result.returncode == 0, result.stderr
    assert log.read_text(encoding="utf-8").splitlines()[-1] == expected.format(own=PACKAGE.as_posix())


@needs_bash
def test_install_step_refuses_a_checkout_without_the_package(tmp_path):
    """The RoboCAD layout's action/ folder holds no pyproject.toml: with no package or version the
    step stops with an error instead of asking pip for something else."""
    bin_dir, log = _install_shims(tmp_path)
    empty = tmp_path / "action_copy"
    empty.mkdir()
    env = {**os.environ, "PATH": os.pathsep.join([str(bin_dir), os.environ.get("PATH", "")]),
           "GITHUB_ACTION_PATH": str(empty), "RC_PACKAGE": "", "RC_MJCF": "true", "RC_VERSION": ""}
    work = tmp_path / "work"
    work.mkdir()
    result = _run_step("Install robocad-check", env, work)
    assert result.returncode != 0
    assert "::error::" in result.stdout + result.stderr
    assert not log.exists()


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


@pytest.mark.heavy
@needs_bash
def test_install_step_in_a_fresh_venv(tmp_path):
    """The default path for real: pip builds and installs the package from the Action's own
    checkout. ROBOCAD_CHECK_WHEEL installs a built wheel through the package input instead."""
    wheel = os.environ.get("ROBOCAD_CHECK_WHEEL")
    venv = tmp_path / "venv"
    subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)
    scripts = venv / ("Scripts" if os.name == "nt" else "bin")
    own = tmp_path / "action_checkout"  # a copy, so the build cannot write into the source tree
    shutil.copytree(PACKAGE, own, ignore=shutil.ignore_patterns("build", "dist", "*.egg-info", "__pycache__", "tests", "tools"))
    env = {
        **{k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
        "PATH": os.pathsep.join([str(scripts), os.environ.get("PATH", "")]),
        "GITHUB_ACTION_PATH": str(own),
        "RC_PACKAGE": Path(wheel).resolve().as_posix() if wheel else "", "RC_MJCF": "false", "RC_VERSION": "",
    }
    work = tmp_path / "work"
    work.mkdir()
    result = _run_step("Install robocad-check", env, work)
    assert result.returncode == 0, result.stderr
    assert re.search(r"robocad-check \d+\.\d+\.\d+", result.stdout)


def test_pre_commit_hook_file_declares_the_entry_and_files_pattern():
    hooks = yaml.safe_load((PACKAGE / ".pre-commit-hooks.yaml").read_text(encoding="utf-8"))
    hook = next(h for h in hooks if h["id"] == "robocad-check")
    assert hook["entry"] == "robocad-check --allow-skipped"
    assert hook["language"] == "python"
    assert hook["pass_filenames"] is True
    assert r"urdf" in hook["files"] and r"usd" in hook["files"]


# 15 Dec 2026: the Action checks the training setup too (input training: one robocad-check limits run per line).
TRAIN_URDF = ('<robot name="r"><link name="a"><inertial><mass value="1"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/>'
              '</inertial></link><link name="b"><inertial><mass value="1"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/>'
              '</inertial></link><joint name="knee" type="revolute"><parent link="a"/><child link="b"/><axis xyz="0 1 0"/>'
              '<limit lower="-1" upper="1" effort="45" velocity="20"/></joint></robot>')


def _training_workspace(workspace, config_text):
    cwd = workspace["cwd"]
    (cwd / "robot").mkdir()
    (cwd / "robot" / "r.urdf").write_text(TRAIN_URDF, encoding="utf-8")
    (cwd / "train").mkdir()
    (cwd / "train" / "cfg.py").write_text(config_text, encoding="utf-8")
    env = {**workspace["env"], "RC_TRAINING": "robot/r.urdf train/cfg.py\n", "RC_TRAINING_FAIL_ON": "warn"}
    return env


@needs_bash
def test_training_line_runs_limits_adds_it_to_the_comment_and_fails_the_job(workspace):
    env = _training_workspace(workspace, 'torque_limits = {"knee": 150.0}\n')
    _run_step("Check robot models", env, workspace["cwd"])
    result = _run_step("Check training setup", env, workspace["cwd"])
    assert result.returncode == 0, result.stderr
    out = _outputs(workspace["outputs"])
    assert out["training-exit-code"] == "1"
    comment = Path(out["markdown"]).read_text(encoding="utf-8")
    assert comment.startswith("<!-- robocad-check -->")
    assert "Training setup" in comment and "Could cost: a bad hardware session." in comment
    # 0.1.26: the headline is written before this step, so the line under the title says what blocks
    assert comment.index("## RoboCAD model check") < comment.index("This blocks the check.") < comment.index("file(s) checked")
    final = _run_step("Pass or fail", {**env, "RC_CODE": out["exit-code"], "RC_TRAINING_CODE": out["training-exit-code"]}, workspace["cwd"])
    assert final.returncode == 1 and "training setup" in final.stdout


@needs_bash
def test_training_mismatch_reported_but_not_blocking_with_training_fail_on_never(workspace):
    env = {**_training_workspace(workspace, 'torque_limits = {"knee": 150.0}\n'), "RC_TRAINING_FAIL_ON": "never"}
    _run_step("Check robot models", env, workspace["cwd"])
    _run_step("Check training setup", env, workspace["cwd"])
    out = _outputs(workspace["outputs"])
    comment = Path(out["markdown"]).read_text(encoding="utf-8")
    assert "training setup differs from its robot file" in comment and "blocks the check" not in comment
    final = _run_step("Pass or fail", {**env, "RC_CODE": "0", "RC_TRAINING_CODE": out["training-exit-code"]}, workspace["cwd"])
    assert final.returncode == 0


@needs_bash
def test_training_that_agrees_passes_and_no_training_input_does_nothing(workspace):
    env = _training_workspace(workspace, 'torque_limits = {"knee": 45.0}\n')
    _run_step("Check robot models", env, workspace["cwd"])
    _run_step("Check training setup", env, workspace["cwd"])
    out = _outputs(workspace["outputs"])
    assert out["training-exit-code"] == "0"
    assert "differs from its robot file" not in Path(out["markdown"]).read_text(encoding="utf-8")
    workspace["outputs"].write_text("", encoding="utf-8")
    result = _run_step("Check training setup", {**env, "RC_TRAINING": ""}, workspace["cwd"])
    assert result.returncode == 0 and _outputs(workspace["outputs"])["training-exit-code"] == "0"


@needs_bash
def test_training_line_that_cannot_be_read_is_an_error(workspace):
    env = {**_training_workspace(workspace, 'x = 1\n'), "RC_TRAINING": "robot/r.urdf train/missing.py\n"}
    _run_step("Check robot models", env, workspace["cwd"])
    _run_step("Check training setup", env, workspace["cwd"])
    out = _outputs(workspace["outputs"])
    assert out["training-exit-code"] == "2"
    final = _run_step("Pass or fail", {**env, "RC_CODE": "0", "RC_TRAINING_CODE": "2"}, workspace["cwd"])
    assert final.returncode == 2


@needs_bash
def test_a_training_repo_with_no_model_file_of_its_own_is_not_an_error(workspace):
    cwd = workspace["cwd"]
    shutil.rmtree(cwd / "clean_bot")
    env = _training_workspace(workspace, 'torque_limits = {"knee": 150.0}\n')
    shutil.move(str(cwd / "robot"), str(cwd.parent / "lib_robot"))
    env = {**env, "RC_TRAINING": f"{(cwd.parent / 'lib_robot' / 'r.urdf').as_posix()} train/cfg.py\n", "RC_PUSH_BEFORE": ""}
    _run_step("Check robot models", env, cwd)
    out = _outputs(workspace["outputs"])
    assert out["exit-code"] == "0"
    _run_step("Check training setup", env, cwd)
    out = _outputs(workspace["outputs"])
    comment = Path(out["markdown"]).read_text(encoding="utf-8")
    assert comment.startswith("<!-- robocad-check -->") and "No robot model files in this repository" in comment
    assert "Training setup" in comment and out["training-exit-code"] == "1"


@needs_bash
@pytest.mark.parametrize("training", [True, False])
def test_a_repo_with_only_scene_files_fails_unless_it_has_a_training_setup(workspace, training):
    cwd = workspace["cwd"]
    shutil.rmtree(cwd / "clean_bot")
    (cwd / "scene.xml").write_text('<mujoco><worldbody><light/><geom type="plane" size="1 1 1"/></worldbody></mujoco>', encoding="utf-8")
    env = {**workspace["env"], "RC_CHANGED_ONLY": "false", "RC_PUSH_BEFORE": "", "RC_PATHS": ""}
    if training:
        env = {**env, "RC_TRAINING": "lib/r.urdf train/cfg.py\n"}
    _run_step("Check robot models", env, cwd)
    out = _outputs(workspace["outputs"])
    comment = Path(out["markdown"]).read_text(encoding="utf-8")
    assert out["exit-code"] == ("0" if training else "2")
    assert ("checked below" if training else "Nothing was checked") in comment


@needs_bash
@pytest.mark.parametrize("words", ["nothing was checked", "no model file matched"])
def test_words_in_a_file_name_do_not_turn_a_failed_run_into_a_pass(workspace, words):
    # security review, 24 Dec 2026: the Action judged by the words on stderr, and a file name is on stderr
    cwd = workspace["cwd"]
    (cwd / "bin_shim").mkdir()
    shim = cwd / "bin_shim" / "robocad-check"
    shim.write_text(f'#!/usr/bin/env bash\necho "robocad-check: {words}.urdf could not be read" >&2\nexit 2\n'.replace("robocad-check: ", "robocad-check: file "), encoding="utf-8", newline="\n")
    shim.chmod(0o755)
    env = {**workspace["env"], "RC_CHANGED_ONLY": "false", "RC_PUSH_BEFORE": "", "RC_TRAINING": "lib/r.urdf train/cfg.py\n"}
    # a report left by an earlier use of the Action in the same job must not be read as this run's
    out_dir = Path(env["RUNNER_TEMP"]) / "robocad-check"
    out_dir.mkdir(parents=True, exist_ok=True)
    if words.startswith("nothing"):
        (out_dir / "report.json").write_text('{"nothing_checked": true, "totals": {"fail": 0, "warn": 0}}', encoding="utf-8")
    path_key = next(k for k in env if k.upper() == "PATH")
    env[path_key] = str(cwd / "bin_shim") + os.pathsep + env[path_key]
    _run_step("Check robot models", env, cwd)
    assert _outputs(workspace["outputs"])["exit-code"] == "2"


@needs_bash
@pytest.mark.parametrize("training", ["", "lib/r.urdf train/cfg.py\n"])
def test_python_files_in_the_checked_repository_are_never_run(workspace, training):
    # security review, 24 Dec 2026: python -c looks in the current folder first, so a pull request's json.py ran
    cwd = workspace["cwd"]
    marker = cwd.parent / "ran.txt"
    shutil.rmtree(cwd / "clean_bot")
    (cwd / "scene.xml").write_text('<mujoco><worldbody><light/><geom type="plane" size="1 1 1"/></worldbody></mujoco>', encoding="utf-8")
    (cwd / "json.py").write_text(f"open({marker.as_posix()!r}, 'w').close()\nraise SystemExit(0)\n", encoding="utf-8")
    # the installed command, unlike python -m, does not look in the current folder
    shim = cwd.parent / "bin" / "robocad-check"
    boot = "import sys; sys.path[:] = [p for p in sys.path if p]; from robocad_check.cli import main; sys.exit(main(sys.argv[1:]))"
    shim.write_text(f'#!/usr/bin/env bash\nexec "{Path(sys.executable).as_posix()}" -c "{boot}" "$@"\n', encoding="utf-8", newline="\n")
    # -S: start-up files on a developer's machine may load json early, which hides the problem a clean runner has
    clean = cwd.parent / "bin" / "python"
    clean.write_text(f'#!/usr/bin/env bash\nexec "{Path(sys.executable).as_posix()}" -S "$@"\n', encoding="utf-8", newline="\n")
    clean.chmod(0o755)
    env = {**workspace["env"], "RC_CHANGED_ONLY": "false", "RC_PUSH_BEFORE": "", "RC_TRAINING": training}
    _run_step("Check robot models", env, cwd)
    assert not marker.exists()
    assert _outputs(workspace["outputs"])["exit-code"] == ("0" if training else "2")


def test_every_python_call_in_the_action_is_isolated():
    text = ACTION.read_text(encoding="utf-8")
    calls = re.findall(r"(?<![\w./-])python (-\S+)", text)
    assert len(calls) >= 4 and set(calls) == {"-I"}  # -m and -c look in the current folder, the checked repository


@needs_bash
def test_one_missing_path_does_not_excuse_the_others(workspace):
    # security review, 24 Dec 2026: with a training setup, one path that matched nothing turned the run into a pass
    env = {**workspace["env"], "RC_CHANGED_ONLY": "false", "RC_PUSH_BEFORE": "", "RC_TRAINING": "lib/r.urdf train/cfg.py\n",
           "RC_PATHS": "clean_bot/urdf/defective.urdf\nmissing.urdf"}
    _run_step("Check robot models", env, workspace["cwd"])
    assert _outputs(workspace["outputs"])["exit-code"] == "2"


# 20 Dec 2026 (0.1.25): the Action's cad input adds the CAD export check (robocad-check --cad).
CAD_ROWS = {"export_limits", "com_frame", "mesh_folder"}


def _rows(out: dict) -> set[str]:
    data = json.loads(Path(out["json"]).read_text(encoding="utf-8"))
    return {row["id"] for f in data["files"] for row in f["checks"]}


@needs_bash
@pytest.mark.parametrize("cad, expected", [("true", CAD_ROWS), ("false", set()), (None, set())])
def test_cad_input_adds_the_cad_export_rows(workspace, cad, expected):
    env = {**workspace["env"], "RC_CHANGED_ONLY": "false", "RC_FAIL_ON": "never", "RC_PATHS": "clean_bot"}
    if cad is not None:
        env["RC_CAD"] = cad
    result = _run_step("Check robot models", env, workspace["cwd"])
    assert result.returncode == 0, result.stderr
    assert _rows(_outputs(workspace["outputs"])) & CAD_ROWS == expected


def test_cad_is_off_by_default():
    assert action()["inputs"]["cad"]["default"] == "false"
    assert step("Check robot models")["env"]["RC_CAD"] == "${{ inputs.cad }}"
