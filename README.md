# robocad-check

Physics checks for robot model files, as a command for CI. It reads URDF, MJCF, xacro and USD and reports what a simulator would get wrong: link mass and inertia, joint axes and limits, effort and velocity, meshes, and the kinematic tree. These are the same checks the RoboCAD browser checker runs.

```bash
pip install "robocad-check[mjcf]"   # [mjcf] adds MuJoCo for MJCF files; [usd] adds usd-core for USD
robocad-check robots/ --sarif results.sarif --junit junit.xml --markdown summary.md --json report.json
```

To run the code on `main` before it is released, install from this repository instead (needs git):

```bash
pip install "robocad-check[mjcf] @ git+https://github.com/satyamdas03/robocad-check@main"
```

Every fail and warn row points at the `<link>`, `<joint>` or `<body>` it is about, with its line number. A check that could not run says so; it is never counted as a pass.

Exit codes: `0` no blocking findings, `1` a row at or above `--fail-on` (default `fail`), `2` a file could not be checked, or bad usage.

## Options

| Flag | What it does |
|---|---|
| `--root DIR` | Repository root. Output paths are relative to it. |
| `--fail-on LEVEL` | Lowest row status that fails the run: `fail` (default), `warn` or `never`. |
| `--changed-since REF` | Only models changed since a git ref, or whose meshes changed. |
| `--mesh-root DIR` | Extra folder to search for meshes (repeatable). |
| `--exclude GLOB` | Leave out matching paths (repeatable). |
| `--compare PATH` | The same robot in the other format (MJCF for a URDF, URDF for an MJCF). Adds the `urdf_vs_mjcf` rows. Needs exactly one model file. |
| `--fix` | Write a corrected copy and a `.diff` for each file with a fix that can be computed, under `--fix-dir` (default `robocad-fixed`). The originals are never changed. |
| `--sarif`, `--junit`, `--markdown`, `--json` | Write each output to a path. |
| `--baseline PATH` | Findings in this file are still reported, but do not fail the run. |
| `--write-baseline PATH` | Write every current fail and warn finding to a baseline file. |

## Baseline: fail only on new findings

An existing robot usually has known findings. Record them once and commit the file:

```bash
robocad-check --write-baseline .robocad-baseline.json
git add .robocad-baseline.json
```

Then run with `--baseline .robocad-baseline.json`. A finding is one file, check, element and status. Line numbers and measured values are not part of it, so moving lines does not make a finding new; a warn that becomes a fail does. Baselined findings show in the summary as `(baseline)`, in SARIF as `baselineState: unchanged`, and in JUnit as skipped. Baselined findings that are gone are listed so you can drop them; they never fail the run.

## Meshes and paths

`package://pkg/rest` is looked up in the ROS package that owns the URDF (the nearest folder above it with a `package.xml` named `pkg`, or a folder named `pkg`), then in each `--mesh-root`, then the repository root. A mesh counts only if its own path resolves. Only `.stl` and `.obj` meshes are measured for the size-based checks.

A URDF that names a mesh as `$(find pkg)/rest` (xacro's form, left unexpanded) is read as `package://pkg/rest`. When the file is not found and no folder at or above the model is package `pkg`, the mesh is not counted as missing: an info row, `mesh_package_unresolved`, says "can't resolve package path" and names it. In an expanded xacro, `$(find pkg)` for a package at the repository root gives `//rest`; that is read from the root, not refused as a network share.

Model files in a pull request are untrusted, so a mesh or asset path is read only when it stays inside the repository or a `--mesh-root`. `file://`, absolute, drive, network-share and climbing paths fail a `mesh_path_unsafe` row and are not read. For MJCF, every `file` attribute, cube-texture face and compiler folder in the model and its includes is screened before MuJoCo sees the file; MuJoCo is not run on a model that names an outside path or that the screen cannot read.

USD (`.usd`, `.usda`, `.usdc`, `.usdz`) is checked when the `[usd]` extra is installed; without it those files are reported as skipped with the install hint. Every reference and sublayer is resolved before a stage is opened; one that points outside the repository or a `--mesh-root` fails the file (exit 2).

## GitHub Action

This repository is also a GitHub Action. It installs robocad-check from its own checkout, so the tag or commit in `uses:` is the code that runs, and runs it on the models a push or pull request touches: pass or fail on the job, a summary in the job summary, SARIF so findings show as code-scanning alerts on the right line, JUnit XML, and optionally one pull request comment that updates in place.

```yaml
# .github/workflows/robot-ci.yml
name: Robot model check
on: [push, pull_request]
permissions:
  contents: read
  security-events: write   # SARIF upload
  pull-requests: write     # only for comment: "true"
jobs:
  robot-model-check:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
        with:
          fetch-depth: 0   # lets the check see what changed
      - uses: satyamdas03/robocad-check@v1
        with:
          baseline: .robocad-baseline.json   # optional: fail only on new findings
          comment: "true"
```

A fuller example is in `examples/robot-ci.yml`.

| Input | Default | What it does |
|---|---|---|
| `version` | | Leave empty to install from the Action's own checkout (the ref in `uses:`). Set a release number such as `0.1.0` to install that release from PyPI instead. |
| `working-directory` | `.` | Folder to run in. `paths`, `mesh-roots`, `exclude` and `baseline` are relative to it. SARIF paths stay relative to the repository. |
| `paths` | `.` | Files, folders or globs to check (space or newline separated). |
| `changed-only` | `true` | Pass or fail and the summary cover only models changed in this push or pull request, or whose meshes changed. A new branch, or a base git cannot diff, covers every model. SARIF always covers every matched model, because code scanning closes alerts missing from an upload. |
| `fail-on` | `fail` | `fail`, `warn` or `never`. |
| `baseline` | | Committed baseline file. Only findings not in it fail the job. A missing or broken baseline is an error (exit code 2), not a pass. |
| `mesh-roots` | | Extra folders to search for meshes, one per line. |
| `exclude` | | Globs of paths to leave out, one per line. |
| `mjcf` | `true` | Install MuJoCo so MJCF files can be checked. |
| `comment` | `false` | Post or update one pull request comment. Skipped on fork pull requests, whose token cannot write. |
| `upload-sarif` | `true` | Upload SARIF to code scanning. Private repositories need GitHub Advanced Security; the step may fail without failing the job. |
| `python-version` | `3.12` | Python for the checks (3.10 or newer). |
| `package` | | Install this instead (a wheel path, URL or folder). For testing a build. |

Outputs: `exit-code` (0 clean, 1 findings, 2 a file or the baseline could not be read), `verdict`, `fails`, `warns`, and the paths `json`, `sarif`, `junit`, `markdown`.

In the Action, `.xacro` files are skipped (run xacro in an earlier step and check the URDF it writes), `.xml` files are checked only when their root is `<mujoco>`, and USD needs `robocad-check[usd]`, which the Action does not install.

## Isaac Lab ArticulationCfg

```bash
robocad-check gen-cfg robot.urdf --stiffness 20 --damping 1 --out robot_cfg.py
robocad-check check-cfg robot.urdf robot_cfg.py --json cfg_report.json
```

`gen-cfg` writes a Python `ROBOT_CFG = ArticulationCfg(...)` module: a `UrdfFileCfg` spawn, one `ImplicitActuatorCfg` per actuated joint with explicit `stiffness` and `damping` (never `None`), URDF effort and velocity limits, and an `init_state` for every joint. Gains are required: pass `--stiffness` and `--damping`, or `--gain-rule effort` for a labelled placeholder (`1.1 x effort`, `0.04 x stiffness`, a competitor's convention, not an Isaac Lab source). The file header pins the Isaac Lab API page it targets (main branch, fetched 5 Dec 2026).

**Not run in Isaac Lab.** The generated file is never imported here. Load it in an Isaac Lab install before calling it tested.

`check-cfg` parses the file with `ast` (never runs it) and checks joint-name patterns against the URDF, numeric gains, positive limits, `init_state` coverage, and a heuristic flag for URDF limits beyond 2 pi (a possible 57.3 degree/radian factor).

## Cited maker-spec check

```bash
robocad-check datasheet robot.urdf specs/robots/franka_panda.json --json datasheet_report.json
```

A spec file (`schema: robocad-datasheet/1`) holds each value with a `source` (`url`, `retrieved` date, `quote` of fewer than 15 words). A value with no source is refused. A `null` value is reported as "needs source" and never passes. Checks: total mass against the URDF link sum (2%), per-joint effort and velocity against the URDF limits (1%), and reach from sampled forward kinematics (10%).

## Built-in maker values

```bash
robocad-check maker-values robot.urdf                       # refuses unless exactly one servo or arm group applies
robocad-check maker-values robot.urdf --group sts3215-12v   # name the servo (and so its voltage)
robocad-check maker-values robot.xml --map shoulder=dynamixel-xm430-w350-t --json maker.json
robocad-check maker-values --groups                         # what the table holds
```

Compares URDF joint `effort` and `velocity`, or MJCF actuator `forcerange`, with maker-published stall torque, no-load speed or joint maximum. Every table row cites its source URL and the date it was read; tolerance is half the last digit the maker printed. A joint is compared only when one group applies: `--map`, `--group`, or a name in the file that matches exactly one group. A file that names a servo listed at more than one voltage (STS3215 at 7.4 V and 12 V) is refused, with a line saying which groups matched and how to name one. `--table` adds or replaces rows from a CSV or JSON file, or YAML with `pip install 'robocad-check[yaml]'`. Refusals exit 0; a mismatch exits 1. This is a CLI command only; it is not one of the rows in a model report.

## Default pose against a training config

```bash
robocad-check default-pose robot.xml legged_gym_cfg.py          # MJCF keyframe (or qpos0) vs default_joint_angles
robocad-check default-pose robot.xml robot_cfg.py --key home    # name the keyframe when the file has several
robocad-check default-pose robot.urdf robot_cfg.py --line 40    # name the dict when the config has several
```

The model side is the MJCF keyframe, or `qpos0` (each joint's `ref`) when there is none. A URDF has no field for a default pose, so it is reported as not stated and only the joint names are checked. The config side is a legged_gym `default_joint_angles` dict (exact joint names) or an Isaac Lab `init_state` `joint_pos` dict (regular-expression keys, matched in full); the config is read with `ast`, never run. Per joint the output gives the model value, the config value and the difference. Joints named on one side only are listed by name; a joint matched by more than one key is named and not compared; with several keyframes or dicts the command refuses until one is named. It says where the two differ, not which is right. A difference exits 1; refusals exit 0. CLI only.

## One change at a time

```bash
robocad-check one-change robot.urdf robot.xml --out one_change/   # copies of robot.xml, each with one value from robot.urdf
```

Compares the pair as `--compare` does (`urdf_vs_mjcf` and `urdf_vs_mjcf_joints`). For each difference it writes a copy of the second file with only that one value set from the first (mass, centre of mass, inertia tensor in the link frame, joint range, effort, damping or friction), changing the text only at the attributes named, plus `index.json` and `index.md` listing each copy, the element it changed, and what the pair compared again shows: "gone" only when the copy is compared the same way and differs from the original by exactly that one difference, else "still differs" or "not confirmed" with the reason. The inputs are never written, and the output folder must be new or empty. A difference with no single element to set (a value the compare lumped from several links, the whole-robot mass, an MJCF effort stated by more than one limit, gains) is listed with the reason. CLI only.

## Plug-in points

- More formats: entry-point group `robocad_check.readers`, name = file suffix (e.g. `.usd`), object `reader(path, context) -> {"format": str, "rows": [...]}`.
- More fixers: entry-point group `robocad_check.fixers`, object `fix(path, rows, out_dir, *, mesh_boxes=None) -> {"written", "diff", "sentences"}`. The built-in fixer is `robocad_check.fixer:fix`.
