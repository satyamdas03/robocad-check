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

Exit codes: `0` no blocking findings, `1` a row at or above `--fail-on` (default `fail`), `2` a file could not be checked, nothing was checked or compared, or bad usage.

Some findings name their cause directly:

- A model file that is a Git LFS pointer (the repository was cloned without `git lfs pull`) is an error that says so; meshes that are LFS pointers are named in a note.
- A MuJoCo schema error ("unrecognized attribute") says the file may be written for another MuJoCo version, with the installed version.
- A xacro that reads a launch argument it never declares (`$(arg X)` with no `<xacro:arg name="X" default="...">`) says how a ROS launch file passes it, instead of only the parser's error.
- `rest_outside_limits` on an MJCF also judges each `<key>`: a keyframe that starts a limited joint outside its own range (by more than 1% of the range) turns the row to warn and names the key and joints.
- `inertia_units` lists a link with mass but an all-zero inertia under `no_inertia` (`inertia_zeroish` names it) rather than calling it a unit error, and prints each flagged link's ratio.
- 0.1.30, security: a link, joint or mesh name in a robot file can no longer start a command in a GitHub Actions log (a name holding a line break and `::error::` could, up to 0.1.29) or send a terminal escape code. Update if you check files you did not write, for example in pull requests.
- 0.1.30: `com_far` uses a tighter margin on a URDF link whose visuals and collisions are all boxes, cylinders and spheres, because its size is then known: a centre of mass more than 0.3 m, or half the link's size, outside those shapes is reported. A base with its centre of mass 2 m away used to pass when its box was 0.6 m long. A link that names a mesh keeps the wider margin.
- 0.1.30: `com_on_joint` (URDF, command line only), a question, printed but not counted. It names a moving link whose centre of mass is exactly the joint that moves it, when that link reaches more than 0.1 m to its next joint and the file's other links place theirs. An `<inertial>` with no `<origin>` does this, and the joint then feels none of that link's weight.
- 0.1.28: `pose_hold`, a third simulated MJCF row: with the gains in this file, how far does each joint sag under gravity from its start pose? And `robocad-check limits A B` with two robot files compares each joint's range of travel too. Both are described below.
  - `inertia_too_large` also uses a tighter bound on URDF links: per axis, no body inside its box can have more than m x (hi - c)(c - lo) summed over the two other axes about its centre of mass c. It fails from 3 times that, on the root or a link a joint that is not fixed moves, when the inertial is not rotated and every visual mesh was measured. A tensor copied from a bigger part used to pass whenever it stayed under m x diagonal^2. A tensor that fits once taken about the centre of mass is left to `inertia_frame`. On 2,500 public files it moves 10 from pass to fail and 1 to warn, all 3.9 times or more over the bound for the link's box. Each was then worked out by hand against its mesh itself: every one is at least 3 times over there too. The base of a single arm (a root link that carries one moving joint) only warns: bolted down, its inertia does nothing.
  - A robot file whose text is not UTF-8 gets one clear `parse` fail, with the line and "Save it as UTF-8", in URDF as well as MJCF. An MJCF that declares an encoding Python's XML reader has no decoder for (GB2312, Shift_JIS) was left out of the report without a word; it is reported now. A file saved as UTF-16 (what `>` writes in Windows PowerShell 5.1) fails the same way: MuJoCo cannot load it, and a URDF used to pass. A URDF or MJCF that declares ISO-8859-1 or another one-byte encoding still reads as before; a xacro has to be UTF-8, because xacro on Linux opens it so.
  - `limits` no longer ends as if all is fine when it compared nothing. If a file you give is in a layout it does not read, names no joint of the robot, or has nothing to compare with, the first lines say `Not compared:` with the file and the reason, and the exit code is 2 (1 if another file differs). In the Action, that training line now fails with "could not compare a training setup".
  - `maker-values` and `default-pose` follow the same rule: when no value was compared (every joint refused, no name matched, or a URDF, which states no default pose) the first line says `Not compared:` and the exit code is 2. They used to exit 0. If some values were compared and agree, the exit code is still 0.
  - No command exits 0 any more when it checked or compared nothing. Each now says so and exits 2:
    - A plain run in which no matched file had anything to check (only scene or macro files, USD files without the `[usd]` extra, or USD files with no physics in them). In a repository that has a model to check, a pull request that changes no model still passes. `--allow-skipped` keeps the old exit code; the pre-commit hook uses it. In the Action, a repository with a `training` input is judged by that.
    - `--compare` when no link or joint could be paired. Two URDFs with no link name in common used to report "URDF and MJCF agree" as a pass. Two files of the same format are still compared by link name, and the row now says how many links that was.
    - `--limits-config` when no limit in that file could be held against any model file.
    - `zero-action`, `datasheet` (no cited value applies) and `one-change` (nothing could be paired). `record_limits` and `record_zero_action` refuse an empty list of joint names.
  - The `limits` cost line no longer says a wheel with no limit turns past its stop: a joint named as a wheel is right to have none, and in a URDF it should be `continuous`.
- 0.1.27: damping that was tuned on purpose for each simulator no longer fails `limits`. When the training damping is 2 x sqrt(stiffness) on every joint, the MJCF holds one damping of its own on every joint, and nothing else that was compared differs, the row is info: it shows the ratio and does not count it. A different effort, stiffness, armature or policy period, a slip in one damping, or a damping the MJCF never sets still fails.
  - A moving link with an inertia no real part of its mass could have fails from 2 times too small (a solid ball of the densest metal is the floor); it was a warning up to 10 times. A link that is fixed in place still warns, and so does one that can only slide, such as a point mass on two slides: its inertia does nothing.
  - False alarms fixed: a massless hub whose mass sits on a link fixed to it passes `inertia_pd` and `inertia_zeroish`, as it already passed `mass_nonpositive`; so does a small frame stated as a point mass (a zero tensor, on a fixed joint, at most 1% of the part it is fixed to); `mass_ratio` reads the body that fixed joints make, so a weightless placeholder link does not warn. A file with no `<compiler>` takes `angle="radian"` from the file that includes it also when that setting is in a second included file.
  - Clearer messages: an MJCF that is not readable XML, or not UTF-8, is a `parse` fail with the file and line (it was reported as a mesh path outside the repository, or as a crash); `--cad` rows are skipped when the file did not parse; the cost line of `rest_outside_limits` says what a small excess does.
  - Two attributes with no space between them (`name="a"pos="0 0 1"`), which MuJoCo reads and strict XML tools reject, are an `xml_strict` warn, not a refusal.
  - `float()`, `int()` and `**` (a power) are read in a xacro, and an include written from a folder above the main file (`xacro/utils.xacro` in `xacro/robot.xacro`) is found. A path on a network share that is not there no longer ends the run on Python 3.11.
- 0.1.26: `servo_chatter` and the keyframe part of `rest_outside_limits` now work on Linux, where they found nothing before (a MuJoCo enum does not equal a numpy integer there when tested with `in`). Neither fails a run by default, so a default pass or fail was not wrong, but the findings were missing. `mass_nonpositive` passes a moving link with no mass when links fixed to it carry the mass, as a wrist with a fixed flange does: the simulator merges them into one body. `inertia_placeholder` also flags any inertia below what a link of that mass can have (less than a solid ball of osmium, the densest element), on links above 1 g: a fail when a joint moves the link and the value is at least 10 times too small, else a warn. A model that crashes MuJoCo itself no longer ends the run: the simulated rows are skipped and the rest of the report is written. The Action's comment says when it is the training setup that blocks.
- 0.1.25: `--cad`, a CAD export check for URDF and xacro files, three more rows on request (the default report keeps its 27). `export_limits` warns on a moving joint left at an exporter's default limits (lower, upper, effort and velocity all 0), or with a velocity limit of 0 beside a real range and effort, which `ros2_control` holds still and MoveIt plans at any speed. `com_frame` fails when two or more links, at least half of those judged, state their centre of mass in the base frame instead of their own (read in the base frame, the centre of mass lands back at the link); it lists the corrected origin for each. `mesh_folder` fails when a mesh path points into a folder the repository does not have and names the folder that is there (`meshes/arm_A3` for a path into `meshes/arm_X3`). A deliberate choice is not judged: passive joints (effort 0 with a range), joints locked on purpose, `<mimic>` joints, stiffness or damping of any size. One false alarm fixed: `inertia_too_large` passes a xacro that multiplies its inertias by a simulator scale on purpose (a property that is, say, 100 under a Gazebo argument and 1 otherwise) when every flagged link fits with the scale at 1, and names the property; the check expands the file a second time with the scale at 1 to decide. A real oversized tensor still fails. In CI, set the Action's `cad: "true"` or run `robocad-check init-ci --cad`.
- 0.1.24: two false alarms fixed. `range_units` passes a robot file with no `<compiler>` when another `.xml` in the same folder includes it and sets `angle="radian"` (a `scene.xml` that reads `<include file="arm.xml"/>` then `<compiler angle="radian"/>`; MuJoCo reads the ranges as radians in either order), and names that file. `inertia_too_large` no longer flags a welded marker frame (under 1 mg with every inertia term under 1e-9 kg.m^2, on a fixed joint), the rule the other inertia rows already use: a dummy frame stated as 1e-12 kg with a 1e-12 tensor broke the size bound by a factor of 100 while having no physical effect. A real part with an oversized tensor still fails.
- 0.1.23: `range_units`, a new MJCF row. MuJoCo reads joint ranges in degrees unless `<compiler>` sets `angle="radian"`, so a hinge written `range="0 1.7453"` (100 degrees in radians) stops at 1.75 degrees. The row fails when the file has a `<compiler>` without `angle="radian"` and every applied hinge or ball range lies within 2 pi, and names the position actuators whose `ctrlrange` (never converted) drives toward the same numbers in radians. It warns on a file with no `<compiler>` (often a fragment that another file includes) and when the ranges are written but `limited="false"` leaves the joints with no limits. A URDF report carries `com_far` in its place, so both reports have the same row count.
- 0.1.22: `com_far`, a new URDF row that needs no mesh files. A centre of mass more than 1 m (or twice the link's size) outside its link, judged against the link's origin, the joints it carries and its box, cylinder and sphere shapes, is a warn; it is a fail, so the default `--fail-on fail` and the `init-ci` workflow stop the push, when the weight it hangs on a joint at the zero pose is more than that joint's effort limit. The case behind it: a COM written `-000009 000002 0.12` where `-0.000009 0.000002 0.12` was meant puts the link 9 m away, and the joint above it needs about 94 N m against a 30 N m limit. Before, only `com_outside` saw it, as a warn and only with the meshes present.
- 0.1.21: every fail and warn finding ends with what it could cost: a wasted training run, a bad hardware session, or a result that won't carry over (also an `impact` key in the JSON). The GitHub Action checks the training setup too: give it `training` lines (robot file and training configs, as for `robocad-check limits`: motor limits, plus drive gains, armature and timing where both sides state them or you pass the timing flags) and every push and pull request compares them, in the same comment and job summary, with a cost line. A robot file inside an installed package is written `pkg:NAME/path`. `init-ci --training "MODEL CONFIG..."` writes it. Passive joints inside a loop an `<equality>` closes are no longer warned as +-pi placeholders: the loop sets their angle.
- 0.1.20: every fail and warn row carries a `cost`: one plain sentence on what the finding costs in simulation, from the row's own numbers and one named law (angular acceleration = torque / inertia; inertia grows with mass x size squared), or MuJoCo's own error text where MuJoCo refuses to load the defect. It is a `cost` key in the JSON report a `cost` line under each finding in the console, and a **Cost:** line in the `--markdown` summary; a row with nothing to measure gets none rather than a guess.
- 0.1.19: `robocad-check init-ci` sets up the GitHub Action in one command: it writes `.github/workflows/robocad-check.yml` (one pull request comment, the check fails at `--fail-on`), with `--baseline` records today's findings so only new ones block, and prints the badge. The badge now links to the repository's live report: the browser checker downloads the public files at that commit from GitHub and runs the same checks in the tab, nothing stored.
- 0.1.18: `limits` follows an MJCF split over several files (`<include>`, spliced in as MuJoCo does; each value names the file it sits in) and compares the drive's gains, joint by joint: stiffness and damping in an Isaac Lab actuator config against the MJCF's position actuators (stiffness = kp; damping = the joint's damping plus the actuator's kv). It also shows the physics step and the policy period on both sides (`--sim-dt`, `--decimation`, `--mujoco-decimation` when the files do not set them). Each gain that differs gets its ratio range and what it can do to the policy, worded as a question, since a gain tuned per simulator may be deliberate.
- 0.1.17: `inertia_placeholder` is a fail, not a warn, when a round placeholder tensor is less inertia than any body of that mass can have (below a solid ball of osmium, the densest element), for example 0.001 on every axis of a 10 kg body. New `name_chars` row (warn): a link or joint name holding a quote mark, `<`, `>`, `&`, a backtick, a control character or edge spaces, usually an XML escape gone wrong.
- 0.1.16: `effort_velocity` no longer holds a `<mimic>` joint to effort and velocity: a mimic joint follows another joint and has no drive of its own. It is listed under `mimic_skipped`, and a row that changes keeps the earlier verdict in `tier1_status`. A mimic joint that states both is not listed.
- 0.1.15: `inertia_pd` and `inertia_zeroish` exempt a massless root with a zero tensor only when `mass_nonpositive` exempts it too (the root states no inertial, or it has a single fixed child). 0.1.14 exempted any such root, and its note said `mass_nonpositive` exempts it the same way, which was not true for a root with a moving child or several children; those roots fail again, as `mass_nonpositive` fails them.
- 0.1.14: xacro: a plain URDF `<link>` beside a macro named `link` is the link, not a macro call; list literals, `==` on lists, `str.startswith` / `endswith` / `split`, `map(float, ...)` and `list(...)` are read; the first `xacro:arg` default wins, as in ROS xacro; `xmlns:*` declared on an included file's root is kept on the output (`drake:` tags no longer fail as an unbound prefix); an expression over 4,000 characters, or text over 20,000 holding `${` or `$(`, is refused rather than scanned. A massless root link with a zero tensor is exempt from `inertia_pd` and `inertia_zeroish`, as `mass_nonpositive` already exempts it. `com_outside` does not flag a COM that lies inside the link's collision box when only its visual is placed elsewhere (command line). A one-line file that is a Git symlink checked out as text is skipped with its target named, not reported as a parse failure (command line). An MJCF scene that includes a robot whose mesh files are not in the repository is a parse warn naming that file, as the robot file is, not a parse fail (command line).
- 0.1.13: `limits` reads mjlab configs (an arm group trained at 8 Nm against the MJCF's 20 on one joint; a G1 profile that capped each joint at its stiffness), Isaac Lab `asset_path=f"{ASSET_DIR}/..."` to pick the config that loads the model, and `effort_limit_sim` dicts on custom delayed PD actuators. `inertia_triangle` judges a tensor with products of inertia on its principal moments, as MuJoCo does (a link with ixy equal to ixx passed before, and MuJoCo refuses it). A xacro macro argument written `True` or `False` is the boolean, as ROS xacro reads it. On MJCF: `meshdir="./"` is the model's own folder, a mesh path resolves under meshdir (a texture under texturedir) as MuJoCo resolves it, an include that is not where it says is a parse fail (not an unsafe path), a massless free body whose welded bodies carry mass passes (MuJoCo loads it), and a file with no bodies, or one naming a body only its scene adds (terrain), is skipped with the reason.
- `limits` compares armature too: a training config's `dof_armature_list = [0.03] * 23` against an MJCF that sets 0.05 on 8 joints and nothing (0) on the other 15 reports all 23 (see Joint limits against training configs). A top-level `NAME = RobotConfig(dof_names=[...], ...)` is its own column, and only the column that loads the model is compared.
- On an MJCF, `contact_at_rest` and `servo_chatter` run a few simulated steps (command line only; the browser checker does not run MuJoCo). `contact_at_rest`: for each `<key>` (or `qpos0` when there is none), contacts deeper than 10 mm between geoms not both fixed to the world; held for 0.1 s with the position servos at that pose, a body in such a contact reaching 2 m/s is thrown. A keyframe that throws a body is a warn (a stand key with both soles 66 mm in the floor); deep contacts that throw nothing, or at `qpos0` only, are info. `servo_chatter` (info, not counted): each position servo nudged 0.01 rad off target with gravity off keeps flipping its velocity sign at the step rate and does not settle, typically a `forcerange` reached within a few mrad of error, so the servo is bang-bang.
- `pose_hold` (MJCF, command line only) is a question, printed but not counted, and never a warn or a fail: a soft gain may be deliberate. For each hinge joint with a position servo, at each `<key>` (or `qpos0`), it predicts the sag as gravity torque over servo stiffness, then simulates 4 s with the base held, contacts off and every servo at the pose. A joint is named only when both are above 10 degrees (a servo whose force limit is below the gravity torque counts as above). Gravity compensation and springs in the file are taken into account. "Not judged", never "pass", for joints driven by plain motors (the gains are in your controller), slide joints, and every URDF (it has no gains). At most three start poses are simulated per file.
- Three more command-line rows (0.1.28), all questions, printed but not counted, because a file can be tuned on purpose:
  - `load_over_limit` (URDF and MJCF): for each moving joint, the pose inside the joints' own ranges in which gravity loads it most, against its limit (URDF `effort`; in an MJCF the force the actuators can give). An arm whose bare weight needs 49 N m at a shoulder limited to 40 is a question that gives both numbers. A sliding joint with no rotary joint before it, such as a lift column, carries the same load in every pose, and the row says so. The base is upright and fixed, and links blocking each other are not looked at. Not judged, and counted as such: joints with no limit above 0, mimic pairs, joints in an equality or tendon, joints with a spring, the virtual joints of a floating base, a wheel suspension (the ground carries the wheel), and a joint that turns without end in a model of one or two joints (a pendulum to swing up is weak on purpose).
  - `mesh_inside_out` (STL and OBJ): a closed part of a mesh whose faces point inwards. A volume summed over the faces counts that part as minus its size, so a mass computed from the mesh comes out low; the row gives the mesh, how many parts, and by how much. A cavity inside a solid is not reported, nor is anything that changes the volume by 5% or less.
  - `gain_below_limit` (MJCF): a position servo whose gain, over its whole control range and joint range, never reaches 10% of its own `forcerange`. A gripper with gain 200 over 0.05 m squeezes with at most 10 N, whatever its 500 N limit says.
  - A spec file for `robocad-check datasheet` may now give `payload_kg` (a cited value) and `payload_link` (the URDF link that carries it): the same worst-pose check with that mass added. A shortfall is a question, since makers often rate a payload for less than full reach.
- In a folder scan, two models of the same robot (files sharing at least 3 link names, and at least half of the smaller file's) with a link mass one digit apart (2.2556 kg in one, 0.2556 kg in the other) each get a `sibling_mass_typo` info row naming the other file. `--compare` then compares every link mass of the pair.

## Check every pull request: one command

```
pip install robocad-check
robocad-check init-ci            # add --baseline to block only new findings, --fail-on warn to block warnings too
git add .github/workflows/robocad-check.yml && git commit -m "Check robot models on every pull request"
```

`init-ci` writes a workflow like the one below (it will not overwrite one without `--force`) and prints the badge for your README.

## Check every pull request: copy one file

Save this as `.github/workflows/robot-ci.yml` in your robot repository. Every pull request that touches a URDF, MJCF or USD file, or a mesh, is checked; findings show on the changed line and in one pull request comment.

```yaml
name: Robot model check
on:
  pull_request:
    paths: ["**/*.urdf", "**/*.xml", "**/*.mjcf", "**/*.usd", "**/*.usda", "**/*.usdc", "**/*.usdz", "**/*.stl", "**/*.obj", "**/*.dae"]
permissions:
  contents: read
  security-events: write
  pull-requests: write
jobs:
  robot-model-check:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
        with:
          fetch-depth: 0
      - uses: satyamdas03/robocad-check@v1
        with:
          comment: "true"
          usd: "true"
```

Already have findings you will fix later? Run `robocad-check . --write-baseline .robocad-baseline.json`, commit the file, and add `baseline: .robocad-baseline.json` under `with:`. Only new findings then fail a pull request. The full workflow, with push checks and the JUnit report, is `examples/robot-ci.yml`. SDF is checked in the [browser checker](https://robocad-twin-check.netlify.app/), not yet here.

## Checked with RoboCAD badge

For a public repository whose models pass, or whose findings are fixed. The badge opens the repository's live report: the browser checker downloads the robot files at that commit from GitHub and runs the same checks in the tab (public repositories only; nothing is stored, nothing is sent back). `robocad-check init-ci` prints it with your repository filled in.

```markdown
[![Checked with RoboCAD](https://img.shields.io/badge/checked%20with-RoboCAD-0070a8)](https://robocad-twin-check.netlify.app/#/repo?repo=OWNER/NAME)
```

Add `&sha=COMMIT` to pin the report to one commit, or `&path=FILE` to pick one model in a repository that holds several.

## Options

| Flag | What it does |
|---|---|
| `--root DIR` | Repository root. Output paths are relative to it. |
| `--fail-on LEVEL` | Lowest row status that fails the run: `fail` (default), `warn` or `never`. |
| `--changed-since REF` | Only models changed since a git ref, or whose meshes changed. |
| `--mesh-root DIR` | Extra folder to search for meshes (repeatable). |
| `--allow-skipped` | Exit 0 when no matched file had anything to check, instead of 2. For commit hooks, which pass only the files you changed. |
| `--exclude GLOB` | Leave out matching paths (repeatable). |
| `--cad` | CAD export check for URDF and xacro: adds `export_limits`, `com_frame` and `mesh_folder` (joints left at an exporter's default limits, centres of mass written in the base frame, mesh paths into folders the repository does not have). Off by default. |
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

## Strict XML (`xml_strict`)

MuJoCo reads XML with TinyXML2, which ends a comment at the first `-->` and accepts `--` inside one. XML 1.0 does not, so a comment nested in a comment (`<!-- old <!-- inner --> tail -->`) loads in MuJoCo but is refused by strict parsers: Python's expat, lxml, xmllint, ROS Python tooling. Such a URDF or MJCF (or an MJCF include) is read the way TinyXML2 reads it: the comment ends at the first `-->`, so anything between that and the outer `-->` is part of the model and is checked and screened. Every other check runs as usual, and an `xml_strict` warn row gives the strict parser's line, column (1-based) and reason, and the line of the comment that caused it. It blocks a run only with `--fail-on warn`. Only this comment problem is read leniently; a file with any other strict XML error is reported as before. Xacro files are never read leniently, because ROS xacro parses strictly.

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
| `usd` | `false` | Install usd-core so USD files are checked. Without it they are skipped. |
| `comment` | `false` | Post or update one pull request comment. Skipped on fork pull requests, whose token cannot write. |
| `upload-sarif` | `true` | Upload SARIF to code scanning. Private repositories need GitHub Advanced Security; the step may fail without failing the job. |
| `python-version` | `3.12` | Python for the checks (3.10 or newer). |
| `package` | | Install this instead (a wheel path, URL or folder). For testing a build. |
| `training` | | Training setups to check, one per line: `MODEL CONFIG [CONFIG...]` with any `robocad-check limits` flags. Runs on every push and pull request. A file inside an installed package is `pkg:NAME/path`. |
| `training-packages` | | Packages a `training` line reads with `pkg:` (an asset library), one per line. Installed as wheels with `--no-deps`: their files are read, nothing in them is imported. |
| `cad` | `false` | `true` adds the CAD export check (`--cad`) to every URDF and xacro file. |
| `training-fail-on` | `warn` | `warn` fails the job when a training setup differs from its robot file; `never` only reports it. |

Outputs: `exit-code` (0 clean, 1 findings, 2 a file or the baseline could not be read), `training-exit-code` (0 agrees or none given, 1 differs, 2 could not compare), `verdict`, `fails`, `warns`, and the paths `json`, `sarif`, `junit`, `markdown`.

### The training setup in the same check

A training repository often takes its robot file from a library rather than holding it. Name both sides and the check compares them on every push and pull request, whatever changed:

```yaml
      - uses: satyamdas03/robocad-check@v1
        with:
          comment: "true"
          training: |
            pkg:assetlib/robots/biped/biped.xml pkg:assetlib/robots/biped/biped_constants.py src/train/env_cfg.py
          training-packages: |
            assetlib
```

Or in one command: `robocad-check init-ci --training "pkg:assetlib/robots/biped/biped.xml src/train/env_cfg.py" --training-package assetlib`. With training lines the workflow runs on every change, since a pull request may touch only a training config.

In the Action, `.xacro` files are skipped (run xacro in an earlier step and check the URDF it writes), `.xml` files are checked only when their root is `<mujoco>`, and USD files are checked only with `usd: "true"`.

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

A spec file (`schema: robocad-datasheet/1`) holds each value with a `source` (`url`, `retrieved` date, `quote` of fewer than 15 words). A value with no source is refused. A `null` value is reported as "needs source" and never passes. Checks: total mass against the URDF link sum (2%), per-joint effort and velocity against the URDF limits (1%), and reach from sampled forward kinematics (10%). With `payload_kg` (cited like the others) and `payload_link` (a plain string, the URDF link that carries it), it also asks whether every joint can hold that mass, placed at the origin of that link, in the worst pose.

## Built-in maker values

```bash
robocad-check maker-values robot.urdf                       # refuses unless exactly one servo or arm group applies
robocad-check maker-values robot.urdf --group sts3215-12v   # name the servo (and so its voltage)
robocad-check maker-values robot.xml --map shoulder=dynamixel-xm430-w350-t --json maker.json
robocad-check maker-values --groups                         # what the table holds
```

Compares URDF joint `effort` and `velocity`, or MJCF actuator `forcerange`, with maker-published stall torque, no-load speed or joint maximum. Every table row cites its source URL and the date it was read; tolerance is half the last digit the maker printed. A joint is compared only when one group applies: `--map`, `--group`, or a name in the file that matches exactly one group. A file that names a servo listed at more than one voltage (STS3215 at 7.4 V and 12 V) is refused, with a line saying which groups matched and how to name one. `--table` adds or replaces rows from a CSV or JSON file, or YAML with `pip install 'robocad-check[yaml]'`. A mismatch exits 1; when every joint is refused, so nothing was compared, it exits 2. This is a CLI command only; it is not one of the rows in a model report.

## Default pose against a training config

```bash
robocad-check default-pose robot.xml legged_gym_cfg.py          # MJCF keyframe (or qpos0) vs default_joint_angles
robocad-check default-pose robot.xml robot_cfg.py --key home    # name the keyframe when the file has several
robocad-check default-pose robot.urdf robot_cfg.py --line 40    # name the dict when the config has several
```

The model side is the MJCF keyframe, or `qpos0` (each joint's `ref`) when there is none. A URDF has no field for a default pose, so it is reported as not compared (exit 2) and only the joint names are checked. The config side is a legged_gym `default_joint_angles` dict (exact joint names) or an Isaac Lab `init_state` `joint_pos` dict (regular-expression keys, matched in full); the config is read with `ast`, never run. Per joint the output gives the model value, the config value and the difference. Joints named on one side only are listed by name; a joint matched by more than one key is named and not compared; with several keyframes or dicts the command refuses until one is named. It says where the two differ, not which is right. A difference exits 1; refusals exit 0. CLI only.

## Deploy wrapper at zero action (`zero-action`)

```bash
robocad-check zero-action zero_action.json go2_config.py --model go2.xml       # recorded targets vs training vs model
robocad-check zero-action deploy/configs/go2.yaml go2_config.py --model go2.xml   # a deploy YAML, read statically
```

A policy's action is an offset: the deployment wrapper sends `reference + scale x action` to the joints. If the wrapper's reference angles are not the ones the policy was trained around, every command is offset, even when the model's keyframe and the training config agree (unitree_ros issue #157 had this shape). At zero action the wrapper's targets are its reference, so this compares them with the training reference joint by joint, and with the model's keyframe (else qpos0, as `default-pose` reads it) when `--model` is given. Per joint: wrapper target, training reference, model value, the difference (wrapper minus training), and which side stands apart ("wrapper differs from training and model"). Within 0.001 rad counts as the same; any difference exits 1, bad input exits 2. It says where they differ, not which is right.

The wrapper is never run or imported here. Two ways in:

- Record what it sends, in your own environment, with zero action, and write it out with the helper (it only writes JSON):

  ```python
  import numpy as np
  from robocad_check.record_zero_action import write

  wrapper = build_wrapper_as_deployed()            # your code, unchanged
  targets = wrapper.compute_joint_targets(np.zeros(wrapper.num_actions))
  write(wrapper.joint_names, targets, "zero_action.json")
  ```

  or `python -m robocad_check.record_zero_action --names a,b --targets 0.1,0.8 --out zero_action.json`. JSON `{"joint": value}` and CSV `name,value` also work.
- A deploy config read statically (unitree_rl_gym `deploy_mujoco` style: `default_angles` and `action_scale`; target = `default_angles` + scale x 0). The report says "read from deploy config, not recorded".

A target list with no joint names is paired with `--order FILE` (one joint name per line, or a JSON / YAML list), else with the actuator order of the `--model` MJCF, and the report says which order was used. When the lengths differ, when the MJCF only `<include>`s its robot (pass the included file), or when there is no order, the check refuses; it never guesses an order. The training side is read as in `default-pose` (legged_gym `default_joint_angles`, Isaac Lab `init_state` `joint_pos` regular expressions, `--line N`) or from a YAML `default_joint_angles` map. Joints on one side only are named. `--json` writes the result with its `zero_action` row; `--sarif` writes the row with one result per joint that differs, at its line in the targets file. An MJCF with no keyframe starts at qpos0 (0 for most joints), so its column differs from a bent-knee reference; that is reported as "model differs from wrapper and training".

## Joint limits against training configs

```bash
robocad-check limits go2.urdf go2_cfg.py                  # URDF effort/velocity vs Isaac Lab actuator configs
robocad-check limits rpl.xml train.yaml robot_cfg.py      # MJCF vs two configs, one table
robocad-check --limits-config cfg/go2_cfg.py              # the same as a config_limits row in every report
robocad-check limits go2.urdf --recorded limits_recorded.json   # what your simulator actually loaded
robocad-check limits robot_v1.xml robot_v2.xml            # two robot files: each joint's range of travel as well
robocad-check limits scene.xml robot_cfg.py --sim-dt 0.005 --decimation 4 --mujoco-decimation 20   # gains and timing, sim to sim
```

Per joint and quantity (effort, velocity; armature, stiffness and damping where a config states them) it gives the robot file's value, each config's value with its file and line, and the ratio (config / model); values differ when the ratio is off 1 by more than 0.5%. It says where they differ, not which is right. When the value written with fewer decimal places is the other one rounded to that many places (2.45 and 2.5), the row says so; it still counts as a difference.

- Two robot files (0.1.28): the total travel of each joint (upper minus lower), since two files can put zero in different places; it differs when one is more than 25% above the other, and both ends of both ranges are printed. Names match exactly, or after dropping a trailing `_joint`. A joint with no limit in one file, or a full turn (plus or minus pi, the usual placeholder), is listed as not compared. Only files you name on the `limits` command are compared: a folder scan never pairs them, because two hardware versions can differ for good reasons.
- URDF: `<limit effort velocity>`.
- MJCF, read with default classes as MuJoCo does: the smallest of the joint's `actuatorfrcrange`, an actuator's `forcerange` times `|gear|`, and, for a motor-type actuator (force = gain x control), `ctrlrange` times `|gear x gain|`. A position or velocity actuator's `ctrlrange` is a target, never read as a torque. MJCF states no velocity limit. `<include>` files are followed (inside `--root` when the model sits there, else inside the model's folder; a loop or a missing file is an error).
- Drive gains: one position-type actuator gives stiffness = kp x gear^2 and damping = the joint's `damping` + kv x gear^2; Isaac Lab's drive damping is a velocity gain, and MuJoCo applies both terms. A `<motor>` actuator (PD in your controller code) or none: not compared, and the row says why. A kv from `dampratio` is not read. The suggested fix follows the MJCF's integrator: under Euler (MuJoCo's default) it puts the trained damping on the joint, since Euler integrates joint damping implicitly but kv explicitly; under implicit or implicitfast it uses kv. Differences come with the ratio range and a question, for example: "Damping: robot_cfg.py has 365x to 667x more damping than scene.xml on 12 joint(s) ... a policy trained with more damping than it meets can overshoot or oscillate ... Is the difference deliberate?"
- Timing: the MJCF's `<option timestep>` against `sim.dt` x `decimation` in the config, or the flags. Only a different policy period counts as a difference; a different physics step alone is shown with a question.
- Python, read with `ast` and never run: Isaac Lab actuator configs (`joint_names_expr` with `effort_limit`, `effort_limit_sim`, `velocity_limit`, `velocity_limit_sim`, or the newer `actuator_effort_limit`, `actuator_velocity_limit`, `joint_effort_limit`, `joint_velocity_limit`; a number, a constant expression, or a dict of regular expressions; a field the call leaves out is read from the config class and its base classes, followed through imports inside `--root`), dicts such as `torque_limits = {...}`, and lists paired with a `joint_names` list (or `dof_names`, `motor_names`), as assignments or as keywords (`replace(cfg, dof_effort_limit_list=[...])`). When one file holds several robot configs (an `ArticulationCfg`, an `X.actuators = {...}` set, a class), each is its own column, named `file.py [X]`.
- A list with no joint names beside it (`motor_effort_limit_list: [...]`) is read in the model's joint order only when the model is MJCF (its document order is MuJoCo's; a URDF's need not be the simulator's) and the list has exactly one value per joint; the field and a note say so. Any other unnamed list is listed as not read.
- YAML (`pip install 'robocad-check[yaml]'`): the same names as keys, a map of joint name or regular expression to number, or a group with `joint_names_expr`.
- mjlab actuator configs, read the same way: `BuiltinPositionActuatorCfg` / `BuiltinMotorActuatorCfg` / `BuiltinVelocityActuatorCfg` with `target_names_expr` and `effort_limit` / `armature`, set as separate module-level constants or built one per joint in a generator (`for name, k in zip(NAMES, STIFFNESS)`). An attribute of a constructor call (`ACTUATOR_5020.effort_limit` where `ACTUATOR_5020 = ElectricActuator(effort_limit=25.0, ...)`) is read from its keyword. An mjlab robot config (a file that names the MJCF and builds its `EntityArticulationInfoCfg`) supplies the model's values where the MJCF states none, because mjlab writes them into the model: `robocad-check limits g1.xml g1_constants.py env_cfgs.py` compares a training config's caps against the G1's own.
- A name that holds both an effort and a velocity word (`effort_weaken_velocity_limit`) is neither limit and is not compared.
- Constants are folded: module and class names assigned one value, arithmetic on them (`23.5 * GEAR`), `[x] * n`, list and dict comprehensions over a literal list or `range(n)`, `abs` / `min` / `max` / `round`, and names imported from modules inside `--root` (`limits` defaults `--root` to `.`; the main run uses its own `--root`). A name assigned two different values is not read.
- humanoid-gym style `class safety: torque_limit = 0.85` is read as a training clip: that factor times the effort of the URDF its `asset.file` names (found inside `--root`), shown as its own column. Against that same URDF the ratio is the factor by design, so those rows are shown as info and not counted; against another robot file (an MJCF of the same robot) they are compared.
- An MJCF joint driven by one actuator with no `forcerange` (a position actuator, or a motor with no `ctrlrange`) shows "no limit" and counts as a difference against a config that caps its torque.
- Computed at run time, listed as "computed at run time: not read" with file and line, never zero and never the default written in the code: a call to any other function, `os.environ` / `os.getenv`, a file read.
- Armature (rotor inertia added to a joint), when a config states it: Isaac Lab's actuator `armature=` (a number or a dict of regular expressions), and names `armature`, `dof_armature_list`, `joint_armature` (a dict, or a list paired with the joint names). Against an MJCF joint's `armature`, read through default classes; a joint with no `armature` is MuJoCo's default 0 and shown as "0 (not set, MuJoCo default)", so a config that trains with armature on it differs. URDF has no armature element: the config's values are listed as not compared. Armature rows appear only for configs that state armature; a config that does and differs now exits 1.
- When one file holds several robot configs that each load a robot file (`urdf_file=`, `xml_file=`, legged_gym `asset.file`), only the configs that load the model you pass are compared; the others are named in a note with the file they load.

### Torque–speed curves

A curve actuator has three numbers, and each is compared on its own row: the peak (stall) torque against the robot file's effort (row "peak torque (vs effort)"), the continuous clip against its effort (row "effort (continuous clip)"), and the no-load speed against its velocity (row "velocity (no-load speed)"). A DC motor's peak (`saturation_effort`) is above its clip by design, so its row is info: printed, and in the JSON with `"kind": "info"`, but never counted as a difference, never a warning and never part of the exit code; when it equals the clip, only the clip's row is shown. A `Y1` peak and a table peak are the clip itself and count. The curve the reader assumes is printed with each one:

| Config class | Formula read | Peak | Continuous clip | No-load speed |
|---|---|---|---|---|
| `DCMotorCfg`, `ActuatorNetMLPCfg`, `ActuatorNetLSTMCfg` (Isaac Lab `DCMotor`) | `tau_max(v) = min(saturation_effort * (1 - v / velocity_limit), effort_limit)`, `tau_min(v) = max(saturation_effort * (-1 - v / velocity_limit), -effort_limit)` | `saturation_effort` | `effort_limit` | `velocity_limit` |
| A config class with `Y1`, `Y2`, `X1`, `X2` whose actuator class reads `cfg.Y1` and `cfg.X2` in its own `_clip_effort` (the shape of unitree_rl_lab's `UnitreeActuator`) | `\|tau\| <= Y1` (`Y2` when the torque opposes the motion) while `\|v\| < X1`, then falling linearly to 0 at `\|v\| = X2` | `Y1` | none: `Y1` is the clip up to `X1`; `effort_limit`, if set, is not used by this clip | `X2` |
| `RemotizedPDActuatorCfg` | `\|tau\| <= interp(q, table[:, 0], table[:, 2])` over `joint_parameter_lookup` | largest `\|torque\|` in the table | (the table) | none stated |

The class is found by name in the config file or through imports inside `--root`, up its base classes; values in the call win over class defaults. A curve parameter of `1e9` or more (the usual "no limit" default) is shown as unbounded and not compared; `None` or `MISSING` is not set (a DC motor with no `effort_limit` uses the robot file's value, so there is nothing to compare). Any other actuator class, a config class whose `class_type` points at an actuator class with its own effort clip, an Isaac Lab motor model such as `BamActuatorCfg`, or a class the reader cannot find, is listed as "curve not read" with its file and line; no curve is guessed. A curve field set after the actuator is built (`CFG.actuators["legs"].saturation_effort = 40`) is listed as not read.

### Limits recorded in your simulator (`--recorded`)

When the limits are only known once the simulator has loaded the robot, record them in your own environment and compare the file. The helper only writes JSON; nothing of yours is imported by robocad-check. Isaac Lab, after the scene is built (`joint_effort_limits` and `joint_vel_limits` are the limits given to the solver, one row per environment):

```python
from robocad_check.record_limits import write

robot = env.unwrapped.scene["robot"]
effort, velocity = robot.data.joint_effort_limits, robot.data.joint_vel_limits
write(robot.joint_names, "limits_recorded.json",
      effort=getattr(effort, "torch", effort)[0].tolist(), velocity=getattr(velocity, "torch", velocity)[0].tolist(),
      source="Isaac Lab ArticulationData")
```

MuJoCo, from the compiled model (an actuator's `forcerange` is in actuator units, so times `|gear|`; the smaller of that and the joint's `actuatorfrcrange`, as `limits` reads an MJCF):

```python
import mujoco
from robocad_check.record_limits import write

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
```

Or `python -m robocad_check.record_limits --names FL_hip,FL_calf --effort 23.7,45.43 --out limits_recorded.json`. A 2-D array is accepted only when every environment's row is the same (randomized limits have no single answer); an unlimited joint (inf) is written as null and not compared. `robocad-check limits MODEL --recorded FILE` (repeatable, with or without configs) adds a `FILE (recorded)` column.

A key with regular-expression characters is matched in full against the joint names, as Isaac Lab does; any other key must equal a name. A joint matched by keys with different values is named and not compared. Keys that match no joint, joints with no config value, and values the reader could not read (with file and line) are listed, never guessed. A difference exits 1. With `--limits-config` (inside `--root`, repeatable) each URDF and MJCF report gets a `config_limits` row: warn when a value differs, pass when all compared values agree, info when nothing could be compared; it is in the JSON and SARIF like any row.

## Which config the training uses (`--entry`)

```bash
robocad-check --limits-config cfg/go2_cfg.py --entry scripts/train.py --task Flat-Go2-v0
robocad-check limits go2.urdf a_cfg.py b_cfg.py --entry scripts/train.py --task go2 --root .
```

A mismatch in a config the training never loads matters less than one in the config it trains with. `--entry` names the training script; the files it reaches are found by reading Python with `ast`, never by running it:

- imports that resolve to a file inside `--root` (each package's `__init__.py` on the way counts); imports of installed packages are left out;
- `importlib.import_module("literal")`; Isaac Lab's `import_packages(__name__, ...)` (every subpackage `__init__.py`);
- string paths to `.yaml`, `.xml`, `.urdf`, `.mjcf` and USD files, beside the file or under the root; a path after a placeholder (`'{LEGGED_GYM_ROOT_DIR}/resources/a.urdf'`, an f-string, `os.path.join(X, "a.urdf")`) is matched by its ending under the root, and the walk says which file matched;
- Isaac Lab `gym.register(id=..., kwargs={"..._entry_point": ...})` targets (a string with `{__name__}`, `{module.__name__}` or a module-level string constant filled in, `"pkg:file.yaml"`, or an imported class) and legged_gym `task_registry.register("name", Env, Cfg(), TrainCfg())` configs;
- inside a reached YAML file, values that name a model or config file; inside a reached MJCF, `<include file>`.

The task is picked at run time, so `--task NAME` names it: only that task's registered configs count, and a config registered only for another task is tagged "not on the training path: registered for task ...". Without `--task` every registered task counts, and the walk says so. Each file in the report, and each file an `xml_strict` or `config_limits` row names, is tagged "on the training path" or "not reached from --entry". When one file holds several robot configs, each `config_limits` column is tagged by name: "not used on the training path" when the file is reached but no reached file names that config (directly, or through another definition in the same file that a reached file names, such as `B = A.copy()`). A file the registering file imports only to register another task (legged_gym's `envs/__init__.py`) is not on the path for this task; a config the chosen task's config imports (a flat config subclassing the rough one) is. What the walk cannot follow (a computed import, `eval` or `exec`) is listed with file and line, and then every "not reached" or "not used" tag adds "(walk incomplete: N not followed)", since "not reached" is then not proof. Paths read from configs are looked up only inside `--root` (a network or absolute path is never opened). Every import in a reached file counts, including ones inside functions that may never run, and a string path counts for the whole file that writes it, whichever config in that file names it. A placeholder path that matches no file under the root (an output such as `params/env.yaml`) is a note, not a gap.

## One change at a time

```bash
robocad-check one-change robot.urdf robot.xml --out one_change/   # copies of robot.xml, each with one value from robot.urdf
```

Compares the pair as `--compare` does (`urdf_vs_mjcf` and `urdf_vs_mjcf_joints`). For each difference it writes a copy of the second file with only that one value set from the first (mass, centre of mass, inertia tensor in the link frame, joint range, effort, damping or friction), changing the text only at the attributes named, plus `index.json` and `index.md` listing each copy, the element it changed, and what the pair compared again shows: "gone" only when the copy is compared the same way and differs from the original by exactly that one difference, else "still differs" or "not confirmed" with the reason. The inputs are never written, and the output folder must be new or empty. A difference with no single element to set (a value the compare lumped from several links, the whole-robot mass, an MJCF effort stated by more than one limit, gains) is listed with the reason. CLI only.

## Plug-in points

- More formats: entry-point group `robocad_check.readers`, name = file suffix (e.g. `.usd`), object `reader(path, context) -> {"format": str, "rows": [...]}`.
- More fixers: entry-point group `robocad_check.fixers`, object `fix(path, rows, out_dir, *, mesh_boxes=None) -> {"written", "diff", "sentences"}`. The built-in fixer is `robocad_check.fixer:fix`.
