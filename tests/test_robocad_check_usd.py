"""robocad-check: USD stages run through the RoboCAD USD checks in the CLI (the ``[usd]`` extra).

Stages are built in the test with usd-core (``pxr``); without it the USD tests are skipped and the
CLI must report the file as skipped with the install hint.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# The same file runs in the RoboCAD repo (package in packages/robocad_check, Action in action/) and in
# the public robocad-check repo (both at the root).
PACKAGE = ROOT / "packages" / "robocad_check" if (ROOT / "packages" / "robocad_check").is_dir() else ROOT
ACTION_DIR = ROOT / "action" if (ROOT / "action" / "action.yml").is_file() else ROOT
SRC = PACKAGE / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from robocad_check import cli, core  # noqa: E402

try:
    from pxr import Gf, Usd, UsdGeom, UsdPhysics  # noqa: E402

    HAVE_PXR = True
except ImportError:  # pragma: no cover - exercised on machines without usd-core
    HAVE_PXR = False

needs_pxr = pytest.mark.skipif(not HAVE_PXR, reason="usd-core (pxr) is not installed")


def make_stage(path: Path, *, mass: float, inertia: tuple[float, float, float]) -> Path:
    """One articulated two-link robot: a fixed base and one moving link with a revolute joint."""
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/robot")
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
    for name, link_mass in (("base", 2.0), ("arm", mass)):
        prim = UsdGeom.Xform.Define(stage, f"/robot/{name}").GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        cube = UsdGeom.Cube.Define(stage, f"/robot/{name}/box")
        cube.CreateSizeAttr(0.1)
        mass_api = UsdPhysics.MassAPI.Apply(prim)
        mass_api.CreateMassAttr(link_mass)
        if name == "arm":
            mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia))
            mass_api.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, 0.0))
    joint = UsdPhysics.RevoluteJoint.Define(stage, "/robot/hinge")
    joint.CreateBody0Rel().SetTargets(["/robot/base"])
    joint.CreateBody1Rel().SetTargets(["/robot/arm"])
    joint.CreateAxisAttr("Z")
    joint.CreateLowerLimitAttr(-90.0)
    joint.CreateUpperLimitAttr(90.0)
    stage.GetRootLayer().Save()
    return path


def rows_for(data: dict, name: str) -> dict:
    entry = next(f for f in data["files"] if f["path"] == name)
    return {row["id"]: row for row in entry["checks"]}


def run_repo(tmp_path: Path, repo: Path) -> tuple[int, dict]:
    out = tmp_path / "out"
    code = cli.main([
        "--root", str(repo), "-q",
        "--json", str(out / "report.json"), "--sarif", str(out / "results.sarif"),
    ])
    return code, json.loads((out / "report.json").read_text(encoding="utf-8"))


@needs_pxr
def test_clean_usd_stage_is_checked_and_passes(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    make_stage(repo / "arm.usda", mass=1.0, inertia=(0.01, 0.01, 0.01))
    code, data = run_repo(tmp_path, repo)
    entry = next(f for f in data["files"] if f["path"] == "arm.usda")
    assert entry["status"] == "checked"
    assert entry["format"] == "usd"
    assert rows_for(data, "arm.usda")["parse"]["status"] == "pass"
    assert code == 0


@needs_pxr
def test_usd_inertia_defect_fails_the_run_and_names_the_link(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    # A tensor that breaks the triangle inequality (Ixx + Iyy < Izz) is not a physical body.
    make_stage(repo / "bad.usda", mass=1.0, inertia=(0.001, 0.001, 0.5))
    code, data = run_repo(tmp_path, repo)
    rows = rows_for(data, "bad.usda")
    assert rows["inertia_triangle"]["status"] == "fail"
    assert any(loc["name"] == "arm" for loc in rows["inertia_triangle"]["locations"])
    assert code == 1


@needs_pxr
def test_unreadable_usd_is_checked_with_a_parse_failure_not_a_crash(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "broken.usda").write_text("this is not usd\n", encoding="utf-8")
    code, data = run_repo(tmp_path, repo)
    entry = next(f for f in data["files"] if f["path"] == "broken.usda")
    assert entry["status"] in ("checked", "error")
    assert code in (1, 2)


def test_usd_without_pxr_is_skipped_with_the_install_hint(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pxr", None)  # makes `import pxr` raise ImportError
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "arm.usda").write_text("#usda 1.0\n", encoding="utf-8")
    report = core.check_file(repo / "arm.usda", repo, [])
    assert report.status == "skipped"
    assert "robocad-check[usd]" in report.note


def test_usd_extra_is_declared_in_pyproject():
    text = (PACKAGE / "pyproject.toml").read_text(encoding="utf-8")
    assert 'usd = ["usd-core>=24.0"]' in text


@needs_pxr
def test_usd_reference_outside_the_repo_is_refused_and_not_read(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    make_stage(outside / "secret.usda", mass=7.5, inertia=(0.01, 0.01, 0.01))
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "arm.usda").write_text('#usda 1.0\n(\n    subLayers = [@../outside/secret.usda@]\n)\n', encoding="utf-8")
    code, data = run_repo(tmp_path, repo)
    entry = next(f for f in data["files"] if f["path"] == "arm.usda")
    assert entry["status"] == "error"
    assert "stay inside the repository" in entry["note"]
    assert entry["checks"] == []  # nothing from the outside layer reached a check
    assert code == 2
    assert "secret" not in json.dumps(data)


@needs_pxr
def test_usd_asset_path_with_an_expression_is_refused_and_not_resolved(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "arm.usda").write_text('#usda 1.0\n(\n    subLayers = [@`whoami`.usda@]\n)\n', encoding="utf-8")
    code, data = run_repo(tmp_path, repo)
    entry = next(f for f in data["files"] if f["path"] == "arm.usda")
    assert entry["status"] == "error"
    assert entry["checks"] == []
    assert code == 2


@needs_pxr
def test_usd_unresolved_sublayer_fails_closed_instead_of_being_skipped(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "arm.usda").write_text('#usda 1.0\n(\n    subLayers = [@missing.usda@]\n)\n', encoding="utf-8")
    code, data = run_repo(tmp_path, repo)
    entry = next(f for f in data["files"] if f["path"] == "arm.usda")
    assert entry["status"] == "error"
    assert entry["checks"] == []
    assert code == 2


@needs_pxr
def test_loaded_layers_are_checked_against_the_allowed_folders(tmp_path):
    from pxr import Usd

    repo = tmp_path / "repo"
    repo.mkdir()
    make_stage(repo / "shared.usda", mass=1.0, inertia=(0.01, 0.01, 0.01))
    (repo / "arm.usda").write_text('#usda 1.0\n(\n    subLayers = [@shared.usda@]\n)\n', encoding="utf-8")
    stage = Usd.Stage.Open(str(repo / "arm.usda"), Usd.Stage.LoadAll)
    assert core.stage_layers_outside(stage, repo, []) == 0  # everything the stage loaded is in the repo
    sub = repo / "sub"
    sub.mkdir()
    assert core.stage_layers_outside(stage, sub, []) >= 1  # the same layers are outside a narrower root


@needs_pxr
def test_usd_reference_inside_the_repo_is_checked(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    make_stage(repo / "sub.usda", mass=1.0, inertia=(0.01, 0.01, 0.01))
    (repo / "arm.usda").write_text('#usda 1.0\n(\n    subLayers = [@./sub.usda@]\n)\n', encoding="utf-8")
    code, data = run_repo(tmp_path, repo)
    entry = next(f for f in data["files"] if f["path"] == "arm.usda")
    assert entry["status"] == "checked"
    assert code == 0


@needs_pxr
def test_usd_prim_reference_outside_the_repo_is_refused(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    make_stage(outside / "secret.usda", mass=7.5, inertia=(0.01, 0.01, 0.01))
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "arm.usda").write_text(
        '#usda 1.0\ndef Xform "robot" (\n    references = @../outside/secret.usda@</robot>\n)\n{\n}\n',
        encoding="utf-8",
    )
    code, data = run_repo(tmp_path, repo)
    entry = next(f for f in data["files"] if f["path"] == "arm.usda")
    assert entry["status"] == "error"
    assert code == 2
    assert "secret" not in json.dumps(data)


@needs_pxr
def test_clip_metadata_naming_a_file_outside_the_repo_is_refused_and_not_read(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    make_stage(outside / "clip.usda", mass=7.5, inertia=(0.01, 0.01, 0.01))
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "arm.usda").write_text(
        '#usda 1.0\ndef Xform "robot" (\n    clips = {\n        dictionary default = {\n'
        '            asset[] assetPaths = [@../outside/clip.usda@]\n        }\n    }\n)\n{\n}\n',
        encoding="utf-8",
    )
    code, data = run_repo(tmp_path, repo)
    entry = next(f for f in data["files"] if f["path"] == "arm.usda")
    assert entry["status"] == "error"
    assert entry["checks"] == []
    assert code == 2
    assert "secret" not in json.dumps(data)


@needs_pxr
def test_value_asset_that_is_not_a_layer_inside_the_repo_is_not_refused(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "tex.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (repo / "tex_stage.usda").write_text(
        '#usda 1.0\n(\n)\n\ndef Xform "robot"\n{\n    asset attr = @tex.png@\n}\n', encoding="utf-8"
    )
    code, data = run_repo(tmp_path, repo)
    entry = next(f for f in data["files"] if f["path"] == "tex_stage.usda")
    assert entry["status"] == "checked"
    assert not entry["note"]  # read, not refused as unsafe
    assert code == 2  # the stage has no physics, so nothing in it was checked


def test_the_package_and_action_carry_no_issue_number_or_mass_figure_for_7938():
    # The defect citation and the "1.0 kg" figure were not verified claims; neither may appear in the
    # package, its README, or the Action's files. Tests and evidence docs outside these are not checked here.
    roots = [PACKAGE, ACTION_DIR]
    targets = []
    for base in roots:
        targets += [p for p in base.rglob("*") if p.is_file() and p.suffix in {".py", ".md", ".toml", ".yml", ".yaml", ".json"}
                    and not {"build", "__pycache__", "tests"} & set(p.relative_to(base).parts)]
    hits = [str(p.relative_to(ROOT)) for p in targets if "#7938" in p.read_text(encoding="utf-8", errors="replace") or "1.0 kg" in p.read_text(encoding="utf-8", errors="replace")]
    assert hits == []
