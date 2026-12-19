"""CAD export check (``robocad-check --cad``, 0.1.25, 19 Dec 2026): rows for a URDF straight out of a CAD
exporter (SolidWorks, Onshape, a spreadsheet converter), run before anyone simulates.

Three exporter defaults keep turning up in public robot files:

* ``export_limits`` - moving joints whose ``<limit>`` was never filled in. Lower, upper, effort and velocity
  all 0 is what an exporter writes when no limits were entered in CAD. A joint with a real range and
  effort but velocity 0 is the same gap, one field short.
  ``warn``, never ``fail``, and worded as a question: a copy made for a tool that ignores limits (IK only),
  or a passive pendulum left at zeros, can be deliberate. ros2_control reads velocity 0 as a speed limit
  of 0 (joint_limits_urdf.hpp); MoveIt reads it as no speed limit (robot_model.cpp, velocity_bounded_).
* ``com_frame`` - centres of mass written in the root link's frame instead of each link's own frame, which
  is what an exporter does when it takes mass properties in the assembly frame. Each COM is read both
  ways at the zero pose: in the link frame (as URDF and every simulator read it) it lands far outside the
  link; read as a root-frame point it lands inside. ``fail`` when that holds for at least two links and at
  least half of the links that sit 0.2 m or more from the root; the corrected COM per link is in
  ``measured``. No automatic fix: the inertia tensors are then usually in the root frame's orientation
  too, and that needs the CAD.
* ``mesh_folder`` - mesh paths into a folder the repository does not have. ``package://NAME/...`` is judged
  only when a ``package.xml`` named NAME is in the repository; a package from elsewhere is an external
  dependency, not a mistake, and is listed, not judged. A folder named after the file that does exist is
  suggested.

What these rows never judge, because a person chooses it on purpose: effort, damping, friction, stiffness
and armature values of any size; mimic joints; passive joints (effort 0) with a range; joints locked on
purpose (equal limits with an effort or a velocity); continuous joints; welded marker frames.

The site (RoboCAD-web src/checks/cad.ts) gives the same rows, word for word.
"""
from __future__ import annotations

import os
import re
from pathlib import Path, PurePosixPath

from defusedxml import ElementTree as ET

from robocad_check._vendor import model_checks_load as load

CAD_ORDER = ("export_limits", "com_frame", "mesh_folder")
RANGE_TOL = 1e-9
MIN_REACH_M = 0.2   # a link judged by com_frame sits at least this far from the root at the zero pose
MIN_FAR_M = 0.2     # its COM, read in its own frame, lies at least this far outside its extent box
ROOT_RATIO = 0.25   # read as a root-frame point, at most this fraction of that outside
PACKAGE_XML_MAX = 2000
WALK_DIRS_MAX = 20000
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "build", "install", "log"}

NOT_URDF = "This row reads URDF files (and expanded xacro); an MJCF is not checked here."
NOT_PARSED = "The file did not parse, so this row was not checked."

LIMITS_THRESHOLD = {
    "rule": (
        "a revolute or prismatic joint (no <mimic>) whose <limit> states lower = upper = effort = velocity = 0 is "
        "an exporter default; so is velocity 0 on a joint with a real range and effort > 0. warn, never fail: a "
        "joint can be left this way on purpose"
    ),
    "not_judged": "mimic joints, passive joints (effort 0) with a range, joints locked on purpose (equal limits with an effort or velocity), continuous joints, any value above 0",
}
LIMITS_NONE = "No revolute or prismatic joint without <mimic> states a <limit>, so exporter defaults were not checked."
LIMITS_PASS = "All {n} moving joint(s) state their own limits; none is left at an exporter default."
LIMITS_ALL = (
    "None of the {n} moving joint(s) has limits: lower, upper, effort and velocity are all 0 on every one, "
    "which is what a CAD exporter writes when no limits were entered. As written no joint can move (MuJoCo "
    "instead drops equal limits and lets them all swing freely). Enter each joint's range, effort and velocity "
    "in the exporter, or in the <limit> lines, before anyone simulates. If the mechanism is passive on purpose "
    "and swings freely, make the joints continuous."
)
LIMITS_SOME = "{parts} If a joint is left this way on purpose (a copy for a tool that ignores limits), it can stay; otherwise give it the values from the design."
LIMITS_ZERO_PART = "{k} of {n} moving joint(s) still carry the exporter default lower = upper = effort = velocity = 0: {names}."
LIMITS_VEL_PART = (
    "{k} joint(s) state a range and an effort but velocity 0: {names}. Tools read that two ways: ros2_control "
    "takes it as a speed limit of 0, so a controller that enforces joint limits holds the joint still, while "
    "MoveIt takes 0 as no speed limit at all."
)

FRAME_THRESHOLD = {
    "rule": (
        "links at least 0.2 m from the root at the zero pose: the COM, read in the link frame, lies at least 0.2 m "
        "outside the link's extent box (origin, child joint origins, box / cylinder / sphere geometry), and read as "
        "a root-frame point it lies at most a quarter of that outside; fail when at least 2 links and at least "
        "half of the links judged do"
    ),
    "pose": "every joint at 0, base fixed",
}
FRAME_NONE = "No link with a mass sits 0.2 m or more from the root, so the frame of the centres of mass was not checked."
FRAME_PASS = "The {n} link(s) judged state their centre of mass in their own frame."
FRAME_FAIL = (
    "{k} of {n} link(s) state a centre of mass that lies far outside the link in its own frame ({first} is "
    "{out} m outside it) but inside the link when read in the root link's frame: the mass properties were "
    "written in the assembly frame, not per part. URDF and every simulator read them in the link frame, so the "
    "robot's mass sits in the wrong places. Re-export the mass properties per part, or move each COM into its "
    "link frame (the corrected values are in measured); check the inertia tensors too, which are then usually "
    "in the root frame's orientation as well."
)

FOLDER_THRESHOLD = {
    "rule": (
        "every folder a mesh path points into exists; package://NAME/... is judged when a package.xml named NAME "
        "is in the repository, a relative path from the file's folder"
    ),
    "not_judged": "packages from outside the repository, URLs",
}
FOLDER_NONE = "No mesh path points into this repository (none, or only packages from elsewhere), so mesh folders were not checked."
FOLDER_PASS = "Every folder the {n} mesh path(s) point into is in the repository."
FOLDER_FAIL = (
    "{k} folder(s) that mesh paths point into are not in the repository: {first} ({files} file(s)). The exporter "
    "wrote the folder it exported to, and that folder was not committed or has another name here.{hint}"
)
FOLDER_HINT = " A folder named after this file exists: {folder}. If those are this robot's meshes, point the paths there."


def _row(row_id: str, status: str, measured: dict, threshold: dict, explanation: str) -> dict:
    return {"id": row_id, "status": status, "measured": measured, "threshold": threshold, "explanation": explanation}


def _root(text: str):
    try:
        root = ET.fromstring(text)
    except Exception:
        return None, NOT_PARSED
    if root.tag != "robot":
        return None, NOT_URDF if root.tag == "mujoco" else NOT_PARSED
    return root, None


def _names(names: list[str], limit: int = 8) -> str:
    shown = ", ".join(names[:limit])
    return shown + (f" and {len(names) - limit} more" if len(names) > limit else "")


# ---------------------------------------------------------------- export_limits
def export_limits_text(text: str) -> dict:
    empty = {"examined": 0, "all_zero": [], "velocity_zero": [], "not_judged": []}
    root, why = _root(text)
    if root is None:
        return _row("export_limits", "skipped", empty, LIMITS_THRESHOLD, why)
    examined, all_zero, velocity_zero, not_judged = 0, [], [], []
    for joint in root.findall("joint"):
        kind = joint.get("type") or ""
        name = joint.get("name") or ""
        if kind not in ("revolute", "prismatic"):
            continue
        limit = joint.find("limit")
        if joint.find("mimic") is not None:
            not_judged.append({"joint": name, "why": "mimic"})
            continue
        if limit is None:
            continue
        lower, upper = load._num(limit.get("lower")), load._num(limit.get("upper"))
        effort, velocity = load._num(limit.get("effort")), load._num(limit.get("velocity"))
        examined += 1
        if lower == 0.0 and upper == 0.0 and effort == 0.0 and velocity == 0.0:
            all_zero.append(name)
            continue
        has_range = lower is not None and upper is not None and abs(upper - lower) > RANGE_TOL
        if has_range and effort is not None and effort > 0.0 and velocity == 0.0:
            velocity_zero.append(name)
        elif has_range and effort == 0.0:
            not_judged.append({"joint": name, "why": "passive"})
        elif not has_range and lower is not None and upper is not None and ((effort or 0.0) > 0.0 or (velocity or 0.0) > 0.0):
            not_judged.append({"joint": name, "why": "locked"})
    measured = {"examined": examined, "all_zero": all_zero, "velocity_zero": velocity_zero, "not_judged": not_judged}
    if examined == 0:
        return _row("export_limits", "skipped", measured, LIMITS_THRESHOLD, LIMITS_NONE)
    if all_zero and len(all_zero) == examined:
        return _row("export_limits", "warn", measured, LIMITS_THRESHOLD, LIMITS_ALL.format(n=examined))
    if all_zero or velocity_zero:
        parts = []
        if all_zero:
            parts.append(LIMITS_ZERO_PART.format(k=len(all_zero), n=examined, names=_names(all_zero)))
        if velocity_zero:
            parts.append(LIMITS_VEL_PART.format(k=len(velocity_zero), names=_names(velocity_zero)))
        return _row("export_limits", "warn", measured, LIMITS_THRESHOLD, LIMITS_SOME.format(parts=" ".join(parts)))
    return _row("export_limits", "pass", measured, LIMITS_THRESHOLD, LIMITS_PASS.format(n=examined))


# ---------------------------------------------------------------- com_frame
def _box_outside(points, p) -> float:
    low = [min(q[i] for q in points) for i in range(3)]
    high = [max(q[i] for q in points) for i in range(3)]
    excess = [low[i] - p[i] if p[i] < low[i] else p[i] - high[i] if p[i] > high[i] else 0.0 for i in range(3)]
    return load._norm(excess)


def com_frame_text(text: str) -> dict:
    empty = {"judged": 0, "links": []}
    root, why = _root(text)
    if root is None:
        return _row("com_frame", "skipped", empty, FRAME_THRESHOLD, why)
    links: dict[str, dict] = {}
    for link in root.findall("link"):
        name = link.get("name")
        if not name or name in links:
            continue
        entry = {"com": None, "points": [(0.0, 0.0, 0.0)]}
        inertial = link.find("inertial")
        if inertial is not None:
            mass_el = inertial.find("mass")
            mass = load._num(mass_el.get("value")) if mass_el is not None else None
            placed = load._origin(inertial)
            if mass is not None and mass > 0.0 and placed is not None:
                entry["com"] = placed[0]
        for part in [*link.findall("visual"), *link.findall("collision")]:
            radius = load._geometry_radius(part.find("geometry"))
            placed = load._origin(part)
            if radius is None or placed is None or radius < 0.0:
                continue
            entry["points"].append(load._sub(placed[0], (radius, radius, radius)))
            entry["points"].append(load._add(placed[0], (radius, radius, radius)))
        links[name] = entry
    by_parent: dict[str, list] = {}
    has_parent: set[str] = set()
    for joint in root.findall("joint"):
        parent, child = joint.find("parent"), joint.find("child")
        if parent is None or child is None:
            continue
        p_name, c_name = parent.get("link"), child.get("link")
        placed = load._origin(joint)
        if p_name not in links or c_name not in links or placed is None or c_name in has_parent:
            continue
        has_parent.add(c_name)
        by_parent.setdefault(p_name, []).append((c_name, placed[0], placed[1]))
        links[p_name]["points"].append(placed[0])
    identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    pose = {name: ((0.0, 0.0, 0.0), identity) for name in links if name not in has_parent}
    queue = list(pose)
    while queue:
        name = queue.pop(0)
        position, rotation = pose[name]
        for child, xyz, rpy in by_parent.get(name, []):
            if child in pose:
                continue
            pose[child] = (load._add(position, load._apply(rotation, xyz)), load._mul(rotation, load._rpy(rpy)))
            queue.append(child)
    judged, flagged = 0, []
    for name, entry in links.items():
        if entry["com"] is None or name not in pose:
            continue
        position, rotation = pose[name]
        if load._norm(position) < MIN_REACH_M:
            continue
        judged += 1
        transpose = [[rotation[j][i] for j in range(3)] for i in range(3)]
        as_root = load._apply(transpose, load._sub(entry["com"], position))
        outside = _box_outside(entry["points"], entry["com"])
        outside_as_root = _box_outside(entry["points"], as_root)
        if outside >= MIN_FAR_M and outside_as_root <= ROOT_RATIO * outside:
            flagged.append({
                "link": name, "com_m": list(entry["com"]), "outside_m": outside,
                "outside_as_root_frame_m": outside_as_root, "com_in_link_frame_m": list(as_root),
            })
    measured = {"judged": judged, "links": flagged}
    if judged == 0:
        return _row("com_frame", "skipped", measured, FRAME_THRESHOLD, FRAME_NONE)
    if len(flagged) >= 2 and 2 * len(flagged) >= judged:
        first = max(flagged, key=lambda item: item["outside_m"])
        return _row("com_frame", "fail", measured, FRAME_THRESHOLD, FRAME_FAIL.format(
            k=len(flagged), n=judged, first=first["link"], out=load.fixed(first["outside_m"], 2)))
    return _row("com_frame", "pass", {"judged": judged, "links": []}, FRAME_THRESHOLD, FRAME_PASS.format(n=judged))


# ---------------------------------------------------------------- mesh_folder
_PKG_NAME = re.compile(r"<name>\s*([^<\s]+)\s*</name>")


def mesh_folder_files(text: str, file_rel: str, files: set[str], package_names: dict[str, str]) -> dict:
    """The row from the file's text, its repository-relative path, the set of repository-relative file paths
    (forward slashes) and {package name: repository-relative folder of its package.xml}. The site calls the
    same logic with the dropped files."""
    empty = {"examined": 0, "missing": [], "external_packages": []}
    root, why = _root(text)
    if root is None:
        return _row("mesh_folder", "skipped", empty, FOLDER_THRESHOLD, why)
    folders = set()
    for f in files:
        parts = PurePosixPath(f).parts
        for i in range(1, len(parts)):
            folders.add("/".join(parts[:i]))
    base = str(PurePosixPath(file_rel).parent)
    base = "" if base == "." else base
    examined, missing, external = 0, {}, []
    for mesh in root.iter("mesh"):
        name = (mesh.get("filename") or "").strip()
        if not name:
            continue
        if name.startswith("package://"):
            package, _, rest = name[len("package://"):].partition("/")
            if package not in package_names:
                if package not in external:
                    external.append(package)
                continue
            target = str(PurePosixPath(package_names[package] or ".") / rest)
        elif "://" in name or name.startswith("/") or re.match(r"^[A-Za-z]:", name):
            continue
        else:
            target = str(PurePosixPath(base or ".") / name)
        parts, escaped = [], False
        for piece in PurePosixPath(target).parts:
            if piece == "..":
                if not parts:
                    escaped = True
                    break
                parts.pop()
            elif piece != ".":
                parts.append(piece)
        if escaped:
            continue  # outside the folder checked: not judged
        examined += 1
        for depth in range(1, len(parts)):
            prefix = "/".join(parts[:depth])
            if prefix not in folders:
                missing.setdefault(prefix, []).append(name)
                break
    stem = PurePosixPath(file_rel).stem
    out = []
    for folder, refs in missing.items():
        parent = str(PurePosixPath(folder).parent)
        guess = stem if parent in (".", "") else f"{parent}/{stem}"
        hint = guess if guess in folders else None
        out.append({"folder": folder, "files": len(refs), "first": refs[0], "named_after_file": hint})
    measured = {"examined": examined, "missing": out, "external_packages": external}
    if examined == 0:
        return _row("mesh_folder", "skipped", measured, FOLDER_THRESHOLD, FOLDER_NONE)
    if out:
        hint = next((item["named_after_file"] for item in out if item["named_after_file"]), None)
        return _row("mesh_folder", "fail", measured, FOLDER_THRESHOLD, FOLDER_FAIL.format(
            k=len(out), first=out[0]["folder"], files=out[0]["files"], hint=FOLDER_HINT.format(folder=hint) if hint else ""))
    return _row("mesh_folder", "pass", measured, FOLDER_THRESHOLD, FOLDER_PASS.format(n=examined))


# ---------------------------------------------------------------- files on disk
def _read(path: str | Path) -> str | None:
    try:
        return Path(path).read_bytes().decode("utf-8-sig", errors="replace")
    except Exception:
        return None


def repo_root(path: str | Path, root: str | Path | None = None) -> Path:
    """``root`` when given (the CLI's --root), else the file's own folder."""
    return Path(root).resolve() if root is not None else Path(path).resolve().parent


def repo_index(root: Path) -> tuple[set[str], dict[str, str]]:
    """Repository-relative file paths (forward slashes) and {package name: folder of its package.xml}. Bounded:
    at most WALK_DIRS_MAX folders and PACKAGE_XML_MAX package.xml files are read."""
    files: set[str] = set()
    found: list[str] = []
    seen_dirs = 0
    for current, dirs, names in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        seen_dirs += 1
        if seen_dirs > WALK_DIRS_MAX:
            break
        rel_dir = Path(current).relative_to(root).as_posix()
        rel_dir = "" if rel_dir == "." else rel_dir
        for name in names:
            rel = f"{rel_dir}/{name}" if rel_dir else name
            files.add(rel)
            if name == "package.xml":
                found.append(rel)
    packages: dict[str, str] = {}
    # The shallowest package.xml wins, then the first by path: the site picks the same way.
    for rel in sorted(found, key=lambda item: (item.count("/"), item))[:PACKAGE_XML_MAX]:
        match = _PKG_NAME.search(_read(root / rel) or "")
        if match:
            packages.setdefault(match.group(1), rel.rsplit("/", 1)[0] if "/" in rel else "")
    return files, packages


def check_export_limits(path: str | Path, text: str | None = None) -> dict:
    text = _read(path) if text is None else text
    return export_limits_text(text) if text is not None else _row("export_limits", "skipped", {"examined": 0, "all_zero": [], "velocity_zero": [], "not_judged": []}, LIMITS_THRESHOLD, NOT_PARSED)


def check_com_frame(path: str | Path, text: str | None = None) -> dict:
    text = _read(path) if text is None else text
    return com_frame_text(text) if text is not None else _row("com_frame", "skipped", {"judged": 0, "links": []}, FRAME_THRESHOLD, NOT_PARSED)


def check_mesh_folder(path: str | Path, root: str | Path | None = None, text: str | None = None) -> dict:
    text = _read(path) if text is None else text
    if text is None:
        return _row("mesh_folder", "skipped", {"examined": 0, "missing": [], "external_packages": []}, FOLDER_THRESHOLD, NOT_PARSED)
    top = repo_root(path, root)
    files, packages = repo_index(top)
    try:
        rel = Path(path).resolve().relative_to(top).as_posix()
    except ValueError:
        rel = Path(path).name
    return mesh_folder_files(text, rel, files, packages)


def cad_rows(path: str | Path, root: str | Path | None = None, text: str | None = None) -> list[dict]:
    """The three CAD export rows for ``path``, in CAD_ORDER. ``text``: the model as checked (an expanded
    xacro gives its URDF here, so ``${...}`` values are read as numbers); None reads the file."""
    return [check_export_limits(path, text), check_com_frame(path, text), check_mesh_folder(path, root, text)]
