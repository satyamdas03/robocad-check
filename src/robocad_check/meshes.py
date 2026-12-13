"""Find the mesh files a URDF names, and measure their boxes the way the website does.

Candidate order for a reference, per search root (the same order as the website and
``model_checks_extra.mesh_bounds``):

* ``package://pkg/rest`` -> ``root/rest``, ``root/pkg/rest``, ``root/../pkg/rest``, then ``rest``
  with its leading folders dropped one at a time (longest remaining suffix first)
* anything else         -> beside the URDF, then ``root/name``

Search roots, in order: each ``--mesh-root`` given, the ROS package that owns the URDF (the nearest
folder above it holding a ``package.xml`` whose ``<name>`` is ``pkg``, or a folder named ``pkg``),
then the repository root.

One difference from the website: the website treats every uploaded file name as available, because
an upload is one robot. A repository holds many, and a ``base.stl`` somewhere else must not hide a
missing one, so here a mesh counts as present only when its own path resolves to a file.

Containment: the model file comes from a pull request, so a mesh path is read only when it stays
inside the repository root or a ``--mesh-root``. ``file://``, absolute paths, network shares
(two leading slashes, either way round), drive letters and any ``:`` are refused from the text alone, before the file system is
touched (a UNC path would make Windows reach out to a server). A path that climbs out with ``..``
is refused, and every candidate is checked again after ``resolve()`` so a symlink cannot lead
out. Plain relative paths may climb above the URDF's own folder (``../meshes/x.stl`` is the usual
ROS layout) as long as they stay inside the repository; a ``package://`` path may not climb above
its package.

Expanded xacro: ``$(find pkg)`` writes ``/<package folder>`` relative to the folder the xacro was
expanded in (``drop_root``), as the website does. With ``drop_root`` given, a reference of that
form (``/rest`` or ``file:///rest``) is read from ``drop_root/rest`` only: it may not climb, and the
same containment applies. Without ``drop_root`` such a reference is refused as before. A package at
the drop root makes ``$(find pkg)`` write ``/`` (the website's expansion does the same), so its
meshes read ``//rest``; when the expansion says it placed such a package (``find_packages`` with a
folder of ``""``), a leading ``//`` is read as ``drop_root/rest`` too. It is still joined below the
drop root and screened, so no share is ever reached; without such a package ``//`` stays refused.

Unexpanded ``$(find pkg)/rest`` (a URDF that names it as written) is read as ``package://pkg/rest``:
the same screen, the same places to look. When the file is not found and no folder at or above the
model is package ``pkg``, the package could not be placed: ``unresolved_packages`` names it, and the
CLI reports it as info rather than as a missing mesh.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from defusedxml import ElementTree as ET

BOUNDS_SUFFIXES = (".stl", ".obj")  # the website measures these two; others count as present only


@dataclass
class MeshInfo:
    references: list[str] = field(default_factory=list)  # every visual mesh string, in file order
    resolved: dict[str, Path] = field(default_factory=dict)  # reference -> file found
    tier1_diagonals: dict[str, float] = field(default_factory=dict)
    tier1_boxes: dict[str, tuple] = field(default_factory=dict)
    extra_diagonals: dict[str, float] = field(default_factory=dict)
    extra_boxes: dict[str, tuple] = field(default_factory=dict)
    rejected: dict[str, str] = field(default_factory=dict)  # reference -> why it was not read
    # com_outside only: the box around all of a link's visual meshes, each scaled and placed by its
    # <origin> (the link frame the CoM is stated in), for a link whose every <visual> is a measured
    # mesh; plus for each link with no visual box its collision meshes' box (scaled and placed by the
    # collision <origin>). Sizing never reads this; see _collision_box. Until 10 Dec 2026 this held the
    # first visual's raw file box, which put the box in the wrong place on every CAD-exported URDF
    # whose visuals carry an origin (SO-101: com_outside on 5 links whose CoMs are inside their parts).
    com_boxes: dict[str, tuple] = field(default_factory=dict)
    # The frame-shift fixer's gate: tier1_boxes plus the same collision fallback (what com_boxes held
    # before 10 Dec 2026). Kept as it was; the gate is not part of the com_outside fix.
    frame_boxes: dict[str, tuple] = field(default_factory=dict)
    # com_outside second reading (0.1.14): for a link judged by its visual box, the box around its
    # collision meshes, and each link's stated COM. A COM inside the collision box is not flagged when
    # only the visual sits elsewhere (Waveshare RoArm web_app URDF: visuals turned -90 deg about X for a
    # web viewer, collision and inertial in the link frame, 14 Dec 2026).
    com_collision_boxes: dict[str, tuple] = field(default_factory=dict)
    coms: dict[str, tuple] = field(default_factory=dict)
    # Unexpanded $(find pkg) references (as written) whose file was not found and whose package could
    # not be placed: reference -> package name. Never in ``resolved`` or ``rejected``.
    unresolved_packages: dict[str, str] = field(default_factory=dict)


_FIND = re.compile(r"^\$\(find[ \t]+([^)\s]*)[ \t]*\)(.*)$", re.S)


def find_package(reference: str) -> str | None:
    """The package an unexpanded ``$(find pkg)/rest`` names, or None for any other reference."""
    match = _FIND.match(reference)
    return match.group(1) if match else None


def as_package_url(reference: str) -> str:
    """``$(find pkg)/rest`` -> ``package://pkg/rest``; any other reference unchanged. The package name
    is kept as written, so the package:// screen judges it."""
    match = _FIND.match(reference)
    if not match:
        return reference
    return f"package://{match.group(1)}/{match.group(2).lstrip('/')}"


def _root_find(find_packages: dict[str, str] | None) -> bool:
    """True when the expansion placed a $(find) package at the drop root (it then writes ``//rest``)."""
    return bool(find_packages) and any(folder in ("", ".") for folder in find_packages.values())


def _package_name(folder: Path) -> str | None:
    manifest = folder / "package.xml"
    if not manifest.is_file():
        return None
    try:
        name = ET.parse(str(manifest)).getroot().find("name")
    except Exception:
        return None
    return (name.text or "").strip() if name is not None else None


def package_dir(model: Path, package: str, stop: Path) -> Path | None:
    """The nearest folder at or above the model that is ROS package ``package``."""
    stop = stop.resolve()
    for folder in [model.parent, *model.parent.parents]:
        if _package_name(folder) == package or folder.name == package:
            return folder
        if folder.resolve() == stop:
            break
    return None


def _lexical_parts(text: str) -> list[str] | None:
    """Path parts of a relative reference, or None for anything that is not one: empty, absolute,
    a network share, a drive or stream (any ``:``). ``..`` is kept for the caller."""
    text = text.replace("\\", "/")
    if not text or text.startswith("/"):
        return None
    parts = [part for part in text.split("/") if part not in ("", ".")]
    if not parts or any(":" in part for part in parts):
        return None
    return parts


def _climbs(parts: list[str]) -> bool:
    depth = 0
    for part in parts:
        depth += -1 if part == ".." else 1
        if depth < 0:
            return True
    return False


def _inside(path: Path, bases: list[Path]) -> bool:
    """True when ``path`` lies in one of ``bases``, by text first (no file-system access), then
    after ``resolve()`` so a symlink cannot lead out."""
    text = os.path.normpath(os.path.abspath(str(path)))
    if not any(text == base or text.startswith(base.rstrip(os.sep) + os.sep) for base in (os.path.normpath(os.path.abspath(str(b))) for b in bases)):
        return False
    try:
        real = path.resolve()
        return any(real == b.resolve() or real.is_relative_to(b.resolve()) for b in bases)
    except (OSError, RuntimeError):
        return False


def _drop_parts(reference: str, root_find: bool = False) -> list[str] | None:
    """Parts of a ``/rest`` or ``file:///rest`` reference below the drop root, or None when it is not
    one (a share, a drive, an empty path). With ``root_find`` (a $(find) package at the drop root),
    ``//rest`` is ``/`` + ``/rest`` and reads the same; three or more slashes stay refused."""
    text = reference[len("file://"):] if reference.startswith("file://") else reference
    text = text.replace("\\", "/")
    if root_find and text.startswith("//") and not text.startswith("///"):
        text = text[1:]
    if not text.startswith("/") or text.startswith("//"):
        return None
    return _lexical_parts(text[1:])


def _is_drop_reference(reference: str) -> bool:
    return reference.startswith("file://") or reference.replace("\\", "/").startswith("/")


def unsafe_reason(reference: str, model: Path, roots: list[Path], repo_root: Path, drop_root: Path | None = None,
                  find_packages: dict[str, str] | None = None) -> str | None:
    """Why a mesh reference must not be read, or None when it may be looked up."""
    reference = as_package_url(reference)
    if drop_root is not None and _is_drop_reference(reference):
        parts = _drop_parts(reference, _root_find(find_packages))
        if parts is None:
            return "path is absolute, a share or a drive"
        if _climbs(parts):
            return "path climbs above the folder the xacro was expanded in"
        if not candidates(reference, model, roots, repo_root, drop_root, find_packages):
            return "path leads outside the repository"
        return None
    if reference.startswith("file://"):
        return "file:// paths are not read"
    if reference.startswith("package://"):
        package, _, rest = reference[len("package://"):].partition("/")
        if not package or ":" in package or "\\" in package or package in (".", ".."):
            return "package name is not a plain name"
        parts = _lexical_parts(rest)
        if parts is None:
            return "path is absolute, a share or a drive"
        if _climbs(parts):
            return "path climbs above its package"
        return None
    parts = _lexical_parts(reference)
    if parts is None:
        return "path is absolute, a share or a drive"
    if not candidates(reference, model, roots, repo_root):
        return "path leads outside the repository"
    return None


def candidates(reference: str, model: Path, roots: list[Path], repo_root: Path, drop_root: Path | None = None,
               find_packages: dict[str, str] | None = None) -> list[Path]:
    """Places to look, in order, keeping only those inside the repository or a mesh root."""
    reference = as_package_url(reference)
    out: list[Path] = []
    bases = [repo_root, *roots]
    if drop_root is not None and _is_drop_reference(reference):
        parts = _drop_parts(reference, _root_find(find_packages))
        if parts is not None and not _climbs(parts):
            out.append(drop_root.joinpath(*parts))
    elif reference.startswith("file://"):
        return []
    elif reference.startswith("package://"):
        package, _, rest = reference[len("package://"):].partition("/")
        parts = _lexical_parts(rest)
        if parts is None or _climbs(parts) or not package or ":" in package or "\\" in package or package in (".", ".."):
            return []
        owner = package_dir(model, package, repo_root)
        search = [*roots, *([owner.parent] if owner is not None else []), repo_root]
        if owner is not None:
            out.append(owner.joinpath(*parts))
        for root in search:
            out += [root.joinpath(*parts), root.joinpath(package, *parts), root.parent.joinpath(package, *parts)]
        # A repository kept as a folder inside its package (agx_arm_urdf/piper/meshes/x.stl under a
        # root that holds piper/meshes/x.stl) is found by dropping the reference's leading folders one
        # at a time, longest remaining suffix first, so the most specific match wins. Only suffixes of
        # this reference are tried, so a sibling robot (piper_x) never supplies piper's file.
        for drop in range(1, len(parts)):
            out += [root.joinpath(*parts[drop:]) for root in search]
    else:
        parts = _lexical_parts(reference)
        if parts is None:
            return []
        out.append(model.parent.joinpath(*parts))
        for root in [*roots, repo_root]:
            out.append(root.joinpath(*parts))
    seen, unique = set(), []
    for path in out:
        key = os.path.normpath(str(path))
        if key not in seen and _inside(path, bases):
            seen.add(key)
            unique.append(Path(key))
    return unique


def resolve(reference: str, model: Path, roots: list[Path], repo_root: Path, drop_root: Path | None = None,
            find_packages: dict[str, str] | None = None) -> Path | None:
    if unsafe_reason(reference, model, roots, repo_root, drop_root, find_packages) is not None:
        return None
    return next((c for c in candidates(reference, model, roots, repo_root, drop_root, find_packages) if c.is_file()), None)


def package_unplaced(reference: str, model: Path, repo_root: Path) -> str | None:
    """The package an unexpanded ``$(find pkg)`` reference names when no folder at or above the model
    is that package (by package.xml name or folder name), else None. Asked only once the file was not
    found, so a package found under the root by another route never lands here."""
    package = find_package(reference)
    if package is None:
        return None
    return package if package_dir(model, package, repo_root) is None else None


def _raw_box(path: Path):
    """(low, high) of a mesh file in its own frame, or None if it cannot be read."""
    if path.suffix.lower() not in BOUNDS_SUFFIXES:
        return None
    try:
        import numpy as np
        import trimesh

        mesh = trimesh.load(str(path), force="mesh")
        bounds = np.asarray(mesh.bounds, dtype=float)
    except Exception:
        return None
    if bounds.shape != (2, 3) or not np.all(np.isfinite(bounds)):
        return None
    return tuple(float(v) for v in bounds[0]), tuple(float(v) for v in bounds[1])


def measure(model: Path, extra_module, roots: list[Path], repo_root: Path, *, text: str | None = None,
            drop_root: Path | None = None, find_packages: dict[str, str] | None = None) -> MeshInfo:
    """Resolve every visual mesh of a URDF and build the two bounds shapes the checks take.

    Tier-1 (as the website): the first ``<visual>`` of a link, if it is a mesh, raw file box with no
    scale or placement (diagonals for the frozen sizing rows; ``frame_boxes`` for the fixer gate).
    Extra rows: the box around all visual meshes, scaled and placed, exactly as
    ``model_checks_extra.mesh_bounds`` builds it. com_outside: that placed box, only for a link whose
    every visual is a measured mesh (``com_boxes``).

    ``text`` is the URDF to read instead of the file (an expanded xacro; paths still resolve from
    ``model``'s folder) and ``drop_root`` the folder it was expanded in; ``find_packages`` is the
    expansion's package -> drop folder map (``Expanded.packages``).
    """
    info = MeshInfo()
    try:
        tree = ET.fromstring(text) if text is not None else ET.parse(str(model)).getroot()
    except Exception:
        return info
    cache: dict[Path, tuple | None] = {}

    def box_of(path: Path):
        if path not in cache:
            cache[path] = _raw_box(path)
        return cache[path]

    com_fallback: dict[str, tuple] = {}
    com_placed: dict[str, tuple] = {}
    for link in tree.findall("link"):
        name = link.get("name") or ""
        placed = None
        origin = link.find("inertial/origin")
        try:
            com = tuple(float(v) for v in (origin.get("xyz") if origin is not None and origin.get("xyz") else "0 0 0").split())
            if len(com) == 3:
                info.coms[name] = com
        except ValueError:
            pass
        visuals = link.findall("visual")
        measured_visuals = 0  # visuals that are a mesh whose box was read
        for index, visual in enumerate(visuals):
            mesh_el = visual.find("geometry/mesh")
            if mesh_el is None or not mesh_el.get("filename"):
                continue
            reference = mesh_el.get("filename")
            info.references.append(reference)
            why = unsafe_reason(reference, model, roots, repo_root, drop_root, find_packages)
            if why is not None:
                info.rejected[reference] = why
                continue
            found = resolve(reference, model, roots, repo_root, drop_root, find_packages)
            if found is None:
                package = package_unplaced(reference, model, repo_root)
                if package is not None:
                    info.unresolved_packages[reference] = package
                continue
            info.resolved[reference] = found
            raw = box_of(found)
            if raw is None:
                continue
            low, high = raw
            if index == 0:
                diagonal = sum((high[i] - low[i]) ** 2 for i in range(3)) ** 0.5
                info.tier1_diagonals[name] = diagonal
                info.tier1_boxes[name] = (low, high, diagonal)
            scale = extra_module._scale(mesh_el.get("scale"))
            a = [low[i] * scale[i] for i in range(3)]
            b = [high[i] * scale[i] for i in range(3)]
            local_low = tuple(min(a[i], b[i]) for i in range(3))
            local_high = tuple(max(a[i], b[i]) for i in range(3))
            xyz, rpy = extra_module._origin(visual)
            placed = extra_module._union(placed, extra_module.place_box(local_low, local_high, xyz, rpy))
            measured_visuals += 1
        if placed is not None:
            diagonal = extra_module._diagonal(placed)
            info.extra_diagonals[name] = diagonal
            info.extra_boxes[name] = (placed[0], placed[1], diagonal)
            if measured_visuals == len(visuals):
                com_placed[name] = (placed[0], placed[1], diagonal)
                collision_box = _collision_box(link, model, roots, repo_root, drop_root, box_of, extra_module, find_packages)
                if collision_box is not None:
                    info.com_collision_boxes[name] = collision_box
        else:
            fallback = _collision_box(link, model, roots, repo_root, drop_root, box_of, extra_module, find_packages)
            if fallback is not None:
                com_fallback[name] = fallback
    info.com_boxes = {**com_placed, **com_fallback}
    info.frame_boxes = {**info.tier1_boxes, **com_fallback}
    return info


def _collision_box(link, model, roots, repo_root, drop_root, box_of, extra_module, find_packages=None):
    """The box around a link's collision meshes, scaled and placed as its visual meshes are, or None.

    Used for com_outside alone, and only where the link's visual meshes gave no box (Collada .dae
    visuals, which MuJoCo does not read). Collada is not parsed here: it has no unit, node matrices
    or up_axis handled, so a half-read file would give wrong bounds. A collision mesh that is not
    STL or OBJ, or that cannot be read, gives nothing. Collision references are not added to
    ``references``/``resolved``, so mesh_missing and the unsafe-path row do not change.
    """
    placed = None
    for collision in link.findall("collision"):
        mesh_el = collision.find("geometry/mesh")
        if mesh_el is None or not mesh_el.get("filename"):
            continue
        reference = mesh_el.get("filename")
        if unsafe_reason(reference, model, roots, repo_root, drop_root, find_packages) is not None:
            continue
        found = resolve(reference, model, roots, repo_root, drop_root, find_packages)
        raw = box_of(found) if found is not None else None
        if raw is None:
            continue
        low, high = raw
        scale = extra_module._scale(mesh_el.get("scale"))
        a = [low[i] * scale[i] for i in range(3)]
        b = [high[i] * scale[i] for i in range(3)]
        local_low = tuple(min(a[i], b[i]) for i in range(3))
        local_high = tuple(max(a[i], b[i]) for i in range(3))
        xyz, rpy = extra_module._origin(collision)
        placed = extra_module._union(placed, extra_module.place_box(local_low, local_high, xyz, rpy))
    if placed is None:
        return None
    return (placed[0], placed[1], extra_module._diagonal(placed))


COLLISION_NOTE = ("Not flagged, the COM lies inside the link's collision box (within the same 10% tolerance); "
                  "only its visual is placed elsewhere: {names}.")


def com_collision_row(rows: list[dict], info: MeshInfo) -> list[dict]:
    """Drop from a ``com_outside`` warn every link whose COM lies inside its collision box, using the
    frozen rule's tolerance (10% of that box's diagonal). Only ever removes a flag."""
    out = []
    for row in rows:
        if row.get("id") != "com_outside" or row.get("status") != "warn":
            out.append(row)
            continue
        keep, cleared = [], []
        for item in row["measured"].get("outside", []):
            box, com = info.com_collision_boxes.get(item["link"]), info.coms.get(item["link"])
            if box is not None and com is not None:
                low, high, diagonal = box
                excess = max(low[i] - com[i] if com[i] < low[i] else com[i] - high[i] if com[i] > high[i] else 0.0 for i in range(3))
                if excess <= 0.10 * diagonal:
                    cleared.append(item["link"])
                    continue
            keep.append(item)
        if not cleared:
            out.append(row)
            continue
        measured = {**row["measured"], "outside": keep, "inside_collision": cleared}
        explanation = ("COM outside the link mesh box" if keep else "Every COM lies inside its link's mesh box or collision box.")
        out.append({**row, "status": "warn" if keep else "pass", "measured": measured,
                    "explanation": f"{explanation} {COLLISION_NOTE.format(names=', '.join(cleared))}"})
    return out
