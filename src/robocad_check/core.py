"""Pick the model files, run the checks on each, collect rows with their lines.

Formats:

* ``.urdf``            -> checked. A file with no ``<link>`` (a xacro fragment) is skipped, not failed.
* ``.xml`` / ``.mjcf`` -> checked as MJCF when the root element is ``<mujoco>``; any other ``.xml``
  (ROS ``package.xml``, launch files) is ignored. MJCF needs the ``mujoco`` package.
* ``.xacro``           -> expanded in Python exactly as the website expands it (``xacro_expand``; no ROS),
                         with the root as the folder ``$(find pkg)`` searches, then checked as the URDF
                         it gives. A xacro another xacro file includes is skipped (not checked on its own),
                         so is one that expands to no ``<link>`` (macros only) and a MoveIt
                         ``.srdf.xacro``. One the expander refuses is an error
                         with the website's reason.
* ``.usd`` family      -> checked with the RoboCAD USD checks when usd-core is installed (``[usd]`` extra); skipped otherwise.

Readers for more formats plug in through the ``robocad_check.readers`` entry-point group: the entry
name is the suffix (``.usd``), the object is ``reader(path: Path, context: dict) -> dict`` returning
``{"format": str, "rows": [check rows]}``. A plugin reader replaces the built-in one for its suffix.
"""
from __future__ import annotations

import fnmatch
import hashlib
import io
import json
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from defusedxml import ElementTree as ET
from defusedxml.ElementTree import ParseError

from robocad_check import com_on_joint, dynamics, engine, hold_limit, locate, meshes, numberscan, pose_hold, solids, xmlstrict

DEFAULT_PATTERNS = ("**/*.urdf", "**/*.xml", "**/*.mjcf", "**/*.xacro", "**/*.usd", "**/*.usda", "**/*.usdc", "**/*.usdz")
SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", ".tox", ".mypy_cache", ".pytest_cache"}
MODEL_SUFFIXES = {".urdf", ".xml", ".mjcf", ".xacro", ".usd", ".usda", ".usdc", ".usdz"}
USD_SUFFIXES = {".usd", ".usda", ".usdc", ".usdz"}
VERDICTS = ("fail", "warn")


@dataclass
class FileReport:
    path: str  # relative to the root, forward slashes
    format: str
    status: str  # checked | skipped | error
    note: str = ""
    rows: list[dict] = field(default_factory=list)
    training_path: str = ""  # set with --entry: trainpath's tag for this file
    model_text: str = field(default="", repr=False, compare=False)  # an expanded xacro's URDF, for --cad; not reported

    def count(self, status: str) -> int:
        return sum(1 for row in self.rows if row.get("status") == status)


# ------------------------------------------------------------------------------------------------
# Selection

def rel(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return Path(path).as_posix()


def _skipped_dir(path: Path, root: Path) -> bool:
    try:
        parts = path.resolve().relative_to(root.resolve()).parts
    except ValueError:
        parts = path.parts
    return any(part in SKIP_DIRS for part in parts[:-1])


def _is_file(path: Path) -> bool:
    """``Path.is_file``, False for a path the system cannot reach (a network share that is not there raises
    WinError 64 before Python 3.12)."""
    try:
        return path.is_file()
    except OSError:
        return False


def _is_dir(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:
        return False


def _glob(pattern: str, root: Path) -> list[Path]:
    """``root.glob(pattern)``; an absolute pattern (which pathlib refuses) is made relative to the root,
    and one outside the root matches nothing, as the rest of the run only reads files under it."""
    if not Path(pattern).is_absolute():
        return list(root.glob(pattern))
    try:
        relative = Path(pattern).relative_to(root.resolve())
    except ValueError:
        try:
            relative = Path(pattern).relative_to(root)
        except ValueError:
            return []
    return list(root.glob(relative.as_posix())) if str(relative) not in ("", ".") else []


def _walk(folder: Path) -> list[Path]:
    """Files under ``folder`` that match DEFAULT_PATTERNS, without descending into SKIP_DIRS (a
    node_modules or .venv can hold more files than the rest of the repository). Names match as
    ``Path.glob`` matches them: case-insensitive on Windows, case-sensitive elsewhere."""
    suffixes = [pattern.rsplit("/", 1)[-1] for pattern in DEFAULT_PATTERNS]
    out: list[Path] = []
    stack = [folder]
    while stack:
        current = stack.pop()
        try:
            entries = list(os.scandir(current))
        except OSError:
            continue
        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks=False):
                    if entry.name not in SKIP_DIRS:
                        stack.append(Path(entry.path))
                elif entry.is_file() and any(fnmatch.fnmatch(entry.name, s) for s in suffixes):
                    out.append(Path(entry.path))
            except OSError:
                continue
    return out


def collect(inputs: list[str], root: Path, excludes: list[str]) -> list[Path]:
    """Files named directly, folders searched with the default patterns, globs relative to root."""
    found: list[Path] = []
    for item in inputs or ["."]:
        candidate = Path(item) if Path(item).is_absolute() else root / item
        if _is_file(candidate):
            found.append(candidate)
        elif _is_dir(candidate):
            found += [p for p in _walk(candidate) if not _skipped_dir(p, root)]
        else:
            found += [p for p in _glob(item, root) if _is_file(p) and not _skipped_dir(p, root)]
    out, seen = [], set()
    for path in sorted(found, key=lambda p: rel(p, root)):
        key = rel(path, root)
        if key in seen or any(fnmatch.fnmatch(key, pattern) for pattern in excludes):
            continue
        seen.add(key)
        out.append(path)
    return out


def changed_since(base: str, root: Path) -> set[str] | None:
    """Repo-relative paths changed between ``base`` and the working tree, plus untracked files, or None
    when git cannot say. The working tree is what is checked, so an uncommitted edit or a new file that
    has not been added counts as changed. In CI the working tree is the checkout, so it equals HEAD there.
    Deleted files stay in the list and renames show both paths, so a model whose mesh was deleted or
    moved away is still selected.
    """
    try:
        top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
        # Diff against the working tree (no second commit): tracked files, staged or not.
        tracked = subprocess.run(
            ["git", "diff", "--name-only", "--no-renames", base, "--"],
            cwd=root, capture_output=True, text=True, check=True,
        ).stdout
        # Untracked files that are not ignored. --full-name keeps them relative to the top, like diff.
        untracked = subprocess.run(
            ["git", "ls-files", "--others", "--exclude-standard", "--full-name"],
            cwd=root, capture_output=True, text=True, check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    top_path = Path(top)
    names = (tracked + untracked).splitlines()
    return {rel(top_path / line.strip(), root) for line in names if line.strip()}


def root_tag(path: Path) -> str | None:
    try:
        for _event, element in ET.iterparse(str(path), events=("start",)):
            return element.tag
    except Exception:
        pass
    if (codec := unread_encoding(path)) is not None:
        # GB2312, Shift_JIS...: expat cannot decode it, MuJoCo ignores the declaration and loads the file.
        try:
            text = path.read_bytes().decode(codec, errors="replace")
        except LookupError:  # a name nobody knows
            text = path.read_bytes().decode("latin-1")
        text = re.sub(r"<!--.*?-->|<[?!][^>]*>", "", text, flags=re.S)
        found = re.search(r"<([A-Za-z_:][-\w:.]*)", text)
        return found.group(1) if found else None
    # A comment nested in a comment above the root stops a strict read before it; MuJoCo reads past it.
    fixed = xmlstrict._lenient_file(path)
    if fixed is None:
        return None
    try:
        for _event, element in ET.iterparse(io.BytesIO(fixed[0]), events=("start",)):
            return element.tag
    except Exception:
        return None
    return None


def unread_encoding(path: Path) -> str | None:
    """The encoding the XML declaration names when Python's XML reader has no decoder for it (it knows
    UTF-8, UTF-16 and the one-byte encodings), or None."""
    with path.open("rb") as handle:
        named = re.match(rb"\s*<\?xml[^>]*?encoding\s*=\s*[\"']([-\w.:]+)[\"']", handle.read(256))
    if named is None:
        return None
    name = named.group(1).decode("ascii", errors="replace")
    try:
        ET.fromstring(f'<?xml version="1.0" encoding="{name}"?><r/>'.encode("ascii"))
    except (ValueError, LookupError):  # "multi-byte encodings are not supported", "unknown encoding"
        return name
    except Exception:
        return None
    return None


def is_model(path: Path) -> bool:
    """A file this tool reports on: model suffixes, but ``.xml`` only with a ``<mujoco>`` root."""
    suffix = path.suffix.lower()
    if suffix not in MODEL_SUFFIXES:
        return False
    return suffix != ".xml" or root_tag(path) == "mujoco"


def mesh_paths(path: Path, root: Path, mesh_roots: list[Path]) -> set[str]:
    """Every root-relative path a URDF's meshes resolve to or could resolve to, for change selection.

    Candidates that do not exist count too: a mesh deleted in this change no longer resolves, and
    the model that names it is exactly the one that must be checked."""
    if path.suffix.lower() != ".urdf":
        return set()
    try:
        with xmlstrict.lenient_reading():  # a nested comment: read as the checks read it
            tree = ET.parse(str(path)).getroot()
    except Exception:
        return set()
    out: set[str] = set()
    for mesh in tree.iter("mesh"):
        reference = mesh.get("filename")
        if reference:
            out |= {rel(candidate, root) for candidate in meshes.candidates(reference, path, mesh_roots, root)}
    return out


# ------------------------------------------------------------------------------------------------
# Running

def _plugins(group: str) -> dict:
    try:
        from importlib.metadata import entry_points

        return {ep.name: ep for ep in entry_points(group=group)}
    except Exception:
        return {}


def _scrub(rows: list[dict], root: Path) -> list[dict]:
    """No absolute local paths in any output: replace the root with nothing."""
    text = json.dumps(rows, default=lambda o: list(o) if isinstance(o, tuple) else str(o))
    for variant in {str(root.resolve()), root.resolve().as_posix()}:
        for form in (variant + "\\", variant + "/", variant):
            text = text.replace(json.dumps(form)[1:-1], "")
    return json.loads(text)


def _attach_lines(rows: list[dict], text: str, fmt: str) -> list[dict]:
    index = locate.LineIndex(text, fmt)
    for row in rows:
        if row.get("status") not in VERDICTS:
            continue
        found = locate.targets(row)
        row["locations"] = [
            {"kind": t.kind, "name": t.name, "line": index.find(t)} for t in found
        ] or [{"kind": "file", "name": "", "line": 1}]
    return rows


def check_file(path: Path, root: Path, mesh_roots: list[Path], *, compare: Path | None = None,
               limits_configs: list[Path] | None = None, cad: bool = False) -> FileReport | None:
    """One file's report, or None for a file that is not a robot model (ignored, not counted).
    ``compare``: the same robot in the other format (the CLI's --compare), for the pair rows.
    ``limits_configs``: training configs (the CLI's --limits-config) for the ``config_limits`` row."""
    report = _check_file(path, root, mesh_roots, compare=compare)
    refused = report is not None and any(row.get("id") == "mesh_path_unsafe" for row in report.rows)
    if report is not None and limits_configs and report.status == "checked" and report.format in ("urdf", "mjcf") and not refused:
        report.rows.append(_limits_row(path, root, limits_configs, report.format))
    if report is not None and cad and report.status == "checked" and report.format in ("urdf", "xacro") and not refused:
        report.rows.extend(_cad_rows(path, root, report))
    if report is not None and report.status == "checked":
        from robocad_check import cost

        cost.attach(report.rows, report.format)
    return report


def _cad_rows(path: Path, root: Path, report: FileReport) -> list[dict]:
    """--cad (0.1.25): export_limits, com_frame and mesh_folder. An expanded xacro is read as its URDF."""
    rows = engine.cad().cad_rows(path, root, report.model_text or None)
    with xmlstrict.lenient_reading():
        source = path.read_text(encoding="utf-8", errors="replace")
    if any(row.get("id") == "parse" and row.get("status") == "fail" for row in report.rows):
        rows = [_not_run(row) for row in rows]
    return _attach_lines(_scrub(rows, root), source, "urdf")


def pair_compared(rows) -> bool:
    """True when a URDF / MJCF pair compare held at least one link or joint value of one file against the other."""
    for row in rows:
        measured = row.get("measured") or {}
        if row.get("status") != "skipped" and (
                (row.get("id") == "urdf_vs_mjcf" and (measured.get("compared_links") or measured.get("differences")))
                or (row.get("id") == "urdf_vs_mjcf_joints" and measured.get("compared"))):
            return True
    return False


def _limits_row(path: Path, root: Path, configs: list[Path], fmt: str) -> dict:
    from robocad_check import limits

    try:
        result = limits.check(path, configs, names=[rel(path, root), *(rel(c, root) for c in configs)], root=root, ranges=False)
        row = limits.row(result)
    except Exception as exc:  # an unreadable config is said in the row, not raised
        row = {"id": "config_limits", "status": "info", "measured": {"configs": [rel(c, root) for c in configs]},
               "threshold": {"rule": "the configs can be read"}, "explanation": f"Limits not compared: {exc}"}
    with xmlstrict.lenient_reading():
        text = path.read_text(encoding="utf-8", errors="replace")
    return _attach_lines(_scrub([row], root), text, fmt)[0]


def _one_digit_apart(a: float, b: float) -> bool:
    """Two masses written alike but for one digit, and not close (2.2556 vs 0.2556 kg)."""
    if a <= 0.0 or b <= 0.0 or max(a, b) / min(a, b) < 1.5:
        return False
    sa, sb = repr(float(a)), repr(float(b))
    if "e" in sa or "e" in sb:
        return False
    (ia, fa), (ib, fb) = sa.split("."), sb.split(".")
    width, places = max(len(ia), len(ib)), max(len(fa), len(fb))
    da = ia.rjust(width, "0") + fa.ljust(places, "0")
    db = ib.rjust(width, "0") + fb.ljust(places, "0")
    return sum(x != y for x, y in zip(da, db)) == 1


# Link names many different robots use (Piper and KUKA iiwa both have link1..link7): they do not make
# two files siblings.
_GENERIC_LINK = re.compile(r"^(base|world|root|link|body|frame|base_link|dummy|torso|chassis)?[_\- ]?\d*(_link)?$", re.IGNORECASE)


def sibling_rows(reports: list[FileReport]) -> None:
    """Gaps 6 + 8 (12 Dec 2026): a repo often holds one robot in several models (a URDF per simulator,
    an MJCF). Files that share at least 3 link names, half of the smaller file's, are siblings; a shared
    link whose masses are one digit apart (XLeRobot head_pan_link 2.2556 vs 0.2556 kg) is a typo in one
    of them. Info only: which side is right is the maker's call. Calibrated on 158 sibling pairs in 82
    reports: 2 hits, both that typo; different robots sharing link names (SO-100 / SO-101) give none.
    Generic names (link6, base_link) do not count toward the share: Menagerie scanned as one folder paired
    Piper with KUKA iiwa on link1..link6 until they were left out (676 pairs in 358 files, same 2 hits)."""
    masses: dict[str, dict[str, float]] = {}
    for report in reports:
        if report.status != "checked":
            continue
        for row in report.rows:
            if row.get("id") == "total_mass" and (row.get("measured") or {}).get("by_link_kg"):
                masses[report.path] = row["measured"]["by_link_kg"]
    if len(masses) < 2:
        return
    found: dict[str, list[tuple[str, list[dict]]]] = {}
    names = sorted(masses)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            named_a = {k for k in masses[a] if not _GENERIC_LINK.match(k)}
            named_b = {k for k in masses[b] if not _GENERIC_LINK.match(k)}
            if len(named_a & named_b) < 3 or len(named_a & named_b) < 0.5 * min(len(named_a), len(named_b)):
                continue
            shared = set(masses[a]) & set(masses[b])
            typos = [link for link in sorted(shared) if _one_digit_apart(masses[a][link], masses[b][link])]
            if typos:
                found.setdefault(a, []).append((b, [{"link": k, "kg": masses[a][k], "other_kg": masses[b][k]} for k in typos]))
                found.setdefault(b, []).append((a, [{"link": k, "kg": masses[b][k], "other_kg": masses[a][k]} for k in typos]))
    for report in reports:
        for other, links in found.get(report.path, []):
            named = ", ".join(f"{e['link']} {e['kg']:g} kg here, {e['other_kg']:g} kg there" for e in links)
            report.rows.append({
                "id": "sibling_mass_typo", "status": "info",
                "measured": {"other": other, "links": links},
                "threshold": {"rule": "a link shared with another model of this robot in the repo has a mass one digit apart"},
                "explanation": (f"{other} describes the same robot (shared link names), and {len(links)} link mass(es) are one digit "
                                f"apart: {named}. One of the two is likely a typo. robocad-check {report.path} --compare {other} "
                                "compares every link mass of the pair (and, for a URDF and an MJCF, the joints)."),
            })


LFS_HEAD = b"version https://git-lfs.github.com/spec/"
LFS_MODEL_NOTE = "This file is a Git LFS pointer, not the model: run git lfs pull, then check again."


def is_lfs_pointer(path: Path) -> bool:
    """A Git LFS pointer: a small text file starting with the LFS spec line, left where the real file
    should be when a repository is cloned without ``git lfs pull`` (12 Dec 2026)."""
    try:
        with open(path, "rb") as handle:
            head = handle.read(len(LFS_HEAD))
        return head == LFS_HEAD and path.stat().st_size < 1024
    except OSError:
        return False


def lfs_note(files, root: Path) -> str:
    """The note naming mesh files that are Git LFS pointers, or ""."""
    pointers = sorted({rel(Path(f), root) for f in files if is_lfs_pointer(Path(f))})
    if not pointers:
        return ""
    shown = ", ".join(pointers[:5]) + (f" and {len(pointers) - 5} more" if len(pointers) > 5 else "")
    return (
        f"{len(pointers)} mesh file(s) are Git LFS pointers, not meshes ({shown}): run git lfs pull, then check again. "
        "Rows that size links from meshes could not read them."
    )


SYMLINK_NOTE = ("This file is a Git symlink checked out as a one-line text file (Git without symlink support, "
                "as on Windows by default). It points at {target}, which is checked on its own.")


def symlink_stand_in(path: Path, root: Path) -> str | None:
    """The target a Git symlink stand-in names, as written, or None. A stand-in is what Git writes for a
    symlink when ``core.symlinks`` is off: a small file whose whole text is the link target, with no
    newline. Only a target that is a file inside ``root`` counts (AUBO aubo_description: 669 of them,
    ``urdf/aubo_C3_10.urdf`` holding ``aubo_C3.urdf``, each reported as a parse failure, 14 Dec 2026)."""
    try:
        if path.is_symlink() or path.stat().st_size > 260:
            return None
        text = path.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    if not text or text != text.strip() or any(c in text for c in "<>\n\r\t\0\"'") or ":" in text:
        return None
    target = (path.parent / text).resolve()
    try:
        target.relative_to(root.resolve())
    except ValueError:
        return None
    if not target.is_file() or target == path.resolve():
        return None
    return text


def _join(*notes: str) -> str:
    return " ".join(n for n in notes if n)


def _mjcf_mesh_files(sources: list[Path], root: Path) -> list[Path]:
    """Mesh files the MJCF and the files it includes name, where MuJoCo would look for them."""
    from robocad_check._vendor import mjcf_reader

    found: list[Path] = []
    main = sources[0] if sources else None
    for source in sources:
        try:
            doc = mjcf_reader.read_mjcf(source)
        except Exception:
            continue
        with mjcf_reader.mesh_root(root):
            for asset in doc.meshes.values():
                file = asset.get("file")
                for base in dict.fromkeys([main, source]):
                    where = mjcf_reader.mesh_path(base, doc, file) if file and base is not None else None
                    if where is not None and where.is_file():
                        found.append(where)
                        break
    return found


def _check_file(path: Path, root: Path, mesh_roots: list[Path], *, compare: Path | None = None) -> FileReport | None:
    shown = rel(path, root)
    suffix = path.suffix.lower()
    if suffix in MODEL_SUFFIXES and is_lfs_pointer(path):
        return FileReport(shown, {".xml": "mjcf"}.get(suffix, suffix.lstrip(".")), "error", LFS_MODEL_NOTE)
    target = symlink_stand_in(path, root)
    if target is not None:
        return FileReport(shown, {".xml": "mjcf"}.get(suffix, suffix.lstrip(".")), "skipped", SYMLINK_NOTE.format(target=target))
    plugin = _plugins("robocad_check.readers").get(suffix)
    if plugin is not None:
        try:
            result = plugin.load()(path, {"root": root, "mesh_roots": mesh_roots})
        except Exception as exc:
            return FileReport(shown, suffix.lstrip("."), "error", f"reader plugin failed: {type(exc).__name__}: {exc}")
        rows = _scrub(list(result.get("rows", [])), root)
        text = path.read_text(encoding="utf-8", errors="replace") if suffix == ".usda" else ""
        return FileReport(shown, result.get("format", suffix.lstrip(".")), "checked", result.get("note", ""), _attach_lines(rows, text, "usd"))
    if suffix in USD_SUFFIXES:
        return _check_usd(path, root, shown, mesh_roots)
    if suffix == ".xacro":
        return _check_xacro(path, root, mesh_roots, shown, compare)
    if suffix in (".xml", ".mjcf"):
        tag = root_tag(path)
        if suffix == ".xml" and tag != "mujoco":
            return None
        with xmlstrict.lenient_reading():
            return _check_mjcf(path, root, mesh_roots, shown, compare)
    if suffix == ".urdf":
        with xmlstrict.lenient_reading():
            return _check_urdf(path, root, mesh_roots, shown, compare)
    return None


def strict_rows(files: list[Path], root: Path, loader: str) -> list[dict]:
    """The ``xml_strict`` row (a list of zero or one) for a model file (first) and the files it pulls in."""
    found = []
    for index, path in enumerate(files):
        problem = xmlstrict.problem(path)
        if problem is not None:
            found.append((rel(path, root), problem, index == 0))
    row = xmlstrict.row(found, loader=loader)
    return [row] if row else []


URDF_LOADER = "A lenient XML reader (TinyXML2, as MuJoCo uses)"
MJCF_LOADER = "MuJoCo"


UNSAFE_RULE = {
    "rule": "mesh and asset paths stay inside the repository or a --mesh-root; file://, absolute, drive, share and climbing paths are not read",
    "source": "robocad-check (the action reads files named by a pull request)",
}


def unsafe_row(rejected: dict[str, str]) -> dict:
    items = [{"mesh": ref, "reason": why} for ref, why in rejected.items()]
    return {
        "id": "mesh_path_unsafe",
        "status": "fail",
        "measured": {"rejected": items},
        "threshold": dict(UNSAFE_RULE),
        "explanation": f"{len(items)} path(s) point outside the repository or could not be screened, and were not read; keep meshes inside the repo, name them by package:// or a relative path, and keep included files plain XML.",
    }


PACKAGE_UNRESOLVED_RULE = {
    "rule": "a mesh named by $(find pkg) is looked for only when package pkg can be placed (a folder at or above the model holding its package.xml, or named after it) or the file is found under the root",
    "source": "robocad-check",
}


def package_rows(rows: list[dict], unresolved: dict[str, str]) -> list[dict]:
    """Take $(find pkg) meshes whose package could not be placed out of ``mesh_missing`` (they were not
    looked for, so they are neither present nor missing) and name them in an info row."""
    if not unresolved:
        return rows
    out = []
    for row in rows:
        if row.get("id") == "mesh_missing" and row.get("status") in ("pass", "fail"):
            measured = dict(row.get("measured") or {})
            missing = [m for m in measured.get("missing") or [] if m not in unresolved]
            measured["missing"] = missing
            measured["not_looked_for"] = len(unresolved)
            skipped = f"{len(unresolved)} path(s) name a package not found here, so they were not looked for (see mesh_package_unresolved)."
            row = {
                **row,
                "status": "fail" if missing else "pass",
                "measured": measured,
                "explanation": (f"{len(missing)} mesh file(s) referenced but not present; " if missing
                                else "Every mesh that could be looked for is present; ") + skipped,
            }
        out.append(row)
    items = [{"mesh": ref, "package": pkg} for ref, pkg in unresolved.items()]
    names = ", ".join(sorted({pkg for pkg in unresolved.values()}))
    out.append({
        "id": "mesh_package_unresolved",
        "status": "info",
        "measured": {"unresolved": items},
        "threshold": dict(PACKAGE_UNRESOLVED_RULE),
        "explanation": (
            f"can't resolve package path: {len(items)} mesh path(s) use $(find) for a package not found at or above the model "
            f"({names}), so the meshes were not looked for. Pass --mesh-root with the folder that holds the package to check them."
        ),
    })
    return out


MJCF_COMPILER_DIRS = ("meshdir", "texturedir", "assetdir")
# Every path attribute MuJoCo reads: file= on any element, and the six cube-texture faces. Any
# other attribute starting with "file" fails closed until it is added here.
MJCF_FILE_ATTRS = frozenset({"file", "fileback", "filedown", "filefront", "fileleft", "fileright", "fileup"})
MAX_INCLUDE_DEPTH = 8
SUB_MODEL_REASON = "MJCF sub-models (<model file=...>) are not screened yet; MuJoCo not run"


def mjcf_unsafe_paths(path: Path, root: Path, mesh_roots: list[Path]) -> dict[str, str]:
    """Every path attribute and compiler directory an MJCF (and the files it includes) names that
    leads outside the repository, read from the text before MuJoCo is given the file: MuJoCo opens
    those paths itself.

    Paths resolve as MuJoCo resolves them: from the main model's folder (and, to be safe, the
    including file's folder too), under every meshdir/texturedir/assetdir set in the main file or
    any include. Fails closed: a file or include this scan cannot read (bad XML, a DTD entity
    defusedxml refuses, a missing include), an include chain deeper than ``MAX_INCLUDE_DEPTH``, or
    an unknown ``file*`` attribute, or any ``<model file=...>`` sub-model (it starts its own folder
    scope, which this scan does not model) is reported as unsafe, because MuJoCo might open what
    this scan never saw.

    Files are read as MuJoCo reads them (``xmlstrict``): a comment nested in a comment does not stop
    the scan, and an element after the inner ``-->`` is screened, because MuJoCo builds it."""
    with xmlstrict.lenient_reading():
        return _mjcf_unsafe_paths(path, root, mesh_roots)


def _mjcf_unsafe_paths(path: Path, root: Path, mesh_roots: list[Path]) -> dict[str, str]:
    bases = [root, *mesh_roots]
    out: dict[str, str] = {}
    files = _mjcf_tree(path, root, bases, out)
    main_dir = path.parent

    def folders(source: Path) -> list[Path]:
        # MuJoCo resolves paths in an included file from the main model's folder; some versions
        # used the including file's folder. Both must stay inside.
        return [main_dir] if source.parent == main_dir else [main_dir, source.parent]

    # Compiler folders apply model-wide, from whichever file sets them, so collect them all first.
    prefixes: list[list[str]] = [[]]
    by_dir: dict[str, list[list[str]]] = {name: [] for name in MJCF_COMPILER_DIRS}
    for source, tree in files:
        for compiler in tree.iter("compiler"):
            for name in MJCF_COMPILER_DIRS:
                value = compiler.get(name)
                if value is None:
                    continue
                parts = _dir_parts(value)
                if parts is None or not all(meshes._inside(folder.joinpath(*parts), bases) for folder in folders(source)):
                    out[value] = "directory is absolute, a share, a drive or outside the repository"
                else:
                    prefixes.append(parts)
                    by_dir[name].append(parts)

    def element_prefixes(tag: str) -> list[list[str]]:
        # MuJoCo reads a mesh or height field from meshdir and a texture from texturedir (assetdir sets
        # both), and only from there when one is set (dyna_robot_description, meshdir="assets" with
        # ../../ paths that stay inside the repo, 13 Dec 2026). Any other element: every folder.
        own = by_dir["meshdir"] if tag in ("mesh", "hfield") else by_dir["texturedir"] if tag == "texture" else None
        if own is None:
            return prefixes
        chosen = own + by_dir["assetdir"]
        return chosen or [[]]
    for source, tree in files:
        for element in tree.iter():
            if not isinstance(element.tag, str):
                continue
            for attr, value in element.attrib.items():
                if not attr.rsplit("}", 1)[-1].lower().startswith("file"):
                    continue
                if attr not in MJCF_FILE_ATTRS:
                    out[value] = f"attribute {attr!r} is not one this screen knows; not screened, MuJoCo not run"
                    continue
                parts = meshes._lexical_parts(value)
                if parts is None:
                    out[value] = "path is absolute, a share or a drive"
                    continue
                # Every compiler folder with every base folder: stricter than MuJoCo (which picks
                # one by element type), never looser.
                tag = element.tag.rsplit("}", 1)[-1]
                targets = [folder.joinpath(*prefix, *parts) for folder in folders(source) for prefix in element_prefixes(tag)]
                if not all(meshes._inside(target, bases) for target in targets):
                    out[value] = "path leads outside the repository"
    return out


def _dir_parts(value: str) -> list[str] | None:
    """Parts of a compiler directory: ``"./"`` or ``"."`` is the model's own folder (KingKong jumper,
    Manual-AI MC-dex-hand, 13 Dec 2026); otherwise as ``meshes._lexical_parts``."""
    text = value.replace("\\", "/")
    if text and not text.startswith("/") and all(part in ("", ".") for part in text.split("/")):
        return []
    return meshes._lexical_parts(value)


class Unreadable(str):
    """The reason a model file or an included one is not XML the screen can read (malformed, or a byte that is
    not UTF-8 with no encoding declared), with where the reader stopped. Not a path outside the repository."""

    def __new__(cls, reason: str, path: Path, line: int):
        self = super().__new__(cls, reason)
        self.path, self.line = path, line
        return self


INCLUDE_MISSING = "included file not found; not screened, MuJoCo not run"


def _mjcf_tree(main: Path, root: Path, bases: list[Path], out: dict[str, str]) -> list[tuple[Path, object]]:
    """The main MJCF and every file it includes, parsed. Anything that cannot be read, a missing
    include, or nesting deeper than ``MAX_INCLUDE_DEPTH`` goes into ``out`` (fail closed)."""
    files: list[tuple[Path, object]] = []
    seen: set[str] = set()

    def visit(path: Path, depth: int, label: str) -> None:
        key = os.path.normpath(str(path))
        if key in seen:
            return  # already screened (an include cycle); MuJoCo reports the cycle itself
        if depth > MAX_INCLUDE_DEPTH:
            out[label] = f"include nesting too deep (over {MAX_INCLUDE_DEPTH}); not screened, MuJoCo not run"
            return
        seen.add(key)
        try:
            tree = ET.parse(str(path)).getroot()
        except ParseError as exc:
            line = getattr(exc, "position", (1, 0))[0]
            out[label] = Unreadable(f"line {line}: {str(exc).split(':', 1)[0]}", path, line)
            return
        except Exception as exc:
            if unread_encoding(path) is not None:
                out[label] = encoding_problem(path)
                return
            out[label] = f"file could not be screened ({type(exc).__name__}); MuJoCo not run"
            return
        files.append((path, tree))
        for element in tree.iter():
            if element.tag not in ("include", "model") or element.get("file") is None:
                continue
            value = element.get("file")
            if element.tag == "model":
                # <model file=...> starts a new folder scope (the sub-model's own folder and
                # compiler dirs, inherited by its includes). Not modelled here: fail closed.
                out[value] = SUB_MODEL_REASON
                continue
            parts = meshes._lexical_parts(value)
            if parts is None:
                continue  # refused by the attribute screen
            candidates = list(dict.fromkeys([main.parent.joinpath(*parts), path.parent.joinpath(*parts)]))
            if not all(meshes._inside(candidate, bases) for candidate in candidates):
                continue  # refused by the attribute screen
            found = [candidate for candidate in candidates if candidate.is_file()]
            if not found:
                out[value] = INCLUDE_MISSING
            for candidate in found:
                visit(candidate, depth + 1, value)

    visit(main, 0, rel(main, root))
    return files


# Rows that still say something true about a file that did not parse: the parse failure itself, a
# mesh-path refusal (the path screen never needs the model to be whole), and xml_strict (about the text).
_KEPT_WHEN_UNPARSED = frozenset({"parse", "mesh_path_unsafe", "xml_strict"})


def _not_run(row: dict) -> dict:
    return {"id": row.get("id"), "status": "skipped", "measured": {}, "threshold": row.get("threshold", {}),
            "explanation": "Not run: the file did not parse."}


def _skip_when_unparsed(rows: list[dict]) -> list[dict]:
    """A file that did not parse has no whole model to check. Every other row is marked skipped, so
    nothing passes on a file we could not read. The parse row keeps its fail."""
    if not any(r.get("id") == "parse" and r.get("status") == "fail" for r in rows):
        return rows
    out = []
    for row in rows:
        if row.get("id") in _KEPT_WHEN_UNPARSED:
            out.append(row)
        else:
            out.append(_not_run(row))
    return out


def own_urdf_rows(text: str, resolved: dict[str, Path]) -> list[dict]:
    """The rows only the command line gives for a URDF: ``pose_hold`` (0.1.28: says it was not judged), ``load_over_limit``,
    ``com_on_joint`` and ``mesh_inside_out`` over the visual meshes that were found."""
    return [pose_hold.urdf_row(), hold_limit.urdf_row(text), com_on_joint.row(text), solids.row(resolved)]


def _bad_number_report(v2, path: Path, root: Path, shown: str, fmt: str, found: list, source: str,
                       extra_rows: list[dict], note: str, compare: Path | None) -> FileReport:
    """A URDF with a value that is not a number (``upper="0。611"``) cannot be loaded, so it is reported
    like a file that did not parse: a ``parse`` fail row naming each value, every other row skipped.
    The engine gives the full row list for a file that does not parse; its parse row is replaced."""
    parse = numberscan.parse_row(found)
    template = v2.checks_expanded(path, "", compare_path=compare)
    rows = [parse if row.get("id") == "parse" else row for row in template] + extra_rows + own_urdf_rows("", {})
    rows = _attach_lines(_skip_when_unparsed(_scrub(rows, root)), source, "urdf")
    for row in rows:  # _attach_lines does not know the bad value's line; the scan does
        if row.get("id") == "parse":
            row["locations"] = parse["locations"]
    return FileReport(shown, fmt, "checked", note, rows)


def _check_urdf(path: Path, root: Path, mesh_roots: list[Path], shown: str, compare: Path | None = None) -> FileReport:
    v2 = engine.load()
    text = path.read_text(encoding="utf-8", errors="replace")
    note = ""
    tag = root_tag(path)
    if tag == "robot":
        try:
            links = len(ET.parse(str(path)).getroot().findall("link"))
        except Exception:
            links = -1
        if links == 0:
            return FileReport(shown, "urdf", "skipped", "No <link> elements: looks like a xacro fragment included by another file.")
        if "xacro" in text and ("${" in text or "<xacro:" in text):
            note = "Contains xacro markup; checked as written, ${...} not expanded."
    info = meshes.measure(path, v2.extra, mesh_roots, root)
    found = numberscan.scan(text)
    if found:
        extra = ([unsafe_row(info.rejected)] if info.rejected else []) + strict_rows([path], root, URDF_LOADER)
        return _bad_number_report(v2, path, root, shown, "urdf", found, text, extra, note, compare)
    try:
        rows = v2.checks(
            path,
            available_meshes=set(info.resolved),
            mesh_diagonals=info.tier1_diagonals or None,
            mesh_boxes=info.com_boxes or None,
            extra_mesh_diagonals=info.extra_diagonals or None,
            extra_mesh_boxes=info.extra_boxes or None,
            compare_path=compare,
        )
        rows = meshes.com_collision_row(package_rows(rows, info.unresolved_packages), info)
        if info.rejected:
            rows.append(unsafe_row(info.rejected))
        rows += strict_rows([path], root, URDF_LOADER)
        rows += own_urdf_rows(text, info.resolved)
    except Exception as exc:
        return FileReport(shown, "urdf", "error", f"checks crashed: {type(exc).__name__}: {exc}")
    note = _join(note, lfs_note(info.resolved.values(), root))
    if is_utf16(path):
        rows = [{**row, "status": "fail"} if row.get("id") == "parse" else row for row in rows]
    rows = _attach_lines(_skip_when_unparsed(_scrub(rows, root)), text, "urdf")
    parse = next((i for i, row in enumerate(rows) if row.get("id") == "parse" and row.get("status") == "fail"), None)
    if parse is not None and (bad := encoding_problem(path)) is not None:
        rows[parse] = _scrub([unreadable_row(bad, path, root)], root)[0]
    return FileReport(shown, "urdf", "checked", note, rows)


# One file walk per root per run: the xacro files of a folder share it.
_XACRO_DROPS: dict[str, tuple] = {}


def forget_xacro_drops() -> None:
    _XACRO_DROPS.clear()
    _MJCF_INCLUDERS.clear()


# One include map per root per run: for each file an MJCF under the root includes, the MJCFs that include it.
_MJCF_INCLUDERS: dict[str, dict[str, list[Path]]] = {}


def _mjcf_includers(root: Path) -> dict[str, list[Path]]:
    key = str(root.resolve())
    if key not in _MJCF_INCLUDERS:
        found: dict[str, list[Path]] = {}
        for path in _walk(root):
            if path.suffix.lower() not in (".xml", ".mjcf") or root_tag(path) != "mujoco":
                continue
            try:
                tree = ET.parse(str(path)).getroot()
            except Exception:
                continue
            for element in tree.iter("include"):
                parts = meshes._lexical_parts(element.get("file") or "")
                if parts:
                    found.setdefault(_same_file(path.parent.joinpath(*parts)), []).append(path)
        _MJCF_INCLUDERS[key] = found
    return _MJCF_INCLUDERS[key]


def _same_file(path: Path) -> str:
    return os.path.normcase(os.path.normpath(str(path.resolve())))


def _mjcf_compiles(path: Path, root: Path, mesh_roots: list[Path]) -> bool:
    import mujoco

    if mjcf_unsafe_paths(path, root, mesh_roots):
        return False
    try:
        mujoco.MjModel.from_xml_path(str(path))
    except Exception:
        return False
    return True


def _meshes_resolve_from(path: Path, includer: Path, root: Path) -> bool:
    """True when the MJCF at ``path`` names mesh files missing beside it that are all found when its
    meshdir is read from ``includer``'s folder, as MuJoCo reads it when ``includer`` includes it."""
    from robocad_check._vendor import mjcf_reader

    doc = mjcf_reader.read_mjcf(path)
    if doc.error or doc.unsupported:
        return False
    with mjcf_reader.mesh_root(root):
        files = [asset.get("file") for asset in doc.meshes.values() if asset.get("file")]
        missing = [f for f in files if (where := mjcf_reader.mesh_path(path, doc, f)) is None or not where.is_file()]
        return bool(missing) and all((there := mjcf_reader.mesh_path(includer, doc, f)) is not None and there.is_file() for f in missing)


def mjcf_fragment(path: Path, root: Path, mesh_roots: list[Path]) -> str | None:
    """The note for an MJCF written to be included: it does not compile on its own because its mesh
    files resolve only from an including file's folder (ability-hand-api's hands/*.xml, meshdir="./assets",
    12 Dec 2026). The includer is a file under the root that includes it, or one that includes a file
    beside it. None otherwise: the file is checked as usual (a failure for any other reason shows)."""
    table = _mjcf_includers(root)
    direct = table.get(_same_file(path), [])
    folder = _same_file(path.parent)
    beside = [g for target, gs in table.items() if os.path.dirname(target) == folder for g in gs if g not in direct]
    if not direct and not beside:
        return None
    try:
        import mujoco  # noqa: F401
    except Exception:
        return None
    if mjcf_unsafe_paths(path, root, mesh_roots):
        return None  # a file naming paths outside the repository is never skipped: its unsafe row shows
    if _mjcf_compiles(path, root, mesh_roots):
        return None
    for includer in [*sorted(direct), *sorted(set(beside))]:
        if _meshes_resolve_from(path, includer, root) and _mjcf_compiles(includer, root, mesh_roots):
            shown = rel(includer, root)
            if includer in direct:
                return f"Included by {shown}, and checked through it: its mesh files resolve from that file's folder, so on its own MuJoCo does not find them."
            return (
                f"Written to be included, as its neighbours are by {shown}: its mesh files resolve from that file's folder, "
                "so on its own MuJoCo does not find them. Include it from a scene to check it."
            )
    return None


def _xacro_drop(root: Path):
    """(drop, xacro files, entry files) for a root: entries are the xacro files no other one includes."""
    xe = engine.xacro()
    key = str(root.resolve())
    if key not in _XACRO_DROPS:
        drop = xe.DiskDrop(root)
        candidates = {name for name in drop.keys() if name.lower().endswith(".xacro")}
        _XACRO_DROPS[key] = (drop, candidates, set(xe.xacro_entries(drop)))
    return _XACRO_DROPS[key]


_UNDECLARED_ARG = re.compile(r"Undefined substitution argument (\S+)")


def xacro_reason(reason: str) -> str:
    """A refusal reason a reader can act on. A launch argument the file reads but never declares is
    passed by a ROS launch file on the xacro command line; say so and how to check it (12 Dec 2026,
    grand_tour_box box_calibrated.urdf.xacro)."""
    found = _UNDECLARED_ARG.search(reason)
    if not found:
        return reason
    name = found.group(1)
    return (
        f"it reads the launch argument {name} ($(arg {name})), which no file it includes declares with "
        f'<xacro:arg name="{name}" default="...">. A ROS launch file passes it on the xacro command line '
        f"({name}:=value). Declare it with a default, or check the file the launch file builds."
    )


XACRO_NOTE = "Expanded from xacro in Python, as the website expands it."


class _OverlayDrop:
    """A xacro drop with some files' text replaced (the deliberate-scale re-expansion)."""

    def __init__(self, drop, replaced: dict[str, bytes]):
        self._drop, self._replaced = drop, replaced
        self.root = getattr(drop, "root", None)

    def keys(self) -> list[str]:
        return self._drop.keys()

    def has(self, key: str) -> bool:
        return self._drop.has(key)

    def read(self, key: str) -> bytes:
        return self._replaced[key] if key in self._replaced else self._drop.read(key)


_SCALE_FILES_MAX = 400


def _deliberate_scale(v2, xe, drop, shown: str, path: Path, rows: list[dict], info, sources: list[str]) -> list[dict]:
    """0.1.25: an inertia_too_large fail caused by a xacro property that scales the inertias on purpose (a
    simulator switch, e.g. 100 for Gazebo and 1 on the robot) passes and names it, when every flagged link
    fits with the property set to 1 (``model_checks_v2.inertia_scale_properties``)."""
    row = next((r for r in rows if r.get("id") == "inertia_too_large" and r.get("status") == "fail"), None)
    if row is None or not hasattr(v2, "inertia_scale_properties"):
        return rows
    texts: dict[str, str] = {}
    for name in sources or [shown]:  # only the files this expansion read
        if len(texts) >= _SCALE_FILES_MAX:
            break
        if drop.has(name):
            try:
                text = drop.read(name).decode("utf-8", errors="replace")
            except Exception:
                continue
            texts[name] = text
    scales = v2.inertia_scale_properties(texts)
    if not scales:
        return rows
    replaced = {}
    for name, text in texts.items():
        forced = v2.force_properties(text, list(scales))
        if forced != text:
            replaced[name] = forced.encode("utf-8")
    try:
        again = xe.expand_files(_OverlayDrop(drop, replaced), shown)
        rerun = v2.checks_expanded(path, again.urdf, available_meshes=set(info.resolved),
                                   mesh_diagonals=info.tier1_diagonals or None, mesh_boxes=info.com_boxes or None,
                                   extra_mesh_diagonals=info.extra_diagonals or None,
                                   extra_mesh_boxes=info.extra_boxes or None)
    except Exception:
        return rows
    redo = next((r for r in rerun if r.get("id") == "inertia_too_large"), None)
    return [v2.deliberate_scale_row(r, redo, scales) if r is row else r for r in rows]


def _check_xacro(path: Path, root: Path, mesh_roots: list[Path], shown: str, compare: Path | None = None) -> FileReport:
    if path.name.lower().endswith(".srdf.xacro"):
        return FileReport(shown, "xacro", "skipped", "SRDF (MoveIt's semantic description): it states no links or joints of its own, so nothing here checks it.")
    xe = engine.xacro()
    if not path.resolve().is_relative_to(root.resolve()):
        return FileReport(shown, "xacro", "error", "Not expanded: the xacro is outside the root, which is the folder $(find) searches.")
    try:
        drop, candidates, entries = _xacro_drop(root)
    except xe.XacroRefused as exc:
        return FileReport(shown, "xacro", "error", f"Not expanded, so not checked: {exc.reason}")
    if shown in candidates and shown not in entries:
        return FileReport(shown, "xacro", "skipped", "Included by another xacro file, so not checked on its own.")
    if not_utf8(path) is not None:  # xacro opens the file as UTF-8 text, whatever its XML declaration says
        return FileReport(shown, "xacro", "checked", "Not expanded: the file is not UTF-8.", [unreadable_row(encoding_problem(path), path, root)])
    try:
        expanded = xe.expand_files(drop, shown)
    except xe.XacroRefused as exc:
        return FileReport(shown, "xacro", "error", f"Not expanded, so not checked: {xacro_reason(exc.reason)}")
    except Exception as exc:
        return FileReport(shown, "xacro", "error", f"xacro expansion crashed: {type(exc).__name__}: {exc}")
    try:
        links = len(ET.fromstring(expanded.urdf).findall("link"))
    except Exception:
        links = -1
    if links == 0:
        return FileReport(shown, "xacro", "skipped", "Expands to a robot with no <link>: it only defines macros, or another file uses it.")
    v2 = engine.load()
    note = " ".join([XACRO_NOTE, *expanded.notes])
    info = meshes.measure(path, v2.extra, mesh_roots, root, text=expanded.urdf, drop_root=root.resolve(),
                          find_packages=expanded.packages)
    found = numberscan.scan(expanded.urdf)
    if found:
        source = path.read_text(encoding="utf-8", errors="replace")
        for bad in found:  # expansion may move lines: point at the value in the xacro the user edits
            bad.line = next((number for number, line in enumerate(source.splitlines(), 1)
                             if f'{bad.attribute}="{bad.value}"' in line), 1)
        extra = [unsafe_row(info.rejected)] if info.rejected else []
        return _bad_number_report(v2, path, root, shown, "xacro", found, source, extra, note, compare)
    try:
        rows = v2.checks_expanded(
            path,
            expanded.urdf,
            available_meshes=set(info.resolved),
            mesh_diagonals=info.tier1_diagonals or None,
            mesh_boxes=info.com_boxes or None,
            extra_mesh_diagonals=info.extra_diagonals or None,
            extra_mesh_boxes=info.extra_boxes or None,
            compare_path=compare,
        )
        rows = meshes.com_collision_row(rows, info)
        rows = _deliberate_scale(v2, xe, drop, shown, path, rows, info, getattr(expanded, "sources", []))
        if info.rejected:
            rows.append(unsafe_row(info.rejected))
        rows += own_urdf_rows(expanded.urdf, info.resolved)
    except Exception as exc:
        return FileReport(shown, "xacro", "error", f"checks crashed: {type(exc).__name__}: {exc}")
    source = path.read_text(encoding="utf-8", errors="replace")
    note = _join(note, lfs_note(info.resolved.values(), root))
    return FileReport(shown, "xacro", "checked", note, _attach_lines(_skip_when_unparsed(_scrub(rows, root)), source, "urdf"),
                      model_text=expanded.urdf)


USD_INSTALL_HINT = "USD needs the usd-core package: pip install 'robocad-check[usd]'."


def _allowed_bases(root: Path, mesh_roots: list[Path]) -> list[Path]:
    return [root.resolve()] + [m.resolve() for m in mesh_roots]


def _inside(candidate: Path, allowed: list[Path]) -> bool:
    return any(candidate == base or base in candidate.parents for base in allowed)


# USD asset paths may carry backtick expressions that the resolver evaluates; the gate cannot
# predict what they resolve to, so such a path is refused outright.
_UNSAFE_ASSET_MARKERS = ("`",)

# Metadata keys whose plain string values are file paths (value clips name them as strings).
_ASSET_STRING_KEYS = frozenset({"templateAssetPath", "manifestAssetPath"})


def _collect_asset_paths(value, found: list[str]) -> None:
    """Gather every asset path a field or time sample value can name: SdfAssetPath values anywhere in
    nested metadata (clips dictionaries, asset arrays), and plain strings under the clip path keys."""
    from pxr import Sdf

    if isinstance(value, Sdf.AssetPath):
        if value.path:
            found.append(value.path)
    elif isinstance(value, str):
        return
    elif isinstance(value, dict):
        for key, item in value.items():
            if key in _ASSET_STRING_KEYS and isinstance(item, str):
                if item:
                    found.append(item)
            else:
                _collect_asset_paths(item, found)
    elif hasattr(value, "__iter__"):
        for item in value:
            _collect_asset_paths(item, found)


# Fields that cannot be converted to Python but hold numbers, never paths (layer offsets of sublayers).
_NON_ASSET_FIELDS = frozenset({"subLayerOffsets"})


def _value_asset_paths(layer) -> tuple[list[str], int]:
    """Every asset path a layer names inside field values and time samples, not only in its composition
    arcs, plus how many fields could not be read. Value clips (clip metadata, manifests, clip time samples)
    load other layers lazily, when values are read, so the gate must see them before any stage is opened.
    An unreadable field could hide a path, so the caller counts each one as unsafe."""
    from pxr import Sdf

    found: list[str] = []
    unreadable = 0

    def visit(spec_path) -> None:
        nonlocal unreadable
        obj = layer.GetObjectAtPath(spec_path)
        if obj is not None:
            for key in obj.ListInfoKeys():
                try:
                    value = obj.GetInfo(key)
                except TypeError:
                    if key not in _NON_ASSET_FIELDS:
                        unreadable += 1
                    continue
                _collect_asset_paths(value, found)
        for when in layer.ListTimeSamplesForPath(spec_path):
            try:
                _collect_asset_paths(layer.QueryTimeSample(spec_path, when), found)
            except TypeError:
                unreadable += 1

    layer.Traverse(Sdf.Path.absoluteRootPath, visit)
    return found, unreadable


def usd_outside_references(path: Path, root: Path, mesh_roots: list[Path]) -> int:
    """How many references the USD file, or a layer it pulls in, cannot be shown to stay inside the
    repository or a ``--mesh-root``. Fails closed: a reference that resolves outside, does not resolve,
    carries an expression, or names a layer that cannot be opened all count as unsafe. This covers
    composition arcs and every asset path in field values and time samples (value clips included).
    Only layers already inside the allowed folders are opened, so nothing outside is read. Returns a
    count only: the paths themselves are not echoed. An unreadable root file is not counted here; the
    USD checks report it as a parse failure.
    """
    from pxr import Sdf

    allowed = _allowed_bases(root, mesh_roots)
    unsafe = 0
    seen: set[str] = set()
    # (path, composed): a composed layer must open for the gate to see its references. A value-level
    # asset (a texture, say) is only opened if it is a layer; a file that is not one is never read.
    queue: list[tuple[Path, bool]] = [(Path(path).resolve(), True)]
    first = True
    while queue:
        current, composed = queue.pop()
        if str(current) in seen:
            continue
        seen.add(str(current))
        try:
            layer = Sdf.Layer.FindOrOpen(str(current))
        except Exception:
            layer = None
        if layer is None:
            if composed and not first:
                unsafe += 1  # a layer the stage would need but the gate cannot open
            first = False
            continue
        first = False
        value_assets, unreadable = _value_asset_paths(layer)
        unsafe += unreadable
        refs = [(asset, True) for asset in layer.GetCompositionAssetDependencies()]
        refs += [(asset, False) for asset in value_assets]
        for asset, is_composed in refs:
            if any(marker in asset for marker in _UNSAFE_ASSET_MARKERS):
                unsafe += 1
                continue
            resolved = layer.ComputeAbsolutePath(asset)
            if not resolved:
                unsafe += 1  # unresolved here, possibly resolved differently by the stage: refuse
                continue
            target = Path(resolved).resolve()
            if _inside(target, allowed):
                queue.append((target, is_composed))
            else:
                unsafe += 1
    return unsafe


def stage_layers_outside(stage, root: Path, mesh_roots: list[Path]) -> int:
    """How many layers the opened stage actually uses sit outside the allowed folders. This is the
    check on what the stage really loaded, so a resolution difference between the gate and the stage
    cannot slip past it. Anonymous in-memory layers are fine; a layer with no real path is not."""
    allowed = _allowed_bases(root, mesh_roots)
    outside = 0
    for layer in stage.GetUsedLayers():
        if layer.identifier.startswith("anon:"):
            continue
        real = layer.realPath
        if not real or not _inside(Path(real).resolve(), allowed):
            outside += 1
    return outside


def _check_usd(path: Path, root: Path, shown: str, mesh_roots: list[Path]) -> FileReport:
    """A USD stage run through the RoboCAD USD checks. Needs ``pxr`` (usd-core); skipped without it.

    The composition references are checked before the stage is opened: a reference that resolves
    outside the repository or a mesh root fails the file closed (exit 2), like an unsafe MJCF path."""
    try:
        import pxr  # noqa: F401
    except ImportError:
        return FileReport(shown, "usd", "skipped", USD_INSTALL_HINT)
    try:
        outside = usd_outside_references(path, root, mesh_roots)
    except Exception as exc:
        return FileReport(shown, "usd", "error", f"USD references could not be checked: {type(exc).__name__}")
    if outside:
        return FileReport(
            shown, "usd", "error",
            f"{outside} reference(s) could not be shown to stay inside the repository or a --mesh-root; the file was not read.",
        )
    try:
        from pxr import Usd

        stage = Usd.Stage.Open(str(path), Usd.Stage.LoadAll)
    except Exception:
        stage = None  # nothing was composed; the USD checks below report the parse failure
    loaded_outside = stage_layers_outside(stage, root, mesh_roots) if stage is not None else 0
    if loaded_outside:
        return FileReport(
            shown, "usd", "error",
            f"{loaded_outside} layer(s) the stage loads are outside the repository or a --mesh-root; the file was not checked.",
        )
    try:
        usd_checks = engine.usd()
        rows = usd_checks.checks_usd(path)
    except Exception as exc:
        return FileReport(shown, "usd", "error", f"USD checks crashed: {type(exc).__name__}: {exc}")
    text = path.read_text(encoding="utf-8", errors="replace") if path.suffix.lower() == ".usda" else ""
    return FileReport(shown, "usd", "checked", "", _attach_lines(_scrub(rows, root), text, "usd"))


def _takes_root(v2) -> bool:
    """True when the engine's ``checks`` accepts ``root`` (engines from 10 Dec 2026 on)."""
    import inspect

    return "root" in inspect.signature(v2.checks).parameters


_SCHEMA = re.compile(r"Schema violation: unrecognized (attribute|element):?\s*'?([^'\n]*)'?")


def mujoco_version_rows(rows: list[dict]) -> list[dict]:
    """Label a failed MJCF parse that MuJoCo's schema refused: the attribute or element is a typo, or
    belongs to another MuJoCo release (``<option apirate>`` was dropped), 12 Dec 2026."""
    try:
        import mujoco

        version = mujoco.__version__
    except Exception:
        return rows
    out = []
    for row in rows:
        error = str(row.get("measured", {}).get("error", "")) if row.get("id") == "parse" else ""
        found = _SCHEMA.search(error) if row.get("status") == "fail" else None
        if found:
            kind, name = found.group(1), found.group(2).strip()
            row = {
                **row,
                "measured": {**row["measured"], "mujoco_version": version},
                "explanation": f"{row['explanation']} MuJoCo {version} does not know the {kind} '{name}': a typo, or the file was "
                "written for another MuJoCo version. Check with the MuJoCo version the project names.",
            }
        out.append(row)
    return out


def _check_mjcf(path: Path, root: Path, mesh_roots: list[Path], shown: str, compare: Path | None = None) -> FileReport:
    rejected = mjcf_unsafe_paths(path, root, mesh_roots)
    fragment = None if rejected else mjcf_fragment(path, root, mesh_roots)
    if fragment is not None:
        return FileReport(shown, "mjcf", "skipped", fragment)
    tree = _mjcf_tree(path, root, [root, *mesh_roots], {})
    screened = [source for source, _tree in tree]
    strict = strict_rows(screened or [path], root, MJCF_LOADER)
    wide = next((source for source in screened or [path] if is_utf16(source)), None)
    if wide is not None:
        note = "MuJoCo was not run: the file, or one it includes, is saved as UTF-16."
        return FileReport(shown, "mjcf", "checked", note, _unreadable_rows(encoding_problem(wide), path, root, strict))
    missing = [ref for ref, why in rejected.items() if why == INCLUDE_MISSING]
    if missing and len(missing) == len(rejected):
        # Not a path outside the repository: an include that is not where the file says (InstinctMJ
        # unitree_g1/scene.xml includes g1.xml, which sits in xml/, 13 Dec 2026). MuJoCo cannot load it.
        text = path.read_text(encoding="utf-8", errors="replace")
        note = "MuJoCo was not run: a file it includes is not where it says."
        return FileReport(shown, "mjcf", "checked", note, _attach_lines(_scrub([include_missing_row(missing), *strict], root), text, "mjcf"))
    if rejected and all(isinstance(why, Unreadable) or why == INCLUDE_MISSING for why in rejected.values()):
        note = "MuJoCo was not run: the file, or one it includes, is not XML that can be read."
        why = next(why for why in rejected.values() if isinstance(why, Unreadable))
        return FileReport(shown, "mjcf", "checked", note, _unreadable_rows(why, path, root, strict))
    if rejected:
        text = path.read_text(encoding="utf-8", errors="replace")
        note = "MuJoCo was not run: the file names paths outside the repository, or a file could not be screened."
        return FileReport(shown, "mjcf", "checked", note, _attach_lines(_scrub([unsafe_row(rejected), *strict], root), text, "mjcf"))
    try:
        import mujoco  # noqa: F401
    except Exception:
        return FileReport(shown, "mjcf", "error", 'MJCF needs MuJoCo: pip install "robocad-check[mjcf]".')
    if tree and not any(element.tag == "body" for _source, parsed in tree for element in parsed.iter()):
        # A viewer or scene settings file with no bodies (KingKong jumper rl/mjlab/scene/scene.xml, 13 Dec 2026).
        return FileReport(shown, "mjcf", "skipped", NO_BODIES_NOTE)
    v2 = engine.load()
    try:
        # v2 corrects the MJCF rows the frozen reader gets wrong (welded bodies, bare frames) and
        # sizes bodies from their geoms; meshes resolve under the compiler's meshdir, which may climb
        # (``../meshes``) as far as the repository root that mjcf_unsafe_paths screened against.
        rows = v2.checks(path, compare_path=compare, root=root) if _takes_root(v2) else v2.checks(path, compare_path=compare)
        rows = mujoco_version_rows([*rows, *strict])
        # Command line only. 0.1.12: contact_at_rest, servo_chatter; 0.1.28: pose_hold, load_over_limit, gain_below_limit, mesh_inside_out.
        rows += dynamics.rows(path)
        rows.append(solids.row({rel(file, root): file for file in _mjcf_mesh_files(screened or [path], root)}))
    except UnicodeDecodeError:
        # A name MuJoCo holds as bytes that are not UTF-8 (an ISO-8859-1 file): MuJoCo loads it, its Python names do not read.
        why = next((bad for source in screened or [path] if (bad := not_utf8(source)) is not None), Unreadable("a name is not UTF-8", path, 1))
        return FileReport(shown, "mjcf", "checked", "A name in the file is not UTF-8.", _unreadable_rows(why, path, root, strict))
    except Exception as exc:
        return FileReport(shown, "mjcf", "error", f"checks crashed: {type(exc).__name__}: {exc}")
    scene = scene_name_note(rows, tree)
    if scene is not None:
        return FileReport(shown, "mjcf", "skipped", scene)
    text = path.read_text(encoding="utf-8", errors="replace")
    note = lfs_note(_mjcf_mesh_files(screened or [path], root), root)
    rows = included_meshes_absent(_skip_when_unparsed(_scrub(rows, root)), path, screened, root, v2)
    return FileReport(shown, "mjcf", "checked", note, _attach_lines(rows, text, "mjcf"))


INCLUDED_ABSENT_SKIP = "Not run: MuJoCo cannot compile this file without the included file's meshes; that file is checked on its own."


def included_meshes_absent(rows: list[dict], path: Path, screened: list[Path], root: Path, v2) -> list[dict]:
    """A scene that includes a robot file whose mesh files are not in the repository fails to compile
    for the same reason the robot file does, which the robot file reports as a parse warn. Report the
    scene the same way, naming the included file, instead of a parse fail (openlambda g1_revo2
    ``scene.xml``, 14 Dec 2026). Only a MuJoCo "Error opening file" failure is rewritten."""
    parse = next((row for row in rows if row.get("id") == "parse"), None)
    if parse is None or parse.get("status") != "fail" or "Error opening file" not in str(parse.get("measured", {}).get("error", "")):
        return rows
    absent: dict[str, list[str]] = {}
    for source in screened:
        if source == path:
            continue
        try:
            missing = v2.gaps.mjcf_missing_meshes(source)
        except Exception:
            missing = []
        if missing:
            absent[rel(source, root)] = missing
    if not absent:
        return rows
    files = sorted(absent)
    every = sorted({name for names in absent.values() for name in names})
    warn = {
        "id": "parse", "status": "warn",
        "measured": {"missing_meshes": every, "compiled": False, "in_included": files},
        "threshold": parse.get("threshold", {}),
        "explanation": f"The XML reads, but MuJoCo cannot compile it: it includes {', '.join(files)}, whose {len(every)} mesh "
        "file(s) are missing. That file is checked on its own; rows here need the compiled scene and do not run.",
    }
    out = []
    for row in rows:
        if row is parse:
            out.append(warn)
        elif row.get("status") == "skipped" and row.get("explanation") == "Not run: the file did not parse.":
            out.append({**row, "explanation": INCLUDED_ABSENT_SKIP})
        else:
            out.append(row)
    return out


NO_BODIES_NOTE = "It defines no bodies (a viewer or scene settings file), so there is nothing to check."

INCLUDE_MISSING_RULE = {
    "rule": "every file an MJCF includes is where the include names it (from the model's folder)",
    "source": "MuJoCo <include file=...>",
}


READABLE_RULE = {"rule": "the model file and the files it includes are well-formed XML in UTF-8", "source": "XML 1.0"}


def not_utf8(path: Path) -> Unreadable | None:
    """Where ``path`` first holds a byte that is not UTF-8 text, or None."""
    data = path.read_bytes()
    try:
        data.decode("utf-8")
    except UnicodeDecodeError as exc:
        line = data.count(b"\n", 0, exc.start) + 1
        return Unreadable(f"line {line}: a byte that is not UTF-8", path, line)
    return None


def is_utf16(path: Path) -> bool:
    """The file starts with a UTF-16 byte order mark. Python's XML reader takes it, MuJoCo does not."""
    with path.open("rb") as handle:
        return handle.read(2) in (b"\xff\xfe", b"\xfe\xff")


def encoding_problem(path: Path) -> Unreadable | None:
    """Why the text encoding of ``path`` stops Python's XML reader, or None."""
    if is_utf16(path):
        return Unreadable("line 1: it is saved as UTF-16", path, 1)
    bad = not_utf8(path)
    if bad is None and (name := unread_encoding(path)) is not None:
        bad = Unreadable(f"line 1: it declares the encoding {name}, which Python's XML reader does not know", path, 1)
    return bad


def unreadable_row(why: Unreadable, main: Path, root: Path) -> dict:
    """The ``parse`` fail for a file that cannot be read, naming the file when it is an included one."""
    name = rel(why.path, root)
    bad = encoding_problem(why.path)
    reason = str(bad or why)
    line = (bad or why).line
    fix = ("Save it as UTF-8. MuJoCo cannot load it as it is (in Windows PowerShell 5.1, '>' writes UTF-16)." if is_utf16(why.path) else
           "Save it as UTF-8. MuJoCo may still load it, but its Python names, dm_control and other strict readers stop there."
           if bad else "A strict XML reader stops there; fix it and run the check again.")
    if bad and why.path.suffix.lower() == ".xacro":
        fix = "Save it as UTF-8. On Linux xacro stops there, whatever encoding the file declares."
    row = {
        "id": "parse",
        "status": "fail",
        "measured": {"error": reason, "file": name},
        "threshold": dict(READABLE_RULE),
        "explanation": f"{name} cannot be read, {reason}. {fix} No other check ran.",
    }
    row["locations"] = [{"kind": "file", "name": "", "line": line if why.path == main else 1}]
    return row


def _unreadable_rows(why: Unreadable, path: Path, root: Path, strict: list[dict]) -> list[dict]:
    text = path.read_text(encoding="utf-8", errors="replace")
    return [_scrub([unreadable_row(why, path, root)], root)[0], *_attach_lines(_scrub(strict, root), text, "mjcf")]


def include_missing_row(missing: list[str]) -> dict:
    return {
        "id": "parse",
        "status": "fail",
        "measured": {"error": f"included file not found: {', '.join(missing)}", "missing_includes": list(missing)},
        "threshold": dict(INCLUDE_MISSING_RULE),
        "explanation": f"MuJoCo cannot load this file as it stands: it includes {', '.join(missing)}, which is not where the "
        "include names it. Move the include path to the file, or check the file it includes on its own.",
    }


_NOT_FOUND = re.compile(r"(body|geom|site|joint|mesh|material|tendon|actuator) '([^']+)' not found")


def scene_name_note(rows: list[dict], tree: list[tuple[Path, object]]) -> str | None:
    """The note for a robot file that names a body (or other element) only its scene defines: mjlab and
    similar builders add terrain at run time (PAL pal_mjlab Kangaroo contact pairs with 'terrain', 13 Dec
    2026). None when the parse did not fail that way, or the name is defined in the file after all."""
    parse = next((row for row in rows if row.get("id") == "parse"), None)
    if parse is None or parse.get("status") != "fail":
        return None
    found = _NOT_FOUND.search(str(parse.get("measured", {}).get("error", "")))
    if found is None:
        return None
    kind, name = found.groups()
    if any(element.get("name") == name for _source, parsed in tree for element in parsed.iter()):
        return None
    return (f"It names {kind} '{name}', which it does not define: a robot file for a scene that adds it (as mjlab adds "
            f"terrain at run time), so MuJoCo cannot load it on its own. Check a scene file that includes it and defines '{name}'.")


def engine_hashes() -> dict:
    """sha256 of each check module as shipped (imports pointed inside this package)."""
    here = Path(__file__).resolve().parent / "_vendor"
    return {name: hashlib.sha256((here / name).read_bytes()).hexdigest() for name in ("model_checks.py", "model_checks_extra.py", "model_checks_gaps.py", "model_checks_v2.py", "mjcf_reader.py", "model_fixes.py")}
