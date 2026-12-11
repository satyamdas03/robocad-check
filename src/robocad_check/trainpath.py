"""``--entry PATH`` (and ``--task NAME``): which files a training run reaches, read statically.

Nothing is run. Python is read with ``ast``; nothing is imported or executed. From the entry script the
walk follows:

* imports that resolve to a file inside the root (``import a.b`` reaches ``a/__init__.py`` and
  ``a/b/__init__.py`` or ``a/b.py``; relative imports from the importing file's package). Imports that
  resolve to nothing inside the root (the standard library, installed packages) are left out silently.
  Every import in a reached file counts, wherever it is written (inside a function too).
* ``importlib.import_module("literal")`` and ``__import__("literal")``. With any other argument: could
  not follow.
* Isaac Lab's ``import_packages(__name__, ...)``: every subpackage's ``__init__.py`` under that package.
* string constants naming a ``.yaml`` / ``.yml`` / ``.xml`` / ``.urdf`` / ``.mjcf`` / ``.usd*`` file,
  looked up beside the file that names it, then under the root. A path that starts with a placeholder
  (``'{LEGGED_GYM_ROOT_DIR}/resources/a.urdf'``, an f-string, ``os.path.join(X, "a.urdf")``) is matched by
  its path ending under the root, and says so; when nothing matches: could not follow.
* Isaac Lab ``gym.register(id=..., kwargs={"..._entry_point": "pkg.mod:Cls"})``: the module (or, for
  ``"pkg:file.yaml"``, the file) each ``*_entry_point`` names, with ``{__name__}`` and
  ``{module.__name__}`` filled in. legged_gym ``task_registry.register("name", Env, Cfg(), TrainCfg())``:
  the modules the config classes are imported from.

The task trained is chosen at run time (``--task``), so registrations are kept per task. With ``--task
NAME`` only that task's registered configs are on the path, and a module registered only for other tasks
is tagged so (its module is registered, but its configs are not the ones trained) unless a file on the path
imports it.
Without ``--task``, every registered task counts, and the walk says so.

Tags: ``ON_PATH``; ``"not on the training path: registered for task ..."``; ``NOT_REACHED``, plus
``" (walk incomplete: N not followed)"`` when anything could not be followed, because then "not
reached" is not proof.
"""
from __future__ import annotations

import ast
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

ON_PATH = "on the training path"
NOT_REACHED = "not reached from --entry"
NAME_UNUSED = "not used on the training path"
DATA_SUFFIXES = (".yaml", ".yml", ".xml", ".urdf", ".mjcf", ".usd", ".usda", ".usdc", ".usdz", ".xacro")
_ENTRY_POINT = re.compile(r"^[A-Za-z_][\w.]*:[\w./-]+$")
SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", ".tox", ".mypy_cache", ".pytest_cache"}


class UsageError(Exception):
    """Bad input: the message says what to pass."""


def _key(path: Path) -> str:
    return os.path.normcase(os.path.abspath(path))


@dataclass
class Walk:
    root: Path
    entry: Path
    task: str | None
    reached: set[str] = field(default_factory=set)  # _key of every reached file
    other_task: dict[str, list[str]] = field(default_factory=dict)  # _key -> tasks it is registered for
    not_followed: list[dict] = field(default_factory=list)  # {"file", "line", "why"}
    notes: list[str] = field(default_factory=list)
    tasks: list[str] = field(default_factory=list)

    def tag(self, path: Path) -> str:
        key = _key(path)
        if key in self.reached:
            return ON_PATH
        if key in self.other_task:
            names = ", ".join(repr(t) for t in self.other_task[key])
            return f"not on the training path: registered for task {names}, not --task {self.task!r}"
        if self.not_followed:
            return f"{NOT_REACHED} (walk incomplete: {len(self.not_followed)} not followed)"
        return NOT_REACHED

    def tag_name(self, path: Path, name: str) -> str:
        """The tag for one top-level config ``name`` defined in ``path`` (one robot config among several in
        a file): on the path only if a reached file names it, directly or through another top-level
        definition in the same file that a reached file names."""
        file_tag = self.tag(path)
        if file_tag != ON_PATH or not name:
            return file_tag
        defining = _key(path)
        used: set[str] = set()
        for key in sorted(self.reached):
            if key != defining and key.endswith(".py"):
                used |= _identifiers(Path(key))  # a name used through a '*' import is still written where used
        if name in _closure(Path(path), used):
            return ON_PATH
        incomplete = f" (walk incomplete: {len(self.not_followed)} not followed)" if self.not_followed else ""
        return f"{NAME_UNUSED}: {name} is defined in a reached file, but no file on the path names it{incomplete}"

    def summary(self) -> dict:
        return {
            "entry": _rel(self.entry, self.root), "task": self.task, "tasks": self.tasks,
            "reached": len(self.reached), "not_followed": self.not_followed, "notes": self.notes,
        }


def _under(root: Path, base: Path, name: str) -> Path | None:
    """``base / name`` when it stays inside ``root``, worked out from the strings alone (no file system
    call), so a path read from a config ("\\\\host\\share\\a.urdf", "C:/x", "../../etc") never reaches
    ``is_file()`` and never makes Windows open a network share."""
    if not name or "\x00" in name or re.match(r"^([A-Za-z]:|[\\/])", name) or ":" in name:
        return None
    candidate = Path(os.path.normpath(os.path.join(str(base), name)))
    try:
        candidate.relative_to(os.path.normpath(str(root)))
    except ValueError:
        return None
    return candidate


def _existing(root: Path, bases: tuple, name: str) -> list[Path]:
    """The first of ``base / name`` (for each base) that stays inside ``root`` and is a file."""
    for base in bases:
        candidate = _under(root, base, name)
        if candidate is not None and candidate.is_file():
            return [candidate]
    return []


def _rel(path: Path, root: Path) -> str:
    try:
        return Path(os.path.abspath(path)).relative_to(os.path.abspath(root)).as_posix()
    except ValueError:
        return Path(path).as_posix()


# ------------------------------------------------------------------------------------------------
# The repository index

class _Index:
    def __init__(self, root: Path):
        self.root = root
        self.top: dict[str, list[Path]] = {}  # top-level name -> package dirs and module files
        self.files: list[Path] = []
        for folder, dirs, names in os.walk(root):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith("."))
            here = Path(folder)
            for name in sorted(names):
                path = here / name
                self.files.append(path)
                if name.endswith(".py") and name != "__init__.py":
                    self.top.setdefault(name[:-3], []).append(path)
            if (here / "__init__.py").is_file() and not (here.parent / "__init__.py").is_file():
                self.top.setdefault(here.name, []).append(here)

    def by_ending(self, ending: str) -> list[Path]:
        ending = ending.replace("\\", "/").lstrip("/")
        parts = [p for p in ending.split("/") if p not in ("", ".")]
        if not parts or ".." in parts:
            return []
        tail = "/" + "/".join(parts)
        return [p for p in self.files if ("/" + p.relative_to(self.root).as_posix()).endswith(tail)]


def _module_file(base: Path, parts: list[str]) -> list[Path]:
    """Files reached by importing ``parts`` below ``base`` (a package dir or a module file): each
    package's ``__init__.py`` on the way, and the module itself. Stops where nothing resolves."""
    out: list[Path] = []
    current = base
    if current.is_file():
        return [current] if not parts else []
    init = current / "__init__.py"
    if init.is_file():
        out.append(init)
    for part in parts:
        package, module = current / part, current / f"{part}.py"
        if (package / "__init__.py").is_file():
            current = package
            out.append(package / "__init__.py")
        elif module.is_file():
            out.append(module)
            break
        elif package.is_dir():  # a namespace package
            current = package
        else:
            break
    return out


def _dotted(path: Path) -> str:
    """The module name of a file: its package folders upward while they hold ``__init__.py``."""
    parts = [] if path.name == "__init__.py" else [path.stem]
    folder = path.parent
    while (folder / "__init__.py").is_file():
        parts.insert(0, folder.name)
        folder = folder.parent
    return ".".join(parts)


# ------------------------------------------------------------------------------------------------
# Reading one file

@dataclass
class _Edges:
    imports: list[Path] = field(default_factory=list)
    data: list[Path] = field(default_factory=list)
    registrations: list[tuple[str, list[Path]]] = field(default_factory=list)  # (task, targets)


def _resolve_import(index: _Index, importer: Path, module: str, level: int, names: list[str]) -> list[Path]:
    """Files an import statement reaches. ``names``: the imported names of a ``from`` import (each may
    be a submodule)."""
    parts = [p for p in module.split(".") if p] if module else []
    found: list[Path] = []
    if level:
        base = importer.parent
        for _ in range(level - 1):
            base = base.parent
        if _under(index.root, base, ".") is None:
            return found  # a relative import that climbs out of the root
        targets = _module_file(base, parts)
        found += targets
        tip = base.joinpath(*parts) if parts else base
        for name in names:
            found += [p for p in _module_file(tip, [name]) if p not in targets]
        return found
    if not parts:
        return found
    candidates = [p for p in [importer.parent / parts[0], importer.parent / f"{parts[0]}.py"] if p.exists()]
    candidates = candidates or index.top.get(parts[0], [])
    for start in candidates:
        if start.is_file():
            found.append(start)
            continue
        targets = _module_file(start, parts[1:])
        found += targets
        tip = start.joinpath(*parts[1:])
        if tip.is_dir():
            for name in names:
                found += _module_file(tip, [name])[1:] if (tip / "__init__.py").is_file() else _module_file(tip, [name])
    return found


def _string_paths(node: ast.AST) -> tuple[str | None, str | None]:
    """(plain path, path ending after a placeholder) for a string-ish node naming a data file."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        text = node.value
        if _ENTRY_POINT.match(text):
            return None, None  # "pkg.mod:file.yaml": an entry point, read with its registration
        if text.lower().endswith(DATA_SUFFIXES) and "\n" not in text and len(text) < 400:
            if text.startswith("{") and "}" in text:
                return None, text.split("}", 1)[1]
            return text, None
        return None, None
    if isinstance(node, ast.JoinedStr):
        if any(isinstance(v, ast.Constant) and ":" in str(v.value) for v in node.values):
            return None, None  # f"{module.__name__}:file.yaml": an entry point
        tail = "".join(v.value for v in node.values if isinstance(v, ast.Constant) and isinstance(v.value, str))
        last = node.values[-1] if node.values else None
        if isinstance(last, ast.Constant) and isinstance(last.value, str) and last.value.lower().endswith(DATA_SUFFIXES):
            constant_tail = ""
            for value in reversed(node.values):
                if not (isinstance(value, ast.Constant) and isinstance(value.value, str)):
                    break
                constant_tail = value.value + constant_tail
            return None, constant_tail or tail
    if isinstance(node, ast.Call) and _call_text(node.func) in ("os.path.join", "path.join", "join", "Path") and node.args:
        constants = []
        for arg in reversed(node.args):
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                constants.insert(0, arg.value)
            else:
                break
        if constants and constants[-1].lower().endswith(DATA_SUFFIXES):
            joined = "/".join(constants)
            return (joined, None) if len(constants) == len(node.args) else (None, joined)
    return None, None


def _call_text(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _call_text(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return ""


def _read(path: Path, index: _Index, walk: Walk) -> _Edges:
    edges = _Edges()
    shown = _rel(path, walk.root)
    try:
        source = path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(source)
    except (OSError, SyntaxError, ValueError) as exc:
        walk.not_followed.append({"file": shown, "line": getattr(exc, "lineno", None) or 1, "why": f"could not parse: {type(exc).__name__}"})
        return edges
    aliases: dict[str, list[Path]] = {}  # a local name -> the files it was imported from
    constants = {s.targets[0].id: s.value.value for s in tree.body  # module-level NAME = "string"
                 if isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name)
                 and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str)}

    def unfollowed(node: ast.AST, why: str) -> None:
        walk.not_followed.append({"file": shown, "line": getattr(node, "lineno", 1), "why": why})

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                files = _resolve_import(index, path, alias.name, 0, [])
                edges.imports += files
                if files:
                    aliases[(alias.asname or alias.name).split(".")[0]] = files[-1:] if alias.asname else files[:1]
        elif isinstance(node, ast.ImportFrom):
            names = [a.name for a in node.names if a.name != "*"]
            files = _resolve_import(index, path, node.module or "", node.level, names)
            edges.imports += files
            if node.level or files:
                module_files = _resolve_import(index, path, node.module or "", node.level, [])
                for alias in node.names:
                    submodule = [f for f in files if f.stem == alias.name or (f.name == "__init__.py" and f.parent.name == alias.name)]
                    aliases[alias.asname or alias.name] = submodule or module_files[-1:]
        elif isinstance(node, ast.Call):
            name = _call_text(node.func)
            if name in ("importlib.import_module", "import_module", "__import__"):
                arg = node.args[0] if node.args else None
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    level = len(arg.value) - len(arg.value.lstrip("."))
                    edges.imports += _resolve_import(index, path, arg.value.lstrip("."), level, [])
                else:
                    unfollowed(node, f"{name}() with a computed argument: could not follow")
            elif name in ("exec", "eval", "runpy.run_path", "runpy.run_module", "importlib.util.spec_from_file_location"):
                unfollowed(node, f"{name}(): could not follow")
            elif name.split(".")[-1] == "import_packages":
                package = path.parent if path.name == "__init__.py" else path.parent
                for folder, dirs, files_here in os.walk(package):
                    dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
                    if Path(folder) != package and "__init__.py" in files_here:
                        edges.imports.append(Path(folder) / "__init__.py")
            elif name in ("gym.register", "gymnasium.register", "register") and any(k.arg == "id" for k in node.keywords):
                task = next((k.value.value for k in node.keywords if k.arg == "id" and isinstance(k.value, ast.Constant)), None)
                if task is None:
                    unfollowed(node, "gym.register with a computed id: could not follow")
                    continue
                targets: list[Path] = []
                for keyword in node.keywords:
                    if keyword.arg == "kwargs" and isinstance(keyword.value, ast.Dict):
                        for key, value in zip(keyword.value.keys, keyword.value.values):
                            if isinstance(key, ast.Constant) and str(key.value).endswith("_entry_point"):
                                targets += _entry_point(value, path, index, aliases, unfollowed, constants)
                    elif keyword.arg == "entry_point":
                        targets += _entry_point(keyword.value, path, index, aliases, lambda *_: None, constants)
                edges.registrations.append((task, targets))
            elif name.endswith("task_registry.register") or name == "register" and node.args and isinstance(node.args[0], ast.Constant):
                arg0 = node.args[0] if node.args else None
                if not (isinstance(arg0, ast.Constant) and isinstance(arg0.value, str)):
                    unfollowed(node, "task_registry.register with a computed name: could not follow")
                    continue
                targets = []
                for arg in node.args[2:]:
                    named = arg.func if isinstance(arg, ast.Call) else arg
                    if isinstance(named, ast.Name):
                        targets += aliases.get(named.id, [])
                edges.registrations.append((arg0.value, targets))
        if isinstance(node, (ast.Constant, ast.JoinedStr, ast.Call)):
            plain, ending = _string_paths(node)
            if plain:
                hits = _existing(walk.root, (path.parent, walk.root), plain)
                if not hits:  # relative to a working folder the walk cannot know: matched by its ending
                    hits = index.by_ending(plain)
                    if hits:
                        walk.notes.append(f"{shown}:{node.lineno} {plain!r} matched by path ending: {', '.join(_rel(h, walk.root) for h in hits)}")
                edges.data += hits
            elif ending:
                hits = index.by_ending(ending)
                if hits:
                    walk.notes.append(f"{shown}:{node.lineno} path ending {ending!r} matched: {', '.join(_rel(h, walk.root) for h in hits)}")
                    edges.data += hits
                else:  # names no file in the repository (an output, or a file from elsewhere): no repo file's tag depends on it
                    walk.notes.append(f"{shown}:{node.lineno} path ending {ending!r} matches no file under the root (an output or an outside file)")
    return edges


def _entry_point(node: ast.AST, path: Path, index: _Index, aliases: dict, unfollowed, constants: dict | None = None) -> list[Path]:
    """Files a ``"pkg.mod:Name"`` or ``"pkg:file.yaml"`` entry point names; ``{__name__}`` and
    ``{module.__name__}`` are filled in."""
    constants = constants or {}
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        text = node.value
    elif isinstance(node, ast.Name) and node.id in constants:
        text = constants[node.id]
    elif isinstance(node, ast.JoinedStr):
        text = ""
        for value in node.values:
            if isinstance(value, ast.Constant):
                text += str(value.value)
            elif isinstance(value, ast.FormattedValue) and isinstance(value.value, ast.Name) and value.value.id == "__name__":
                text += _dotted(path)
            elif isinstance(value, ast.FormattedValue) and isinstance(value.value, ast.Name) and value.value.id in constants:
                text += constants[value.value.id]
            elif (isinstance(value, ast.FormattedValue) and isinstance(value.value, ast.Attribute) and value.value.attr == "__name__"
                  and isinstance(value.value.value, ast.Name) and aliases.get(value.value.value.id)):
                text += _dotted(aliases[value.value.value.id][0])
            else:
                unfollowed(node, "an entry point with a computed part: could not follow")
                return []
    elif isinstance(node, ast.Name) and aliases.get(node.id):
        return aliases[node.id][-1:]  # "env_cfg_entry_point": G1FlatEnvCfg, imported above
    elif isinstance(node, ast.Name):
        return []  # a name defined in this file: the file is already on the path
    else:
        unfollowed(node, "an entry point that is not a string: could not follow")
        return []
    module, _, attr = text.partition(":")
    files = _resolve_import(index, path, module, 0, [])[-1:]  # the module named; its packages are imported anyway
    if attr.lower().endswith(DATA_SUFFIXES) and files:
        folder = files[-1].parent
        return [*files, *_existing(index.root, (folder,), attr)]
    return files


# ------------------------------------------------------------------------------------------------
# The walk

def walk(entry: Path, root: Path, task: str | None = None) -> Walk:
    root = Path(root).resolve()
    entry = Path(entry)
    entry = (entry if entry.is_absolute() else root / entry).resolve()
    if not entry.is_file():
        raise UsageError(f"--entry {entry.name} is not a file")
    try:
        entry.relative_to(root)
    except ValueError as exc:
        raise UsageError("--entry must be inside --root") from exc
    if entry.suffix != ".py":
        raise UsageError("--entry must be a Python file (the training script or module)")
    index = _Index(root)
    result = Walk(root=root, entry=entry, task=task)

    cache: dict[str, _Edges] = {}

    def edges_of(path: Path) -> _Edges:
        key = _key(path)
        if key not in cache:
            cache[key] = _read(path, index, result) if path.suffix == ".py" else _read_data(path, index, result)
        return cache[key]

    # First pass: everything reachable, to find every registration.
    seen: set[str] = set()
    queue = [entry]
    registrations: dict[str, list[Path]] = {}
    while queue:
        path = queue.pop()
        if _key(path) in seen:
            continue
        seen.add(_key(path))
        edges = edges_of(path)
        queue += edges.imports + edges.data
        for name, targets in edges.registrations:
            registrations.setdefault(name, []).extend(targets)
            queue += targets
    result.tasks = sorted(registrations)
    if task is not None and task not in registrations:
        known = ", ".join(result.tasks) or "none found"
        raise UsageError(f"--task {task!r} is not registered in the files reached from --entry (registered: {known})")
    if task is None and len(registrations) > 1:
        result.notes.append(f"No --task: the configs of all {len(registrations)} registered tasks count as on the path. Pass --task NAME to pick one.")

    chosen = {_key(p) for name, targets in registrations.items() if task is None or name == task for p in targets}
    for name, targets in registrations.items():
        if task is not None and name != task:
            for p in targets:
                if _key(p) not in chosen:
                    result.other_task.setdefault(_key(p), [])
                    if name not in result.other_task[_key(p)]:
                        result.other_task[_key(p)].append(name)

    # Second pass: what this run uses. Another task's registration is not an edge; an import is.
    not_followed_before = list(result.not_followed)
    queue = [entry]
    while queue:
        path = queue.pop()
        key = _key(path)
        if key in result.reached:
            continue
        result.reached.add(key)
        edges = edges_of(path)
        # legged_gym's envs/__init__.py imports every robot's config only to register it: the
        # registering file's own imports of another task's configs are not edges. An import from
        # anywhere else (the flat config importing the rough one) is.
        registered_elsewhere = {_key(p) for name, targets in edges.registrations
                                if task is not None and name != task for p in targets} - chosen
        queue += [p for p in edges.imports if _key(p) not in registered_elsewhere] + edges.data
        for name, targets in edges.registrations:
            if task is None or name == task:
                queue += targets
    # Reached by an import from the chosen task's files (a flat config subclassing the rough one,
    # registered as its own task) beats "registered for another task".
    for key in list(result.other_task):
        if key in result.reached:
            del result.other_task[key]
    # Only what could not be followed from a file this run reaches makes the walk incomplete.
    result.not_followed = [item for item in not_followed_before if _key(root / item["file"]) in result.reached]
    return result


# ------------------------------------------------------------------------------------------------
# Tags on a model report (--entry on the main run)

TAGGED_ROWS = ("xml_strict", "config_limits")


def tag_report(item, walk: Walk, root: Path) -> None:
    """Set the file's tag, and tag the xml_strict and config_limits rows: each file they name gets
    its own tag in ``measured["training_path"]``, and the explanation says it."""
    item.training_path = walk.tag(Path(root) / item.path)
    for row in item.rows:
        if row.get("id") not in TAGGED_ROWS:
            continue
        measured = row.setdefault("measured", {})
        if row["id"] == "xml_strict":
            names = [entry.get("file") for entry in measured.get("files") or [] if isinstance(entry, dict)]
        else:
            groups = measured.get("config_names") or {}
            names = [item.path, *(measured.get("columns") or measured.get("configs") or [])]
        tags = {name: column_tag(walk, root, name, groups.get(name, "") if row["id"] == "config_limits" else "")
                for name in names if isinstance(name, str)}
        measured["training_path"] = tags
        said = "; ".join(f"{name}: {tag}" for name, tag in tags.items())
        row["explanation"] = f"{row.get('explanation', '')} Training path (--entry {walk.summary()['entry']}): {said}."


def _identifiers(path: Path) -> set[str]:
    """Every name a file mentions: names, imported names, attributes, and the ``Name`` of entry-point
    strings (``"pkg.mod:Name"``)."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, SyntaxError, ValueError):
        return set()
    ids: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and ":" in node.value:
            tail = node.value.rsplit(":", 1)[1]
            if tail.isidentifier():
                ids.add(tail)
        if isinstance(node, ast.Name):
            ids.add(node.id)
        elif isinstance(node, ast.Attribute):
            ids.add(node.attr)
        elif isinstance(node, ast.alias):
            ids.add(node.name.split(".")[-1])
            if node.asname:
                ids.add(node.asname)
    return ids


def _base(target: ast.AST) -> str:
    while isinstance(target, (ast.Attribute, ast.Subscript)):
        target = target.value
    return target.id if isinstance(target, ast.Name) else ""


def _closure(path: Path, used: set[str]) -> set[str]:
    """``used`` plus every top-level name in ``path`` that a used top-level definition refers to
    (``B = A.copy()`` with ``B`` used makes ``A`` used)."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, SyntaxError, ValueError):
        return set(used)
    refers: dict[str, set[str]] = {}
    for statement in tree.body:
        if isinstance(statement, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
            value = statement.value
        elif isinstance(statement, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            targets, value = [ast.Name(id=statement.name)], statement
        else:
            continue
        names = {n.id for n in ast.walk(value) if isinstance(n, ast.Name)} if value is not None else set()
        for target in targets:
            base = _base(target)
            if base:
                refers.setdefault(base, set()).update(names - {base})
    closure = set(used)
    frontier = [n for n in refers if n in closure]
    while frontier:
        for name in refers.get(frontier.pop(), ()):
            if name not in closure:
                closure.add(name)
                frontier.append(name)
    return closure


def column_tag(walk: Walk, root: Path, label: str, group: str = "") -> str:
    """``"cfg.py"`` or ``"cfg.py [NAME.actuators]"`` (one config among several in a file); ``group``: the
    top-level config the values sit in, when known."""
    file, _, bracket = label.partition(" [")
    group = group or bracket.rstrip("]")
    if group and not group.startswith("line "):
        return walk.tag_name(Path(root) / file, _base(ast.parse(group, mode="eval").body) if _parses(group) else group)
    return walk.tag(Path(root) / file)


def _parses(text: str) -> bool:
    try:
        ast.parse(text, mode="eval")
    except SyntaxError:
        return False
    return True


def _read_data(path: Path, index: _Index, walk: Walk) -> _Edges:
    """Files a reached data file names: string values in YAML that end in a model or config suffix, and
    ``<include file=...>`` in MJCF / XML. Looked up beside the file, then under the root, then by path
    ending (said in the notes)."""
    edges = _Edges()
    suffix = path.suffix.lower()
    found: list[tuple[str, int]] = []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return edges
    if suffix in (".yaml", ".yml"):
        for number, line in enumerate(text.splitlines(), 1):
            for match in re.finditer(r"""[\w./{}$-]+\.(?:ya?ml|xml|urdf|mjcf|usda?|usdc|usdz|xacro)\b""", line, re.IGNORECASE):
                found.append((match.group(0), number))
    elif suffix in (".xml", ".mjcf"):
        for match in re.finditer(r"""<include\s[^>]*\bfile\s*=\s*["']([^"']+)["']""", text):
            found.append((match.group(1), text.count("\n", 0, match.start()) + 1))
    shown = _rel(path, walk.root)
    for name, number in found:
        if name.startswith("{") and "}" in name:
            name = name.split("}", 1)[1]
        name = name.lstrip("$/") if name.startswith("$") else name
        hits = _existing(walk.root, (path.parent, walk.root), name)
        if not hits:
            hits = index.by_ending(name)
            if hits:
                walk.notes.append(f"{shown}:{number} {name!r} matched by path ending: {', '.join(_rel(h, walk.root) for h in hits)}")
        edges.data += hits
    return edges
