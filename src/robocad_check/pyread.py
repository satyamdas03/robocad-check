"""Static reading of Python training configs: constant folding and class lookup. Nothing is run or
imported; files are parsed with ``ast``.

Folding covers what a config states with constants:

* numbers, strings, ``None``; module- and class-level names assigned one value (a name assigned two
  different values is not read);
* ``+ - * / // % **`` on numbers (``23.5 * GEAR``), ``[x] * n`` and list ``+``; ``abs``, ``min``,
  ``max``, ``round``, ``float``, ``int`` of folded numbers; ``math.pi`` and ``math.e``;
* list, tuple and dict literals, and list or dict comprehensions over a literal list or ``range(n)``;
* names imported from modules inside the repository root (``from pkg.consts import GEAR``), found with
  the same import lookup as ``--entry``. With no root, imports are not followed.

Anything that needs the program to run (a call to any other function, ``os.environ`` / ``os.getenv``,
a file read) folds to :class:`Runtime`, never to a number and never to a default written in the call.
"""
from __future__ import annotations

import ast
import math
from dataclasses import dataclass, field
from pathlib import Path

RUNTIME = "computed at run time: not read"
MAX_ITEMS = 10_000
MAX_DEPTH = 150  # nested folds (a name defined from a name ...); deeper is not read
BUDGET = 200_000  # nodes visited plus items built in one top-level fold; past it the value is not read
PURE = {"abs": abs, "min": min, "max": max, "round": round, "float": float, "int": int}
MATH = {("math", "pi"): math.pi, ("math", "e"): math.e, ("np", "pi"): math.pi, ("numpy", "pi"): math.pi}


@dataclass
class NotRead:
    why: str = "not a number the check can read"


@dataclass
class Runtime(NotRead):
    why: str = RUNTIME


@dataclass
class Unset:
    """``None`` or ``MISSING``: no value is stated."""
    what: str


@dataclass
class Module:
    path: Path
    tree: ast.Module
    rel: str
    assigns: dict = field(default_factory=dict)  # name -> [value node]
    imports: dict = field(default_factory=dict)  # local name -> (module, level, imported name or None)
    classes: dict = field(default_factory=dict)  # name -> ClassDef


def _index_module(module: Module) -> None:
    for node in ast.walk(module.tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            module.assigns.setdefault(node.targets[0].id, []).append(node.value)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            module.assigns.setdefault(node.target.id, []).append(node.value)
        elif isinstance(node, ast.ClassDef):
            module.classes.setdefault(node.name, node)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                module.imports[alias.asname or alias.name] = (node.module or "", node.level, alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                module.imports[alias.asname or alias.name.split(".")[0]] = (alias.name if alias.asname else alias.name.split(".")[0], 0, None)


class Reader:
    """Parses files on demand; follows imports only inside ``root``."""

    def __init__(self, root: Path | None = None):
        self.root = Path(root).resolve() if root is not None else None
        self._index = None
        self._modules: dict[Path, Module | None] = {}
        self._folding: set = set()
        self._names: dict = {}  # (path, name) -> folded value, so a name is folded once
        self._budget = BUDGET

    # files ------------------------------------------------------------------------------------
    def module(self, path: Path, tree: ast.Module | None = None) -> Module | None:
        key = Path(path).resolve()
        if key not in self._modules:
            try:
                tree = tree or ast.parse(key.read_text(encoding="utf-8"))
            except (OSError, SyntaxError, UnicodeDecodeError, ValueError):
                self._modules[key] = None
                return None
            rel = key.name
            if self.root is not None:
                try:
                    rel = key.relative_to(self.root).as_posix()
                except ValueError:
                    pass
            module = Module(key, tree, rel)
            _index_module(module)
            self._modules[key] = module
        return self._modules[key]

    def _imported(self, module: Module, name: str) -> list[Module]:
        """The repository modules an imported ``name`` may come from (none without a root)."""
        if self.root is None or name not in module.imports:
            return []
        from robocad_check import trainpath  # the same import lookup as --entry

        if self._index is None:
            self._index = trainpath._Index(self.root)
        source, level, imported = module.imports[name]
        try:
            files = trainpath._resolve_import(self._index, module.path, source, level, [imported] if imported else [])
        except (OSError, ValueError):
            return []
        found = []
        for path in files:
            if trainpath._under(self.root, path.parent, path.name) is None:
                continue
            other = self.module(path)
            if other is not None and other is not module:
                found.append(other)
        return found

    def imported_from(self, module: Module, name: str) -> str | None:
        """``pkg.mod`` when ``name`` is imported in ``module``."""
        item = module.imports.get(name)
        return ("." * item[1] + item[0]) if item else None

    # classes ----------------------------------------------------------------------------------
    def find_class(self, module: Module, name: str, depth: int = 0) -> tuple[Module, ast.ClassDef] | None:
        if name in module.classes:
            return module, module.classes[name]
        if depth > 6 or name not in module.imports:
            return None
        imported = module.imports[name][2] or name
        for other in self._imported(module, name):
            found = self.find_class(other, imported, depth + 1)
            if found:
                return found
        return None

    def chain(self, module: Module, name: str, stop=frozenset()) -> tuple[list[tuple[Module, ast.ClassDef]], str]:
        """The classes from ``name`` up its first bases, nearest first, while they are in the repository;
        and the name of the first base that is not (the class itself when it is not found). A name in
        ``stop`` (as written or as imported) ends the chain and is returned as written at its source, so
        a copy of a known library inside the root is still recognized by name."""
        out: list[tuple[Module, ast.ClassDef]] = []
        here, current = module, name
        while len(out) < 20:
            original = (here.imports.get(current) or (None, None, None))[2] or current
            if original in stop:
                return out, original
            found = self.find_class(here, current)
            if found is None or any(found[1] is cls for _, cls in out):
                return out, current
            out.append(found)
            here, cls = found
            if not cls.bases:
                return out, ""
            base = cls.bases[0]
            current = base.attr if isinstance(base, ast.Attribute) else getattr(base, "id", "")
            if not current:
                return out, ""
        return out, current

    # folding ----------------------------------------------------------------------------------
    def fold(self, module: Module, node: ast.AST, env: dict | None = None, depth: int = 0):
        """A float, str, list, dict, :class:`Unset`, :class:`Runtime` or :class:`NotRead`."""
        if depth == 0:
            self._budget = BUDGET
        self._budget -= 1
        if depth > MAX_DEPTH or self._budget < 0:
            return NotRead("too large to fold")
        found = self._fold(module, node, env, depth)
        return NotRead("too large to fold") if self._budget < 0 else found

    def _fold(self, module: Module, node: ast.AST, env: dict | None, depth: int):
        env = env or {}
        again = lambda n, e=env: self.fold(module, n, e, depth + 1)  # noqa: E731
        if isinstance(node, ast.Constant):
            if node.value is None:
                return Unset("None")
            if isinstance(node.value, bool):
                return NotRead()
            if isinstance(node.value, (int, float)):
                return _finite(float(node.value))
            if isinstance(node.value, str):
                return node.value
            return NotRead()
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            return self.name(module, node.id, depth + 1)
        if isinstance(node, ast.Attribute):
            base = node.value
            if isinstance(base, ast.Name) and (base.id, node.attr) in MATH:
                return MATH[(base.id, node.attr)]
            if _is_environ(node):
                return Runtime(f"{RUNTIME} (os.environ)")
            if isinstance(base, ast.Name) and base.id not in env and len(module.assigns.get(base.id, ())) == 1:
                # ``ACTUATOR_5020.effort_limit`` where ``ACTUATOR_5020 = ElectricActuator(effort_limit=25.0, ...)``
                # (mjlab g1_constants.py, 13 Dec 2026): the keyword the constructor was given.
                built = module.assigns[base.id][0]
                if isinstance(built, ast.Call):
                    given = next((k for k in built.keywords if k.arg == node.attr), None)
                    if given is not None:
                        return self.fold(module, given.value, None, depth + 1)
            if isinstance(base, ast.Name) and base.id in module.imports and module.imports[base.id][2] is None:
                for other in self._imported(module, base.id):
                    found = self.name(other, node.attr, depth + 1)
                    if not isinstance(found, NotRead) or isinstance(found, Runtime):
                        return found
            return NotRead("an attribute the reader does not follow")
        if isinstance(node, ast.Subscript):
            if _is_environ(node.value):
                return Runtime(f"{RUNTIME} (os.environ)")
            container, key = again(node.value), again(node.slice)
            if isinstance(container, Runtime) or isinstance(key, Runtime):
                return container if isinstance(container, Runtime) else key
            if isinstance(container, dict) and isinstance(key, str) and key in container:
                return container[key]
            if isinstance(container, list) and isinstance(key, float) and key.is_integer() and -len(container) <= key < len(container):
                return container[int(key)]
            return NotRead()
        if isinstance(node, ast.Call):
            fn = node.func
            called = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
            if isinstance(fn, ast.Attribute) and _is_environ(fn.value) or called == "getenv":
                return Runtime(f"{RUNTIME} (os.environ)")
            if isinstance(fn, ast.Name) and fn.id in PURE and fn.id not in module.assigns and not node.keywords:
                args = [again(a) for a in node.args]
                if any(isinstance(a, Runtime) for a in args):
                    return next(a for a in args if isinstance(a, Runtime))
                if fn.id in ("min", "max") and len(args) == 1 and isinstance(args[0], list):
                    args = args[0]
                if args and all(isinstance(a, float) for a in args):
                    try:
                        return _finite(float(PURE[fn.id](*args)))
                    except (TypeError, ValueError, OverflowError):
                        return NotRead()
                return NotRead()
            if isinstance(fn, ast.Name) and fn.id == "range" and not node.keywords and 1 <= len(node.args) <= 3:
                args = [again(a) for a in node.args]
                if all(isinstance(a, float) and a.is_integer() for a in args):
                    items = range(*(int(a) for a in args))
                    return [float(i) for i in items] if self._spend(len(items)) else NotRead("too large to fold")
                return NotRead()
            return Runtime(f"{RUNTIME} (a call to {called or 'a function'})")
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            value = again(node.operand)
            if isinstance(value, float):
                return -value if isinstance(node.op, ast.USub) else value
            return value if isinstance(value, NotRead) else NotRead()
        if isinstance(node, ast.BinOp):
            folded = _binop(node.op, again(node.left), again(node.right))
            if isinstance(folded, list) and not self._spend(len(folded)):
                return NotRead("too large to fold")
            return folded
        if isinstance(node, (ast.List, ast.Tuple)):
            items = [again(e) for e in node.elts]
            runtime = next((i for i in items if isinstance(i, Runtime)), None)
            return runtime or items
        if isinstance(node, ast.Dict):
            out = {}
            for key, value in zip(node.keys, node.values):
                folded_key = again(key) if key is not None else NotRead()
                folded = again(value)
                if isinstance(folded_key, Runtime) or isinstance(folded, Runtime):
                    return folded_key if isinstance(folded_key, Runtime) else folded
                if not isinstance(folded_key, str):
                    return NotRead()
                out[folded_key] = folded
            return out
        if isinstance(node, (ast.ListComp, ast.DictComp)):
            if len(node.generators) != 1 or node.generators[0].ifs or node.generators[0].is_async:
                return NotRead()
            gen = node.generators[0]
            source = again(gen.iter)
            if isinstance(source, Runtime):
                return source
            if not isinstance(gen.target, ast.Name) or not isinstance(source, list):
                return NotRead()
            if not self._spend(len(source)):
                return NotRead("too large to fold")
            if isinstance(node, ast.ListComp):
                out_list = [self.fold(module, node.elt, {**env, gen.target.id: item}, depth + 1) for item in source]
                runtime = next((i for i in out_list if isinstance(i, Runtime)), None)
                return runtime or out_list
            out_dict = {}
            for item in source:
                scope = {**env, gen.target.id: item}
                key, value = self.fold(module, node.key, scope, depth + 1), self.fold(module, node.value, scope, depth + 1)
                if isinstance(key, Runtime) or isinstance(value, Runtime):
                    return key if isinstance(key, Runtime) else value
                if not isinstance(key, str):
                    return NotRead()
                out_dict[key] = value
            return out_dict
        return NotRead()

    def bindings(self, module: Module, comp: ast.AST) -> list[dict] | None:
        """The loop variables of a comprehension, one dict per item: ``for a, b in zip(A, B)`` and
        ``for x in X`` (a tuple of names unpacks), each later ``for`` read with the earlier names bound.
        None when a source does not fold to a list of known length, or a ``for`` has an ``if``.
        0.1.13, 13 Dec 2026: YAHMP builds one actuator per joint in a generator over three tuples."""
        if not isinstance(comp, (ast.GeneratorExp, ast.ListComp, ast.SetComp)):
            return None
        self._budget = BUDGET
        envs: list[dict] = [{}]
        for gen in comp.generators:
            if gen.ifs or gen.is_async:
                return None
            nxt: list[dict] = []
            for env in envs:
                it = gen.iter
                if isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "zip" \
                        and "zip" not in module.assigns and all(k.arg == "strict" for k in it.keywords):
                    parts = [self.fold(module, a, env, 1) for a in it.args]
                    if not parts or not all(isinstance(p, list) for p in parts):
                        return None
                    items = [list(t) for t in zip(*parts)]
                elif isinstance(it, (ast.Tuple, ast.List)):
                    items = [self.fold(module, e, env, 1) for e in it.elts]  # a value read at run time stays one item
                else:
                    items = self.fold(module, it, env, 1)
                    if not isinstance(items, list):
                        return None
                # Check the cap before building: nested ``for`` clauses multiply, so the product could be
                # huge long before the per-clause spend below runs (security review, 13 Dec 2026).
                if self._budget < 0 or len(nxt) + len(items) > MAX_ITEMS or len(nxt) + len(items) > self._budget:
                    return None
                for item in items:
                    if isinstance(gen.target, ast.Name):
                        nxt.append({**env, gen.target.id: item})
                    elif isinstance(gen.target, ast.Tuple) and all(isinstance(e, ast.Name) for e in gen.target.elts) \
                            and isinstance(item, list) and len(item) == len(gen.target.elts):
                        nxt.append({**env, **{e.id: v for e, v in zip(gen.target.elts, item)}})
                    else:
                        return None
            if not self._spend(len(nxt)):
                return None
            envs = nxt
        return envs

    def _spend(self, items: int) -> bool:
        self._budget -= items
        return items <= MAX_ITEMS and self._budget >= 0

    def name(self, module: Module, name: str, depth: int = 0):
        if name == "MISSING" and name not in module.assigns:
            return Unset("MISSING")
        key = (module.path, name)
        if key in self._names:
            return self._names[key]
        if key in self._folding or depth > MAX_DEPTH:
            return NotRead()
        self._folding.add(key)
        try:
            found = self._name(module, name, depth)
            if not (isinstance(found, NotRead) and found.why == "too large to fold"):
                self._names[key] = found
            return found
        finally:
            self._folding.discard(key)

    def _name(self, module: Module, name: str, depth: int):
        if True:
            if name in module.assigns:
                values = [self.fold(module, node, None, depth + 1) for node in module.assigns[name]]
                runtime = next((v for v in values if isinstance(v, Runtime)), None)
                if runtime:
                    return runtime
                first = values[0]
                if all(_same(first, v) for v in values[1:]):
                    return first
                return NotRead(f"{name} is assigned more than one value")
            if name in module.imports:
                imported = module.imports[name][2] or name
                others = self._imported(module, name)
                for other in others:
                    found = self.name(other, imported, depth + 1)
                    if not (type(found) is NotRead):
                        return found
                if self.root is None:
                    return NotRead(f"{name} is imported from {self.imported_from(module, name)}; pass --root to follow it")
                return NotRead(f"{name} is imported from {self.imported_from(module, name)}, which is not in the repository")
            return NotRead()


def _is_environ(node: ast.AST) -> bool:
    return isinstance(node, ast.Attribute) and node.attr == "environ"


def _finite(value: float):
    return value if math.isfinite(value) else NotRead()


def _same(a, b) -> bool:
    return type(a) is type(b) and a == b


def _binop(op: ast.operator, left, right):
    for side in (left, right):
        if isinstance(side, Runtime):
            return side
    if isinstance(left, float) and isinstance(right, float):
        try:
            if isinstance(op, ast.Add):
                return _finite(left + right)
            if isinstance(op, ast.Sub):
                return _finite(left - right)
            if isinstance(op, ast.Mult):
                return _finite(left * right)
            if isinstance(op, ast.Div):
                return _finite(left / right)
            if isinstance(op, ast.FloorDiv):
                return _finite(float(left // right))
            if isinstance(op, ast.Mod):
                return _finite(left % right)
            if isinstance(op, ast.Pow) and abs(right) <= 64 and abs(left) <= 1e6:
                return _finite(float(left ** right))
        except (ZeroDivisionError, OverflowError, ValueError, TypeError):
            return NotRead()
        return NotRead()
    if isinstance(op, ast.Add) and isinstance(left, list) and isinstance(right, list):
        return left + right if len(left) + len(right) <= MAX_ITEMS else NotRead()
    if isinstance(op, ast.Mult):
        items, count = (left, right) if isinstance(left, list) else (right, left)
        if isinstance(items, list) and isinstance(count, float) and count.is_integer() and 0 <= count * len(items) <= MAX_ITEMS:
            return items * int(count)
    return NotRead()


def numbers(value) -> list[float] | None:
    """A folded list of numbers, else None."""
    if isinstance(value, list) and all(isinstance(v, float) for v in value):
        return value
    return None


def strings(value) -> list[str] | None:
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return value
    return None
