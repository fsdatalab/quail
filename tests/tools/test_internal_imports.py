"""Every import of this repository's own modules resolves, checked without running it.

A function-local import in a GPU test, an experiment, or a demo runs
only on a GPU, so CPU tests never notice when a refactor removes its
target. The check parses every file and resolves each import of a
module the repository holds: a package at the root, ``helpers`` and
the other modules under ``tests``, and a test's sibling modules.
"""

from __future__ import annotations

import ast
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCAN_DIRS = ("quail", "tests", "experiments", "demos", "bench", "calibrate", "tools")
MODULE_ATTRIBUTES = frozenset({
    "__name__", "__doc__", "__file__", "__path__", "__package__", "__spec__",
    "__loader__", "__builtins__", "__dict__"})
IMPORT_ERRORS = frozenset({"ImportError", "ModuleNotFoundError", "Exception"})
FIX = "(update the import or delete the stale file)"


def _roots(root: Path, file: Path) -> list[Path]:
    """The folders a file's imports are found in: pytest adds the last two."""
    tests = root / "tests"
    own = [file.parent] if tests in file.resolve().parents else []
    return [root, tests, *own]


def _resolve(roots: list[Path], module: str) -> Path | None:
    """Return the file or the namespace folder a dotted module name means."""
    parts = module.split(".")
    for root in roots:
        folder = root.joinpath(*parts)
        for found in (folder / "__init__.py", folder.with_suffix(".py")):
            if found.is_file():
                return found
        if folder.is_dir() and next(folder.rglob("*.py"), None) is not None:
            return folder
    return None


def _is_type_checking(test: ast.expr) -> bool:
    return getattr(test, "id", getattr(test, "attr", None)) == "TYPE_CHECKING"


def _bind(statements, names: set, stars: list) -> None:
    """Collect the names module-level statements bind when the module runs."""
    for node in statements:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Import):
            names.update(alias.asname or alias.name.split(".")[0]
                         for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            stars.extend(node for alias in node.names if alias.name == "*")
            names.update(alias.asname or alias.name for alias in node.names
                         if alias.name != "*")
        elif isinstance(node, ast.If) and _is_type_checking(node.test):
            _bind(node.orelse, names, stars)
        elif not (isinstance(node, ast.AnnAssign) and node.value is None):
            for child in ast.iter_child_nodes(node):
                if isinstance(child, ast.stmt):
                    _bind([child], names, stars)
                elif isinstance(child, (ast.ExceptHandler, ast.match_case)):
                    names.update(
                        found.name for found in ast.walk(
                            getattr(child, "pattern", child))
                        if isinstance(found, (ast.ExceptHandler, ast.MatchAs,
                                              ast.MatchStar)) and found.name)
                    _bind(child.body, names, stars)
                else:
                    names.update(found.id for found in ast.walk(child)
                                 if isinstance(found, ast.Name)
                                 and isinstance(found.ctx, ast.Store))


def _relative(root: Path, file: Path, module: str | None, level: int) -> str | None:
    """Return the absolute name of a relative import, or None beyond the top package."""
    base = list(file.resolve().relative_to(root.resolve()).parts[:-1])
    if level - 1 >= len(base):
        return None
    prefix = base[:len(base) - (level - 1)]
    return ".".join([*prefix, module] if module else prefix)


def _exports(root: Path):
    @cache
    def exports(file: Path) -> tuple[frozenset, frozenset, bool]:
        """Return what a module file defines.

        Returns:
            Its names, the names a star import of it gives, and whether
            it holds names the check cannot list.
        """
        try:
            tree = ast.parse(file.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            return frozenset(), frozenset(), True
        names, stars = set(MODULE_ATTRIBUTES), []
        _bind(tree.body, names, stars)
        names.update(name for node in ast.walk(tree)
                     if isinstance(node, ast.Global) for name in node.names)
        dynamic = "__getattr__" in names
        for star in stars:
            target = (_relative(root, file, star.module, star.level)
                      if star.level else star.module)
            found = target and _resolve(_roots(root, file), target)
            if not found or found.is_dir():
                dynamic = True
                continue
            _, starred, unknown = exports(found)
            names |= starred
            dynamic = dynamic or unknown
        listed = [node.value for node in tree.body
                  if isinstance(node, ast.Assign)
                  and any(getattr(target, "id", None) == "__all__"
                          for target in node.targets)]
        if listed and isinstance(listed[-1], (ast.List, ast.Tuple)):
            starred = {item.value for item in listed[-1].elts
                       if isinstance(item, ast.Constant)}
        else:
            starred = {name for name in names if not name.startswith("_")}
        return frozenset(names), frozenset(starred), dynamic

    return exports


def _imports(node: ast.AST, optional: bool = False):
    """Yield each import under a node, and whether an except clause covers it."""
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        yield node, optional
        return
    caught = isinstance(node, ast.Try) and any(
        handler.type is None or any(
            getattr(found, "id", getattr(found, "attr", None)) in IMPORT_ERRORS
            for found in ast.walk(handler.type))
        for handler in node.handlers)
    for field, value in ast.iter_fields(node):
        for child in value if isinstance(value, list) else [value]:
            if isinstance(child, ast.AST):
                yield from _imports(child, optional or (caught and field == "body"))


def find_broken_imports(root: Path, paths) -> list[str]:
    """Return one line per import of a repository module that does not resolve.

    An import of a module no root holds is another project's and is
    skipped, as is an import inside a ``try`` that catches ImportError.

    Args:
        root: The repository root.
        paths: The Python files to check.
    """
    exports = _exports(root)
    findings = []
    for file in paths:
        display = file.resolve().relative_to(root.resolve())
        try:
            tree = ast.parse(file.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError) as error:
            findings.append(f"{display}: does not parse ({type(error).__name__})")
            continue
        roots, found = _roots(root, file), []
        for node, optional in _imports(tree):
            if optional:
                continue
            if isinstance(node, ast.Import):
                found.extend(
                    (node.lineno, f"missing module '{alias.name}' {FIX}")
                    for alias in node.names
                    if _resolve(roots, alias.name.split(".")[0])
                    and not _resolve(roots, alias.name))
                continue
            target = (_relative(root, file, node.module, node.level)
                      if node.level else node.module)
            if target is None:
                found.append((node.lineno, "relative import beyond the top package"))
                continue
            if not _resolve(roots, target.split(".")[0]):
                continue
            module = _resolve(roots, target)
            if module is None:
                found.append((node.lineno, f"missing module '{target}' {FIX}"))
                continue
            names, _, dynamic = ((frozenset(), frozenset(), False)
                                 if module.is_dir() else exports(module))
            found.extend(
                (node.lineno, f"'{target}' does not define '{alias.name}' {FIX}")
                for alias in node.names
                if not dynamic and alias.name != "*" and alias.name not in names
                and not _resolve(roots, f"{target}.{alias.name}"))
        findings.extend(f"{display}:{line}: {text}" for line, text in sorted(found))
    return findings


def test_every_internal_python_import_resolves_across_the_repository():
    files = [path for directory in SCAN_DIRS
             for path in sorted((ROOT / directory).rglob("*.py"))]
    findings = find_broken_imports(ROOT, files)
    assert findings == [], "\n".join(findings)


def _tree(root: Path, files: dict[str, str]) -> list[Path]:
    """Write files by relative path and return the ones under tests/."""
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    return sorted(root.glob("tests/**/*.py"))


STALE_TEXT = """\
def _run():
    from quail.core import keep, removed_helper
    from quail.deleted_module import gone
    from helpers.fakes import fake, removed_fake
    from helpers.deleted import gone
    from test_sibling import shared, removed
    import torch
"""
BINDINGS_TEXT = """\
type Alias = int
for index in range(2):
    pass
with open(__file__) as handle:
    pass
if (found := 1):
    pass
match found:
    case captured:
        pass
def _set():
    global late
    late = 1
"""
VALID_TEXT = """\
from quail.core import Alias, index, handle, found, captured, late
from quail.core import __file__
from quail.space import inner
try:
    from quail.optional import thing
except ImportError:
    thing = None
"""


def test_a_function_local_import_of_a_removed_module_or_name_is_reported(tmp_path):
    paths = _tree(tmp_path, {
        "quail/__init__.py": "from .core import keep\n",
        "quail/core.py": "def keep():\n    return 1\n",
        "tests/helpers/fakes.py": "def fake():\n    return 1\n",
        "tests/gpu/test_case.py": STALE_TEXT,
        "tests/gpu/test_sibling.py": "shared = 1\n",
    })
    case = "tests/gpu/test_case.py"
    assert find_broken_imports(tmp_path, paths) == [
        f"{case}:2: 'quail.core' does not define 'removed_helper' {FIX}",
        f"{case}:3: missing module 'quail.deleted_module' {FIX}",
        f"{case}:4: 'helpers.fakes' does not define 'removed_fake' {FIX}",
        f"{case}:5: missing module 'helpers.deleted' {FIX}",
        f"{case}:6: 'test_sibling' does not define 'removed' {FIX}",
    ]


def test_a_name_a_module_binds_in_any_statement_resolves(tmp_path):
    paths = _tree(tmp_path, {
        "quail/core.py": BINDINGS_TEXT,
        "quail/space/inner/leaf.py": "value = 1\n",
        "tests/test_case.py": VALID_TEXT,
    })
    assert find_broken_imports(tmp_path, paths) == []


def test_a_name_a_module_does_not_bind_at_run_time_is_reported(tmp_path):
    paths = _tree(tmp_path, {
        "quail/__init__.py": "from .core import *\n",
        "quail/core.py": '__all__ = ["keep"]\nkeep = _private = 1\nimport os\n',
        "quail/typed.py": (
            "from typing import TYPE_CHECKING\ncount: int\n"
            "if TYPE_CHECKING:\n    from quail.core import keep\n"),
        "tests/test_case.py": (
            "from quail.typed import keep\n"
            "from quail.typed import count\n"
            "from quail import keep, _private, os\n"),
        "quail/sub.py": "from ... import core\n",
        "tests/test_broken.py": "def f(:\n",
    })
    assert find_broken_imports(tmp_path, [*paths, tmp_path / "quail/sub.py"]) == [
        "tests/test_broken.py: does not parse (SyntaxError)",
        f"tests/test_case.py:1: 'quail.typed' does not define 'keep' {FIX}",
        f"tests/test_case.py:2: 'quail.typed' does not define 'count' {FIX}",
        f"tests/test_case.py:3: 'quail' does not define '_private' {FIX}",
        f"tests/test_case.py:3: 'quail' does not define 'os' {FIX}",
        "quail/sub.py:1: relative import beyond the top package",
    ]
