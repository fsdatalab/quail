"""Verify internal Python imports across source, test, demo, and experiment trees."""

from __future__ import annotations

import ast
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCAN_DIRS = ("quail", "tests", "experiments", "demos", "bench", "calibrate", "tools")
INTERNAL_PACKAGES = frozenset(
    {"quail", "bench", "calibrate", "experiments", "demos", "tools"}
)


def _resolve_module(root: Path, module: str) -> Path | None:
    parts = module.split(".")
    package_dir = root.joinpath(*parts)
    package_init = package_dir / "__init__.py"
    if package_init.is_file():
        return package_init
    module_file = root.joinpath(*parts[:-1], f"{parts[-1]}.py")
    if module_file.is_file():
        return module_file
    if package_dir.is_dir() and any(package_dir.glob("*.py")):
        return package_dir
    return None


def _module_name(root: Path, path: Path) -> str | None:
    try:
        relative = path.resolve().relative_to(root.resolve())
    except ValueError:
        return None
    if not relative.parts or relative.parts[0] not in INTERNAL_PACKAGES:
        return None
    parts = list(relative.with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _resolve_relative(
    root: Path, file_path: Path, module: str | None, level: int
) -> str | None:
    current = _module_name(root, file_path)
    if current is None:
        return None
    parts = current.split(".")
    base = parts if file_path.name == "__init__.py" else parts[:-1]
    up = level - 1
    if up > len(base):
        return None
    prefix = base[: len(base) - up] if up else base
    if module:
        return ".".join([*prefix, module])
    return ".".join(prefix)


def _collect_bindings(
    statements: list[ast.stmt],
    root: Path,
    module_path: Path,
    names: set[str],
    star_targets: list[str],
    dynamic: list[bool],
) -> None:
    for node in statements:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
            if node.name == "__getattr__":
                dynamic.append(True)
        elif isinstance(node, ast.ClassDef):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                for sub in ast.walk(target):
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                        names.add(sub.id)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            for sub in ast.walk(node.target):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                    names.add(sub.id)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    target = (
                        _resolve_relative(root, module_path, node.module, node.level)
                        if node.level
                        else node.module
                    )
                    if target:
                        star_targets.append(target)
                else:
                    names.add(alias.asname or alias.name)
        elif isinstance(
            node,
            (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith),
        ):
            _collect_bindings(
                node.body, root, module_path, names, star_targets, dynamic
            )
            _collect_bindings(
                getattr(node, "orelse", []),
                root,
                module_path,
                names,
                star_targets,
                dynamic,
            )
        elif isinstance(node, (ast.Try, ast.TryStar)):
            _collect_bindings(
                node.body, root, module_path, names, star_targets, dynamic
            )
            for handler in node.handlers:
                if handler.name:
                    names.add(handler.name)
                _collect_bindings(
                    handler.body, root, module_path, names, star_targets, dynamic
                )
            _collect_bindings(
                node.orelse, root, module_path, names, star_targets, dynamic
            )
            _collect_bindings(
                node.finalbody, root, module_path, names, star_targets, dynamic
            )


def _exports_resolver(root: Path):
    @lru_cache(maxsize=None)
    def module_exports(
        module: str, seen: frozenset[str] = frozenset()
    ) -> tuple[frozenset[str], bool]:
        resolved = _resolve_module(root, module)
        if resolved is None or resolved.is_dir() or module in seen:
            return frozenset(), False
        tree = ast.parse(resolved.read_text(encoding="utf-8"), filename=str(resolved))
        names: set[str] = set()
        star_targets: list[str] = []
        dynamic: list[bool] = []
        _collect_bindings(tree.body, root, resolved, names, star_targets, dynamic)
        is_dynamic = bool(dynamic)
        for target in star_targets:
            if target.split(".")[0] in INTERNAL_PACKAGES:
                sub_names, sub_dynamic = module_exports(target, seen | {module})
                names.update(sub_names)
                is_dynamic = is_dynamic or sub_dynamic
            else:
                is_dynamic = True
        return frozenset(names), is_dynamic

    return module_exports


def find_broken_imports(
    root: Path, paths: tuple[Path, ...] | list[Path]
) -> list[str]:
    """Return formatted errors for every unresolved internal Python import."""
    module_exports = _exports_resolver(root)
    findings: list[str] = []
    for file_path in paths:
        tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
        try:
            display = file_path.resolve().relative_to(root.resolve())
        except ValueError:
            display = file_path
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] not in INTERNAL_PACKAGES:
                        continue
                    if _resolve_module(root, alias.name) is None:
                        findings.append(
                            f"{display}:{node.lineno}: missing module '{alias.name}' "
                            "(update the import or delete the stale file)"
                        )
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    target = _resolve_relative(root, file_path, node.module, node.level)
                    if target is None:
                        continue
                else:
                    target = node.module
                    if not target or target.split(".")[0] not in INTERNAL_PACKAGES:
                        continue
                if _resolve_module(root, target) is None:
                    findings.append(
                        f"{display}:{node.lineno}: missing module '{target}' "
                        "(update the import or delete the stale file)"
                    )
                    continue
                exports, is_dynamic = module_exports(target)
                if is_dynamic:
                    continue
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    if alias.name in exports:
                        continue
                    if _resolve_module(root, f"{target}.{alias.name}") is not None:
                        continue
                    findings.append(
                        f"{display}:{node.lineno}: '{target}' does not define "
                        f"'{alias.name}' (update the import or delete the stale file)"
                    )
    return findings


def test_every_internal_python_import_resolves_across_the_repository():
    files = [
        path
        for directory in SCAN_DIRS
        if (ROOT / directory).exists()
        for path in sorted((ROOT / directory).rglob("*.py"))
    ]
    findings = find_broken_imports(ROOT, files)
    assert findings == [], "\n".join(findings)


def test_function_local_broken_module_and_symbol_imports_are_reported(tmp_path):
    (tmp_path / "quail").mkdir()
    (tmp_path / "quail" / "__init__.py").write_text("from .core import keep\n")
    (tmp_path / "quail" / "core.py").write_text("def keep():\n    return 1\n")
    (tmp_path / "tests").mkdir()
    sample = tmp_path / "tests" / "test_gpu_case.py"
    sample.write_text(
        "def _run():\n"
        "    from quail.core import keep, removed_helper\n"
        "    from quail.deleted_module import gone\n"
        "    return keep, removed_helper, gone\n"
    )
    findings = find_broken_imports(tmp_path, [sample])
    assert findings == [
        "tests/test_gpu_case.py:2: 'quail.core' does not define 'removed_helper' "
        "(update the import or delete the stale file)",
        "tests/test_gpu_case.py:3: missing module 'quail.deleted_module' "
        "(update the import or delete the stale file)",
    ]
