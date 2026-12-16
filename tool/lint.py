import ast
import re
import sys
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import cast

forbidden_deps = frozenset({"harbor", "modal"})
dep_name_re = re.compile(r"^[A-Za-z0-9_.-]+")
layer_ranks: dict[str, int] = {
    "core": 1,
    "parse": 2,
    "model": 3,
    "policy": 4,
    "build": 5,
    "qa": 5,
    "runtime": 5,
    "run": 6,
    "init": 7,
    "ria": 7,
    "__init__": 8,
}
isolated_layers = frozenset({"agent"})
layer_allowed_deps: dict[str, frozenset[str]] = {
    "core": frozenset({"core"}),
    "parse": frozenset({"core", "parse"}),
    "model": frozenset({"core", "parse", "model"}),
    "policy": frozenset({"core", "parse", "model", "policy"}),
    "build": frozenset({"core", "parse", "model", "policy", "build"}),
    "qa": frozenset({"core", "parse", "model", "policy", "qa"}),
    "runtime": frozenset({"core", "parse", "model", "policy", "runtime"}),
    "run": frozenset({"core", "parse", "model", "policy", "qa", "run"}),
    "init": frozenset(
        {"core", "parse", "model", "policy", "build", "qa", "run", "init"}
    ),
    "ria": frozenset(
        {
            "core",
            "parse",
            "model",
            "policy",
            "build",
            "qa",
            "runtime",
            "run",
            "init",
            "ria",
        }
    ),
    "__init__": frozenset(
        {
            "core",
            "parse",
            "model",
            "policy",
            "build",
            "qa",
            "runtime",
            "run",
            "init",
            "ria",
        }
    ),
    "agent": frozenset({"agent"}),
}
runtime_parity_pairs: tuple[tuple[str, str], ...] = (
    ("pyproject.toml", "ria/runtime_pyproject.toml"),
    ("uv.lock", "ria/runtime_uv.lock"),
)
allowed_package_data = frozenset(
    {"py.typed", "runtime_pyproject.toml", "runtime_uv.lock"}
)


def find_import_cycles(graph: dict[str, set[str]]) -> list[str]:
    state: dict[str, int] = {}
    stack: list[str] = []
    cycles: list[str] = []
    seen_cycles: set[tuple[str, ...]] = set()

    def dfs(node: str) -> None:
        state[node] = 1
        stack.append(node)
        for nxt in sorted(graph.get(node, ())):
            if nxt not in graph:
                continue
            nxt_state = state.get(nxt, 0)
            if nxt_state == 0:
                dfs(nxt)
            elif nxt_state == 1:
                idx = stack.index(nxt)
                cyc = (*stack[idx:], nxt)
                if cyc not in seen_cycles:
                    seen_cycles.add(cyc)
                    cycles.append("import cycle: " + " -> ".join(cyc))
        _ = stack.pop()
        state[node] = 2

    for node in sorted(graph):
        if node not in state:
            dfs(node)
    return cycles


def is_allowed_layer_edge(src_layer: str, dst_layer: str) -> bool:
    allowed = layer_allowed_deps.get(src_layer)
    if allowed is None:
        return False
    return dst_layer in allowed


def is_isolated_cross_layer(src_layer: str, dst_layer: str) -> bool:
    return src_layer in isolated_layers and dst_layer != src_layer


def is_ria_module_name(name: str) -> bool:
    return name == "ria" or name.startswith("ria.")


def extract_ria_imports(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        match node:
            case ast.Import(names=aliases, lineno=lineno):
                for alias in aliases:
                    if is_ria_module_name(alias.name):
                        found.append((lineno, alias.name))
            case ast.ImportFrom(module=module, lineno=lineno):
                mod = module or ""
                if is_ria_module_name(mod):
                    found.append((lineno, mod))
            case _:
                pass
    return found


def layer_for_module(mod_name: str) -> str:
    if mod_name == "ria":
        return "__init__"
    parts = mod_name.split(".")
    return parts[1] if len(parts) > 1 else "__init__"


def is_package_init_parts(parts: list[str]) -> bool:
    return bool(parts) and parts[-1] == "__init__"


def module_name_for_path(pkg_root: Path, path: Path) -> str:
    rel = path.relative_to(pkg_root).with_suffix("")
    parts = list(rel.parts)
    if is_package_init_parts(parts):
        parts = parts[:-1]
    return ".".join(["ria", *parts]) if parts else "ria"


def check_layer_dag(root: Path) -> list[str]:
    pkg_root = root / "ria"
    if not pkg_root.is_dir():
        return ["missing ria/ package directory"]
    errors: list[str] = []
    graph: dict[str, set[str]] = {}
    for path in sorted(pkg_root.rglob("*.py")):
        mod_name = module_name_for_path(pkg_root, path)
        src_layer = layer_for_module(mod_name)
        rel_path = path.relative_to(root).as_posix()
        if src_layer not in layer_allowed_deps:
            errors.append(
                f"{rel_path}: unknown ria layer {src_layer!r}; register it in tool/lint.py"
            )
            continue
        edges = graph.setdefault(mod_name, set())
        for lineno, target in extract_ria_imports(path):
            dst_layer = layer_for_module(target)
            if target != mod_name:
                edges.add(target)
            if is_isolated_cross_layer(src_layer, dst_layer):
                errors.append(
                    f"{rel_path}:{lineno}: standalone layer {src_layer!r} cannot import {target!r}"
                )
            elif not is_allowed_layer_edge(src_layer, dst_layer):
                errors.append(
                    f"{rel_path}:{lineno}: layer violation {src_layer!r} -> {dst_layer!r} ({target})"
                )
    errors.extend(find_import_cycles(graph))
    return errors


def is_allowed_package_file(rel: Path) -> bool:
    return rel.suffix == ".py" or rel.as_posix() in allowed_package_data


def check_package_allowlist(root: Path) -> list[str]:
    pkg_dir = root / "ria"
    if not pkg_dir.is_dir():
        return ["missing ria/ package directory"]
    errors: list[str] = []
    for path in sorted(pkg_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(pkg_dir)
        if "__pycache__" in rel.parts:
            continue
        if not is_allowed_package_file(rel):
            errors.append(
                f"ria/{rel.as_posix()}: unexpected non-allowlisted file inside wheel package"
            )
    return errors


def check_runtime_lock_parity(root: Path) -> list[str]:
    errors: list[str] = []
    for src_rel, dst_rel in runtime_parity_pairs:
        src = root / src_rel
        dst = root / dst_rel
        if not src.exists():
            errors.append(f"missing {src_rel}")
            continue
        if not dst.exists():
            errors.append(f"missing {dst_rel}")
            continue
        src_bytes, dst_bytes = src.read_bytes(), dst.read_bytes()
        if src_bytes != dst_bytes:
            errors.append(
                f"{dst_rel} is out of sync with {src_rel}; copy {src_rel} to {dst_rel}"
            )
    return errors


def check_no_todo_md(root: Path) -> list[str]:
    if (root / "TODO.md").exists():
        return ["TODO.md is forbidden; track plans in gitignored PLAN.md"]
    return []


def dep_base_name(spec: str) -> str:
    matched = dep_name_re.match(spec.strip())
    if matched is None:
        return ""
    return matched.group(0).lower().replace("_", "-")


def is_forbidden_dep_spec(spec: object) -> bool:
    return isinstance(spec, str) and dep_base_name(spec) in forbidden_deps


def check_forbidden_dependencies(root: Path) -> list[str]:
    pyproject = root / "pyproject.toml"
    if not pyproject.exists():
        return ["missing pyproject.toml"]
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    project = cast(dict[str, object], data.get("project", {}))
    errors: list[str] = []
    deps = cast(list[object], project.get("dependencies", []))
    for spec in deps:
        if is_forbidden_dep_spec(spec):
            errors.append(
                f"pyproject.toml: forbidden runtime dependency {spec!r} (never depend on harbor/modal)"
            )
    opt = cast(dict[str, object], project.get("optional-dependencies", {}))
    for group, items in opt.items():
        if not isinstance(items, list):
            continue
        for spec in cast(list[object], items):
            if is_forbidden_dep_spec(spec):
                errors.append(
                    f"pyproject.toml: forbidden optional dependency {spec!r} in group {group!r}"
                )
    return errors


def check_repo(root: Path) -> list[str]:
    return [
        *check_forbidden_dependencies(root),
        *check_no_todo_md(root),
        *check_runtime_lock_parity(root),
        *check_package_allowlist(root),
        *check_layer_dag(root),
    ]


def main(argv: Sequence[str] | None = None) -> int:
    _ = argv
    root = Path(__file__).resolve().parent.parent
    errors = check_repo(root)
    for err in errors:
        print(err, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
