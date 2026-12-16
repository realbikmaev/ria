import ast
import io
import itertools
import os
import re
import stat
import sys
import tokenize
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast, final

from ria.fs import max_metadata_file_bytes, open_dir_checked, read_regular_text

suppression_re = re.compile(
    r"(?:type|pyright|ty)\s*:\s*ignore|\bnoqa\b",
    re.IGNORECASE,
)
dep_name_re = re.compile(r"[A-Za-z0-9._-]+")
forbidden_deps = frozenset({"harbor", "modal"})
min_dunder_len = 5
max_py_file_bytes = 1024 * 1024
max_repo_py_files = 2_000
max_repo_py_bytes = 32 * 1024 * 1024
max_repo_dirs = 500
max_repo_depth = 16
max_repo_entries = 20_000
skip_tokens = frozenset(
    {
        tokenize.ENCODING,
        tokenize.NL,
        tokenize.NEWLINE,
        tokenize.INDENT,
        tokenize.DEDENT,
        tokenize.COMMENT,
        tokenize.ENDMARKER,
    }
)


@dataclass(frozen=True, slots=True)
class violation:
    path: Path
    line: int
    rule: str
    detail: str

    def format(self, root: Path) -> str:
        rel = (
            self.path.relative_to(root) if self.path.is_relative_to(root) else self.path
        )
        return f"{rel}:{self.line}: [{self.rule}] {self.detail}"


@dataclass(frozen=True, slots=True)
class token_unit:
    kind: Literal["str", "other"]
    line: int


def report_violations(violations: list[violation], root: Path) -> int:
    if not violations:
        print("slop: 0 violations")
        return 0
    for item in violations:
        print(item.format(root), file=sys.stderr)
    print(f"slop: {len(violations)} violation(s)", file=sys.stderr)
    return 1


def check_test_sp_examples(source: str, path: Path) -> list[violation]:
    _ = (source, path)
    return []


def is_disallowed_private_name(name: str, *, allow_private_attr: bool) -> bool:
    return name.startswith("_") and not allow_private_attr


def is_dunder(name: str) -> bool:
    return len(name) >= min_dunder_len and name.startswith("__") and name.endswith("__")


def is_exempt_identifier(name: str, *, allow_discard: bool) -> bool:
    return is_dunder(name) or (allow_discard and name == "_")


def check_identifier(
    name: str,
    *,
    path: Path,
    line: int,
    allow_discard: bool = False,
    allow_private_attr: bool = False,
) -> list[violation]:
    if is_exempt_identifier(name, allow_discard=allow_discard):
        return []
    found: list[violation] = []
    if is_disallowed_private_name(name, allow_private_attr=allow_private_attr):
        found.append(
            violation(
                path,
                line,
                "leading-underscore",
                f"private-prefix name {name!r}",
            )
        )
    if any(ch.isupper() for ch in name):
        found.append(
            violation(
                path,
                line,
                "uppercase-name",
                f"non-lowercase name {name!r}",
            )
        )
    return found


def is_string_literal(node: ast.AST) -> bool:
    match node:
        case ast.JoinedStr() | ast.Constant(value=str()):
            return True
        case _:
            return False


def check_ast_node(
    node: ast.AST,
    *,
    path: Path,
    private_attr_targets: set[int],
) -> list[violation]:
    match node:
        case ast.ImportFrom(module="__future__"):
            return [
                violation(
                    path,
                    node.lineno,
                    "future-import",
                    "obsolete __future__ import on Python >=3.14",
                )
            ]
        case ast.BinOp(op=ast.Add(), left=left, right=right) if is_string_literal(
            left
        ) and is_string_literal(right):
            return [
                violation(
                    path,
                    node.lineno,
                    "string-literal-plus",
                    "use triple-quoted multiline strings instead of '+' on string literals",
                )
            ]
        case (
            ast.ClassDef(name=name)
            | ast.FunctionDef(name=name)
            | ast.AsyncFunctionDef(name=name)
        ):
            return check_identifier(
                name,
                path=path,
                line=node.lineno,
            )
        case ast.arg(arg=arg):
            return check_identifier(
                arg,
                path=path,
                line=node.lineno,
                allow_discard=True,
            )
        case ast.ExceptHandler(name=str(name)):
            return check_identifier(
                name,
                path=path,
                line=node.lineno,
                allow_discard=True,
            )
        case ast.Name(id=name, ctx=ast.Store()):
            return check_identifier(
                name,
                path=path,
                line=node.lineno,
                allow_discard=True,
                allow_private_attr=id(node) in private_attr_targets,
            )
        case ast.Attribute(attr=attr, ctx=ast.Store()):
            return check_identifier(
                attr,
                path=path,
                line=node.lineno,
            )
        case _:
            return []


def is_private_attr_call(node: ast.AST | None) -> bool:
    match node:
        case ast.Call(func=ast.Name(id="PrivateAttr")):
            return True
        case ast.Call(func=ast.Attribute(attr="PrivateAttr")):
            return True
        case _:
            return False


def collect_private_attr_targets(tree: ast.AST) -> set[int]:
    return {
        id(node.target)
        for node in ast.walk(tree)
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and is_private_attr_call(node.value)
    }


def check_ast(source: str, path: Path) -> list[violation]:
    tree = ast.parse(source, filename=str(path))
    private_attr_targets = collect_private_attr_targets(tree)
    found: list[violation] = []
    for node in ast.walk(tree):
        found.extend(
            check_ast_node(
                node,
                path=path,
                private_attr_targets=private_attr_targets,
            )
        )
    return found


def are_adjacent_string_tokens(prev: token_unit, curr: token_unit) -> bool:
    return prev.kind == "str" and curr.kind == "str"


def consume_fstring(tokens: list[tokenize.TokenInfo], start_idx: int) -> int:
    depth = 1
    idx = start_idx + 1
    while idx < len(tokens) and depth > 0:
        match tokens[idx].type:
            case tokenize.FSTRING_START:
                depth += 1
            case tokenize.FSTRING_END:
                depth -= 1
            case _:
                pass
        idx += 1
    return idx


def check_tokens(source: str, path: Path) -> list[violation]:
    found: list[violation] = []
    tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    units: list[token_unit] = []
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        match tok.type:
            case tokenize.COMMENT if suppression_re.search(tok.string):
                found.append(
                    violation(
                        path,
                        tok.start[0],
                        "suppression-comment",
                        f"banned suppression comment {tok.string.strip()!r}",
                    )
                )
                idx += 1
            case kind if kind in skip_tokens:
                idx += 1
            case tokenize.FSTRING_START:
                units.append(token_unit("str", tok.start[0]))
                idx = consume_fstring(tokens, idx)
            case tokenize.STRING:
                units.append(token_unit("str", tok.start[0]))
                idx += 1
            case _:
                units.append(token_unit("other", tok.start[0]))
                idx += 1

    for prev, curr in itertools.pairwise(units):
        if are_adjacent_string_tokens(prev, curr):
            found.append(
                violation(
                    path,
                    curr.line,
                    "implicit-string-concat",
                    "use triple-quoted multiline strings instead of adjacent string literals",
                )
            )
    return found


def check_source(source: str, path: Path) -> list[violation]:
    found = check_tokens(source, path)
    found.extend(check_ast(source, path))
    return sorted(found, key=lambda item: (item.line, item.rule, item.detail))


def read_sorted_dir_names(dir_fd: int, budget: repo_scan_budget) -> list[str]:
    names: list[str] = []
    with os.scandir(dir_fd) as scanner:
        for entry in scanner:
            budget.entries += 1
            if budget.entries > max_repo_entries:
                raise ValueError(
                    f"slop check exceeds directory entry cap ({max_repo_entries})"
                )
            names.append(entry.name)
    names.sort()
    return names


def scan_python_folder(
    root_fd: int,
    root: Path,
    dirname: str,
    budget: repo_scan_budget,
) -> list[violation]:
    folder = root / dirname
    try:
        folder_st = os.stat(
            dirname,
            dir_fd=root_fd,
            follow_symlinks=False,
        )
    except FileNotFoundError:
        return []
    if stat.S_ISLNK(folder_st.st_mode):
        raise ValueError(f"symlink refused in slop check: {folder}")
    if not stat.S_ISDIR(folder_st.st_mode):
        return []

    found: list[violation] = []
    start_fd = open_dir_checked(
        dirname,
        label=str(folder),
        context="slop check",
        dir_fd=root_fd,
    )
    stack: list[tuple[int, Path, int]] = [(start_fd, folder, 0)]
    try:
        while stack:
            cur_fd, cur_path, depth = stack.pop()
            subdirs: list[tuple[int, Path, int]] = []
            try:
                names = read_sorted_dir_names(cur_fd, budget)
                for name in names:
                    child_path = cur_path / name
                    entry_st = os.stat(
                        name,
                        dir_fd=cur_fd,
                        follow_symlinks=False,
                    )
                    match stat.S_IFMT(entry_st.st_mode):
                        case stat.S_IFLNK:
                            raise ValueError(
                                f"symlink refused in slop check: {child_path}"
                            )
                        case stat.S_IFDIR:
                            next_depth = depth + 1
                            if next_depth > max_repo_depth:
                                raise ValueError(
                                    f"slop check exceeds max_depth ({max_repo_depth})"
                                )
                            budget.dirs += 1
                            if budget.dirs > max_repo_dirs:
                                raise ValueError(
                                    f"slop check exceeds max_dirs ({max_repo_dirs})"
                                )
                            child_fd = open_dir_checked(
                                name,
                                label=str(child_path),
                                context="slop check",
                                dir_fd=cur_fd,
                            )
                            subdirs.append((child_fd, child_path, next_depth))
                        case stat.S_IFREG:
                            if not name.endswith(".py"):
                                continue
                            budget.files += 1
                            if budget.files > max_repo_py_files:
                                raise ValueError(
                                    f"slop check exceeds max_files ({max_repo_py_files})"
                                )
                            remaining = max_repo_py_bytes - budget.bytes_read
                            file_cap = min(max_py_file_bytes, remaining)
                            source = read_regular_text(
                                name,
                                max_bytes=file_cap,
                                label=str(child_path),
                                context="python source",
                                dir_fd=cur_fd,
                            )
                            budget.bytes_read += len(source.encode("utf-8"))
                            found.extend(check_source(source, child_path))
                            if dirname == "test":
                                found.extend(check_test_sp_examples(source, child_path))
                        case _:
                            raise ValueError(
                                f"special file refused in slop check: {child_path}"
                            )
                stack.extend(reversed(subdirs))
                subdirs.clear()
            finally:
                for sub_fd, _, _ in subdirs:
                    os.close(sub_fd)
                os.close(cur_fd)
    finally:
        for leftover_fd, _, _ in stack:
            os.close(leftover_fd)
    return found


@final
class repo_scan_budget:
    __slots__ = ("bytes_read", "dirs", "entries", "files")

    def __init__(self) -> None:
        self.files: int = 0
        self.bytes_read: int = 0
        self.dirs: int = 0
        self.entries: int = 0


def match_forbidden_dep(dep: str) -> str | None:
    matched = dep_name_re.match(dep.strip())
    if matched is None:
        return None
    name = matched.group(0)
    return name if name.lower() in forbidden_deps else None


def extract_pyproject_deps(project: dict[str, object]) -> list[str]:
    deps: list[str] = []
    raw_deps = project.get("dependencies", [])
    if isinstance(raw_deps, list):
        deps.extend(str(item) for item in cast(list[object], raw_deps))
    raw_opt = project.get("optional-dependencies", {})
    if isinstance(raw_opt, dict):
        for group in cast(dict[object, object], raw_opt).values():
            if isinstance(group, list):
                deps.extend(str(item) for item in cast(list[object], group))
    return deps


def check_pyproject(path: Path, *, dir_fd: int | None = None) -> list[violation]:
    target = path.name if dir_fd is not None else path
    try:
        st = os.stat(
            target,
            dir_fd=dir_fd,
            follow_symlinks=False,
        )
    except FileNotFoundError:
        return []
    if stat.S_ISLNK(st.st_mode):
        raise ValueError(f"symlink refused in slop check: {path}")
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"special file refused in slop check: {path}")
    text = read_regular_text(
        target,
        max_bytes=max_metadata_file_bytes,
        label=str(path),
        context="pyproject.toml",
        dir_fd=dir_fd,
    )
    data = cast(dict[str, object], tomllib.loads(text))
    project = cast(dict[str, object], data.get("project", {}))
    found: list[violation] = []
    for dep in extract_pyproject_deps(project):
        forbidden = match_forbidden_dep(dep)
        if forbidden is not None:
            found.append(
                violation(
                    path,
                    1,
                    "forbidden-dep",
                    f"ria must not depend on {forbidden!r}",
                )
            )
    return found


def check_repo(root: Path) -> list[violation]:
    root_fd = open_dir_checked(
        root,
        label=str(root),
        context="slop root",
    )
    try:
        found: list[violation] = []
        todo_md = root / "TODO.md"
        try:
            _ = os.stat(
                "TODO.md",
                dir_fd=root_fd,
                follow_symlinks=False,
            )
            found.append(
                violation(
                    todo_md,
                    1,
                    "forbidden-file",
                    "use gitignored PLAN.md, not TODO.md",
                )
            )
        except FileNotFoundError:
            pass
        found.extend(check_pyproject(root / "pyproject.toml", dir_fd=root_fd))

        budget = repo_scan_budget()
        for dirname in ("ria", "test", "tools"):
            found.extend(
                scan_python_folder(
                    root_fd,
                    root,
                    dirname,
                    budget,
                )
            )

        return sorted(
            found, key=lambda item: (str(item.path), item.line, item.rule, item.detail)
        )
    finally:
        os.close(root_fd)


def resolve_slop_root(argv: list[str] | None) -> Path:
    args = sys.argv[1:] if argv is None else argv
    return Path(args[0]).resolve() if args else Path.cwd().resolve()


def main(argv: list[str] | None = None) -> int:
    root = resolve_slop_root(argv)
    violations = check_repo(root)
    return report_violations(violations, root)


if __name__ == "__main__":
    raise SystemExit(main())
