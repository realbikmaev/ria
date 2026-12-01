import ast
import io
import itertools
import re
import sys
import tokenize
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from ria.fs import load_toml_file

suppression_re = re.compile(
    r"(?:type|pyright|ty)\s*:\s*ignore|\bnoqa\b",
    re.IGNORECASE,
)
sp_re = re.compile(r"\bsp\b|systematic_prompting", re.IGNORECASE)
dep_name_re = re.compile(r"[A-Za-z0-9._-]+")
forbidden_deps = frozenset({"harbor", "modal"})
min_dunder_len = 5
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


def is_dunder(name: str) -> bool:
    return len(name) >= min_dunder_len and name.startswith("__") and name.endswith("__")


def is_string_literal(node: ast.AST) -> bool:
    match node:
        case ast.JoinedStr() | ast.Constant(value=str()):
            return True
        case _:
            return False


def is_private_attr_call(node: ast.AST | None) -> bool:
    match node:
        case ast.Call(func=ast.Name(id="PrivateAttr")):
            return True
        case ast.Call(func=ast.Attribute(attr="PrivateAttr")):
            return True
        case _:
            return False


def check_identifier(
    name: str,
    *,
    path: Path,
    line: int,
    allow_discard: bool = False,
    allow_private_attr: bool = False,
) -> list[violation]:
    if is_dunder(name) or (allow_discard and name == "_"):
        return []
    found: list[violation] = []
    if name.startswith("_") and not allow_private_attr:
        found.append(
            violation(path, line, "leading-underscore", f"private-prefix name {name!r}")
        )
    if any(ch.isupper() for ch in name):
        found.append(
            violation(path, line, "uppercase-name", f"non-lowercase name {name!r}")
        )
    return found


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
        if prev.kind == "str" and curr.kind == "str":
            found.append(
                violation(
                    path,
                    curr.line,
                    "implicit-string-concat",
                    "use triple-quoted multiline strings instead of adjacent string literals",
                )
            )
    return found


def collect_private_attr_targets(tree: ast.AST) -> set[int]:
    return {
        id(node.target)
        for node in ast.walk(tree)
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and is_private_attr_call(node.value)
    }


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
                    "obsolete __future__ import on Python >=3.12",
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
            return check_identifier(name, path=path, line=node.lineno)
        case ast.arg(arg=arg):
            return check_identifier(
                arg, path=path, line=node.lineno, allow_discard=True
            )
        case ast.ExceptHandler(name=str(name)):
            return check_identifier(
                name, path=path, line=node.lineno, allow_discard=True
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
            return check_identifier(attr, path=path, line=node.lineno)
        case _:
            return []


def check_ast(source: str, path: Path) -> list[violation]:
    tree = ast.parse(source, filename=str(path))
    private_attr_targets = collect_private_attr_targets(tree)
    found: list[violation] = []
    for node in ast.walk(tree):
        found.extend(
            check_ast_node(node, path=path, private_attr_targets=private_attr_targets)
        )
    return found


def check_source(source: str, path: Path) -> list[violation]:
    found = check_tokens(source, path)
    found.extend(check_ast(source, path))
    return sorted(found, key=lambda item: (item.line, item.rule, item.detail))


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


def check_pyproject(path: Path) -> list[violation]:
    if not path.is_file():
        return []
    data = load_toml_file(path)
    project = cast(dict[str, object], data.get("project", {}))
    found: list[violation] = []
    for dep in extract_pyproject_deps(project):
        matched = dep_name_re.match(dep.strip())
        if matched and matched.group(0).lower() in forbidden_deps:
            found.append(
                violation(
                    path,
                    1,
                    "forbidden-dep",
                    f"ria must not depend on {matched.group(0)!r}",
                )
            )
    return found


def check_test_sp_examples(source: str, path: Path) -> list[violation]:
    return [
        violation(
            path,
            lineno,
            "non-sdpa-example",
            "use Blackwell SDPA examples in tests, never SP",
        )
        for lineno, line in enumerate(source.splitlines(), 1)
        if sp_re.search(line)
    ]


def check_repo(root: Path) -> list[violation]:
    found: list[violation] = []
    todo_md = root / "TODO.md"
    if todo_md.exists():
        found.append(
            violation(
                todo_md, 1, "forbidden-file", "use gitignored PLAN.md, not TODO.md"
            )
        )
    found.extend(check_pyproject(root / "pyproject.toml"))

    for dirname in ("ria", "test"):
        folder = root / dirname
        if not folder.is_dir():
            continue
        for py_file in sorted(folder.rglob("*.py")):
            source = py_file.read_text(encoding="utf-8")
            found.extend(check_source(source, py_file))
            if dirname == "test":
                found.extend(check_test_sp_examples(source, py_file))

    return sorted(
        found, key=lambda item: (str(item.path), item.line, item.rule, item.detail)
    )


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    root = Path(args[0]).resolve() if args else Path.cwd().resolve()
    violations = check_repo(root)
    if violations:
        for item in violations:
            print(item.format(root), file=sys.stderr)
        print(f"slop: {len(violations)} violation(s)", file=sys.stderr)
        return 1
    print("slop: 0 violations")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
