import ast
import io
import itertools
import re
import sys
import tokenize
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import cast

suppression_re = re.compile(
    r"(?:type|pyright|ty)\s*:\s*ignore|\bnoqa\b",
    re.IGNORECASE,
)
sp_re = re.compile(r"\bsp\b|systematic_prompting", re.IGNORECASE)
dep_name_re = re.compile(r"^[A-Za-z0-9._-]+")
forbidden_deps = frozenset({"harbor", "modal"})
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


@dataclass(frozen=True)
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


def is_dunder(name: str) -> bool:
    return len(name) > 4 and name.startswith("__") and name.endswith("__")


def is_string_literal(node: ast.AST) -> bool:
    return isinstance(node, ast.JoinedStr) or (
        isinstance(node, ast.Constant) and isinstance(node.value, str)
    )


def is_private_attr_call(node: ast.AST | None) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if isinstance(func, ast.Name):
        return func.id == "PrivateAttr"
    if isinstance(func, ast.Attribute):
        return func.attr == "PrivateAttr"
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


def check_tokens(source: str, path: Path) -> list[violation]:
    found: list[violation] = []
    tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    units: list[tuple[str, int]] = []
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok.type == tokenize.COMMENT and suppression_re.search(tok.string):
            found.append(
                violation(
                    path,
                    tok.start[0],
                    "suppression-comment",
                    f"banned suppression comment {tok.string.strip()!r}",
                )
            )
            idx += 1
            continue
        if tok.type in skip_tokens:
            idx += 1
            continue
        if tok.type == tokenize.FSTRING_START:
            depth = 1
            start_line = tok.start[0]
            idx += 1
            while idx < len(tokens) and depth > 0:
                if tokens[idx].type == tokenize.FSTRING_START:
                    depth += 1
                elif tokens[idx].type == tokenize.FSTRING_END:
                    depth -= 1
                idx += 1
            units.append(("str", start_line))
            continue
        if tok.type == tokenize.STRING:
            units.append(("str", tok.start[0]))
            idx += 1
            continue
        units.append(("other", tok.start[0]))
        idx += 1

    for prev, curr in itertools.pairwise(units):
        if prev[0] == "str" and curr[0] == "str":
            found.append(
                violation(
                    path,
                    curr[1],
                    "implicit-string-concat",
                    "use triple-quoted multiline strings instead of adjacent string literals",
                )
            )
    return found


def check_ast(source: str, path: Path) -> list[violation]:
    tree = ast.parse(source, filename=str(path))
    found: list[violation] = []
    private_attr_targets: set[int] = set()

    for node in ast.walk(tree):
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and is_private_attr_call(node.value)
        ):
            private_attr_targets.add(id(node.target))

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            found.append(
                violation(
                    path,
                    node.lineno,
                    "future-import",
                    "obsolete __future__ import on Python >=3.12",
                )
            )
        elif (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Add)
            and is_string_literal(node.left)
            and is_string_literal(node.right)
        ):
            found.append(
                violation(
                    path,
                    node.lineno,
                    "string-literal-plus",
                    "use triple-quoted multiline strings instead of '+' on string literals",
                )
            )
        elif isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            found.extend(check_identifier(node.name, path=path, line=node.lineno))
        elif isinstance(node, ast.arg):
            found.extend(
                check_identifier(
                    node.arg, path=path, line=node.lineno, allow_discard=True
                )
            )
        elif isinstance(node, ast.ExceptHandler) and node.name is not None:
            found.extend(
                check_identifier(
                    node.name, path=path, line=node.lineno, allow_discard=True
                )
            )
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            found.extend(
                check_identifier(
                    node.id,
                    path=path,
                    line=node.lineno,
                    allow_discard=True,
                    allow_private_attr=id(node) in private_attr_targets,
                )
            )
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
            found.extend(check_identifier(node.attr, path=path, line=node.lineno))

    return found


def check_source(source: str, path: Path) -> list[violation]:
    found = check_tokens(source, path)
    found.extend(check_ast(source, path))
    return sorted(found, key=lambda item: (item.line, item.rule, item.detail))


def check_pyproject(path: Path) -> list[violation]:
    if not path.is_file():
        return []
    data = cast(dict[str, object], tomllib.loads(path.read_text(encoding="utf-8")))
    project = cast(dict[str, object], data.get("project", {}))
    deps: list[str] = []
    raw_deps = project.get("dependencies", [])
    if isinstance(raw_deps, list):
        deps.extend(str(item) for item in cast(list[object], raw_deps))
    raw_opt = project.get("optional-dependencies", {})
    if isinstance(raw_opt, dict):
        for group in cast(dict[object, object], raw_opt).values():
            if isinstance(group, list):
                deps.extend(str(item) for item in cast(list[object], group))

    found: list[violation] = []
    for dep in deps:
        match = dep_name_re.match(dep.strip())
        if match and match.group(0).lower() in forbidden_deps:
            found.append(
                violation(
                    path,
                    1,
                    "forbidden-dep",
                    f"ria must not depend on {match.group(0)!r}",
                )
            )
    return found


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
                for lineno, line in enumerate(source.splitlines(), 1):
                    if sp_re.search(line):
                        found.append(
                            violation(
                                py_file,
                                lineno,
                                "non-sdpa-example",
                                "use Blackwell SDPA examples in tests, never SP",
                            )
                        )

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
