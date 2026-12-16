import ast
import io
import re
import tokenize
from collections.abc import Iterable, Mapping
from typing import cast

from tool.bump_file import agent_release, is_ascii_digits

version_re = re.compile(r"([0-9]+(?:\.[0-9]+){2})(?:-([A-Za-z0-9.]+))?")


sha256_re = re.compile(r"[0-9a-f]{64}")


claude_targets: tuple[tuple[str, str, str], ...] = (
    ("x86_64", "glibc", "linux-x64"),
    ("aarch64", "glibc", "linux-arm64"),
    ("x86_64", "musl", "linux-x64-musl"),
    ("aarch64", "musl", "linux-arm64-musl"),
)


codex_targets: tuple[tuple[str, str], ...] = (
    ("x86_64", "codex-x86_64-unknown-linux-musl.tar.gz"),
    ("aarch64", "codex-aarch64-unknown-linux-musl.tar.gz"),
)


agy_targets: tuple[tuple[str, str, str, str], ...] = (
    ("x86_64", "glibc", "x64", "agy_cli_linux_x64.tar.gz"),
    ("aarch64", "glibc", "arm64", "agy_cli_linux_arm64.tar.gz"),
    ("x86_64", "musl", "x64_musl", "agy_cli_linux_x64_musl.tar.gz"),
    ("aarch64", "musl", "arm64_musl", "agy_cli_linux_arm64_musl.tar.gz"),
)


lock_assignment_names: tuple[str, ...] = (
    "claude_code_version",
    "claude_code_sha256",
    "codex_version",
    "codex_sha256",
    "codex_binary_sha256",
    "antigravity_version",
    "antigravity_sha256",
    "antigravity_binary_sha256",
)


def matches_expected_versions(
    reparsed: Mapping[str, str],
    *,
    claude: agent_release,
    codex: agent_release,
    agy: agent_release,
) -> bool:
    return (
        reparsed["claude_code_version"] == claude.version
        and reparsed["codex_version"] == codex.version
        and reparsed["antigravity_version"] == agy.version
    )


def extract_current_versions(source: str) -> dict[str, str]:
    lock = extract_current_lock(source)
    return {
        "claude_code_version": lock["claude-code"].version,
        "codex_version": lock["codex"].version,
        "antigravity_version": lock["antigravity-cli"].version,
    }


def render_lock_section(
    *,
    claude: agent_release,
    codex: agent_release,
    agy: agent_release,
) -> str:
    claude_ver = validate_version(claude.version, label="claude-code")
    codex_ver = validate_version(codex.version, label="codex")
    agy_ver = validate_version(agy.version, label="antigravity-cli")

    claude_entries = "\n".join(
        f'''    ("{arch}", "{libc}"): (
        "{plat}",
        "{validate_sha256(claude.digests[plat], label=f"claude-code {plat}")}",
    ),'''
        for arch, libc, plat in claude_targets
    )
    codex_entries = "\n".join(
        f'    "{arch}": "{validate_sha256(codex.digests[arch], label=f"codex {arch}")}",'
        for arch, _ in codex_targets
    )
    codex_bin_entries = "\n".join(
        f'    "{arch}": "{validate_sha256(codex.binary_digests[arch], label=f"codex binary {arch}")}",'
        for arch, _ in codex_targets
    )
    agy_entries = "\n".join(
        f'''    ("{arch}", "{libc}"): (
        "{target}",
        "{validate_sha256(agy.digests[target], label=f"antigravity-cli {target}")}",
    ),'''
        for arch, libc, target, _ in agy_targets
    )
    agy_bin_entries = "\n".join(
        f'''    (
        "{arch}",
        "{libc}",
    ): "{validate_sha256(agy.binary_digests[target], label=f"antigravity-cli binary {target}")}",'''
        for arch, libc, target, _ in agy_targets
    )
    return f'''claude_code_version = "{claude_ver}"
claude_code_sha256: dict[tuple[str, str], tuple[str, str]] = {{
{claude_entries}
}}

codex_version = "{codex_ver}"
codex_sha256: dict[str, str] = {{
{codex_entries}
}}
codex_binary_sha256: dict[str, str] = {{
{codex_bin_entries}
}}

antigravity_version = "{agy_ver}"
antigravity_sha256: dict[tuple[str, str], tuple[str, str]] = {{
{agy_entries}
}}
antigravity_binary_sha256: dict[tuple[str, str], str] = {{
{agy_bin_entries}
}}'''


def is_comment_token(tok: tokenize.TokenInfo) -> bool:
    return tok.type == tokenize.COMMENT


def shares_line_with_next(
    body: list[ast.stmt],
    last_idx: int,
    last_stmt: ast.stmt,
) -> bool:
    return (
        last_idx + 1 < len(body) and body[last_idx + 1].lineno == last_stmt.end_lineno
    )


def shares_line_with_previous(
    body: list[ast.stmt],
    base_idx: int,
    first_stmt: ast.stmt,
) -> bool:
    return base_idx > 0 and body[base_idx - 1].end_lineno == first_stmt.lineno


def has_all_lock_names(keys: Iterable[str]) -> bool:
    return set(keys) == set(lock_assignment_names)


def assignment_target_name(stmt: ast.stmt) -> str | None:
    match stmt:
        case ast.Assign(targets=[ast.Name(id=name)]):
            return name
        case ast.AnnAssign(target=ast.Name(id=name)):
            return name
        case _:
            return None


def has_agent_release_diff(old_rel: agent_release, rel: agent_release) -> bool:
    return (
        rel.version != old_rel.version
        or rel.digests != old_rel.digests
        or (bool(rel.binary_digests) and rel.binary_digests != old_rel.binary_digests)
    )


def is_forbidden_repin(
    old_rel: agent_release,
    new_rel: agent_release,
    *,
    allow_repin: bool,
) -> bool:
    return (
        not allow_repin
        and new_rel.version == old_rel.version
        and new_rel.digests != old_rel.digests
    )


def prerelease_sort_key(pre: str) -> tuple[tuple[int, int, str], ...]:
    parts: list[tuple[int, int, str]] = []
    for seg in pre.split("."):
        if is_ascii_digits(seg):
            parts.append((0, int(seg), ""))
        else:
            parts.append((1, 0, seg))
    return tuple(parts)


def version_sort_key(
    version: str,
) -> tuple[tuple[int, ...], int, tuple[tuple[int, int, str], ...]]:
    matched = version_re.fullmatch(version.strip())
    if matched is None:
        raise ValueError(f"invalid version for comparison: {version!r}")
    nums = tuple(int(part) for part in matched.group(1).split("."))
    pre = matched.group(2)
    return (
        nums,
        1 if pre is None else 0,
        () if pre is None else prerelease_sort_key(pre),
    )


def is_forbidden_downgrade(
    old_rel: agent_release,
    new_rel: agent_release,
    *,
    allow_downgrade: bool,
) -> bool:
    return not allow_downgrade and version_sort_key(new_rel.version) < version_sort_key(
        old_rel.version
    )


def validate_version(raw: str, *, label: str) -> str:
    cleaned = raw.strip()
    if not version_re.fullmatch(cleaned):
        raise ValueError(f"invalid {label} version: {raw!r}")
    return cleaned


def validate_sha256(raw: str, *, label: str) -> str:
    cleaned = raw.strip().lower()
    if cleaned.startswith("sha256:"):
        cleaned = cleaned.removeprefix("sha256:")
    if not sha256_re.fullmatch(cleaned):
        raise ValueError(f"invalid {label} sha256 digest: {raw!r}")
    return cleaned


def update_agent_lock_source(
    source: str,
    *,
    claude: agent_release,
    codex: agent_release,
    agy: agent_release,
) -> str:
    tree = ast.parse(source)
    positions: dict[str, int] = {}
    for idx, stmt in enumerate(tree.body):
        name = assignment_target_name(stmt)
        if name in lock_assignment_names:
            if name in positions:
                raise ValueError(f"ria/agent.py defines {name!r} more than once")
            positions[name] = idx
    if not has_all_lock_names(positions):
        missing = sorted(set(lock_assignment_names) - set(positions))
        raise ValueError(f"ria/agent.py missing lock assignment(s): {missing}")

    base_idx = positions[lock_assignment_names[0]]
    for offset, expected_name in enumerate(lock_assignment_names):
        actual_pos = positions[expected_name]
        expected_pos = base_idx + offset
        if actual_pos != expected_pos:
            raise ValueError(
                "ria/agent.py lock assignments must remain contiguous and in canonical order"
            )

    first_stmt = tree.body[base_idx]
    last_idx = base_idx + len(lock_assignment_names) - 1
    last_stmt = tree.body[last_idx]
    if last_stmt.end_lineno is None:
        raise ValueError("ria/agent.py AST missing end line number")
    if shares_line_with_previous(
        tree.body,
        base_idx,
        first_stmt,
    ):
        raise ValueError(
            "ria/agent.py lock start line cannot share line with another statement"
        )
    if shares_line_with_next(
        tree.body,
        last_idx,
        last_stmt,
    ):
        raise ValueError(
            "ria/agent.py lock end line cannot share line with another statement"
        )

    lines = io.StringIO(source, newline="").readlines()
    region = "".join(lines[first_stmt.lineno - 1 : last_stmt.end_lineno])
    for tok in tokenize.generate_tokens(io.StringIO(region).readline):
        if is_comment_token(tok):
            raise ValueError(
                "ria/agent.py lock block contains comments that would be dropped"
            )
    rendered = (
        render_lock_section(
            claude=claude,
            codex=codex,
            agy=agy,
        )
        + "\n"
    )
    updated = (
        "".join(lines[: first_stmt.lineno - 1])
        + rendered
        + "".join(lines[last_stmt.end_lineno :])
    )
    reparsed = extract_current_versions(updated)
    if not matches_expected_versions(
        reparsed,
        claude=claude,
        codex=codex,
        agy=agy,
    ):
        raise ValueError("updated ria/agent.py failed post-rewrite AST verification")
    return updated


def has_release_changes(
    current: Mapping[str, agent_release],
    *,
    claude: agent_release,
    codex: agent_release,
    agy: agent_release,
) -> bool:
    for key, rel in (
        ("claude-code", claude),
        ("codex", codex),
        ("antigravity-cli", agy),
    ):
        old_rel = current[key]
        if has_agent_release_diff(old_rel, rel):
            return True
    return False


def extract_current_lock(source: str) -> dict[str, agent_release]:
    tree = ast.parse(source)
    values: dict[str, object] = {}
    for stmt in tree.body:
        name = assignment_target_name(stmt)
        if name not in lock_assignment_names:
            continue
        value_node = (
            stmt.value if isinstance(stmt, (ast.Assign, ast.AnnAssign)) else None
        )
        if value_node is None:
            continue
        values[name] = cast(object, ast.literal_eval(value_node))
    if not has_all_lock_names(values):
        raise ValueError("ria/agent.py missing pinned lock constants")

    claude_ver = validate_version(
        cast(str, values["claude_code_version"]), label="claude-code"
    )
    codex_ver = validate_version(cast(str, values["codex_version"]), label="codex")
    agy_ver = validate_version(
        cast(str, values["antigravity_version"]), label="antigravity-cli"
    )

    raw_claude_map = cast(Mapping[object, object], values["claude_code_sha256"])
    claude_digests: dict[str, str] = {}
    for pair in raw_claude_map.values():
        plat, sha = cast(tuple[str, str], pair)
        claude_digests[plat] = validate_sha256(sha, label=f"claude-code {plat}")

    raw_codex_map = cast(Mapping[str, str], values["codex_sha256"])
    codex_digests = {
        arch: validate_sha256(sha, label=f"codex {arch}")
        for arch, sha in raw_codex_map.items()
    }
    raw_codex_bin_map = cast(Mapping[str, str], values["codex_binary_sha256"])
    codex_bin_digests = {
        arch: validate_sha256(sha, label=f"codex binary {arch}")
        for arch, sha in raw_codex_bin_map.items()
    }

    raw_agy_map = cast(Mapping[object, object], values["antigravity_sha256"])
    agy_digests: dict[str, str] = {}
    for pair in raw_agy_map.values():
        target, sha = cast(tuple[str, str], pair)
        agy_digests[target] = validate_sha256(sha, label=f"antigravity-cli {target}")
    raw_agy_bin_map = cast(Mapping[object, object], values["antigravity_binary_sha256"])
    agy_bin_digests: dict[str, str] = {}
    for arch, libc, target, _ in agy_targets:
        match raw_agy_bin_map.get((arch, libc)):
            case str() as raw_bin:
                agy_bin_digests[target] = validate_sha256(
                    raw_bin, label=f"antigravity-cli binary {target}"
                )
            case _:
                raise ValueError(
                    f"ria/agent.py missing antigravity_binary_sha256 for {(arch, libc)!r}"
                )

    return {
        "claude-code": agent_release(version=claude_ver, digests=claude_digests),
        "codex": agent_release(
            version=codex_ver,
            digests=codex_digests,
            binary_digests=codex_bin_digests,
        ),
        "antigravity-cli": agent_release(
            version=agy_ver,
            digests=agy_digests,
            binary_digests=agy_bin_digests,
        ),
    }


def check_lock_policy(
    current: Mapping[str, agent_release],
    *,
    claude: agent_release,
    codex: agent_release,
    agy: agent_release,
    allow_downgrade: bool,
    allow_repin: bool,
) -> None:
    checks = (
        ("claude-code", current["claude-code"], claude),
        ("codex", current["codex"], codex),
        ("antigravity-cli", current["antigravity-cli"], agy),
    )
    for label, old_rel, new_rel in checks:
        if is_forbidden_downgrade(
            old_rel,
            new_rel,
            allow_downgrade=allow_downgrade,
        ):
            raise ValueError(
                f"refusing downgrade for {label}: pinned {old_rel.version} -> upstream {new_rel.version}; pass --allow-downgrade to force"
            )
        if is_forbidden_repin(
            old_rel,
            new_rel,
            allow_repin=allow_repin,
        ):
            raise ValueError(
                f"refusing digest re-pin for unchanged {label} {new_rel.version}; pass --allow-repin to force"
            )
