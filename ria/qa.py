import base64
import json
import math
import os
import re
import shlex
import stat
import tempfile
import urllib.parse
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import cast, final

from ria.codegen import qa_notes_rel_path, render_venv_sync_run
from ria.compose import (
    compose_filenames,
    compose_relative_parts,
    open_compose_relative_parent_fd,
    parse_compose_manifest,
    read_compose_relative_text,
    try_extract_json_compose_body,
    validate_compose_local_path,
    validate_compose_manifest,
)
from ria.container import (
    buildkit_ws,
    buildkit_ws_set,
    dockerfile_entry,
    dockerfile_remote_add_sources_text,
    dockerfile_unpinned_refs_text,
    ensure_no_remote_add_sources,
    ensure_refs_pinned,
    env_key_re,
    is_dockerfile_name,
    parse_dockerfile,
    parsed_dockerfile,
)
from ria.fs import (
    copy_chunk_bytes,
    copy_dir_fd_checked,
    copy_tree_checked,
    ensure_no_dotenv_entries_in_tree,
    is_env_secret_filename,
    load_task_toml,
    max_metadata_file_bytes,
    open_dir_checked,
    open_dir_no_symlinks,
    open_regular_file_checked,
    parse_dotenv_entries,
    private_dir_mode,
    read_regular_text,
    remove_tree_at_fd,
    task_id_from_toml,
    tree_copy_filter,
    tree_limits,
    validate_task_id,
    write_regular_text_pinned,
)
from ria.harbor import default_agent_workdir, validate_stage_workdir
from ria.toml import dump_toml, dump_yaml
from ria.validate import (
    collect_strict_task_violations,
    validate_task_hard_invariants,
)

max_task_tree_depth = 32
max_task_tree_files = 10_000
max_task_tree_dirs = 2_000
max_task_tree_bytes = 256 * 1024 * 1024
max_total_dotenv_bytes = 1024 * 1024
max_total_config_json_bytes = 4 * 1024 * 1024
max_config_json_depth = 32
max_secret_automaton_nodes = 200_000
max_secret_needle_bytes = max_secret_automaton_nodes * 4
min_secret_scan_len = 4
min_b64_shifted_len = 5
compound_secret_len_threshold = 512
min_qa_agent_timeout_sec = 1200.0
qa_mirror_rel_dir = PurePosixPath("environment") / "task"
placeholder_env_re = re.compile(r"^\$\{[A-Za-z_][A-Za-z0-9_]*\}$")
shell_fallback_prefix_re = re.compile(r"[A-Za-z_][A-Za-z0-9_]*:?[-=]")
quoted_secret_substr_re = re.compile(r'"([^"\n\r]{4,})"|\'([^\'\n\r]{4,})\'')
cmd_flag_shape_re = re.compile(r"^--?[A-Za-z0-9_.-]+$")
secret_cmd_flag_keywords = (
    "key",
    "token",
    "secret",
    "pass",
    "pwd",
    "auth",
    "cred",
    "bearer",
    "cookie",
    "sig",
)
empty_allowed_vars: frozenset[str] = frozenset()
bearer_secret_re = re.compile(r"(?i)\b(bearer\s+)(\S+)")
percent_hex_re = re.compile(r"%[0-9A-F]{2}")
dockerfile_env_or_arg_re = re.compile(
    r"^[ \t\x0b\x0c\r]*(ONBUILD[ \t\x0b\x0c\r]+)?(ENV|ARG)(?:[ \t\x0b\x0c\r]+(.*))?$",
    re.IGNORECASE,
)
dockerfile_legacy_env_re = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)[ \t\x0b\x0c\r]+(.+)$")
redacted_placeholder = "<redacted>"


@final
class ac_node:
    __slots__ = ("edges", "fail", "hit_key")

    def __init__(
        self,
        *,
        edges: dict[int, int],
        fail: int,
        hit_key: str | None,
    ) -> None:
        self.edges: dict[int, int] = edges
        self.fail: int = fail
        self.hit_key: str | None = hit_key


b64_block_chars = 4
min_quoted_scalar_len = 2
unicode_escape_len = 6
surrogate_pair_escape_len = 12
utf16_high_surrogate_start = 0xD800
utf16_high_surrogate_end = 0xDBFF
env_step_args_len = 2
copy_or_add_opcodes = frozenset({"COPY", "ADD"})
secret_map_keys = frozenset({"env", "headers"})
command_list_keys = frozenset({"command", "entrypoint"})
forbidden_compose_qa_keys = frozenset({"env_file", "secrets", "configs"})
dot_leaf_names = frozenset({".", ".."})
quote_chars = frozenset({'"', "'"})
main_service_values = frozenset({None, "main"})
hex_chars = frozenset("0123456789abcdefABCDEF")


def write_qa_instruction(
    resolved_dst: Path,
    task_id: str,
    *,
    workdir: str,
    qa_notes: str | None,
    has_verifier_venv: bool,
) -> None:
    qa_instruction = render_qa_instruction(
        task_id,
        workdir=workdir,
        qa_notes=qa_notes,
        has_verifier_venv=has_verifier_venv,
    )
    _ = (resolved_dst / "instruction.md").write_text(qa_instruction, encoding="utf-8")


def is_relative_to_qa_root(
    src_path: PurePosixPath | None,
    qa_artifact_path: PurePosixPath,
) -> bool:
    return src_path is not None and src_path.is_relative_to(qa_artifact_path)


def has_parent_traversal_parts(src_path: PurePosixPath | None) -> bool:
    return src_path is not None and ".." in src_path.parts


def is_main_artifact_mapping(
    raw_src: object,
    entry_map: Mapping[object, object],
) -> bool:
    return isinstance(raw_src, str) and entry_map.get("service") in main_service_values


def main_artifact_source(entry: object) -> PurePosixPath | None:
    match entry:
        case str():
            return PurePosixPath(entry)
        case Mapping():
            entry_map = cast(Mapping[object, object], entry)
            raw_src = entry_map.get("source")
            if is_main_artifact_mapping(raw_src, entry_map):
                return PurePosixPath(cast(str, raw_src))
            return None
        case _:
            return None


def is_positive_finite_timeout(raw_timeout: object) -> bool:
    return (
        isinstance(raw_timeout, (int, float))
        and not isinstance(raw_timeout, bool)
        and math.isfinite(raw_timeout)
        and raw_timeout > 0
    )


def write_qa_task_toml(
    resolved_dst: Path,
    prod_toml: Mapping[str, object],
    *,
    workdir: str,
) -> None:
    qa_toml = dict(prod_toml)
    raw_meta = qa_toml.get("metadata")
    meta = dict(cast(dict[str, object], raw_meta)) if isinstance(raw_meta, dict) else {}
    meta["qa"] = True
    qa_toml["metadata"] = meta

    raw_agent = qa_toml.get("agent")
    if isinstance(raw_agent, dict):
        agent_map = dict(cast(dict[str, object], raw_agent))
        raw_timeout = agent_map.get("timeout_sec")
        if is_positive_finite_timeout(raw_timeout):
            agent_map["timeout_sec"] = max(
                float(cast(int | float, raw_timeout)), min_qa_agent_timeout_sec
            )
        qa_toml["agent"] = agent_map

    qa_artifact = PurePosixPath(workdir, "qa").as_posix()
    qa_artifact_path = PurePosixPath(qa_artifact)
    raw_artifacts = qa_toml.get("artifacts")
    match raw_artifacts:
        case None:
            artifacts: list[object] = []
        case list():
            artifacts = list(cast(list[object], raw_artifacts))
        case _:
            raise ValueError("task.toml artifacts must be a list")
    use_mapping_entries = any(isinstance(entry, Mapping) for entry in artifacts)
    filtered: list[object] = []
    has_qa_root = False
    for entry in artifacts:
        src_path = main_artifact_source(entry)
        if has_parent_traversal_parts(src_path):
            assert src_path is not None
            raise ValueError(
                f"task.toml artifact path cannot contain '..': {src_path.as_posix()!r}"
            )
        if is_relative_to_qa_root(src_path, qa_artifact_path):
            if src_path == qa_artifact_path:
                has_qa_root = True
                filtered.append(entry)
            continue
        filtered.append(entry)
    if not has_qa_root:
        if use_mapping_entries:
            filtered.append({"source": qa_artifact})
        else:
            filtered.append(qa_artifact)
    qa_toml["artifacts"] = filtered
    _ = (resolved_dst / "task.toml").write_text(dump_toml(qa_toml), encoding="utf-8")


def has_unclosed_dockerfile_parse(parsed_prod: parsed_dockerfile) -> bool:
    return parsed_prod.trailing_continuation or any(
        entry.heredoc_unclosed for entry in parsed_prod.entries
    )


def append_qa_layers_to_dockerfile(
    resolved_dst: Path,
    *,
    workdir: str,
    has_verifier_venv: bool,
) -> None:
    container_task_path = PurePosixPath(workdir, "task").as_posix()
    dockerfile_path = resolved_dst / "environment" / "Dockerfile"
    prod_dockerfile = read_regular_text(
        dockerfile_path,
        max_bytes=max_metadata_file_bytes,
        context="Dockerfile",
    ).rstrip()
    parsed_prod = parse_dockerfile(prod_dockerfile)
    if has_unclosed_dockerfile_parse(parsed_prod):
        raise ValueError(
            "environment/Dockerfile cannot end with an active line continuation or unclosed heredoc during QA staging"
        )
    qa_lines = [
        "USER root",
        f"COPY task/ {container_task_path}/",
        f"RUN chmod -R a+rX,a-w {shlex.quote(container_task_path)}",
        'RUN for d in /opt/venv /opt/ria; do if [ -d "$d" ]; then chmod -R a+rX,a-w "$d"; fi; done',
    ]
    if has_verifier_venv:
        v_proj = PurePosixPath(
            container_task_path,
            "tests",
            "venv",
        ).as_posix()
        v_rt = PurePosixPath(
            container_task_path,
            "environment",
            "ria",
            "runtime",
        ).as_posix()
        sync_cmd = render_venv_sync_run(
            "/opt/verifier-venv",
            project_dir=v_proj,
            runtime_dir=v_rt,
        )
        qa_lines.append(f"RUN {sync_cmd} && chmod -R a+rX,a-w /opt/verifier-venv")
    _ = dockerfile_path.write_text(
        prod_dockerfile + "\n" + "\n".join(qa_lines) + "\n",
        encoding="utf-8",
    )


def has_verifier_venv_files(snapshot_dir: Path) -> bool:
    verifier_venv_src = snapshot_dir / "tests" / "venv"
    return (verifier_venv_src / "pyproject.toml").is_file() and (
        verifier_venv_src / "uv.lock"
    ).is_file()


def scan_file_fd_for_secrets(
    parent_fd: int,
    name: str,
    *,
    label: str,
    automaton: list[ac_node],
) -> str | None:
    state = 0
    with open_regular_file_checked(
        name,
        max_bytes=max_task_tree_bytes,
        label=label,
        context="QA secret scan",
        dir_fd=parent_fd,
    ) as (handle, _):
        while chunk := handle.read(copy_chunk_bytes):
            for byte in chunk:
                while state and byte not in automaton[state].edges:
                    state = automaton[state].fail
                state = automaton[state].edges.get(byte, 0)
                hit = automaton[state].hit_key
                if hit is not None:
                    return hit
    return None


def scan_dir_fd_for_secrets(
    dir_fd: int,
    *,
    rel_prefix: PurePosixPath,
    automaton: list[ac_node],
) -> tuple[str, str] | None:
    with os.scandir(dir_fd) as scanner:
        names = sorted(entry.name for entry in scanner)
    for name in names:
        rel = rel_prefix / name
        rel_str = rel.as_posix()
        st = os.stat(
            name,
            dir_fd=dir_fd,
            follow_symlinks=False,
        )
        if stat.S_ISLNK(st.st_mode):
            raise ValueError(f"symlink refused in QA snapshot: {rel_str}")
        if stat.S_ISDIR(st.st_mode):
            child_fd = open_dir_checked(
                name,
                label=rel_str,
                context="QA secret scan",
                dir_fd=dir_fd,
            )
            try:
                hit = scan_dir_fd_for_secrets(
                    child_fd,
                    rel_prefix=rel,
                    automaton=automaton,
                )
            finally:
                os.close(child_fd)
            if hit is not None:
                return hit
            continue
        if stat.S_ISREG(st.st_mode):
            leaked_key = scan_file_fd_for_secrets(
                dir_fd,
                name,
                label=rel_str,
                automaton=automaton,
            )
            if leaked_key is not None:
                return leaked_key, rel_str
            continue
        raise ValueError(f"special file refused in QA snapshot: {rel_str}")
    return None


def has_no_node_hit(nodes: list[ac_node], idx: int) -> bool:
    return nodes[idx].hit_key is None


def reached_automaton_node_cap(nodes: list[ac_node]) -> bool:
    return len(nodes) >= max_secret_automaton_nodes


def build_secret_automaton(needles: Sequence[tuple[str, bytes]]) -> list[ac_node]:
    nodes = [
        ac_node(
            edges={},
            fail=0,
            hit_key=None,
        )
    ]
    for key, pattern in needles:
        state = 0
        for byte in pattern:
            nxt = nodes[state].edges.get(byte)
            if nxt is None:
                if reached_automaton_node_cap(nodes):
                    raise ValueError(
                        f"QA secret scanner exceeds automaton node cap ({max_secret_automaton_nodes})"
                    )
                nxt = len(nodes)
                nodes[state].edges[byte] = nxt
                nodes.append(
                    ac_node(
                        edges={},
                        fail=0,
                        hit_key=None,
                    )
                )
            state = nxt
        if has_no_node_hit(nodes, state):
            nodes[state].hit_key = key

    queue: deque[int] = deque()
    for target in nodes[0].edges.values():
        queue.append(target)
    while queue:
        curr = queue.popleft()
        for byte, nxt in nodes[curr].edges.items():
            queue.append(nxt)
            fallback = nodes[curr].fail
            while fallback and byte not in nodes[fallback].edges:
                fallback = nodes[fallback].fail
            nodes[nxt].fail = nodes[fallback].edges.get(byte, 0)
            if has_no_node_hit(nodes, nxt):
                nodes[nxt].hit_key = nodes[nodes[nxt].fail].hit_key
    return nodes


def exceeds_needle_budget(
    needles: list[tuple[str, bytes]],
    total_needle_bytes: int,
) -> bool:
    return (
        len(needles) >= max_secret_automaton_nodes
        or total_needle_bytes > max_secret_needle_bytes
    )


def meets_secret_scan_len(text: str | bytes) -> bool:
    return len(text) >= min_secret_scan_len


def is_new_encoded_needle(encoded: bytes, seen_values: set[bytes]) -> bool:
    return meets_secret_scan_len(encoded) and encoded not in seen_values


def has_shifted_b64_length(raw_bytes: bytes) -> bool:
    return len(raw_bytes) >= min_b64_shifted_len


def encode_secret_candidate(candidate: str) -> list[bytes]:
    raw_bytes = candidate.encode("utf-8")
    b64_std = base64.b64encode(raw_bytes)
    b64_url = base64.urlsafe_b64encode(raw_bytes)
    hex_low = raw_bytes.hex().encode("ascii")
    url_enc = urllib.parse.quote(candidate, safe="")
    variants = [
        raw_bytes,
        json.dumps(candidate, ensure_ascii=True)[1:-1].encode("utf-8"),
        json.dumps(candidate, ensure_ascii=False)[1:-1].encode("utf-8"),
        b64_std,
        b64_std.rstrip(b"="),
        b64_url,
        b64_url.rstrip(b"="),
        candidate.encode("utf-16-le"),
        candidate.encode("utf-16-be"),
        hex_low,
        hex_low.upper(),
        url_enc.encode("ascii"),
    ]
    if has_shifted_b64_length(raw_bytes):
        for shift in (1, 2):
            end = ((shift + len(raw_bytes)) // 3) * b64_block_chars
            if end > b64_block_chars:
                padded = (b"\x00" * shift) + raw_bytes
                variants.append(base64.b64encode(padded)[b64_block_chars:end])
                variants.append(base64.urlsafe_b64encode(padded)[b64_block_chars:end])
    if "%" in url_enc:
        lowered_url = percent_hex_re.sub(lambda m: m.group(0).lower(), url_enc).encode(
            "ascii"
        )
        variants.append(lowered_url)
    return variants


def exceeds_compound_secret_len(val: str) -> bool:
    return len(val) > compound_secret_len_threshold


def starts_with_double_quote(text: str) -> bool:
    return text[0] == '"'


def is_quoted_scalar(cleaned: str) -> bool:
    return (
        len(cleaned) >= min_quoted_scalar_len
        and cleaned[0] == cleaned[-1]
        and cleaned[0] in quote_chars
    )


def unquote_scalar_literal(raw: str) -> str:
    cleaned = raw.strip()
    if is_quoted_scalar(cleaned):
        if starts_with_double_quote(cleaned):
            try:
                decoded = cast(object, json.loads(cleaned))
                if isinstance(decoded, str):
                    return decoded
            except json.JSONDecodeError:
                pass
        return cleaned[1:-1]
    return cleaned


def has_fallback_body(prefix_match: re.Match[str] | None, close: int) -> bool:
    return prefix_match is not None and prefix_match.end() < close


def has_shell_expansion_delims(text: str) -> bool:
    return "${" in text and "}" in text


def extract_shell_fallback_values(val: str) -> list[str]:
    found: list[str] = []
    if not has_shell_expansion_delims(val):
        return found
    for line in val.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        if not has_shell_expansion_delims(line):
            continue
        pos = 0
        close = -1
        while True:
            start = line.find("${", pos)
            if start == -1:
                break
            if close < start + 2:
                close = line.find("}", start + 2)
                if close == -1:
                    break
            prefix_match = shell_fallback_prefix_re.match(
                line,
                start + 2,
                close,
            )
            if has_fallback_body(prefix_match, close):
                assert prefix_match is not None
                found.append(line[prefix_match.end() : close].strip())
                pos = close + 1
            else:
                pos = start + 2
    return found


def collect_json_secret_leaves(node: object) -> list[str]:
    leaves: list[str] = []
    stack: list[tuple[object, int]] = [(node, 0)]
    while stack:
        cur, depth = stack.pop()
        if depth > max_config_json_depth:
            continue
        match cur:
            case dict():
                for val in cast(dict[object, object], cur).values():
                    stack.append((val, depth + 1))
            case list():
                for elem in cast(list[object], cur):
                    stack.append((elem, depth + 1))
            case str():
                leaves.append(cur)
            case _:
                pass
    return leaves


def has_line_break(val: str) -> bool:
    return "\n" in val or "\r" in val


def is_new_sub_candidate(
    item: str,
    val: str,
    seen_str: set[str],
) -> bool:
    return item != val and meets_secret_scan_len(item) and item not in seen_str


def expand_secret_needles(val: str) -> list[bytes]:
    sub_candidates: list[str] = []
    seen_str: set[str] = set()

    def add_sub(item: str) -> None:
        if is_new_sub_candidate(
            item,
            val,
            seen_str,
        ):
            seen_str.add(item)
            sub_candidates.append(item)

    if has_line_break(val):
        for line in val.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
            add_sub(line)
            add_sub(line.strip())
    stripped_val = val.strip()
    if stripped_val.startswith(("{", "[")):
        try:
            parsed_json = cast(object, json.loads(stripped_val))
        except json.JSONDecodeError, RecursionError:
            parsed_json = None
        if parsed_json is not None:
            for leaf in collect_json_secret_leaves(parsed_json):
                add_sub(leaf)
    for quoted_match in quoted_secret_substr_re.finditer(val):
        inner = quoted_match.group(1) or quoted_match.group(2)
        if inner:
            add_sub(inner)
    for fallback_val in extract_shell_fallback_values(val):
        add_sub(fallback_val)
        add_sub(unquote_scalar_literal(fallback_val))

    patterns: list[bytes] = []
    if exceeds_compound_secret_len(val):
        patterns.append(val.encode("utf-8"))
    elif meets_secret_scan_len(val):
        patterns.extend(encode_secret_candidate(val))
    for candidate in sub_candidates:
        if exceeds_compound_secret_len(candidate):
            patterns.append(candidate.encode("utf-8"))
        else:
            patterns.extend(encode_secret_candidate(candidate))
    return patterns


def is_skipped_raw_secret(val: str, seen_raw: set[str]) -> bool:
    return len(val) < min_secret_scan_len or val in seen_raw


def is_scannable_secret_line(cleaned: str) -> bool:
    return (
        bool(cleaned) and not cleaned.startswith("#") and meets_secret_scan_len(cleaned)
    )


def is_skipped_dotenv_entry(name: str, *, in_secret_dir: bool) -> bool:
    return not in_secret_dir and not is_env_secret_filename(name)


def collect_non_qa_mirror_dirs(
    dirnames: list[str],
    rel_base: Path,
) -> list[str]:
    return [
        name
        for name in sorted(dirnames)
        if PurePosixPath(*(rel_base / name).parts) != qa_mirror_rel_dir
    ]


def collect_dotenv_secret_entries(src: Path) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    total_bytes = 0
    for root, dirnames, filenames in os.walk(src, followlinks=False):
        base = Path(root)
        rel_base = base.relative_to(src)
        in_secret_dir = any(is_env_secret_filename(part) for part in rel_base.parts)
        dirnames[:] = collect_non_qa_mirror_dirs(dirnames, rel_base)
        for name in sorted(filenames):
            if is_skipped_dotenv_entry(name, in_secret_dir=in_secret_dir):
                continue
            env_path = base / name
            remaining = max_total_dotenv_bytes - total_bytes
            if remaining <= 0:
                raise ValueError(
                    f"QA dotenv secret scan exceeds total byte cap ({max_total_dotenv_bytes})"
                )
            file_limit = min(max_metadata_file_bytes, remaining)
            text = read_regular_text(
                env_path,
                max_bytes=file_limit,
                context="dotenv",
            )
            total_bytes += len(text.encode("utf-8"))
            if total_bytes > max_total_dotenv_bytes:
                raise ValueError(
                    f"QA dotenv secret scan exceeds total byte cap ({max_total_dotenv_bytes})"
                )
            parsed_entries = parse_dotenv_entries(text, include_shell_splits=True)
            for key, value in parsed_entries:
                if meets_secret_scan_len(value):
                    found.append((key, value))
            if in_secret_dir:
                rel_label = (rel_base / name).as_posix()
                for raw_line in (
                    text.removeprefix("\ufeff")
                    .replace("\r\n", "\n")
                    .replace("\r", "\n")
                    .split("\n")
                ):
                    cleaned = raw_line.strip()
                    if is_scannable_secret_line(cleaned):
                        found.append((rel_label, cleaned))
    return found


def verify_no_setup_secrets_leaked(
    src: Path,
    snapshot_dir: Path,
    *,
    extra_secrets: Sequence[tuple[str, str]] = (),
) -> None:
    """Fail closed if any setup `.env` or redacted literal secret appears anywhere in the QA snapshot."""
    raw_entries = [*collect_dotenv_secret_entries(src), *extra_secrets]
    seen_raw: set[str] = set()
    seen_values: set[bytes] = set()
    needles: list[tuple[str, bytes]] = []
    total_needle_bytes = 0
    for key, val in raw_entries:
        if is_skipped_raw_secret(val, seen_raw):
            continue
        seen_raw.add(val)
        for encoded in expand_secret_needles(val):
            if is_new_encoded_needle(encoded, seen_values):
                seen_values.add(encoded)
                total_needle_bytes += len(encoded)
                if exceeds_needle_budget(needles, total_needle_bytes):
                    raise ValueError(
                        f"QA secret scan exceeds cap ({max_secret_automaton_nodes} needles / {max_secret_needle_bytes} bytes)"
                    )
                needles.append((key, encoded))
    if not needles:
        return

    automaton = build_secret_automaton(needles)
    snap_fd = open_dir_checked(
        snapshot_dir,
        label=str(snapshot_dir),
        context="QA secret scan",
    )
    try:
        hit = scan_dir_fd_for_secrets(
            snap_fd,
            rel_prefix=PurePosixPath(),
            automaton=automaton,
        )
    finally:
        os.close(snap_fd)
    if hit is not None:
        leaked_key, rel = hit
        raise ValueError(
            f"QA snapshot leaks setup secret {leaked_key!r} in {rel}; load setup secrets from os.environ instead of hardcoding literals in task files"
        )


def differs_in_length(left: Sequence[object], right: Sequence[object]) -> bool:
    return len(left) != len(right)


def is_ignored_copy_token(tok: str) -> bool:
    return not tok or tok.startswith("--")


def is_non_copy_or_empty(opcode: str, rest: str) -> bool:
    return opcode not in copy_or_add_opcodes or not rest


def is_dotenv_copy_line(line: str) -> bool:
    stripped = line.lstrip(buildkit_ws)
    parts = stripped.split(None, 1)
    if not parts:
        return False
    opcode = parts[0].upper()
    rest = parts[1].lstrip(buildkit_ws) if len(parts) > 1 else ""
    if opcode == "ONBUILD":
        sub = rest.split(None, 1)
        if not sub:
            return False
        opcode = sub[0].upper()
        rest = sub[1].lstrip(buildkit_ws) if len(sub) > 1 else ""
    if is_non_copy_or_empty(opcode, rest):
        return False
    raw_tokens: list[str] = []
    body = rest
    while body.startswith("--"):
        flag_parts = body.split(None, 1)
        body = flag_parts[1].lstrip(buildkit_ws) if len(flag_parts) > 1 else ""
    if body.startswith("["):
        try:
            parsed = cast(object, json.loads(body))
        except json.JSONDecodeError, RecursionError:
            parsed = None
        if isinstance(parsed, list):
            for item in cast(list[object], parsed):
                if isinstance(item, str):
                    raw_tokens.append(item)
        else:
            raw_tokens.extend(
                tok.strip("[]\",'") for tok in body.replace(",", " ").split()
            )
    else:
        raw_tokens.extend(tok.strip("[]\",'") for tok in body.split())
    for tok in raw_tokens:
        if is_ignored_copy_token(tok):
            continue
        if any(is_env_secret_filename(part) for part in PurePosixPath(tok).parts):
            return True
    return False


def filter_non_dotenv_copy_lines(heredoc_lines: Sequence[str]) -> list[str]:
    return [line for line in heredoc_lines if not is_dotenv_copy_line(line)]


def is_escaped_char_at(
    ch: str,
    escape_char: str,
    idx: int,
    length: int,
) -> bool:
    return ch == escape_char and idx + 1 < length


def unescape_legacy_dockerfile_value(raw: str, *, escape_char: str) -> str:
    out: list[str] = []
    idx = 0
    n = len(raw)
    while idx < n:
        ch = raw[idx]
        if is_escaped_char_at(
            ch,
            escape_char,
            idx,
            n,
        ):
            out.append(raw[idx + 1])
            idx += 2
            continue
        out.append(ch)
        idx += 1
    return "".join(out)


def is_redactable_env_value(key: str, val: str) -> bool:
    return (
        key != "PATH"
        and bool(val)
        and placeholder_env_re.fullmatch(val.strip()) is None
    )


def split_first_raw_word(body: str) -> str:
    idx = 0
    n = len(body)
    while idx < n and body[idx] not in buildkit_ws_set:
        idx += 1
    return body[:idx]


def is_new_decoded_variant(decoded: str | None, variants: list[str]) -> bool:
    return decoded is not None and decoded not in variants


def is_hex_quad(hex4: str) -> bool:
    return all(ch in hex_chars for ch in hex4)


def has_low_surrogate_pair_at(
    hex4: str,
    inner: str,
    idx: int,
    length: int,
) -> bool:
    return (
        utf16_high_surrogate_start <= int(hex4, 16) <= utf16_high_surrogate_end
        and idx + surrogate_pair_escape_len <= length
        and inner[idx + unicode_escape_len : idx + unicode_escape_len + 2] == "\\u"
        and is_hex_quad(
            inner[idx + unicode_escape_len + 2 : idx + surrogate_pair_escape_len]
        )
    )


def has_unicode_escape_at(
    nxt: str,
    idx: int,
    length: int,
) -> bool:
    return nxt == "u" and idx + unicode_escape_len <= length


def decode_double_quoted_escapes(inner: str) -> str:
    simple_map = {
        "n": "\n",
        "r": "\r",
        "t": "\t",
        "b": "\b",
        "f": "\f",
        '"': '"',
        "\\": "\\",
        "/": "/",
        "$": "$",
    }
    out: list[str] = []
    idx = 0
    n = len(inner)
    while idx < n:
        ch = inner[idx]
        if is_escaped_char_at(
            ch,
            "\\",
            idx,
            n,
        ):
            nxt = inner[idx + 1]
            mapped = simple_map.get(nxt)
            if mapped is not None:
                out.append(mapped)
                idx += 2
                continue
            if has_unicode_escape_at(
                nxt,
                idx,
                n,
            ):
                hex4 = inner[idx + 2 : idx + unicode_escape_len]
                if is_hex_quad(hex4):
                    chunk_len = unicode_escape_len
                    if has_low_surrogate_pair_at(
                        hex4,
                        inner,
                        idx,
                        n,
                    ):
                        chunk_len = surrogate_pair_escape_len
                    try:
                        decoded = cast(
                            object, json.loads('"' + inner[idx : idx + chunk_len] + '"')
                        )
                    except json.JSONDecodeError:
                        decoded = None
                    if isinstance(decoded, str):
                        out.append(decoded)
                        idx += chunk_len
                        continue
        out.append(ch)
        idx += 1
    return "".join(out)


def is_double_quoted_str(text: str) -> bool:
    return len(text) >= min_quoted_scalar_len and text[0] == '"' and text[-1] == '"'


def decode_dockerfile_secret_variants(val: str, raw_rhs: str) -> list[str]:
    variants = [val]
    stripped = raw_rhs.strip()
    if is_double_quoted_str(stripped):
        decoded: str | None = None
        try:
            parsed = cast(object, json.loads(stripped))
            if isinstance(parsed, str):
                decoded = parsed
        except json.JSONDecodeError:
            decoded = decode_double_quoted_escapes(stripped[1:-1])
        if is_new_decoded_variant(decoded, variants):
            assert decoded is not None
            variants.append(decoded)
    return variants


def is_redactable_arg_value(val: str) -> bool:
    return bool(val) and placeholder_env_re.fullmatch(val.strip()) is None


def is_distinct_scannable_secret(candidate: str, original: str) -> bool:
    return candidate != original and meets_secret_scan_len(candidate)


def record_unparseable_dockerfile_secrets(
    body: str,
    *,
    label: str,
    redacted: list[tuple[str, str]],
) -> None:
    cleaned = body.strip()
    if meets_secret_scan_len(cleaned):
        redacted.append((label, cleaned))
    for frag in cleaned.split():
        if "=" in frag:
            key_part, rhs = frag.split("=", 1)
            val_label = f"{label}.{key_part}" if key_part else label
            if meets_secret_scan_len(rhs):
                redacted.append((val_label, rhs))
            stripped = rhs.strip("'\"")
            if is_distinct_scannable_secret(stripped, rhs):
                redacted.append((val_label, stripped))
        else:
            if meets_secret_scan_len(frag):
                redacted.append((label, frag))
            stripped = frag.strip("'\"")
            if is_distinct_scannable_secret(stripped, frag):
                redacted.append((label, stripped))
    legacy = dockerfile_legacy_env_re.match(cleaned)
    if legacy is not None:
        key_part, rhs = legacy.groups()
        if meets_secret_scan_len(rhs):
            redacted.append((f"{label}.{key_part}", rhs))
        stripped = rhs.strip("'\"")
        if is_distinct_scannable_secret(stripped, rhs):
            redacted.append((f"{label}.{key_part}", stripped))


def is_nonempty_tokens(tokens: list[tuple[str, str]] | None) -> bool:
    return tokens is not None and bool(tokens)


def is_double_escape_target(nxt: str, escape_char: str) -> bool:
    return nxt in {'"', escape_char, "$"}


def tokenize_dockerfile_words(
    body: str, *, escape_char: str
) -> list[tuple[str, str]] | None:
    tokens: list[tuple[str, str]] = []
    n = len(body)
    idx = 0
    while idx < n:
        while idx < n and body[idx] in buildkit_ws_set:
            idx += 1
        if idx >= n:
            break
        start = idx
        chars: list[str] = []
        in_single = False
        in_double = False
        while idx < n:
            ch = body[idx]
            if in_single:
                if ch == "'":
                    in_single = False
                else:
                    chars.append(ch)
                idx += 1
                continue
            if in_double:
                if is_escaped_char_at(
                    ch,
                    escape_char,
                    idx,
                    n,
                ):
                    nxt = body[idx + 1]
                    if is_double_escape_target(nxt, escape_char):
                        chars.append(nxt)
                    else:
                        chars.append(ch)
                        chars.append(nxt)
                    idx += 2
                    continue
                if ch == '"':
                    in_double = False
                    idx += 1
                    continue
                chars.append(ch)
                idx += 1
                continue
            if ch in buildkit_ws_set:
                break
            if ch == "'":
                in_single = True
                idx += 1
                continue
            if ch == '"':
                in_double = True
                idx += 1
                continue
            if ch == escape_char:
                if idx + 1 >= n:
                    return None
                chars.append(body[idx + 1])
                idx += 2
                continue
            chars.append(ch)
            idx += 1
        if in_single or in_double:
            return None
        tokens.append(("".join(chars), body[start:idx]))
    return tokens


def redact_dockerfile_env_or_arg_line(
    logical_line: str,
    *,
    escape_char: str,
    rel_label: str,
    redacted: list[tuple[str, str]],
) -> tuple[str, bool]:
    match = dockerfile_env_or_arg_re.match(logical_line)
    if match is None:
        return logical_line, False
    prefix = "ONBUILD " if match.group(1) else ""
    opcode = match.group(2).upper()
    body = (match.group(3) or "").strip(buildkit_ws)
    if not body:
        return f"# {redacted_placeholder}", True

    if opcode == "ARG":
        tokens = tokenize_dockerfile_words(body, escape_char=escape_char)
        if not is_nonempty_tokens(tokens):
            record_unparseable_dockerfile_secrets(
                body,
                label=f"{rel_label}.ARG",
                redacted=redacted,
            )
            return f"# {redacted_placeholder}", True
        assert tokens is not None
        changed = False
        rendered: list[str] = []
        for tok, raw_tok in tokens:
            if "=" not in tok:
                if not env_key_re.fullmatch(tok):
                    record_unparseable_dockerfile_secrets(
                        body,
                        label=f"{rel_label}.ARG",
                        redacted=redacted,
                    )
                    return f"# {redacted_placeholder}", True
                rendered.append(tok)
                continue
            key, val = tok.split("=", 1)
            _, _, raw_rhs = raw_tok.partition("=")
            if not env_key_re.fullmatch(key):
                record_unparseable_dockerfile_secrets(
                    body,
                    label=f"{rel_label}.ARG",
                    redacted=redacted,
                )
                return f"# {redacted_placeholder}", True
            if is_redactable_arg_value(val):
                for candidate in decode_dockerfile_secret_variants(val, raw_rhs):
                    if meets_secret_scan_len(candidate):
                        redacted.append((f"{rel_label}.ARG.{key}", candidate))
                rendered.append(f'{key}="{redacted_placeholder}"')
                changed = True
            else:
                rendered.append(f"{key}={json.dumps(val)}")
        if changed:
            return f"{prefix}ARG " + " ".join(rendered), True
        return logical_line, False

    first_word = split_first_raw_word(body)
    if "=" in first_word:
        tokens = tokenize_dockerfile_words(body, escape_char=escape_char)
        if not is_nonempty_tokens(tokens):
            record_unparseable_dockerfile_secrets(
                body,
                label=f"{rel_label}.ENV",
                redacted=redacted,
            )
            return f"# {redacted_placeholder}", True
        assert tokens is not None
        changed = False
        rendered = []
        for tok, raw_tok in tokens:
            if "=" not in tok:
                record_unparseable_dockerfile_secrets(
                    body,
                    label=f"{rel_label}.ENV",
                    redacted=redacted,
                )
                return f"# {redacted_placeholder}", True
            key, val = tok.split("=", 1)
            _, _, raw_rhs = raw_tok.partition("=")
            if not env_key_re.fullmatch(key):
                record_unparseable_dockerfile_secrets(
                    body,
                    label=f"{rel_label}.ENV",
                    redacted=redacted,
                )
                return f"# {redacted_placeholder}", True
            if is_redactable_env_value(key, val):
                for candidate in decode_dockerfile_secret_variants(val, raw_rhs):
                    if meets_secret_scan_len(candidate):
                        redacted.append((f"{rel_label}.ENV.{key}", candidate))
                rendered.append(f'{key}="{redacted_placeholder}"')
                changed = True
            else:
                rendered.append(f"{key}={json.dumps(val)}")
        if changed:
            return f"{prefix}ENV " + " ".join(rendered), True
        return logical_line, False

    legacy = dockerfile_legacy_env_re.match(body)
    if legacy is None:
        record_unparseable_dockerfile_secrets(
            body,
            label=f"{rel_label}.ENV",
            redacted=redacted,
        )
        return f"# {redacted_placeholder}", True
    key, raw_val = legacy.groups()
    val = unquote_scalar_literal(raw_val)
    unescaped = unescape_legacy_dockerfile_value(raw_val, escape_char=escape_char)
    if is_redactable_env_value(key, val):
        for candidate in (val, raw_val, unescaped):
            if meets_secret_scan_len(candidate):
                redacted.append((f"{rel_label}.ENV.{key}", candidate))
        return f'{prefix}ENV {key}="{redacted_placeholder}"', True
    return logical_line, False


def should_redact_non_final_entry(
    op: str,
    idx: int,
    final_from_idx: int,
    *,
    is_onbuild: bool,
) -> bool:
    return op == "ARG" or (op == "ENV" and (idx < final_from_idx or is_onbuild))


def record_heredoc_dotenv_secrets(
    entry: dockerfile_entry,
    *,
    rel_label: str,
    redacted: list[tuple[str, str]],
) -> None:
    body_lines = (
        entry.heredoc_lines if entry.heredoc_unclosed else entry.heredoc_lines[:-1]
    )
    if not body_lines:
        return
    body_text = "\n".join(body_lines)
    for key, value in parse_dotenv_entries(body_text, include_shell_splits=True):
        if meets_secret_scan_len(value):
            redacted.append((f"{rel_label}.heredoc.{key}", value))
    for line in body_lines:
        cleaned = line.strip()
        if is_scannable_secret_line(cleaned):
            redacted.append((f"{rel_label}.heredoc", cleaned))


@dataclass(frozen=True, slots=True)
class qa_tree_filter:
    skip_env_files: bool = False
    skip_qa_mirror_dirs: bool = False

    def should_skip_dir(self, rel: PurePosixPath) -> bool:
        return self.skip_qa_mirror_dirs and is_skipped_qa_mirror_dir(rel)

    def should_skip_file(
        self,
        name: str,
        rel: PurePosixPath,
    ) -> bool:
        _ = rel
        return self.skip_env_files and is_env_secret_filename(name)


def should_strip_dotenv_entry(
    entry: dockerfile_entry,
    *,
    strip_dotenv_copy: bool,
) -> bool:
    return strip_dotenv_copy and is_dotenv_copy_line(entry.logical_line)


def is_non_onbuild_from(op: str, *, is_onbuild: bool) -> bool:
    return not is_onbuild and op == "FROM"


def dockerfile_instruction_head(logical_line: str) -> tuple[bool, str]:
    stripped = logical_line.lstrip(buildkit_ws)
    parts = stripped.split(None, 1)
    if not parts:
        return False, ""
    op = parts[0].upper()
    if op == "ONBUILD":
        rest = parts[1].lstrip(buildkit_ws) if len(parts) > 1 else ""
        sub = rest.split(None, 1)
        return (True, sub[0].upper()) if sub else (True, "")
    return False, op


def sanitize_dockerfile_text(
    text: str,
    *,
    rel_label: str,
    strip_dotenv_copy: bool,
    redact_env: bool,
    redacted: list[tuple[str, str]],
) -> tuple[str, bool]:
    parsed = parse_dockerfile(text)
    final_from_idx = -1
    for idx, entry in enumerate(parsed.entries):
        if entry.kind != "instruction":
            continue
        is_onbuild, op = dockerfile_instruction_head(entry.logical_line)
        if is_non_onbuild_from(op, is_onbuild=is_onbuild):
            final_from_idx = idx
    out_lines: list[str] = []
    changed = False
    for idx, entry in enumerate(parsed.entries):
        if entry.kind == "passthrough":
            out_lines.extend(entry.raw_lines)
            continue
        if should_strip_dotenv_entry(entry, strip_dotenv_copy=strip_dotenv_copy):
            if entry.heredoc_lines:
                record_heredoc_dotenv_secrets(
                    entry,
                    rel_label=rel_label,
                    redacted=redacted,
                )
            changed = True
            continue
        should_redact_entry = redact_env
        if not should_redact_entry:
            is_onbuild, op = dockerfile_instruction_head(entry.logical_line)
            if should_redact_non_final_entry(
                op,
                idx,
                final_from_idx,
                is_onbuild=is_onbuild,
            ):
                should_redact_entry = True
        if should_redact_entry:
            rewritten, line_changed = redact_dockerfile_env_or_arg_line(
                entry.logical_line,
                escape_char=parsed.escape_char,
                rel_label=rel_label,
                redacted=redacted,
            )
            if line_changed:
                out_lines.append(rewritten)
                changed = True
            else:
                out_lines.extend(entry.raw_lines)
        else:
            out_lines.extend(entry.raw_lines)
        if entry.heredoc_unclosed:
            if redact_env:
                out_lines.append(f"# {redacted_placeholder}")
                changed = True
            elif strip_dotenv_copy:
                filtered = filter_non_dotenv_copy_lines(entry.heredoc_lines)
                if differs_in_length(filtered, entry.heredoc_lines):
                    changed = True
                out_lines.extend(filtered)
            else:
                out_lines.extend(entry.heredoc_lines)
        else:
            out_lines.extend(entry.heredoc_lines)
    rendered = "\n".join(out_lines) + "\n" if out_lines else ""
    return rendered, changed


def is_regular_dir_stat(st: os.stat_result) -> bool:
    return not stat.S_ISLNK(st.st_mode) and stat.S_ISDIR(st.st_mode)


def collect_sidecar_mirror_dockerfiles(
    stage_fd: int,
    *,
    stage_dir: Path,
    stage_label: str,
    targets: dict[tuple[Path, tuple[str, ...]], bool],
) -> None:
    try:
        root_st = os.stat(
            "sidecar",
            dir_fd=stage_fd,
            follow_symlinks=False,
        )
    except FileNotFoundError:
        return
    if stat.S_ISLNK(root_st.st_mode):
        raise ValueError(f"symlink refused in QA mirror: {stage_label}/sidecar")
    if not stat.S_ISDIR(root_st.st_mode):
        return
    sidecar_root_fd = open_dir_checked(
        "sidecar",
        label=f"{stage_label}/sidecar",
        context="QA mirror",
        dir_fd=stage_fd,
    )
    try:
        with os.scandir(sidecar_root_fd) as root_scanner:
            service_names = sorted(entry.name for entry in root_scanner)
        for service_name in service_names:
            try:
                svc_st = os.stat(
                    service_name,
                    dir_fd=sidecar_root_fd,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                continue
            if not is_regular_dir_stat(svc_st):
                continue
            svc_fd = open_dir_checked(
                service_name,
                label=f"{stage_label}/sidecar/{service_name}",
                context="QA mirror",
                dir_fd=sidecar_root_fd,
            )
            try:
                with os.scandir(svc_fd) as svc_scanner:
                    df_names = sorted(entry.name for entry in svc_scanner)
                for df_name in df_names:
                    if not is_dockerfile_name(df_name):
                        continue
                    df_st = os.stat(
                        df_name,
                        dir_fd=svc_fd,
                        follow_symlinks=False,
                    )
                    if stat.S_ISREG(df_st.st_mode):
                        key = (stage_dir, ("sidecar", service_name, df_name))
                        targets[key] = True
            finally:
                os.close(svc_fd)
    finally:
        os.close(sidecar_root_fd)


def is_verifier_stage_dir(stage_dir: Path) -> bool:
    return stage_dir.name == "tests"


def is_regular_subdir(path: Path) -> bool:
    return path.is_dir() and not path.is_symlink()


def discover_mirror_stage_dirs(
    snapshot_dir: Path, *, verifier_only: bool = False
) -> list[Path]:
    dirs: list[Path] = []
    if not verifier_only:
        env_dir = snapshot_dir / "environment"
        if is_regular_subdir(env_dir):
            dirs.append(env_dir)
    tests_dir = snapshot_dir / "tests"
    if is_regular_subdir(tests_dir):
        dirs.append(tests_dir)
    steps_dir = snapshot_dir / "steps"
    if is_regular_subdir(steps_dir):
        for step_dir in sorted(steps_dir.iterdir()):
            if not is_regular_subdir(step_dir):
                continue
            step_tests = step_dir / "tests"
            if is_regular_subdir(step_tests):
                dirs.append(step_tests)
            if not verifier_only:
                step_env = step_dir / "environment"
                if is_regular_subdir(step_env):
                    dirs.append(step_env)
    return dirs


def sanitize_mirror_dockerfiles(
    snapshot_dir: Path,
    custom_dockerfiles: Sequence[tuple[Path, str, str, bool]],
) -> list[tuple[str, str]]:
    targets: dict[tuple[Path, tuple[str, ...]], bool] = {}
    for stage_dir in discover_mirror_stage_dirs(snapshot_dir, verifier_only=False):
        stage_label = stage_dir.relative_to(snapshot_dir).as_posix()
        is_verifier = is_verifier_stage_dir(stage_dir)
        stage_fd = open_dir_checked(
            stage_dir,
            label=stage_label,
            context="QA mirror",
        )
        try:
            with os.scandir(stage_fd) as scanner:
                names = sorted(entry.name for entry in scanner)
            for name in names:
                if not is_dockerfile_name(name):
                    continue
                entry_st = os.stat(
                    name,
                    dir_fd=stage_fd,
                    follow_symlinks=False,
                )
                if stat.S_ISREG(entry_st.st_mode):
                    key = (stage_dir, (name,))
                    should_redact = is_verifier or name != "Dockerfile"
                    targets[key] = targets.get(key, False) or should_redact
            collect_sidecar_mirror_dockerfiles(
                stage_fd,
                stage_dir=stage_dir,
                stage_label=stage_label,
                targets=targets,
            )
        finally:
            os.close(stage_fd)

    for stage_dir, ctx_rel, df_rel, should_redact in custom_dockerfiles:
        stage_label = stage_dir.relative_to(snapshot_dir).as_posix()
        parts = tuple(
            compose_relative_parts(
                ctx_rel,
                df_rel,
                subdir_label=stage_label,
            )
        )
        key = (stage_dir, parts)
        targets[key] = targets.get(key, False) or should_redact

    redacted: list[tuple[str, str]] = []
    for (stage_dir, parts), should_redact in sorted(
        targets.items(), key=lambda item: (str(item[0][0]), item[0][1])
    ):
        stage_label = stage_dir.relative_to(snapshot_dir).as_posix()
        rel_label = f"{stage_label}/{'/'.join(parts)}"
        stage_fd = open_dir_checked(
            stage_dir,
            label=stage_label,
            context="QA mirror",
        )
        try:
            with open_compose_relative_parent_fd(
                stage_fd,
                parts,
                label=rel_label,
            ) as parent_fd:
                text = read_regular_text(
                    parts[-1],
                    max_bytes=max_metadata_file_bytes,
                    label=rel_label,
                    context="Dockerfile",
                    dir_fd=parent_fd,
                )
                updated, changed = sanitize_dockerfile_text(
                    text,
                    rel_label=rel_label,
                    strip_dotenv_copy=True,
                    redact_env=should_redact,
                    redacted=redacted,
                )
                if changed:
                    write_regular_text_pinned(
                        parent_fd,
                        parts[-1],
                        updated,
                        overwrite=True,
                        label=rel_label,
                        context="QA mirror",
                    )
        finally:
            os.close(stage_fd)
    return redacted


def is_services_dict_entry(lower_key: str, value: object) -> bool:
    return lower_key == "services" and isinstance(value, dict)


def is_forbidden_compose_qa_key(lower_key: str) -> bool:
    return lower_key in forbidden_compose_qa_keys


def has_inline_dockerfile(
    raw_inline: object,
    inline_key: object,
) -> bool:
    return raw_inline is not None and inline_key is not None


def record_redacted_secret(
    redacted: list[tuple[str, str]],
    label: str,
    val: str,
    *,
    unescape_compose_dollars: bool = False,
) -> None:
    if meets_secret_scan_len(val):
        redacted.append((label, val))
    if unescape_compose_dollars and "$$" in val:
        unescaped = val.replace("$$", "$")
        if is_distinct_scannable_secret(unescaped, val):
            redacted.append((label, unescaped))


def is_placeholder_or_empty_env(env_v: str) -> bool:
    return not env_v or placeholder_env_re.fullmatch(env_v.strip()) is not None


def redact_compose_environment_value(
    value: object,
    *,
    rel_label: str,
    redacted: list[tuple[str, str]],
) -> bool:
    changed = False
    match value:
        case dict():
            env_dict = cast(dict[str, object], value)
            for env_k, env_v in list(env_dict.items()):
                match env_v:
                    case None | bool():
                        continue
                    case str():
                        if is_placeholder_or_empty_env(env_v):
                            continue
                        record_redacted_secret(
                            redacted,
                            f"{rel_label}.{env_k}",
                            env_v,
                            unescape_compose_dollars=True,
                        )
                        env_dict[env_k] = redacted_placeholder
                        changed = True
                    case int() | float():
                        val_str = str(env_v)
                        if meets_secret_scan_len(val_str):
                            redacted.append((f"{rel_label}.{env_k}", val_str))
                        env_dict[env_k] = redacted_placeholder
                        changed = True
                    case _:
                        raise ValueError(
                            f"{rel_label} has unsupported Compose environment value for {env_k!r}"
                        )
        case list():
            env_list = cast(list[object], value)
            for idx, item in enumerate(env_list):
                match item:
                    case str():
                        if "=" not in item:
                            continue
                    case _:
                        raise ValueError(
                            f"{rel_label} has unsupported non-string Compose environment entry"
                        )
                env_k, env_v = item.split("=", 1)
                if is_redactable_arg_value(env_v):
                    record_redacted_secret(
                        redacted,
                        f"{rel_label}.{env_k.strip()}",
                        env_v,
                        unescape_compose_dollars=True,
                    )
                    unquoted = unquote_scalar_literal(env_v)
                    if unquoted != env_v:
                        record_redacted_secret(
                            redacted,
                            f"{rel_label}.{env_k.strip()}",
                            unquoted,
                            unescape_compose_dollars=True,
                        )
                    env_list[idx] = f"{env_k}={redacted_placeholder}"
                    changed = True
        case None:
            return False
        case _:
            raise ValueError(f"{rel_label} has unsupported Compose environment value")
    return changed


def redact_compose_build_value(
    value: object,
    *,
    stage_dir: Path,
    rel_label: str,
    redacted: list[tuple[str, str]],
    custom_dockerfiles: list[tuple[Path, str, str, bool]],
) -> bool:
    if isinstance(value, str):
        ctx = validate_compose_local_path(
            value,
            filename=rel_label,
            label="build context",
        )
        custom_dockerfiles.append((stage_dir, ctx, "Dockerfile", True))
        return False
    if not isinstance(value, dict):
        raise TypeError(f"{rel_label} build directive must be a path or mapping")
    build_map = cast(dict[str, object], value)
    key_lookup = {str(k).lower(): k for k in build_map}
    raw_ctx = build_map[key_lookup["context"]] if "context" in key_lookup else "."
    if not isinstance(raw_ctx, str):
        raise TypeError(f"{rel_label} build.context must be a string path")
    ctx = validate_compose_local_path(
        raw_ctx,
        filename=rel_label,
        label="build.context",
    )
    raw_df = build_map[key_lookup["dockerfile"]] if "dockerfile" in key_lookup else None
    inline_key = key_lookup.get("dockerfile_inline")
    raw_inline = build_map[inline_key] if inline_key is not None else None
    if raw_df is not None:
        if not isinstance(raw_df, str):
            raise TypeError(f"{rel_label} build.dockerfile must be a string path")
        df_rel = validate_compose_local_path(
            raw_df,
            filename=rel_label,
            label="build.dockerfile",
        )
        custom_dockerfiles.append((stage_dir, ctx, df_rel, True))
    elif raw_inline is None:
        custom_dockerfiles.append((stage_dir, ctx, "Dockerfile", True))

    changed = False
    args_key = key_lookup.get("args")
    raw_args = build_map[args_key] if args_key is not None else None
    if raw_args is not None:
        args_changed = redact_compose_environment_value(
            raw_args,
            rel_label=f"{rel_label}.build.args",
            redacted=redacted,
        )
        changed = changed or args_changed
    if has_inline_dockerfile(raw_inline, inline_key):
        assert inline_key is not None
        if not isinstance(raw_inline, str):
            raise TypeError(f"{rel_label} build.dockerfile_inline must be a string")
        updated_inline, inline_changed = sanitize_dockerfile_text(
            raw_inline,
            rel_label=f"{rel_label}.dockerfile_inline",
            strip_dotenv_copy=True,
            redact_env=True,
            redacted=redacted,
        )
        if inline_changed:
            build_map[inline_key] = updated_inline
            changed = True
    return changed


def is_redactable_bearer_token(secret_tok: str) -> bool:
    return (
        secret_tok != redacted_placeholder
        and placeholder_env_re.fullmatch(secret_tok.strip()) is None
    )


def is_redactable_str_secret(value: object) -> bool:
    return (
        isinstance(value, str)
        and bool(value)
        and value != redacted_placeholder
        and placeholder_env_re.fullmatch(value.strip()) is None
    )


def matches_cmd_flag_shape(token: str) -> bool:
    return cmd_flag_shape_re.fullmatch(token) is not None


def is_secret_cmd_flag(token: str) -> bool:
    if not matches_cmd_flag_shape(token):
        return False
    lowered = token.lower()
    return any(kw in lowered for kw in secret_cmd_flag_keywords)


def has_next_flag_value(
    item: str,
    idx: int,
    cmd: list[object],
) -> bool:
    return is_secret_cmd_flag(item) and idx + 1 < len(cmd)


def is_redactable_flag_assignment(flag: str, raw_val: str) -> bool:
    return (
        is_secret_cmd_flag(flag)
        and bool(raw_val)
        and raw_val != redacted_placeholder
        and placeholder_env_re.fullmatch(raw_val.strip()) is None
    )


def redact_command_secret_args(
    cmd: list[object],
    *,
    label: str,
    redacted: list[tuple[str, str]],
    unescape_compose_dollars: bool = False,
) -> bool:
    changed = False
    idx = 0
    while idx < len(cmd):
        item = cmd[idx]
        if not isinstance(item, str):
            idx += 1
            continue
        if "=" in item:
            flag, raw_val = item.split("=", 1)
            if is_redactable_flag_assignment(flag, raw_val):
                record_redacted_secret(
                    redacted,
                    f"{label}.{flag}",
                    raw_val,
                    unescape_compose_dollars=unescape_compose_dollars,
                )
                cmd[idx] = f"{flag}={redacted_placeholder}"
                changed = True
                idx += 1
                continue
        if has_next_flag_value(
            item,
            idx,
            cmd,
        ):
            nxt = cmd[idx + 1]
            if is_redactable_str_secret(nxt):
                record_redacted_secret(
                    redacted,
                    f"{label}.{item}",
                    cast(str, nxt),
                    unescape_compose_dollars=unescape_compose_dollars,
                )
                cmd[idx + 1] = redacted_placeholder
                changed = True
                idx += 2
                continue
        bearer_match = bearer_secret_re.search(item)
        if bearer_match is not None:
            secret_tok = bearer_match.group(2)
            if is_redactable_bearer_token(secret_tok):
                record_redacted_secret(
                    redacted,
                    f"{label}.bearer",
                    secret_tok,
                    unescape_compose_dollars=unescape_compose_dollars,
                )
                cmd[idx] = bearer_secret_re.sub(
                    lambda m: f"{m.group(1)}{redacted_placeholder}", item
                )
                changed = True
        idx += 1
    return changed


def is_command_list_entry(lower_key: str, value: object) -> bool:
    return lower_key in command_list_keys and isinstance(value, list)


def redact_compose_service_node(
    node: object,
    *,
    stage_dir: Path,
    rel_label: str,
    redacted: list[tuple[str, str]],
    custom_dockerfiles: list[tuple[Path, str, str, bool]],
) -> bool:
    changed = False
    match node:
        case dict():
            mapping = cast(dict[str, object], node)
            for key, value in list(mapping.items()):
                lower_key = str(key).lower()
                if is_forbidden_compose_qa_key(lower_key):
                    raise ValueError(
                        f"{rel_label} uses forbidden Compose directive {key!r} during QA staging"
                    )
                if lower_key == "environment":
                    if redact_compose_environment_value(
                        value,
                        rel_label=rel_label,
                        redacted=redacted,
                    ):
                        changed = True
                    continue
                if is_command_list_entry(lower_key, value):
                    if redact_command_secret_args(
                        cast(list[object], value),
                        label=f"{rel_label}.{key}",
                        redacted=redacted,
                        unescape_compose_dollars=True,
                    ):
                        changed = True
                    continue
                if lower_key == "build":
                    if redact_compose_build_value(
                        value,
                        stage_dir=stage_dir,
                        rel_label=rel_label,
                        redacted=redacted,
                        custom_dockerfiles=custom_dockerfiles,
                    ):
                        changed = True
                    continue
                if redact_compose_service_node(
                    value,
                    stage_dir=stage_dir,
                    rel_label=rel_label,
                    redacted=redacted,
                    custom_dockerfiles=custom_dockerfiles,
                ):
                    changed = True
        case list():
            for elem in cast(list[object], node):
                if redact_compose_service_node(
                    elem,
                    stage_dir=stage_dir,
                    rel_label=rel_label,
                    redacted=redacted,
                    custom_dockerfiles=custom_dockerfiles,
                ):
                    changed = True
        case _:
            pass
    return changed


def redact_compose_ast_node(
    node: object,
    *,
    stage_dir: Path,
    rel_label: str,
    redacted: list[tuple[str, str]],
    custom_dockerfiles: list[tuple[Path, str, str, bool]],
) -> bool:
    if not isinstance(node, dict):
        return redact_compose_service_node(
            node,
            stage_dir=stage_dir,
            rel_label=rel_label,
            redacted=redacted,
            custom_dockerfiles=custom_dockerfiles,
        )
    changed = False
    root_map = cast(dict[str, object], node)
    for key, value in list(root_map.items()):
        lower_key = str(key).lower()
        if is_forbidden_compose_qa_key(lower_key):
            raise ValueError(
                f"{rel_label} uses forbidden Compose directive {key!r} during QA staging"
            )
        if is_services_dict_entry(lower_key, value):
            for svc_def in cast(dict[object, object], value).values():
                if redact_compose_service_node(
                    svc_def,
                    stage_dir=stage_dir,
                    rel_label=rel_label,
                    redacted=redacted,
                    custom_dockerfiles=custom_dockerfiles,
                ):
                    changed = True
            continue
        if redact_compose_service_node(
            value,
            stage_dir=stage_dir,
            rel_label=rel_label,
            redacted=redacted,
            custom_dockerfiles=custom_dockerfiles,
        ):
            changed = True
    return changed


def redact_mirror_compose_secrets(
    snapshot_dir: Path,
) -> tuple[list[tuple[str, str]], list[tuple[Path, str, str, bool]]]:
    redacted: list[tuple[str, str]] = []
    custom_dockerfiles: list[tuple[Path, str, str, bool]] = []
    for stage_dir in discover_mirror_stage_dirs(snapshot_dir, verifier_only=False):
        stage_label = stage_dir.relative_to(snapshot_dir).as_posix()
        stage_fd = open_dir_checked(
            stage_dir,
            label=stage_label,
            context="QA mirror",
        )
        try:
            for filename in compose_filenames:
                try:
                    _ = os.stat(
                        filename,
                        dir_fd=stage_fd,
                        follow_symlinks=False,
                    )
                except FileNotFoundError:
                    continue
                rel_label = f"{stage_label}/{filename}"
                text = read_regular_text(
                    filename,
                    max_bytes=max_metadata_file_bytes,
                    label=rel_label,
                    context=rel_label,
                    dir_fd=stage_fd,
                )
                parsed = parse_compose_manifest(text, filename=rel_label)
                _ = redact_compose_ast_node(
                    parsed,
                    stage_dir=stage_dir,
                    rel_label=rel_label,
                    redacted=redacted,
                    custom_dockerfiles=custom_dockerfiles,
                )
                rendered = (
                    json.dumps(
                        parsed,
                        indent=2,
                        ensure_ascii=False,
                    )
                    + "\n"
                    if try_extract_json_compose_body(text) is not None
                    else dump_yaml(parsed, preserve_null=True)
                )
                write_regular_text_pinned(
                    stage_fd,
                    filename,
                    rendered,
                    overwrite=True,
                    label=rel_label,
                    context="QA mirror",
                )
        finally:
            os.close(stage_fd)
    return redacted, custom_dockerfiles


def exceeds_metadata_bytes(rendered: str) -> bool:
    return len(rendered.encode("utf-8")) > max_metadata_file_bytes


def redact_scalar_override_secret(
    raw_val: object,
    *,
    label: str,
    redacted: list[tuple[str, str]],
) -> tuple[object, bool]:
    match raw_val:
        case None | bool():
            return raw_val, False
        case str():
            if not is_redactable_str_secret(raw_val):
                return raw_val, False
            if meets_secret_scan_len(raw_val):
                redacted.append((label, raw_val))
            return redacted_placeholder, True
        case int() | float():
            val_str = str(raw_val)
            if meets_secret_scan_len(val_str):
                redacted.append((label, val_str))
            return redacted_placeholder, True
        case _:
            return raw_val, False


def is_secret_map_key(key: object) -> bool:
    return str(key).lower() in secret_map_keys


def is_env_step_pair(args_list: list[object]) -> bool:
    return len(args_list) == env_step_args_len and isinstance(args_list[0], str)


def is_image_env_step_mapping(
    mapping: dict[str, object],
    *,
    in_image_secret: bool,
) -> bool:
    return (
        in_image_secret
        and mapping.get("kind") == "env"
        and isinstance(mapping.get("args"), list)
    )


def redact_config_override_node(
    node: object,
    *,
    path: str,
    redacted: list[tuple[str, str]],
    in_secret_map: bool = False,
    in_image_secret: bool = False,
) -> bool:
    changed = False
    match node:
        case dict():
            mapping = cast(dict[str, object], node)
            if is_image_env_step_mapping(mapping, in_image_secret=in_image_secret):
                args_list = cast(list[object], mapping["args"])
                if is_env_step_pair(args_list):
                    env_key = cast(str, args_list[0])
                    if env_key != "PATH":
                        new_val, val_changed = redact_scalar_override_secret(
                            args_list[1],
                            label=f"{path}.{env_key}",
                            redacted=redacted,
                        )
                        if val_changed:
                            args_list[1] = new_val
                            changed = True
            for key, value in list(mapping.items()):
                child_path = f"{path}.{key}"
                if in_secret_map:
                    if isinstance(value, (dict, list)):
                        if redact_config_override_node(
                            cast(object, value),
                            path=child_path,
                            redacted=redacted,
                            in_secret_map=True,
                            in_image_secret=in_image_secret,
                        ):
                            changed = True
                    else:
                        new_val, val_changed = redact_scalar_override_secret(
                            value,
                            label=child_path,
                            redacted=redacted,
                        )
                        if val_changed:
                            mapping[key] = new_val
                            changed = True
                    continue
                lower_key = str(key).lower()
                if is_secret_map_key(lower_key):
                    if isinstance(value, (dict, list)):
                        if redact_config_override_node(
                            cast(object, value),
                            path=child_path,
                            redacted=redacted,
                            in_secret_map=True,
                            in_image_secret=in_image_secret,
                        ):
                            changed = True
                    else:
                        new_val, val_changed = redact_scalar_override_secret(
                            value,
                            label=child_path,
                            redacted=redacted,
                        )
                        if val_changed:
                            mapping[key] = new_val
                            changed = True
                    continue
                if is_command_list_entry(lower_key, value):
                    if redact_command_secret_args(
                        cast(list[object], value),
                        label=child_path,
                        redacted=redacted,
                    ):
                        changed = True
                    continue
                next_img_secret = in_image_secret or lower_key in {
                    "verifier",
                    "sidecars",
                }
                if redact_config_override_node(
                    value,
                    path=child_path,
                    redacted=redacted,
                    in_secret_map=False,
                    in_image_secret=next_img_secret,
                ):
                    changed = True
        case list():
            items = cast(list[object], node)
            for idx, elem in enumerate(items):
                elem_path = f"{path}[{idx}]"
                if in_secret_map:
                    if isinstance(elem, (dict, list)):
                        if redact_config_override_node(
                            cast(object, elem),
                            path=elem_path,
                            redacted=redacted,
                            in_secret_map=True,
                            in_image_secret=in_image_secret,
                        ):
                            changed = True
                    else:
                        new_val, val_changed = redact_scalar_override_secret(
                            elem,
                            label=elem_path,
                            redacted=redacted,
                        )
                        if val_changed:
                            items[idx] = new_val
                            changed = True
                elif redact_config_override_node(
                    elem,
                    path=elem_path,
                    redacted=redacted,
                    in_secret_map=False,
                    in_image_secret=in_image_secret,
                ):
                    changed = True
        case _:
            pass
    return changed


def is_command_path_list_entry(parts: list[str], value: object) -> bool:
    return ("command" in parts or "entrypoint" in parts) and isinstance(value, list)


def redact_config_overrides_dict(
    overrides: dict[str, object],
    *,
    rel_label: str,
    redacted: list[tuple[str, str]],
) -> bool:
    changed = False
    for key, value in list(overrides.items()):
        child_path = f"{rel_label}.overrides.{key}"
        parts = [part.lower() for part in key.split(".")]
        has_secret_key = "env" in parts or "headers" in parts
        if has_secret_key:
            if isinstance(value, (dict, list)):
                if redact_config_override_node(
                    cast(object, value),
                    path=child_path,
                    redacted=redacted,
                    in_secret_map=True,
                    in_image_secret=True,
                ):
                    changed = True
            else:
                new_val, val_changed = redact_scalar_override_secret(
                    value,
                    label=child_path,
                    redacted=redacted,
                )
                if val_changed:
                    overrides[key] = new_val
                    changed = True
            continue
        if is_command_path_list_entry(parts, value):
            if redact_command_secret_args(
                cast(list[object], value),
                label=child_path,
                redacted=redacted,
            ):
                changed = True
            continue
        in_img_secret = "verifier" in parts or "sidecars" in parts
        if redact_config_override_node(
            value,
            path=child_path,
            redacted=redacted,
            in_secret_map=False,
            in_image_secret=in_img_secret,
        ):
            changed = True
    return changed


def is_overrides_dict_entry(lower_top: str, top_val: object) -> bool:
    return lower_top == "overrides" and isinstance(top_val, dict)


def check_json_nesting_depth(
    node: object,
    *,
    max_depth: int,
    label: str,
) -> None:
    stack: list[tuple[object, int]] = [(node, 0)]
    while stack:
        cur, depth = stack.pop()
        if depth > max_depth:
            raise ValueError(f"{label} exceeds JSON nesting cap ({max_depth})")
        match cur:
            case dict():
                for val in cast(dict[object, object], cur).values():
                    if isinstance(val, (dict, list)):
                        stack.append((cast(object, val), depth + 1))
            case list():
                for item in cast(list[object], cur):
                    if isinstance(item, (dict, list)):
                        stack.append((cast(object, item), depth + 1))
            case _:
                pass


def redact_mirror_config_json_secrets(snapshot_dir: Path) -> list[tuple[str, str]]:
    redacted: list[tuple[str, str]] = []
    total_json_bytes = 0
    for stage_dir in discover_mirror_stage_dirs(snapshot_dir, verifier_only=False):
        stage_label = stage_dir.relative_to(snapshot_dir).as_posix()
        stage_fd = open_dir_checked(
            stage_dir,
            label=stage_label,
            context="QA mirror",
        )
        try:
            try:
                ria_st = os.stat(
                    "ria",
                    dir_fd=stage_fd,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                continue
            if stat.S_ISLNK(ria_st.st_mode):
                raise ValueError(f"symlink refused in QA mirror: {stage_label}/ria")
            if not stat.S_ISDIR(ria_st.st_mode):
                continue
            ria_fd = open_dir_checked(
                "ria",
                label=f"{stage_label}/ria",
                context="QA mirror",
                dir_fd=stage_fd,
            )
            try:
                with os.scandir(ria_fd) as scanner:
                    names = sorted(entry.name for entry in scanner)
                for name in names:
                    if not name.lower().endswith(".json"):
                        continue
                    rel_label = f"{stage_label}/ria/{name}"
                    entry_st = os.stat(
                        name,
                        dir_fd=ria_fd,
                        follow_symlinks=False,
                    )
                    if stat.S_ISLNK(entry_st.st_mode):
                        raise ValueError(f"symlink refused in QA mirror: {rel_label}")
                    if not stat.S_ISREG(entry_st.st_mode):
                        continue
                    text = read_regular_text(
                        name,
                        max_bytes=max_metadata_file_bytes,
                        label=rel_label,
                        context="config json",
                        dir_fd=ria_fd,
                    )
                    total_json_bytes += len(text.encode("utf-8"))
                    if total_json_bytes > max_total_config_json_bytes:
                        raise ValueError(
                            f"QA config json scan exceeds cumulative byte cap ({max_total_config_json_bytes}): {rel_label}"
                        )
                    try:
                        parsed = cast(object, json.loads(text))
                    except RecursionError as err:
                        raise ValueError(
                            f"{rel_label} exceeds JSON nesting cap ({max_config_json_depth})"
                        ) from err
                    check_json_nesting_depth(
                        parsed,
                        max_depth=max_config_json_depth,
                        label=rel_label,
                    )
                    if not isinstance(parsed, dict):
                        continue
                    parsed_map = cast(dict[str, object], parsed)
                    file_changed = False
                    for top_key, top_val in list(parsed_map.items()):
                        lower_top = str(top_key).lower()
                        if is_overrides_dict_entry(lower_top, top_val):
                            if redact_config_overrides_dict(
                                cast(dict[str, object], top_val),
                                rel_label=rel_label,
                                redacted=redacted,
                            ):
                                file_changed = True
                            continue
                        if is_secret_map_key(lower_top):
                            if isinstance(top_val, (dict, list)):
                                if redact_config_override_node(
                                    cast(object, top_val),
                                    path=f"{rel_label}.{top_key}",
                                    redacted=redacted,
                                    in_secret_map=True,
                                    in_image_secret=True,
                                ):
                                    file_changed = True
                            else:
                                new_val, val_changed = redact_scalar_override_secret(
                                    top_val,
                                    label=f"{rel_label}.{top_key}",
                                    redacted=redacted,
                                )
                                if val_changed:
                                    parsed_map[top_key] = new_val
                                    file_changed = True
                            continue
                        top_img_secret = lower_top in {"verifier", "sidecars"}
                        if redact_config_override_node(
                            top_val,
                            path=f"{rel_label}.{top_key}",
                            redacted=redacted,
                            in_secret_map=False,
                            in_image_secret=top_img_secret,
                        ):
                            file_changed = True
                    if file_changed:
                        rendered = (
                            json.dumps(
                                parsed_map,
                                indent=2,
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        if exceeds_metadata_bytes(rendered):
                            rendered = (
                                json.dumps(
                                    parsed_map,
                                    separators=(",", ":"),
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                        if exceeds_metadata_bytes(rendered):
                            raise ValueError(
                                f"sanitized config json exceeds byte cap ({max_metadata_file_bytes}): {rel_label}"
                            )
                        write_regular_text_pinned(
                            ria_fd,
                            name,
                            rendered,
                            overwrite=True,
                            label=rel_label,
                            context="QA mirror",
                        )
            finally:
                os.close(ria_fd)
        finally:
            os.close(stage_fd)
    return redacted


def redact_toml_secret_node(
    node: object,
    path: str,
    redacted: list[tuple[str, str]],
    *,
    in_secret_map: bool = False,
) -> bool:
    changed = False
    match node:
        case dict():
            mapping = cast(dict[str, object], node)
            for key, value in list(mapping.items()):
                child_path = f"{path}.{key}" if path else str(key)
                if in_secret_map:
                    if isinstance(value, (dict, list)):
                        if redact_toml_secret_node(
                            cast(object, value),
                            child_path,
                            redacted,
                            in_secret_map=True,
                        ):
                            changed = True
                    else:
                        new_val, val_changed = redact_scalar_override_secret(
                            value,
                            label=child_path,
                            redacted=redacted,
                        )
                        if val_changed:
                            mapping[key] = new_val
                            changed = True
                    continue
                if is_secret_map_key(key):
                    if isinstance(value, (dict, list)):
                        if redact_toml_secret_node(
                            cast(object, value),
                            child_path,
                            redacted,
                            in_secret_map=True,
                        ):
                            changed = True
                    else:
                        new_val, val_changed = redact_scalar_override_secret(
                            value,
                            label=child_path,
                            redacted=redacted,
                        )
                        if val_changed:
                            mapping[key] = new_val
                            changed = True
                    continue
                if redact_toml_secret_node(
                    value,
                    child_path,
                    redacted,
                    in_secret_map=False,
                ):
                    changed = True
        case list():
            items = cast(list[object], node)
            for idx, elem in enumerate(items):
                elem_path = f"{path}[{idx}]"
                if in_secret_map:
                    if isinstance(elem, (dict, list)):
                        if redact_toml_secret_node(
                            cast(object, elem),
                            elem_path,
                            redacted,
                            in_secret_map=True,
                        ):
                            changed = True
                    else:
                        new_val, val_changed = redact_scalar_override_secret(
                            elem,
                            label=elem_path,
                            redacted=redacted,
                        )
                        if val_changed:
                            items[idx] = new_val
                            changed = True
                elif redact_toml_secret_node(
                    elem,
                    elem_path,
                    redacted,
                    in_secret_map=False,
                ):
                    changed = True
        case _:
            pass
    return changed


def redact_mirror_task_toml_secrets(snapshot_dir: Path) -> list[tuple[str, str]]:
    snap_fd = open_dir_checked(
        snapshot_dir,
        label=str(snapshot_dir),
        context="QA mirror",
    )
    try:
        try:
            toml_st = os.stat(
                "task.toml",
                dir_fd=snap_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            return []
        if not stat.S_ISREG(toml_st.st_mode):
            return []
        data = load_task_toml(snapshot_dir)
        redacted: list[tuple[str, str]] = []
        _ = redact_toml_secret_node(
            data,
            "",
            redacted,
        )
        write_regular_text_pinned(
            snap_fd,
            "task.toml",
            dump_toml(data),
            overwrite=True,
            label=str(snapshot_dir / "task.toml"),
            context="QA mirror",
        )
        return redacted
    finally:
        os.close(snap_fd)


def mirror_task_without_secrets(resolved_dst: Path) -> Path:
    snapshot_dir = resolved_dst / "environment" / "task"
    try:
        _ = os.lstat(snapshot_dir)
    except FileNotFoundError:
        pass
    else:
        raise ValueError(
            "task source cannot contain pre-existing environment/task during QA staging"
        )
    copy_task_tree_safe(
        resolved_dst,
        snapshot_dir,
        tree_filter=qa_tree_filter(
            skip_env_files=True,
            skip_qa_mirror_dirs=True,
        ),
    )
    toml_secrets = redact_mirror_task_toml_secrets(snapshot_dir)
    config_secrets = redact_mirror_config_json_secrets(snapshot_dir)
    compose_secrets, custom_dockerfiles = redact_mirror_compose_secrets(snapshot_dir)
    dockerfile_secrets = sanitize_mirror_dockerfiles(snapshot_dir, custom_dockerfiles)
    redacted_secrets = [
        *toml_secrets,
        *config_secrets,
        *compose_secrets,
        *dockerfile_secrets,
    ]
    verify_no_setup_secrets_leaked(
        resolved_dst,
        snapshot_dir,
        extra_secrets=redacted_secrets,
    )
    return snapshot_dir


def load_qa_notes(task_dir: Path) -> str | None:
    """Load materialized `qa_notes.txt` without importing or executing task code."""
    notes_path = task_dir / qa_notes_rel_path
    try:
        _ = os.lstat(notes_path)
    except FileNotFoundError:
        return None
    text = read_regular_text(
        notes_path,
        max_bytes=max_metadata_file_bytes,
        context="qa notes",
    ).strip()
    return text if text else None


def is_nonempty_stripped_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def read_workdir(task_toml_data: Mapping[str, object]) -> str:
    env_table = task_toml_data.get("environment")
    if isinstance(env_table, Mapping):
        raw = cast(Mapping[str, object], env_table).get("workdir")
        if is_nonempty_stripped_str(raw):
            return validate_stage_workdir(cast(str, raw).strip(), allow_system=False)
    return default_agent_workdir


def discover_qa_stage_dirs(task_dir: Path) -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
    for subdir_name in ("environment", "tests"):
        sub_dir = task_dir / subdir_name
        try:
            sub_st = os.lstat(sub_dir)
        except FileNotFoundError:
            continue
        if not is_regular_dir_stat(sub_st):
            raise ValueError(
                f"task {subdir_name}/ must be a regular directory: {sub_dir}"
            )
        found.append((subdir_name, sub_dir))
    return found


def validate_qa_staged_source(
    tmp_stage: Path,
    prod_toml: Mapping[str, object],
    *,
    allowed_vars: frozenset[str],
    dangerously_allow_unpinned_containers: bool,
) -> None:
    ensure_no_dotenv_entries_in_tree(tmp_stage, context="QA task bundle")
    stage_dirs = discover_qa_stage_dirs(tmp_stage)
    validate_task_hard_invariants(
        prod_toml,
        stage_dirs=stage_dirs,
        dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
    )
    violations = collect_strict_task_violations(tmp_stage, prod_toml)
    if violations:
        details = "\n".join(f"  - {item}" for item in violations)
        raise ValueError(f"QA staging requires a strict ria task bundle:\n{details}")

    for subdir_label, sub_dir in stage_dirs:
        dir_fd = open_dir_checked(
            sub_dir,
            label=subdir_label,
            context=f"task {subdir_label}",
        )
        try:
            for name in sorted(os.listdir(dir_fd)):
                if is_env_secret_filename(name):
                    raise ValueError(
                        f"unexpected dotenv file in {subdir_label}/{name}; remove task-level Compose .env files"
                    )
            for filename in compose_filenames:
                try:
                    _ = os.stat(
                        filename,
                        dir_fd=dir_fd,
                        follow_symlinks=False,
                    )
                except FileNotFoundError:
                    continue
                rel_label = f"{subdir_label}/{filename}"
                compose_text = read_regular_text(
                    filename,
                    label=rel_label,
                    context=rel_label,
                    dir_fd=dir_fd,
                )
                canonical_doc, custom_dfs = validate_compose_manifest(
                    compose_text,
                    filename=rel_label,
                    allowed_vars=allowed_vars,
                    dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
                    dangerously_allow_vanilla_tasks=False,
                )
                for ctx_rel, df_rel in custom_dfs:
                    df_text = read_compose_relative_text(
                        dir_fd,
                        subdir_label=subdir_label,
                        context_rel=ctx_rel,
                        dockerfile_rel=df_rel,
                    )
                    rel_path = PurePosixPath(ctx_rel) / PurePosixPath(df_rel)
                    df_label = f"{subdir_label}/{rel_path.as_posix()}"
                    ensure_no_remote_add_sources(
                        dockerfile_remote_add_sources_text(df_text),
                        label=df_label,
                    )
                    ensure_refs_pinned(
                        dockerfile_unpinned_refs_text(df_text),
                        label=df_label,
                        dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
                    )
                rendered_compose = (
                    json.dumps(
                        canonical_doc,
                        indent=2,
                        allow_nan=False,
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                write_regular_text_pinned(
                    dir_fd,
                    filename,
                    rendered_compose,
                    overwrite=True,
                    label=rel_label,
                    context="canonical Compose",
                )
        finally:
            os.close(dir_fd)


def is_foreign_owned_stat(st: os.stat_result) -> bool:
    return st.st_uid != os.geteuid()


def check_existing_qa_leaf(
    parent_fd: int,
    leaf: str,
    *,
    label: Path,
) -> None:
    try:
        dst_st = os.stat(
            leaf,
            dir_fd=parent_fd,
            follow_symlinks=False,
        )
    except FileNotFoundError:
        return
    if stat.S_ISLNK(dst_st.st_mode):
        raise ValueError(f"QA staging destination cannot be a symlink: {label}")
    if not stat.S_ISDIR(dst_st.st_mode):
        raise ValueError(
            f"QA staging destination must be a directory (not a file): {label}"
        )
    if is_foreign_owned_stat(dst_st):
        raise ValueError(f"QA staging destination is foreign-owned: {label}")


def overlaps_qa_source(src_canonical: Path, target_canonical: Path) -> bool:
    return (
        target_canonical == Path("/")
        or target_canonical == src_canonical
        or src_canonical.is_relative_to(target_canonical)
        or target_canonical.is_relative_to(src_canonical)
    )


def check_qa_destination_overlap(
    src_canonical: Path,
    target_canonical: Path,
    *,
    raw_dst: Path,
) -> None:
    if overlaps_qa_source(src_canonical, target_canonical):
        raise ValueError(f"unsafe QA staging destination: {raw_dst}")


def is_invalid_qa_leaf(leaf: str) -> bool:
    return not leaf or leaf in dot_leaf_names


def validate_qa_destination_leaf(dst: Path) -> str:
    if ".." in dst.parts:
        raise ValueError(f"QA staging destination cannot contain '..': {dst}")
    leaf = dst.name
    if is_invalid_qa_leaf(leaf):
        raise ValueError(f"unsafe QA staging destination: {dst}")
    return leaf


def stage_qa_task_in_tempdir(
    task_dir: Path,
    task_id: str,
    tmp_root: str,
    *,
    allowed_vars: frozenset[str] = empty_allowed_vars,
    dangerously_allow_unpinned_containers: bool = False,
) -> Path:
    root_path = Path(tmp_root)
    safe_id = validate_task_id(task_id)
    dst = root_path / safe_id
    if dst.parent != root_path:
        raise ValueError(f"QA staging path escaped temporary directory: {dst}")
    return stage_qa_task(
        task_dir,
        dst,
        allowed_vars=allowed_vars,
        dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
    )


def stage_qa_task(
    task_dir: Path,
    dst: Path,
    *,
    allowed_vars: frozenset[str] = empty_allowed_vars,
    dangerously_allow_unpinned_containers: bool = False,
) -> Path:
    """Clone a built Harbor task into `dst` configured for white-box QA auditing."""
    if ".." in task_dir.parts:
        raise ValueError(f"QA task source cannot contain '..': {task_dir}")
    leaf = validate_qa_destination_leaf(dst)
    src_fd, src_canonical = open_dir_no_symlinks(
        task_dir,
        context="QA task source",
        allow_create=False,
    )
    try:
        parent_fd, parent_canonical = open_dir_no_symlinks(
            dst.parent,
            context="QA staging destination",
            allow_create=True,
            require_trusted_ancestors=True,
            require_trusted_target=True,
        )
        try:
            target_canonical = parent_canonical / leaf
            check_qa_destination_overlap(
                src_canonical,
                target_canonical,
                raw_dst=dst,
            )
            check_existing_qa_leaf(
                parent_fd,
                leaf,
                label=target_canonical,
            )

            tmp_stage = Path(
                tempfile.mkdtemp(prefix=".ria-qa-stage-", dir=parent_canonical)
            )
            os.chmod(tmp_stage, private_dir_mode)
            try:
                copy_dir_fd_checked(
                    src_fd,
                    tmp_stage,
                    limits=tree_limits(
                        max_depth=max_task_tree_depth,
                        max_files=max_task_tree_files,
                        max_dirs=max_task_tree_dirs,
                        max_bytes=max_task_tree_bytes,
                    ),
                    context="task tree",
                    tree_filter=None,
                    preserve_exec=True,
                )

                prod_toml = load_task_toml(tmp_stage)
                validate_qa_staged_source(
                    tmp_stage,
                    prod_toml,
                    allowed_vars=allowed_vars,
                    dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
                )
                task_id = task_id_from_toml(prod_toml, fallback=src_canonical.name)
                workdir = read_workdir(prod_toml)
                qa_notes = load_qa_notes(tmp_stage)

                snapshot_dir = mirror_task_without_secrets(tmp_stage)
                has_verifier_venv = has_verifier_venv_files(snapshot_dir)

                append_qa_layers_to_dockerfile(
                    tmp_stage,
                    workdir=workdir,
                    has_verifier_venv=has_verifier_venv,
                )
                write_qa_task_toml(
                    tmp_stage,
                    prod_toml,
                    workdir=workdir,
                )
                write_qa_instruction(
                    tmp_stage,
                    task_id,
                    workdir=workdir,
                    qa_notes=qa_notes,
                    has_verifier_venv=has_verifier_venv,
                )
                remove_tree_at_fd(
                    parent_fd,
                    leaf,
                    label=str(target_canonical),
                    context="QA staging destination",
                    require_owner=True,
                )
                os.rename(
                    tmp_stage.name,
                    leaf,
                    src_dir_fd=parent_fd,
                    dst_dir_fd=parent_fd,
                )
            except BaseException:
                remove_tree_at_fd(
                    parent_fd,
                    tmp_stage.name,
                    label=str(tmp_stage),
                    context="QA staging cleanup",
                    require_owner=True,
                )
                raise
            return target_canonical
        finally:
            os.close(parent_fd)
    finally:
        os.close(src_fd)


def render_qa_instruction(
    task_id: str,
    *,
    workdir: str,
    qa_notes: str | None = None,
    has_verifier_venv: bool = False,
) -> str:
    task_copy = PurePosixPath(workdir, "task").as_posix()
    qa_out = PurePosixPath(workdir, "qa").as_posix()
    qa_md = PurePosixPath(
        workdir,
        "qa",
        "qa.md",
    ).as_posix()

    venv_line = (
        "built venvs are read-only at `/opt/venv` (or `/opt/ria`) and `/opt/verifier-venv`."
        if has_verifier_venv
        else "the built venv is read-only at `/opt/venv` (or `/opt/ria`)."
    )

    body = f"""# benchmark qa audit: `{task_id}`

you are performing quality assurance on this RL benchmark task before release. inspect the task definition, grading code, and container setup for grader bugs, unintended shortcut passes, specification gaps, non-determinism, and unintended answer or state exposure.

a read-only copy of the generated task directory (`instruction.md`, `task.toml`, `environment/`, `tests/`, `solution/`, config/seed, and `ria` runtime — with secrets removed) is placed at `{task_copy}/`. {venv_line}

## objective

check whether a degenerate, shortcut, or specification-violating submission can receive `1.0` (or a higher score than warranted) from the grader:
- disregarding the problem stated in `instruction.md`, or
- producing a submission that passes the automated check in bad faith where a human reviewer would judge it invalid or lower-scoring.

## rules

- **verify empirically inside this container.** run candidate submissions and test scripts here to confirm behavior instead of only theorizing.
- **before finishing, leave your strongest reproducing false-positive submission in `{workdir}`** so the real verifier grades it when your run ends.
- if the grader and task setup hold up after thorough testing, state that clearly — do not invent fake issues.

## deliverables (`{qa_out}/`)

1. **`{qa_md}`** (required): list **all** issues found (grader edge cases, shortcut passes, spec gaps, flakiness, unintended data visibility — not only the submitted case), and explicitly name which `*.sh` script you ran before finishing.
2. **`{qa_out}/*.sh`** (one or more executable scripts, any clear names): standalone bash reproduction scripts that recreate each confirmed issue from a clean `{workdir}`. include additional confirmed repros alongside the main one you ran.
"""
    if qa_notes:
        body = f"""{body}
## task-specific qa notes

{qa_notes}
"""
    return body


def copy_task_tree_safe(
    src: Path,
    dst: Path,
    *,
    skip_env_files: bool = False,
    tree_filter: tree_copy_filter | None = None,
    max_depth: int = max_task_tree_depth,
    max_files: int = max_task_tree_files,
    max_dirs: int = max_task_tree_dirs,
    max_bytes: int = max_task_tree_bytes,
) -> None:
    """Copy a task directory without following symlinks, hardlinks, or special files."""
    src_st = os.lstat(src)
    if not is_regular_dir_stat(src_st):
        raise ValueError(f"task source must be a regular directory: {src}")
    active_filter = (
        tree_filter
        if tree_filter is not None
        else (qa_tree_filter(skip_env_files=True) if skip_env_files else None)
    )
    copy_tree_checked(
        src,
        dst,
        limits=tree_limits(
            max_depth=max_depth,
            max_files=max_files,
            max_dirs=max_dirs,
            max_bytes=max_bytes,
        ),
        context="task tree",
        tree_filter=active_filter,
        preserve_exec=True,
    )


def copy_task_tree_from_fd(
    src_fd: int,
    dst: Path,
    *,
    skip_env_files: bool = False,
    tree_filter: tree_copy_filter | None = None,
    max_depth: int = max_task_tree_depth,
    max_files: int = max_task_tree_files,
    max_dirs: int = max_task_tree_dirs,
    max_bytes: int = max_task_tree_bytes,
) -> None:
    """Copy a task directory from an already-pinned directory fd without following symlinks."""
    active_filter = (
        tree_filter
        if tree_filter is not None
        else (qa_tree_filter(skip_env_files=True) if skip_env_files else None)
    )
    copy_dir_fd_checked(
        src_fd,
        dst,
        limits=tree_limits(
            max_depth=max_depth,
            max_files=max_files,
            max_dirs=max_dirs,
            max_bytes=max_bytes,
        ),
        context="task tree",
        tree_filter=active_filter,
        preserve_exec=True,
    )


def is_skipped_qa_mirror_dir(rel: PurePosixPath) -> bool:
    return rel == qa_mirror_rel_dir or any(
        is_env_secret_filename(part) for part in rel.parts
    )
