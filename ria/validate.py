import math
import os
import shlex
import stat
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import cast

from ria.agent import parse_baked_agent_specs
from ria.codegen import (
    allowed_ria_bins,
    harbor_schema_version,
    render_agent_setup_command,
    render_verifier_test_sh,
)
from ria.compose import compose_filenames, parse_compose_manifest
from ria.container import (
    buildkit_ws,
    buildkit_ws_set,
    dockerfile_remote_add_sources_text,
    dockerfile_unpinned_refs_text,
    ensure_no_remote_add_sources,
    ensure_refs_pinned,
    env_key_re,
    is_digest_pinned_ref,
    parse_dockerfile,
    validate_env_key,
)
from ria.fs import (
    exec_bit_mask,
    has_unsafe_terminal_chars,
    max_metadata_file_bytes,
    open_dir_checked,
    read_regular_text,
    sanitize_terminal_text,
    validate_task_id,
)
from ria.harbor import (
    has_control_chars,
    is_blocked_agent_env_key,
    resolve_allowed_hosts_dns,
    sidecar_artifact_root,
    validate_agent_env_key,
    validate_agent_user,
    validate_allowed_hosts,
    validate_sidecar_name,
    validate_stage_env_key,
    validate_stage_workdir,
)

strict_network_modes = frozenset({"no-network", "allowlist"})
canonical_compose_filename = "docker-compose.yaml"
strict_root_keys = frozenset(
    {
        "schema_version",
        "metadata",
        "artifacts",
        "environment",
        "agent",
        "verifier",
    }
)
strict_metadata_ria_keys = frozenset({"agents"})
strict_resource_keys = frozenset(
    {"cpus", "gpus", "gpu_types", "memory_mb", "storage_mb"}
)
strict_agent_keys = frozenset({"user", "timeout_sec", "network_mode", "allowed_hosts"})
strict_environment_keys = (
    frozenset({"network_mode", "allowed_hosts", "workdir", "env", "healthcheck"})
    | strict_resource_keys
)
strict_healthcheck_keys = frozenset({"command", "timeout_sec", "retries"})
strict_verifier_keys = frozenset(
    {
        "environment_mode",
        "user",
        "timeout_sec",
        "network_mode",
        "allowed_hosts",
        "env",
        "environment",
    }
)
strict_verifier_environment_keys = (
    frozenset({"network_mode", "allowed_hosts", "workdir"}) | strict_resource_keys
)
strict_artifact_keys = frozenset({"source", "service"})
setup_cmd_tokens_len = 8
setup_cmd_prefix_end = 5
legacy_env_parts_count = 2
env_or_arg_opcodes = frozenset({"ENV", "ARG"})
allowed_empty_mcp_paths = frozenset({("environment",), ("verifier", "environment")})


def is_allowed_agy_auto_update_disable(
    opcode: str,
    key: str,
    val: str,
) -> bool:
    return (
        opcode == "ENV"
        and key == "AGY_CLI_DISABLE_AUTO_UPDATE"
        and val.strip().strip('"').strip("'").lower() == "true"
    )


def is_under_unsafe_path_prefix(norm_str: str, bad: str) -> bool:
    return norm_str == bad or norm_str.startswith(f"{bad}/")


def validate_agent_dockerfile_path_value(
    raw_val: str,
    *,
    label: str,
    opcode: str,
) -> None:
    cleaned = raw_val.strip().strip('"').strip("'")
    if not cleaned:
        raise ValueError(f"{label} cannot set empty PATH via {opcode}")
    for seg in cleaned.split(":"):
        if not seg:
            raise ValueError(
                f"{label} cannot include empty PATH entry in {opcode}: {raw_val!r}"
            )
        if seg.startswith("$"):
            continue
        if not seg.startswith("/"):
            raise ValueError(
                f"{label} cannot include relative PATH entry in {opcode}: {seg!r}"
            )
        norm = PurePosixPath(seg)
        if ".." in norm.parts:
            raise ValueError(
                f"{label} cannot include '..' in PATH entry in {opcode}: {seg!r}"
            )
        norm_str = norm.as_posix()
        for bad in unsafe_dockerfile_path_prefixes:
            if is_under_unsafe_path_prefix(norm_str, bad):
                raise ValueError(
                    f"{label} cannot add untrusted directory {seg!r} to PATH via {opcode}"
                )


def is_legacy_env_pair(legacy: list[str]) -> bool:
    return len(legacy) == legacy_env_parts_count


def is_preserved_double_escape_target(nxt: str, escape_char: str) -> bool:
    return nxt in {'"', escape_char, "$"}


def is_double_quote_escape(
    ch: str,
    escape_char: str,
    idx: int,
    length: int,
) -> bool:
    return ch == escape_char and idx + 1 < length


def tokenize_dockerfile_env_words(body: str, *, escape_char: str) -> list[str] | None:
    tokens: list[str] = []
    n = len(body)
    idx = 0
    while idx < n:
        while idx < n and body[idx] in buildkit_ws_set:
            idx += 1
        if idx >= n:
            break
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
                if is_double_quote_escape(
                    ch,
                    escape_char,
                    idx,
                    n,
                ):
                    nxt = body[idx + 1]
                    if is_preserved_double_escape_target(nxt, escape_char):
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
        tokens.append("".join(chars))
    return tokens


def is_skipped_env_instruction(opcode: str, rest: str) -> bool:
    return opcode not in env_or_arg_opcodes or not rest


def validate_agent_dockerfile_env_keys(df_text: str, *, label: str) -> None:
    parsed = parse_dockerfile(df_text)
    for entry in parsed.entries:
        if entry.kind != "instruction":
            continue
        line = entry.logical_line.lstrip(buildkit_ws)
        parts = line.split(None, 1)
        if not parts:
            continue
        opcode = parts[0].upper()
        rest = parts[1].lstrip(buildkit_ws) if len(parts) > 1 else ""
        if opcode == "ONBUILD":
            sub_parts = rest.split(None, 1)
            if not sub_parts:
                continue
            opcode = sub_parts[0].upper()
            rest = sub_parts[1].lstrip(buildkit_ws) if len(sub_parts) > 1 else ""
        if is_skipped_env_instruction(opcode, rest):
            continue
        pairs: list[tuple[str, str, bool]] = []
        if opcode == "ARG":
            tokens = tokenize_dockerfile_env_words(rest, escape_char=parsed.escape_char)
            if tokens is None:
                raise ValueError(f"{label} has unparseable ARG instruction")
            for tok in tokens:
                key, sep, val = tok.partition("=")
                pairs.append((key, val, bool(sep)))
        else:
            first_word = rest.split(None, 1)[0]
            if "=" in first_word:
                tokens = tokenize_dockerfile_env_words(
                    rest, escape_char=parsed.escape_char
                )
                if tokens is None:
                    raise ValueError(f"{label} has unparseable ENV instruction")
                for tok in tokens:
                    if "=" not in tok:
                        raise ValueError(f"{label} has malformed ENV instruction")
                    key, _, val = tok.partition("=")
                    pairs.append((key, val, True))
            else:
                legacy = rest.split(None, 1)
                if is_legacy_env_pair(legacy):
                    pairs.append((legacy[0], legacy[1], True))
        for key, val, has_value in pairs:
            if not env_key_re.fullmatch(key):
                continue
            if key == "PATH":
                if has_value:
                    validate_agent_dockerfile_path_value(
                        val,
                        label=label,
                        opcode=opcode,
                    )
                continue
            if is_allowed_agy_auto_update_disable(
                opcode,
                key,
                val,
            ):
                continue
            if is_blocked_agent_env_key(key):
                raise ValueError(
                    f"{label} cannot set restricted agent {opcode} key: {key!r}"
                )


def is_dockerfile_basename(name: str) -> bool:
    return name.lower() == "dockerfile"


def validate_modal_verifier_user(
    verifier_map: Mapping[str, object], *, label: str
) -> None:
    raw_user = verifier_map.get("user")
    match raw_user:
        case None:
            return
        case str() if raw_user == "root":
            return
        case bool() | int() | str():
            try:
                _ = validate_agent_user(raw_user)
            except (TypeError, ValueError) as err:
                raise ValueError(
                    f"task.toml {label}.user invalid on -e modal: {err}"
                ) from err
        case _:
            raise ValueError(
                f"task.toml {label}.user must be 'root' or a named non-root POSIX username on -e modal: {raw_user!r}"
            )


def is_nonempty_mapping(value: object) -> bool:
    return isinstance(value, Mapping) and bool(cast(Mapping[object, object], value))


def reject_non_separate_verifier_env(
    verifier_map: Mapping[str, object],
    *,
    label: str,
    effective_mode: str,
) -> None:
    if effective_mode == "separate":
        return
    raw_env = verifier_map.get("env")
    if is_nonempty_mapping(raw_env):
        raise ValueError(
            f"task.toml {label}.env cannot inject verifier secrets when effective {label}.environment_mode is not 'separate'"
        )
    v_env_table = verifier_map.get("environment")
    if isinstance(v_env_table, Mapping):
        nested_env = cast(Mapping[str, object], v_env_table).get("env")
        if is_nonempty_mapping(nested_env):
            raise ValueError(
                f"task.toml {label}.environment.env cannot inject verifier secrets when effective {label}.environment_mode is not 'separate'"
            )


def is_nonempty_stripped_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def validate_docker_image_pin(
    table: Mapping[str, object],
    *,
    label: str,
    dangerously_allow_unpinned_containers: bool,
) -> None:
    docker_img = table.get("docker_image")
    if is_nonempty_stripped_str(docker_img):
        cleaned = cast(str, docker_img).strip()
        if not is_digest_pinned_ref(cleaned):
            ensure_refs_pinned(
                (cleaned,),
                label=f"task.toml {label}.docker_image",
                dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
            )


def validate_stage_env_keys(
    table: Mapping[str, object],
    *,
    label: str,
    is_agent_env: bool = False,
) -> None:
    raw_env = table.get("env")
    if not isinstance(raw_env, Mapping):
        return
    for key in cast(Mapping[object, object], raw_env):
        match key:
            case str():
                if is_agent_env:
                    _ = validate_agent_env_key(key, label=f"task.toml {label}.env")
                else:
                    _ = validate_stage_env_key(key, label=f"task.toml {label}.env")
            case _:
                raise ValueError(f"task.toml {label}.env key must be a string: {key!r}")


def validate_modal_agent_user(
    agent_map: Mapping[str, object],
    *,
    label: str,
    require_explicit: bool = False,
) -> None:
    raw_user = agent_map.get("user")
    match raw_user:
        case None:
            if require_explicit:
                raise ValueError(
                    f"task.toml {label}.user is required on -e modal and must be a named non-root POSIX username"
                )
            return
        case bool() | int() | str():
            try:
                _ = validate_agent_user(raw_user)
            except (TypeError, ValueError) as err:
                raise ValueError(
                    f"task.toml {label}.user invalid on -e modal: {err}"
                ) from err
        case _:
            raise ValueError(
                f"task.toml {label}.user must be a named non-root POSIX username on -e modal: {raw_user!r}"
            )


def is_string_list(value: object) -> bool:
    return isinstance(value, list) and all(
        isinstance(item, str) for item in cast(list[object], value)
    )


def validate_allowed_hosts_field(
    table: Mapping[str, object],
    *,
    label: str,
    resolve_hosts: bool = False,
) -> None:
    allowed_hosts = table.get("allowed_hosts")
    if allowed_hosts is None:
        return
    if not is_string_list(allowed_hosts):
        raise ValueError(
            f"task.toml {label}.allowed_hosts must be a list of host strings"
        )
    normalized = validate_allowed_hosts(cast(list[str], allowed_hosts))
    if resolve_hosts:
        resolve_allowed_hosts_dns(normalized, label=f"task.toml {label}.allowed_hosts")


def validate_stage_hard_invariants(
    container_map: Mapping[str, object],
    *,
    prefix: str,
    dangerously_allow_unpinned_containers: bool,
    env_backend: str = "docker",
    is_root: bool = False,
    effective_verifier_mode: str = "shared",
    resolve_hosts: bool = False,
) -> None:
    agent_table = container_map.get("agent")
    if isinstance(agent_table, Mapping):
        agent_map = cast(Mapping[str, object], agent_table)
        validate_allowed_hosts_field(
            agent_map,
            label=f"{prefix}agent",
            resolve_hosts=resolve_hosts,
        )
        if env_backend == "modal":
            validate_modal_agent_user(
                agent_map,
                label=f"{prefix}agent",
                require_explicit=is_root,
            )
    elif env_backend == "modal" and is_root:
        raise ValueError(
            "task.toml missing required [agent] table with explicit non-root 'user' on -e modal"
        )
    solution_table = container_map.get("solution")
    if isinstance(solution_table, Mapping):
        sol_map = cast(Mapping[str, object], solution_table)
        validate_stage_env_keys(sol_map, label=f"{prefix}solution")
    env_table = container_map.get("environment")
    if isinstance(env_table, Mapping):
        env_map = cast(Mapping[str, object], env_table)
        validate_allowed_hosts_field(
            env_map,
            label=f"{prefix}environment",
            resolve_hosts=resolve_hosts,
        )
        validate_stage_env_keys(
            env_map,
            label=f"{prefix}environment",
            is_agent_env=True,
        )
        validate_docker_image_pin(
            env_map,
            label=f"{prefix}environment",
            dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
        )
    verifier_table = container_map.get("verifier")
    if isinstance(verifier_table, Mapping):
        v_map = cast(Mapping[str, object], verifier_table)
        reject_non_separate_verifier_env(
            v_map,
            label=f"{prefix}verifier",
            effective_mode=effective_verifier_mode,
        )
        validate_allowed_hosts_field(
            v_map,
            label=f"{prefix}verifier",
            resolve_hosts=resolve_hosts,
        )
        validate_stage_env_keys(v_map, label=f"{prefix}verifier")
        if env_backend == "modal":
            validate_modal_verifier_user(v_map, label=f"{prefix}verifier")
        v_env_table = v_map.get("environment")
        if isinstance(v_env_table, Mapping):
            ve_map = cast(Mapping[str, object], v_env_table)
            validate_allowed_hosts_field(
                ve_map,
                label=f"{prefix}verifier.environment",
                resolve_hosts=resolve_hosts,
            )
            validate_stage_env_keys(ve_map, label=f"{prefix}verifier.environment")
            validate_docker_image_pin(
                ve_map,
                label=f"{prefix}verifier.environment",
                dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
            )


def is_nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value)


def resolve_step_verifier_mode(
    step_map: Mapping[str, object], *, root_mode: str
) -> str:
    verifier_table = step_map.get("verifier")
    if isinstance(verifier_table, Mapping):
        v_map = cast(Mapping[str, object], verifier_table)
        raw_mode = v_map.get("environment_mode")
        if is_nonempty_str(raw_mode):
            return cast(str, raw_mode)
        if isinstance(v_map.get("environment"), Mapping):
            return "separate"
    return root_mode


def resolve_root_verifier_mode(task_toml: Mapping[str, object]) -> str:
    verifier_table = task_toml.get("verifier")
    if isinstance(verifier_table, Mapping):
        v_map = cast(Mapping[str, object], verifier_table)
        raw_mode = v_map.get("environment_mode")
        if is_nonempty_str(raw_mode):
            return cast(str, raw_mode)
        if isinstance(v_map.get("environment"), Mapping):
            return "separate"
    return "shared"


def is_allowed_empty_mcp_servers(path: tuple[str, ...], val: object) -> bool:
    return path in allowed_empty_mcp_paths and val == []


def validate_no_mcp_servers(node: object, path: tuple[str, ...] = ()) -> None:
    match node:
        case Mapping():
            mapping = cast(Mapping[object, object], node)
            for key, val in mapping.items():
                key_str = str(key)
                if key_str == "mcp_servers":
                    if is_allowed_empty_mcp_servers(path, val):
                        continue
                    prefix = sanitize_terminal_text(".".join((*path, key_str)))
                    raise ValueError(f"task.toml {prefix} is forbidden")
                validate_no_mcp_servers(val, (*path, key_str))
        case list() | tuple():
            for idx, item in enumerate(cast(Sequence[object], node)):
                validate_no_mcp_servers(item, (*path, f"[{idx}]"))
        case _:
            pass


def has_complete_verifier_context(
    task_id: str | None,
    hc_ria_bin: str | None,
    hc_task_spec: str | None,
    agent_workdir: PurePosixPath | None,
    verifier_workdir: PurePosixPath | None,
) -> bool:
    return (
        task_id is not None
        and hc_ria_bin is not None
        and hc_task_spec is not None
        and agent_workdir is not None
        and verifier_workdir is not None
    )


def dir_contains_exact_name(dir_fd: int, name: str) -> bool:
    with os.scandir(dir_fd) as scanner:
        return any(entry.name == name for entry in scanner)


def is_missing_exec_bit(st: os.stat_result, *, require_exec: bool) -> bool:
    return require_exec and (st.st_mode & exec_bit_mask) == 0


def is_non_regular_or_symlink(st: os.stat_result) -> bool:
    return stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode)


def check_regular_file_at(
    base_fd: int,
    rel_parts: Sequence[str],
    *,
    label: str,
    require_exec: bool = False,
) -> str | None:
    opened_fds: list[int] = []
    cur_fd = base_fd
    try:
        for segment in rel_parts[:-1]:
            if not dir_contains_exact_name(cur_fd, segment):
                return f"missing or invalid directory for {label}"
            try:
                cur_fd = open_dir_checked(
                    segment,
                    label=label,
                    context="task bundle",
                    dir_fd=cur_fd,
                )
            except FileNotFoundError, ValueError, OSError:
                return f"missing or invalid directory for {label}"
            opened_fds.append(cur_fd)
        if not dir_contains_exact_name(cur_fd, rel_parts[-1]):
            return f"missing required file: {label}"
        try:
            st = os.stat(
                rel_parts[-1],
                dir_fd=cur_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            return f"missing required file: {label}"
        except OSError:
            return f"unreadable required file: {label}"
        if is_non_regular_or_symlink(st):
            return f"required file must be a regular non-symlink file: {label}"
        if is_missing_exec_bit(st, require_exec=require_exec):
            return f"required file must be executable: {label}"
        return None
    finally:
        for fd in reversed(opened_fds):
            os.close(fd)


def is_escaping_rel_parts(rel_parts: list[str]) -> bool:
    return not rel_parts or ".." in rel_parts


def collect_nonzero_posix_parts(rel_posix: PurePosixPath) -> list[str]:
    return [part for part in rel_posix.parts if part not in {"", "."}]


def is_invalid_spec_rel_path(rel_str: str) -> bool:
    return (
        not rel_str.endswith(".py")
        or has_control_chars(rel_str)
        or has_unsafe_terminal_chars(rel_str)
        or "\\" in rel_str
    )


def is_invalid_spec_identifier(sep: str, cls_name: str) -> bool:
    return not sep or not cls_name.isidentifier() or has_unsafe_terminal_chars(cls_name)


def verify_task_spec_in_stage(
    stage_fd: int,
    *,
    stage_label: str,
    task_spec: str,
) -> str | None:
    safe_spec = sanitize_terminal_text(task_spec)
    raw_path, sep, cls_name = task_spec.rpartition(":")
    if is_invalid_spec_identifier(sep, cls_name):
        return f"invalid task spec identifier in healthcheck: {safe_spec!r}"
    if not raw_path.startswith("/ria/src/"):
        return f"task spec must reside under /ria/src/: {safe_spec!r}"
    rel_str = raw_path.removeprefix("/ria/src/")
    if is_invalid_spec_rel_path(rel_str):
        return f"task spec path must be a clean .py path under /ria/src/: {safe_spec!r}"
    rel_posix = PurePosixPath(rel_str)
    if rel_posix.is_absolute():
        return f"task spec path must be relative under /ria/src/: {safe_spec!r}"
    rel_parts = collect_nonzero_posix_parts(rel_posix)
    if is_escaping_rel_parts(rel_parts):
        return f"task spec path cannot escape /ria/src/: {safe_spec!r}"
    return check_regular_file_at(
        stage_fd,
        ("ria", "src", *rel_parts),
        label=f"{stage_label}/ria/src/{'/'.join(rel_parts)}",
    )


def check_dir_at(
    base_fd: int,
    rel_parts: Sequence[str],
    *,
    label: str,
) -> str | None:
    opened_fds: list[int] = []
    cur_fd = base_fd
    try:
        for segment in rel_parts:
            try:
                cur_fd = open_dir_checked(
                    segment,
                    label=label,
                    context="task bundle",
                    dir_fd=cur_fd,
                )
            except FileNotFoundError, ValueError, OSError:
                return f"missing or invalid required directory: {label}"
            opened_fds.append(cur_fd)
        return None
    finally:
        for fd in reversed(opened_fds):
            os.close(fd)


def is_non_canonical_dockerfile_name(name: str) -> bool:
    return name.lower() == "dockerfile" and name != "Dockerfile"


def check_non_canonical_dockerfile_case(
    stage_fd: int,
    *,
    stage_label: str,
    violations: list[str],
) -> None:
    with os.scandir(stage_fd) as scanner:
        names = sorted(entry.name for entry in scanner)
    for name in names:
        if is_non_canonical_dockerfile_name(name):
            violations.append(
                f"non-canonical Dockerfile case forbidden in strict mode: {stage_label}/{name}"
            )


def check_non_canonical_compose_files(
    stage_fd: int,
    *,
    stage_label: str,
    violations: list[str],
) -> None:
    for filename in compose_filenames:
        if filename == canonical_compose_filename:
            continue
        try:
            _ = os.stat(
                filename,
                dir_fd=stage_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            continue
        violations.append(
            f"non-canonical Compose manifest forbidden in strict mode: {stage_label}/{filename}"
        )


def check_strict_bundle_structure(
    target_fd: int,
    *,
    task_id: str | None,
    hc_ria_bin: str | None,
    hc_task_spec: str | None,
    agent_workdir: PurePosixPath | None,
    verifier_workdir: PurePosixPath | None,
    violations: list[str],
) -> None:
    try:
        _ = os.stat(
            "steps",
            dir_fd=target_fd,
            follow_symlinks=False,
        )
        violations.append("steps/ directory is forbidden in strict mode")
    except FileNotFoundError:
        pass

    instr_err = check_regular_file_at(
        target_fd,
        ("instruction.md",),
        label="instruction.md",
    )
    if instr_err is not None:
        violations.append(instr_err)

    try:
        env_fd = open_dir_checked(
            "environment",
            label="environment",
            context="task bundle",
            dir_fd=target_fd,
        )
    except FileNotFoundError, ValueError, OSError:
        violations.append("missing or invalid required directory: environment/")
        env_fd = -1
    has_env_compose = False
    if env_fd >= 0:
        try:
            check_non_canonical_compose_files(
                env_fd,
                stage_label="environment",
                violations=violations,
            )
            check_non_canonical_dockerfile_case(
                env_fd,
                stage_label="environment",
                violations=violations,
            )
            try:
                _ = os.stat(
                    canonical_compose_filename,
                    dir_fd=env_fd,
                    follow_symlinks=False,
                )
                has_env_compose = True
            except FileNotFoundError:
                pass
            env_checks: list[str | None] = [
                check_regular_file_at(
                    env_fd,
                    ("Dockerfile",),
                    label="environment/Dockerfile",
                ),
                check_regular_file_at(
                    env_fd,
                    ("ria", "runtime", "install.py"),
                    label="environment/ria/runtime/install.py",
                ),
                check_dir_at(
                    env_fd,
                    ("ria", "src"),
                    label="environment/ria/src",
                ),
            ]
            if task_id is not None:
                env_checks.append(
                    check_regular_file_at(
                        env_fd,
                        ("ria", f"{task_id}.json"),
                        label=f"environment/ria/{task_id}.json",
                    )
                )
            if hc_task_spec is not None:
                env_checks.append(
                    verify_task_spec_in_stage(
                        env_fd,
                        stage_label="environment",
                        task_spec=hc_task_spec,
                    )
                )
            violations.extend(err for err in env_checks if err is not None)
        finally:
            os.close(env_fd)

    try:
        tests_fd = open_dir_checked(
            "tests",
            label="tests",
            context="task bundle",
            dir_fd=target_fd,
        )
    except FileNotFoundError, ValueError, OSError:
        violations.append("missing or invalid required directory: tests/")
        return
    try:
        check_non_canonical_compose_files(
            tests_fd,
            stage_label="tests",
            violations=violations,
        )
        check_non_canonical_dockerfile_case(
            tests_fd,
            stage_label="tests",
            violations=violations,
        )
        test_sh_err = check_regular_file_at(
            tests_fd,
            ("test.sh",),
            label="tests/test.sh",
            require_exec=True,
        )
        has_verifier_df = False
        if dir_contains_exact_name(tests_fd, "Dockerfile"):
            try:
                vdf_st = os.stat(
                    "Dockerfile",
                    dir_fd=tests_fd,
                    follow_symlinks=False,
                )
                has_verifier_df = stat.S_ISREG(vdf_st.st_mode)
            except FileNotFoundError:
                pass
        has_verifier_compose = False
        try:
            _ = os.stat(
                canonical_compose_filename,
                dir_fd=tests_fd,
                follow_symlinks=False,
            )
            has_verifier_compose = True
        except FileNotFoundError:
            pass

        if test_sh_err is not None:
            violations.append(test_sh_err)
        elif has_complete_verifier_context(
            task_id,
            hc_ria_bin,
            hc_task_spec,
            agent_workdir,
            verifier_workdir,
        ):
            assert task_id is not None
            assert hc_ria_bin is not None
            assert hc_task_spec is not None
            assert agent_workdir is not None
            assert verifier_workdir is not None
            try:
                test_sh_text = read_regular_text(
                    "test.sh",
                    max_bytes=max_metadata_file_bytes,
                    label="tests/test.sh",
                    context="tests/test.sh",
                    dir_fd=tests_fd,
                )
            except (ValueError, OSError) as err:
                violations.append(f"unreadable tests/test.sh: {err}")
            else:
                candidates = (
                    tuple(sorted(allowed_ria_bins))
                    if has_verifier_df
                    else (hc_ria_bin,)
                )
                matches = any(
                    test_sh_text
                    == render_verifier_test_sh(
                        ria_bin=cand,
                        task_spec=hc_task_spec,
                        task_id=task_id,
                        agent_workdir=agent_workdir.as_posix(),
                        verifier_workdir=verifier_workdir.as_posix(),
                    )
                    for cand in candidates
                )
                if not matches:
                    violations.append(
                        "tests/test.sh does not match canonical ria verifier script"
                    )

        if has_env_compose or has_verifier_df or has_verifier_compose:
            v_checks: list[str | None] = [
                check_regular_file_at(
                    tests_fd,
                    ("Dockerfile",),
                    label="tests/Dockerfile",
                ),
                check_regular_file_at(
                    tests_fd,
                    ("ria", "runtime", "install.py"),
                    label="tests/ria/runtime/install.py",
                ),
                check_dir_at(
                    tests_fd,
                    ("ria", "src"),
                    label="tests/ria/src",
                ),
            ]
            if task_id is not None:
                v_checks.append(
                    check_regular_file_at(
                        tests_fd,
                        ("ria", f"{task_id}.json"),
                        label=f"tests/ria/{task_id}.json",
                    )
                )
            if hc_task_spec is not None:
                v_checks.append(
                    verify_task_spec_in_stage(
                        tests_fd,
                        stage_label="tests",
                        task_spec=hc_task_spec,
                    )
                )
            violations.extend(err for err in v_checks if err is not None)
    finally:
        os.close(tests_fd)


def paths_overlap(left: PurePosixPath, right: PurePosixPath) -> bool:
    return left == right or left.is_relative_to(right) or right.is_relative_to(left)


def overlaps_optional_workdir(
    parsed: PurePosixPath,
    workdir: PurePosixPath | None,
) -> bool:
    return workdir is not None and paths_overlap(parsed, workdir)


def is_outside_service_root(
    parsed: PurePosixPath,
    service_root: PurePosixPath,
) -> bool:
    return parsed == service_root or not parsed.is_relative_to(service_root)


def is_outside_agent_workdir(
    parsed: PurePosixPath,
    agent_workdir: PurePosixPath | None,
) -> bool:
    return agent_workdir is not None and (
        parsed != agent_workdir and not parsed.is_relative_to(agent_workdir)
    )


def is_invalid_artifact_service(raw_service: object) -> bool:
    return (
        not isinstance(raw_service, str)
        or not raw_service
        or raw_service != raw_service.strip()
    )


def collect_unknown_artifact_keys(entry_map: Mapping[object, object]) -> list[str]:
    return [str(k) for k in entry_map if str(k) not in strict_artifact_keys]


def read_declared_env_compose_services(target_fd: int) -> set[str]:
    try:
        env_fd = open_dir_checked(
            "environment",
            label="environment",
            context="task bundle",
            dir_fd=target_fd,
        )
    except FileNotFoundError, ValueError, OSError:
        return set()
    try:
        try:
            _ = os.stat(
                canonical_compose_filename,
                dir_fd=env_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            return set()
        text = read_regular_text(
            canonical_compose_filename,
            max_bytes=max_metadata_file_bytes,
            label=f"environment/{canonical_compose_filename}",
            context="compose",
            dir_fd=env_fd,
        )
        parsed = parse_compose_manifest(
            text, filename=f"environment/{canonical_compose_filename}"
        )
        services = parsed.get("services")
        if isinstance(services, Mapping):
            valid: set[str] = set()
            for name in cast(Mapping[object, object], services):
                if isinstance(name, str):
                    try:
                        valid.add(validate_sidecar_name(name))
                    except ValueError:
                        continue
            return valid
        return set()
    except ValueError, TypeError, OSError:
        return set()
    finally:
        os.close(env_fd)


def check_strict_artifacts(
    task_toml: Mapping[str, object],
    *,
    target_fd: int,
    agent_workdir: PurePosixPath | None,
    verifier_workdir: PurePosixPath | None,
    violations: list[str],
) -> None:
    raw_artifacts = task_toml.get("artifacts")
    if raw_artifacts is None:
        return
    if not isinstance(raw_artifacts, list):
        violations.append("task.toml artifacts must be a list")
        return
    env_services = read_declared_env_compose_services(target_fd)
    seen_targets: list[PurePosixPath] = []
    for entry in cast(list[object], raw_artifacts):
        service = "main"
        match entry:
            case str():
                raw_source = entry
            case Mapping():
                entry_map = cast(Mapping[object, object], entry)
                unknown_keys = collect_unknown_artifact_keys(entry_map)
                if unknown_keys:
                    violations.append(
                        f"task.toml artifact mapping uses unsupported key(s): {', '.join(repr(k) for k in sorted(unknown_keys))}"
                    )
                    continue
                source_obj = entry_map.get("source")
                if not isinstance(source_obj, str):
                    violations.append(
                        "task.toml artifact mapping entry must specify string 'source'"
                    )
                    continue
                raw_source = source_obj
                raw_service = entry_map.get("service")
                if raw_service is not None:
                    if is_invalid_artifact_service(raw_service):
                        violations.append(
                            "task.toml artifact mapping 'service' must be an unpadded non-empty string"
                        )
                        continue
                    service = cast(str, raw_service)
                    if service != "main":
                        try:
                            service = validate_sidecar_name(service)
                        except ValueError as err:
                            violations.append(
                                f"task.toml artifact mapping 'service' invalid: {err}"
                            )
                            continue
            case _:
                violations.append(
                    "task.toml artifact entry must be a string or mapping"
                )
                continue

        try:
            clean_source = validate_stage_workdir(raw_source, allow_system=True)
        except ValueError as err:
            violations.append(f"task.toml artifact source invalid: {err}")
            continue
        parsed = PurePosixPath(clean_source)
        if service == "main":
            if is_outside_agent_workdir(parsed, agent_workdir):
                assert agent_workdir is not None
                violations.append(
                    f"task.toml artifact {raw_source!r} must stay under agent workdir {agent_workdir.as_posix()!r}"
                )
        else:
            if service not in env_services:
                violations.append(
                    f"task.toml sidecar artifact targets undeclared environment compose service {service!r}"
                )
            service_root = sidecar_artifact_root / service
            if is_outside_service_root(parsed, service_root):
                violations.append(
                    f"task.toml sidecar artifact {raw_source!r} must stay strictly under {service_root.as_posix()!r}"
                )
            if overlaps_optional_workdir(parsed, agent_workdir):
                violations.append(
                    f"task.toml sidecar artifact {raw_source!r} overlaps agent workdir"
                )
            if overlaps_optional_workdir(parsed, verifier_workdir):
                violations.append(
                    f"task.toml sidecar artifact {raw_source!r} overlaps verifier workdir"
                )
        if overlaps_optional_workdir(parsed, verifier_workdir):
            violations.append(
                f"task.toml artifact {raw_source!r} overlaps verifier workdir"
            )
        if any(paths_overlap(parsed, prev) for prev in seen_targets):
            violations.append(
                f"task.toml artifact {raw_source!r} overlaps another declared artifact"
            )
        seen_targets.append(parsed)


def workdirs_overlap_strict(
    agent_workdir: PurePosixPath | None,
    verifier_workdir: PurePosixPath | None,
) -> bool:
    return (
        agent_workdir is not None
        and verifier_workdir is not None
        and (
            paths_overlap(agent_workdir, verifier_workdir)
            or paths_overlap(agent_workdir / "qa", verifier_workdir)
        )
    )


def is_invalid_pos_int(value: object) -> bool:
    return isinstance(value, bool) or not isinstance(value, int) or value <= 0


def has_gpu_types_without_gpus(raw_types: object, gpus_val: int | None) -> bool:
    return bool(cast(list[object], raw_types)) and (gpus_val is None or gpus_val <= 0)


def is_valid_gpu_types_list(raw_types: object) -> bool:
    return isinstance(raw_types, list) and all(
        isinstance(item, str) and bool(item.strip())
        for item in cast(list[object], raw_types)
    )


def is_invalid_nonneg_int(value: object) -> bool:
    return isinstance(value, bool) or not isinstance(value, int) or value < 0


def is_positive_finite_number(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and value > 0
    )


def has_invalid_cpus_field(table: Mapping[str, object]) -> bool:
    return "cpus" in table and not is_positive_finite_number(table["cpus"])


def check_strict_resource_fields(
    table: Mapping[str, object],
    *,
    label: str,
    violations: list[str],
) -> None:
    if has_invalid_cpus_field(table):
        violations.append(f"task.toml [{label}].cpus must be a positive finite number")
    raw_gpus = table.get("gpus")
    gpus_val: int | None = None
    if "gpus" in table:
        if is_invalid_nonneg_int(raw_gpus):
            violations.append(
                f"task.toml [{label}].gpus must be a non-negative integer"
            )
        else:
            gpus_val = cast(int, raw_gpus)
    if "gpu_types" in table:
        raw_types = table["gpu_types"]
        if not is_valid_gpu_types_list(raw_types):
            violations.append(
                f"task.toml [{label}].gpu_types must be a list of non-empty strings"
            )
        elif has_gpu_types_without_gpus(raw_types, gpus_val):
            violations.append(f"task.toml [{label}].gpu_types requires gpus > 0")
    for field in ("memory_mb", "storage_mb"):
        if field in table:
            val = table[field]
            if is_invalid_pos_int(val):
                violations.append(
                    f"task.toml [{label}].{field} must be a positive integer"
                )


def has_mismatched_verifier_modes(
    v_mode: str | None,
    ve_mode: str | None,
) -> bool:
    return v_mode is not None and ve_mode is not None and ve_mode != v_mode


def check_strict_env_table(
    table: Mapping[str, object],
    *,
    label: str,
    violations: list[str],
) -> None:
    if "env" not in table:
        return
    raw_env = table["env"]
    if not isinstance(raw_env, Mapping):
        violations.append(f"task.toml [{label}].env must be a table of strings")
        return
    for key, val in cast(Mapping[object, object], raw_env).items():
        if not isinstance(key, str):
            violations.append(f"task.toml [{label}].env keys must be strings")
            continue
        try:
            _ = validate_env_key(key, label=f"task.toml [{label}].env")
        except ValueError as err:
            violations.append(str(err))
        if not isinstance(val, str):
            violations.append(
                f"task.toml [{label}].env[{key!r}] value must be a string"
            )


def is_nonempty_no_network(mode: str | None, hosts: list[str]) -> bool:
    return mode == "no-network" and bool(hosts)


def is_empty_allowlist(mode: str | None, hosts: list[str]) -> bool:
    return mode == "allowlist" and not hosts


def is_invalid_network_mode(raw_mode: object) -> bool:
    return not isinstance(raw_mode, str) or raw_mode not in strict_network_modes


def check_strict_network_fields(
    table: Mapping[str, object],
    *,
    label: str,
    violations: list[str],
) -> tuple[str | None, list[str]]:
    raw_mode = table.get("network_mode")
    mode: str | None = None
    if is_invalid_network_mode(raw_mode):
        violations.append(
            f"task.toml {label}.network_mode must be 'no-network' or 'allowlist'"
        )
    else:
        mode = cast(str, raw_mode)

    raw_hosts = table.get("allowed_hosts")
    hosts: list[str] = []
    if raw_hosts is not None:
        if not is_string_list(raw_hosts):
            violations.append(
                f"task.toml {label}.allowed_hosts must be a list of host strings"
            )
            return mode, hosts
        hosts = list(cast(list[str], raw_hosts))
        try:
            _ = validate_allowed_hosts(hosts)
        except ValueError as err:
            violations.append(f"task.toml {label}.allowed_hosts invalid: {err}")

    if is_empty_allowlist(mode, hosts):
        violations.append(
            f"task.toml {label}.allowed_hosts must be non-empty when network_mode is 'allowlist'"
        )
    if is_nonempty_no_network(mode, hosts):
        violations.append(
            f"task.toml {label}.allowed_hosts must be empty when network_mode is 'no-network'"
        )
    return mode, hosts


def is_separate_verifier_mode(verifier_map: Mapping[str, object]) -> bool:
    return verifier_map.get("environment_mode") == "separate"


def check_strict_allowed_keys(
    table: Mapping[str, object],
    *,
    allowed: frozenset[str],
    label: str,
    violations: list[str],
) -> None:
    unknown = sorted(key for key in table if key not in allowed)
    if unknown:
        joined = ", ".join(repr(key) for key in unknown)
        violations.append(
            f"task.toml {label} uses unsupported key(s) in strict mode: {joined}"
        )


def check_strict_verifier_table(
    task_toml: Mapping[str, object], violations: list[str]
) -> PurePosixPath | None:
    verifier_table = task_toml.get("verifier")
    if not isinstance(verifier_table, Mapping):
        violations.append("task.toml missing required [verifier] table")
        return None
    verifier_map = cast(Mapping[str, object], verifier_table)
    check_strict_allowed_keys(
        verifier_map,
        allowed=strict_verifier_keys,
        label="[verifier]",
        violations=violations,
    )
    if not is_separate_verifier_mode(verifier_map):
        violations.append("task.toml [verifier].environment_mode must be 'separate'")
    verifier_user = verifier_map.get("user")
    if verifier_user != "root":
        violations.append("task.toml [verifier].user must be 'root' in strict mode")
    if not is_positive_finite_number(verifier_map.get("timeout_sec")):
        violations.append(
            "task.toml [verifier].timeout_sec must be a positive finite number"
        )
    v_mode, v_hosts = check_strict_network_fields(
        verifier_map,
        label="verifier",
        violations=violations,
    )
    check_strict_env_table(
        verifier_map,
        label="verifier",
        violations=violations,
    )

    v_env_table = verifier_map.get("environment")
    if not isinstance(v_env_table, Mapping):
        violations.append("task.toml missing required [verifier.environment] table")
        return None
    v_env_map = cast(Mapping[str, object], v_env_table)
    check_strict_allowed_keys(
        v_env_map,
        allowed=strict_verifier_environment_keys,
        label="[verifier.environment]",
        violations=violations,
    )
    verifier_workdir: PurePosixPath | None = None
    raw_vwd = v_env_map.get("workdir")
    if not is_nonempty_stripped_str(raw_vwd):
        violations.append("task.toml [verifier.environment].workdir is required")
    else:
        try:
            verifier_workdir = PurePosixPath(
                validate_stage_workdir(cast(str, raw_vwd).strip(), allow_system=True)
            )
        except ValueError as err:
            violations.append(
                f"task.toml [verifier.environment].workdir invalid: {err}"
            )
    ve_mode, ve_hosts = check_strict_network_fields(
        v_env_map,
        label="verifier.environment",
        violations=violations,
    )
    if has_mismatched_verifier_modes(v_mode, ve_mode):
        violations.append(
            "task.toml [verifier.environment].network_mode must match [verifier].network_mode"
        )
    if ve_hosts != v_hosts:
        violations.append(
            "task.toml [verifier.environment].allowed_hosts must match [verifier].allowed_hosts"
        )
    check_strict_resource_fields(
        v_env_map,
        label="verifier.environment",
        violations=violations,
    )
    return verifier_workdir


def is_missing_healthcheck_cmd(raw_cmd: object, task_id: str | None) -> bool:
    return not isinstance(raw_cmd, str) or task_id is None


def is_invalid_healthcheck_retries(retries: object) -> bool:
    return isinstance(retries, bool) or retries != 1


def has_exact_healthcheck_keys(hc_map: Mapping[str, object]) -> bool:
    return frozenset(hc_map.keys()) == strict_healthcheck_keys


def check_strict_environment_table(
    task_toml: Mapping[str, object],
    *,
    task_id: str | None,
    violations: list[str],
) -> tuple[PurePosixPath | None, str | None, str | None]:
    env_table = task_toml.get("environment")
    if not isinstance(env_table, Mapping):
        violations.append("task.toml missing required [environment] table")
        return None, None, None
    env_map = cast(Mapping[str, object], env_table)
    check_strict_allowed_keys(
        env_map,
        allowed=strict_environment_keys,
        label="[environment]",
        violations=violations,
    )
    agent_workdir: PurePosixPath | None = None
    raw_wd = env_map.get("workdir")
    if not is_nonempty_stripped_str(raw_wd):
        violations.append("task.toml [environment].workdir is required")
    else:
        try:
            agent_workdir = PurePosixPath(
                validate_stage_workdir(cast(str, raw_wd).strip(), allow_system=False)
            )
        except ValueError as err:
            violations.append(f"task.toml [environment].workdir invalid: {err}")
    _ = check_strict_network_fields(
        env_map,
        label="environment",
        violations=violations,
    )
    check_strict_resource_fields(
        env_map,
        label="environment",
        violations=violations,
    )
    check_strict_env_table(
        env_map,
        label="environment",
        violations=violations,
    )

    hc_table = env_map.get("healthcheck")
    if not isinstance(hc_table, Mapping):
        violations.append("task.toml missing required [environment.healthcheck] table")
        return agent_workdir, None, None
    hc_map = cast(Mapping[str, object], hc_table)
    if not has_exact_healthcheck_keys(hc_map):
        violations.append(
            "task.toml [environment.healthcheck] must contain exact keys {command, timeout_sec, retries}"
        )
    if not is_positive_finite_number(hc_map.get("timeout_sec")):
        violations.append(
            "task.toml [environment.healthcheck].timeout_sec must be a positive finite number"
        )
    retries = hc_map.get("retries")
    if is_invalid_healthcheck_retries(retries):
        violations.append("task.toml [environment.healthcheck].retries must equal 1")
    raw_cmd = hc_map.get("command")
    if is_missing_healthcheck_cmd(raw_cmd, task_id):
        violations.append(
            "task.toml [environment.healthcheck].command must match canonical ria setup command"
        )
        return agent_workdir, None, None
    assert task_id is not None
    parsed_hc = parse_canonical_healthcheck_command(cast(str, raw_cmd), task_id=task_id)
    if parsed_hc is None:
        violations.append(
            "task.toml [environment.healthcheck].command does not match canonical ria setup command"
        )
        return agent_workdir, None, None
    return agent_workdir, parsed_hc[0], parsed_hc[1]


def check_strict_agent_table(
    task_toml: Mapping[str, object], violations: list[str]
) -> None:
    agent_table = task_toml.get("agent")
    if not isinstance(agent_table, Mapping):
        violations.append("task.toml missing required [agent] table")
        return
    agent_map = cast(Mapping[str, object], agent_table)
    check_strict_allowed_keys(
        agent_map,
        allowed=strict_agent_keys,
        label="[agent]",
        violations=violations,
    )
    agent_user = agent_map.get("user")
    if not isinstance(agent_user, (str, int)):
        violations.append("task.toml [agent].user is required")
    else:
        try:
            _ = validate_agent_user(agent_user)
        except (TypeError, ValueError) as err:
            violations.append(f"task.toml [agent].user invalid: {err}")
    if not is_positive_finite_number(agent_map.get("timeout_sec")):
        violations.append(
            "task.toml [agent].timeout_sec must be a positive finite number"
        )
    _ = check_strict_network_fields(
        agent_map,
        label="agent",
        violations=violations,
    )


unsafe_dockerfile_path_prefixes = (
    "/tmp",
    "/var/tmp",
    "/dev/shm",
    "/home",
    "/root",
)


def check_strict_metadata_table(
    task_toml: Mapping[str, object], violations: list[str]
) -> str | None:
    metadata = task_toml.get("metadata")
    if not isinstance(metadata, Mapping):
        violations.append("task.toml missing required [metadata] table")
        return None
    meta_map = cast(Mapping[str, object], metadata)
    if "harbor" in meta_map:
        violations.append("task.toml [metadata].harbor is forbidden in strict mode")
    if "ria" in meta_map:
        raw_ria = meta_map["ria"]
        if not isinstance(raw_ria, Mapping):
            violations.append("task.toml [metadata.ria] must be a table")
        else:
            ria_map = cast(Mapping[str, object], raw_ria)
            check_strict_allowed_keys(
                ria_map,
                allowed=strict_metadata_ria_keys,
                label="[metadata.ria]",
                violations=violations,
            )
            if "agents" not in ria_map:
                violations.append("task.toml [metadata.ria] must specify 'agents'")
            else:
                raw_agents = ria_map["agents"]
                if not is_string_list(raw_agents):
                    violations.append(
                        "task.toml [metadata.ria].agents must be a list of strings"
                    )
                else:
                    try:
                        _ = parse_baked_agent_specs(cast(list[str], raw_agents))
                    except ValueError as err:
                        violations.append(
                            f"task.toml [metadata.ria].agents invalid: {err}"
                        )
    raw_id = meta_map.get("task_id")
    if not is_nonempty_stripped_str(raw_id):
        violations.append("task.toml missing required metadata.task_id")
        return None
    try:
        return validate_task_id(cast(str, raw_id))
    except ValueError as err:
        violations.append(f"task.toml metadata.task_id invalid: {err}")
        return None


def has_strict_schema_version(task_toml: Mapping[str, object]) -> bool:
    return task_toml.get("schema_version") == harbor_schema_version


def has_canonical_setup_flags(tokens: list[str]) -> bool:
    return (
        tokens[1:setup_cmd_prefix_end] == ["setup", "--phase", "agent", "--task"]
        and tokens[6] == "--config"
    )


def has_expected_setup_token_count(tokens: list[str]) -> bool:
    return len(tokens) == setup_cmd_tokens_len


def validate_task_hard_invariants(
    task_toml: Mapping[str, object],
    *,
    stage_dirs: Sequence[tuple[str, Path]],
    dangerously_allow_unpinned_containers: bool,
    env_backend: str = "docker",
    resolve_hosts: bool = False,
) -> None:
    """Validate security invariants that remain hard-forbidden even in vanilla mode."""
    validate_no_mcp_servers(task_toml)
    root_verifier_mode = resolve_root_verifier_mode(task_toml)
    raw_steps = task_toml.get("steps")
    step_maps: list[tuple[int, Mapping[str, object], str]] = []
    if isinstance(raw_steps, list):
        for idx, step_obj in enumerate(cast(list[object], raw_steps)):
            if isinstance(step_obj, Mapping):
                step_map = cast(Mapping[str, object], step_obj)
                step_mode = resolve_step_verifier_mode(
                    step_map, root_mode=root_verifier_mode
                )
                step_maps.append((idx, step_map, step_mode))
    effective_root_verifier_mode = (
        "shared"
        if root_verifier_mode != "separate"
        or any(step_mode != "separate" for _, _, step_mode in step_maps)
        else "separate"
    )
    validate_stage_hard_invariants(
        task_toml,
        prefix="",
        dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
        env_backend=env_backend,
        is_root=True,
        effective_verifier_mode=effective_root_verifier_mode,
        resolve_hosts=resolve_hosts,
    )
    for idx, step_map, step_mode in step_maps:
        validate_stage_hard_invariants(
            step_map,
            prefix=f"steps[{idx}].",
            dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
            env_backend=env_backend,
            is_root=False,
            effective_verifier_mode=step_mode,
            resolve_hosts=resolve_hosts,
        )
    for subdir_label, sub_dir in stage_dirs:
        is_agent_env_dir = subdir_label == "environment" or subdir_label.endswith(
            "/environment"
        )
        stage_fd = open_dir_checked(
            sub_dir,
            label=subdir_label,
            context=f"task {subdir_label}",
        )
        try:
            with os.scandir(stage_fd) as scanner:
                names = sorted(entry.name for entry in scanner)
            for name in names:
                if not is_dockerfile_basename(name):
                    continue
                rel_label = f"{subdir_label}/{name}"
                df_text = read_regular_text(
                    name,
                    max_bytes=max_metadata_file_bytes,
                    label=rel_label,
                    context="Dockerfile",
                    dir_fd=stage_fd,
                )
                if is_agent_env_dir:
                    validate_agent_dockerfile_env_keys(df_text, label=rel_label)
                ensure_no_remote_add_sources(
                    dockerfile_remote_add_sources_text(df_text),
                    label=rel_label,
                )
                ensure_refs_pinned(
                    dockerfile_unpinned_refs_text(df_text),
                    label=rel_label,
                    dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
                )
        finally:
            os.close(stage_fd)


def collect_strict_task_violations(
    target: Path, task_toml: Mapping[str, object]
) -> list[str]:
    """Return every violated strict `ria` task invariant (empty list means compliant)."""
    violations: list[str] = []
    check_strict_allowed_keys(
        task_toml,
        allowed=strict_root_keys,
        label="root",
        violations=violations,
    )
    if not has_strict_schema_version(task_toml):
        violations.append(f"task.toml schema_version must be {harbor_schema_version!r}")

    task_id = check_strict_metadata_table(task_toml, violations)

    check_strict_agent_table(task_toml, violations)
    agent_workdir, hc_ria_bin, hc_task_spec = check_strict_environment_table(
        task_toml,
        task_id=task_id,
        violations=violations,
    )
    verifier_workdir = check_strict_verifier_table(task_toml, violations)
    if workdirs_overlap_strict(agent_workdir, verifier_workdir):
        assert agent_workdir is not None
        assert verifier_workdir is not None
        violations.append(
            f"task.toml [verifier.environment].workdir {verifier_workdir.as_posix()!r} cannot overlap [environment].workdir {agent_workdir.as_posix()!r}"
        )

    target_fd = open_dir_checked(
        target,
        label=str(target),
        context="task bundle",
    )
    try:
        check_strict_artifacts(
            task_toml,
            target_fd=target_fd,
            agent_workdir=agent_workdir,
            verifier_workdir=verifier_workdir,
            violations=violations,
        )
        check_strict_bundle_structure(
            target_fd,
            task_id=task_id,
            hc_ria_bin=hc_ria_bin,
            hc_task_spec=hc_task_spec,
            agent_workdir=agent_workdir,
            verifier_workdir=verifier_workdir,
            violations=violations,
        )
    finally:
        os.close(target_fd)
    return violations


def parse_canonical_healthcheck_command(
    command: str, *, task_id: str
) -> tuple[str, str] | None:
    try:
        tokens = shlex.split(command)
    except ValueError:
        return None
    if not has_expected_setup_token_count(tokens):
        return None
    ria_bin = tokens[0]
    if ria_bin not in allowed_ria_bins:
        return None
    if not has_canonical_setup_flags(tokens):
        return None
    task_spec = tokens[5]
    expected = render_agent_setup_command(
        ria_bin=ria_bin,
        task_spec=task_spec,
        task_id=task_id,
    )
    if command != expected:
        return None
    return ria_bin, task_spec


def emit_vanilla_warning_banner(task_dir: Path, violations: Sequence[str]) -> None:
    if not violations:
        return
    safe_dir = sanitize_terminal_text(str(task_dir))
    lines = [
        f"WARNING: --dangerously-allow-vanilla-tasks enabled for {safe_dir}; strict ria invariants bypassed:",
        *(f"  - {sanitize_terminal_text(item)}" for item in violations),
    ]
    print("\n".join(lines), file=sys.stderr)
