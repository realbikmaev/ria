import os
import stat
from collections.abc import Sequence
from pathlib import Path

from ria.core.dotenv import parse_dotenv_entries
from ria.core.file_io import (
    read_regular_text,
    write_regular_text_pinned,
)
from ria.core.trust import (
    max_metadata_file_bytes,
    open_dir_checked,
)
from ria.parse.compose_paths import (
    compose_relative_parts,
    open_compose_relative_parent_fd,
)
from ria.parse.dockerfile_flags import buildkit_ws
from ria.parse.dockerfile_lex import (
    dockerfile_entry,
    parse_dockerfile,
)
from ria.parse.dockerfile_ref import is_dockerfile_name
from ria.qa.leak_scan import (
    is_scannable_secret_line,
    meets_secret_scan_len,
    redacted_placeholder,
)
from ria.qa.redact_docker_line import (
    is_dotenv_copy_line,
    redact_dockerfile_env_or_arg_line,
)
from ria.qa.tree_copy import is_regular_dir_stat


def is_regular_subdir(path: Path) -> bool:
    return path.is_dir() and not path.is_symlink()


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


def differs_in_length(left: Sequence[object], right: Sequence[object]) -> bool:
    return len(left) != len(right)


def filter_non_dotenv_copy_lines(heredoc_lines: Sequence[str]) -> list[str]:
    return [line for line in heredoc_lines if not is_dotenv_copy_line(line)]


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
