import os
import stat
from collections.abc import (
    Mapping,
    Sequence,
)
from pathlib import (
    Path,
    PurePosixPath,
)

from ria.core.file_io import read_regular_text
from ria.core.terminal import (
    has_unsafe_terminal_chars,
    sanitize_terminal_text,
)
from ria.core.tree_io import exec_bit_mask
from ria.core.trust import (
    max_metadata_file_bytes,
    open_dir_checked,
)
from ria.parse.compose_yaml import compose_filenames
from ria.parse.network import has_control_chars
from ria.policy.bundle import (
    allowed_ria_bins,
    harbor_schema_version,
    render_verifier_test_sh,
)
from ria.policy.strict_artifacts import (
    canonical_compose_filename,
    check_strict_artifacts,
    workdirs_overlap_strict,
)
from ria.policy.strict_tables import (
    check_strict_agent_table,
    check_strict_allowed_keys,
    check_strict_environment_table,
    check_strict_metadata_table,
    check_strict_verifier_table,
    has_strict_schema_version,
    strict_root_keys,
)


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
