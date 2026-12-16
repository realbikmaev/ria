import os
import shutil
import stat
import tempfile
import threading
from collections.abc import (
    Mapping,
    Sequence,
)
from concurrent.futures import (
    Future,
    ThreadPoolExecutor,
    as_completed,
)
from contextlib import ExitStack
from pathlib import Path
from typing import Literal

from ria.core.file_io import (
    open_regular_file_checked,
    read_bounded_text,
    write_executable,
)
from ria.core.json_toml import load_task_toml
from ria.core.trust import (
    max_metadata_file_bytes,
    open_dir_checked,
    open_dir_no_symlinks,
    private_dir_mode,
    safe_dir_open_flags,
)
from ria.parse.env_policy import is_blocked_host_env_key
from ria.qa.tree_copy import (
    copy_task_tree_from_fd,
    copy_task_tree_safe,
)
from ria.run.config import (
    ignored_project_dirs,
    is_trusted_config_dir,
    load_config_from_fd,
    load_env_lookup_from_fd,
    open_config_context,
    open_task_dir_fd,
    read_task_id,
    ria_config,
    test_case_result,
    test_script,
    test_suite_result,
    validate_backend_identifier,
)
from ria.run.config_privacy import (
    is_trusted_config_dir_stat,
    is_trusted_config_file_stat,
)
from ria.run.endpoint import (
    validate_endpoint_env_templates,
    validate_endpoint_env_values,
)
from ria.run.env_expand import (
    expand_env,
    extract_plain_env_refs,
    merge_disjoint_env_maps,
)
from ria.run.harbor_cmd import (
    base_harbor_command,
    require_harbor_cli,
    select_harbor_host_env,
)
from ria.run.outcome import (
    ensure_private_job_dir,
    extract_reward_float,
    format_exception,
    read_trial_outcome,
    resolve_job_dir,
    run_harbor_with_optional_log,
)
from ria.run.preflight import (
    collect_task_referenced_env_vars,
    validate_task_before_harbor,
)

default_test_jobs = 4

max_test_jobs = 16

max_test_dir_entries = 1024

max_test_scripts = 128

max_total_test_script_bytes = 4 * 1024 * 1024


def is_unexplained_nonzero_exit(returncode: int, exc_text: str | None) -> bool:
    return returncode != 0 and exc_text is None


def score_test_case_outcome(
    script: test_script,
    case_job_dir: Path,
    returncode: int,
) -> test_case_result:
    reward_payload, exc = read_trial_outcome(case_job_dir)
    score = extract_reward_float(reward_payload)
    exc_text = format_exception(exc)
    if is_unexplained_nonzero_exit(returncode, exc_text):
        exc_text = f"harbor exited with code {returncode}"
    expected = 1.0 if script.kind == "pass" else 0.0
    passed = returncode == 0 and exc is None and score == expected
    return test_case_result(
        kind=script.kind,
        script=script.path,
        passed=passed,
        reward=score,
        exception=exc_text,
        job_dir=case_job_dir,
    )


def stage_oracle_script_into_task(
    resolved_task: Path,
    dst: Path,
    script: test_script,
) -> None:
    copy_task_tree_safe(resolved_task, dst)
    write_executable(
        dst / "solution" / "solve.sh",
        script.content,
        overwrite=True,
    )


def run_one_test_case(
    idx: int,
    script: test_script,
    *,
    verified_snapshot: Path,
    tmp_base: Path,
    suite_job_dir: Path,
    env: str,
    child_env: Mapping[str, str],
    capture_log: bool,
    abort_event: threading.Event,
    harbor_bin: str = "harbor",
) -> test_case_result:
    if abort_event.is_set():
        raise RuntimeError("test suite cancelled after prior case failure")
    staged_task = tmp_base / f"{idx:02d}-{script.kind}-{script.path.stem}"
    harbor_cwd = tmp_base / f"{idx:02d}-cwd"
    try:
        harbor_cwd.mkdir(mode=private_dir_mode)
        stage_oracle_script_into_task(
            verified_snapshot,
            staged_task,
            script,
        )
        case_job_dir = ensure_private_job_dir(
            suite_job_dir / f"{script.kind}-{script.path.stem}"
        )
        cmd = base_harbor_command(
            staged_task,
            case_job_dir,
            agent="oracle",
            env_backend=env,
            harbor_bin=harbor_bin,
        )
        returncode = run_harbor_with_optional_log(
            cmd,
            child_env,
            cwd=harbor_cwd,
            log_path=case_job_dir / "harbor.log" if capture_log else None,
        )
        return score_test_case_outcome(
            script,
            case_job_dir,
            returncode,
        )
    except BaseException:
        abort_event.set()
        raise
    finally:
        if staged_task.exists():
            shutil.rmtree(staged_task, ignore_errors=True)
        if harbor_cwd.exists():
            shutil.rmtree(harbor_cwd, ignore_errors=True)


def execute_test_cases(
    scripts: Sequence[test_script],
    *,
    verified_snapshot: Path,
    tmp_base: Path,
    display_task_dir: Path,
    suite_job_dir: Path,
    env: str,
    child_env: Mapping[str, str],
    allowed_compose_vars: frozenset[str],
    dangerously_allow_unpinned_containers: bool,
    dangerously_allow_vanilla_tasks: bool,
    dangerously_allow_modal_compose: bool = False,
    workers: int,
    harbor_bin: str = "harbor",
) -> tuple[test_case_result, ...]:
    capture_log = True
    validate_task_before_harbor(
        verified_snapshot,
        child_env=child_env,
        allowed_vars=allowed_compose_vars,
        env_backend=env,
        dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
        dangerously_allow_vanilla_tasks=dangerously_allow_vanilla_tasks,
        dangerously_allow_modal_compose=dangerously_allow_modal_compose,
        warn_vanilla=True,
        display_task_dir=display_task_dir,
        resolve_hosts=True,
    )

    abort_event = threading.Event()
    indexed = list(enumerate(scripts))
    if workers == 1:
        return tuple(
            run_one_test_case(
                idx,
                script,
                verified_snapshot=verified_snapshot,
                tmp_base=tmp_base,
                suite_job_dir=suite_job_dir,
                env=env,
                child_env=child_env,
                capture_log=capture_log,
                abort_event=abort_event,
                harbor_bin=harbor_bin,
            )
            for idx, script in indexed
        )
    ordered: list[test_case_result | None] = [None] * len(indexed)
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        future_to_idx: dict[Future[test_case_result], int] = {
            pool.submit(
                run_one_test_case,
                idx,
                script,
                verified_snapshot=verified_snapshot,
                tmp_base=tmp_base,
                suite_job_dir=suite_job_dir,
                env=env,
                child_env=child_env,
                capture_log=capture_log,
                abort_event=abort_event,
                harbor_bin=harbor_bin,
            ): idx
            for idx, script in indexed
        }
        for future in as_completed(future_to_idx):
            ordered[future_to_idx[future]] = future.result()
    except BaseException:
        abort_event.set()
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)
    return tuple(res for res in ordered if res is not None)


def collect_test_scripts(
    tests_dir: Path,
) -> list[test_script]:
    tests_fd, canonical_tests = open_dir_no_symlinks(
        tests_dir,
        context="test directory",
        allow_create=False,
        require_trusted_ancestors=True,
        require_trusted_target=True,
    )
    scripts: list[test_script] = []
    entries_seen = 0
    total_bytes = 0
    try:
        for kind in ("pass", "fail"):
            kind_literal: Literal["pass", "fail"] = "pass" if kind == "pass" else "fail"
            try:
                sub_fd = open_dir_checked(
                    kind,
                    label=str(canonical_tests / kind),
                    context="test directory",
                    dir_fd=tests_fd,
                )
            except FileNotFoundError:
                continue
            try:
                if not is_trusted_config_dir_stat(os.fstat(sub_fd), fd=sub_fd):
                    raise ValueError(
                        f"untrusted test directory: {canonical_tests / kind}"
                    )
                names: list[str] = []
                with os.scandir(sub_fd) as scanner:
                    for entry in scanner:
                        entries_seen += 1
                        if entries_seen > max_test_dir_entries:
                            raise ValueError(
                                f"test directory exceeds entry cap ({max_test_dir_entries})"
                            )
                        if entry.name.endswith(".sh"):
                            names.append(entry.name)
                names.sort()
                for name in names:
                    script_count = len(scripts)
                    if script_count >= max_test_scripts:
                        raise ValueError(
                            f"test suite exceeds script cap ({max_test_scripts})"
                        )
                    remaining = max_total_test_script_bytes - total_bytes
                    if remaining <= 0:
                        raise ValueError(
                            f"test suite exceeds total byte cap ({max_total_test_script_bytes})"
                        )
                    script_label = str(canonical_tests / kind / name)
                    with open_regular_file_checked(
                        name,
                        max_bytes=min(max_metadata_file_bytes, remaining),
                        label=script_label,
                        context=f"test script {name}",
                        dir_fd=sub_fd,
                    ) as (reader, file_st):
                        if not is_trusted_config_file_stat(file_st, fd=reader.fileno()):
                            raise ValueError(f"untrusted test script: {script_label}")
                        content = read_bounded_text(
                            reader,
                            max_bytes=min(max_metadata_file_bytes, remaining),
                            label=script_label,
                            context=f"test script {name}",
                        )
                    total_bytes += len(content.encode("utf-8"))
                    if total_bytes > max_total_test_script_bytes:
                        raise ValueError(
                            f"test suite exceeds total byte cap ({max_total_test_script_bytes})"
                        )
                    scripts.append(
                        test_script(
                            kind=kind_literal,
                            path=canonical_tests / kind / name,
                            content=content,
                        )
                    )
            finally:
                os.close(sub_fd)
    finally:
        os.close(tests_fd)
    if not scripts:
        raise FileNotFoundError(
            f"no `.sh` scripts found under {tests_dir / 'pass'} or {tests_dir / 'fail'}"
        )
    return scripts


def should_skip_project_child(child: Path) -> bool:
    return (
        child.name.startswith(".")
        or child.name in ignored_project_dirs
        or not is_trusted_config_dir(child)
    )


def discover_tests_dir(root: Path) -> Path:
    """Find unique `<root>/<pkg>/test` directory containing `pass` or `fail`."""
    if not is_trusted_config_dir(root):
        raise FileNotFoundError(
            f"no `<pkg>/test/{{pass,fail}}` directory found under {root}; pass --tests"
        )
    candidates: list[Path] = []
    for child in sorted(root.iterdir()):
        if should_skip_project_child(child):
            continue
        test_dir = child / "test"
        if not is_trusted_config_dir(test_dir):
            continue
        has_valid_subdir = False
        for sub_name in ("pass", "fail"):
            sub_dir = test_dir / sub_name
            try:
                sub_st = os.lstat(sub_dir)
            except FileNotFoundError:
                continue
            if stat.S_ISLNK(sub_st.st_mode):
                raise ValueError(f"symlink refused in test directory: {sub_dir}")
            if stat.S_ISDIR(sub_st.st_mode):
                try:
                    sub_fd = os.open(sub_dir, safe_dir_open_flags)
                except OSError as err:
                    raise ValueError(f"untrusted test directory: {sub_dir}") from err
                try:
                    if not is_trusted_config_dir_stat(os.fstat(sub_fd), fd=sub_fd):
                        raise ValueError(f"untrusted test directory: {sub_dir}")
                finally:
                    os.close(sub_fd)
                has_valid_subdir = True
        if has_valid_subdir:
            candidates.append(test_dir)
    match candidates:
        case [only]:
            return only
        case []:
            raise FileNotFoundError(
                f"no `<pkg>/test/{{pass,fail}}` directory found under {root}; pass --tests"
            )
        case _:
            joined = ", ".join(str(path) for path in candidates)
            raise ValueError(
                f"multiple test directories found ({joined}); pass --tests"
            )


def run_tests(
    task_dir: Path,
    *,
    tests: Path | None = None,
    env: str = "docker",
    into: Path | None = None,
    dangerously_allow_unpinned_containers: bool = False,
    dangerously_allow_vanilla_tasks: bool = False,
    dangerously_allow_modal_compose: bool = False,
    root: Path | None = None,
    jobs: int = default_test_jobs,
) -> test_suite_result:
    """Run `<pkg>/test/{pass,fail}/*.sh` scripts via `harbor run -a oracle`."""
    if jobs <= 0:
        raise ValueError(f"jobs must be >= 1, got {jobs}")
    if jobs > max_test_jobs:
        raise ValueError(f"jobs must be <= {max_test_jobs}, got {jobs}")
    _ = validate_backend_identifier(env)

    with ExitStack() as stack:
        task_fd, canonical_task = open_task_dir_fd(task_dir)
        task_fd_open = True

        def close_task_fd() -> None:
            nonlocal task_fd_open
            if task_fd_open:
                task_fd_open = False
                os.close(task_fd)

        _ = stack.callback(close_task_fd)
        config_fd, config_root, job_base = open_config_context(
            stack,
            canonical_task,
            root=root,
        )
        cfg = (
            load_config_from_fd(config_fd, config_root)
            if config_fd is not None and config_root is not None
            else ria_config()
        )
        validate_endpoint_env_templates(cfg.env, label="ria.toml [env]")
        if not dangerously_allow_vanilla_tasks:
            for key, template in cfg.env.items():
                for src_name in sorted(extract_plain_env_refs(template)):
                    if is_blocked_host_env_key(src_name):
                        raise ValueError(
                            f"ria.toml [env].{key} cannot reference restricted host variable: {src_name!r}"
                        )
                    if src_name != key:
                        raise ValueError(
                            f"ria.toml [env].{key} cannot alias host env var {src_name!r} in strict mode; use identity passthrough ${{{key}}}"
                        )
        lookup_env = load_env_lookup_from_fd(config_fd, config_root)

        tmp_root = stack.enter_context(tempfile.TemporaryDirectory(prefix="ria-test-"))
        tmp_base = Path(tmp_root)
        os.chmod(tmp_base, private_dir_mode)
        verified_snapshot = tmp_base / "verified-task"
        copy_task_tree_from_fd(task_fd, verified_snapshot)
        close_task_fd()

        task_id = read_task_id(verified_snapshot)
        task_toml = load_task_toml(verified_snapshot)

        expanded_shared = expand_env(cfg.env, lookup_env)
        validate_endpoint_env_values(expanded_shared, resolve_dns=True)
        host_env = select_harbor_host_env(env, os.environ)
        _ = merge_disjoint_env_maps(("host_env", host_env), ("[env]", expanded_shared))
        allowed_compose_vars = frozenset(expanded_shared.keys())
        referenced_shared = collect_task_referenced_env_vars(
            verified_snapshot,
            task_toml,
            strict=not dangerously_allow_vanilla_tasks,
        )
        scoped_shared = {
            k: v for k, v in expanded_shared.items() if k in referenced_shared
        }
        child_env = merge_disjoint_env_maps(
            ("host_env", host_env),
            ("[env]", scoped_shared),
        )

        tests_dir = tests if tests is not None else discover_tests_dir(job_base)
        scripts = collect_test_scripts(tests_dir)
        harbor_bin = require_harbor_cli()

        suite_job_dir = ensure_private_job_dir(
            resolve_job_dir(
                job_base,
                task_id,
                tag="test",
                into=into,
            )
        )
        cases = execute_test_cases(
            scripts,
            verified_snapshot=verified_snapshot,
            tmp_base=tmp_base,
            display_task_dir=canonical_task,
            suite_job_dir=suite_job_dir,
            env=env,
            child_env=child_env,
            allowed_compose_vars=allowed_compose_vars,
            dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
            dangerously_allow_vanilla_tasks=dangerously_allow_vanilla_tasks,
            dangerously_allow_modal_compose=dangerously_allow_modal_compose,
            workers=min(jobs, len(scripts)),
            harbor_bin=harbor_bin,
        )
        return test_suite_result(
            task_id=task_id,
            job_dir=suite_job_dir,
            cases=cases,
        )
