import shlex
from pathlib import Path
from typing import Annotated, Never

from cyclopts import App, Parameter

from ria.build.emit import build_tasks
from ria.core.terminal import sanitize_terminal_text
from ria.init import init_project
from ria.model.task import phase
from ria.run.execute import run_task
from ria.run.suite import (
    default_test_jobs,
    run_tests,
)
from ria.runtime.grade import run_grade
from ria.runtime.setup import run_setup

ria = App(name="ria")


def reraise_sanitized_cli_error(err: Exception) -> Never:
    clean = sanitize_terminal_text(str(err))
    match err:
        case FileNotFoundError():
            raise FileNotFoundError(clean) from None
        case PermissionError():
            raise PermissionError(clean) from None
        case OSError():
            raise OSError(clean) from None
        case TypeError():
            raise TypeError(clean) from None
        case RuntimeError():
            raise RuntimeError(clean) from None
        case _:
            raise ValueError(clean) from None


@ria.command(name="test", sort_key=4)
def cmd_test(
    task_dir: Path,
    *,
    tests: Annotated[Path | None, Parameter(name=["--tests", "-t"])] = None,
    env: Annotated[str, Parameter(name=["--env", "-e"])] = "docker",
    jobs: Annotated[int, Parameter(name=["--jobs", "-j"])] = default_test_jobs,
    into: Path | None = None,
    root: Annotated[
        Path | None,
        Parameter(help="Explicit project root directory for ria.toml, .env, and job/."),
    ] = None,
    dangerously_allow_unpinned_containers: Annotated[
        bool,
        Parameter(
            negative="",
            help="Allow tag-only container refs without @sha256 digest pins in Dockerfiles, task.toml, and Compose.",
        ),
    ] = False,
    dangerously_allow_vanilla_tasks: Annotated[
        bool,
        Parameter(
            negative="",
            help="Relax strict ria task invariants for external Harbor tasks.",
        ),
    ] = False,
    dangerously_allow_modal_compose: Annotated[
        bool,
        Parameter(
            negative="",
            help="Allow Compose sidecars on -e modal despite Harbor 0.27.0 _ModalDinD network and bridge caveats.",
        ),
    ] = False,
) -> None:
    """Run `<pkg>/test/{pass,fail}/*.sh` regression scripts via `harbor run -a oracle`."""
    try:
        suite = run_tests(
            task_dir,
            tests=tests,
            env=env,
            into=into,
            root=root,
            dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
            dangerously_allow_vanilla_tasks=dangerously_allow_vanilla_tasks,
            dangerously_allow_modal_compose=dangerously_allow_modal_compose,
            jobs=jobs,
        )
    except (ValueError, OSError, TypeError, RuntimeError) as err:
        reraise_sanitized_cli_error(err)
    for case in suite.cases:
        print(case.format_line())
    print(f"job: {sanitize_terminal_text(str(suite.job_dir))}")
    if not suite.ok:
        raise SystemExit(1)


@ria.command(name="setup", sort_key=5)
def cmd_setup(
    *,
    phase: phase,
    task: str,
    config: Path,
) -> None:
    """Run idempotent container setup for the given runtime phase."""
    _ = run_setup(
        phase,
        task,
        config,
    )


@ria.command(name="run", sort_key=3)
def cmd_run(
    task_dir: Path,
    *,
    agent: Annotated[str, Parameter(name=["--agent", "-a"])] = "oracle",
    env: Annotated[str, Parameter(name=["--env", "-e"])] = "docker",
    model: Annotated[str | None, Parameter(name=["--model", "-m"])] = None,
    effort: str | None = None,
    into: Path | None = None,
    root: Annotated[
        Path | None,
        Parameter(help="Explicit project root directory for ria.toml, .env, and job/."),
    ] = None,
    qa: bool = False,
    dry_run: bool = False,
    dangerously_allow_unpinned_containers: Annotated[
        bool,
        Parameter(
            negative="",
            help="Allow tag-only container refs without @sha256 digest pins in Dockerfiles, task.toml, and Compose.",
        ),
    ] = False,
    dangerously_allow_vanilla_tasks: Annotated[
        bool,
        Parameter(
            negative="",
            help="Relax strict ria task invariants for external Harbor tasks (cannot combine with --qa).",
        ),
    ] = False,
    dangerously_allow_modal_compose: Annotated[
        bool,
        Parameter(
            negative="",
            help="Allow Compose sidecars on -e modal despite Harbor 0.27.0 _ModalDinD network and bridge caveats.",
        ),
    ] = False,
) -> None:
    """Run a built Harbor task using a `ria.toml` preset into `./job/<id>-<date>/`."""
    try:
        res = run_task(
            task_dir,
            agent=agent,
            env=env,
            model=model,
            effort=effort,
            into=into,
            root=root,
            qa=qa,
            dry_run=dry_run,
            dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
            dangerously_allow_vanilla_tasks=dangerously_allow_vanilla_tasks,
            dangerously_allow_modal_compose=dangerously_allow_modal_compose,
        )
    except (ValueError, OSError, TypeError, RuntimeError) as err:
        reraise_sanitized_cli_error(err)
    if dry_run:
        print(sanitize_terminal_text(shlex.join(res.command)))
        if res.env_keys:
            clean_keys = ", ".join(sanitize_terminal_text(key) for key in res.env_keys)
            print(f"env: {clean_keys}")
        return
    if res.returncode != 0:
        raise SystemExit(res.returncode)


@ria.command(name="init", sort_key=1)
def cmd_init(
    name: str,
    *,
    into: Path | None = None,
) -> None:
    """Scaffold a new flat ria task project."""
    try:
        root = init_project(name, into=into)
    except (ValueError, OSError, TypeError, RuntimeError) as err:
        reraise_sanitized_cli_error(err)
    print(f"initialized {sanitize_terminal_text(str(root))}")


@ria.command(name="grade", sort_key=6)
def cmd_grade(
    *,
    task: str,
    config: Path,
) -> None:
    """Stage agent submissions under custody, grade, and write reward.json atomically."""
    _ = run_grade(task, config)


@ria.command(name="build", sort_key=2)
def cmd_build(
    target: str,
    *,
    lint: bool = True,
    prune: bool = True,
    dry_run: bool = False,
    with_hints: bool = False,
    dangerously_allow_unpinned_containers: Annotated[
        bool,
        Parameter(
            negative="",
            help="Allow tag-only container refs without @sha256 digest pins (prints a stderr warning).",
        ),
    ] = False,
    dangerously_allow_raw_dockerfile: Annotated[
        bool,
        Parameter(
            negative="",
            help="Allow image.from_dockerfile(...) inputs (ria hardening layers still apply).",
        ),
    ] = False,
    dangerously_allow_extra_toml: Annotated[
        bool,
        Parameter(
            negative="",
            help="Allow non-empty harbor.extra_toml merges within the extra_toml allowlist (prints a stderr warning).",
        ),
    ] = False,
    dangerously_allow_sidecar_host_env: Annotated[
        bool,
        Parameter(
            negative="",
            help="Allow sidecar.env '${VAR}' host-environment interpolation in generated docker-compose.yaml (prints a stderr warning).",
        ),
    ] = False,
    into: Path | None = None,
    overrides: Annotated[
        tuple[str, ...],
        Parameter(name="--set", negative=""),
    ] = (),
) -> None:
    """Generate standard Harbor task directories from a `ria.task` template."""
    try:
        result = build_tasks(
            target,
            into=into,
            lint=lint,
            prune=prune,
            dry_run=dry_run,
            with_hints=with_hints,
            dangerously_allow_unpinned_containers=dangerously_allow_unpinned_containers,
            dangerously_allow_raw_dockerfile=dangerously_allow_raw_dockerfile,
            dangerously_allow_extra_toml=dangerously_allow_extra_toml,
            dangerously_allow_sidecar_host_env=dangerously_allow_sidecar_host_env,
            overrides=overrides,
        )
    except (ValueError, OSError, TypeError, RuntimeError) as err:
        reraise_sanitized_cli_error(err)
    print(sanitize_terminal_text(result.gen.stats()))
    if dry_run:
        for item in result.gen.tasks:
            print(f"  {sanitize_terminal_text(item.id)}")
    else:
        for path in result.written:
            print(f"  {sanitize_terminal_text(str(path))}")
