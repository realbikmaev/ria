import shlex
from pathlib import Path
from typing import Annotated

from cyclopts import App, Parameter

from ria.codegen import build_tasks
from ria.init import init_project
from ria.run import default_test_jobs, run_task, run_tests
from ria.runtime import run_grade, run_setup
from ria.task import phase

ria = App(name="ria")


@ria.command(name="init", sort_key=1)
def cmd_init(
    name: str,
    *,
    into: Path | None = None,
) -> None:
    """Scaffold a new flat ria task project."""
    root = init_project(name, into=into)
    print(f"initialized {root}")


@ria.command(name="build", sort_key=2)
def cmd_build(
    target: str,
    *,
    lint: bool = True,
    prune: bool = True,
    dry_run: bool = False,
    with_hints: bool = False,
    dangerously_allow_unpinned_containers: Annotated[
        bool, Parameter(negative="")
    ] = False,
    dangerously_allow_raw_dockerfile: Annotated[bool, Parameter(negative="")] = False,
    dangerously_allow_extra_toml: Annotated[bool, Parameter(negative="")] = False,
    into: Path | None = None,
    overrides: Annotated[
        tuple[str, ...],
        Parameter(name="--set", negative=""),
    ] = (),
) -> None:
    """Generate vanilla Harbor task directories from a `ria.task` template."""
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
        overrides=overrides,
    )
    print(result.gen.stats())
    if dry_run:
        for item in result.gen.tasks:
            print(f"  {item.id}")
    else:
        for path in result.written:
            print(f"  {path}")


@ria.command(name="run", sort_key=3)
def cmd_run(
    task_dir: Path,
    *,
    agent: Annotated[str, Parameter(name=["--agent", "-a"])] = "oracle",
    env: Annotated[str, Parameter(name=["--env", "-e"])] = "docker",
    model: Annotated[str | None, Parameter(name=["--model", "-m"])] = None,
    effort: str | None = None,
    into: Path | None = None,
    root: Path | None = None,
    qa: bool = False,
    dry_run: bool = False,
    dangerously_allow_unpinned_containers: Annotated[
        bool, Parameter(negative="")
    ] = False,
    dangerously_allow_vanilla_tasks: Annotated[bool, Parameter(negative="")] = False,
    dangerously_allow_modal_compose: Annotated[bool, Parameter(negative="")] = False,
) -> None:
    """Run a built Harbor task using a `ria.toml` preset into `./job/<id>-<date>/`."""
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
    if dry_run:
        print(shlex.join(res.command))
        if res.env_keys:
            print(f"env: {', '.join(res.env_keys)}")
        return
    if res.returncode != 0:
        raise SystemExit(res.returncode)


@ria.command(name="test", sort_key=4)
def cmd_test(
    task_dir: Path,
    *,
    tests: Annotated[Path | None, Parameter(name=["--tests", "-t"])] = None,
    env: Annotated[str, Parameter(name=["--env", "-e"])] = "docker",
    jobs: Annotated[int, Parameter(name=["--jobs", "-j"])] = default_test_jobs,
    into: Path | None = None,
    root: Path | None = None,
    dangerously_allow_unpinned_containers: Annotated[
        bool, Parameter(negative="")
    ] = False,
    dangerously_allow_vanilla_tasks: Annotated[bool, Parameter(negative="")] = False,
    dangerously_allow_modal_compose: Annotated[bool, Parameter(negative="")] = False,
) -> None:
    """Run `<pkg>/test/{pass,fail}/*.sh` regression scripts via `harbor run -a oracle`."""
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
    for case in suite.cases:
        print(case.format_line())
    print(f"job: {suite.job_dir}")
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
    _ = run_setup(phase, task, config)


@ria.command(name="grade", sort_key=6)
def cmd_grade(
    *,
    task: str,
    config: Path,
) -> None:
    """Stage agent submissions under custody, grade, and write reward.json atomically."""
    _ = run_grade(task, config)
