from pathlib import Path
from typing import Annotated

from cyclopts import App, Parameter

from ria.codegen import build_tasks
from ria.init import init_project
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
        overrides=overrides,
    )
    print(result.gen.stats())
    if dry_run:
        for item in result.gen.tasks:
            print(f"  {item.id}")
    else:
        for path in result.written:
            print(f"  {path}")


@ria.command(name="setup", sort_key=3)
def cmd_setup(
    *,
    phase: phase,
    task: str,
    config: Path,
) -> None:
    """Run idempotent container setup for the given runtime phase."""
    _ = run_setup(phase, task, config)


@ria.command(name="grade", sort_key=4)
def cmd_grade(
    *,
    task: str,
    config: Path,
) -> None:
    """Stage agent submissions under custody, grade, and write reward.json atomically."""
    _ = run_grade(task, config)
