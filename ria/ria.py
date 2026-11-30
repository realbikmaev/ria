from pathlib import Path
from typing import Annotated

from cyclopts import App, Parameter

from ria.codegen import build_tasks

ria = App(name="ria")


@ria.command(name="build")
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
