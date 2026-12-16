# ria

typed python compiler from declarative `task` families to hardened harbor (`0.27.0`) rl task directories (`tasks/<id>/`).

## rules

when adding a rule, check if `slopless` or `tool/lint.py` can enforce it before adding it here.

- minimalism / yagni: only add fields and knobs needed right now.
- upstream harbor boundaries (`CALL.md`, call 9): when harbor `0.27.0` defaults or behaviors are unsafe, loudly reject the unsafe surface, narrow to the safe subset where possible, and log the upstream bug in `CALL.md`.
- authoring surface: keep `task.py` readable as a whiteboard spec of the task family and grader (`def grade` ~10–20 lines in story/pipeline form; extract mechanics into sibling helpers imported as descriptive verb phrases, never one opaque `return grade(out)` wrapper).
- naming conventions: singular names for maintainer-facing internals (`test/`, `tool/`, `job/`, `sidecar`), standard harbor plurals for generated output (`tasks/`, `tests/`, `solution/`). keep `phase` (`phase.agent`, `phase.verifier`) distinct from `stage` (`agent=stage(...)`, `verifier=stage(...)`).
- layout taste: sort fields/params roughly shortest-to-longest while keeping related ones grouped; order class methods and cli commands by lifecycle (`init`, `build`, `run`, `test`, `setup`, `grade`).
- harbor `reward.json`: every value must be a finite number — never write strings into `reward.json` (write reasons to `/logs/verifier/misbehavior.txt` and stderr).
- tests and examples: use blackwell sdpa kernel examples (`nvfp4`/`fp8`/`bf16`, `mha`/`gqa`/`mqa`, `1k`/`8k`/`32k`).
- dependencies: add deps only with `uv add`, never by hand-editing `pyproject.toml`.

## workflow

- `just lint`: `ruff`, `slopless`, `tool/lint.py`, `ty check --error-on-warning`, `basedpyright`, and unit `pytest`. must pass before every commit.
- `just bump-agents`: updates pinned `claude-code`, `codex`, and `antigravity-cli` releases (`--check` for dry-run).
- `just e2e`: live docker + harbor integration tests (`uv run pytest -m docker -v`).
- `just install`: editable-installs `ria` via `uv tool`.
- keep local roadmaps in gitignored `PLAN.md`, never `TODO.md`.
- fix and land real qa and security findings directly with regression tests and `just lint` green.
