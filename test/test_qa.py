import tomllib
from pathlib import Path
from typing import cast

from ria import build_tasks, init_project, run_task, stage_qa_task
from ria.codegen import run_harbor_lint


def test_stage_qa_task_copies_full_task_strips_secrets_and_lints_clean(
    tmp_path: Path,
) -> None:
    project = init_project("sdpa", into=tmp_path)
    task_py = project / "sdpa" / "task.py"
    _ = task_py.write_text(
        """from pathlib import Path
from typing import override

from ria import axis, container, harbor, image, phase, setup_config, stage, task


class dtype(axis):
    nvfp4 = ...


class sdpa(task):
    dtype: dtype

    @override
    def instruction(self) -> str:
        return f"Write `/home/agent/answer.txt` containing `{self.dtype}`."

    @override
    def qa(self) -> str:
        return "check whether target.txt leaks directly in /home/agent."

    @override
    def build(self) -> harbor:
        box = container(image=image.from_base("python:3.12-slim"))
        return harbor(
            agent=stage(container=box, timeout_sec=600),
            verifier=stage(container=box, timeout_sec=120),
            setup=setup_config(env={"HF_TOKEN": "super-secret"}),
            solve=Path(__file__).resolve().parent / "solve.sh",
            submissions=["answer.txt"],
        )

    @override
    def setup(self, phase: phase, workdir: Path) -> None:
        if phase is phase.agent:
            _ = (workdir / "target.txt").write_text(str(self.dtype) + "\\n", encoding="utf-8")

    @override
    def grade(self, out: Path) -> float:
        answer = out / "answer.txt"
        if not answer.is_file():
            return 0.0
        return 1.0 if answer.read_text(encoding="utf-8").strip() == str(self.dtype) else 0.0
""",
        encoding="utf-8",
    )

    prod_tasks = project / "tasks"
    built = build_tasks(str(task_py), into=prod_tasks, lint=True)
    prod_dir = built.written[0]
    assert (prod_dir / "environment" / "ria" / ".env").is_file()

    prod_instruction_before = (prod_dir / "instruction.md").read_text(encoding="utf-8")
    prod_toml_before = (prod_dir / "task.toml").read_text(encoding="utf-8")

    staged = stage_qa_task(prod_dir, tmp_path / "staged-qa")
    run_harbor_lint([staged])

    # prod dir untouched
    assert (prod_dir / "instruction.md").read_text(
        encoding="utf-8"
    ) == prod_instruction_before
    assert (prod_dir / "task.toml").read_text(encoding="utf-8") == prod_toml_before

    # verbatim copy at environment/task/ with secrets stripped
    mirror = staged / "environment" / "task"
    assert (mirror / "instruction.md").read_text(
        encoding="utf-8"
    ) == prod_instruction_before
    assert (mirror / "task.toml").read_text(encoding="utf-8") == prod_toml_before
    assert (mirror / "tests" / "test.sh").is_file()
    assert (mirror / "solution" / "solve.sh").is_file()
    assert (mirror / "environment" / "ria" / "nvfp4.json").is_file()
    assert (mirror / "environment" / "ria" / "src" / "sdpa" / "task.py").is_file()
    assert (mirror / "environment" / "ria" / "runtime" / "ria" / "runtime.py").is_file()
    assert not (mirror / "environment" / "ria" / ".env").exists()

    # Dockerfile copies mirror into /home/agent/task and locks venvs read-only
    dockerfile = (staged / "environment" / "Dockerfile").read_text(encoding="utf-8")
    assert "COPY task/ /home/agent/task/" in dockerfile
    assert "chmod -R a+rX,a-w /home/agent/task" in dockerfile
    assert "chmod -R a+rX,a-w" in dockerfile
    assert "/opt/venv /opt/ria" in dockerfile

    # task.toml patched with metadata.qa and /home/agent/qa artifact
    qa_toml = cast(
        dict[str, object],
        tomllib.loads((staged / "task.toml").read_text(encoding="utf-8")),
    )
    meta = cast(dict[str, object], qa_toml["metadata"])
    assert meta["qa"] is True
    artifacts = cast(list[object], qa_toml["artifacts"])
    assert "/home/agent/answer.txt" in artifacts
    assert "/home/agent/qa" in artifacts

    # QA instruction references /home/agent/task, /home/agent/qa/qa.md, and task.qa() notes
    qa_inst = (staged / "instruction.md").read_text(encoding="utf-8")
    assert "/home/agent/task/" in qa_inst
    assert "/home/agent/qa/qa.md" in qa_inst
    assert "check whether target.txt leaks directly in /home/agent." in qa_inst


def test_stage_qa_task_builds_verifier_venv_when_present(tmp_path: Path) -> None:
    project = init_project("sdpa", into=tmp_path)
    built = build_tasks(
        str(project / "sdpa" / "task.py"), into=project / "tasks", lint=False
    )
    prod_dir = built.written[0]

    venv_dir = prod_dir / "tests" / "venv"
    venv_dir.mkdir(parents=True)
    _ = (venv_dir / "pyproject.toml").write_text(
        "[project]\nname = 'v'\n", encoding="utf-8"
    )
    _ = (venv_dir / "uv.lock").write_text("version = 1\n", encoding="utf-8")

    staged = stage_qa_task(prod_dir, tmp_path / "staged-qa-venv")
    dockerfile = (staged / "environment" / "Dockerfile").read_text(encoding="utf-8")
    assert "UV_PROJECT_ENVIRONMENT=/opt/verifier-venv" in dockerfile
    assert "chmod -R a+rX,a-w /opt/verifier-venv" in dockerfile
    qa_inst = (staged / "instruction.md").read_text(encoding="utf-8")
    assert "/opt/verifier-venv" in qa_inst


def test_run_task_qa_dry_run_uses_qa_job_prefix(tmp_path: Path) -> None:
    project = init_project("sdpa", into=tmp_path)
    built = build_tasks(
        str(project / "sdpa" / "task.py"), into=project / "tasks", lint=False
    )
    res = run_task(built.written[0], agent="oracle", qa=True, dry_run=True)
    assert res.returncode == 0
    assert res.job_dir.parent == project / "job"
    assert res.job_dir.name.startswith("nvfp4-qa-")
