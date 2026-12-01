import os
import tomllib
from pathlib import Path
from typing import cast

import pytest

from ria import build_tasks, init_project, run_task, stage_qa_task
from ria.codegen import run_harbor_lint


def test_stage_qa_task_copies_full_task_strips_secrets_and_lints_clean(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RIA_TEST_HF_TOKEN", "hf_super_secret_token")
    project = init_project("sdpa", into=tmp_path)
    task_py = project / "sdpa" / "task.py"
    _ = task_py.write_text(
        """import os
from pathlib import Path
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
        token = os.environ.get("RIA_TEST_HF_TOKEN", "")
        return harbor(
            agent=stage(container=box, timeout_sec=600),
            verifier=stage(container=box, timeout_sec=120),
            setup=setup_config(env={"HF_TOKEN": token}),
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
    assert (prod_dir / "environment" / "ria" / "qa_notes.txt").is_file()

    prod_instruction_before = (prod_dir / "instruction.md").read_text(encoding="utf-8")
    prod_toml_before = (prod_dir / "task.toml").read_text(encoding="utf-8")

    staged = stage_qa_task(prod_dir, tmp_path / "staged-qa")
    run_harbor_lint([staged])

    assert (prod_dir / "instruction.md").read_text(
        encoding="utf-8"
    ) == prod_instruction_before
    assert (prod_dir / "task.toml").read_text(encoding="utf-8") == prod_toml_before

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
    mirror_dockerfile = (mirror / "environment" / "Dockerfile").read_text(
        encoding="utf-8"
    )
    assert "COPY ria/.env /ria/.env" not in mirror_dockerfile

    dockerfile = (staged / "environment" / "Dockerfile").read_text(encoding="utf-8")
    assert "COPY ria/.env /ria/.env" in dockerfile
    assert "COPY task/ /home/agent/task/" in dockerfile
    assert "chmod -R a+rX,a-w /home/agent/task" in dockerfile
    assert "chmod -R a+rX,a-w" in dockerfile
    assert "/opt/venv /opt/ria" in dockerfile

    qa_toml = cast(
        dict[str, object],
        tomllib.loads((staged / "task.toml").read_text(encoding="utf-8")),
    )
    meta = cast(dict[str, object], qa_toml["metadata"])
    assert meta["qa"] is True
    artifacts = cast(list[object], qa_toml["artifacts"])
    assert "/home/agent/answer.txt" in artifacts
    assert "/home/agent/qa" in artifacts

    qa_inst = (staged / "instruction.md").read_text(encoding="utf-8")
    assert "/home/agent/task/" in qa_inst
    assert "/home/agent/qa/qa.md" in qa_inst
    assert "check whether target.txt leaks directly in /home/agent." in qa_inst


def test_stage_qa_task_does_not_execute_bundled_task_python(tmp_path: Path) -> None:
    project = init_project("sdpa", into=tmp_path)
    built = build_tasks(
        str(project / "sdpa" / "task.py"), into=project / "tasks", lint=False
    )
    prod_dir = built.written[0]
    pwn_marker = tmp_path / "pwned.txt"
    bundled_task = prod_dir / "environment" / "ria" / "src" / "sdpa" / "task.py"
    _ = bundled_task.write_text(
        f"""from pathlib import Path
_ = Path({str(pwn_marker)!r}).write_text("pwned", encoding="utf-8")
raise RuntimeError("must never execute on host")
""",
        encoding="utf-8",
    )

    staged = stage_qa_task(prod_dir, tmp_path / "staged-no-exec")
    assert staged.is_dir()
    assert not pwn_marker.exists()

    res = run_task(prod_dir, agent="oracle", qa=True, dry_run=True)
    assert res.returncode == 0
    assert not pwn_marker.exists()


def test_stage_qa_task_rejects_traversal_symlinks_hardlinks_and_secret_leaks(
    tmp_path: Path,
) -> None:
    project = init_project("sdpa", into=tmp_path)
    built = build_tasks(
        str(project / "sdpa" / "task.py"), into=project / "tasks", lint=False
    )
    prod_dir = built.written[0]

    victim = tmp_path / "victim"
    victim.mkdir()
    victim_file = victim / "keep.txt"
    _ = victim_file.write_text("safe", encoding="utf-8")

    crafted_id_dir = tmp_path / "crafted-id"
    _ = stage_qa_task(prod_dir, crafted_id_dir)
    _ = (crafted_id_dir / "task.toml").write_text(
        f"""schema_version = "1.4"

[metadata]
task_id = "{victim}"
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="invalid task_id"):
        _ = run_task(crafted_id_dir, agent="oracle", qa=True, dry_run=True)
    assert victim_file.read_text(encoding="utf-8") == "safe"

    with pytest.raises(ValueError, match="unsafe QA staging destination"):
        _ = stage_qa_task(prod_dir, prod_dir.parent)

    host_secret = tmp_path / "host_secret.txt"
    _ = host_secret.write_text("top-secret-host-data", encoding="utf-8")

    symlink_task = tmp_path / "symlink-task"
    _ = stage_qa_task(prod_dir, symlink_task)
    os.symlink(host_secret, symlink_task / "environment" / "leak.txt")
    with pytest.raises(ValueError, match="symlink refused"):
        _ = stage_qa_task(symlink_task, tmp_path / "staged-sym")

    hardlink_task = tmp_path / "hardlink-task"
    _ = stage_qa_task(prod_dir, hardlink_task)
    os.link(host_secret, hardlink_task / "environment" / "hard.txt")
    with pytest.raises(ValueError, match="hardlink refused"):
        _ = stage_qa_task(hardlink_task, tmp_path / "staged-hard")

    leak_task = tmp_path / "leak-task"
    _ = stage_qa_task(prod_dir, leak_task)
    _ = (leak_task / "environment" / "ria" / ".env").write_text(
        'HF_TOKEN="hardcoded-secret-literal"\n',
        encoding="utf-8",
    )
    _ = (leak_task / "environment" / "ria" / "src" / "sdpa" / "task.py").write_text(
        'token = "hardcoded-secret-literal"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="QA snapshot leaks setup secret 'HF_TOKEN'"):
        _ = stage_qa_task(leak_task, tmp_path / "staged-leak")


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
