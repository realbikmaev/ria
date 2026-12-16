import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError

from ria import build_tasks, init_project, run_task, stage_qa_task
from ria.run.config import agent_preset, ria_config
from test.sec_helpers import write_minimal_task


def test_strict_task_toml_closed_key_allowlist(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project = init_project("sdpa", into=tmp_path)
    built = build_tasks(
        str(project / "sdpa" / "task.py"),
        into=project / "tasks",
        lint=False,
    )
    base_task = built.written[0]
    base_toml = (base_task / "task.toml").read_text(encoding="utf-8")

    rich_task = tmp_path / "rich_strict"
    _ = shutil.copytree(base_task, rich_task)
    rich_toml = (
        base_toml.replace(
            "[metadata]\n",
            '[metadata]\ncustom_tag = "blackwell"\n',
            1,
        )
        .replace(
            "[environment]\n",
            '[environment]\ncpus = 4\ngpus = 1\ngpu_types = ["B200"]\nmemory_mb = 8192\nstorage_mb = 20480\n',
            1,
        )
        .replace(
            "[verifier.environment]\n",
            "[verifier.environment]\ncpus = 2\ngpus = 0\nmemory_mb = 4096\nstorage_mb = 10240\n",
            1,
        )
        + """
[environment.env]
SAFE_BUILD_FLAG = "env-flag-alpha-1111"

[verifier.env]
SAFE_GRADE_FLAG = "grade-flag-beta-2222"
"""
    )
    _ = (rich_task / "task.toml").write_text(rich_toml, encoding="utf-8")
    assert (
        run_task(
            rich_task,
            agent="oracle",
            dry_run=True,
            root=project,
        ).returncode
        == 0
    )

    qa_rich = stage_qa_task(rich_task, tmp_path / "qa_rich")
    assert (
        run_task(
            qa_rich,
            agent="oracle",
            dry_run=True,
            root=project,
        ).returncode
        == 0
    )

    strict_reject_cases: list[tuple[str, str, str]] = [
        ("unknown_root", 'extra_root = "x"\n' + base_toml, "root uses unsupported key"),
        (
            "root_solution",
            base_toml + '\n[solution]\nfoo = "bar"\n',
            "root uses unsupported key",
        ),
        (
            "metadata_harbor",
            base_toml + "\n[metadata.harbor]\nlint = {}\n",
            "[metadata].harbor is forbidden",
        ),
        (
            "metadata_ria_extra",
            base_toml.replace(
                "[metadata.ria]\n",
                "[metadata.ria]\nunknown_ria = 1\n",
                1,
            ),
            "[metadata.ria] uses unsupported key",
        ),
        (
            "agent_extra",
            base_toml.replace(
                "[agent]\n",
                "[agent]\noverride_timeout_sec = 999\n",
                1,
            ),
            "[agent] uses unsupported key",
        ),
        (
            "env_extra",
            base_toml.replace(
                "[environment]\n",
                "[environment]\nallow_internet = true\n",
                1,
            ),
            "[environment] uses unsupported key",
        ),
        (
            "env_empty_mcp",
            base_toml.replace(
                "[environment]\n",
                "[environment]\nmcp_servers = []\n",
                1,
            ),
            "[environment] uses unsupported key",
        ),
        (
            "hc_extra",
            base_toml.replace(
                "[environment.healthcheck]\n",
                '[environment.healthcheck]\ninterval = "1s"\n',
                1,
            ),
            "[environment.healthcheck] must contain exact keys",
        ),
        (
            "verifier_extra",
            base_toml.replace(
                "[verifier]\n",
                "[verifier]\noverride_timeout_sec = 999\n",
                1,
            ),
            "[verifier] uses unsupported key",
        ),
        (
            "ver_env_extra",
            base_toml.replace(
                "[verifier.environment]\n",
                "[verifier.environment]\nbuild_timeout_sec = 10\n",
                1,
            ),
            "[verifier.environment] uses unsupported key",
        ),
        (
            "ver_env_empty_mcp",
            base_toml.replace(
                "[verifier.environment]\n",
                "[verifier.environment]\nmcp_servers = []\n",
                1,
            ),
            "[verifier.environment] uses unsupported key",
        ),
        (
            "bad_cpus",
            base_toml.replace(
                "[environment]\n",
                "[environment]\ncpus = -1\n",
                1,
            ),
            "cpus must be a positive finite number",
        ),
        (
            "bad_gpus_bool",
            base_toml.replace(
                "[environment]\n",
                "[environment]\ngpus = true\n",
                1,
            ),
            "gpus must be a non-negative integer",
        ),
        (
            "gpu_types_without_gpus",
            base_toml.replace(
                "[environment]\n",
                '[environment]\ngpu_types = ["B200"]\n',
                1,
            ),
            "gpu_types requires gpus > 0",
        ),
        (
            "bad_memory_mb",
            base_toml.replace(
                "[environment]\n",
                "[environment]\nmemory_mb = 0\n",
                1,
            ),
            "memory_mb must be a positive integer",
        ),
        (
            "bad_env_val_type",
            base_toml + "\n[verifier.env]\nGOOD = 123\n",
            "value must be a string",
        ),
    ]
    for case_name, bad_toml, expected_msg in strict_reject_cases:
        bad_dir = tmp_path / f"strict_{case_name}"
        _ = shutil.copytree(base_task, bad_dir)
        _ = (bad_dir / "task.toml").write_text(bad_toml, encoding="utf-8")
        with pytest.raises(ValueError) as exc_info:
            _ = run_task(
                bad_dir,
                agent="oracle",
                dry_run=True,
                root=project,
            )
        assert expected_msg in str(exc_info.value), (case_name, str(exc_info.value))

    vanilla_extra = tmp_path / "vanilla_extra_key"
    _ = shutil.copytree(base_task, vanilla_extra)
    _ = (vanilla_extra / "task.toml").write_text(
        base_toml.replace(
            "[environment]\n",
            "[environment]\nbuild_timeout_sec = 10\n",
            1,
        ),
        encoding="utf-8",
    )
    _ = capsys.readouterr()
    assert (
        run_task(
            vanilla_extra,
            agent="oracle",
            dry_run=True,
            root=project,
            dangerously_allow_vanilla_tasks=True,
        ).returncode
        == 0
    )
    assert "[environment] uses unsupported key" in capsys.readouterr().err


def test_strict_slashless_models_env_keys_agent_allowlist_effort_and_vanilla_skip_install(
    tmp_path: Path,
) -> None:
    from ria.run.env_expand import expand_env_value

    project = init_project("sdpa", into=tmp_path)
    task_dir = write_minimal_task(project, "allowlist_task")

    for bad_agent in ("acp", "dspy-rlm", "terminus", "terminus-1", "unknown-future"):
        with pytest.raises(ValidationError):
            _ = agent_preset(agent=bad_agent)

    for bad_key in ("X\nLD_PRELOAD", " LD_PRELOAD", "PATH ", "\x1b[1AFAKE"):
        with pytest.raises(ValidationError):
            _ = ria_config(env={bad_key: "1"})
        with pytest.raises(ValidationError):
            _ = agent_preset(agent="oracle", env={bad_key: "1"})
        with pytest.raises(ValueError, match="invalid ria.toml env var"):
            _ = expand_env_value(
                bad_key,
                "1",
                {},
            )

    for bad_model in (
        "gemini/../../evil_path?injected=1#frag",
        "openai/gpt-5?foo=bar",
        "openai/gpt-5#frag",
        "openai//gpt-5",
        "openai/gpt-5/",
        "/openai/gpt-5",
        "openai/gpt;id",
        "openai/gpt'quote",
    ):
        with pytest.raises(ValidationError):
            _ = agent_preset(agent="codex", model=bad_model)
        with pytest.raises(ValueError, match="invalid agent model"):
            _ = run_task(
                task_dir,
                agent="codex",
                model=bad_model,
                dry_run=True,
                root=project,
            )

    with pytest.raises(ValidationError):
        _ = agent_preset(agent="codex", effort="ultra;id")
    with pytest.raises(ValueError, match="invalid agent effort"):
        _ = run_task(
            task_dir,
            agent="codex",
            effort="turbo",
            dry_run=True,
            root=project,
        )

    _ = (project / "ria.toml").write_text(
        """[agent.term_slashless]
agent = "terminus-2"
model = "command-r-08-2024"

[agent.cc_slashless]
agent = "claude-code"
model = "gpt-4o"
kwargs = { skip_install = true }

[agent.cc_van_noskip]
agent = "claude-code"
model = "anthropic/claude-opus-5-5"

[agent.cx_van_noskip]
agent = "codex"
model = "openai/gpt-6.2-sol"
""",
        encoding="utf-8",
    )
    for preset_name in ("term_slashless", "cc_slashless"):
        with pytest.raises(ValueError, match="explicit 'provider/model'"):
            _ = run_task(
                task_dir,
                agent=preset_name,
                dry_run=True,
                root=project,
            )

    for preset_name in ("cc_van_noskip", "cx_van_noskip"):
        with pytest.raises(ValueError, match="skip_install"):
            _ = run_task(
                task_dir,
                agent=preset_name,
                dry_run=True,
                root=project,
                dangerously_allow_vanilla_tasks=True,
            )


def test_strict_run_and_qa_reject_nested_dotenv_entries_anywhere_in_task(
    tmp_path: Path,
) -> None:
    project = init_project("sdpa", into=tmp_path)
    built = build_tasks(
        str(project / "sdpa" / "task.py"),
        into=project / "tasks",
        lint=False,
    )
    task_dir = built.written[0]
    nested_env = task_dir / "environment" / "ria" / ".env"
    _ = nested_env.write_text("SECRET_TOKEN=leaked-1234\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unexpected dotenv file"):
        _ = stage_qa_task(task_dir, tmp_path / "qa-out")

    with pytest.raises(ValueError, match="unexpected dotenv file"):
        _ = run_task(
            task_dir,
            agent="oracle",
            dry_run=True,
            root=project,
        )

    nested_env.unlink()
    nested_env_dir = task_dir / "tests" / "sub" / ".env.local"
    nested_env_dir.mkdir(parents=True)
    _ = (nested_env_dir / "cred").write_text("SECRET=1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unexpected dotenv file"):
        _ = run_task(
            task_dir,
            agent="oracle",
            dry_run=True,
            root=project,
        )
