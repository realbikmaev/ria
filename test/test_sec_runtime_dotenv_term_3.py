import shutil
from pathlib import Path

import pytest

from ria import build_tasks, init_project, run_grade, run_task, stage_qa_task
from ria.core.dotenv import parse_dotenv
from ria.policy.loader import resolve_task_class
from ria.qa.mirror import mirror_task_without_secrets
from ria.qa.tree_copy import copy_task_tree_safe
from ria.runtime.reward_io import record_misbehavior
from test.sec_helpers import pinned_image, write_minimal_task


def test_terminal_sanitization_blocks_ansi_c1_bidi_across_warnings_cli_and_outcomes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from ria.core.terminal import sanitize_terminal_text
    from ria.ria import ria as cli_app
    from ria.run.config import test_case_result
    from ria.run.outcome import format_exception

    project = init_project("sdpa", into=tmp_path)

    ansi_dir_name = "task_\x1b[31mDRYRUN\x1b[0m\u202e"
    ansi_task = write_minimal_task(project, "ansi_ok")
    moved_ansi = project / "tasks" / ansi_dir_name
    _ = shutil.move(str(ansi_task), str(moved_ansi))
    _ = capsys.readouterr()
    with pytest.raises(SystemExit) as dry_exc:
        cli_app(["run", str(moved_ansi), "--dry-run"])
    assert dry_exc.value.code == 0
    dry_out = capsys.readouterr().out
    assert "\x1b" not in dry_out
    assert "\u202e" not in dry_out
    assert "\\x1b[31mDRYRUN" in dry_out

    step_ansi = write_minimal_task(project, "step_ansi")
    evil_step_dir = step_ansi / "steps" / "\x1b[31mMARKER" / "environment"
    evil_step_dir.mkdir(parents=True)
    _ = (evil_step_dir / "Dockerfile").write_text(
        "FROM alpine:latest\n", encoding="utf-8"
    )
    _ = capsys.readouterr()
    _ = run_task(
        step_ansi,
        agent="oracle",
        dry_run=True,
        dangerously_allow_unpinned_containers=True,
        dangerously_allow_vanilla_tasks=True,
    )
    warn_err = capsys.readouterr().err
    assert "\x1b" not in warn_err
    assert "\\x1b[31mMARKER" in warn_err

    mcp_task = write_minimal_task(project, "mcp_ansi")
    mcp_toml = mcp_task / "task.toml"
    _ = mcp_toml.write_text(
        mcp_toml.read_text(encoding="utf-8")
        + '\n["\\u001b[31mINJECT\\u001b[0m\\u202e"]\nmcp_servers = [{ name = "x" }]\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError) as mcp_exc:
        cli_app(["run", str(mcp_task), "--dry-run"])
    mcp_msg = str(mcp_exc.value)
    assert "\x1b" not in mcp_msg
    assert "\u202e" not in mcp_msg
    assert "\\x1b[31mINJECT" in mcp_msg

    dotenv_task = write_minimal_task(project, "dotenv_ansi")
    _ = (dotenv_task / "environment" / ".env\x1b[31mDOTENV").write_text(
        "K=1\n", encoding="utf-8"
    )
    with pytest.raises(ValueError) as env_exc:
        cli_app(["run", str(dotenv_task), "--dry-run"])
    assert "\x1b" not in str(env_exc.value)

    long_exc = format_exception(
        {
            "exception_type": "Err\x1b[31m",
            "exception_message": "\r\u202e" + ("A" * 2000),
        }
    )
    assert long_exc is not None
    max_exception_chars = 512
    assert len(long_exc) <= max_exception_chars
    assert "\x1b" not in long_exc
    assert "\r" not in long_exc
    assert "\u202e" not in long_exc

    case = test_case_result(
        kind="fail",
        script=Path("bad_\x1b[31m\u202e.sh"),
        passed=False,
        reward=0.0,
        exception="boom\x1b[31m\r\u202e",
        job_dir=tmp_path,
    )
    line = case.format_line()
    assert "\x1b" not in line
    assert "\r" not in line
    assert "\u202e" not in line
    assert sanitize_terminal_text("a\x9bb") == "a\\x9bb"


def test_misbehavior_diagnostics_escape_controls_bidi_and_cap_length(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    agent_dir = tmp_path / "agent_work"
    sub_dir = agent_dir / "sub"
    sub_dir.mkdir(parents=True)
    forged_name = "big\nFORGED_LINE\rOVERWRITE\x1b[2J\u202ebidi.bin"
    _ = (sub_dir / forged_name).write_bytes(b"x" * 64)

    task_file = tmp_path / "sdpa_diag.py"
    _ = task_file.write_text(
        f"""from pathlib import Path
from typing import override

from ria import axis, container, harbor, image, stage, submission, task


class dtype(axis):
    nvfp4 = ...


class sdpa_diag(task):
    dtype: dtype

    @override
    def instruction(self) -> str:
        return "write sub"

    @override
    def build(self) -> harbor:
        box = container(image=image.from_base("{pinned_image}"))
        return harbor(
            agent=stage(container=box, workdir="{agent_dir.as_posix()}"),
            verifier=stage(container=box),
            submissions=[submission(path="sub", max_bytes=16)],
        )

    @override
    def grade(self, out: Path) -> float:
        return 1.0
""",
        encoding="utf-8",
    )

    cfg_path = tmp_path / "nvfp4.json"
    _ = cfg_path.write_text(
        resolve_task_class(f"{task_file}:sdpa_diag")
        .model_validate({"dtype": "nvfp4"})
        .dump_config(seed=1),
        encoding="utf-8",
    )
    reward_path = tmp_path / "reward.json"
    misbehavior_path = tmp_path / "misbehavior.txt"
    payload = run_grade(
        f"{task_file}:sdpa_diag",
        cfg_path,
        reward_path=reward_path,
    )
    assert payload == {"reward": 0.0, "misbehavior": 1.0}

    stderr_text = capsys.readouterr().err
    misb_text = misbehavior_path.read_text(encoding="utf-8")
    assert len(misb_text.splitlines()) == 1
    assert len(stderr_text.splitlines()) == 1
    for out_text in (misb_text, stderr_text):
        assert "\\nFORGED_LINE\\rOVERWRITE\\x1b[2J\\u202ebidi.bin" in out_text
        assert "\r" not in out_text
        assert "\x1b" not in out_text
        assert "\u202e" not in out_text

    long_reward = tmp_path / "long_reward.json"
    long_misb = tmp_path / "long_misbehavior.txt"
    _ = record_misbehavior(
        long_reward,
        long_misb,
        "a" * 2_000,
    )
    recorded = long_misb.read_text(encoding="utf-8").rstrip("\n")
    assert len(recorded) == 512
    assert recorded.endswith("...")


def test_dotenv_multiline_bom_envrc_and_env_dir_secret_scan(tmp_path: Path) -> None:
    sample = """\ufeffDUMMY_BOM=dummy-bom-secret-1111
DUMMY_PEM="-----BEGIN PRIVATE KEY-----
dummy-pem-body-2221
-----END PRIVATE KEY-----"
DUMMY_JSON='{
  "token": "dummy-multi-2222"
}'
DUMMY_EMPTY="
dummy-line2-secret-2223
"
DUMMY_ESC="abc\\$def-3333"
DUMMY_BT="abc\\`def-3334"
DUMMY_SQ='ab'\\''secret-4444'
DUMMY_CAT='ab'"secret-4445"
declare -x DUMMY_DECL=dummy-decl-5551
typeset -x DUMMY_TYPE=dummy-type-5552
readonly DUMMY_RO=dummy-ro-5553
export A="x" B="dummy-multi-assign-6666"
export C=x D=dummy-unquoted-multi-6667
"""
    parsed = parse_dotenv(sample)
    assert parsed["DUMMY_BOM"] == "dummy-bom-secret-1111"
    assert "dummy-pem-body-2221" in parsed["DUMMY_PEM"]
    assert "dummy-multi-2222" in parsed["DUMMY_JSON"]
    assert "dummy-line2-secret-2223" in parsed["DUMMY_EMPTY"]
    assert parsed["DUMMY_ESC"] == "abc$def-3333"
    assert parsed["DUMMY_BT"] == "abc`def-3334"
    assert parsed["DUMMY_SQ"] == "ab'secret-4444"
    assert parsed["DUMMY_CAT"] == "absecret-4445"
    assert parsed["DUMMY_DECL"] == "dummy-decl-5551"
    assert parsed["DUMMY_TYPE"] == "dummy-type-5552"
    assert parsed["DUMMY_RO"] == "dummy-ro-5553"
    assert parsed["B"] == "dummy-multi-assign-6666"
    assert parsed["D"] == "dummy-unquoted-multi-6667"

    project = init_project("sdpa", into=tmp_path)
    built = build_tasks(
        str(project / "sdpa" / "task.py"),
        into=project / "tasks",
        lint=False,
    )
    prod_dir = built.written[0]
    _ = (prod_dir / "environment" / "ria" / ".env").write_text(sample, encoding="utf-8")
    env_d = prod_dir / "environment" / "ria" / ".env.d"
    env_d.mkdir()
    _ = (env_d / "secrets.conf").write_text(
        "CONF_KEY=dummy-envdir-secret-7777\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="unexpected dotenv file"):
        _ = stage_qa_task(prod_dir, tmp_path / "qa_nested_dotenv_fail")
    instr_path = prod_dir / "instruction.md"
    orig_instr = instr_path.read_text(encoding="utf-8")
    for idx, leaked in enumerate(
        (
            "dummy-bom-secret-1111",
            "dummy-pem-body-2221",
            "dummy-multi-2222",
            "dummy-line2-secret-2223",
            "abc$def-3333",
            "abc`def-3334",
            "ab'secret-4444",
            "absecret-4445",
            "dummy-decl-5551",
            "dummy-type-5552",
            "dummy-ro-5553",
            "dummy-multi-assign-6666",
            "dummy-unquoted-multi-6667",
            "dummy-envdir-secret-7777",
        )
    ):
        _ = instr_path.write_text(f"{orig_instr}\n{leaked}\n", encoding="utf-8")
        leak_stage = tmp_path / f"qa_leak_{idx}"
        copy_task_tree_safe(prod_dir, leak_stage)
        with pytest.raises(ValueError, match="QA snapshot leaks setup secret"):
            _ = mirror_task_without_secrets(leak_stage)
