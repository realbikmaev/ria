import base64
import json
import os
import shutil
import time
import tomllib
from pathlib import Path

import pytest

from ria import build_tasks, init_project, run_task, stage_qa_task
from ria.core.toml_yaml import dump_toml
from ria.qa.leak_scan import verify_no_setup_secrets_leaked
from ria.qa.mirror import mirror_task_without_secrets
from ria.qa.redact_docker import sanitize_dockerfile_text
from ria.qa.tree_copy import copy_task_tree_safe
from test.sec_helpers import pinned_image


def test_qa_redaction_service_named_build_json_escapes_compose_dollars_and_multistage(
    tmp_path: Path,
) -> None:
    from ria.qa.redact_compose import redact_compose_ast_node
    from ria.qa.redact_config import redact_config_overrides_dict

    compose_doc: dict[str, object] = {
        "services": {
            "build": {
                "image": pinned_image,
                "environment": {"KEY": "s$$ecret_build_svc_9999"},
                "command": [
                    "srv",
                    "--api-key",
                    "cmd$$secret_8888",
                    "--token=eq$$secret_7777",
                    "Bearer br$$secret_6666",
                ],
            }
        }
    }
    redacted_c: list[tuple[str, str]] = []
    custom_dfs: list[tuple[Path, str, str, bool]] = []
    assert redact_compose_ast_node(
        compose_doc,
        stage_dir=tmp_path,
        rel_label="tests/docker-compose.yaml",
        redacted=redacted_c,
        custom_dockerfiles=custom_dfs,
    )
    vals_c = {val for _, val in redacted_c}
    assert "s$ecret_build_svc_9999" in vals_c
    assert "cmd$secret_8888" in vals_c
    assert "eq$secret_7777" in vals_c
    assert "br$secret_6666" in vals_c

    overrides_map: dict[str, object] = {
        "foo.command": {"env": {"HIDDEN_OVERRIDE": "override_secret_5555"}}
    }
    redacted_o: list[tuple[str, str]] = []
    assert redact_config_overrides_dict(
        overrides_map,
        rel_label="tests/ria/x.json",
        redacted=redacted_o,
    )
    assert any(v == "override_secret_5555" for _, v in redacted_o)

    modern_df = f"""FROM {pinned_image}
ENV MULTILINE="line1\\ncaf\\u00e9-secret-9999" TABBED="prefix\\tdummy-tab-secret-9999"
ARG PEM="a\\"b\\ncaf\\u00e9-arg-9999\\$tail"
"""
    redacted_df: list[tuple[str, str]] = []
    _, df_changed = sanitize_dockerfile_text(
        modern_df,
        rel_label="tests/Dockerfile",
        strip_dotenv_copy=True,
        redact_env=True,
        redacted=redacted_df,
    )
    assert df_changed is True
    vals_df = {val for _, val in redacted_df}
    assert "line1\ncafé-secret-9999" in vals_df
    assert "prefix\tdummy-tab-secret-9999" in vals_df
    assert 'a"b\ncafé-arg-9999$tail' in vals_df

    multi_agent_df = f"""FROM {pinned_image} AS builder
ARG HF_TOKEN="hf_stage1_secret_1111"
ENV BUILD_KEY="stage1_env_secret_2222"
FROM {pinned_image}
ARG FINAL_ARG="final_arg_secret_3333"
ONBUILD ENV ONB_KEY="onbuild_secret_4444"
ENV PATH="/opt/ria/bin:${{PATH}}"
ENV AGY_CLI_DISABLE_AUTO_UPDATE="true"
"""
    redacted_multi: list[tuple[str, str]] = []
    out_multi, multi_changed = sanitize_dockerfile_text(
        multi_agent_df,
        rel_label="environment/Dockerfile",
        strip_dotenv_copy=True,
        redact_env=False,
        redacted=redacted_multi,
    )
    assert multi_changed is True
    for leaked in (
        "hf_stage1_secret_1111",
        "stage1_env_secret_2222",
        "final_arg_secret_3333",
        "onbuild_secret_4444",
    ):
        assert leaked not in out_multi
        assert any(v == leaked for _, v in redacted_multi)
    assert 'ENV PATH="/opt/ria/bin:${PATH}"' in out_multi
    assert 'ENV AGY_CLI_DISABLE_AUTO_UPDATE="true"' in out_multi


def test_qa_linear_regexes_ram_caps_fail_closed_staging_and_spaceeq_dotenv(
    tmp_path: Path,
) -> None:
    from ria.core.dotenv import parse_dotenv_entries
    from ria.qa.leak_scan import extract_shell_fallback_values
    from ria.qa.redact_compose import is_secret_cmd_flag
    from ria.qa.redact_config import redact_mirror_config_json_secrets

    t0 = time.monotonic()
    assert is_secret_cmd_flag("--" + "key" * 8000 + "!") is False
    assert is_secret_cmd_flag("--api-key") is True
    assert extract_shell_fallback_values("${a=" * 8000) == []
    assert extract_shell_fallback_values("${a=" * 8000 + "}") == ["${a=" * 7999]
    assert extract_shell_fallback_values("${FOO:-sec_1234} ${BAR=sec_5678}") == [
        "sec_1234",
        "sec_5678",
    ]
    assert (time.monotonic() - t0) < 0.5

    spaceeq = parse_dotenv_entries(
        "EMPTY2= K9=dummy-spaceeq2-secret-9999\nEMPTY3= export K10=dummy-spaceeq3-secret-8888\n",
        include_shell_splits=True,
    )
    spaceeq_vals = {val for _, val in spaceeq}
    assert "dummy-spaceeq2-secret-9999" in spaceeq_vals
    assert "dummy-spaceeq3-secret-8888" in spaceeq_vals

    deep_snap = tmp_path / "deep_snap"
    (deep_snap / "environment" / "ria").mkdir(parents=True)
    deep_json = '{"a":' * 40 + "1" + "}" * 40
    _ = (deep_snap / "environment" / "ria" / "deep.json").write_text(
        deep_json, encoding="utf-8"
    )
    with pytest.raises(ValueError, match="nesting cap"):
        _ = redact_mirror_config_json_secrets(deep_snap)

    project = init_project("sdpa", into=tmp_path)
    built = build_tasks(
        str(project / "sdpa" / "task.py"),
        into=project / "tasks",
        lint=False,
    )
    good_task = built.written[0]

    bad_missing_inst = tmp_path / "bad_missing_inst"
    _ = shutil.copytree(good_task, bad_missing_inst)
    (bad_missing_inst / "instruction.md").unlink()
    with pytest.raises(ValueError, match="QA staging requires a strict ria task"):
        _ = stage_qa_task(bad_missing_inst, tmp_path / "out_missing_inst")
    with pytest.raises(ValueError, match="QA staging requires a strict ria task"):
        _ = run_task(
            bad_missing_inst,
            agent="oracle",
            qa=True,
            dry_run=True,
        )

    bad_priv = tmp_path / "bad_priv"
    _ = shutil.copytree(good_task, bad_priv)
    _ = (bad_priv / "environment" / "docker-compose.yaml").write_text(
        f'services:\n  svc:\n    image: "{pinned_image}"\n    privileged: true\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="disallowed Compose directive"):
        _ = stage_qa_task(bad_priv, tmp_path / "out_priv")

    bad_traversal = tmp_path / "bad_traversal"
    _ = shutil.copytree(good_task, bad_traversal)
    toml_p = bad_traversal / "task.toml"
    _ = toml_p.write_text(
        toml_p.read_text(encoding="utf-8")
        + '\nartifacts = ["/home/agent/qa/../../etc/shadow"]\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="strict ria task|artifact"):
        _ = stage_qa_task(bad_traversal, tmp_path / "out_trav")

    bad_root_agent = tmp_path / "bad_root_agent"
    _ = shutil.copytree(good_task, bad_root_agent)
    rt_toml = bad_root_agent / "task.toml"
    _ = rt_toml.write_text(
        rt_toml.read_text(encoding="utf-8").replace(
            'user = "agent"',
            'user = "root"',
            1,
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="QA staging requires a strict ria task"):
        _ = stage_qa_task(bad_root_agent, tmp_path / "out_root_agent")


def test_qa_dotenv_encodings_toml_compose_custody_and_heredoc_regressions(
    tmp_path: Path,
) -> None:
    import datetime

    from ria.core.dotenv import parse_dotenv_entries
    from ria.qa.leak_scan import (
        expand_secret_needles,
    )
    from ria.qa.redact_docker import sanitize_dockerfile_text
    from ria.qa.redact_docker_line import is_dotenv_copy_line
    from ria.qa.stage import stage_qa_task_in_tempdir

    entries = dict(
        parse_dotenv_entries(
            """export K1=$'sk-ansic-secret-9999'
K2=$'sk-bare-ansic-secret-9999'
export K3=$"sk-locale-secret-9999"
if [ -n "$X" ]; then export K4="sk-inline-if-9999"; fi
[ -f x ] && export K5="sk-and-9999"
{ export K6="sk-brace-9999"; }
(export K7="sk-paren-9999")
PAD="zxqv_pad_only"\rHF_TOKEN="sk-lone-cr-secret-9999"\rCONT=\\
  sk-indented-cont-9999
"""
        )
    )
    assert entries["K1"] == "sk-ansic-secret-9999"
    assert entries["K2"] == "sk-bare-ansic-secret-9999"
    assert entries["K3"] == "sk-locale-secret-9999"
    assert entries["K4"] == "sk-inline-if-9999"
    assert entries["K5"] == "sk-and-9999"
    assert entries["K6"] == "sk-brace-9999"
    assert entries["K7"] == "sk-paren-9999"
    assert entries["HF_TOKEN"] == "sk-lone-cr-secret-9999"
    assert entries["CONT"] == "sk-indented-cont-9999"

    secret = "hf_super_secret_9999"
    needles = set(expand_secret_needles(secret))
    shift1_b64 = base64.b64encode(b"a" + secret.encode("utf-8"))
    shift2_b64 = base64.b64encode(b'{"token": "' + secret.encode("utf-8") + b'"}')
    assert any(pat in shift1_b64 for pat in needles)
    assert any(pat in shift2_b64 for pat in needles)
    assert secret.encode("utf-16-le") in needles
    assert secret.encode("utf-16-be") in needles
    assert b"sk-partially-quoted-9999" in set(
        expand_secret_needles('Bearer "sk-partially-quoted-9999"')
    )
    assert b"sk-fallback-toml-9999" in set(
        expand_secret_needles("${JUDGE_KEY:-sk-fallback-toml-9999}")
    )

    big_json = json.dumps({f"k{i}": f"val-{i:04d}-token" for i in range(600)})
    min_big_json_bytes = 15_000
    assert len(big_json) > min_big_json_bytes
    big_needles = expand_secret_needles(big_json)
    assert b"val-0001-token" in big_needles

    toml_with_emoji_and_dt = dump_toml(
        {
            "metadata": {
                "description": "fast kernel \U0001f680",
                "created_at": datetime.datetime(
                    2026,
                    12,
                    15,
                    10,
                    0,
                    0,
                    tzinfo=datetime.UTC,
                ),
            }
        }
    )
    assert "\\ud83d" not in toml_with_emoji_and_dt
    parsed_toml = tomllib.loads(toml_with_emoji_and_dt)
    assert parsed_toml["metadata"]["description"] == "fast kernel \U0001f680"

    assert is_dotenv_copy_line('COPY [".env","/ria_cfg"]')
    assert is_dotenv_copy_line("COPY .env.d/token /ria/.env.d/token")
    assert is_dotenv_copy_line("COPY <<EOF /ria/.env.d/inline_token")

    hd_redacted: list[tuple[str, str]] = []
    sanitized_hd, changed_hd = sanitize_dockerfile_text(
        f"FROM {pinned_image}\nCOPY <<EOF /ria/.env\nHEREDOC_KEY=sk-heredoc-unrecorded-9999\nEOF\n",
        rel_label="tests/Dockerfile",
        strip_dotenv_copy=True,
        redact_env=True,
        redacted=hd_redacted,
    )
    assert changed_hd is True
    assert "sk-heredoc-unrecorded-9999" not in sanitized_hd
    assert any(v == "sk-heredoc-unrecorded-9999" for _, v in hd_redacted)

    legacy_redacted: list[tuple[str, str]] = []
    _, _ = sanitize_dockerfile_text(
        f"FROM {pinned_image}\nENV JUDGE_KEY sk-legacy\\ escaped\\ 9999\n",
        rel_label="tests/Dockerfile",
        strip_dotenv_copy=True,
        redact_env=True,
        redacted=legacy_redacted,
    )
    assert any(v == "sk-legacy escaped 9999" for _, v in legacy_redacted)

    project = init_project("sdpa", into=tmp_path)
    built = build_tasks(
        str(project / "sdpa" / "task.py"),
        into=project / "tasks",
        lint=False,
    )
    base_task = built.written[0]

    envd_task = tmp_path / "envd_task"
    _ = shutil.copytree(base_task, envd_task)
    envd_dir = envd_task / "environment" / ".env.d"
    envd_dir.mkdir(parents=True)
    _ = (envd_dir / "tokens").write_text(
        "v=1\nsk-envd-raw-secret-9999\n", encoding="utf-8"
    )
    _ = (envd_task / "instruction.md").write_text(
        "leak sk-envd-raw-secret-9999\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="unexpected dotenv file"):
        _ = stage_qa_task(envd_task, tmp_path / "qa_envd_outer")
    shutil.rmtree(envd_dir)
    ria_envd_dir = envd_task / "environment" / "ria" / ".env.d"
    ria_envd_dir.mkdir(parents=True)
    _ = (ria_envd_dir / "tokens").write_text(
        "v=1\nsk-envd-raw-secret-9999\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="unexpected dotenv file"):
        _ = stage_qa_task(envd_task, tmp_path / "qa_envd_out")
    envd_mirror_stage = tmp_path / "qa_envd_mirror"
    copy_task_tree_safe(envd_task, envd_mirror_stage)
    with pytest.raises(ValueError, match="leaks setup secret"):
        _ = mirror_task_without_secrets(envd_mirror_stage)

    nested_task = tmp_path / "nested_task"
    _ = shutil.copytree(base_task, nested_task)
    nested_toml = nested_task / "task.toml"
    nested_toml_extra = """
# OLD_KEY = "sk-comment-secret-9999"
[metadata.ENV]
API_KEY = "sk-upper-env-9999"
[metadata.Headers]
Authorization = "Bearer sk-upper-hdr-9999"
[metadata.env.nested]
API_KEY = "sk-nested-toml-9999"
"""
    orig_nested = nested_toml.read_text(encoding="utf-8")
    _ = nested_toml.write_text(
        orig_nested.replace(
            'artifacts = ["/home/agent/kernel.py"]',
            'artifacts = ["/home/agent/qa/report.txt"]',
            1,
        )
        + nested_toml_extra,
        encoding="utf-8",
    )
    _ = (nested_task / "environment" / "ria" / "extra.json").write_text(
        json.dumps(
            {
                "env": {"JUDGE_KEY": "sk-non-override-json-9999"},
                "overrides": {
                    "verifier": {
                        "kind": "env",
                        "args": ["PATH", "/usr/bin"],
                        "env": {"SMUGGLED_KEY": "sk-json-early-ret-9999"},
                    },
                    "verifier.sidecars.judge.command": [
                        "vllm",
                        "serve",
                        "--api-key",
                        "sk-override-cmd-9999",
                    ],
                },
            }
        ),
        encoding="utf-8",
    )
    qa_nested = stage_qa_task(nested_task, tmp_path / "qa_nested_out")
    mirror_toml_text = (qa_nested / "environment" / "task" / "task.toml").read_text(
        encoding="utf-8"
    )
    for leaked in (
        "sk-comment-secret-9999",
        "sk-upper-env-9999",
        "sk-upper-hdr-9999",
        "sk-nested-toml-9999",
    ):
        assert leaked not in mirror_toml_text
    mirror_json_text = (
        qa_nested / "environment" / "task" / "environment" / "ria" / "extra.json"
    ).read_text(encoding="utf-8")
    for leaked in (
        "sk-non-override-json-9999",
        "sk-json-early-ret-9999",
        "sk-override-cmd-9999",
    ):
        assert leaked not in mirror_json_text
    qa_parsed = tomllib.loads((qa_nested / "task.toml").read_text(encoding="utf-8"))
    assert "/home/agent/qa/report.txt" not in qa_parsed["artifacts"]
    assert "/home/agent/qa" in qa_parsed["artifacts"]

    compose_task = tmp_path / "compose_task"
    _ = shutil.copytree(base_task, compose_task)
    _ = (compose_task / "environment" / "docker-compose.yaml").write_text(
        f'services:\n  judge:\n    image: "{pinned_image}"\n    env_file: ./judge.vars\n',
        encoding="utf-8",
    )
    with pytest.raises(
        ValueError, match="disallowed Compose directive|forbidden Compose directive"
    ):
        _ = stage_qa_task(compose_task, tmp_path / "qa_compose_bad")

    victim_parent = tmp_path / "victim_parent"
    (victim_parent / "nvfp4").mkdir(parents=True)
    _ = (victim_parent / "nvfp4" / "keep.txt").write_text(
        "precious\n", encoding="utf-8"
    )
    sym_tmp = tmp_path / "sym_tmp"
    os.symlink(victim_parent, sym_tmp)
    with pytest.raises(ValueError, match="symlink refused"):
        _ = stage_qa_task_in_tempdir(
            base_task,
            "nvfp4",
            str(sym_tmp),
        )
    assert (victim_parent / "nvfp4" / "keep.txt").read_text(
        encoding="utf-8"
    ) == "precious\n"

    precious_file = tmp_path / "precious_script.py"
    _ = precious_file.write_text("print('keep')\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a directory"):
        _ = stage_qa_task(base_task, precious_file)
    assert precious_file.read_text(encoding="utf-8") == "print('keep')\n"

    preexist_task = tmp_path / "preexist_task"
    _ = shutil.copytree(base_task, preexist_task)
    _ = (preexist_task / "environment" / "task").write_text("file", encoding="utf-8")
    with pytest.raises(ValueError, match="pre-existing environment/task"):
        _ = stage_qa_task(preexist_task, tmp_path / "qa_preexist")

    fifo_snap = tmp_path / "fifo_snap"
    fifo_snap.mkdir()
    os.mkfifo(fifo_snap / "pipe")
    with pytest.raises(ValueError, match="special file refused"):
        verify_no_setup_secrets_leaked(
            base_task,
            fifo_snap,
            extra_secrets=[("K", "secret-9999")],
        )

    trail_task = tmp_path / "trail_task"
    _ = shutil.copytree(base_task, trail_task)
    df_path = trail_task / "environment" / "Dockerfile"
    _ = df_path.write_text(
        df_path.read_text(encoding="utf-8") + "\nRUN echo trailing \\\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="active line continuation"):
        _ = stage_qa_task(trail_task, tmp_path / "qa_trail")
