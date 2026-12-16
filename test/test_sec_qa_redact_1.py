import base64
import json
import os
import time
import tomllib
import urllib.parse
from pathlib import Path
from typing import cast

import pytest

from ria import build_tasks, init_project, stage_qa_task
from ria.core.dotenv import parse_dotenv
from ria.qa.leak_scan import verify_no_setup_secrets_leaked
from ria.qa.mirror import mirror_task_without_secrets
from ria.qa.tree_copy import copy_task_tree_safe
from test.sec_helpers import pinned_image


def test_qa_redacts_quoted_dashed_compose_env_keys_and_custom_inline_verifier_dockerfiles(
    tmp_path: Path,
) -> None:
    project = init_project("sdpa", into=tmp_path)
    built = build_tasks(
        str(project / "sdpa" / "task.py"),
        into=project / "tasks",
        lint=False,
    )
    prod_dir = built.written[0]

    _ = (prod_dir / "environment" / "docker-compose.yaml").write_text(
        f"""services:
  sidecar:
    image: "{pinned_image}"
    environment:
      "QUOTED_DOUBLE_TOKEN": "nvfp4-double-secret-1234"
      'QUOTED_SINGLE_TOKEN': 'nvfp4-single-secret-5678'
      DASHED-KEY: "nvfp4-dashed-secret-9012"
      DOTTED.KEY: "nvfp4-dotted-secret-3456"
      NUMERIC_PIN: 987654
      BARE_KEY: "nvfp4-bare-secret-7890"
      PASS_KEY:
      KEEP_REF: "${{SIDE_TOKEN}}"
""",
        encoding="utf-8",
    )

    custom_dir = prod_dir / "tests" / "verifier"
    custom_dir.mkdir(parents=True)
    _ = (custom_dir / "Secretfile").write_text(
        f"""\ufeff# escape=`
FROM {pinned_image}
COPY .env /tmp/.env
ENV CUSTOM_DF_SECRET=`
nvfp4-custom-df-9999
ONBUILD ENV ONB_SECRET=nvfp4-onbuild-6666
""",
        encoding="utf-8",
    )
    subctx_dir = prod_dir / "tests" / "subctx"
    subctx_dir.mkdir(parents=True)
    _ = (subctx_dir / "Dockerfile").write_text(
        f"FROM {pinned_image}\nENV SUBCTX_SECRET=nvfp4-subctx-5555\n",
        encoding="utf-8",
    )
    sidecar_df_dir = prod_dir / "tests" / "sidecar" / "judge"
    sidecar_df_dir.mkdir(parents=True)
    _ = (sidecar_df_dir / "Dockerfile").write_text(
        f"FROM {pinned_image}\nCOPY .env /tmp/.env\nENV SIDECAR_SECRET=nvfp4-sidecar-4444\n",
        encoding="utf-8",
    )
    _ = (prod_dir / "tests" / "docker-compose.yaml").write_text(
        f"""services:
  custom_svc:
    build:
      context: .
      dockerfile: verifier/Secretfile
      args:
        MAP_ARG_SECRET: "nvfp4-map-arg-secret-1111"
  ctx_svc:
    build: subctx
  inline_svc:
    build:
      context: .
      args:
        - LIST_ARG_SECRET=nvfp4-list-arg-secret-2222
      dockerfile_inline: "FROM {pinned_image}\\nCOPY .envrc /tmp/.envrc\\nENV INLINE_DF_SECRET=nvfp4-inline-df-8888\\n"
""",
        encoding="utf-8",
    )
    _ = (prod_dir / "tests" / "docker-compose.yml").write_text(
        f'{{"services": {{"json_inline": {{"build": {{"context": ".", "dockerfile_inline": "FROM {pinned_image}\\nENV JSON_INLINE_SECRET=nvfp4-json-inline-7777\\n"}}}}}}}}\n',
        encoding="utf-8",
    )

    staged = tmp_path / "qa_clean"
    copy_task_tree_safe(prod_dir, staged)
    mirror = mirror_task_without_secrets(staged)
    env_compose_text = (mirror / "environment" / "docker-compose.yaml").read_text(
        encoding="utf-8"
    )
    assert "PASS_KEY: null" in env_compose_text
    assert 'KEEP_REF: "${SIDE_TOKEN}"' in env_compose_text
    assert "<redacted>" in env_compose_text

    secretfile_text = (mirror / "tests" / "verifier" / "Secretfile").read_text(
        encoding="utf-8"
    )
    assert "COPY .env" not in secretfile_text
    assert 'ENV CUSTOM_DF_SECRET="<redacted>"' in secretfile_text
    assert 'ONBUILD ENV ONB_SECRET="<redacted>"' in secretfile_text

    subctx_text = (mirror / "tests" / "subctx" / "Dockerfile").read_text(
        encoding="utf-8"
    )
    assert 'ENV SUBCTX_SECRET="<redacted>"' in subctx_text

    sidecar_df_text = (mirror / "tests" / "sidecar" / "judge" / "Dockerfile").read_text(
        encoding="utf-8"
    )
    assert "COPY .env" not in sidecar_df_text
    assert 'ENV SIDECAR_SECRET="<redacted>"' in sidecar_df_text
    assert "nvfp4-sidecar-4444" not in sidecar_df_text

    tests_yaml_text = (mirror / "tests" / "docker-compose.yaml").read_text(
        encoding="utf-8"
    )
    assert "COPY .envrc" not in tests_yaml_text
    assert "<redacted>" in tests_yaml_text

    tests_json_text = (mirror / "tests" / "docker-compose.yml").read_text(
        encoding="utf-8"
    )
    assert "<redacted>" in tests_json_text

    for secret in (
        "nvfp4-double-secret-1234",
        "nvfp4-single-secret-5678",
        "nvfp4-dashed-secret-9012",
        "nvfp4-dotted-secret-3456",
        "987654",
        "nvfp4-bare-secret-7890",
        "nvfp4-custom-df-9999",
        "nvfp4-onbuild-6666",
        "nvfp4-subctx-5555",
        "nvfp4-inline-df-8888",
        "nvfp4-json-inline-7777",
        "nvfp4-map-arg-secret-1111",
        "nvfp4-list-arg-secret-2222",
    ):
        for rel in (
            "environment/docker-compose.yaml",
            "tests/verifier/Secretfile",
            "tests/subctx/Dockerfile",
            "tests/docker-compose.yaml",
            "tests/docker-compose.yml",
        ):
            assert secret not in (mirror / rel).read_text(encoding="utf-8")

    orig_instruction = (prod_dir / "instruction.md").read_text(encoding="utf-8")
    for idx, leaked_secret in enumerate(
        (
            "nvfp4-double-secret-1234",
            "nvfp4-custom-df-9999",
            "nvfp4-inline-df-8888",
        )
    ):
        _ = (prod_dir / "instruction.md").write_text(
            f"{orig_instruction}\nleak {leaked_secret}\n", encoding="utf-8"
        )
        leak_dst = tmp_path / f"qa_leak_fail_{idx}"
        copy_task_tree_safe(prod_dir, leak_dst)
        with pytest.raises(ValueError, match="QA snapshot leaks setup secret"):
            _ = mirror_task_without_secrets(leak_dst)
    _ = (prod_dir / "instruction.md").write_text(orig_instruction, encoding="utf-8")

    _ = (prod_dir / "environment" / "docker-compose.yaml").write_text(
        f'{{"services": {{"sidecar": {{"image": "{pinned_image}", "environment": {{"S": "nvfp4-dup-secret-3333"}}, "environment": {{"S": "${{SAFE}}"}}}}}}}}\n',
        encoding="utf-8",
    )
    dup_dst = tmp_path / "qa_dup_json_fail"
    copy_task_tree_safe(prod_dir, dup_dst)
    with pytest.raises(ValueError, match="duplicate JSON key"):
        _ = mirror_task_without_secrets(dup_dst)

    _ = (prod_dir / "environment" / "docker-compose.yaml").write_text(
        f"""x-env: &anchor
  SECRET: "nvfp4-anchor-secret"
services:
  sidecar:
    image: "{pinned_image}"
    environment: *anchor
""",
        encoding="utf-8",
    )
    anchor_dst = tmp_path / "qa_anchor_fail"
    copy_task_tree_safe(prod_dir, anchor_dst)
    with pytest.raises(ValueError, match="unsupported YAML"):
        _ = mirror_task_without_secrets(anchor_dst)


def test_qa_redacts_dotenv_variants_verifier_env_preserves_0600_and_scans_linearly(
    tmp_path: Path,
) -> None:
    parsed = parse_dotenv(
        """export KEY_ONE = 'single-quoted-secret' # comment
KEY_TWO = bare-secret-val # trailing comment
KEY_THREE="double-quoted-secret"
"""
    )
    assert parsed == {
        "KEY_ONE": "single-quoted-secret",
        "KEY_TWO": "bare-secret-val",
        "KEY_THREE": "double-quoted-secret",
    }

    project = init_project("sdpa", into=tmp_path)
    built = build_tasks(
        str(project / "sdpa" / "task.py"),
        into=project / "tasks",
        lint=False,
    )
    prod_dir = built.written[0]

    upper_env = prod_dir / "environment" / "ria" / ".ENV"
    _ = upper_env.write_text(
        "TOKEN='first-secret-value'\nTOKEN='second-secret-value'\n",
        encoding="utf-8",
    )
    os.chmod(upper_env, 0o600)
    env_dir = prod_dir / "environment" / "ria" / ".env.d"
    env_dir.mkdir()
    _ = (env_dir / "secret.txt").write_text("dir-secret", encoding="utf-8")

    toml_path = prod_dir / "task.toml"
    _ = toml_path.write_text(
        toml_path.read_text(encoding="utf-8")
        + """
[verifier.env]
LITERAL_JUDGE_KEY = "super-secret-judge-literal"
KEEP_REF = "${JUDGE_TOKEN}"

[verifier.environment.env]
VE_SECRET = "verifier-env-literal-2222"

[[environment.mcp_servers]]
name = "srv"
[environment.mcp_servers.headers]
Authorization = "Bearer mcp-literal-3333"
""",
        encoding="utf-8",
    )
    _ = (prod_dir / "environment" / "docker-compose.yaml").write_text(
        f"""services:
  sidecar:
    image: "{pinned_image}"
    environment: # inline comment
    - LIST_SEC=compose-list-5555
    - KEEP_PASS
  flow_svc:
    image: "{pinned_image}"
    environment: {{ FLOW_SEC: "compose-flow-6666" }}
""",
        encoding="utf-8",
    )
    _ = (prod_dir / "environment" / "compose.yaml").write_text(
        f"""services:
  alt:
    image: "{pinned_image}"
    "environment":
      ALT_SEC: "compose-alt-7777"
  inline_q: {{ "image": "{pinned_image}", "environment": {{ "Q_SEC": "compose-quoted-7778" }} }}
""",
        encoding="utf-8",
    )
    _ = (prod_dir / "tests" / "docker-compose.yml").write_text(
        '{"services":{"v":{"environment":{"JSON_SEC":"compose-json-8888"}}}}\n',
        encoding="utf-8",
    )
    _ = (prod_dir / "tests" / "Dockerfile").write_text(
        f"""FROM {pinned_image}
ENV PATH="/opt/venv/bin:${{PATH}}"
ENV VERIFIER_DF_KEY=verifier-df-literal-0000
ENV VERIFIER_DF_SPACE verifier-df-space-0001
ENV MULTI_LINE=\\
  verifier-df-cont-8884
""",
        encoding="utf-8",
    )
    step_tests = prod_dir / "steps" / "s1" / "tests"
    step_tests.mkdir(parents=True)
    _ = (step_tests / "Dockerfile").write_text(
        f"FROM {pinned_image}\nENV STEP_SECRET=step-df-literal-9999\n",
        encoding="utf-8",
    )

    staged = tmp_path / "staged-qa"
    copy_task_tree_safe(prod_dir, staged)
    mirror = mirror_task_without_secrets(staged)
    assert not (mirror / "environment" / "ria" / ".ENV").exists()
    assert not (mirror / "environment" / "ria" / ".env.d").exists()
    assert (os.stat(staged / "environment" / "ria" / ".ENV").st_mode & 0o777) == 0o600

    mirror_toml = tomllib.loads((mirror / "task.toml").read_text(encoding="utf-8"))
    verifier_env = cast(dict[str, object], mirror_toml["verifier"]["env"])
    assert verifier_env["LITERAL_JUDGE_KEY"] == "<redacted>"
    assert verifier_env["KEEP_REF"] == "${JUDGE_TOKEN}"
    for leaked in (
        "super-secret-judge-literal",
        "verifier-env-literal-2222",
        "mcp-literal-3333",
        "compose-list-5555",
        "compose-flow-6666",
        "compose-alt-7777",
        "compose-quoted-7778",
        "compose-json-8888",
        "verifier-df-literal-0000",
        "verifier-df-space-0001",
        "verifier-df-cont-8884",
        "step-df-literal-9999",
    ):
        for rel_file in (
            "task.toml",
            "environment/docker-compose.yaml",
            "environment/compose.yaml",
            "tests/docker-compose.yml",
            "tests/Dockerfile",
            "steps/s1/tests/Dockerfile",
        ):
            assert leaked not in (mirror / rel_file).read_text(encoding="utf-8")

    victim_parent = tmp_path / "victim_parent"
    (victim_parent / "staged").mkdir(parents=True)
    precious = victim_parent / "staged" / "precious.txt"
    _ = precious.write_text("keep-me", encoding="utf-8")
    link_parent = tmp_path / "link_parent"
    os.symlink(victim_parent, link_parent)
    with pytest.raises(ValueError, match="symlink"):
        _ = stage_qa_task(prod_dir, link_parent / "staged")
    assert precious.read_text(encoding="utf-8") == "keep-me"

    victim_dir = tmp_path / "victim_dir"
    victim_dir.mkdir()
    pre_dst = tmp_path / "pre_dst"
    pre_dst.mkdir()
    os.symlink(victim_dir, pre_dst / "environment")
    with pytest.raises(ValueError, match="symlink refused"):
        copy_task_tree_safe(prod_dir, pre_dst)
    assert list(victim_dir.iterdir()) == []

    _ = (prod_dir / "environment" / "ria" / "src" / "sdpa" / "leak.py").write_text(
        'val = "first-secret-value"\n', encoding="utf-8"
    )
    leak_stage = tmp_path / "staged-qa-leak"
    copy_task_tree_safe(prod_dir, leak_stage)
    with pytest.raises(ValueError, match="QA snapshot leaks setup secret 'TOKEN'"):
        _ = mirror_task_without_secrets(leak_stage)

    perf_src = tmp_path / "perf_src"
    perf_snap = tmp_path / "perf_snap"
    (perf_src / "environment" / "ria").mkdir(parents=True)
    perf_snap.mkdir()
    _ = (perf_src / "environment" / "ria" / ".env").write_text(
        "\n".join(f"K{idx}=secret_needle_{idx:05d}" for idx in range(2000)) + "\n",
        encoding="utf-8",
    )
    _ = (perf_snap / "blob.bin").write_bytes(b"a" * (1024 * 1024))
    start = time.monotonic()
    verify_no_setup_secrets_leaked(perf_src, perf_snap)
    max_perf_scan_sec = 5.0
    assert (time.monotonic() - start) < max_perf_scan_sec

    bloated_src = tmp_path / "bloated_src"
    bloated_src.mkdir()
    chunk_line = "K=" + ("x" * 100) + "\n"
    chunk_text = chunk_line * 2000
    for idx in range(6):
        _ = (bloated_src / f".env.{idx}").write_text(chunk_text, encoding="utf-8")
    with pytest.raises(ValueError, match="total byte cap|max_bytes"):
        verify_no_setup_secrets_leaked(bloated_src, perf_snap)

    wide_needles = [(f"K{idx}", f"u{idx:06d}_" + ("a" * 30)) for idx in range(7000)]
    with pytest.raises(ValueError, match="automaton node cap|secret scan exceeds cap"):
        verify_no_setup_secrets_leaked(
            tmp_path / "empty_src" if (tmp_path / "empty_src").exists() else perf_snap,
            perf_snap,
            extra_secrets=wide_needles,
        )


def test_qa_redacts_config_json_overrides_toml_numbers_and_encoded_needles(
    tmp_path: Path,
) -> None:
    project = init_project("sdpa", into=tmp_path)
    built = build_tasks(
        str(project / "sdpa" / "task.py"),
        into=project / "tasks",
        overrides=[
            "verifier.env="
            + json.dumps(
                {
                    "PLAIN_KEY": "plain-ascii-secret-2020",
                    "ESC_KEY": 'dummy"secret\\1234',
                    "MULTI_KEY": "dummy-line1\ndummy-line2-2020",
                    "UNI_KEY": "dummy_caf\u00e9_2020",
                }
            ),
            "verifier.container.env=" + json.dumps({"DUMMY_CENV": "dummy\tcenv-2020"}),
            "verifier.sidecars="
            + json.dumps(
                {
                    "judge": {
                        "image": {"base": pinned_image},
                        "env": {"DB_PASS": 'db"pass\\2020'},
                    }
                }
            ),
        ],
        lint=False,
    )
    prod_dir = built.written[0]
    toml_path = prod_dir / "task.toml"
    _ = toml_path.write_text(
        toml_path.read_text(encoding="utf-8")
        + """
[metadata.env]
PIN = 987654
RATE = 1234.56
""",
        encoding="utf-8",
    )

    qa_dir = stage_qa_task(prod_dir, tmp_path / "qa_ok")
    mirror = qa_dir / "environment" / "task"
    for cfg_path in (
        mirror / "environment" / "ria" / f"{prod_dir.name}.json",
        mirror / "tests" / "ria" / f"{prod_dir.name}.json",
    ):
        cfg_text = cfg_path.read_text(encoding="utf-8")
        for leaked in (
            "plain-ascii-secret-2020",
            'dummy\\"secret\\\\1234',
            "dummy-line2-2020",
            "dummy_caf",
            "cenv-2020",
            "pass",
        ):
            assert leaked not in cfg_text, (cfg_path, leaked)
    mirror_toml = (mirror / "task.toml").read_text(encoding="utf-8")
    assert "987654" not in mirror_toml
    assert "1234.56" not in mirror_toml

    instr_path = prod_dir / "instruction.md"
    orig_instr = instr_path.read_text(encoding="utf-8")
    uni_secret = "dummy_caf\u00e9_2020"
    raw_bytes = uni_secret.encode("utf-8")
    encoded_variants = [
        json.dumps("dummy-line1\ndummy-line2-2020", ensure_ascii=True)[1:-1],
        json.dumps(uni_secret, ensure_ascii=True)[1:-1],
        base64.b64encode(raw_bytes).decode("ascii"),
        base64.urlsafe_b64encode(raw_bytes).decode("ascii").rstrip("="),
        raw_bytes.hex(),
        raw_bytes.hex().upper(),
        urllib.parse.quote(uni_secret, safe=""),
    ]
    for encoded in encoded_variants:
        _ = instr_path.write_text(f"{orig_instr}\n{encoded}\n", encoding="utf-8")
        with pytest.raises(ValueError, match="QA snapshot leaks setup secret"):
            _ = stage_qa_task(prod_dir, tmp_path / "qa_encoded_leak")
