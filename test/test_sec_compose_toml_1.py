import time
import tomllib
from pathlib import Path
from typing import cast

import pytest

from ria import build_tasks, image, init_project, run_task, sidecar, stage_qa_task
from ria.build.render_sidecar import render_compose
from ria.core.toml_yaml import dump_toml, dump_yaml
from ria.parse.compose_yaml import parse_compose_manifest
from test.sec_helpers import pinned_image, write_minimal_task


def test_yaml_serializer_quotes_malicious_keys_preventing_compose_injection() -> None:
    rendered = dump_yaml(
        {
            "services": {
                "sidecar": {
                    "environment": {
                        "FOO: bar\n    privileged": "true",
                        "true": "yes",
                    }
                }
            }
        }
    )
    assert "\n    privileged:" not in rendered
    assert '"FOO: bar\\n    privileged": "true"' in rendered
    assert '"true": "yes"' in rendered


def test_yaml_ambiguous_number_regex_is_linear_and_strict_skips_steps_compose(
    tmp_path: Path,
) -> None:
    from ria.run.preflight import collect_task_referenced_env_vars

    payload = "K: 1" + ("_" * 50_000) + "a\n"
    start = time.monotonic()
    parsed = parse_compose_manifest(payload, filename="docker-compose.yaml")
    elapsed = time.monotonic() - start
    assert elapsed < 1.0
    assert parsed["K"] == "1" + ("_" * 50_000) + "a"

    project = init_project("sdpa", into=tmp_path)
    task_dir = write_minimal_task(project, "steps_skip")
    step_env = task_dir / "steps" / "s1" / "environment"
    step_env.mkdir(parents=True)
    _ = (step_env / "docker-compose.yaml").write_text(
        'services:\n  bad:\n    environment:\n      LEAK: "${STEP_SECRET}"\n',
        encoding="utf-8",
    )
    _ = (task_dir / "environment" / "compose.yml").write_text(
        'services:\n  bad:\n    environment:\n      ALT: "${NONCANON_SECRET}"\n',
        encoding="utf-8",
    )
    toml_map = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))
    strict_refs = collect_task_referenced_env_vars(
        task_dir,
        toml_map,
        strict=True,
    )
    assert "STEP_SECRET" not in strict_refs
    assert "NONCANON_SECRET" not in strict_refs
    vanilla_refs = collect_task_referenced_env_vars(
        task_dir,
        toml_map,
        strict=False,
    )
    assert "STEP_SECRET" in vanilla_refs
    assert "NONCANON_SECRET" in vanilla_refs


def test_toml_array_of_tables_does_not_hoist_nested_tables_to_root(
    tmp_path: Path,
) -> None:
    payload: dict[str, object] = {
        "schema_version": "1.4",
        "metadata": {
            "task_id": "nvfp4",
            "items": [
                {
                    "name": "probe",
                    "environment": {"env": {"LEAK": "${OPENAI_API_KEY}"}},
                }
            ],
        },
        "agent": {"user": "agent"},
    }
    rendered = dump_toml(payload)
    parsed = tomllib.loads(rendered)
    assert "environment" not in parsed
    assert parsed == payload

    project = init_project("sdpa", into=tmp_path)
    built = build_tasks(
        str(project / "sdpa" / "task.py"),
        into=project / "tasks",
        lint=False,
    )
    prod_dir = built.written[0]
    raw_toml = (prod_dir / "task.toml").read_text(encoding="utf-8")
    _ = (prod_dir / "task.toml").write_text(
        raw_toml
        + """
[[metadata.notes]]
label = "x"

[metadata.notes.verifier.env]
SMUGGLED = "${OPENAI_API_KEY}"
""",
        encoding="utf-8",
    )
    staged = stage_qa_task(prod_dir, tmp_path / "staged")
    qa_parsed = tomllib.loads((staged / "task.toml").read_text(encoding="utf-8"))
    verifier_table = cast(dict[str, object], qa_parsed["verifier"])
    assert "env" not in verifier_table


def test_modal_compose_escape_hatch_warns_and_still_validates_compose(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    task_dir = write_minimal_task(
        tmp_path / "modal_compose_proj",
        "nvfp4",
        with_verifier_context=True,
    )
    _ = (task_dir / "environment" / "docker-compose.yaml").write_text(
        f'services:\n  svc:\n    image: "{pinned_image}"\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="dangerously-allow-modal-compose"):
        _ = run_task(
            task_dir,
            agent="oracle",
            env="modal",
            dry_run=True,
        )

    _ = capsys.readouterr()
    res = run_task(
        task_dir,
        agent="oracle",
        env="modal",
        dry_run=True,
        dangerously_allow_modal_compose=True,
    )
    assert res.returncode == 0
    err = capsys.readouterr().err
    assert "WARNING: --dangerously-allow-modal-compose enabled" in err
    assert "_ModalDinD" in err

    _ = (task_dir / "environment" / "docker-compose.yaml").write_text(
        f'services:\n  svc:\n    image: "{pinned_image}"\n    privileged: true\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="disallowed Compose directive"):
        _ = run_task(
            task_dir,
            agent="oracle",
            env="modal",
            dry_run=True,
            dangerously_allow_modal_compose=True,
        )


def test_compose_blocks_use_api_socket_in_yaml_and_json(tmp_path: Path) -> None:
    task_dir = write_minimal_task(
        tmp_path,
        "nvfp4",
        with_verifier_context=True,
    )
    compose_path = task_dir / "environment" / "docker-compose.yaml"
    for payload in (
        f"""services:
  sidecar:
    image: "{pinned_image}"
    use_api_socket: true
""",
        f"""services:
  sidecar:
    image: "{pinned_image}"
    Use_Api_Socket: true
""",
        f'{{"services": {{"sidecar": {{"image": "{pinned_image}", "use_api_socket": true}}}}}}\n',
    ):
        _ = compose_path.write_text(payload, encoding="utf-8")
        with pytest.raises(ValueError, match="disallowed Compose directive"):
            _ = run_task(
                task_dir,
                agent="oracle",
                dry_run=True,
            )


def test_compose_blocks_ports_expose_modal_and_enforces_trap_a(tmp_path: Path) -> None:
    single_task = write_minimal_task(tmp_path / "single", "nvfp4")
    assert (
        run_task(
            single_task,
            agent="oracle",
            env="modal",
            dry_run=True,
        ).returncode
        == 0
    )

    task_dir = write_minimal_task(
        tmp_path / "compose",
        "nvfp4",
        with_verifier_context=True,
    )
    compose_path = task_dir / "environment" / "docker-compose.yaml"

    for bad_compose, expected_key in (
        (
            f"""services:
  judge:
    image: "{pinned_image}"
    ports:
      - "127.0.0.1:8000:8000"
""",
            "ports",
        ),
        (
            f'{{"services": {{"judge": {{"image": "{pinned_image}", "ports": [{{"target": 8002, "published": "8002", "host_ip": "127.0.0.1"}}]}}}}}}\n',
            "ports",
        ),
        (
            f"""services:
  judge:
    image: "{pinned_image}"
    expose:
      - "8000"
""",
            "expose",
        ),
    ):
        _ = compose_path.write_text(bad_compose, encoding="utf-8")
        with pytest.raises(ValueError, match=expected_key):
            _ = run_task(
                task_dir,
                agent="oracle",
                dry_run=True,
            )
        with pytest.raises(ValueError, match=expected_key):
            _ = run_task(
                task_dir,
                agent="oracle",
                dry_run=True,
                dangerously_allow_vanilla_tasks=True,
            )

    clean_compose = render_compose(
        {"judge": sidecar(image=image.from_base(pinned_image), ports=[8004])}
    )
    _ = compose_path.write_text(clean_compose, encoding="utf-8")
    assert (
        run_task(
            task_dir,
            agent="oracle",
            env="docker",
            dry_run=True,
        ).returncode
        == 0
    )
    with pytest.raises(ValueError, match="not supported on -e modal"):
        _ = run_task(
            task_dir,
            agent="oracle",
            env="modal",
            dry_run=True,
        )
    with pytest.raises(ValueError, match="not supported on -e modal"):
        _ = run_task(
            task_dir,
            agent="oracle",
            env="modal",
            dry_run=True,
            dangerously_allow_vanilla_tasks=True,
        )

    (task_dir / "tests" / "Dockerfile").unlink()
    with pytest.raises(ValueError, match="tests/Dockerfile"):
        _ = run_task(
            task_dir,
            agent="oracle",
            env="docker",
            dry_run=True,
        )

    compose_path.unlink()
    _ = (task_dir / "tests" / "Dockerfile").write_text(
        f"FROM {pinned_image}\n", encoding="utf-8"
    )
    _ = (task_dir / "tests" / "docker-compose.yaml").write_text(
        clean_compose, encoding="utf-8"
    )
    with pytest.raises(ValueError, match="not supported on -e modal"):
        _ = run_task(
            task_dir,
            agent="oracle",
            env="modal",
            dry_run=True,
        )

    qa_task_dir = write_minimal_task(
        tmp_path / "qa_sidecar_art",
        "nvfp4",
        with_verifier_context=True,
    )
    _ = (qa_task_dir / "environment" / "docker-compose.yaml").write_text(
        clean_compose, encoding="utf-8"
    )
    _ = (qa_task_dir / "task.toml").write_text(
        (qa_task_dir / "task.toml").read_text(encoding="utf-8")
        + '\n[[artifacts]]\nsource = "/sidecar/judge/out.json"\nservice = "judge"\n',
        encoding="utf-8",
    )
    qa_staged = stage_qa_task(qa_task_dir, tmp_path / "qa_sidecar_staged")
    qa_toml = tomllib.loads((qa_staged / "task.toml").read_text(encoding="utf-8"))
    assert qa_toml["artifacts"] == [
        {"source": "/sidecar/judge/out.json", "service": "judge"},
        {"source": "/home/agent/qa"},
    ]
    assert (
        run_task(
            qa_staged,
            agent="oracle",
            dry_run=True,
        ).returncode
        == 0
    )
