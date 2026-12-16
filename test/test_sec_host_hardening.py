import hashlib
import io
import os
import subprocess
from collections.abc import Mapping
from pathlib import Path

import pytest

from ria import init_project
from ria.build.emit import run_harbor_lint
from ria.build.render_docker import ensure_dockerfile_text_pinned
from ria.build.render_sidecar import render_compose
from ria.core.exec_bin import (
    build_minimal_tool_env,
    sanitize_path_env,
    validate_trusted_executable_path,
)
from ria.model.container import (
    image,
    sidecar,
)
from ria.parse.dockerfile_check import dockerfile_unpinned_refs_text
from ria.policy.bundle import render_agent_setup_command
from ria.policy.invariants import validate_task_hard_invariants
from ria.ria import ria
from ria.run.config import (
    agent_preset,
    load_config,
    load_dotenv_map,
)
from ria.run.harbor_cmd import (
    append_agent_attestation_to_dockerfile,
    require_harbor_cli,
    select_harbor_host_env,
)
from test.sec_helpers import (
    fake_which,
    pinned_digest,
    pinned_image,
    write_minimal_task,
)
from tool import bump_agents, bump_http, bump_lock


def test_daybreak_sec003_trusted_harbor_bin_and_scrubbed_lint_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert sanitize_path_env(":.:rel/bin:/usr/bin::/bin") == "/usr/bin:/bin"

    writable_dir = tmp_path / "writable_bin"
    writable_dir.mkdir()
    os.chmod(writable_dir, 0o777)
    bad_harbor = writable_dir / "harbor"
    _ = bad_harbor.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    os.chmod(bad_harbor, 0o755)
    with pytest.raises(ValueError, match="untrusted"):
        _ = validate_trusted_executable_path(str(bad_harbor), context="harbor CLI")

    good_dir = tmp_path / "trusted_bin"
    good_dir.mkdir()
    os.chmod(good_dir, 0o755)
    ww_bin = good_dir / "harbor"
    _ = ww_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    os.chmod(ww_bin, 0o777)
    with pytest.raises(ValueError, match="untrusted"):
        _ = validate_trusted_executable_path(str(ww_bin), context="harbor CLI")

    os.chmod(ww_bin, 0o755)
    resolved = validate_trusted_executable_path(str(ww_bin), context="harbor CLI")
    assert Path(resolved).is_absolute()
    assert Path(resolved).name == "harbor"

    trusted_dir_link = tmp_path / "usr_merge_bin"
    os.symlink(good_dir, trusted_dir_link)
    assert (
        validate_trusted_executable_path(
            str(trusted_dir_link / "harbor"), context="harbor CLI"
        )
        == resolved
    )

    rel_bin_dir = tmp_path / "rel_link_dir"
    rel_bin_dir.mkdir()
    os.chmod(rel_bin_dir, 0o755)
    rel_harbor = rel_bin_dir / "harbor"
    os.symlink("../trusted_bin/harbor", rel_harbor)
    assert (
        validate_trusted_executable_path(str(rel_harbor), context="harbor CLI")
        == resolved
    )

    with pytest.raises(ValueError, match="must name a file"):
        _ = validate_trusted_executable_path(f"{ww_bin}/", context="harbor CLI")

    bad_dir_link = tmp_path / "bad_merge_bin"
    os.symlink(writable_dir, bad_dir_link)
    with pytest.raises(ValueError, match="untrusted"):
        _ = validate_trusted_executable_path(
            str(bad_dir_link / "harbor"), context="harbor CLI"
        )

    monkeypatch.setenv("PATH", f".:{good_dir}:/usr/bin")
    assert require_harbor_cli() == resolved

    host_env = select_harbor_host_env(
        "docker",
        {"PATH": ".:/usr/bin:/bin", "HOME": "/tmp"},
    )
    assert host_env["PATH"] == "/usr/bin:/bin"

    min_env = build_minimal_tool_env(
        {
            "PATH": ".:/usr/bin",
            "HOME": "/home/me",
            "DOCKER_HOST": "unix:///var/run/docker.sock",
            "MODAL_TOKEN_SECRET": "modal-secret",
            "OPENAI_API_KEY": "sk-secret",
        }
    )
    assert min_env == {"HOME": "/home/me", "PATH": "/usr/bin"}

    project = init_project("sdpa", into=tmp_path)
    task_dir = write_minimal_task(project, "nvfp4")
    seen_cmd: list[str] = []
    seen_env: dict[str, str] = {}

    def fake_lint_run(
        cmd: list[str],
        *,
        cwd: str,
        env: Mapping[str, str] | None = None,
        stdin: object = None,
        capture_output: bool,
        text: bool,
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        _ = (cwd, capture_output, text, check)
        assert stdin == subprocess.DEVNULL
        seen_cmd.extend(cmd)
        if env is not None:
            seen_env.update(env)
        return subprocess.CompletedProcess(
            cmd,
            0,
            "",
            "",
        )

    monkeypatch.setenv("MODAL_TOKEN_SECRET", "top-secret-modal")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-top-secret")
    monkeypatch.setenv("DOCKER_HOST", "tcp://127.0.0.1:2375")
    monkeypatch.setattr("ria.build.emit.shutil.which", fake_which)
    monkeypatch.setattr("ria.build.emit.subprocess.run", fake_lint_run)
    run_harbor_lint([task_dir])
    assert Path(seen_cmd[0]).is_absolute()
    assert seen_cmd[1] == "lint"
    assert "MODAL_TOKEN_SECRET" not in seen_env
    assert "OPENAI_API_KEY" not in seen_env
    assert "DOCKER_HOST" not in seen_env


def test_daybreak_sec002_private_dotenv_and_secret_ria_toml(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    os.chmod(proj, 0o755)

    dotenv = proj / ".env"
    _ = dotenv.write_text("OPENAI_API_KEY=sk-test-12345\n", encoding="utf-8")
    os.chmod(dotenv, 0o644)
    with pytest.raises(ValueError, match="chmod 600"):
        _ = load_dotenv_map(dotenv)
    os.chmod(dotenv, 0o600)
    assert load_dotenv_map(dotenv) == {"OPENAI_API_KEY": "sk-test-12345"}

    cfg_path = proj / "ria.toml"
    _ = cfg_path.write_text(
        '[env]\nOPENAI_API_KEY = "${OPENAI_API_KEY}"\n',
        encoding="utf-8",
    )
    os.chmod(cfg_path, 0o644)
    assert load_config(proj).env == {"OPENAI_API_KEY": "${OPENAI_API_KEY}"}

    _ = cfg_path.write_text(
        '[env]\nOPENAI_API_KEY = "sk-live-secret-value"\n',
        encoding="utf-8",
    )
    os.chmod(cfg_path, 0o644)
    with pytest.raises(ValueError, match="chmod 600"):
        _ = load_config(proj)
    os.chmod(cfg_path, 0o600)
    assert load_config(proj).env == {"OPENAI_API_KEY": "sk-live-secret-value"}


def test_daybreak_62cbc2d0_sidecar_host_env_requires_dangerous_flag(
    capsys: pytest.CaptureFixture[str],
) -> None:
    literal_sc = sidecar(
        image=image.from_base(pinned_image),
        env={"MODE": "prod", "PRICE": "$$10"},
        ports=[8000],
    )
    literal_yaml = render_compose({"judge": literal_sc})
    assert 'MODE: "prod"' in literal_yaml
    assert capsys.readouterr().err == ""

    interp_sc = sidecar(
        image=image.from_base(pinned_image),
        env={"HF_TOKEN": "${HF_TOKEN}"},
        ports=[8000],
    )
    with pytest.raises(ValueError, match="dangerously-allow-sidecar-host-env"):
        _ = render_compose({"judge": interp_sc})

    allowed_yaml = render_compose(
        {"judge": interp_sc},
        dangerously_allow_sidecar_host_env=True,
    )
    assert 'HF_TOKEN: "${HF_TOKEN}"' in allowed_yaml
    warn_err = capsys.readouterr().err
    assert "WARNING: --dangerously-allow-sidecar-host-env" in warn_err
    assert "HF_TOKEN=${HF_TOKEN}" in warn_err

    with pytest.raises(SystemExit) as exc:
        ria(["build", "x.py", "--no-dangerously-allow-sidecar-host-env"])
    assert exc.value.code != 0


def test_daybreak_62cbc2d0_custom_buildkit_syntax_frontend_rejected(
    tmp_path: Path,
) -> None:
    pinned_frontend = f"evil.invalid/custom-frontend@sha256:{pinned_digest}"
    samples = (
        f"# syntax={pinned_frontend}\nFROM {pinned_image}\n",
        f"// syntax={pinned_frontend}\nFROM {pinned_image}\n",
        f'{{"syntax": "{pinned_frontend}"}}\n',
    )
    for df_text in samples:
        assert dockerfile_unpinned_refs_text(df_text), df_text
        with pytest.raises(ValueError, match="forbidden Dockerfile syntax directive"):
            ensure_dockerfile_text_pinned(
                df_text,
                label="Dockerfile",
                dangerously_allow_unpinned_containers=True,
            )

    task_dir = tmp_path / "task_custom_syntax"
    env_dir = task_dir / "environment"
    env_dir.mkdir(parents=True)
    _ = (env_dir / "Dockerfile").write_text(
        f"# syntax={pinned_frontend}\nFROM {pinned_image}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="forbidden Dockerfile syntax directive"):
        validate_task_hard_invariants(
            {"agent": {"workdir": "/home/agent"}},
            stage_dirs=[("environment", env_dir)],
            dangerously_allow_unpinned_containers=True,
        )

    task_toml: dict[str, object] = {
        "agent": {"user": "agent"},
        "metadata": {
            "task_id": "t1",
            "ria": {
                "agents": ["codex"],
            },
        },
        "environment": {
            "healthcheck": {
                "command": render_agent_setup_command(
                    ria_bin="/opt/ria/bin/ria",
                    task_spec="tasks.t1:task",
                    task_id="t1",
                ),
            }
        },
    }
    with pytest.raises(ValueError, match="custom BuildKit syntax directives"):
        append_agent_attestation_to_dockerfile(
            task_dir,
            task_toml=task_toml,
            preset=agent_preset(agent="codex"),
        )


def test_daybreak_62cbc2d0_bump_agents_checksum_must_be_api_authenticated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    codex_targets = dict(bump_lock.codex_targets)
    x64_name = codex_targets["x86_64"]
    arm_name = codex_targets["aarch64"]
    tag = "rust-v0.180.0"
    base_url = f"https://github.com/openai/codex/releases/download/{tag}"
    checksum_body = f"{'a' * 64}  {x64_name}\n{'b' * 64}  {arm_name}\n"
    checksum_sha = hashlib.sha256(checksum_body.encode("utf-8")).hexdigest()

    unauth_payload: dict[str, object] = {
        "tag_name": tag,
        "assets": [
            {
                "name": "checksums.txt",
                "browser_download_url": f"{base_url}/checksums.txt",
            },
            {
                "name": x64_name,
                "browser_download_url": f"{base_url}/{x64_name}",
            },
            {
                "name": arm_name,
                "browser_download_url": f"{base_url}/{arm_name}",
            },
        ],
    }

    def fail_if_cdn_called(*args: object, **kwargs: object) -> str:
        _ = (args, kwargs)
        raise AssertionError("unauthenticated CDN checksum fetch must not run")

    def return_unauth_payload(
        *args: object,
        **kwargs: object,
    ) -> dict[str, object]:
        _ = (args, kwargs)
        return unauth_payload

    monkeypatch.setattr(
        bump_agents,
        "fetch_json_object",
        return_unauth_payload,
    )
    monkeypatch.setattr(
        bump_agents,
        "fetch_text",
        fail_if_cdn_called,
    )
    with pytest.raises(
        ValueError, match="no upstream digest or authenticated checksum"
    ):
        _ = bump_agents.fetch_github_agent_release(
            "https://api.github.com/repos/openai/codex/releases/latest",
            expected_assets=dict(bump_lock.codex_targets),
            tag_prefix="rust-v",
            label="codex",
            allow_tofu=False,
        )

    auth_payload: dict[str, object] = {
        "tag_name": tag,
        "assets": [
            {
                "name": "checksums.txt",
                "browser_download_url": f"{base_url}/checksums.txt",
                "digest": f"sha256:{checksum_sha}",
            },
            {
                "name": x64_name,
                "browser_download_url": f"{base_url}/{x64_name}",
            },
            {
                "name": arm_name,
                "browser_download_url": f"{base_url}/{arm_name}",
            },
        ],
    }
    seen_expected: list[str | None] = []

    def fake_auth_fetch_text(
        url: str,
        *,
        allowed_prefixes: tuple[str, ...],
        allow_redirect_hosts: bool,
        bearer_prefix: str | None,
        expected_sha256: str | None = None,
    ) -> str:
        _ = (url, allowed_prefixes, allow_redirect_hosts, bearer_prefix)
        seen_expected.append(expected_sha256)
        assert expected_sha256 == checksum_sha
        return checksum_body

    def return_auth_payload(
        *args: object,
        **kwargs: object,
    ) -> dict[str, object]:
        _ = (args, kwargs)
        return auth_payload

    monkeypatch.setattr(
        bump_agents,
        "fetch_json_object",
        return_auth_payload,
    )
    monkeypatch.setattr(
        bump_agents,
        "fetch_text",
        fake_auth_fetch_text,
    )
    rel = bump_agents.fetch_github_agent_release(
        "https://api.github.com/repos/openai/codex/releases/latest",
        expected_assets=dict(bump_lock.codex_targets),
        tag_prefix="rust-v",
        label="codex",
        allow_tofu=False,
    )
    assert seen_expected == [checksum_sha]
    assert rel.digests == {"x86_64": "a" * 64, "aarch64": "b" * 64}

    class fake_resp(io.BytesIO):
        def __init__(self, body: bytes) -> None:
            super().__init__(body)
            self.status: int = 200
            self.headers: dict[str, str] = {}

    class fake_opener:
        def __init__(self, body: bytes) -> None:
            self.body: bytes = body

        def open(
            self,
            *args: object,
            **kwargs: object,
        ) -> fake_resp:
            _ = (args, kwargs)
            return fake_resp(self.body)

    def make_forged_opener(**kwargs: object) -> fake_opener:
        _ = kwargs
        return fake_opener(b"forged-checksum-body")

    def make_valid_opener(**kwargs: object) -> fake_opener:
        _ = kwargs
        return fake_opener(checksum_body.encode("utf-8"))

    monkeypatch.setattr(
        bump_http,
        "build_strict_opener",
        make_forged_opener,
    )
    with pytest.raises(ValueError, match="digest mismatch"):
        _ = bump_http.fetch_text(
            f"{base_url}/checksums.txt",
            allowed_prefixes=(f"{base_url}/",),
            allow_redirect_hosts=True,
            expected_sha256=checksum_sha,
        )
    monkeypatch.setattr(
        bump_http,
        "build_strict_opener",
        make_valid_opener,
    )
    assert (
        bump_http.fetch_text(
            f"{base_url}/checksums.txt",
            allowed_prefixes=(f"{base_url}/",),
            allow_redirect_hosts=True,
            expected_sha256=checksum_sha,
        )
        == checksum_body
    )
