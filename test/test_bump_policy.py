import http.client
import io
import os
import urllib.request
from pathlib import Path
from typing import Self, cast

import pytest

from ria.parse.agent_lock import (
    antigravity_binary_sha256,
    antigravity_sha256,
    antigravity_version,
    claude_code_sha256,
    claude_code_version,
    codex_binary_sha256,
    codex_sha256,
    codex_version,
)
from tool import bump_agents, bump_file, bump_http, bump_lock, bump_url


def test_bump_agents_security_redirects_rollback_ast_tofu_and_exit_codes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(ValueError, match="expected https URL"):
        _ = bump_url.validate_https_url("http://downloads.claude.ai/latest")
    with pytest.raises(ValueError, match="not in allowed fetch origins"):
        _ = bump_url.validate_https_url("https://evil.example/latest")
    with pytest.raises(ValueError, match="not in allowed fetch origins"):
        _ = bump_url.validate_https_url(
            "https://github.com/attacker/repo/releases/download/v1/bin"
        )
    with pytest.raises(ValueError, match="not in allowed fetch origins"):
        _ = bump_url.validate_https_url("https://storage.googleapis.com/any/bucket")

    handler = bump_url.strict_redirect_handler()
    req = urllib.request.Request(
        "https://api.github.com/repos/openai/codex/releases/latest",
        headers={"Authorization": "Bearer ghp_SENTINEL", "User-Agent": "ria"},
    )
    msg = http.client.HTTPMessage()
    with pytest.raises(ValueError, match="expected https URL"):
        _ = handler.redirect_request(
            req,
            io.BytesIO(b""),
            302,
            "Found",
            msg,
            "http://github.com/downgrade",
        )
    with pytest.raises(ValueError, match="not in allowed fetch origins"):
        _ = handler.redirect_request(
            req,
            io.BytesIO(b""),
            302,
            "Found",
            msg,
            "https://attacker.example/steal",
        )
    redirected = handler.redirect_request(
        req,
        io.BytesIO(b""),
        302,
        "Found",
        msg,
        "https://objects.githubusercontent.com/asset.tar.gz",
    )
    assert redirected is not None
    assert all(k.lower() != "authorization" for k in redirected.headers)
    assert all(k.lower() != "authorization" for k in redirected.unredirected_hdrs)

    agent_py = Path(__file__).resolve().parents[1] / "ria" / "parse" / "agent_lock.py"
    original = agent_py.read_text(encoding="utf-8")
    copy_agent = tmp_path / "agent.py"
    _ = copy_agent.write_text(original, encoding="utf-8")

    agy_bin_digests = {
        target: antigravity_binary_sha256[pair]
        for pair, (target, _) in antigravity_sha256.items()
    }
    claude_digests = {plat: sha for _, (plat, sha) in claude_code_sha256.items()}
    downgrade_releases = (
        bump_file.agent_release(version="0.0.1", digests=claude_digests),
        bump_file.agent_release(
            version=codex_version,
            digests=dict(codex_sha256),
            binary_digests=dict(codex_binary_sha256),
        ),
        bump_file.agent_release(
            version=antigravity_version,
            digests={target: sha for _, (target, sha) in antigravity_sha256.items()},
            binary_digests=dict(agy_bin_digests),
        ),
    )

    def fake_downgrade(
        *, allow_tofu: bool = False
    ) -> tuple[
        bump_file.agent_release,
        bump_file.agent_release,
        bump_file.agent_release,
    ]:
        _ = allow_tofu
        return downgrade_releases

    monkeypatch.setattr(
        bump_agents,
        "fetch_latest_releases",
        fake_downgrade,
    )
    assert bump_agents.main(["--check", "--agent-file", str(copy_agent)]) == 2
    assert "refusing downgrade" in capsys.readouterr().err
    assert (
        bump_agents.main(
            ["--check", "--allow-downgrade", "--agent-file", str(copy_agent)]
        )
        == 1
    )

    with_extra_between = original.replace(
        "codex_version =",
        "extra_var = 1\ncodex_version =",
        1,
    )
    with pytest.raises(ValueError, match="contiguous"):
        _ = bump_lock.update_agent_lock_source(
            with_extra_between,
            claude=downgrade_releases[0],
            codex=downgrade_releases[1],
            agy=downgrade_releases[2],
        )

    def fake_fetch_text(
        url: str,
        *,
        total_timeout_sec: float = 60.0,
        allowed_prefixes: tuple[str, ...] = (),
        allow_redirect_hosts: bool = False,
        bearer_prefix: str | None = None,
    ) -> str:
        _ = (
            total_timeout_sec,
            allowed_prefixes,
            allow_redirect_hosts,
            bearer_prefix,
        )
        if url.endswith("/latest"):
            return "2.2.0"
        raise ValueError("corrupt manifest")

    monkeypatch.setattr(
        bump_agents,
        "fetch_text",
        fake_fetch_text,
    )
    with pytest.raises(ValueError, match="--allow-tofu"):
        _ = bump_agents.fetch_claude_release(allow_tofu=False)

    def fake_fetch_sha(
        url: str,
        *,
        max_bytes: int = 1,
        total_timeout_sec: float = 1.0,
        allowed_prefixes: tuple[str, ...] = (),
        allow_redirect_hosts: bool = False,
    ) -> str:
        _ = (
            url,
            max_bytes,
            total_timeout_sec,
            allowed_prefixes,
            allow_redirect_hosts,
        )
        return "a" * 64

    with monkeypatch.context() as mp:
        mp.setattr(
            bump_agents,
            "fetch_sha256",
            fake_fetch_sha,
        )
        _ = capsys.readouterr()
        tofu_rel = bump_agents.fetch_claude_release(allow_tofu=True)
        assert tofu_rel.version == "2.2.0"
        assert "WARNING: --allow-tofu" in capsys.readouterr().err

    def fake_open_too_big(
        req_arg: urllib.request.Request, *, timeout: float = 30.0
    ) -> http.client.HTTPResponse:
        _ = (req_arg, timeout)

        class fake_resp:
            def __init__(self) -> None:
                self.status: int = 200
                self.headers: dict[str, str] = {"Content-Length": str(1024)}

            def __enter__(self) -> Self:
                return self

            def __exit__(self, *args: object) -> None:
                _ = args

            def read(self, n: int = -1) -> bytes:
                _ = n
                return b""

        return cast(http.client.HTTPResponse, cast(object, fake_resp()))

    class fake_opener:
        def open(
            self,
            req_arg: urllib.request.Request,
            *,
            timeout: float = 30.0,
        ) -> http.client.HTTPResponse:
            return fake_open_too_big(req_arg, timeout=timeout)

    def fake_build_opener(
        *,
        deadline: float | None = None,
        total_timeout_sec: float = 60.0,
        allowed_prefixes: tuple[str, ...] = (),
        allow_redirect_hosts: bool = True,
        bearer_prefix: str | None = None,
    ) -> urllib.request.OpenerDirector:
        _ = (
            deadline,
            total_timeout_sec,
            allowed_prefixes,
            allow_redirect_hosts,
            bearer_prefix,
        )
        return cast(urllib.request.OpenerDirector, cast(object, fake_opener()))

    monkeypatch.setattr(
        bump_http,
        "build_strict_opener",
        fake_build_opener,
    )
    with pytest.raises(ValueError, match="exceeding cap"):
        _ = bump_http.fetch_sha256(
            "https://downloads.claude.ai/claude-code-releases/2.2.0/linux-x64/claude",
            max_bytes=512,
        )

    repin_releases = (
        bump_file.agent_release(
            version=claude_code_version,
            digests={plat: "9" * 64 for plat in claude_digests},
        ),
        bump_file.agent_release(
            version=codex_version,
            digests=dict(codex_sha256),
            binary_digests=dict(codex_binary_sha256),
        ),
        bump_file.agent_release(
            version=antigravity_version,
            digests={target: sha for _, (target, sha) in antigravity_sha256.items()},
            binary_digests=dict(agy_bin_digests),
        ),
    )

    def fake_repin(
        *, allow_tofu: bool = False
    ) -> tuple[
        bump_file.agent_release,
        bump_file.agent_release,
        bump_file.agent_release,
    ]:
        _ = allow_tofu
        return repin_releases

    with monkeypatch.context() as mp:
        mp.setattr(
            bump_agents,
            "fetch_latest_releases",
            fake_repin,
        )
        assert bump_agents.main(["--check", "--agent-file", str(copy_agent)]) == 2
        assert "refusing digest re-pin" in capsys.readouterr().err
        assert (
            bump_agents.main(
                ["--check", "--allow-repin", "--agent-file", str(copy_agent)]
            )
            == 1
        )

    def fake_gh_no_digest(
        url: str,
        *,
        allowed_prefixes: tuple[str, ...] = (),
        allow_redirect_hosts: bool = False,
        bearer_prefix: str | None = None,
    ) -> dict[str, object]:
        _ = (url, allowed_prefixes, allow_redirect_hosts, bearer_prefix)
        return {
            "tag_name": "rust-v0.180.0",
            "assets": [
                {
                    "name": "codex-x86_64-unknown-linux-musl.tar.gz",
                    "browser_download_url": "https://github.com/openai/codex/releases/download/rust-v0.180.0/codex-x86_64-unknown-linux-musl.tar.gz",
                },
                {
                    "name": "codex-aarch64-unknown-linux-musl.tar.gz",
                    "browser_download_url": "https://github.com/openai/codex/releases/download/rust-v0.180.0/codex-aarch64-unknown-linux-musl.tar.gz",
                },
            ],
        }

    with monkeypatch.context() as mp:
        mp.setattr(
            bump_agents,
            "fetch_json_object",
            fake_gh_no_digest,
        )
        with pytest.raises(ValueError, match="--allow-tofu"):
            _ = bump_agents.fetch_github_agent_release(
                bump_url.codex_release_url,
                expected_assets=dict(bump_lock.codex_targets),
                tag_prefix="rust-v",
                label="codex",
                allow_tofu=False,
            )

    with_formfeed = "\x0c\n" + original
    updated_ff = bump_lock.update_agent_lock_source(
        with_formfeed,
        claude=repin_releases[0],
        codex=repin_releases[1],
        agy=repin_releases[2],
    )
    assert updated_ff.startswith("\x0c\n")

    with_comment = original.replace(
        "codex_version =",
        "# inline comment\ncodex_version =",
        1,
    )
    with pytest.raises(ValueError, match="comments"):
        _ = bump_lock.update_agent_lock_source(
            with_comment,
            claude=repin_releases[0],
            codex=repin_releases[1],
            agy=repin_releases[2],
        )

    assert bump_lock.version_sort_key("1.0.0-rc.10") > bump_lock.version_sort_key(
        "1.0.0-rc.9"
    )

    real_target = tmp_path / "real_agent.py"
    _ = real_target.write_text(original, encoding="utf-8")
    real_target.chmod(0o640)
    sym_target = tmp_path / "sym_agent.py"
    os.symlink(real_target, sym_target)
    with pytest.raises(ValueError, match="symlink refused"):
        bump_file.atomic_write_text(sym_target, original + "\n")
    assert real_target.read_text(encoding="utf-8") == original

    bad_syntax = tmp_path / "broken_agent.py"
    _ = bad_syntax.write_text("def broken(:\n", encoding="utf-8")
    assert bump_agents.main(["--check", "--agent-file", str(bad_syntax)]) == 2
