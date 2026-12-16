import http.client
import io
import os
import stat
import urllib.request
from pathlib import Path
from typing import Self, cast, override

import pytest

from ria.agent import (
    antigravity_binary_sha256,
    antigravity_sha256,
    antigravity_version,
    claude_code_sha256,
    claude_code_version,
    codex_binary_sha256,
    codex_sha256,
    codex_version,
)
from tools import bump_agents


def make_tar_gz_bytes(entries: list[tuple[str, bytes]]) -> bytes:
    import tarfile

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as archive:
        for name, payload in entries:
            info = tarfile.TarInfo(name=name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    return buf.getvalue()


def test_fetch_verified_tarball_streams_and_rejects_tar_bombs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import gzip
    import hashlib
    import tarfile

    asset_url = (
        "https://github.com/openai/codex/releases/download/rust-v0.180.0/codex.tar.gz"
    )

    def forbid_getmembers(self: tarfile.TarFile) -> list[tarfile.TarInfo]:
        _ = self
        raise AssertionError("getmembers() must not be called on untrusted tarballs")

    monkeypatch.setattr(
        tarfile.TarFile,
        "getmembers",
        forbid_getmembers,
    )

    def serve_bytes(payload: bytes) -> None:
        def fake_open(
            req: urllib.request.Request, *, timeout: float = 30.0
        ) -> http.client.HTTPResponse:
            _ = (req, timeout)

            class fake_resp:
                def __init__(self) -> None:
                    self.status: int = 200
                    self.headers: dict[str, str] = {"Content-Length": str(len(payload))}
                    self.offset: int = 0

                def __enter__(self) -> Self:
                    return self

                def __exit__(self, *args: object) -> None:
                    _ = args

                def read(self, size: int = -1) -> bytes:
                    if size < 0:
                        out = payload[self.offset :]
                        self.offset = len(payload)
                        return out
                    out = payload[self.offset : self.offset + size]
                    self.offset += len(out)
                    return out

            return cast(http.client.HTTPResponse, cast(object, fake_resp()))

        def fake_build_opener(**kwargs: object) -> urllib.request.OpenerDirector:
            _ = kwargs
            return cast(
                urllib.request.OpenerDirector,
                cast(
                    object,
                    type(
                        "op",
                        (),
                        {"open": staticmethod(fake_open)},
                    )(),
                ),
            )

        monkeypatch.setattr(
            bump_agents,
            "build_strict_opener",
            fake_build_opener,
        )

    valid_bin = b"#!/bin/sh\necho ok\n"
    valid_tar = make_tar_gz_bytes([("codex", valid_bin)])
    serve_bytes(valid_tar)
    got_sha = bump_agents.fetch_verified_tarball_member_sha256(
        asset_url,
        expected_tarball_sha256=hashlib.sha256(valid_tar).hexdigest(),
        member_name="codex",
        label="codex x86_64",
    )
    assert got_sha == hashlib.sha256(valid_bin).hexdigest()

    bomb_entries = [("codex", valid_bin)] + [(f"junk-{idx}", b"") for idx in range(500)]
    bomb_tar = make_tar_gz_bytes(bomb_entries)
    serve_bytes(bomb_tar)
    with pytest.raises(ValueError, match="must contain exactly 1 member"):
        _ = bump_agents.fetch_verified_tarball_member_sha256(
            asset_url,
            expected_tarball_sha256=hashlib.sha256(bomb_tar).hexdigest(),
            member_name="codex",
            label="codex x86_64",
        )

    padded_raw = io.BytesIO()
    with tarfile.open(fileobj=padded_raw, mode="w:") as raw_archive:
        info = tarfile.TarInfo(name="codex")
        info.size = len(valid_bin)
        raw_archive.addfile(info, io.BytesIO(valid_bin))
    padded_gz = gzip.compress(padded_raw.getvalue() + (b"\x00" * 16_384))
    serve_bytes(padded_gz)
    monkeypatch.setattr(
        bump_agents,
        "max_tar_metadata_bytes",
        2048,
    )
    with pytest.raises(ValueError, match="decompressed tarball exceeded cap"):
        _ = bump_agents.fetch_verified_tarball_member_sha256(
            asset_url,
            expected_tarball_sha256=hashlib.sha256(padded_gz).hexdigest(),
            member_name="codex",
            label="codex x86_64",
            max_bytes=1024,
        )


def test_bump_agents_security_redirects_rollback_ast_tofu_and_exit_codes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(ValueError, match="expected https URL"):
        _ = bump_agents.validate_https_url("http://downloads.claude.ai/latest")
    with pytest.raises(ValueError, match="not in allowed fetch origins"):
        _ = bump_agents.validate_https_url("https://evil.example/latest")
    with pytest.raises(ValueError, match="not in allowed fetch origins"):
        _ = bump_agents.validate_https_url(
            "https://github.com/attacker/repo/releases/download/v1/bin"
        )
    with pytest.raises(ValueError, match="not in allowed fetch origins"):
        _ = bump_agents.validate_https_url("https://storage.googleapis.com/any/bucket")

    handler = bump_agents.strict_redirect_handler()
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

    agent_py = Path(__file__).resolve().parents[1] / "ria" / "agent.py"
    original = agent_py.read_text(encoding="utf-8")
    copy_agent = tmp_path / "agent.py"
    _ = copy_agent.write_text(original, encoding="utf-8")

    agy_bin_digests = {
        target: antigravity_binary_sha256[pair]
        for pair, (target, _) in antigravity_sha256.items()
    }
    claude_digests = {plat: sha for _, (plat, sha) in claude_code_sha256.items()}
    downgrade_releases = (
        bump_agents.agent_release(version="0.0.1", digests=claude_digests),
        bump_agents.agent_release(
            version=codex_version,
            digests=dict(codex_sha256),
            binary_digests=dict(codex_binary_sha256),
        ),
        bump_agents.agent_release(
            version=antigravity_version,
            digests={target: sha for _, (target, sha) in antigravity_sha256.items()},
            binary_digests=dict(agy_bin_digests),
        ),
    )

    def fake_downgrade(
        *, allow_tofu: bool = False
    ) -> tuple[
        bump_agents.agent_release,
        bump_agents.agent_release,
        bump_agents.agent_release,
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
        _ = bump_agents.update_agent_lock_source(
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
        bump_agents,
        "build_strict_opener",
        fake_build_opener,
    )
    with pytest.raises(ValueError, match="exceeding cap"):
        _ = bump_agents.fetch_sha256(
            "https://downloads.claude.ai/claude-code-releases/2.2.0/linux-x64/claude",
            max_bytes=512,
        )

    repin_releases = (
        bump_agents.agent_release(
            version=claude_code_version,
            digests={plat: "9" * 64 for plat in claude_digests},
        ),
        bump_agents.agent_release(
            version=codex_version,
            digests=dict(codex_sha256),
            binary_digests=dict(codex_binary_sha256),
        ),
        bump_agents.agent_release(
            version=antigravity_version,
            digests={target: sha for _, (target, sha) in antigravity_sha256.items()},
            binary_digests=dict(agy_bin_digests),
        ),
    )

    def fake_repin(
        *, allow_tofu: bool = False
    ) -> tuple[
        bump_agents.agent_release,
        bump_agents.agent_release,
        bump_agents.agent_release,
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
                bump_agents.codex_release_url,
                expected_assets=dict(bump_agents.codex_targets),
                tag_prefix="rust-v",
                label="codex",
                allow_tofu=False,
            )

    with_formfeed = "\x0c\n" + original
    updated_ff = bump_agents.update_agent_lock_source(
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
        _ = bump_agents.update_agent_lock_source(
            with_comment,
            claude=repin_releases[0],
            codex=repin_releases[1],
            agy=repin_releases[2],
        )

    assert bump_agents.version_sort_key("1.0.0-rc.10") > bump_agents.version_sort_key(
        "1.0.0-rc.9"
    )

    real_target = tmp_path / "real_agent.py"
    _ = real_target.write_text(original, encoding="utf-8")
    real_target.chmod(0o640)
    sym_target = tmp_path / "sym_agent.py"
    os.symlink(real_target, sym_target)
    with pytest.raises(ValueError, match="symlink refused"):
        bump_agents.atomic_write_text(sym_target, original + "\n")
    assert real_target.read_text(encoding="utf-8") == original

    bad_syntax = tmp_path / "broken_agent.py"
    _ = bad_syntax.write_text("def broken(:\n", encoding="utf-8")
    assert bump_agents.main(["--check", "--agent-file", str(bad_syntax)]) == 2


def test_bump_agents_parsers_rewriter_and_check_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    claude_digests = {plat: sha for _, (plat, sha) in claude_code_sha256.items()}
    manifest: dict[str, object] = {
        "platforms": {plat: {"checksum": sha} for plat, sha in claude_digests.items()}
    }
    assert bump_agents.parse_claude_manifest(manifest) == claude_digests

    with pytest.raises(ValueError, match="missing platform"):
        _ = bump_agents.parse_claude_manifest(
            {"platforms": {"linux-x64": {"checksum": "a" * 64}}}
        )

    checksums = bump_agents.parse_checksums_text(
        f"""
{"a" * 64}  agy_cli_linux_x64.tar.gz
{"b" * 64} *dist/agy_cli_linux_arm64.tar.gz
"""
    )
    assert checksums == {
        "agy_cli_linux_x64.tar.gz": "a" * 64,
        "agy_cli_linux_arm64.tar.gz": "b" * 64,
    }

    gh_payload: dict[str, object] = {
        "tag_name": "rust-v0.180.0",
        "assets": [
            {
                "name": "codex-x86_64-unknown-linux-musl.tar.gz",
                "browser_download_url": "https://github.com/openai/codex/releases/download/rust-v0.180.0/codex-x86_64-unknown-linux-musl.tar.gz",
                "digest": f"sha256:{'1' * 64}",
            },
            {
                "name": "codex-aarch64-unknown-linux-musl.tar.gz",
                "browser_download_url": "https://github.com/openai/codex/releases/download/rust-v0.180.0/codex-aarch64-unknown-linux-musl.tar.gz",
            },
        ],
    }
    ver, digests, urls, cs_url = bump_agents.parse_github_release(
        gh_payload,
        expected_assets=dict(bump_agents.codex_targets),
        tag_prefix="rust-v",
        label="codex",
    )
    assert ver == "0.180.0"
    assert digests == {"x86_64": "1" * 64}
    assert set(urls) == {"x86_64", "aarch64"}
    assert cs_url is None

    agent_py = Path(__file__).resolve().parents[1] / "ria" / "agent.py"
    original = agent_py.read_text(encoding="utf-8")
    agy_bin_digests = {
        target: antigravity_binary_sha256[pair]
        for pair, (target, _) in antigravity_sha256.items()
    }
    current_releases = (
        bump_agents.agent_release(version=claude_code_version, digests=claude_digests),
        bump_agents.agent_release(
            version=codex_version,
            digests=dict(codex_sha256),
            binary_digests=dict(codex_binary_sha256),
        ),
        bump_agents.agent_release(
            version=antigravity_version,
            digests={target: sha for _, (target, sha) in antigravity_sha256.items()},
            binary_digests=dict(agy_bin_digests),
        ),
    )
    round_tripped = bump_agents.update_agent_lock_source(
        original,
        claude=current_releases[0],
        codex=current_releases[1],
        agy=current_releases[2],
    )
    assert round_tripped == original

    bumped_releases = (
        bump_agents.agent_release(
            version="2.2.0",
            digests={plat: "c" * 64 for plat in claude_digests},
        ),
        bump_agents.agent_release(
            version="0.180.0",
            digests={"x86_64": "d" * 64, "aarch64": "e" * 64},
            binary_digests={"x86_64": "1" * 64, "aarch64": "2" * 64},
        ),
        bump_agents.agent_release(
            version="1.6.0",
            digests={target: "f" * 64 for _, (target, _) in antigravity_sha256.items()},
            binary_digests={
                target: "3" * 64 for _, (target, _) in antigravity_sha256.items()
            },
        ),
    )
    copy_agent = tmp_path / "agent.py"
    _ = copy_agent.write_text(original, encoding="utf-8")
    copy_agent.chmod(0o640)

    def fake_current(
        *, allow_tofu: bool = False
    ) -> tuple[
        bump_agents.agent_release,
        bump_agents.agent_release,
        bump_agents.agent_release,
    ]:
        _ = allow_tofu
        return current_releases

    def fake_bumped(
        *, allow_tofu: bool = False
    ) -> tuple[
        bump_agents.agent_release,
        bump_agents.agent_release,
        bump_agents.agent_release,
    ]:
        _ = allow_tofu
        return bumped_releases

    monkeypatch.setattr(
        bump_agents,
        "fetch_latest_releases",
        fake_current,
    )
    assert bump_agents.main(["--check", "--agent-file", str(copy_agent)]) == 0
    assert "up to date" in capsys.readouterr().out

    monkeypatch.setattr(
        bump_agents,
        "fetch_latest_releases",
        fake_bumped,
    )
    assert bump_agents.main(["--check", "--agent-file", str(copy_agent)]) == 1
    assert "updates available" in capsys.readouterr().out
    assert copy_agent.read_text(encoding="utf-8") == original

    assert bump_agents.main(["--agent-file", str(copy_agent)]) == 0
    assert "updated" in capsys.readouterr().out
    assert stat.S_IMODE(os.lstat(copy_agent).st_mode) == 0o640
    new_text = copy_agent.read_text(encoding="utf-8")
    assert 'claude_code_version = "2.2.0"' in new_text
    assert 'codex_version = "0.180.0"' in new_text
    assert 'antigravity_version = "1.6.0"' in new_text
    assert "c" * 64 in new_text
    assert "d" * 64 in new_text
    assert "f" * 64 in new_text

    with pytest.raises(ValueError, match="invalid claude-code version"):
        _ = bump_agents.validate_version("bad-ver", label="claude-code")
    with pytest.raises(ValueError, match="invalid codex sha256"):
        _ = bump_agents.validate_sha256("not-a-sha", label="codex")


def test_bump_agents_http_framing_redirects_urls_and_toctou_custody(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time

    for bad_url in (
        "https://api.github.com/repos/openai/codex/releases/../tags",
        "https://api.github.com/repos/openai/codex/releases/%2e%2e/tags",
        "https://api.github.com/repos/openai/codex/releases/a%2fb",
        "https://api.github.com/repos/openai/codex/releases/a\\b",
        "https://api.github.com/repos/openai/codex/releases/latest?x=1",
        "https://api.github.com/repos/openai/codex/releases/latest#frag",
        "https://downloads.claude.ai/claude-code-releases//latest",
    ):
        with pytest.raises(ValueError):
            _ = bump_agents.validate_https_url(bad_url)

    assert (
        bump_agents.validate_https_url(
            "https://objects.githubusercontent.com/asset.tar.gz?sig=abc",
            allowed_prefixes=bump_agents.codex_download_prefixes,
            allow_redirect_hosts=True,
        )
        == "https://objects.githubusercontent.com/asset.tar.gz?sig=abc"
    )
    with pytest.raises(ValueError, match="not in allowed fetch origins"):
        _ = bump_agents.validate_https_url(
            "https://api.github.com/repos/openai/codex/releases/latest",
            allowed_prefixes=bump_agents.codex_download_prefixes,
            allow_redirect_hosts=True,
        )

    bad_gh: dict[str, object] = {
        "tag_name": "rust-v0.180.0",
        "assets": [
            {
                "name": "checksums.txt",
                "browser_download_url": "https://api.github.com/repos/openai/codex/releases/latest",
            },
        ],
    }
    with pytest.raises(ValueError, match="not in allowed fetch origins"):
        _ = bump_agents.parse_github_release(
            bad_gh,
            expected_assets=dict(bump_agents.codex_targets),
            tag_prefix="rust-v",
            label="codex",
        )

    mismatch_gh: dict[str, object] = {
        "tag_name": "rust-v0.180.0",
        "assets": [
            {
                "name": "codex-x86_64-unknown-linux-musl.tar.gz",
                "browser_download_url": "https://github.com/openai/codex/releases/download/rust-v0.179.0/codex-x86_64-unknown-linux-musl.tar.gz",
            },
        ],
    }
    with pytest.raises(ValueError, match="download URL mismatch"):
        _ = bump_agents.parse_github_release(
            mismatch_gh,
            expected_assets=dict(bump_agents.codex_targets),
            tag_prefix="rust-v",
            label="codex",
        )

    read_called = False

    class tracking_fp(io.BytesIO):
        def __init__(self) -> None:
            super().__init__(b"huge-redirect-body")
            self.closed_flag: bool = False

        @override
        def read(self, size: int | None = -1) -> bytes:
            nonlocal read_called
            read_called = True
            return super().read(size)

        @override
        def close(self) -> None:
            self.closed_flag = True
            super().close()

    seen_timeouts: list[float] = []

    class fake_parent:
        def open(
            self,
            req: urllib.request.Request,
            *,
            timeout: float = 30.0,
        ) -> object:
            seen_timeouts.append(timeout)
            return req

    redir_handler = bump_agents.strict_redirect_handler(
        deadline=time.monotonic() + 2.5,
        total_timeout_sec=2.5,
        allowed_prefixes=bump_agents.codex_download_prefixes,
        allow_redirect_hosts=True,
        bearer_prefix=None,
    )
    redir_handler.add_parent(
        cast(urllib.request.OpenerDirector, cast(object, fake_parent()))
    )
    fp = tracking_fp()
    hdrs = http.client.HTTPMessage()
    hdrs["Location"] = "https://objects.githubusercontent.com/bin.tar.gz?sig=1"
    start_req = urllib.request.Request(
        "https://github.com/openai/codex/releases/download/rust-v0.180.0/codex.tar.gz",
        headers={"Authorization": "Bearer secret"},
    )
    next_req = cast(
        urllib.request.Request,
        redir_handler.http_error_302(
            start_req,
            fp,
            302,
            "Found",
            hdrs,
        ),
    )
    assert not read_called
    assert fp.closed_flag
    max_hop_timeout_sec = 2.5
    assert seen_timeouts and 0 < seen_timeouts[0] <= max_hop_timeout_sec
    assert all(k.lower() != "authorization" for k in next_req.headers)

    for _ in range(2):
        _ = redir_handler.http_error_302(
            start_req,
            tracking_fp(),
            302,
            "Found",
            hdrs,
        )
    with pytest.raises(ValueError, match="too many redirects"):
        _ = redir_handler.http_error_302(
            start_req,
            tracking_fp(),
            302,
            "Found",
            hdrs,
        )

    expired_handler = bump_agents.strict_redirect_handler(
        deadline=time.monotonic() - 1.0,
        total_timeout_sec=1.0,
        allowed_prefixes=bump_agents.codex_download_prefixes,
        allow_redirect_hosts=True,
    )
    expired_handler.add_parent(
        cast(urllib.request.OpenerDirector, cast(object, fake_parent()))
    )
    with pytest.raises(TimeoutError, match="deadline"):
        _ = expired_handler.http_error_302(
            start_req,
            tracking_fp(),
            302,
            "Found",
            hdrs,
        )

    def make_fake_resp(
        *,
        status: int = 200,
        body: bytes = b"hello",
        cl_values: tuple[str, ...] = (),
        length_attr: int | None = 0,
    ) -> http.client.HTTPResponse:
        msg = http.client.HTTPMessage()
        for val in cl_values:
            msg.add_header("Content-Length", val)

        class fake_http_resp:
            def __init__(self) -> None:
                self.status: int = status
                self.headers: http.client.HTTPMessage = msg
                self.length: int | None = length_attr
                self.buf: io.BytesIO = io.BytesIO(body)

            def __enter__(self) -> Self:
                return self

            def __exit__(self, *args: object) -> None:
                _ = args

            def read(self, n: int = -1) -> bytes:
                return self.buf.read(n)

        return cast(http.client.HTTPResponse, cast(object, fake_http_resp()))

    def patch_resp(resp_obj: http.client.HTTPResponse) -> None:
        class single_opener:
            def open(
                self,
                req: urllib.request.Request,
                *,
                timeout: float = 30.0,
            ) -> http.client.HTTPResponse:
                _ = (req, timeout)
                return resp_obj

        def fake_builder(**kwargs: object) -> urllib.request.OpenerDirector:
            _ = kwargs
            return cast(urllib.request.OpenerDirector, cast(object, single_opener()))

        monkeypatch.setattr(
            bump_agents,
            "build_strict_opener",
            fake_builder,
        )

    sample_url = "https://downloads.claude.ai/claude-code-releases/latest"
    for bad_resp, pattern in (
        (make_fake_resp(status=206, body=b"ok"), "HTTP status"),
        (make_fake_resp(cl_values=("abc",)), "malformed Content-Length"),
        (make_fake_resp(cl_values=("-5",)), "malformed Content-Length"),
        (make_fake_resp(cl_values=("5", "10")), "conflicting Content-Length"),
        (make_fake_resp(body=b"hi", cl_values=("10",)), "truncated response"),
        (make_fake_resp(body=b"hi", length_attr=4), "incomplete response"),
    ):
        patch_resp(bad_resp)
        with pytest.raises(ValueError, match=pattern):
            _ = bump_agents.fetch_text(sample_url)

    patch_resp(make_fake_resp(body=b"", cl_values=("0",)))
    with pytest.raises(ValueError, match="empty response body"):
        _ = bump_agents.fetch_sha256(
            "https://downloads.claude.ai/claude-code-releases/2.2.0/linux-x64/claude"
        )

    target_dir = tmp_path / "custody_dir"
    target_dir.mkdir(mode=0o700)
    lock_file = target_dir / "agent.py"
    _ = lock_file.write_text("v = 1\n", encoding="utf-8")
    lock_file.chmod(0o640)

    hardlink_file = target_dir / "hardlink.py"
    os.link(lock_file, hardlink_file)
    with pytest.raises(ValueError, match="trusted regular non-hardlinked"):
        _ = bump_agents.open_pinned_agent_file(lock_file)
    hardlink_file.unlink()

    pinned = bump_agents.open_pinned_agent_file(lock_file)
    try:
        lock_file.unlink()
        _ = lock_file.write_text("replaced\n", encoding="utf-8")
        with pytest.raises(ValueError, match="changed concurrently"):
            bump_agents.atomic_write_text(
                lock_file,
                "v = 2\n",
                pinned=pinned,
            )
    finally:
        bump_agents.close_pinned_agent_file(pinned)

    pinned_inplace = bump_agents.open_pinned_agent_file(lock_file)
    try:
        _ = lock_file.write_text("mutated in place\n", encoding="utf-8")
        with pytest.raises(ValueError, match="changed concurrently"):
            bump_agents.atomic_write_text(
                lock_file,
                "v = 2\n",
                pinned=pinned_inplace,
            )
    finally:
        bump_agents.close_pinned_agent_file(pinned_inplace)

    pinned_ok = bump_agents.open_pinned_agent_file(lock_file)
    try:
        bump_agents.atomic_write_text(
            lock_file,
            "v = 3\n",
            pinned=pinned_ok,
        )
    finally:
        bump_agents.close_pinned_agent_file(pinned_ok)
    assert lock_file.read_text(encoding="utf-8") == "v = 3\n"
