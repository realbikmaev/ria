import http.client
import io
import os
import urllib.request
from pathlib import Path
from typing import Self, cast, override

import pytest

from tool import bump_agents, bump_file, bump_http, bump_lock, bump_url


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
            _ = bump_url.validate_https_url(bad_url)

    assert (
        bump_url.validate_https_url(
            "https://objects.githubusercontent.com/asset.tar.gz?sig=abc",
            allowed_prefixes=bump_url.codex_download_prefixes,
            allow_redirect_hosts=True,
        )
        == "https://objects.githubusercontent.com/asset.tar.gz?sig=abc"
    )
    with pytest.raises(ValueError, match="not in allowed fetch origins"):
        _ = bump_url.validate_https_url(
            "https://api.github.com/repos/openai/codex/releases/latest",
            allowed_prefixes=bump_url.codex_download_prefixes,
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
            expected_assets=dict(bump_lock.codex_targets),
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
            expected_assets=dict(bump_lock.codex_targets),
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

    redir_handler = bump_url.strict_redirect_handler(
        deadline=time.monotonic() + 2.5,
        total_timeout_sec=2.5,
        allowed_prefixes=bump_url.codex_download_prefixes,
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

    expired_handler = bump_url.strict_redirect_handler(
        deadline=time.monotonic() - 1.0,
        total_timeout_sec=1.0,
        allowed_prefixes=bump_url.codex_download_prefixes,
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
            bump_http,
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
            _ = bump_http.fetch_text(sample_url)

    patch_resp(make_fake_resp(body=b"", cl_values=("0",)))
    with pytest.raises(ValueError, match="empty response body"):
        _ = bump_http.fetch_sha256(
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
        _ = bump_file.open_pinned_agent_file(lock_file)
    hardlink_file.unlink()

    pinned = bump_file.open_pinned_agent_file(lock_file)
    try:
        lock_file.unlink()
        _ = lock_file.write_text("replaced\n", encoding="utf-8")
        with pytest.raises(ValueError, match="changed concurrently"):
            bump_file.atomic_write_text(
                lock_file,
                "v = 2\n",
                pinned=pinned,
            )
    finally:
        bump_file.close_pinned_agent_file(pinned)

    pinned_inplace = bump_file.open_pinned_agent_file(lock_file)
    try:
        _ = lock_file.write_text("mutated in place\n", encoding="utf-8")
        with pytest.raises(ValueError, match="changed concurrently"):
            bump_file.atomic_write_text(
                lock_file,
                "v = 2\n",
                pinned=pinned_inplace,
            )
    finally:
        bump_file.close_pinned_agent_file(pinned_inplace)

    pinned_ok = bump_file.open_pinned_agent_file(lock_file)
    try:
        bump_file.atomic_write_text(
            lock_file,
            "v = 3\n",
            pinned=pinned_ok,
        )
    finally:
        bump_file.close_pinned_agent_file(pinned_ok)
    assert lock_file.read_text(encoding="utf-8") == "v = 3\n"
