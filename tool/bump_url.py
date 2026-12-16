import http.client
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import IO, ClassVar, cast, override

request_timeout_sec = 30.0


max_text_total_sec = 60.0


max_binary_total_sec = 300.0


max_json_bytes = 2 * 1024 * 1024


max_binary_bytes = 512 * 1024 * 1024


user_agent = "ria-bump-agents"


ascii_space = 32


ascii_del = 127


claude_url_prefixes: tuple[str, ...] = (
    "https://downloads.claude.ai/claude-code-releases/",
)


codex_api_prefixes: tuple[str, ...] = (
    "https://api.github.com/repos/openai/codex/releases/",
)


codex_download_prefixes: tuple[str, ...] = (
    "https://github.com/openai/codex/releases/download/",
)


agy_api_prefixes: tuple[str, ...] = (
    "https://api.github.com/repos/google-antigravity/antigravity-cli/releases/",
)


agy_download_prefixes: tuple[str, ...] = (
    "https://github.com/google-antigravity/antigravity-cli/releases/download/",
)


allowed_initial_url_prefixes: tuple[str, ...] = (
    *claude_url_prefixes,
    *codex_api_prefixes,
    *agy_api_prefixes,
    *codex_download_prefixes,
    *agy_download_prefixes,
)


github_repo_slugs: dict[str, str] = {
    "codex": "openai/codex",
    "antigravity-cli": "google-antigravity/antigravity-cli",
}


allowed_redirect_hosts = frozenset(
    {
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com",
    }
)


github_api_host = "api.github.com"


max_redirect_hops = 3


claude_latest_url = "https://downloads.claude.ai/claude-code-releases/latest"


claude_manifest_template = (
    "https://downloads.claude.ai/claude-code-releases/{version}/manifest.json"
)


claude_binary_template = (
    "https://downloads.claude.ai/claude-code-releases/{version}/{plat}/claude"
)


codex_release_url = "https://api.github.com/repos/openai/codex/releases/latest"


agy_release_url = (
    "https://api.github.com/repos/google-antigravity/antigravity-cli/releases/latest"
)


class strict_redirect_handler(urllib.request.HTTPRedirectHandler):
    max_redirections: ClassVar[int] = max_redirect_hops
    max_repeats: ClassVar[int] = 1

    def __init__(
        self,
        *,
        deadline: float | None = None,
        total_timeout_sec: float = max_text_total_sec,
        allowed_prefixes: tuple[str, ...] = allowed_initial_url_prefixes,
        allow_redirect_hosts: bool = True,
        bearer_prefix: str | None = None,
    ) -> None:
        super().__init__()
        self.deadline: float | None = deadline
        self.total_timeout_sec: float = total_timeout_sec
        self.allowed_prefixes: tuple[str, ...] = allowed_prefixes
        self.allow_redirect_hosts: bool = allow_redirect_hosts
        self.bearer_prefix: str | None = bearer_prefix
        self.redirect_count: int = 0

    @override
    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: http.client.HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        allowed_prefixes = self.allowed_prefixes
        allow_redirect_hosts = self.allow_redirect_hosts
        safe_url = validate_https_url(
            resolved,
            allowed_prefixes=allowed_prefixes,
            allow_redirect_hosts=allow_redirect_hosts,
        )
        next_req = super().redirect_request(
            req,
            fp,
            code,
            msg,
            headers,
            safe_url,
        )
        if next_req is None:
            return None
        if should_strip_bearer_auth(safe_url, self.bearer_prefix):
            for header_map in (next_req.headers, next_req.unredirected_hdrs):
                for key in list(header_map):
                    lower_key = key.lower()
                    if lower_key == "authorization":
                        _ = header_map.pop(key, None)
        return next_req

    @override
    def http_error_302(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: http.client.HTTPMessage,
    ) -> object:
        try:
            fp.close()
        except OSError:
            pass
        newurl = headers.get("location") or headers.get("uri")
        if not newurl:
            raise urllib.error.HTTPError(
                req.full_url,
                code,
                msg,
                headers,
                None,
            )
        self.redirect_count += 1
        count = self.redirect_count
        limit = self.max_redirections
        if count > limit:
            raise ValueError(f"too many redirects ({count} > {limit})")
        hop_timeout = request_timeout_sec
        deadline = self.deadline
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"redirect from {req.full_url} exceeded total deadline ({self.total_timeout_sec}s)"
                )
            hop_timeout = min(request_timeout_sec, remaining)
        next_req = self.redirect_request(
            req,
            fp,
            code,
            msg,
            headers,
            newurl,
        )
        if next_req is None:
            raise urllib.error.HTTPError(
                req.full_url,
                code,
                msg,
                headers,
                None,
            )
        return cast(object, self.parent.open(next_req, timeout=hop_timeout))

    @override
    def http_error_301(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: http.client.HTTPMessage,
    ) -> object:
        return self.http_error_302(
            req,
            fp,
            code,
            msg,
            headers,
        )

    @override
    def http_error_303(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: http.client.HTTPMessage,
    ) -> object:
        return self.http_error_302(
            req,
            fp,
            code,
            msg,
            headers,
        )

    @override
    def http_error_307(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: http.client.HTTPMessage,
    ) -> object:
        return self.http_error_302(
            req,
            fp,
            code,
            msg,
            headers,
        )

    @override
    def http_error_308(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: http.client.HTTPMessage,
    ) -> object:
        return self.http_error_302(
            req,
            fp,
            code,
            msg,
            headers,
        )


def should_attach_bearer_auth(safe_url: str, bearer_prefix: str | None) -> bool:
    return bearer_prefix is not None and safe_url.startswith(bearer_prefix)


def has_unsafe_path_segment(segments: list[str]) -> bool:
    return any(seg in {"", ".", ".."} for seg in segments)


def has_control_or_backslash(text: str) -> bool:
    return "\\" in text or any(
        ord(ch) < ascii_space or ord(ch) == ascii_del for ch in text
    )


def has_encoded_path_escape(lower_raw: str) -> bool:
    return any(tok in lower_raw for tok in ("%2e", "%2f", "%5c", "%00"))


def has_valid_url_path_prefix(raw_path: str) -> bool:
    return raw_path.startswith("/") and "//" not in raw_path


def validate_clean_url_path(raw_path: str, *, url: str) -> None:
    if not has_valid_url_path_prefix(raw_path):
        raise ValueError(f"invalid URL path in {url!r}")
    lower_raw = raw_path.lower()
    if has_encoded_path_escape(lower_raw):
        raise ValueError(f"encoded traversal or separator forbidden in URL: {url!r}")
    decoded = urllib.parse.unquote(raw_path)
    if has_control_or_backslash(decoded):
        raise ValueError(f"invalid decoded path in URL: {url!r}")
    for path_str in (raw_path, decoded):
        segments = path_str.lstrip("/").split("/")
        if has_unsafe_path_segment(segments):
            raise ValueError(f"unsafe path segment in URL: {url!r}")


def is_allowed_https_port(port: int | None) -> bool:
    return port in {None, 443}


def has_embedded_credentials(parsed: urllib.parse.SplitResult) -> bool:
    return parsed.username is not None or parsed.password is not None


def is_https_url_with_netloc(parsed: urllib.parse.SplitResult) -> bool:
    return parsed.scheme.lower() == "https" and bool(parsed.netloc)


def has_dirty_url_chars(url: str) -> bool:
    return (
        not url
        or "\\" in url
        or any(
            ch.isspace() or ord(ch) < ascii_space or ord(ch) == ascii_del for ch in url
        )
    )


def build_strict_opener(
    *,
    deadline: float | None = None,
    total_timeout_sec: float = max_text_total_sec,
    allowed_prefixes: tuple[str, ...] = allowed_initial_url_prefixes,
    allow_redirect_hosts: bool = True,
    bearer_prefix: str | None = None,
) -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(
        strict_redirect_handler(
            deadline=deadline,
            total_timeout_sec=total_timeout_sec,
            allowed_prefixes=allowed_prefixes,
            allow_redirect_hosts=allow_redirect_hosts,
            bearer_prefix=bearer_prefix,
        )
    )


def build_request(
    url: str,
    *,
    allowed_prefixes: tuple[str, ...] = allowed_initial_url_prefixes,
    bearer_prefix: str | None = None,
) -> urllib.request.Request:
    safe_url = validate_https_url(
        url,
        allowed_prefixes=allowed_prefixes,
        allow_redirect_hosts=False,
    )
    headers = {"User-Agent": user_agent}
    if should_attach_bearer_auth(safe_url, bearer_prefix):
        headers["Accept"] = "application/vnd.github+json"
        token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
        if token:
            headers["Authorization"] = f"Bearer {token}"
    return urllib.request.Request(safe_url, headers=headers)


def validate_https_url(
    url: str,
    *,
    allowed_prefixes: tuple[str, ...] = allowed_initial_url_prefixes,
    allow_redirect_hosts: bool = False,
) -> str:
    if has_dirty_url_chars(url):
        raise ValueError(f"expected clean https URL, got {url!r}")
    parsed = urllib.parse.urlsplit(url)
    if not is_https_url_with_netloc(parsed):
        raise ValueError(f"expected https URL, got {url!r}")
    if has_embedded_credentials(parsed):
        raise ValueError("URL cannot include embedded credentials")
    if not is_allowed_https_port(parsed.port):
        raise ValueError(f"unexpected non-443 port in URL: {url!r}")
    if parsed.fragment:
        raise ValueError(f"URL fragment forbidden: {url!r}")
    validate_clean_url_path(parsed.path, url=url)
    host = (parsed.hostname or "").lower()
    if any(url.startswith(prefix) for prefix in allowed_prefixes):
        if parsed.query:
            raise ValueError(f"unexpected query string in URL: {url!r}")
        return url
    if allow_redirect_hosts and host in allowed_redirect_hosts:
        return url
    raise ValueError(f"URL {url!r} is not in allowed fetch origins")


def should_strip_bearer_auth(safe_url: str, bearer_prefix: str | None) -> bool:
    return bearer_prefix is None or not safe_url.startswith(bearer_prefix)
