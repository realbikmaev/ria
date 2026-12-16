import hashlib
import http.client
import json
import time
from typing import cast

from tool.bump_file import is_ascii_digits, stream_chunk_bytes
from tool.bump_url import (
    allowed_initial_url_prefixes,
    build_request,
    build_strict_opener,
    max_binary_bytes,
    max_binary_total_sec,
    max_json_bytes,
    max_text_total_sec,
    request_timeout_sec,
)


def has_remaining_bytes(remaining_attr: object) -> bool:
    return isinstance(remaining_attr, int) and remaining_attr > 0


def is_truncated_body(total: int, declared: int | None) -> bool:
    return declared is not None and total != declared


def exceeds_declared_cap(declared: int | None, max_bytes: int) -> bool:
    return declared is not None and declared > max_bytes


def is_conflicting_length(declared: int | None, val: int) -> bool:
    return declared is not None and declared != val


def verify_complete_body(
    resp: http.client.HTTPResponse,
    *,
    total: int,
    declared: int | None,
    url: str,
    require_non_empty: bool = False,
) -> None:
    if is_truncated_body(total, declared):
        raise ValueError(
            f"truncated response from {url}: read {total} of {declared} declared bytes"
        )
    remaining_attr = cast(
        object,
        getattr(
            resp,
            "length",
            None,
        ),
    )
    if has_remaining_bytes(remaining_attr):
        raise ValueError(
            f"incomplete response from {url}: {remaining_attr} bytes remaining"
        )
    if require_non_empty and total == 0:
        raise ValueError(f"empty response body from {url}")


def read_chunk_within_deadline(
    resp: http.client.HTTPResponse,
    *,
    deadline: float,
    url: str,
    total_timeout_sec: float,
) -> bytes:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError(
            f"response from {url} exceeded total deadline ({total_timeout_sec}s)"
        )
    fp = cast(
        object,
        getattr(
            resp,
            "fp",
            None,
        ),
    )
    raw = (
        cast(
            object,
            getattr(
                fp,
                "raw",
                None,
            ),
        )
        if fp is not None
        else None
    )
    sock = (
        cast(
            object,
            getattr(
                raw,
                "_sock",
                None,
            ),
        )
        if raw is not None
        else None
    )
    settimeout = getattr(
        sock,
        "settimeout",
        None,
    )
    if callable(settimeout):
        _ = settimeout(min(request_timeout_sec, remaining))
    read1 = getattr(
        resp,
        "read1",
        None,
    )
    if callable(read1):
        return cast(bytes, read1(stream_chunk_bytes))
    return resp.read(stream_chunk_bytes)


def fetch_text(
    url: str,
    *,
    total_timeout_sec: float = max_text_total_sec,
    allowed_prefixes: tuple[str, ...] = allowed_initial_url_prefixes,
    allow_redirect_hosts: bool = False,
    bearer_prefix: str | None = None,
    expected_sha256: str | None = None,
) -> str:
    req = build_request(
        url,
        allowed_prefixes=allowed_prefixes,
        bearer_prefix=bearer_prefix,
    )
    deadline = time.monotonic() + total_timeout_sec
    opener = build_strict_opener(
        deadline=deadline,
        total_timeout_sec=total_timeout_sec,
        allowed_prefixes=allowed_prefixes,
        allow_redirect_hosts=allow_redirect_hosts,
        bearer_prefix=bearer_prefix,
    )
    chunks: list[bytes] = []
    total = 0
    open_timeout = min(request_timeout_sec, max(0.001, deadline - time.monotonic()))
    with cast(
        http.client.HTTPResponse,
        opener.open(req, timeout=open_timeout),
    ) as resp:
        check_response_status(resp, url=url)
        declared = check_content_length(
            resp,
            max_bytes=max_json_bytes,
            url=url,
        )
        while True:
            chunk = read_chunk_within_deadline(
                resp,
                deadline=deadline,
                url=url,
                total_timeout_sec=total_timeout_sec,
            )
            if not chunk:
                break
            total += len(chunk)
            if total > max_json_bytes:
                raise ValueError(f"response from {url} exceeded {max_json_bytes} bytes")
            chunks.append(chunk)
        verify_complete_body(
            resp,
            total=total,
            declared=declared,
            url=url,
        )
    raw_bytes = b"".join(chunks)
    if expected_sha256 is not None:
        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        expected_clean = expected_sha256.lower()
        if actual_sha != expected_clean:
            raise ValueError(
                f"digest mismatch for {url}: expected {expected_clean}, got {actual_sha}"
            )
    return raw_bytes.decode("utf-8")


def fetch_sha256(
    url: str,
    *,
    max_bytes: int = max_binary_bytes,
    total_timeout_sec: float = max_binary_total_sec,
    allowed_prefixes: tuple[str, ...] = allowed_initial_url_prefixes,
    allow_redirect_hosts: bool = False,
) -> str:
    req = build_request(
        url,
        allowed_prefixes=allowed_prefixes,
        bearer_prefix=None,
    )
    deadline = time.monotonic() + total_timeout_sec
    opener = build_strict_opener(
        deadline=deadline,
        total_timeout_sec=total_timeout_sec,
        allowed_prefixes=allowed_prefixes,
        allow_redirect_hosts=allow_redirect_hosts,
        bearer_prefix=None,
    )
    hasher = hashlib.sha256()
    total = 0
    open_timeout = min(request_timeout_sec, max(0.001, deadline - time.monotonic()))
    with cast(
        http.client.HTTPResponse,
        opener.open(req, timeout=open_timeout),
    ) as resp:
        check_response_status(resp, url=url)
        declared = check_content_length(
            resp,
            max_bytes=max_bytes,
            url=url,
        )
        while True:
            chunk = read_chunk_within_deadline(
                resp,
                deadline=deadline,
                url=url,
                total_timeout_sec=total_timeout_sec,
            )
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"download from {url} exceeded {max_bytes} bytes")
            hasher.update(chunk)
        verify_complete_body(
            resp,
            total=total,
            declared=declared,
            url=url,
            require_non_empty=True,
        )
    return hasher.hexdigest()


def fetch_json_object(
    url: str,
    *,
    allowed_prefixes: tuple[str, ...] = allowed_initial_url_prefixes,
    allow_redirect_hosts: bool = False,
    bearer_prefix: str | None = None,
) -> dict[str, object]:
    raw = cast(
        object,
        json.loads(
            fetch_text(
                url,
                allowed_prefixes=allowed_prefixes,
                allow_redirect_hosts=allow_redirect_hosts,
                bearer_prefix=bearer_prefix,
            )
        ),
    )
    match raw:
        case dict():
            return cast(dict[str, object], raw)
        case _:
            raise ValueError(f"expected JSON object from {url}")


def check_response_status(resp: http.client.HTTPResponse, *, url: str) -> None:
    status = cast(
        object,
        getattr(
            resp,
            "status",
            None,
        ),
    )
    if status != 200:
        raise ValueError(f"unexpected HTTP status {status!r} from {url}")


def check_content_length(
    resp: http.client.HTTPResponse,
    *,
    max_bytes: int,
    url: str,
) -> int | None:
    headers = resp.headers
    get_all = getattr(
        headers,
        "get_all",
        None,
    )
    if callable(get_all):
        raw_values = cast(list[str] | None, get_all("Content-Length")) or []
    else:
        single = headers.get("Content-Length")
        raw_values = [single] if single is not None else []
    declared: int | None = None
    for raw in raw_values:
        parts = raw.split(",")
        if not parts:
            raise ValueError(f"malformed Content-Length header from {url}: {raw!r}")
        for part in parts:
            token = part.strip()
            if not is_ascii_digits(token):
                raise ValueError(f"malformed Content-Length header from {url}: {raw!r}")
            val = int(token)
            if is_conflicting_length(declared, val):
                raise ValueError(f"conflicting Content-Length headers from {url}")
            declared = val
    if exceeds_declared_cap(declared, max_bytes):
        raise ValueError(
            f"response from {url} declared Content-Length {declared} exceeding cap {max_bytes}"
        )
    return declared
