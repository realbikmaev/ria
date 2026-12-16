import re
from typing import ClassVar, Self

from pydantic import BaseModel, ConfigDict, model_validator

commit_sha_re = re.compile(r"[0-9a-f]{40}")

repo_segment_re = re.compile(r"[A-Za-z0-9._-]+")

ascii_space = 32

ascii_del = 127


class dataset(BaseModel):
    """Pinned Hugging Face dataset reference."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    repo: str
    revision: str
    split: str | None = None

    @model_validator(mode="after")
    def check_fields(self) -> Self:
        match self.repo.split("/"):
            case [owner, name] if is_valid_repo_segment(
                owner
            ) and is_valid_repo_segment(name):
                pass
            case _:
                raise ValueError(
                    f"dataset repo must be 'owner/name', got {self.repo!r}"
                )
        if not commit_sha_re.fullmatch(self.revision):
            raise ValueError(
                f"dataset revision must be a 40-character lowercase hex commit SHA, got {self.revision!r}"
            )
        if is_invalid_split(self.split):
            raise ValueError(f"dataset split must be non-empty, got {self.split!r}")
        return self


def has_control_chars(value: str) -> bool:
    return any(ord(ch) < ascii_space or ord(ch) == ascii_del for ch in value)


def is_trimmed_non_empty(value: str) -> bool:
    return bool(value) and value == value.strip()


def is_valid_repo_segment(value: str) -> bool:
    return value not in {".", ".."} and bool(repo_segment_re.fullmatch(value))


def is_invalid_split(value: str | None) -> bool:
    return value is not None and (
        not is_trimmed_non_empty(value) or has_control_chars(value)
    )
