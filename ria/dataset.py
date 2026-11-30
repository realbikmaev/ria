import re
from typing import ClassVar, Self

from pydantic import BaseModel, ConfigDict, model_validator

commit_sha_re = re.compile(r"^[0-9a-f]{40}$")


class dataset(BaseModel):
    """Pinned Hugging Face dataset reference."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    repo: str
    revision: str
    split: str | None = None

    @model_validator(mode="after")
    def check_fields(self) -> Self:
        parts = self.repo.split("/")
        if (
            len(parts) != 2
            or not all(parts)
            or any(part.strip() != part for part in parts)
        ):
            raise ValueError(f"dataset repo must be 'owner/name', got {self.repo!r}")
        if not commit_sha_re.fullmatch(self.revision):
            raise ValueError(
                f"dataset revision must be a 40-character lowercase hex commit SHA, got {self.revision!r}"
            )
        if self.split is not None and (
            not self.split.strip() or self.split != self.split.strip()
        ):
            raise ValueError(f"dataset split must be non-empty, got {self.split!r}")
        return self
