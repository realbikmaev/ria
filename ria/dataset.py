from typing import ClassVar, Self

from pydantic import BaseModel, ConfigDict, model_validator

unpinned_revisions = frozenset({"main", "master", "head"})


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
        rev = self.revision.strip()
        if not rev or rev != self.revision or rev.lower() in unpinned_revisions:
            raise ValueError(
                f"dataset revision must be a pinned commit or tag, got {self.revision!r}"
            )
        if self.split is not None and (
            not self.split.strip() or self.split != self.split.strip()
        ):
            raise ValueError(f"dataset split must be non-empty, got {self.split!r}")
        return self
