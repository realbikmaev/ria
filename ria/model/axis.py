import re
from enum import Enum, EnumType, StrEnum
from typing import TYPE_CHECKING, override

slug_re = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]*")
min_enum_special_len = 2


def validate_slug(
    value: str,
    *,
    owner: str,
    member: str,
) -> None:
    if not slug_re.fullmatch(value):
        raise ValueError(
            f"invalid axis value {value!r} on {owner}.{member}: must match {slug_re.pattern}"
        )


if TYPE_CHECKING:

    class axis(Enum):
        """Enum-based axis of variation where members may be declared with `= ...`."""

        @override
        def __str__(self) -> str: ...

else:

    class axis_meta(EnumType):
        @classmethod
        def __prepare__(
            metacls,
            cls: str,
            bases: tuple[type, ...],
            **kwds: object,
        ) -> object:
            ns = super().__prepare__(
                cls,
                bases,
                **kwds,
            )
            base_dict = type(ns)

            class axis_dict(base_dict):
                def __setitem__(
                    self,
                    key: str,
                    value: object,
                ) -> None:
                    is_enum_special = (
                        len(key) >= min_enum_special_len
                        and key.startswith("_")
                        and key.endswith("_")
                    )
                    if not is_enum_special:
                        if value is ...:
                            value = key
                        match value:
                            case str():
                                validate_slug(
                                    value,
                                    owner=cls,
                                    member=key,
                                )
                            case classmethod() | staticmethod() | property():
                                pass
                            case _ if callable(value):
                                pass
                            case _:
                                raise TypeError(
                                    f"axis member {cls}.{key} must be `...` or str, got {type(value).__name__}"
                                )
                    super().__setitem__(key, value)

            ns.__class__ = axis_dict
            return ns

    class axis(StrEnum, metaclass=axis_meta):
        """Enum-based axis of variation where members may be declared with `= ...`."""
