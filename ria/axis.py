import re
from enum import Enum, EnumType
from typing import TYPE_CHECKING, override

slug_re = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")


def validate_slug(value: str, *, owner: str, member: str) -> str:
    if ".." in value or not slug_re.match(value):
        raise ValueError(
            f"""invalid axis value {value!r} on {owner}.{member}: must match {slug_re.pattern} and not contain '..'"""
        )
    return value


if TYPE_CHECKING:

    class axis(Enum):
        """Enum-based axis of variation where members may be declared with `= ...`."""

        @override
        def __str__(self) -> str: ...

else:

    class axis_meta(EnumType):
        @classmethod
        def __prepare__(
            metacls, cls: str, bases: tuple[type, ...], **kwds: object
        ) -> object:
            ns = super().__prepare__(cls, bases, **kwds)
            base_dict = type(ns)

            class axis_dict(base_dict):
                def __setitem__(self, key: str, value: object) -> None:
                    if not key.startswith("_"):
                        if value is ...:
                            value = key
                        if isinstance(value, str):
                            validate_slug(value, owner=cls, member=key)
                        elif not callable(value) and not isinstance(
                            value, (classmethod, staticmethod, property)
                        ):
                            raise TypeError(
                                f"axis member {cls}.{key} must be `...` or str, got {type(value).__name__}"
                            )
                    super().__setitem__(key, value)

            ns.__class__ = axis_dict
            return ns

    class axis(str, Enum, metaclass=axis_meta):
        """Enum-based axis of variation where members may be declared with `= ...`."""

        @override
        def __str__(self) -> str:
            return self.value
