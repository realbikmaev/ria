import importlib.abc
import importlib.machinery
import importlib.util
import os
import stat
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import (
    cast,
    final,
    override,
)

from ria.core.file_io import (
    open_regular_file_checked,
    read_bounded_text,
)
from ria.core.trust import (
    is_root_owned_sticky_dir,
    is_trusted_dir_stat,
    is_trusted_file_stat,
    open_dir_checked,
    open_dir_no_symlinks,
    safe_open_flags,
)
from ria.model.task import task
from ria.policy.bundle import source_copy_limits

dot_names = frozenset({".", ".."})


@final
class checked_source_loader(importlib.abc.SourceLoader):
    def __init__(
        self,
        source_text: str,
        origin_path: str,
    ) -> None:
        self.source_bytes = source_text.encode("utf-8")
        self.origin_path = origin_path

    @override
    def get_filename(self, fullname: str) -> str:
        _ = fullname
        return self.origin_path

    @override
    def get_data(self, path: str | bytes) -> bytes:
        _ = path
        return self.source_bytes


@final
class checked_package_finder(importlib.abc.MetaPathFinder):
    def __init__(
        self,
        pkg_name: str,
        pkg_root: Path,
        expected_uid: int,
    ) -> None:
        self.pkg_name = pkg_name
        self.pkg_root = pkg_root
        self.expected_uid = expected_uid

    @override
    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None,
        target: ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        _ = path
        _ = target
        if not is_package_fullname(fullname, self.pkg_name):
            return None
        rel_parts = fullname.split(".")[1:]
        root_fd, canonical_root = open_dir_no_symlinks(
            self.pkg_root,
            context="task package",
            allow_create=False,
            require_trusted_ancestors=True,
            require_trusted_target=True,
            expected_uid=self.expected_uid,
        )
        cur_fd = root_fd
        cur_path = canonical_root
        try:
            for seg in rel_parts[:-1]:
                cur_path = cur_path / seg
                try:
                    next_fd = open_dir_checked(
                        seg,
                        label=str(cur_path),
                        context="task package",
                        dir_fd=cur_fd,
                    )
                except FileNotFoundError:
                    raise ModuleNotFoundError(
                        f"No module named {fullname!r}", name=fullname
                    ) from None
                os.close(cur_fd)
                cur_fd = next_fd
                if not is_trusted_dir_stat(
                    os.fstat(cur_fd),
                    expected_uid=self.expected_uid,
                    fd=cur_fd,
                ):
                    raise ValueError(f"untrusted task package directory: {cur_path}")
                _ = read_verified_python_file(
                    cur_fd,
                    "__init__.py",
                    expected_uid=self.expected_uid,
                    label=str(cur_path / "__init__.py"),
                )

            if not rel_parts:
                origin = str(cur_path / "__init__.py")
                source_text, _ = read_verified_python_file(
                    cur_fd,
                    "__init__.py",
                    expected_uid=self.expected_uid,
                    label=origin,
                )
                return make_verified_module_spec(
                    fullname,
                    source_text,
                    origin=origin,
                    is_package=True,
                )

            leaf = rel_parts[-1]
            try:
                dir_st = os.stat(
                    leaf,
                    dir_fd=cur_fd,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                dir_st = None
            if dir_st is not None:
                if stat.S_ISLNK(dir_st.st_mode):
                    raise ValueError(
                        f"symlink refused in task package: {cur_path / leaf}"
                    )
                if stat.S_ISDIR(dir_st.st_mode):
                    sub_path = cur_path / leaf
                    sub_fd = open_dir_checked(
                        leaf,
                        label=str(sub_path),
                        context="task package",
                        dir_fd=cur_fd,
                    )
                    try:
                        if not is_trusted_dir_stat(
                            os.fstat(sub_fd),
                            expected_uid=self.expected_uid,
                            fd=sub_fd,
                        ):
                            raise ValueError(
                                f"untrusted task package directory: {sub_path}"
                            )
                        origin = str(sub_path / "__init__.py")
                        source_text, _ = read_verified_python_file(
                            sub_fd,
                            "__init__.py",
                            expected_uid=self.expected_uid,
                            label=origin,
                        )
                    finally:
                        os.close(sub_fd)
                    return make_verified_module_spec(
                        fullname,
                        source_text,
                        origin=origin,
                        is_package=True,
                    )

            py_name = f"{leaf}.py"
            try:
                _ = os.stat(
                    py_name,
                    dir_fd=cur_fd,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                raise ModuleNotFoundError(
                    f"No module named {fullname!r}", name=fullname
                ) from None
            origin = str(cur_path / py_name)
            source_text, _ = read_verified_python_file(
                cur_fd,
                py_name,
                expected_uid=self.expected_uid,
                label=origin,
            )
            return make_verified_module_spec(
                fullname,
                source_text,
                origin=origin,
                is_package=False,
            )
        finally:
            os.close(cur_fd)


def is_concrete_task_subclass(obj: object) -> bool:
    return isinstance(obj, type) and issubclass(obj, task) and obj is not task


def collect_module_task_subclasses(module: ModuleType) -> list[type[task]]:
    return [
        cast(type[task], obj)
        for obj in cast(dict[str, object], vars(module)).values()
        if is_concrete_task_subclass(obj)
        and cast(type[task], obj).__module__ == module.__name__
    ]


def select_task_subclass(
    module: ModuleType,
    *,
    file_path: Path,
    raw_path: str,
    target: str,
    class_name: str | None,
) -> type[task]:
    if class_name is not None:
        candidate = cast(
            object,
            getattr(
                module,
                class_name,
                None,
            ),
        )
        if not is_concrete_task_subclass(candidate):
            raise ValueError(f"{target!r} is not a ria.task subclass")
        return cast(type[task], candidate)

    found = collect_module_task_subclasses(module)
    match found:
        case [only]:
            return only
        case []:
            raise ValueError(f"no ria.task subclass found in {file_path}")
        case _:
            names = ", ".join(cls.__name__ for cls in found)
            raise ValueError(
                f"multiple ria.task subclasses in {file_path} ({names}); pass {raw_path}:ClassName"
            )


def make_verified_module_spec(
    fullname: str,
    source_text: str,
    *,
    origin: str,
    is_package: bool,
) -> importlib.machinery.ModuleSpec:
    spec = importlib.machinery.ModuleSpec(
        fullname,
        checked_source_loader(source_text, origin),
        origin=origin,
        is_package=is_package,
    )
    spec.has_location = True
    if is_package:
        spec.submodule_search_locations = []
    return spec


def is_package_init_parts(rel_parts: tuple[str, ...]) -> bool:
    return rel_parts == ("__init__",)


def filter_other_package_finders[T](
    finders: Sequence[T],
    pkg_name: str,
) -> list[T]:
    return [
        finder
        for finder in finders
        if not (
            isinstance(finder, checked_package_finder) and finder.pkg_name == pkg_name
        )
    ]


def install_checked_package_finder(
    pkg_name: str,
    pkg_root: Path,
    *,
    expected_uid: int,
) -> None:
    if pkg_name == "ria":
        raise ValueError("task package cannot shadow 'ria'")
    sys.meta_path[:] = filter_other_package_finders(sys.meta_path, pkg_name)
    sys.meta_path.insert(
        0,
        checked_package_finder(
            pkg_name,
            pkg_root,
            expected_uid,
        ),
    )


def collect_stale_module_keys(pkg_name: str) -> list[str]:
    return [
        key for key in sys.modules if key == pkg_name or key.startswith(f"{pkg_name}.")
    ]


def matches_existing_package_root(existing_file: str | None, pkg_root: Path) -> bool:
    return existing_file is None or Path(existing_file).parent == pkg_root


def evict_conflicting_package_modules(pkg_name: str, pkg_root: Path) -> None:
    existing_pkg = sys.modules.get(pkg_name)
    existing_file = (
        cast(
            str | None,
            getattr(
                existing_pkg,
                "__file__",
                None,
            ),
        )
        if existing_pkg is not None
        else None
    )
    if matches_existing_package_root(existing_file, pkg_root):
        return
    stale = collect_stale_module_keys(pkg_name)
    for name in stale:
        del sys.modules[name]


def should_stop_ancestor_package_walk(
    cur_st: os.stat_result,
    *,
    is_leaf: bool,
    expected_uid: int,
    cur_fd: int,
    init_is_link: bool,
    init_trusted: bool,
) -> bool:
    return not is_leaf and (
        is_root_owned_sticky_dir(cur_st)
        or not is_trusted_dir_stat(
            cur_st,
            expected_uid=expected_uid,
            fd=cur_fd,
        )
        or init_is_link
        or not init_trusted
    )


def is_regular_non_symlink(st: os.stat_result, *, is_link: bool) -> bool:
    return not is_link and stat.S_ISREG(st.st_mode)


def verified_package_root_for(
    canonical_parent: Path, *, expected_uid: int
) -> Path | None:
    pkg: Path | None = None
    cur = canonical_parent
    while cur != cur.parent:
        is_leaf = cur == canonical_parent
        cur_fd, cur_canonical = open_dir_no_symlinks(
            cur,
            context="task package",
            allow_create=False,
            require_trusted_ancestors=True,
            require_trusted_target=False,
            expected_uid=expected_uid,
        )
        try:
            cur_st = os.fstat(cur_fd)
            try:
                init_st = os.stat(
                    "__init__.py",
                    dir_fd=cur_fd,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                break
            init_is_link = stat.S_ISLNK(init_st.st_mode)
            init_trusted = False
            if is_regular_non_symlink(init_st, is_link=init_is_link):
                try:
                    init_fd = os.open(
                        "__init__.py",
                        safe_open_flags,
                        dir_fd=cur_fd,
                    )
                except OSError:
                    init_fd = -1
                if init_fd >= 0:
                    try:
                        init_fd_st = os.fstat(init_fd)
                        init_trusted = is_trusted_file_stat(
                            init_fd_st,
                            expected_uid=expected_uid,
                            fd=init_fd,
                        )
                    finally:
                        os.close(init_fd)
            if should_stop_ancestor_package_walk(
                cur_st,
                is_leaf=is_leaf,
                expected_uid=expected_uid,
                cur_fd=cur_fd,
                init_is_link=init_is_link,
                init_trusted=init_trusted,
            ):
                break
            if init_is_link:
                raise ValueError(
                    f"symlink refused in task package: {cur_canonical / '__init__.py'}"
                )
            if not is_trusted_dir_stat(
                cur_st,
                expected_uid=expected_uid,
                fd=cur_fd,
            ):
                raise ValueError(f"untrusted task package directory: {cur_canonical}")
            if not init_trusted:
                raise ValueError(
                    f"untrusted task package __init__.py: {cur_canonical / '__init__.py'}"
                )
            pkg = cur_canonical
        finally:
            os.close(cur_fd)
        cur = cur.parent
    return pkg


def import_verified_task_module(
    canonical_file: Path,
    *,
    source_text: str,
    expected_uid: int,
) -> ModuleType:
    pkg_root = verified_package_root_for(
        canonical_file.parent, expected_uid=expected_uid
    )
    if pkg_root is not None:
        pkg_name = pkg_root.name
        evict_conflicting_package_modules(pkg_name, pkg_root)
        install_checked_package_finder(
            pkg_name,
            pkg_root,
            expected_uid=expected_uid,
        )
        importlib.invalidate_caches()
        pkg_module = importlib.import_module(pkg_name)
        rel_parts = canonical_file.relative_to(pkg_root).with_suffix("").parts
        if is_package_init_parts(rel_parts):
            return pkg_module
        return importlib.import_module(".".join((pkg_name, *rel_parts)))

    module_name = f"ria_target_{canonical_file.stem}"
    origin = str(canonical_file)
    spec = make_verified_module_spec(
        module_name,
        source_text,
        origin=origin,
        is_package=False,
    )
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        _ = sys.modules.pop(module_name, None)
        raise
    return module


def read_verified_python_file(
    parent_fd: int,
    leaf: str,
    *,
    expected_uid: int | None,
    label: str,
) -> tuple[str, os.stat_result]:
    with open_regular_file_checked(
        leaf,
        max_bytes=source_copy_limits.max_bytes,
        label=label,
        context="task module",
        dir_fd=parent_fd,
    ) as (reader, st):
        euid = os.geteuid()
        owner_uid = (
            expected_uid
            if expected_uid is not None
            else (st.st_uid if euid == 0 else euid)
        )
        if not is_trusted_file_stat(
            st,
            expected_uid=owner_uid,
            fd=reader.fileno(),
        ):
            raise ValueError(f"untrusted task module file: {label}")
        source_text = read_bounded_text(
            reader,
            max_bytes=source_copy_limits.max_bytes,
            label=label,
            context="task module",
        )
        return source_text, st


def is_invalid_leaf_path(path: Path) -> bool:
    return ".." in path.parts or not path.name or path.name in dot_names


def resolve_task_class(target: str) -> type[task]:
    """Load a `task` subclass from `path.py` or `path.py:ClassName`."""
    raw_path, sep, suffix = target.rpartition(":")
    if not sep:
        raw_path, class_name = target, None
    else:
        class_name = suffix

    raw = Path(raw_path)
    if is_invalid_leaf_path(raw):
        raise ValueError(f"invalid task module path: {raw_path!r}")
    parent_fd, canonical_parent = open_dir_no_symlinks(
        raw.parent,
        context="task module",
        allow_create=False,
        require_trusted_ancestors=False,
        require_trusted_target=False,
    )
    try:
        canonical_file = canonical_parent / raw.name
        source_text, file_st = read_verified_python_file(
            parent_fd,
            raw.name,
            expected_uid=None,
            label=str(canonical_file),
        )
        euid = os.geteuid()
        expected_uid = file_st.st_uid if euid == 0 else euid
        if not is_trusted_dir_stat(
            os.fstat(parent_fd),
            expected_uid=expected_uid,
            fd=parent_fd,
        ):
            raise ValueError(f"untrusted task module directory: {canonical_parent}")
    finally:
        os.close(parent_fd)

    check_fd, _ = open_dir_no_symlinks(
        canonical_parent,
        context="task module",
        allow_create=False,
        require_trusted_ancestors=True,
        require_trusted_target=True,
        expected_uid=expected_uid,
    )
    os.close(check_fd)

    module = import_verified_task_module(
        canonical_file,
        source_text=source_text,
        expected_uid=expected_uid,
    )
    return select_task_subclass(
        module,
        file_path=canonical_file,
        raw_path=raw_path,
        target=target,
        class_name=class_name,
    )


def is_package_fullname(fullname: str, pkg_name: str) -> bool:
    return fullname == pkg_name or fullname.startswith(f"{pkg_name}.")
