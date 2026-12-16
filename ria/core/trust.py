import errno
import grp
import os
import pwd
import stat
import sys
from pathlib import Path
from typing import cast

copy_chunk_bytes = 65_536


file_mode = 0o644


exec_mode = 0o755


private_file_mode = 0o600


private_exec_mode = 0o700


private_dir_mode = 0o700


max_metadata_file_bytes = 256 * 1024


safe_open_flags = (
    os.O_RDONLY
    | getattr(
        os,
        "O_NOFOLLOW",
        0,
    )
    | getattr(
        os,
        "O_NONBLOCK",
        0,
    )
)


safe_write_flags = (
    os.O_WRONLY
    | os.O_CREAT
    | os.O_EXCL
    | getattr(
        os,
        "O_NOFOLLOW",
        0,
    )
)


safe_dir_open_flags = (
    os.O_RDONLY
    | getattr(
        os,
        "O_DIRECTORY",
        0,
    )
    | getattr(
        os,
        "O_NOFOLLOW",
        0,
    )
)


posix_acl_access_xattr = "system.posix_acl_access"


acl_absent_errnos: frozenset[int] = frozenset(
    err
    for err in (
        getattr(
            errno,
            "ENODATA",
            None,
        ),
        getattr(
            errno,
            "ENOTSUP",
            None,
        ),
        getattr(
            errno,
            "EOPNOTSUPP",
            None,
        ),
    )
    if isinstance(err, int)
)


darwin_root_symlinks = frozenset({"var", "tmp"})


def is_untrusted_root_target(
    segments: list[str],
    require_trusted_target: bool,
    cur_fd: int,
    *,
    expected_uid: int | None,
) -> bool:
    return (
        not segments
        and require_trusted_target
        and not is_trusted_dir_stat(
            os.fstat(cur_fd),
            expected_uid=expected_uid,
            fd=cur_fd,
        )
    )


def is_untrusted_parent_for_create(
    require_trusted_ancestors: bool,
    require_trusted_target: bool,
    cur_fd: int,
    *,
    expected_uid: int | None,
) -> bool:
    return (
        require_trusted_ancestors or require_trusted_target
    ) and not is_trusted_dir_stat(
        os.fstat(cur_fd),
        expected_uid=expected_uid,
        fd=cur_fd,
    )


def is_untrusted_target_hop(
    is_last: bool,
    require_trusted_target: bool,
    st: os.stat_result,
    *,
    expected_uid: int | None,
    fd: int,
) -> bool:
    return (
        is_last
        and require_trusted_target
        and not is_trusted_dir_stat(
            st,
            expected_uid=expected_uid,
            fd=fd,
        )
    )


def is_other_group_with_extra_members(
    other_gr: grp.struct_group,
    st: os.stat_result,
    pw: pwd.struct_passwd,
) -> bool:
    return other_gr.gr_gid == st.st_gid and not (set(other_gr.gr_mem) <= {pw.pw_name})


def is_other_user_sharing_gid(other_pw: pwd.struct_passwd, st: os.stat_result) -> bool:
    return other_pw.pw_uid != st.st_uid and other_pw.pw_gid == st.st_gid


def matches_user_private_group(pw: pwd.struct_passwd, gr: grp.struct_group) -> bool:
    return (
        gr.gr_gid == pw.pw_gid
        and gr.gr_name == pw.pw_name
        and set(gr.gr_mem) <= {pw.pw_name}
    )


def is_user_private_group(st: os.stat_result) -> bool:
    try:
        pw = pwd.getpwuid(st.st_uid)
        gr = grp.getgrgid(st.st_gid)
        if not matches_user_private_group(pw, gr):
            return False
        for other_pw in pwd.getpwall():
            if is_other_user_sharing_gid(other_pw, st):
                return False
        for other_gr in grp.getgrall():
            if is_other_group_with_extra_members(
                other_gr,
                st,
                pw,
            ):
                return False
    except KeyError, OSError:
        return False
    return True


def has_posix_access_acl(fd: int | None) -> bool:
    if sys.platform != "linux":
        return False
    if fd is None:
        return True
    getxattr_fn = getattr(
        os,
        "getxattr",
        None,
    )
    if not callable(getxattr_fn):
        return True
    try:
        raw = cast(bytes, getxattr_fn(fd, posix_acl_access_xattr))
    except OSError as err:
        return err.errno not in acl_absent_errnos
    return bool(raw)


def has_mode_bits(mode: int, mask: int) -> bool:
    return bool(mode & mask)


def has_unsafe_write_mode(st: os.stat_result, *, fd: int | None = None) -> bool:
    if has_mode_bits(st.st_mode, stat.S_IWOTH):
        return True
    if has_mode_bits(st.st_mode, stat.S_IWGRP):
        if has_posix_access_acl(fd):
            return True
        return not is_user_private_group(st)
    return False


def is_root_owned_sticky_dir(st: os.stat_result) -> bool:
    return (
        stat.S_ISDIR(st.st_mode) and st.st_uid == 0 and bool(st.st_mode & stat.S_ISVTX)
    )


def is_trusted_ancestor_stat(
    st: os.stat_result,
    *,
    expected_uid: int | None = None,
    fd: int | None = None,
) -> bool:
    uid = os.geteuid() if expected_uid is None else expected_uid
    if not stat.S_ISDIR(st.st_mode):
        return False
    if is_root_owned_sticky_dir(st):
        return True
    return st.st_uid in {0, uid} and not has_unsafe_write_mode(st, fd=fd)


def is_untrusted_ancestor_hop(
    is_last: bool,
    require_trusted_ancestors: bool,
    st: os.stat_result,
    *,
    expected_uid: int | None,
    fd: int,
) -> bool:
    return (
        not is_last
        and require_trusted_ancestors
        and not is_trusted_ancestor_stat(
            st,
            expected_uid=expected_uid,
            fd=fd,
        )
    )


def is_root_symlink_stat(st: os.stat_result | None) -> bool:
    return st is not None and stat.S_ISLNK(st.st_mode) and st.st_uid == 0


def is_darwin_root_symlink_hop(
    idx: int,
    canonical_parts: list[str],
    seg: str,
) -> bool:
    return (
        idx == 0
        and sys.platform == "darwin"
        and not canonical_parts
        and seg in darwin_root_symlinks
    )


def collect_path_segments(raw_abs: Path) -> list[str]:
    return [part for part in raw_abs.parts[1:] if part not in {"", "."}]


def open_dir_no_symlinks(
    path: Path,
    *,
    context: str,
    allow_create: bool = False,
    create_mode: int = exec_mode,
    require_trusted_ancestors: bool = False,
    require_trusted_target: bool = False,
    expected_uid: int | None = None,
) -> tuple[int, Path]:
    if ".." in path.parts:
        raise ValueError(f"{context} path cannot contain '..': {path}")
    raw_abs = path if path.is_absolute() else (Path.cwd() / path)
    segments = collect_path_segments(raw_abs)
    if ".." in segments:
        raise ValueError(f"{context} path cannot contain '..': {path}")

    cur_fd = open_dir_checked(
        "/",
        label="/",
        context=context,
    )
    canonical_parts: list[str] = []
    try:
        for idx, seg in enumerate(segments):
            if is_darwin_root_symlink_hop(
                idx,
                canonical_parts,
                seg,
            ):
                try:
                    top_st = os.stat(
                        seg,
                        dir_fd=cur_fd,
                        follow_symlinks=False,
                    )
                except FileNotFoundError:
                    top_st = None
                if is_root_symlink_stat(top_st):
                    priv_fd = open_dir_checked(
                        "private",
                        label="/private",
                        context=context,
                        dir_fd=cur_fd,
                    )
                    try:
                        if is_untrusted_ancestor_hop(
                            False,
                            require_trusted_ancestors,
                            os.fstat(priv_fd),
                            expected_uid=expected_uid,
                            fd=priv_fd,
                        ):
                            raise ValueError(
                                f"untrusted ancestor directory in {context}: /private"
                            )
                        seg_fd = open_dir_checked(
                            seg,
                            label=f"/private/{seg}",
                            context=context,
                            dir_fd=priv_fd,
                        )
                    except BaseException:
                        os.close(priv_fd)
                        raise
                    os.close(priv_fd)
                    seg_st = os.fstat(seg_fd)
                    is_last = idx == len(segments) - 1
                    if is_untrusted_target_hop(
                        is_last,
                        require_trusted_target,
                        seg_st,
                        expected_uid=expected_uid,
                        fd=seg_fd,
                    ):
                        os.close(seg_fd)
                        raise ValueError(
                            f"untrusted target directory in {context}: /private/{seg}"
                        )
                    if is_untrusted_ancestor_hop(
                        is_last,
                        require_trusted_ancestors,
                        seg_st,
                        expected_uid=expected_uid,
                        fd=seg_fd,
                    ):
                        os.close(seg_fd)
                        raise ValueError(
                            f"untrusted ancestor directory in {context}: /private/{seg}"
                        )
                    os.close(cur_fd)
                    cur_fd = seg_fd
                    canonical_parts = ["private", seg]
                    continue

            hop_path = Path(
                "/",
                *canonical_parts,
                seg,
            )
            try:
                _ = os.stat(
                    seg,
                    dir_fd=cur_fd,
                    follow_symlinks=False,
                )
            except FileNotFoundError as err:
                if not allow_create:
                    raise FileNotFoundError(
                        f"directory not found in {context}: {hop_path}"
                    ) from err
                if is_untrusted_parent_for_create(
                    require_trusted_ancestors,
                    require_trusted_target,
                    cur_fd,
                    expected_uid=expected_uid,
                ):
                    parent_path = Path("/", *canonical_parts)
                    raise ValueError(
                        f"untrusted parent directory in {context}: {parent_path}"
                    ) from err
                try:
                    os.mkdir(
                        seg,
                        create_mode,
                        dir_fd=cur_fd,
                    )
                except FileExistsError:
                    pass

            next_fd = open_dir_checked(
                seg,
                label=str(hop_path),
                context=context,
                dir_fd=cur_fd,
            )
            next_st = os.fstat(next_fd)
            is_last = idx == len(segments) - 1
            if is_untrusted_target_hop(
                is_last,
                require_trusted_target,
                next_st,
                expected_uid=expected_uid,
                fd=next_fd,
            ):
                os.close(next_fd)
                raise ValueError(f"untrusted target directory in {context}: {hop_path}")
            if is_untrusted_ancestor_hop(
                is_last,
                require_trusted_ancestors,
                next_st,
                expected_uid=expected_uid,
                fd=next_fd,
            ):
                os.close(next_fd)
                raise ValueError(
                    f"untrusted ancestor directory in {context}: {hop_path}"
                )
            os.close(cur_fd)
            cur_fd = next_fd
            canonical_parts.append(seg)

        if is_untrusted_root_target(
            segments,
            require_trusted_target,
            cur_fd,
            expected_uid=expected_uid,
        ):
            raise ValueError(f"untrusted target directory in {context}: /")
        return cur_fd, Path("/", *canonical_parts)
    except BaseException:
        os.close(cur_fd)
        raise


def open_dir_checked(
    path: str | Path,
    *,
    label: str,
    context: str,
    dir_fd: int | None = None,
) -> int:
    try:
        return os.open(
            path,
            safe_dir_open_flags,
            dir_fd=dir_fd,
        )
    except OSError as err:
        if is_errno(err, errno.ELOOP):
            raise ValueError(f"symlink refused in {context}: {label}") from err
        if is_errno(err, errno.ENOTDIR):
            try:
                st = os.stat(
                    path,
                    dir_fd=dir_fd,
                    follow_symlinks=False,
                )
            except OSError:
                st = None
            if is_symlink_stat(st):
                raise ValueError(f"symlink refused in {context}: {label}") from err
            raise ValueError(f"not a directory in {context}: {label}") from err
        raise


def open_or_create_dir_checked(
    name: str | Path,
    *,
    label: str,
    context: str,
    dir_fd: int | None = None,
) -> int:
    try:
        os.mkdir(name, dir_fd=dir_fd)
    except FileExistsError:
        pass
    return open_dir_checked(
        name,
        label=label,
        context=context,
        dir_fd=dir_fd,
    )


def is_trusted_file_stat(
    st: os.stat_result,
    *,
    expected_uid: int | None = None,
    fd: int | None = None,
) -> bool:
    uid = os.geteuid() if expected_uid is None else expected_uid
    return (
        stat.S_ISREG(st.st_mode)
        and st.st_nlink == 1
        and st.st_uid == uid
        and not has_unsafe_write_mode(st, fd=fd)
    )


def is_trusted_dir_stat(
    st: os.stat_result,
    *,
    expected_uid: int | None = None,
    fd: int | None = None,
) -> bool:
    uid = os.geteuid() if expected_uid is None else expected_uid
    return (
        stat.S_ISDIR(st.st_mode)
        and st.st_uid == uid
        and not has_unsafe_write_mode(st, fd=fd)
    )


def is_symlink_stat(st: os.stat_result | None) -> bool:
    return st is not None and stat.S_ISLNK(st.st_mode)


def is_errno(err: OSError, code: int) -> bool:
    return err.errno == code
