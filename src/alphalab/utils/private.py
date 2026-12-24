"""Check private destinations, including staging folders and side files, before writing."""
from __future__ import annotations

import os
import stat
import tempfile
from collections.abc import Iterable
from pathlib import Path


def _has_marker(directory: Path | str) -> bool:
    """Whether ``directory`` holds a ``.git`` entry (a dangling link counts). Fails closed: an error other than a
    missing path (EACCES, say) raises, where ``os.path.lexists`` would answer False and let a write through."""
    try:
        os.lstat(os.path.join(directory, ".git"))
    except (FileNotFoundError, NotADirectoryError):
        return False
    return True


def _checkout(path: Path, cache: dict[Path, Path | None] | None = None) -> Path | None:
    if cache is None:
        for parent in (path, *path.parents):
            if _has_marker(parent):
                return parent
        return None
    visited: list[Path] = []
    found: Path | None = None
    for parent in (path, *path.parents):
        if parent in cache:
            found = cache[parent]
            break
        visited.append(parent)
        if _has_marker(parent):
            found = parent
            break
    for node in visited:
        cache[node] = found
    return found


def inside_git_checkout(path: Path | str) -> Path | None:
    """The git checkout ``path`` lies in, links followed (``path`` need not exist yet), or None."""
    p = Path(path).absolute()
    resolved = p.resolve()
    repo = _checkout(resolved)
    if repo is not None or resolved == p:
        return repo
    # A write can follow the final link, or replace it in its containing directory.
    return _checkout(p.parent.resolve()) or _checkout(p)


def refuse_inside_git(paths: Iterable[Path | str], what: str, hint: str = "") -> None:
    """``ValueError`` when any of ``paths``, resolved with its links followed (a path need not exist yet), lies inside
    a git checkout: ``what`` is private. Writes nothing."""
    # Invariant: a directory is in safe_parents only after its real path and all ancestors have no .git marker.
    checked_dirs: dict[Path, Path | None] = {}
    resolved_parents: dict[str, Path] = {}
    safe_parents: set[str] = set()
    cwd: str | None = None
    for raw in paths:
        raw_str = os.fspath(raw)
        if os.path.isabs(raw_str):
            abs_str = raw_str
        else:
            if cwd is None:
                cwd = os.getcwd()
            abs_str = os.path.join(cwd, raw_str)
        parent_str, name = os.path.split(abs_str)
        if parent_str in safe_parents and name not in ("", ".", ".."):
            try:
                st = os.lstat(abs_str)
            except (FileNotFoundError, NotADirectoryError):
                continue
            except OSError:
                pass
            else:
                mode = st.st_mode
                if not stat.S_ISLNK(mode):
                    if not stat.S_ISDIR(mode):
                        continue
                    if not _has_marker(abs_str):
                        safe_parents.add(abs_str)
                        abs_p = Path(abs_str)
                        checked_dirs[abs_p] = None
                        if parent_str in resolved_parents:
                            resolved_dir = resolved_parents[parent_str] / name
                            resolved_parents[abs_str] = resolved_dir
                            checked_dirs[resolved_dir] = None
                        continue

        p = raw if isinstance(raw, Path) else Path(raw)
        abs_p = p.absolute()
        parent = abs_p.parent
        parent_key = str(parent)
        resolved = abs_p.resolve()
        repo = _checkout(resolved, checked_dirs)
        if repo is None and resolved != abs_p:
            parent_resolved = resolved_parents.get(parent_key)
            if parent_resolved is None:
                parent_resolved = parent.resolve()
                resolved_parents[parent_key] = parent_resolved
            # A write can follow the final link, or replace it in its containing directory.
            repo = _checkout(parent_resolved, checked_dirs) or _checkout(abs_p, checked_dirs)
        if repo is not None:
            via = "" if resolved == abs_p else f" (it leads to {resolved})"
            raise ValueError(f"{what} is private; {p} is inside the git checkout {repo}{via}{hint}")
        if ".." not in parent.parts:
            if resolved == abs_p:
                resolved_parents.setdefault(parent_key, parent)
            safe_parents.add(parent_key)
        if ".." not in abs_p.parts and abs_p.is_dir():
            abs_key = str(abs_p)
            safe_parents.add(abs_key)
            if resolved == abs_p:
                resolved_parents.setdefault(abs_key, abs_p)


def sqlite_write_paths(db: Path) -> list[Path]:
    """SQLite can use these side files even when a caller only reads its connection."""
    names = dict.fromkeys((db, db.resolve()))
    return [db.parent, db, *(p.with_name(p.name + suffix) for p in names for suffix in ("-journal", "-wal", "-shm"))]


def private_temp_base(what: str, *, base: Path | None = None) -> Path:
    """Choose a checked temporary directory without tempfile's write probe."""
    hint = ". Set the temporary folder (TMPDIR or TEMP) to a private folder outside it."
    configured = base if base is not None else tempfile.tempdir
    if configured is not None:
        folder = Path(os.fsdecode(configured))
        refuse_inside_git([folder], what, hint)
        return folder
    # Use tempfile's platform-specific search order, but check before any probe can write there.
    for candidate in tempfile._candidate_tempdir_list():
        folder = Path(candidate)
        refuse_inside_git([folder], what, hint)
        if folder.is_dir() and os.access(folder, os.W_OK | os.X_OK):
            return folder
    raise FileNotFoundError("no writable temporary folder found; set TMPDIR or TEMP")
