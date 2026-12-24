"""Check private destinations, including staging folders and side files, before writing."""
from __future__ import annotations

import os
import tempfile
from collections.abc import Iterable
from pathlib import Path


def _checkout(path: Path, checked: set[Path] | None = None) -> Path | None:
    start = path if path.is_dir() else path.parent
    for parent in (start, *start.parents):
        if checked is not None and parent in checked:
            return None
        marker = parent / ".git"
        if marker.exists() or marker.is_symlink():
            return parent
        if checked is not None:
            checked.add(parent)
    return None


def inside_git_checkout(path: Path | str, *, _checked: set[Path] | None = None) -> Path | None:
    """The git checkout ``path`` lies in, links followed (``path`` need not exist yet), or None."""
    p = Path(path).absolute()
    resolved = p.resolve()
    repo = _checkout(resolved, _checked)
    if repo is not None or resolved == p:
        return repo
    # A write can follow the final link, or replace it in its containing directory.
    return _checkout(p.parent.resolve(), _checked) or _checkout(p, _checked)


def refuse_inside_git(paths: Iterable[Path | str], what: str, hint: str = "") -> None:
    """``ValueError`` when any of ``paths``, resolved with its links followed (a path need not exist yet), lies inside
    a git checkout: ``what`` is private. Writes nothing."""
    checked: set[Path] = set()
    for p in map(Path, paths):
        repo = inside_git_checkout(p, _checked=checked)
        if repo is not None:
            via = "" if p.resolve() == p.absolute() else f" (it leads to {p.resolve()})"
            raise ValueError(f"{what} is private; {p} is inside the git checkout {repo}{via}{hint}")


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
