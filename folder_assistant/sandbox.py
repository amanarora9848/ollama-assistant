"""The path jail.

Every read, write, listing, and glob performed on behalf of the model goes
through :class:`Sandbox`. Nothing else in the package is allowed to touch the
filesystem directly, which keeps the security surface to this one file.

Rules enforced:
  * The root is fully resolved once, at construction.
  * Any candidate path is joined (if relative), then **fully resolved** — so
    symlinks, ``..`` segments, and ``//`` collapse before validation.
  * A resolved path must be the root or a descendant of it, or access is denied.
  * Symlinks pointing outside the root are refused even if they sit inside it.
  * Reads are capped by size, and binary files are refused.
  * Writes are refused unless explicitly enabled, and stay inside the root.
"""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, List, Optional

from .config import TEXT_EXTENSIONS, TEXT_FILENAMES


class SandboxError(PermissionError):
    """Raised whenever a request would leave the granted folder."""


@dataclass
class FileInfo:
    relpath: str
    size: int
    mtime: float
    is_dir: bool
    is_symlink: bool


class Sandbox:
    def __init__(
        self,
        root: os.PathLike | str,
        *,
        max_file_bytes: int = 400_000,
        allow_write: bool = False,
        follow_symlinks: bool = False,
    ) -> None:
        p = Path(root).expanduser()
        if not p.exists():
            raise SandboxError(f"folder does not exist: {p}")
        if not p.is_dir():
            raise SandboxError(f"not a directory: {p}")
        # strict resolution: this is the single source of truth for the jail
        self.root: Path = p.resolve(strict=True)
        self.max_file_bytes = int(max_file_bytes)
        self.allow_write = bool(allow_write)
        self.follow_symlinks = bool(follow_symlinks)

    # ------------------------------------------------------------------ core
    def _inside(self, resolved: Path) -> bool:
        try:
            return resolved == self.root or self.root in resolved.parents
        except (OSError, ValueError):
            return False

    def resolve(self, candidate: os.PathLike | str, *, must_exist: bool = False) -> Path:
        """Resolve ``candidate`` relative to the root and verify containment."""
        if candidate is None:
            raise SandboxError("no path given")
        raw = str(candidate).strip().strip('"').strip("'")
        if not raw or raw in {".", "./"}:
            return self.root
        if raw.startswith("~"):
            raise SandboxError("home-relative paths are not allowed")
        if "\x00" in raw:
            raise SandboxError("invalid path")

        base = Path(raw)
        joined = base if base.is_absolute() else (self.root / base)
        try:
            # strict=False so we can validate paths that do not exist yet
            resolved = joined.resolve(strict=False)
        except OSError as exc:
            raise SandboxError(f"cannot resolve path: {raw} ({exc})") from exc

        if not self._inside(resolved):
            raise SandboxError(
                f"access denied: {raw!r} resolves outside the granted folder "
                f"({self.root})"
            )
        if not self.follow_symlinks and joined.is_symlink():
            # joined is a symlink; resolved already proved it stays inside,
            # but we still refuse unless the user opted in.
            raise SandboxError(f"access denied: {raw!r} is a symlink")
        if must_exist and not resolved.exists():
            raise SandboxError(f"no such file or directory: {self.rel(resolved)}")
        return resolved

    def rel(self, path: os.PathLike | str) -> str:
        """Path as displayed to the model: always relative to the root."""
        p = Path(path)
        try:
            return "." if p == self.root else str(p.relative_to(self.root))
        except ValueError:
            return str(p)

    # ----------------------------------------------------------------- reads
    def is_probably_text(self, path: Path) -> bool:
        if path.suffix.lower() in TEXT_EXTENSIONS or path.name in TEXT_FILENAMES:
            return True
        try:
            with path.open("rb") as fh:
                head = fh.read(4096)
        except OSError:
            return False
        if not head:
            return True
        if b"\x00" in head:
            return False
        # crude but effective: mostly-printable bytes
        printable = sum(1 for b in head if 32 <= b < 127 or b in (9, 10, 13))
        return printable / len(head) > 0.85

    def read_text(self, candidate: os.PathLike | str) -> str:
        path = self.resolve(candidate, must_exist=True)
        if path.is_dir():
            raise SandboxError(f"{self.rel(path)} is a directory")
        size = path.stat().st_size
        if size > self.max_file_bytes:
            raise SandboxError(
                f"{self.rel(path)} is {size:,} bytes, over the {self.max_file_bytes:,} "
                "byte read limit — read a line range instead"
            )
        if not self.is_probably_text(path):
            raise SandboxError(f"{self.rel(path)} looks like a binary file")
        return path.read_text(encoding="utf-8", errors="replace")

    def read_lines(
        self, candidate: os.PathLike | str, start: int = 1, end: Optional[int] = None
    ) -> tuple[List[str], int]:
        """Return ``(lines, total_lines)`` for a 1-indexed inclusive range."""
        text = self.read_text(candidate)
        lines = text.splitlines()
        total = len(lines)
        start = max(1, int(start))
        end = total if end is None else min(total, int(end))
        if end < start:
            return [], total
        return lines[start - 1 : end], total

    # ---------------------------------------------------------------- writes
    def write_text(self, candidate: os.PathLike | str, content: str) -> Path:
        if not self.allow_write:
            raise SandboxError("writes are disabled (start with --allow-write to enable)")
        path = self.resolve(candidate)
        if path == self.root:
            raise SandboxError("refusing to write over the folder root")
        parent = self.resolve(path.parent)
        if not parent.exists():
            parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    # --------------------------------------------------------------- listing
    def stat_info(self, candidate: os.PathLike | str) -> FileInfo:
        path = self.resolve(candidate, must_exist=True)
        st = path.lstat()
        return FileInfo(
            relpath=self.rel(path),
            size=st.st_size,
            mtime=st.st_mtime,
            is_dir=stat.S_ISDIR(st.st_mode),
            is_symlink=path.is_symlink(),
        )

    def iter_dir(self, candidate: os.PathLike | str = ".") -> Iterator[Path]:
        d = self.resolve(candidate, must_exist=True)
        if not d.is_dir():
            raise SandboxError(f"{self.rel(d)} is not a directory")
        for entry in sorted(d.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
            try:
                self.resolve(entry)
            except SandboxError:
                continue  # e.g. a symlink escaping the root
            yield entry

    def walk(self, ignore: Optional["IgnoreRules"] = None) -> Iterator[Path]:
        """Depth-first walk of the root, honouring ignore rules and the jail."""
        stack: List[Path] = [self.root]
        while stack:
            current = stack.pop()
            try:
                entries = list(current.iterdir())
            except OSError:
                continue
            for entry in sorted(entries, key=lambda p: p.name.lower()):
                rel = self.rel(entry)
                try:
                    resolved = self.resolve(entry)
                except SandboxError:
                    continue
                if entry.is_dir():
                    if ignore and ignore.ignores_dir(rel, entry.name):
                        continue
                    stack.append(resolved)
                elif entry.is_file():
                    if ignore and ignore.ignores_file(rel, entry.name):
                        continue
                    yield resolved


class IgnoreRules:
    """Default skip list plus (optionally) basic ``.gitignore`` patterns."""

    def __init__(
        self,
        dirs: Iterable[str] = (),
        globs: Iterable[str] = (),
        gitignore_patterns: Iterable[str] = (),
    ) -> None:
        self.dirs = set(dirs)
        self.globs = set(globs)
        self.git_globs: List[str] = []
        self.git_dirs: List[str] = []
        self.negations: List[str] = []
        for raw in gitignore_patterns:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("!"):
                self.negations.append(line[1:].strip("/"))
                continue
            if line.endswith("/"):
                self.git_dirs.append(line.strip("/"))
            else:
                self.git_globs.append(line.lstrip("/"))

    @classmethod
    def from_sandbox(cls, sandbox: Sandbox, dirs, globs, use_gitignore: bool = True):
        patterns: List[str] = []
        if use_gitignore:
            gi = sandbox.root / ".gitignore"
            if gi.is_file() and gi.stat().st_size < 200_000:
                patterns = gi.read_text(encoding="utf-8", errors="replace").splitlines()
        return cls(dirs=dirs, globs=globs, gitignore_patterns=patterns)

    @staticmethod
    def _match(pattern: str, rel: str, name: str) -> bool:
        from fnmatch import fnmatch

        return (
            fnmatch(name, pattern)
            or fnmatch(rel, pattern)
            or fnmatch(rel, f"*/{pattern}")
            or fnmatch(rel, f"{pattern}/*")
            or fnmatch(rel, f"*/{pattern}/*")
        )

    def _negated(self, rel: str, name: str) -> bool:
        return any(self._match(p, rel, name) for p in self.negations)

    def ignores_dir(self, rel: str, name: str) -> bool:
        if name in self.dirs:
            return True
        if self._negated(rel, name):
            return False
        return any(self._match(p, rel, name) for p in self.git_dirs + self.git_globs)

    def ignores_file(self, rel: str, name: str) -> bool:
        if self._negated(rel, name):
            return False
        from fnmatch import fnmatch

        if any(fnmatch(name.lower(), p) for p in self.globs):
            return True
        return any(self._match(p, rel, name) for p in self.git_globs)
