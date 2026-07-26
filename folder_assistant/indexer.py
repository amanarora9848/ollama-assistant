"""Walk the granted folder and turn it into line-anchored chunks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from .config import DEFAULT_IGNORE_DIRS, DEFAULT_IGNORE_GLOBS, Config
from .sandbox import IgnoreRules, Sandbox, SandboxError


@dataclass
class Chunk:
    relpath: str
    start_line: int
    end_line: int
    text: str

    @property
    def label(self) -> str:
        return f"{self.relpath}:{self.start_line}-{self.end_line}"


@dataclass
class IndexStats:
    files: int = 0
    chunks: int = 0
    bytes_read: int = 0
    skipped: int = 0
    truncated: bool = False


class FolderIndex:
    """An in-memory chunk index. Cheap to rebuild; call :meth:`build` again
    after files change (the ``/index`` REPL command does exactly that)."""

    def __init__(self, sandbox: Sandbox, config: Config) -> None:
        self.sandbox = sandbox
        self.config = config
        self.chunks: List[Chunk] = []
        self.files: List[str] = []
        self.stats = IndexStats()
        self._by_file: Dict[str, List[Chunk]] = {}

    def build(self, use_gitignore: bool = True) -> IndexStats:
        ignore = IgnoreRules.from_sandbox(
            self.sandbox, DEFAULT_IGNORE_DIRS, DEFAULT_IGNORE_GLOBS, use_gitignore
        )
        self.chunks, self.files, self._by_file = [], [], {}
        stats = IndexStats()

        for path in self.sandbox.walk(ignore=ignore):
            if stats.files >= self.config.max_index_files:
                stats.truncated = True
                break
            rel = self.sandbox.rel(path)
            try:
                if path.stat().st_size > self.config.max_file_bytes:
                    stats.skipped += 1
                    continue
                if not self.sandbox.is_probably_text(path):
                    stats.skipped += 1
                    continue
                text = self.sandbox.read_text(path)
            except (SandboxError, OSError):
                stats.skipped += 1
                continue

            stats.files += 1
            stats.bytes_read += len(text)
            self.files.append(rel)
            file_chunks = list(self._chunk_file(rel, text))
            self._by_file[rel] = file_chunks
            self.chunks.extend(file_chunks)
            stats.chunks += len(file_chunks)

        self.stats = stats
        return stats

    def _chunk_file(self, rel: str, text: str):
        lines = text.splitlines()
        if not lines:
            return
        size = max(10, self.config.chunk_lines)
        overlap = max(0, min(self.config.chunk_overlap_lines, size - 1))
        step = size - overlap
        i = 0
        while i < len(lines):
            window = lines[i : i + size]
            if any(line.strip() for line in window):
                yield Chunk(
                    relpath=rel,
                    start_line=i + 1,
                    end_line=min(len(lines), i + size),
                    text="\n".join(window),
                )
            i += step

    # ------------------------------------------------------------------ views
    def chunks_for(self, relpath: str) -> List[Chunk]:
        return self._by_file.get(relpath, [])

    def tree(self, max_entries: int = 200) -> str:
        """A compact directory outline for the system prompt."""
        if not self.files:
            return "(empty or unindexed)"
        by_dir: Dict[str, List[str]] = {}
        for rel in sorted(self.files):
            parts = rel.rsplit("/", 1)
            d = parts[0] if len(parts) == 2 else "."
            by_dir.setdefault(d, []).append(parts[-1])

        out: List[str] = []
        shown = 0
        for d in sorted(by_dir):
            names = sorted(by_dir[d])
            out.append(f"{d}/" if d != "." else "./")
            for n in names:
                if shown >= max_entries:
                    out.append(f"  ... (+{len(self.files) - shown} more files)")
                    return "\n".join(out)
                out.append(f"  {n}")
                shown += 1
        return "\n".join(out)

    def summary(self) -> str:
        s = self.stats
        note = " (truncated)" if s.truncated else ""
        return (
            f"{s.files} files indexed, {s.chunks} chunks, "
            f"{s.bytes_read / 1024:.0f} KiB text, {s.skipped} skipped{note}"
        )
