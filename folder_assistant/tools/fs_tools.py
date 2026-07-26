"""The tools the model may call. Every one goes through the sandbox."""

from __future__ import annotations

import re
from fnmatch import fnmatch
from typing import Callable, List, Optional

from ..config import Config
from ..indexer import FolderIndex
from ..retrieval import Retriever
from ..sandbox import Sandbox, SandboxError
from . import ToolRegistry


def build_registry(
    sandbox: Sandbox,
    index: FolderIndex,
    retriever: Retriever,
    config: Config,
    confirm: Optional[Callable[[str, str], bool]] = None,
) -> ToolRegistry:
    """Assemble the tool registry for one session.

    ``confirm(path, preview)`` is called before any write and must return True
    for the write to proceed.
    """
    reg = ToolRegistry()

    # ------------------------------------------------------------------ list
    @reg.tool(
        "list_files",
        "List files and directories inside the granted folder. Use this first "
        "to orient yourself. Paths are always relative to the folder root.",
        {
            "subdir": {"type": "string", "description": "Subdirectory to list, '.' for root"},
            "pattern": {"type": "string", "description": "Optional glob filter, e.g. '*.py'"},
            "recursive": {"type": "boolean", "description": "Recurse into subdirectories"},
            "limit": {"type": "integer", "description": "Max entries to return (default 200)"},
        },
    )
    def list_files(subdir: str = ".", pattern: str = "", recursive: bool = False,
                   limit: int = 200) -> str:
        limit = max(1, min(int(limit or 200), 2000))
        rows: List[str] = []
        if recursive:
            base = sandbox.rel(sandbox.resolve(subdir, must_exist=True))
            prefix = "" if base == "." else base + "/"
            candidates = [f for f in index.files if f.startswith(prefix)]
            for rel in candidates:
                name = rel.rsplit("/", 1)[-1]
                if pattern and not (fnmatch(name, pattern) or fnmatch(rel, pattern)):
                    continue
                rows.append(rel)
                if len(rows) >= limit:
                    rows.append("... (truncated)")
                    break
            if not candidates:
                rows.append("(nothing indexed under that path — try recursive=false)")
        else:
            for entry in sandbox.iter_dir(subdir):
                name = entry.name
                if pattern and not fnmatch(name, pattern):
                    continue
                if entry.is_dir():
                    rows.append(f"{sandbox.rel(entry)}/")
                else:
                    try:
                        size = entry.stat().st_size
                        rows.append(f"{sandbox.rel(entry)}  ({size:,} bytes)")
                    except OSError:
                        rows.append(sandbox.rel(entry))
                if len(rows) >= limit:
                    rows.append("... (truncated)")
                    break
        return "\n".join(rows) if rows else "(no matching entries)"

    # ------------------------------------------------------------------ read
    @reg.tool(
        "read_file",
        "Read a text file from the folder. Output is line-numbered so you can "
        "cite exact locations. For large files pass start_line/end_line.",
        {
            "path": {"type": "string", "description": "File path relative to the folder root"},
            "start_line": {"type": "integer", "description": "First line, 1-indexed"},
            "end_line": {"type": "integer", "description": "Last line, inclusive"},
        },
        required=["path"],
    )
    def read_file(path: str, start_line: int = 1, end_line: Optional[int] = None) -> str:
        if end_line is None:
            end_line = int(start_line) + 600
        lines, total = sandbox.read_lines(path, start_line, end_line)
        if not lines:
            return f"{sandbox.rel(sandbox.resolve(path))} has {total} lines; range is empty."
        width = len(str(start_line + len(lines) - 1))
        body = "\n".join(
            f"{i:>{width}}| {line}" for i, line in enumerate(lines, start=int(start_line))
        )
        header = f"{path} (lines {start_line}-{start_line + len(lines) - 1} of {total})"
        return f"{header}\n{body}"

    # ---------------------------------------------------------------- search
    @reg.tool(
        "search_text",
        "Search file contents for a literal string or regex. Returns "
        "path:line matches with surrounding context. Best for finding exact "
        "identifiers, imports, or config keys.",
        {
            "query": {"type": "string", "description": "Literal text or regex to find"},
            "regex": {"type": "boolean", "description": "Treat query as a regex"},
            "glob": {"type": "string", "description": "Restrict to files matching a glob"},
            "case_sensitive": {"type": "boolean"},
            "max_results": {"type": "integer", "description": "Default 40"},
        },
        required=["query"],
    )
    def search_text(query: str, regex: bool = False, glob: str = "",
                    case_sensitive: bool = False, max_results: int = 40) -> str:
        max_results = max(1, min(int(max_results or 40), 300))
        flags = 0 if case_sensitive else re.IGNORECASE
        try:
            needle = re.compile(query if regex else re.escape(query), flags)
        except re.error as exc:
            return f"ERROR: invalid regex: {exc}"

        hits: List[str] = []
        for rel in index.files:
            if glob and not (fnmatch(rel, glob) or fnmatch(rel.rsplit("/", 1)[-1], glob)):
                continue
            try:
                text = sandbox.read_text(rel)
            except (SandboxError, OSError):
                continue
            for lineno, line in enumerate(text.splitlines(), 1):
                if needle.search(line):
                    hits.append(f"{rel}:{lineno}: {line.strip()[:240]}")
                    if len(hits) >= max_results:
                        hits.append("... (more matches suppressed)")
                        return "\n".join(hits)
        return "\n".join(hits) if hits else f"No matches for {query!r}."

    @reg.tool(
        "search_docs",
        "Semantic/ranked search over the whole folder. Use this when you do "
        "not know which file holds the answer — describe what you are looking "
        "for in words and you get back the most relevant passages.",
        {
            "question": {"type": "string", "description": "What you are looking for"},
            "k": {"type": "integer", "description": "Number of passages (default 6)"},
        },
        required=["question"],
    )
    def search_docs(question: str, k: int = 6) -> str:
        k = max(1, min(int(k or 6), 20))
        results = retriever.search(question, k)
        if not results:
            return "No relevant passages found. Try list_files or search_text."
        out = []
        for chunk, score in results:
            out.append(f"--- {chunk.label} (relevance {score:.2f}) ---\n{chunk.text}")
        return "\n\n".join(out)

    @reg.tool(
        "find_files",
        "Find files by name pattern across the whole folder, e.g. '*test*.py'.",
        {
            "pattern": {"type": "string", "description": "Glob pattern on the file name or path"},
            "limit": {"type": "integer"},
        },
        required=["pattern"],
    )
    def find_files(pattern: str, limit: int = 100) -> str:
        limit = max(1, min(int(limit or 100), 1000))
        matches = [
            rel for rel in index.files
            if fnmatch(rel.rsplit("/", 1)[-1], pattern) or fnmatch(rel, pattern)
        ][:limit]
        return "\n".join(matches) if matches else f"No files matching {pattern!r}."

    @reg.tool(
        "file_info",
        "Size, line count, and modification time for one file or directory.",
        {"path": {"type": "string"}},
        required=["path"],
    )
    def file_info(path: str) -> str:
        import datetime as _dt

        info = sandbox.stat_info(path)
        when = _dt.datetime.fromtimestamp(info.mtime).strftime("%Y-%m-%d %H:%M")
        kind = "directory" if info.is_dir else "file"
        extra = ""
        if not info.is_dir:
            try:
                _, total = sandbox.read_lines(path, 1, 1)
                extra = f", {total} lines"
            except SandboxError:
                extra = ", binary or unreadable"
        return f"{info.relpath}: {kind}, {info.size:,} bytes{extra}, modified {when}"

    @reg.tool(
        "folder_overview",
        "A directory outline plus index statistics for the granted folder.",
        {"max_entries": {"type": "integer"}},
    )
    def folder_overview(max_entries: int = 150) -> str:
        return f"{index.summary()}\n\n{index.tree(max_entries=int(max_entries or 150))}"

    # ----------------------------------------------------------------- write
    if config.allow_write and sandbox.allow_write:
        @reg.tool(
            "write_file",
            "Create or overwrite a text file inside the folder. The user is "
            "asked to approve every write, so explain what you are writing.",
            {
                "path": {"type": "string", "description": "Target path inside the folder"},
                "content": {"type": "string", "description": "Full new file contents"},
            },
            required=["path", "content"],
            dangerous=True,
        )
        def write_file(path: str, content: str) -> str:
            target = sandbox.resolve(path)
            preview = content if len(content) < 1200 else content[:1200] + "\n... (truncated)"
            if config.confirm_writes and confirm and not confirm(sandbox.rel(target), preview):
                return "Write declined by the user. Do not retry without asking first."
            written = sandbox.write_text(path, content)
            index_note = ""
            rel = sandbox.rel(written)
            if rel not in index.files:
                index_note = " (run /index to pick it up in search)"
            return f"Wrote {len(content):,} bytes to {rel}{index_note}"

    return reg
