"""Settings, defaults, and lightweight preference persistence."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

APP_NAME = "folder-assistant"

#: Where we keep user preferences and saved transcripts. This is *outside* the
#: sandbox on purpose: it is the app's own state, never the model's to touch.
APP_DIR = Path(os.environ.get("FOLDER_ASSISTANT_HOME", Path.home() / ".folder-assistant"))
PREFS_PATH = APP_DIR / "prefs.json"
TRANSCRIPT_DIR = APP_DIR / "transcripts"


def normalize_host(host: str) -> str:
    host = (host or "").strip().rstrip("/")
    if not host:
        host = "127.0.0.1:11434"
    if not host.startswith(("http://", "https://")):
        host = "http://" + host
    return host


DEFAULT_HOST = normalize_host(os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"))

# Extensions treated as readable text. Anything else is skipped by the indexer
# and refused by read_file unless it sniffs as text.
TEXT_EXTENSIONS = {
    ".py", ".pyi", ".ipynb", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs",
    ".java", ".kt", ".scala", ".go", ".rs", ".rb", ".php", ".pl", ".lua",
    ".c", ".h", ".cc", ".cpp", ".hpp", ".cs", ".m", ".mm", ".swift", ".zig",
    ".sh", ".bash", ".zsh", ".fish", ".ps1", ".bat",
    ".sql", ".r", ".jl", ".dart", ".ex", ".exs", ".erl", ".hs", ".clj",
    ".html", ".htm", ".css", ".scss", ".sass", ".less", ".vue", ".svelte",
    ".json", ".jsonl", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf",
    ".env", ".properties", ".gradle", ".tf", ".tfvars",
    ".md", ".markdown", ".rst", ".txt", ".text", ".org", ".adoc", ".tex",
    ".csv", ".tsv", ".xml", ".svg", ".graphql", ".proto", ".dockerfile",
    ".gitignore", ".gitattributes", ".editorconfig", ".makefile", ".mk",
    ".log", ".diff", ".patch",
}

# Filenames without a useful extension that are still text.
TEXT_FILENAMES = {
    "Dockerfile", "Makefile", "Justfile", "Procfile", "LICENSE", "NOTICE",
    "README", "CHANGELOG", "AUTHORS", "CODEOWNERS", "Rakefile", "Gemfile",
    "Pipfile", "requirements.txt", ".env.example",
}

DEFAULT_IGNORE_DIRS = {
    ".git", ".hg", ".svn", "node_modules", "__pycache__", ".mypy_cache",
    ".pytest_cache", ".ruff_cache", ".tox", ".venv", "venv", "env",
    "dist", "build", ".next", ".nuxt", ".parcel-cache", "target",
    ".idea", ".vscode", ".gradle", ".terraform", "vendor", ".cache",
    ".DS_Store", "site-packages", ".ollama",
}

DEFAULT_IGNORE_GLOBS = {
    "*.min.js", "*.min.css", "*.map", "*.lock", "*.pyc", "*.pyo", "*.so",
    "*.dylib", "*.dll", "*.class", "*.jar", "*.o", "*.a", "*.bin", "*.exe",
    "*.zip", "*.tar", "*.gz", "*.bz2", "*.xz", "*.7z", "*.rar",
    "*.png", "*.jpg", "*.jpeg", "*.gif", "*.webp", "*.ico", "*.pdf",
    "*.mp3", "*.mp4", "*.mov", "*.avi", "*.wav", "*.ttf", "*.woff*",
    "*.sqlite", "*.db", "*.parquet", "*.npy", "*.pkl", "*.pt", "*.gguf",
}

# Shown when no models are installed locally, so the picker is still useful.
SUGGESTED_MODELS = [
    ("qwen2.5-coder:7b", "Strong code assistant, supports tool calling (~4.7 GB)"),
    ("llama3.1:8b", "Solid generalist, supports tool calling (~4.7 GB)"),
    ("qwen3:8b", "Recent generalist with reasoning, tool calling (~5 GB)"),
    ("mistral-nemo:12b", "Good long-context generalist, tool calling (~7 GB)"),
    ("gemma3:4b", "Lightweight; no tool calling, use retrieval mode (~3 GB)"),
    ("nomic-embed-text", "Embedding model, optional for semantic search (~0.3 GB)"),
]

MODES = ("auto", "tools", "retrieval")


@dataclass
class Config:
    """Everything the runtime needs. One object, easy to extend."""

    root: Path
    model: Optional[str] = None
    host: str = DEFAULT_HOST
    mode: str = "auto"                  # auto | tools | retrieval

    # Safety
    allow_write: bool = False           # opt-in, and still confirmed per write
    confirm_writes: bool = True
    max_file_bytes: int = 400_000       # per-file read ceiling
    max_index_files: int = 8_000
    follow_symlinks: bool = False       # symlinks are resolved and re-checked

    # Indexing / retrieval
    chunk_lines: int = 60
    chunk_overlap_lines: int = 10
    context_chunks: int = 8
    auto_context: bool = True           # inject retrieved snippets each turn
    embed_model: Optional[str] = None   # e.g. "nomic-embed-text" for semantic search

    # Generation
    stream: bool = True
    temperature: float = 0.2
    num_ctx: Optional[int] = None       # None = let Ollama decide
    history_turns: int = 14
    max_tool_iterations: int = 6
    request_timeout: int = 600

    # UI
    color: bool = True
    extra: Dict[str, Any] = field(default_factory=dict)  # room for future features

    def __post_init__(self) -> None:
        self.root = Path(self.root).expanduser()
        self.host = normalize_host(self.host)
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")

    # -- preference persistence (user-level only, never the folder path) ----
    PREF_KEYS = ("model", "host", "mode", "embed_model", "stream", "temperature", "color")

    def save_prefs(self) -> None:
        try:
            APP_DIR.mkdir(parents=True, exist_ok=True)
            data = {k: getattr(self, k) for k in self.PREF_KEYS}
            PREFS_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except OSError:
            pass  # preferences are a convenience, never fatal

    @classmethod
    def load_prefs(cls) -> Dict[str, Any]:
        try:
            data = json.loads(PREFS_PATH.read_text(encoding="utf-8"))
            return {k: v for k, v in data.items() if k in cls.PREF_KEYS}
        except (OSError, ValueError):
            return {}

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["root"] = str(self.root)
        return d
