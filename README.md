# folder-assistant

Chat with a local open-source model (via [Ollama](https://ollama.com)) about **one folder — and only that folder**. No network calls except to your own Ollama daemon, no third-party Python packages, and a hard path jail between the model and the rest of your disk.

```
python run.py                       # grant the current directory
python run.py ~/code/myproject      # grant a specific folder
python run.py . -m qwen2.5-coder:7b # skip the model picker
```

## Requirements

- Python 3.9+ (stdlib only)
- Ollama running locally: `ollama serve`
- At least one model: `ollama pull qwen2.5-coder:7b`

If you have no models installed, the picker offers to pull one for you with a progress bar.

## What happens when you start it

1. **Folder confirmation** — shows the resolved absolute path and file count, and asks you to approve it. Nothing is read before you say yes.
2. **Model picker** — lists your installed models with parameter size and quantisation, plus a short list of good candidates to pull.
3. **Index** — walks the folder, skips binaries/`node_modules`/`.git`/`.gitignore`d paths, and chunks text files with line anchors.
4. **REPL** — ask questions; the model reads files through tools and cites `path:line`.

## Two ways the model gets at your files

| Mode | How it works | Use when |
|---|---|---|
| `tools` | The model calls `read_file`, `search_text`, `search_docs`, `list_files`… and decides what to read | Model supports function calling (qwen2.5-coder, llama3.1, qwen3, mistral-nemo) |
| `retrieval` | Relevant passages are retrieved by BM25 and injected into the prompt | Small or older models with no tool support (gemma3, phi3, older llamas) |
| `auto` | Tries tools, silently falls back to retrieval if the model rejects them | Default |

Switch any time with `/mode retrieval`.

## Commands

```
/help                 command list
/files [glob]         list indexed files          /tree     folder outline
/read <path> [a] [b]  print a file / line range   /search   exact text search
/ask <question>       ranked passage search, no model call
/index                re-scan after files change  /embed    build semantic index
/model                switch model                /mode     auto|tools|retrieval
/tools                tools exposed to the model  /context  passages per turn
/stream on|off        /temp 0.2                   /write on|off
/reset                clear history               /stats    session statistics
/save                 write transcript to ~/.folder-assistant/transcripts
/quit
```

## The security model

Everything the model can touch goes through `sandbox.py`, and nothing else in the package opens a file. That one file is the whole audit surface.

- The root is resolved once with `Path.resolve(strict=True)`.
- Every candidate path is joined then **fully resolved** before validation, so `..`, `//`, and symlinks collapse first. A path that doesn't land on the root or a descendant is refused.
- Symlinks are refused by default even when they point inside (`--follow-symlinks` opts in).
- Absolute paths, `~` expansion, and null bytes are refused.
- Reads are capped per file (`--max-file-bytes`, default 400 KB) and binaries are refused after a byte sniff.
- **Writes are off unless you pass `--allow-write`**, and even then every single write shows you a preview and needs a `y`.
- No shell execution tool exists. Adding one would defeat the jail, which is why it isn't there.

The test suite (`tests/test_all.py`) contains explicit escape attempts — `../`, absolute paths, `~`, symlinks to a file outside the root, and a symlinked parent directory — and asserts each one is refused and that a secret file placed outside the folder never appears in any output.

```bash
python -m unittest discover -s tests -v     # 30 tests, no dependencies
```

Tests run entirely offline against a stub Ollama daemon in `tests/fake_ollama.py`, which also lets you develop new features without a model loaded.

## Layout

```
folder_assistant/
  config.py          settings dataclass, defaults, preference persistence
  sandbox.py         the path jail + safe file primitives   ← security surface
  indexer.py         walk / filter / chunk the folder
  retrieval.py       Retriever interface, BM25 + embedding implementations
  ollama_client.py   urllib-based Ollama client, streaming + tool calls
  tools/
    __init__.py      ToolRegistry: schema generation, dispatch, arg coercion
    fs_tools.py      the tools the model may call
  agent.py           system prompt, tool loop, retrieval fallback, history
  ui.py              folder grant, model picker, REPL
  __main__.py        argparse entry point
```

## Extending it

**Add a tool** — one decorator in `tools/fs_tools.py`, and it appears in the model's tool list, in `/tools`, and gets argument validation for free:

```python
@reg.tool(
    "count_todos",
    "Count TODO and FIXME comments across the folder.",
    {"glob": {"type": "string", "description": "Optional file filter, e.g. '*.py'"}},
)
def count_todos(glob: str = "") -> str:
    total = 0
    for rel in index.files:
        if glob and not fnmatch(rel, glob):
            continue
        total += sandbox.read_text(rel).count("TODO")
    return f"{total} TODOs"
```

Always reach files via `sandbox.read_text()` / `sandbox.walk()` — never `open()`. That's the invariant that keeps the jail meaningful.

**Add a retrieval strategy** — subclass `Retriever` (implement `fit` and `search`) and register it in `RETRIEVERS`. An embedding implementation is already there as a worked example; a reranker or an AST-aware chunker would slot in the same way.

**Natural next features**, in rough order of payoff:

- **Persistent index cache** — pickle chunks keyed by path+mtime so restarts are instant on big repos.
- **Watch mode** — re-index changed files on the fly instead of `/index`.
- **Patch-based edits** — a `propose_patch` tool emitting unified diffs, shown with colour and applied only on approval. Safer and more reviewable than whole-file writes.
- **PDF/DOCX extraction** — extend `Sandbox.is_probably_text` with an extractor table so the same tools cover documents.
- **AST chunking** — chunk Python/JS by function and class instead of fixed line windows; noticeably better retrieval on large files.
- **Multi-folder grants** — a `SandboxSet` holding several roots with namespaced paths.
- **Session resume** — reload a saved transcript into `Agent.history`.

## Notes and limits

- Preferences (model, host, mode, temperature) persist to `~/.folder-assistant/prefs.json`. The granted folder is deliberately never persisted — you re-grant every run.
- The index is in memory. Startup on a repo of a few thousand files is a second or two; a huge monorepo will be slower, and `max_index_files` (default 8,000) caps it.
- Tool-calling quality varies a lot between models. If a model loops or hallucinates paths, `/mode retrieval` is usually the better experience.
- A model with a small context window may struggle with many tool results in one turn; lower `/context` or raise `--num-ctx`.
