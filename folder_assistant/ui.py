"""Interactive terminal UI: model picker and the chat REPL."""

from __future__ import annotations

import datetime as dt
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

from .agent import Agent
from .config import (
    MODES, SUGGESTED_MODELS, TRANSCRIPT_DIR, Config,
)
from .indexer import FolderIndex
from .ollama_client import OllamaClient, OllamaError, OllamaNotRunning
from .retrieval import EmbeddingRetriever, KeywordRetriever, Retriever
from .sandbox import Sandbox, SandboxError
from .tools.fs_tools import build_registry


# --------------------------------------------------------------------- colours
class C:
    enabled = True

    @classmethod
    def _w(cls, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if cls.enabled else text

    @classmethod
    def dim(cls, t):    return cls._w("2", t)
    @classmethod
    def bold(cls, t):   return cls._w("1", t)
    @classmethod
    def cyan(cls, t):   return cls._w("36", t)
    @classmethod
    def green(cls, t):  return cls._w("32", t)
    @classmethod
    def yellow(cls, t): return cls._w("33", t)
    @classmethod
    def red(cls, t):    return cls._w("31", t)
    @classmethod
    def blue(cls, t):   return cls._w("34", t)


def setup_color(enabled: bool) -> None:
    C.enabled = bool(enabled) and sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def human_size(n: Optional[int]) -> str:
    if not n:
        return "?"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024.0
    return "?"


def prompt(text: str, default: str = "") -> str:
    try:
        answer = input(text).strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return default
    return answer or default


def confirm_yes(text: str, default: bool = False) -> bool:
    suffix = " [Y/n] " if default else " [y/N] "
    answer = prompt(text + suffix).lower()
    if not answer:
        return default
    return answer in {"y", "yes"}


# ---------------------------------------------------------------- folder grant
def choose_folder(initial: Optional[str], assume_yes: bool = False) -> Path:
    candidate = Path(initial).expanduser() if initial else Path.cwd()
    while True:
        try:
            resolved = candidate.resolve(strict=True)
        except OSError:
            print(C.red(f"  Not found: {candidate}"))
            nxt = prompt("  Folder to grant access to: ")
            if not nxt:
                raise SystemExit("No folder selected.")
            candidate = Path(nxt).expanduser()
            continue
        if not resolved.is_dir():
            print(C.red(f"  Not a directory: {resolved}"))
            candidate = Path(prompt("  Folder to grant access to: ") or ".").expanduser()
            continue

        n_files = sum(1 for _ in resolved.rglob("*") if _.is_file()) if _small(resolved) else -1
        count = f"{n_files} files" if n_files >= 0 else "large tree"
        print()
        print(C.bold("  Folder to grant:  ") + str(resolved))
        print(C.dim(f"  Contents:         {count}"))
        print(C.dim("  The assistant will be able to read this folder and nothing else."))
        if assume_yes or confirm_yes("  Grant access to this folder?", default=True):
            return resolved
        nxt = prompt("  Different folder (blank to abort): ")
        if not nxt:
            raise SystemExit("Aborted.")
        candidate = Path(nxt).expanduser()


def _small(path: Path, limit: int = 20_000) -> bool:
    count = 0
    for _ in path.rglob("*"):
        count += 1
        if count > limit:
            return False
    return True


# ----------------------------------------------------------------- model picker
def choose_model(client: OllamaClient, preselected: Optional[str]) -> str:
    try:
        models = client.list_models()
    except OllamaNotRunning as exc:
        print(C.red(f"\n  {exc}\n"))
        raise SystemExit(1)

    installed = [m.get("name") or m.get("model", "") for m in models]
    if preselected:
        if preselected in installed or ":" in preselected:
            return preselected
        matches = [m for m in installed if m.startswith(preselected + ":")]
        if matches:
            return matches[0]
        print(C.yellow(f"  '{preselected}' is not installed locally."))

    print()
    print(C.bold("  Local Ollama models"))
    if models:
        for i, m in enumerate(models, 1):
            name = m.get("name") or m.get("model", "?")
            details = m.get("details") or {}
            params = details.get("parameter_size", "")
            quant = details.get("quantization_level", "")
            size = human_size(m.get("size"))
            bits = " · ".join(x for x in (params, quant, size) if x)
            print(f"   {i:>2}. {C.cyan(name)}  {C.dim(bits)}")
    else:
        print(C.dim("   (none installed)"))

    print()
    print(C.dim("  Or pull one:"))
    offset = len(models)
    for j, (name, desc) in enumerate(SUGGESTED_MODELS, offset + 1):
        marker = C.dim("(installed)") if name in installed else ""
        print(f"   {j:>2}. {C.blue('pull ' + name)}  {C.dim(desc)} {marker}")

    print()
    while True:
        choice = prompt("  Model number (or type a model name): ")
        if not choice:
            if models:
                return models[0].get("name") or models[0].get("model")
            continue
        if choice.isdigit():
            idx = int(choice)
            if 1 <= idx <= offset:
                return models[idx - 1].get("name") or models[idx - 1].get("model")
            if offset < idx <= offset + len(SUGGESTED_MODELS):
                name = SUGGESTED_MODELS[idx - offset - 1][0]
                if name in installed or pull_model(client, name):
                    return name
                continue
            print(C.red("  Out of range."))
            continue
        return choice


def pull_model(client: OllamaClient, name: str) -> bool:
    print(C.dim(f"  Pulling {name} — this can take a while..."))
    last = ""
    try:
        for event in client.pull(name):
            if event.get("error"):
                print(C.red(f"\n  Pull failed: {event['error']}"))
                return False
            status = event.get("status", "")
            total, done = event.get("total"), event.get("completed")
            if total and done:
                pct = 100 * done / total
                line = f"  {status}: {pct:5.1f}% ({human_size(done)}/{human_size(total)})"
            else:
                line = f"  {status}"
            if line != last:
                print("\r" + line.ljust(70), end="", flush=True)
                last = line
        print("\r" + C.green(f"  Pulled {name}").ljust(70))
        return True
    except OllamaError as exc:
        print(C.red(f"\n  Pull failed: {exc}"))
        return False
    except KeyboardInterrupt:
        print(C.yellow("\n  Pull cancelled."))
        return False


# ------------------------------------------------------------------- the REPL
HELP = """
  Commands
    /help                 this list
    /files [glob]         list indexed files
    /tree                 folder outline
    /read <path> [a] [b]  print a file (optionally a line range)
    /search <text>        exact text search across the folder
    /ask <question>       ranked passage search, no model call
    /index                re-scan the folder (after files change)
    /embed [model]        build semantic index with an embedding model
    /model                switch model
    /mode [auto|tools|retrieval]
    /tools                list tools exposed to the model
    /context [n]          how many passages to inject in retrieval mode
    /stream on|off        toggle token streaming
    /temp <float>         sampling temperature
    /write on|off         toggle write access for this session
    /reset                clear conversation history
    /stats                session + index statistics
    /save                 save the transcript to ~/.folder-assistant/transcripts
    /root                 show the granted folder
    /quit                 exit
  Anything else is sent to the model.
"""


class Session:
    def __init__(self, config: Config) -> None:
        self.config = config
        setup_color(config.color)
        self.client = OllamaClient(config.host, timeout=config.request_timeout)
        self.sandbox = Sandbox(
            config.root,
            max_file_bytes=config.max_file_bytes,
            allow_write=config.allow_write,
            follow_symlinks=config.follow_symlinks,
        )
        self.index = FolderIndex(self.sandbox, config)
        self.retriever: Retriever = KeywordRetriever()
        self.registry = None  # type: ignore[assignment]
        self.agent: Optional[Agent] = None
        self.started = time.time()

    # ------------------------------------------------------------------ setup
    def build(self) -> None:
        print(C.dim("  Indexing folder..."))
        t0 = time.time()
        self.index.build()
        self.retriever.fit(self.index)
        print(C.green(f"  {self.index.summary()} in {time.time() - t0:.1f}s"))

        if self.config.embed_model:
            self._build_embeddings(self.config.embed_model)

        self.registry = build_registry(
            self.sandbox, self.index, self.retriever, self.config, confirm=self._confirm_write
        )
        self.agent = Agent(
            self.client, self.config, self.sandbox, self.index, self.retriever, self.registry
        )
        supports = self.client.supports_tools(self.config.model)
        if supports is False and self.config.mode == "auto":
            self.agent.set_mode("retrieval")
            print(C.dim("  Model reports no tool support — using retrieval mode."))

    def _rebuild_tools(self) -> None:
        self.registry = build_registry(
            self.sandbox, self.index, self.retriever, self.config, confirm=self._confirm_write
        )
        if self.agent:
            self.agent.registry = self.registry
            self.agent.retriever = self.retriever

    def _build_embeddings(self, model: str) -> None:
        print(C.dim(f"  Embedding {len(self.index.chunks)} chunks with {model}..."))

        def progress(done: int, total: int) -> None:
            print(f"\r  {done}/{total} chunks".ljust(40), end="", flush=True)

        retriever = EmbeddingRetriever(self.client, model)
        retriever.fit(self.index, progress=progress)
        print()
        if retriever.vectors:
            self.retriever = retriever
            self.config.embed_model = model
            print(C.green(f"  Semantic index ready ({len(retriever.vectors)} vectors)."))
        else:
            print(C.yellow(f"  Embedding failed with {model}; keeping keyword search."))
        self._rebuild_tools()

    def _confirm_write(self, relpath: str, preview: str) -> bool:
        print()
        print(C.yellow(f"  The model wants to write to {relpath}:"))
        print(C.dim("  " + "\n  ".join(preview.splitlines()[:30])))
        return confirm_yes(C.yellow("  Allow this write?"), default=False)

    # ------------------------------------------------------------------- loop
    def run(self) -> None:
        assert self.agent
        self.banner()
        while True:
            try:
                line = input(C.bold("\nyou › ")).strip()
            except (EOFError, KeyboardInterrupt):
                print("\n" + C.dim("  bye"))
                return
            if not line:
                continue
            if line.startswith("/"):
                if self.command(line):
                    return
                continue
            self.turn(line)

    def banner(self) -> None:
        print()
        print(C.bold("  folder-assistant") + C.dim("  ·  local, sandboxed, Ollama-backed"))
        print(C.dim(f"  folder : {self.sandbox.root}"))
        print(C.dim(f"  model  : {self.config.model}   mode: {self.agent.config.mode}"
                    f"   writes: {'on' if self.config.allow_write else 'off'}"))
        print(C.dim("  /help for commands, /quit to exit"))

    def turn(self, text: str) -> None:
        assert self.agent
        print(C.cyan(f"\n{self.config.model} › "), end="", flush=True)
        streamed = {"any": False}

        def on_text(piece: str) -> None:
            streamed["any"] = True
            print(piece, end="", flush=True)

        def on_tool(name: str, args: dict) -> None:
            shown = {k: (v[:60] + "…" if isinstance(v, str) and len(v) > 60 else v)
                     for k, v in args.items()}
            print(C.dim(f"\n  ⚙ {name}({', '.join(f'{k}={v!r}' for k, v in shown.items())})"))

        def on_tool_result(name: str, result: str) -> None:
            first = result.splitlines()[0][:100] if result else ""
            lines = len(result.splitlines())
            print(C.dim(f"    ↳ {lines} lines · {first}"))

        def on_notice(msg: str) -> None:
            print(C.yellow(f"\n  {msg}"))

        try:
            result = self.agent.ask(
                text, on_text=on_text, on_tool=on_tool,
                on_tool_result=on_tool_result, on_notice=on_notice,
            )
        except OllamaNotRunning as exc:
            print(C.red(f"\n  {exc}"))
            return
        except OllamaError as exc:
            print(C.red(f"\n  Ollama error: {exc}"))
            return
        except KeyboardInterrupt:
            print(C.yellow("\n  (interrupted)"))
            return

        if not streamed["any"] and result.text:
            print(result.text, end="")
        print()
        bits = []
        if result.used_context:
            bits.append("context: " + ", ".join(result.used_context[:4]))
        if result.tool_calls:
            bits.append(f"{len(result.tool_calls)} tool call(s)")
        if result.meta.get("eval_count"):
            dur = (result.meta.get("eval_duration") or 0) / 1e9
            rate = result.meta["eval_count"] / dur if dur else 0
            bits.append(f"{result.meta['eval_count']} tok @ {rate:.0f} tok/s")
        if bits:
            print(C.dim("  " + "  ·  ".join(bits)))

    # --------------------------------------------------------------- commands
    def command(self, line: str) -> bool:
        """Returns True when the session should end."""
        parts = line.split()
        cmd, args = parts[0].lower(), parts[1:]
        rest = line[len(parts[0]):].strip()
        assert self.agent

        if cmd in ("/quit", "/exit", "/q"):
            print(C.dim("  bye"))
            return True

        if cmd == "/help":
            print(HELP)

        elif cmd == "/root":
            print(f"  {self.sandbox.root}")

        elif cmd == "/files":
            glob = args[0] if args else ""
            from fnmatch import fnmatch
            files = [f for f in self.index.files
                     if not glob or fnmatch(f, glob) or fnmatch(f.rsplit('/', 1)[-1], glob)]
            for f in files[:400]:
                print(f"  {f}")
            print(C.dim(f"  {len(files)} file(s)"))

        elif cmd == "/tree":
            print(self.index.tree(max_entries=400))

        elif cmd == "/read":
            if not args:
                print(C.yellow("  usage: /read <path> [start] [end]"))
            else:
                try:
                    start = int(args[1]) if len(args) > 1 else 1
                    end = int(args[2]) if len(args) > 2 else None
                    lines, total = self.sandbox.read_lines(args[0], start, end)
                    for i, l in enumerate(lines, start):
                        print(f"  {i:>5}| {l}")
                    print(C.dim(f"  {args[0]} — {total} lines total"))
                except (SandboxError, ValueError) as exc:
                    print(C.red(f"  {exc}"))

        elif cmd == "/search":
            if not rest:
                print(C.yellow("  usage: /search <text>"))
            else:
                print(self.registry.call("search_text", {"query": rest}))

        elif cmd == "/ask":
            if not rest:
                print(C.yellow("  usage: /ask <question>"))
            else:
                for chunk, score in self.retriever.search(rest, self.config.context_chunks):
                    print(C.cyan(f"  {chunk.label}") + C.dim(f"  ({score:.2f})"))
                    for l in chunk.text.splitlines()[:4]:
                        print(C.dim(f"      {l[:110]}"))

        elif cmd == "/index":
            t0 = time.time()
            self.index.build()
            self.retriever = KeywordRetriever()
            self.retriever.fit(self.index)
            if self.config.embed_model:
                self._build_embeddings(self.config.embed_model)
            else:
                self._rebuild_tools()
            print(C.green(f"  {self.index.summary()} in {time.time() - t0:.1f}s"))

        elif cmd == "/embed":
            model = args[0] if args else prompt("  embedding model [nomic-embed-text]: ",
                                               "nomic-embed-text")
            self._build_embeddings(model)

        elif cmd == "/model":
            new = choose_model(self.client, args[0] if args else None)
            self.config.model = new
            self.config.save_prefs()
            supports = self.client.supports_tools(new)
            if supports is False:
                self.agent.set_mode("retrieval")
                print(C.dim("  No tool support; mode set to retrieval."))
            elif self.config.mode == "auto":
                self.agent.set_mode("auto")
            print(C.green(f"  model: {new}"))

        elif cmd == "/mode":
            if not args:
                print(f"  mode: {self.config.mode}  (options: {', '.join(MODES)})")
            elif args[0] in MODES:
                self.agent.set_mode(args[0])
                self.config.save_prefs()
                print(C.green(f"  mode: {args[0]}"))
            else:
                print(C.yellow(f"  options: {', '.join(MODES)}"))

        elif cmd == "/tools":
            print(self.registry.describe())

        elif cmd == "/context":
            if args and args[0].isdigit():
                self.config.context_chunks = max(1, min(int(args[0]), 30))
            print(f"  context passages: {self.config.context_chunks}")

        elif cmd == "/stream":
            if args:
                self.config.stream = args[0].lower() in {"on", "true", "1", "yes"}
                self.config.save_prefs()
            print(f"  streaming: {'on' if self.config.stream else 'off'}")

        elif cmd == "/temp":
            if args:
                try:
                    self.config.temperature = max(0.0, min(2.0, float(args[0])))
                    self.config.save_prefs()
                except ValueError:
                    print(C.yellow("  usage: /temp 0.2"))
            print(f"  temperature: {self.config.temperature}")

        elif cmd == "/write":
            if args and args[0].lower() in {"on", "off"}:
                want = args[0].lower() == "on"
                if want and not confirm_yes(
                    C.yellow("  Allow the model to propose file writes in this folder?"),
                    default=False,
                ):
                    want = False
                self.config.allow_write = want
                self.sandbox.allow_write = want
                self._rebuild_tools()
            print(f"  writes: {'on' if self.config.allow_write else 'off'}")

        elif cmd == "/reset":
            self.agent.reset()
            print(C.green("  history cleared"))

        elif cmd == "/stats":
            self.stats()

        elif cmd == "/save":
            self.save_transcript()

        else:
            print(C.yellow(f"  unknown command {cmd} — /help"))
        return False

    def stats(self) -> None:
        assert self.agent
        mins = (time.time() - self.started) / 60
        tool_counts: Dict[str, int] = {}
        for entry in self.registry.call_log:
            tool_counts[entry["tool"]] = tool_counts.get(entry["tool"], 0) + 1
        print(f"  folder      {self.sandbox.root}")
        print(f"  index       {self.index.summary()}")
        print(f"  retriever   {self.retriever.name}"
              + (f" ({self.config.embed_model})" if self.config.embed_model else ""))
        print(f"  model       {self.config.model}   mode {self.config.mode}"
              f"   temp {self.config.temperature}")
        print(f"  messages    {len(self.agent.history)}   session {mins:.1f} min")
        if tool_counts:
            print("  tool calls  " + ", ".join(f"{k}×{v}" for k, v in tool_counts.items()))

    def save_transcript(self) -> None:
        assert self.agent
        try:
            TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
            stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
            path = TRANSCRIPT_DIR / f"{self.sandbox.root.name}-{stamp}.md"
            path.write_text(self.agent.transcript(), encoding="utf-8")
            print(C.green(f"  saved {path}"))
        except OSError as exc:
            print(C.red(f"  could not save: {exc}"))
