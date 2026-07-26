"""CLI entry point: ``python -m folder_assistant [folder] [options]``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .config import DEFAULT_HOST, MODES, Config, normalize_host
from .ollama_client import OllamaError, OllamaNotRunning
from .sandbox import SandboxError
from .ui import C, Session, choose_folder, choose_model, setup_color


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="folder-assistant",
        description="Chat with a local Ollama model about one folder — and only that folder.",
    )
    p.add_argument("folder", nargs="?", default=None,
                   help="folder to grant access to (default: current directory)")
    p.add_argument("-m", "--model", help="Ollama model name, e.g. qwen2.5-coder:7b")
    p.add_argument("--host", default=None, help=f"Ollama host (default {DEFAULT_HOST})")
    p.add_argument("--mode", choices=MODES, default=None,
                   help="auto (default), tools, or retrieval")
    p.add_argument("--embed-model", default=None,
                   help="embedding model for semantic search, e.g. nomic-embed-text")
    p.add_argument("--allow-write", action="store_true",
                   help="let the model propose writes (each one still needs approval)")
    p.add_argument("--follow-symlinks", action="store_true",
                   help="follow symlinks that stay inside the folder")
    p.add_argument("--max-file-bytes", type=int, default=None, help="per-file read ceiling")
    p.add_argument("--context", type=int, default=None,
                   help="passages injected per turn in retrieval mode")
    p.add_argument("--temp", type=float, default=None, help="sampling temperature")
    p.add_argument("--num-ctx", type=int, default=None, help="model context window override")
    p.add_argument("--no-stream", action="store_true", help="disable token streaming")
    p.add_argument("--no-color", action="store_true", help="disable ANSI colour")
    p.add_argument("-y", "--yes", action="store_true", help="skip the folder confirmation")
    p.add_argument("-q", "--query", action="append", default=None,
                   help="ask one question and exit (repeatable)")
    p.add_argument("--version", action="version", version=f"folder-assistant {__version__}")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    prefs = Config.load_prefs()
    setup_color(not args.no_color and prefs.get("color", True))

    try:
        root = choose_folder(args.folder, assume_yes=args.yes or bool(args.query))
    except SystemExit as exc:
        print(C.dim(f"  {exc}"))
        return 1

    config = Config(
        root=root,
        model=args.model or prefs.get("model"),
        host=normalize_host(args.host or prefs.get("host") or DEFAULT_HOST),
        mode=args.mode or prefs.get("mode") or "auto",
        embed_model=args.embed_model or prefs.get("embed_model"),
        allow_write=args.allow_write,
        follow_symlinks=args.follow_symlinks,
        stream=not args.no_stream and prefs.get("stream", True),
        color=not args.no_color and prefs.get("color", True),
    )
    if args.max_file_bytes:
        config.max_file_bytes = args.max_file_bytes
    if args.context:
        config.context_chunks = args.context
    if args.temp is not None:
        config.temperature = args.temp
    if args.num_ctx:
        config.num_ctx = args.num_ctx

    try:
        session = Session(config)
    except SandboxError as exc:
        print(C.red(f"  {exc}"))
        return 1

    if not session.client.is_up():
        print(C.red(f"\n  Cannot reach Ollama at {config.host}."))
        print(C.dim("  Start it with:  ollama serve      (install: https://ollama.com)"))
        return 1

    try:
        config.model = choose_model(session.client, config.model)
    except (SystemExit, OllamaError) as exc:
        print(C.red(f"  {exc}"))
        return 1
    config.save_prefs()

    try:
        session.build()
    except (SandboxError, OllamaError) as exc:
        print(C.red(f"  {exc}"))
        return 1

    if args.query:
        for question in args.query:
            print(C.bold(f"\nyou › {question}"))
            session.turn(question)
        return 0

    try:
        session.run()
    except OllamaNotRunning as exc:
        print(C.red(f"\n  {exc}"))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
