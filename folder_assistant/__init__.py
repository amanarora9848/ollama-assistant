"""folder_assistant — a sandboxed, local-only code/document assistant backed by Ollama.

The design goal is a hard boundary: every filesystem operation the model can
trigger goes through :class:`folder_assistant.sandbox.Sandbox`, which resolves
symlinks and refuses anything that lands outside the granted root.

Layers (each replaceable on its own):
    config          settings + persisted user preferences
    sandbox         the path jail and safe file primitives
    indexer         walk/filter/chunk the granted folder
    retrieval       pluggable Retriever implementations (keyword, embeddings)
    ollama_client   thin HTTP client for a local Ollama daemon
    tools           tool registry + filesystem tools exposed to the model
    agent           conversation loop, tool orchestration, context injection
    ui              interactive picker + REPL
"""

__version__ = "0.3.0"
__all__ = ["__version__"]
