"""Conversation orchestration.

Two execution paths, chosen per session (``mode``):

``tools``      the model gets function-calling tools and decides what to read.
``retrieval``  relevant passages are retrieved and injected into the prompt.
``auto``       try tools; on rejection, silently fall back to retrieval.

Both paths share history, the sandbox, and the tool registry, so swapping
strategies mid-session is safe.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from .config import Config
from .indexer import FolderIndex
from .ollama_client import OllamaClient, OllamaError, ToolsUnsupported, collect_message
from .retrieval import Retriever, format_context
from .sandbox import Sandbox
from .tools import ToolRegistry

SYSTEM_PROMPT = """You are a coding and document assistant working inside a \
single sandboxed folder on the user's machine.

Granted folder (the only thing you can see): {root}
Write access: {write_access}
Index: {index_summary}

Ground rules:
- You have no network access and no view of any file outside the folder above.
  Never claim to have read something you did not retrieve with a tool or that
  was not given to you in context.
- All paths you mention must be relative to the folder root.
- Cite evidence as `path:line` (for example `src/api.py:42`) so the user can
  jump straight to it.
- If the folder does not contain the answer, say so plainly instead of guessing.
- Prefer precise, concrete answers over long summaries. Show code when code is
  the answer.

Folder outline:
{tree}
"""

TOOL_GUIDANCE = """
Tool use:
- Start with search_docs (ranked/semantic) or search_text (exact strings) when
  you do not know where something lives; use list_files/find_files to orient.
- Then read_file the specific regions you need before answering.
- Call tools one step at a time and let the results guide the next call.
- Do not invent file contents; if a read fails, report the error.
"""

RETRIEVAL_GUIDANCE = """
You will be given a CONTEXT block containing passages automatically retrieved
from the folder, each labelled `path:startline-endline`. Base your answer on
those passages and cite their labels. If they are insufficient, say which file
or search term you would need next.
"""


@dataclass
class TurnResult:
    text: str
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    used_context: List[str] = field(default_factory=list)
    mode: str = "tools"
    meta: Dict[str, Any] = field(default_factory=dict)


class Agent:
    def __init__(
        self,
        client: OllamaClient,
        config: Config,
        sandbox: Sandbox,
        index: FolderIndex,
        retriever: Retriever,
        registry: ToolRegistry,
    ) -> None:
        self.client = client
        self.config = config
        self.sandbox = sandbox
        self.index = index
        self.retriever = retriever
        self.registry = registry
        self.history: List[Dict[str, Any]] = []
        self.tools_enabled = config.mode in ("auto", "tools")
        self._tools_verified = False

    # -------------------------------------------------------------- prompting
    def system_message(self) -> Dict[str, str]:
        body = SYSTEM_PROMPT.format(
            root=self.sandbox.root,
            write_access="enabled (every write is confirmed by the user)"
            if self.config.allow_write else "disabled — this folder is read-only",
            index_summary=self.index.summary(),
            tree=self.index.tree(max_entries=120),
        )
        body += TOOL_GUIDANCE if self.tools_enabled else RETRIEVAL_GUIDANCE
        return {"role": "system", "content": body}

    def _trim_history(self) -> None:
        keep = max(2, self.config.history_turns * 2)
        if len(self.history) <= keep:
            return
        # never cut a tool result away from the assistant turn that requested it
        cut = len(self.history) - keep
        while cut < len(self.history) and self.history[cut].get("role") == "tool":
            cut += 1
        self.history = self.history[cut:]

    @staticmethod
    def _clean(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out = []
        for msg in messages:
            out.append({k: v for k, v in msg.items() if not k.startswith("_")})
        return out

    # ------------------------------------------------------------------- turn
    def ask(
        self,
        user_text: str,
        *,
        on_text: Optional[Callable[[str], None]] = None,
        on_tool: Optional[Callable[[str, dict], None]] = None,
        on_tool_result: Optional[Callable[[str, str], None]] = None,
        on_notice: Optional[Callable[[str], None]] = None,
    ) -> TurnResult:
        if self.tools_enabled:
            try:
                return self._ask_with_tools(user_text, on_text, on_tool, on_tool_result)
            except ToolsUnsupported as exc:
                self.tools_enabled = False
                if self.config.mode == "tools":
                    if on_notice:
                        on_notice(
                            f"This model rejected tool calling ({exc}); "
                            "switching to retrieval mode for this session."
                        )
                elif on_notice:
                    on_notice("Model has no tool support — using retrieval mode.")
                # drop the partial turn before retrying
                self.history = [m for m in self.history if m.get("role") in ("user", "assistant")]
        return self._ask_with_retrieval(user_text, on_text)

    # ---------------------------------------------------------- tools variant
    def _ask_with_tools(self, user_text, on_text, on_tool, on_tool_result) -> TurnResult:
        self.history.append({"role": "user", "content": user_text})
        self._trim_history()
        calls_made: List[Dict[str, Any]] = []
        meta: Dict[str, Any] = {}

        for iteration in range(self.config.max_tool_iterations):
            messages = [self.system_message()] + self._clean(self.history)
            # only stream text on turns where no tool call is expected to follow
            stream = self.client.chat(
                self.config.model,
                messages,
                tools=self.registry.schemas(),
                stream=self.config.stream,
                temperature=self.config.temperature,
                num_ctx=self.config.num_ctx,
            )
            buffered: List[str] = []
            message = collect_message(stream, on_text=buffered.append)
            meta = message.pop("_meta", {}) or {}
            tool_calls = message.get("tool_calls") or []
            text = message.get("content") or ""

            if not tool_calls:
                if on_text and text:
                    on_text(text)
                self.history.append({"role": "assistant", "content": text})
                self._tools_verified = True
                return TurnResult(text=text, tool_calls=calls_made, mode="tools", meta=meta)

            # the model wants tools: keep any narration, then execute
            self._tools_verified = True
            if text.strip() and on_text:
                on_text(text.rstrip() + "\n")
            self.history.append(message)

            for call in tool_calls:
                fn = call.get("function") or {}
                name = fn.get("name") or ""
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args or "{}")
                    except json.JSONDecodeError:
                        args = {}
                args = args or {}
                if on_tool:
                    on_tool(name, args)
                result = self.registry.call(name, args)
                if on_tool_result:
                    on_tool_result(name, result)
                calls_made.append({"tool": name, "args": args})
                self.history.append(
                    {"role": "tool", "tool_name": name, "name": name, "content": result}
                )

        note = (
            "(Stopped after the tool-call limit. Ask a narrower question or "
            "raise max_tool_iterations.)"
        )
        if on_text:
            on_text("\n" + note)
        self.history.append({"role": "assistant", "content": note})
        return TurnResult(text=note, tool_calls=calls_made, mode="tools", meta=meta)

    # ------------------------------------------------------ retrieval variant
    def _ask_with_retrieval(self, user_text, on_text) -> TurnResult:
        results = self.retriever.search(user_text, self.config.context_chunks)
        context = format_context(results)
        labels = [c.label for c, _ in results]
        if context:
            payload = (
                f"CONTEXT retrieved from {self.sandbox.root.name}/:\n{context}\n"
                f"END CONTEXT\n\nQuestion: {user_text}"
            )
        else:
            payload = (
                f"No folder passages matched this question.\n\nQuestion: {user_text}"
            )

        self.history.append({"role": "user", "content": user_text})
        self._trim_history()
        messages = [self.system_message()] + self._clean(self.history[:-1])
        messages.append({"role": "user", "content": payload})

        stream = self.client.chat(
            self.config.model,
            messages,
            stream=self.config.stream,
            temperature=self.config.temperature,
            num_ctx=self.config.num_ctx,
        )
        message = collect_message(stream, on_text=on_text)
        meta = message.pop("_meta", {}) or {}
        text = message.get("content") or ""
        self.history.append({"role": "assistant", "content": text})
        return TurnResult(text=text, used_context=labels, mode="retrieval", meta=meta)

    # ------------------------------------------------------------------ admin
    def reset(self) -> None:
        self.history.clear()

    def set_mode(self, mode: str) -> None:
        self.config.mode = mode
        self.tools_enabled = mode in ("auto", "tools")

    def transcript(self) -> str:
        lines = [f"# Session on {self.sandbox.root}", ""]
        for msg in self.history:
            role = msg.get("role", "?")
            if role == "tool":
                lines.append(f"**tool:{msg.get('tool_name')}**\n```\n{msg.get('content','')}\n```")
            elif msg.get("tool_calls"):
                calls = ", ".join(
                    (c.get("function") or {}).get("name", "?") for c in msg["tool_calls"]
                )
                lines.append(f"**assistant** (calls: {calls})\n\n{msg.get('content','')}")
            else:
                lines.append(f"**{role}**\n\n{msg.get('content','')}")
            lines.append("")
        return "\n".join(lines)
