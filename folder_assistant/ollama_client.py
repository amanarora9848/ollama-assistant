"""Minimal Ollama HTTP client built on urllib — no third-party packages.

Covers the endpoints we need: /api/tags, /api/chat, /api/embed (with a fallback
to the older /api/embeddings), /api/show, and /api/pull.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence


class OllamaError(RuntimeError):
    def __init__(self, message: str, status: Optional[int] = None) -> None:
        super().__init__(message)
        self.status = status


class OllamaNotRunning(OllamaError):
    pass


class ToolsUnsupported(OllamaError):
    """The selected model rejected the ``tools`` parameter."""


class OllamaClient:
    def __init__(self, host: str, timeout: int = 600) -> None:
        self.host = host.rstrip("/")
        self.timeout = timeout

    # ------------------------------------------------------------- transport
    def _request(self, path: str, payload: Optional[dict] = None, method: str = "POST"):
        url = f"{self.host}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            url, data=data, method=method,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        try:
            return urllib.request.urlopen(req, timeout=self.timeout)
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", "replace")
                body = json.loads(body).get("error", body)
            except Exception:  # noqa: BLE001
                pass
            low = body.lower()
            if "does not support tools" in low or "tools" in low and exc.code == 400:
                raise ToolsUnsupported(body or "model does not support tools", exc.code)
            raise OllamaError(f"Ollama returned HTTP {exc.code}: {body}", exc.code) from exc
        except urllib.error.URLError as exc:
            raise OllamaNotRunning(
                f"cannot reach Ollama at {self.host} ({exc.reason}). "
                "Is the daemon running? Try: ollama serve"
            ) from exc

    def _post_json(self, path: str, payload: dict) -> dict:
        with self._request(path, payload) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _post_stream(self, path: str, payload: dict) -> Iterator[dict]:
        with self._request(path, payload) as resp:
            for raw in resp:
                line = raw.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue

    # ------------------------------------------------------------------- api
    def is_up(self) -> bool:
        try:
            with self._request("/api/tags", method="GET"):
                return True
        except OllamaError:
            return False

    def list_models(self) -> List[Dict[str, Any]]:
        with self._request("/api/tags", method="GET") as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = data.get("models", []) or []
        models.sort(key=lambda m: m.get("name", ""))
        return models

    def show(self, model: str) -> Dict[str, Any]:
        return self._post_json("/api/show", {"model": model})

    def supports_tools(self, model: str) -> Optional[bool]:
        """Best-effort capability check; ``None`` means unknown."""
        try:
            info = self.show(model)
        except OllamaError:
            return None
        caps = info.get("capabilities")
        if isinstance(caps, list):
            return "tools" in caps
        template = (info.get("template") or "") + json.dumps(info.get("details", {}))
        if ".Tools" in template or "tool_calls" in template:
            return True
        return None

    def pull(self, model: str) -> Iterator[dict]:
        yield from self._post_stream("/api/pull", {"model": model, "stream": True})

    def chat(
        self,
        model: str,
        messages: Sequence[dict],
        *,
        tools: Optional[Sequence[dict]] = None,
        stream: bool = True,
        temperature: float = 0.2,
        num_ctx: Optional[int] = None,
        keep_alive: Optional[str] = None,
    ) -> Iterator[dict]:
        options: Dict[str, Any] = {"temperature": temperature}
        if num_ctx:
            options["num_ctx"] = num_ctx
        payload: Dict[str, Any] = {
            "model": model,
            "messages": list(messages),
            "stream": bool(stream),
            "options": options,
        }
        if tools:
            payload["tools"] = list(tools)
        if keep_alive:
            payload["keep_alive"] = keep_alive
        if stream:
            yield from self._post_stream("/api/chat", payload)
        else:
            yield self._post_json("/api/chat", payload)

    def embed(self, model: str, inputs: Sequence[str]) -> List[List[float]]:
        try:
            data = self._post_json("/api/embed", {"model": model, "input": list(inputs)})
            if "embeddings" in data:
                return data["embeddings"]
        except OllamaError:
            pass
        # older daemons: one text per call
        out: List[List[float]] = []
        for text in inputs:
            data = self._post_json("/api/embeddings", {"model": model, "prompt": text})
            out.append(data.get("embedding", []))
        return out


def collect_message(stream: Iterable[dict], on_text=None) -> Dict[str, Any]:
    """Merge a (possibly streamed) chat response into one assistant message.

    ``on_text`` is called with each content delta so the UI can print as it
    arrives, while tool calls are still assembled correctly at the end.
    """
    content_parts: List[str] = []
    thinking_parts: List[str] = []
    tool_calls: List[dict] = []
    meta: Dict[str, Any] = {}

    for chunk in stream:
        if chunk.get("error"):
            raise OllamaError(str(chunk["error"]))
        msg = chunk.get("message") or {}
        piece = msg.get("content") or ""
        if piece:
            content_parts.append(piece)
            if on_text:
                on_text(piece)
        if msg.get("thinking"):
            thinking_parts.append(msg["thinking"])
        for call in msg.get("tool_calls") or []:
            tool_calls.append(call)
        if chunk.get("done"):
            for key in (
                "total_duration", "eval_count", "prompt_eval_count",
                "eval_duration", "done_reason",
            ):
                if key in chunk:
                    meta[key] = chunk[key]

    message: Dict[str, Any] = {"role": "assistant", "content": "".join(content_parts)}
    if tool_calls:
        message["tool_calls"] = tool_calls
    if thinking_parts:
        message["thinking"] = "".join(thinking_parts)
    message["_meta"] = meta
    return message
