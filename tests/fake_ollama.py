"""A stub Ollama daemon for offline testing.

Scripted behaviour: the first /api/chat call asks for a tool, the second
answers using whatever the tool returned. Enough to prove the client, the
registry, and the agent loop all agree on the wire format.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Handler(BaseHTTPRequestHandler):
    turn = 0
    supports_tools = True
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):  # silence
        pass

    def _send(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_stream(self, objs):
        body = b"".join(json.dumps(o).encode() + b"\n" for o in objs)
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/tags":
            self._send({"models": [
                {"name": "test-model:7b", "size": 4_700_000_000,
                 "details": {"parameter_size": "7B", "quantization_level": "Q4_K_M"}},
            ]})
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length) or b"{}")

        if self.path == "/api/show":
            caps = ["completion"] + (["tools"] if Handler.supports_tools else [])
            self._send({"capabilities": caps, "template": ""})
            return

        if self.path == "/api/embed":
            texts = payload.get("input") or []
            # deterministic toy embeddings
            vecs = [[float(t.lower().count(ch)) for ch in "abcdefgh"] or [0.0] for t in texts]
            self._send({"embeddings": vecs})
            return

        if self.path != "/api/chat":
            self._send({"error": "not found"}, 404)
            return

        if payload.get("tools") and not Handler.supports_tools:
            self._send({"error": "registry.ollama.ai/library/x does not support tools"}, 400)
            return

        Handler.turn += 1
        wants_tool = bool(payload.get("tools")) and Handler.turn == 1
        if wants_tool:
            msg = {
                "role": "assistant", "content": "",
                "tool_calls": [{"function": {"name": "read_file",
                                             "arguments": {"path": "hello.py"}}}],
            }
            self._send_stream([
                {"model": payload["model"], "message": msg, "done": False},
                {"model": payload["model"], "message": {"role": "assistant", "content": ""},
                 "done": True, "done_reason": "stop", "eval_count": 5,
                 "eval_duration": 1_000_000_000},
            ])
            return

        last = payload["messages"][-1]
        echo = (last.get("content") or "")[:120].replace("\n", " ")
        chunks = [
            {"model": payload["model"],
             "message": {"role": "assistant", "content": piece}, "done": False}
            for piece in ("ANSWER: ", echo)
        ]
        chunks.append({"model": payload["model"],
                       "message": {"role": "assistant", "content": ""},
                       "done": True, "done_reason": "stop",
                       "eval_count": 12, "eval_duration": 1_000_000_000})
        self._send_stream(chunks)


class FakeOllama:
    def __init__(self, supports_tools: bool = True):
        Handler.turn = 0
        Handler.supports_tools = supports_tools
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def host(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
