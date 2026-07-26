"""Tool registry.

A tool is a name, a description, a JSON-schema parameter block, and a handler
that returns a string. Register one and it automatically appears in the
model's tool list and in ``/tools``.

    @registry.tool("word_count", "Count words in a file",
                   {"path": {"type": "string", "description": "file to count"}},
                   required=["path"])
    def word_count(path: str) -> str:
        return str(len(sandbox.read_text(path).split()))
"""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


@dataclass
class ToolSpec:
    name: str
    description: str
    properties: Dict[str, Any]
    required: List[str] = field(default_factory=list)
    handler: Optional[Callable[..., str]] = None
    dangerous: bool = False

    def schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": self.properties,
                    "required": list(self.required),
                },
            },
        }


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: Dict[str, ToolSpec] = {}
        self.call_log: List[Dict[str, Any]] = []

    # ------------------------------------------------------------ definition
    def tool(
        self,
        name: str,
        description: str,
        properties: Dict[str, Any],
        required: Optional[List[str]] = None,
        dangerous: bool = False,
    ):
        def decorator(fn: Callable[..., str]) -> Callable[..., str]:
            self.register(
                ToolSpec(name, description, properties, required or [], fn, dangerous)
            )
            return fn

        return decorator

    def register(self, spec: ToolSpec) -> None:
        if spec.handler is None:
            raise ValueError(f"tool {spec.name} has no handler")
        self._tools[spec.name] = spec

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    # -------------------------------------------------------------- accessors
    def names(self) -> List[str]:
        return sorted(self._tools)

    def get(self, name: str) -> Optional[ToolSpec]:
        return self._tools.get(name)

    def schemas(self) -> List[Dict[str, Any]]:
        return [t.schema() for t in self._tools.values()]

    def describe(self) -> str:
        lines = []
        for name in self.names():
            spec = self._tools[name]
            args = ", ".join(spec.properties)
            flag = "  [write]" if spec.dangerous else ""
            lines.append(f"  {name}({args}){flag}\n      {spec.description}")
        return "\n".join(lines) if lines else "  (none registered)"

    # --------------------------------------------------------------- dispatch
    def call(self, name: str, arguments: Any, max_chars: int = 20_000) -> str:
        spec = self._tools.get(name)
        if spec is None:
            return f"ERROR: unknown tool {name!r}. Available: {', '.join(self.names())}"
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments or "{}")
            except json.JSONDecodeError:
                return f"ERROR: could not parse arguments for {name}: {arguments!r}"
        if not isinstance(arguments, dict):
            arguments = {}

        # drop params the handler does not accept; coerce obvious types
        sig = inspect.signature(spec.handler)  # type: ignore[arg-type]
        kwargs = {}
        for key, value in arguments.items():
            if key not in sig.parameters:
                continue
            declared = (spec.properties.get(key) or {}).get("type")
            try:
                if declared == "integer" and value is not None:
                    value = int(value)
                elif declared == "boolean" and isinstance(value, str):
                    value = value.strip().lower() in {"1", "true", "yes", "y"}
            except (TypeError, ValueError):
                pass
            kwargs[key] = value

        missing = [r for r in spec.required if r not in kwargs]
        if missing:
            return f"ERROR: {name} is missing required argument(s): {', '.join(missing)}"

        try:
            result = spec.handler(**kwargs)  # type: ignore[misc]
        except Exception as exc:  # noqa: BLE001 - surface errors to the model
            result = f"ERROR: {type(exc).__name__}: {exc}"

        text = result if isinstance(result, str) else json.dumps(result, default=str)
        if len(text) > max_chars:
            text = text[:max_chars] + f"\n... [truncated at {max_chars} characters]"
        self.call_log.append({"tool": name, "args": kwargs, "chars": len(text)})
        return text
