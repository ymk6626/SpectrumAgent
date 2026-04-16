from __future__ import annotations

from typing import Any

from .tool_registry import ToolRegistry


class MCPServer:
	"""Minimal MCP-like JSON RPC handler for local orchestration."""

	def __init__(self, registry: ToolRegistry) -> None:
		self.registry = registry

	def handle(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
		params = params or {}
		if method == "tools/list":
			return {"tools": self.registry.list_tools()}
		if method == "tools/invoke":
			name = str(params.get("name", ""))
			args = params.get("arguments", {})
			if not isinstance(args, dict):
				raise ValueError("arguments must be a JSON object")
			result = self.registry.invoke(name, args)
			return {"name": name, "result": result}
		raise ValueError(f"Unsupported MCP method: {method}")

