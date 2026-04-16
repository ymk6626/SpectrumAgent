from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


ToolRunner = Callable[[dict[str, Any]], dict[str, Any]]


@dataclass
class ToolSpec:
	name: str
	description: str
	input_schema: dict[str, Any]
	output_schema: dict[str, Any]
	runner: ToolRunner


class ToolRegistry:
	"""A small in-process MCP-style tool registry."""

	def __init__(self) -> None:
		self._tools: dict[str, ToolSpec] = {}

	def register(self, spec: ToolSpec) -> None:
		self._tools[spec.name] = spec

	def get(self, name: str) -> ToolSpec:
		if name not in self._tools:
			raise KeyError(f"Unknown tool: {name}")
		return self._tools[name]

	def list_tools(self) -> list[dict[str, Any]]:
		out: list[dict[str, Any]] = []
		for spec in self._tools.values():
			out.append(
				{
					"name": spec.name,
					"description": spec.description,
					"input_schema": spec.input_schema,
					"output_schema": spec.output_schema,
				}
			)
		return out

	def invoke(self, name: str, params: dict[str, Any]) -> dict[str, Any]:
		spec = self.get(name)
		return spec.runner(params)

