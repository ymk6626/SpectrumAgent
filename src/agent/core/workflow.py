from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

from agent.core.planner import ToolPlan
from agent.mcp.tool_registry import ToolRegistry


class WorkflowEngine:
	def __init__(self, registry: ToolRegistry) -> None:
		self.registry = registry

	def _validate_params(self, tool_name: str, params: dict[str, Any]) -> None:
		spec = self.registry.get(tool_name)
		required = spec.input_schema.get("required", []) if isinstance(spec.input_schema, dict) else []
		for k in required:
			if k not in params:
				raise ValueError(f"Missing required parameter '{k}' for tool '{tool_name}'")

	def _run_one(self, tool_name: str, params: dict[str, Any]) -> tuple[str, dict[str, Any]]:
		self._validate_params(tool_name, params)
		result = self.registry.invoke(tool_name, params)
		return tool_name, result

	def run(self, plan: ToolPlan, common_params: dict[str, Any]) -> dict[str, Any]:
		outputs: dict[str, Any] = {}

		if plan.run_in_parallel and len(plan.tools) > 1:
			with ThreadPoolExecutor(max_workers=len(plan.tools)) as ex:
				futures = [ex.submit(self._run_one, t, dict(common_params)) for t in plan.tools]
				for fut in futures:
					name, res = fut.result()
					outputs[name] = res
		else:
			for t in plan.tools:
				outputs[t] = self.registry.invoke(t, dict(common_params))

		return {
			"query": plan.query,
			"plan_reasoning": plan.reasoning,
			"raw_plan": plan.raw_plan,
			"tools_called": plan.tools,
			"tool_outputs": outputs,
		}

