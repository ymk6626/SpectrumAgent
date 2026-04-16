from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from agent.skills.manager import SkillManager


LLMPlanFn = Callable[[str, str], dict[str, Any]]


@dataclass
class ToolPlan:
	query: str
	tools: list[str]
	run_in_parallel: bool
	reasoning: str
	raw_plan: dict[str, Any]


class Planner:
	"""LLM-first planning with code guardrails and deterministic fallback."""

	def __init__(
		self,
		skill_manager: SkillManager,
		available_tools: list[str],
		llm_plan_fn: LLMPlanFn | None = None,
	) -> None:
		self.skill_manager = skill_manager
		self.available_tools = set(available_tools)
		self.llm_plan_fn = llm_plan_fn

	def _guardrail_tools(self, tools: list[str], query: str) -> list[str]:
		sanitized: list[str] = []
		for t in tools:
			if t in self.available_tools and t not in sanitized:
				sanitized.append(t)

		if not sanitized:
			fallback = self.skill_manager.select_tools(query)
			for t in fallback:
				if t in self.available_tools and t not in sanitized:
					sanitized.append(t)

		if not sanitized and self.available_tools:
			sanitized = [next(iter(self.available_tools))]
		return sanitized

	def _guardrail_parallel(self, tools: list[str], requested: Any) -> bool:
		if len(tools) <= 1:
			return False
		return bool(requested)

	def create_plan(self, query: str) -> ToolPlan:
		skill_context = self.skill_manager.render_skill_context()

		if self.llm_plan_fn is not None:
			raw = self.llm_plan_fn(query, skill_context)
		else:
			raw = self.skill_manager.plan_with_doc_heuristic(query)

		raw_tools = raw.get("tools", [])
		if not isinstance(raw_tools, list):
			raw_tools = []
		tools = self._guardrail_tools([str(t) for t in raw_tools], query)
		run_in_parallel = self._guardrail_parallel(tools, raw.get("run_in_parallel", False))
		reasoning = str(raw.get("reasoning", ""))

		return ToolPlan(
			query=query,
			tools=tools,
			run_in_parallel=run_in_parallel,
			reasoning=reasoning,
			raw_plan=raw,
		)

