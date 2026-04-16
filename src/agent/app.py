from __future__ import annotations

from pathlib import Path
from typing import Any

from agent.core.planner import Planner
from agent.core.workflow import WorkflowEngine
from agent.mcp.server import MCPServer
from agent.mcp.tool_registry import ToolRegistry, ToolSpec
from agent.skills.manager import SkillManager
from agent.tools import OverlapRecognitionTool, SpectrumOccupancyTool


LLMPlanFn = Any


def _project_root() -> Path:
	return Path(__file__).resolve().parents[2]


def build_agent(llm_plan_fn: LLMPlanFn | None = None) -> tuple[MCPServer, Planner, WorkflowEngine]:
	root = _project_root()
	assets_root = root / "src" / "agent" / "assets"

	occ_tool = SpectrumOccupancyTool(
		model_path=assets_root / "models" / "specocc" / "specocc_best.pt",
		output_root=assets_root / "outputs",
	)
	cla_tool = OverlapRecognitionTool(
		model_path=assets_root / "models" / "speccla" / "speccla_best.pt",
		output_root=assets_root / "outputs",
	)

	registry = ToolRegistry()
	registry.register(
		ToolSpec(
			name="spectrum_occupancy",
			description="Analyze occupancy from a single spectrogram image.",
			input_schema={"type": "object", "required": ["image_path"]},
			output_schema={"type": "object", "properties": {"result": {"type": "object"}}},
			runner=occ_tool,
		)
	)
	registry.register(
		ToolSpec(
			name="overlap_recognition",
			description="Detect per-signal masks and classify overlapped signals.",
			input_schema={"type": "object", "required": ["image_path"]},
			output_schema={"type": "object", "properties": {"result": {"type": "object"}}},
			runner=cla_tool,
		)
	)

	mcp_server = MCPServer(registry)
	available_tools = [t["name"] for t in registry.list_tools()]
	planner = Planner(SkillManager(), available_tools=available_tools, llm_plan_fn=llm_plan_fn)
	workflow = WorkflowEngine(registry)
	return mcp_server, planner, workflow


def run_query(
	query: str,
	image_path: str,
	extra_params: dict[str, Any] | None = None,
	llm_plan_fn: LLMPlanFn | None = None,
) -> dict[str, Any]:
	mcp_server, planner, workflow = build_agent(llm_plan_fn=llm_plan_fn)
	_ = mcp_server  # reserved for external MCP exposure
	plan = planner.create_plan(query)
	params: dict[str, Any] = {"image_path": image_path}
	if extra_params:
		params.update(extra_params)
	return workflow.run(plan, params)

