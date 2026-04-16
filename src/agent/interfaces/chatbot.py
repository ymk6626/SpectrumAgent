from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generator, Iterable

from agent.interfaces.attachments import AttachmentManager
from agent.memory.store import ConversationStore

try:
	from dotenv import load_dotenv
except ImportError:  # pragma: no cover
	load_dotenv = None


def _safe_json_loads(text: str) -> dict[str, Any] | None:
	text = text.strip()
	if not text:
		return None
	try:
		return json.loads(text)
	except json.JSONDecodeError:
		pass

	# Try extracting fenced JSON block.
	begin = text.find("{")
	end = text.rfind("}")
	if begin >= 0 and end > begin:
		chunk = text[begin : end + 1]
		try:
			return json.loads(chunk)
		except json.JSONDecodeError:
			return None
	return None


def _collect_image_paths(obj: Any) -> list[str]:
	"""Collect PNG paths from nested tool results for frontend image rendering."""
	found: list[str] = []

	def _walk(x: Any) -> None:
		if isinstance(x, dict):
			for k, v in x.items():
				if isinstance(v, str) and k.lower() in {"occupancy_map_url", "mask_path", "stored_path", "image_path"}:
					if v.lower().endswith(".png") and v not in found:
						found.append(v)
				_walk(v)
		elif isinstance(x, list):
			for item in x:
				_walk(item)

	_walk(obj)
	return found


def _project_root() -> Path:
	return Path(__file__).resolve().parents[3]


def _load_runtime_config() -> dict[str, Any]:
	root = _project_root()
	cfg_path = root / "config" / "agent.yaml"
	default = {
		"memory_store_path": str((root / "src" / "agent" / "assets" / "memory" / "conversations.json").as_posix()),
		"upload_root": str((root / "src" / "agent" / "assets" / "uploads").as_posix()),
	}
	if not cfg_path.exists():
		return default
	try:
		import yaml  # type: ignore
	except ImportError:
		return default

	with cfg_path.open("r", encoding="utf-8") as f:
		raw = yaml.safe_load(f) or {}
	agent_cfg = raw.get("agent", {}) if isinstance(raw, dict) else {}
	memory_cfg = agent_cfg.get("memory", {}) if isinstance(agent_cfg, dict) else {}
	attach_cfg = agent_cfg.get("attachments", {}) if isinstance(agent_cfg, dict) else {}

	mem_path = str(memory_cfg.get("store_path", default["memory_store_path"]))
	upload_root = str(attach_cfg.get("upload_root", default["upload_root"]))
	return {"memory_store_path": mem_path, "upload_root": upload_root}


@dataclass
class QwenConfig:
	model: str = "qwen3-max"
	system_prompt: str = (
		"你是频谱分析助手。"
		"你需要基于工具输出提供准确、简洁、可解释的频谱分析结论。"
		"当工具结果不确定时要明确说明不确定性。"
	)


class QwenChatClient:
	"""OpenAI-compatible streaming client for Qwen on Alibaba DashScope."""

	def __init__(self, config: QwenConfig | None = None) -> None:
		if load_dotenv is not None:
			load_dotenv()

		self.config = config or QwenConfig()
		self.base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
		self.api_key = os.getenv("DASHSCOPE_API_KEY")


		if not self.api_key:
			raise RuntimeError("API key is missing. Please set DASHSCOPE_API_KEY in .env")

		try:
			from openai import OpenAI
		except ImportError as exc:  # pragma: no cover
			raise RuntimeError("openai package is required for Qwen client") from exc

		self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)

	def complete(self, messages: list[dict[str, str]], temperature: float = 0.2) -> str:
		resp = self.client.chat.completions.create(
			model=self.config.model,
			messages=messages,
			temperature=temperature,
			stream=False,
		)
		return resp.choices[0].message.content or ""

	def stream_complete(
		self,
		messages: list[dict[str, str]],
		temperature: float = 0.2,
	) -> Iterable[str]:
		stream = self.client.chat.completions.create(
			model=self.config.model,
			messages=messages,
			temperature=temperature,
			stream=True,
		)
		for chunk in stream:
			if not chunk.choices:
				continue
			delta = chunk.choices[0].delta
			content = getattr(delta, "content", None)
			if content:
				yield content


def _build_llm_plan_fn(client: QwenChatClient):
	def _plan(query: str, skill_context: str) -> dict[str, Any]:
		planner_system = (
			"你是工具调用规划器。请根据用户问题和skills文档，输出严格JSON。"
			"只允许字段: tools(list[str]), run_in_parallel(bool), reasoning(str)。"
			"tools 只能使用已在文档中出现的工具名。"
		)
		planner_user = (
			f"用户问题:\n{query}\n\n"
			f"Skills文档:\n{skill_context}\n\n"
			"请输出JSON，不要输出其他文字。"
		)

		text = client.complete(
			messages=[
				{"role": "system", "content": planner_system},
				{"role": "user", "content": planner_user},
			],
			temperature=0.1,
		)
		obj = _safe_json_loads(text)
		if obj is None:
			return {"tools": [], "run_in_parallel": False, "reasoning": "planner-json-parse-failed"}
		return obj

	return _plan


def stream_chat(
	query: str,
	image_path: str | None = None,
	session_id: str = "default",
	attachment_paths: list[str] | None = None,
	attachment_ref: str | None = None,
	extra_params: dict[str, Any] | None = None,
) -> Generator[str, None, None]:
	"""Stream deep-thinking progress first, then final answer tokens."""
	try:
		from agent.app import build_agent
	except ModuleNotFoundError as exc:
		missing = getattr(exc, "name", "") or "dependency"
		raise RuntimeError(
			f"Missing dependency: {missing}. Please install required packages (torch/torchvision) before running chat analysis."
		) from exc

	runtime = _load_runtime_config()
	store = ConversationStore(Path(runtime["memory_store_path"]))
	attachment_mgr = AttachmentManager(Path(runtime["upload_root"]), store)
	thought_lines: list[str] = []
	final_tokens: list[str] = []

	def _emit_thought(message: str) -> Generator[str, None, None]:
		thought_lines.append(message)
		yield f"[深度思考] {message}"

	client = QwenChatClient()
	llm_plan_fn = _build_llm_plan_fn(client)
	mcp_server, planner, workflow = build_agent(llm_plan_fn=llm_plan_fn)

	yield from _emit_thought(f"会话ID: {session_id}")

	if attachment_paths:
		for p in attachment_paths:
			rec = attachment_mgr.ingest(session_id=session_id, source_path=p)
			yield from _emit_thought(f"附件入库: {rec.attachment_id} <- {rec.original_name}")

	if image_path:
		rec = attachment_mgr.ingest(session_id=session_id, source_path=image_path)
		yield from _emit_thought(f"单图入库: {rec.attachment_id} <- {rec.original_name}")

	selected = attachment_mgr.resolve(session_id=session_id, ref=attachment_ref)
	if selected is None:
		raise RuntimeError("当前会话没有可用附件，请先上传时频图")

	store.set_active_attachment(session_id=session_id, attachment_id=selected.attachment_id)
	yield from _emit_thought(f"已选分析对象: {selected.attachment_id} ({Path(selected.stored_path).name})")

	yield from _emit_thought("已接收请求，开始解析任务意图...")
	tools_meta = mcp_server.handle("tools/list")
	yield from _emit_thought(f"可用工具: {[t['name'] for t in tools_meta.get('tools', [])]}")

	plan = planner.create_plan(query)
	yield from _emit_thought(f"规划结果: tools={plan.tools}, parallel={plan.run_in_parallel}")
	if plan.reasoning:
		yield from _emit_thought(f"规划依据: {plan.reasoning}")

	params: dict[str, Any] = {
		"image_path": selected.stored_path,
		"artifact_id": selected.attachment_id,
	}
	if extra_params:
		params.update(extra_params)

	# Tool progress stream (summary-level, no hidden chain-of-thought leakage).
	for tool_name in plan.tools:
		yield from _emit_thought(f"调用工具: {tool_name} ...")
	tool_result = workflow.run(plan, params)
	yield from _emit_thought("工具调用完成，开始整合分析结论...")

	final_messages = [
		{"role": "system", "content": client.config.system_prompt},
		{
			"role": "user",
			"content": (
				f"会话ID: {session_id}\n"
				f"分析对象: {selected.attachment_id} ({Path(selected.stored_path).name})\n\n"
				f"用户问题:\n{query}\n\n"
				f"工具输出(JSON):\n{json.dumps(tool_result, ensure_ascii=False, indent=2)}\n\n"
				"请给出最终答复：先结论，再关键证据。"
				"不要输出下一步建议。"
				"若存在占用可视化图，请只说明‘结果图已展示’，不要输出 occupancy_map_url 或任何 URL。"
			),
		},
	]

	for p in _collect_image_paths(tool_result):
		yield f"[结果图片]{p}"

	yield "[最终结果]"
	for token in client.stream_complete(final_messages, temperature=0.2):
		final_tokens.append(token)
		yield token

	store.add_turn(
		session_id=session_id,
		query=query,
		selected_attachment_id=selected.attachment_id,
		tool_plan={
			"tools": plan.tools,
			"run_in_parallel": plan.run_in_parallel,
			"reasoning": plan.reasoning,
			"raw_plan": plan.raw_plan,
		},
		tool_result=tool_result,
		thought_log="\n".join(thought_lines),
		final_answer="".join(final_tokens),
	)

