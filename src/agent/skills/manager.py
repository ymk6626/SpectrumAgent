from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class SkillRule:
	name: str
	keywords: tuple[str, ...]
	tools: tuple[str, ...]
	run_in_parallel: bool = False


@dataclass
class SkillDoc:
	name: str
	keywords: tuple[str, ...]
	tools: tuple[str, ...]
	run_in_parallel: bool
	content: str


class SkillManager:
	"""Doc-driven skills with rule fallback for planning."""

	def __init__(self, docs_dir: Path | None = None) -> None:
		self.docs_dir = docs_dir or Path(__file__).resolve().parent / "docs"
		self.rules: list[SkillRule] = [
			SkillRule(
				name="spectrum_occupancy_analysis",
				keywords=("占用", "空闲", "可用频段", "occupancy", "available band"),
				tools=("spectrum_occupancy",),
				run_in_parallel=False,
			),
			SkillRule(
				name="overlap_signal_recognition",
				keywords=("混叠", "哪几类", "信号类型", "识别", "classification", "class"),
				tools=("overlap_recognition",),
				run_in_parallel=False,
			),
			SkillRule(
				name="signal_parameter_estimation",
				keywords=("参数", "中心频率", "带宽", "parameter", "bandwidth", "center"),
				tools=("overlap_recognition",),
				run_in_parallel=False,
			),
		]
		self.skill_docs = self._load_skill_docs()

	def _parse_front_matter(self, text: str) -> tuple[dict[str, str], str]:
		lines = text.splitlines()
		if len(lines) < 3 or lines[0].strip() != "---":
			return {}, text
		meta: dict[str, str] = {}
		i = 1
		while i < len(lines) and lines[i].strip() != "---":
			line = lines[i]
			if ":" in line:
				k, v = line.split(":", 1)
				meta[k.strip()] = v.strip()
			i += 1
		body = "\n".join(lines[i + 1 :]) if i < len(lines) else text
		return meta, body

	def _load_skill_docs(self) -> list[SkillDoc]:
		docs: list[SkillDoc] = []
		if self.docs_dir.exists():
			for p in sorted(self.docs_dir.glob("*.md")):
				text = p.read_text(encoding="utf-8")
				meta, body = self._parse_front_matter(text)
				name = meta.get("name", p.stem)
				keywords = tuple(k.strip() for k in meta.get("keywords", "").split(",") if k.strip())
				tools = tuple(t.strip() for t in meta.get("tools", "").split(",") if t.strip())
				run_parallel = meta.get("run_in_parallel", "false").lower() == "true"
				if tools:
					docs.append(
						SkillDoc(
							name=name,
							keywords=keywords,
							tools=tools,
							run_in_parallel=run_parallel,
							content=body,
						)
					)
		return docs

	def render_skill_context(self) -> str:
		if not self.skill_docs:
			return "No skill docs loaded."
		parts: list[str] = []
		for d in self.skill_docs:
			parts.append(
				f"Skill: {d.name}\n"
				f"Keywords: {', '.join(d.keywords)}\n"
				f"Tools: {', '.join(d.tools)}\n"
				f"RunInParallel: {str(d.run_in_parallel).lower()}\n"
				f"Content:\n{d.content.strip()}"
			)
		return "\n\n".join(parts)

	def plan_with_doc_heuristic(self, query: str) -> dict[str, object]:
		"""Fallback planning that mimics LLM doc selection behavior."""
		q = query.lower()
		selected_tools: list[str] = []
		reasons: list[str] = []
		run_in_parallel = True

		if self.skill_docs:
			for d in self.skill_docs:
				hits = [k for k in d.keywords if k and k.lower() in q]
				if hits:
					reasons.append(f"{d.name}: matched {hits}")
					for t in d.tools:
						if t not in selected_tools:
							selected_tools.append(t)
					run_in_parallel = run_in_parallel and d.run_in_parallel

		if not selected_tools:
			selected_tools = self.select_tools(query)
			reasons.append("fallback to rule-based default")

		return {
			"tools": selected_tools,
			"run_in_parallel": bool(run_in_parallel and len(selected_tools) > 1),
			"reasoning": "; ".join(reasons) if reasons else "rule fallback",
		}

	def select_tools(self, query: str) -> list[str]:
		q = query.lower()
		selected: list[str] = []
		for rule in self.rules:
			if any(k.lower() in q for k in rule.keywords):
				for t in rule.tools:
					if t not in selected:
						selected.append(t)

		if not selected:
			selected = ["spectrum_occupancy", "overlap_recognition"]
		return selected

