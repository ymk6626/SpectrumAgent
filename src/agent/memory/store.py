from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


def _now_iso() -> str:
	return datetime.utcnow().isoformat(timespec="seconds") + "Z"


@dataclass
class AttachmentRecord:
	attachment_id: str
	original_name: str
	stored_path: str
	created_at: str


class ConversationStore:
	"""File-backed memory store for conversation/session state (v1)."""

	def __init__(self, store_path: Path) -> None:
		self.store_path = store_path
		self.store_path.parent.mkdir(parents=True, exist_ok=True)
		if not self.store_path.exists():
			self._write({"sessions": {}})

	def _read(self) -> dict[str, Any]:
		with self.store_path.open("r", encoding="utf-8") as f:
			return json.load(f)

	def _write(self, data: dict[str, Any]) -> None:
		with self.store_path.open("w", encoding="utf-8") as f:
			json.dump(data, f, ensure_ascii=True, indent=2)

	def _ensure_session(self, data: dict[str, Any], session_id: str) -> dict[str, Any]:
		sessions = data.setdefault("sessions", {})
		if session_id not in sessions:
			sessions[session_id] = {
				"created_at": _now_iso(),
				"updated_at": _now_iso(),
				"active_attachment_id": None,
				"attachments": [],
				"turns": [],
			}
		return sessions[session_id]

	def create_session(self, session_id: str) -> None:
		data = self._read()
		self._ensure_session(data, session_id)
		self._write(data)

	def delete_session(self, session_id: str) -> dict[str, Any]:
		data = self._read()
		sessions = data.setdefault("sessions", {})
		s = sessions.pop(session_id, None)
		if s is None:
			raise KeyError(f"session_id not found: {session_id}")

		self._write(data)

		attachment_paths = [
			str(a.get("stored_path", ""))
			for a in s.get("attachments", [])
			if isinstance(a, dict) and a.get("stored_path")
		]
		return {
			"session_id": session_id,
			"attachment_paths": attachment_paths,
		}

	def list_sessions(self) -> list[dict[str, Any]]:
		data = self._read()
		sessions = data.get("sessions", {})
		out: list[dict[str, Any]] = []
		for sid, s in sessions.items():
			out.append(
				{
					"session_id": sid,
					"created_at": s.get("created_at"),
					"updated_at": s.get("updated_at"),
					"active_attachment_id": s.get("active_attachment_id"),
					"turn_count": len(s.get("turns", [])),
					"attachment_count": len(s.get("attachments", [])),
				}
			)
		out.sort(key=lambda x: (x.get("updated_at") or ""), reverse=True)
		return out

	def get_session_payload(self, session_id: str) -> dict[str, Any]:
		data = self._read()
		s = self._ensure_session(data, session_id)

		# Normalize legacy v1 turn records into role/content chat-like records.
		normalized_turns: list[dict[str, Any]] = []
		for t in s.get("turns", []):
			if isinstance(t, dict) and "role" in t and "content" in t:
				normalized_turns.append(t)
				continue

			query = str(t.get("query", "")) if isinstance(t, dict) else ""
			if query:
				normalized_turns.append(
					{
						"role": "user",
						"content": query,
						"created_at": t.get("created_at") if isinstance(t, dict) else None,
					}
				)

			assistant_text = ""
			if isinstance(t, dict):
				assistant_text = str(t.get("final_answer", "") or "")
			if assistant_text:
				normalized_turns.append(
					{
						"role": "assistant",
						"content": assistant_text,
						"created_at": t.get("created_at") if isinstance(t, dict) else None,
					}
				)

		return {
			"session_id": session_id,
			"created_at": s.get("created_at"),
			"updated_at": s.get("updated_at"),
			"active_attachment_id": s.get("active_attachment_id"),
			"attachments": s.get("attachments", []),
			"turns": normalized_turns,
		}

	def add_attachment(
		self,
		session_id: str,
		attachment_id: str,
		original_name: str,
		stored_path: Path,
	) -> AttachmentRecord:
		data = self._read()
		s = self._ensure_session(data, session_id)
		rec = {
			"attachment_id": attachment_id,
			"original_name": original_name,
			"stored_path": str(stored_path.as_posix()),
			"created_at": _now_iso(),
		}
		s["attachments"].append(rec)
		s["active_attachment_id"] = attachment_id
		s["updated_at"] = _now_iso()
		self._write(data)
		return AttachmentRecord(**rec)

	def list_attachments(self, session_id: str) -> list[AttachmentRecord]:
		data = self._read()
		s = self._ensure_session(data, session_id)
		return [AttachmentRecord(**a) for a in s.get("attachments", [])]

	def get_active_attachment(self, session_id: str) -> AttachmentRecord | None:
		data = self._read()
		s = self._ensure_session(data, session_id)
		aid = s.get("active_attachment_id")
		if not aid:
			return None
		for a in s.get("attachments", []):
			if a.get("attachment_id") == aid:
				return AttachmentRecord(**a)
		return None

	def set_active_attachment(self, session_id: str, attachment_id: str) -> AttachmentRecord:
		data = self._read()
		s = self._ensure_session(data, session_id)
		found = None
		for a in s.get("attachments", []):
			if a.get("attachment_id") == attachment_id:
				found = a
				break
		if found is None:
			raise KeyError(f"attachment_id not found in session: {attachment_id}")
		s["active_attachment_id"] = attachment_id
		s["updated_at"] = _now_iso()
		self._write(data)
		return AttachmentRecord(**found)

	def resolve_attachment(self, session_id: str, ref: str | None = None) -> AttachmentRecord | None:
		attachments = self.list_attachments(session_id)
		if not attachments:
			return None

		if ref is None or ref.strip() == "":
			return self.get_active_attachment(session_id) or attachments[-1]

		r = ref.strip().lower()
		if r in {"latest", "last", "最新", "最近", "最后一张", "上一张"}:
			return attachments[-1]

		if r in {"first", "第一张"}:
			return attachments[0]

		# Try by 1-based index string.
		if r.isdigit():
			idx = int(r)
			if 1 <= idx <= len(attachments):
				return attachments[idx - 1]

		# Try by attachment_id exact match.
		for a in attachments:
			if a.attachment_id.lower() == r:
				return a

		# Try filename contains ref.
		for a in attachments:
			if r in a.original_name.lower() or r in Path(a.stored_path).name.lower():
				return a

		# Fallback to current active.
		return self.get_active_attachment(session_id) or attachments[-1]

	def add_turn(
		self,
		session_id: str,
		query: str,
		selected_attachment_id: str | None,
		tool_plan: dict[str, Any],
		tool_result: dict[str, Any],
		thought_log: str = "",
		final_answer: str = "",
	) -> None:
		data = self._read()
		s = self._ensure_session(data, session_id)
		s.setdefault("turns", []).append(
			{
				"created_at": _now_iso(),
				"query": query,
				"selected_attachment_id": selected_attachment_id,
				"tool_plan": tool_plan,
				"tool_result": tool_result,
				"thought_log": thought_log,
				"final_answer": final_answer,
			}
		)
		s["updated_at"] = _now_iso()
		self._write(data)

