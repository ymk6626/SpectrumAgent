from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from agent.memory.store import AttachmentRecord, ConversationStore


@dataclass
class AttachmentIngestResult:
	attachment_id: str
	original_name: str
	stored_path: str


class AttachmentManager:
	"""Upload/ingest and resolve user attachments for multi-turn chats."""

	def __init__(self, upload_root: Path, store: ConversationStore) -> None:
		self.upload_root = upload_root
		self.upload_root.mkdir(parents=True, exist_ok=True)
		self.store = store

	def ingest(self, session_id: str, source_path: str | Path) -> AttachmentIngestResult:
		src = Path(source_path)
		if not src.exists() or not src.is_file():
			raise FileNotFoundError(f"Attachment file not found: {src}")

		sid_dir = self.upload_root / session_id
		sid_dir.mkdir(parents=True, exist_ok=True)
		aid = f"img_{uuid4().hex[:10]}"
		dst = sid_dir / f"{aid}_{src.name}"
		shutil.copy2(src, dst)

		rec = self.store.add_attachment(
			session_id=session_id,
			attachment_id=aid,
			original_name=src.name,
			stored_path=dst,
		)
		return AttachmentIngestResult(
			attachment_id=rec.attachment_id,
			original_name=rec.original_name,
			stored_path=rec.stored_path,
		)

	def list_for_session(self, session_id: str) -> list[AttachmentRecord]:
		return self.store.list_attachments(session_id)

	def resolve(self, session_id: str, ref: str | None = None) -> AttachmentRecord | None:
		return self.store.resolve_attachment(session_id, ref)

