from __future__ import annotations

import json
import shutil
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from agent.interfaces.chatbot import stream_chat
from agent.interfaces.attachments import AttachmentManager
from agent.memory.store import ConversationStore


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_runtime_config() -> dict[str, str]:
    root = _project_root()
    cfg = {
        "memory_store_path": str((root / "src" / "agent" / "assets" / "memory" / "conversations.json").as_posix()),
        "upload_root": str((root / "src" / "agent" / "assets" / "uploads").as_posix()),
    }

    cfg_path = root / "config" / "agent.yaml"
    if not cfg_path.exists():
        return cfg

    try:
        import yaml  # type: ignore
    except Exception:
        return cfg

    try:
        with cfg_path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
    except Exception:
        return cfg

    agent_cfg = raw.get("agent", {}) if isinstance(raw, dict) else {}
    memory_cfg = agent_cfg.get("memory", {}) if isinstance(agent_cfg, dict) else {}
    attach_cfg = agent_cfg.get("attachments", {}) if isinstance(agent_cfg, dict) else {}

    cfg["memory_store_path"] = str(memory_cfg.get("store_path", cfg["memory_store_path"]))
    cfg["upload_root"] = str(attach_cfg.get("upload_root", cfg["upload_root"]))

    return cfg


runtime = _load_runtime_config()
project_root = _project_root()
store = ConversationStore((project_root / runtime["memory_store_path"]).resolve())
attachment_mgr = AttachmentManager((project_root / runtime["upload_root"]).resolve(), store)

app = FastAPI(title="SpecChat API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

web_root = Path(__file__).resolve().parent / "web"
app.mount("/static", StaticFiles(directory=str(web_root)), name="static")
assets_root = project_root / "src" / "agent" / "assets"
app.mount("/files", StaticFiles(directory=str(assets_root)), name="files")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(str(web_root / "index.html"))


@app.post("/api/sessions/new")
def new_session() -> JSONResponse:
    sid = f"sess_{uuid4().hex[:10]}"
    store.create_session(sid)
    return JSONResponse({"session_id": sid})


@app.get("/api/sessions")
def list_sessions() -> JSONResponse:
    return JSONResponse({"sessions": store.list_sessions()})


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str) -> JSONResponse:
    payload = store.get_session_payload(session_id)
    return JSONResponse(payload)


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str) -> JSONResponse:
    try:
        deleted = store.delete_session(session_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="session not found")

    # Remove all files for this session under upload root.
    sid_dir = (project_root / runtime["upload_root"] / session_id).resolve()
    if sid_dir.exists() and sid_dir.is_dir():
        shutil.rmtree(sid_dir, ignore_errors=True)

    # Best effort cleanup for any stale attachment files outside sid dir.
    for p in deleted.get("attachment_paths", []):
        try:
            f = Path(p)
            if f.exists() and f.is_file():
                f.unlink(missing_ok=True)
        except Exception:
            pass

    return JSONResponse({"ok": True, "session_id": session_id})


@app.post("/api/attachments/upload")
async def upload_attachment(
    session_id: str = Form(...),
    file: UploadFile = File(...),
) -> JSONResponse:
    name = file.filename or "upload.png"
    if not name.lower().endswith(".png"):
        raise HTTPException(status_code=400, detail="Only .png is supported in v1")

    tmp_dir = (project_root / "src" / "agent" / "assets" / "uploads" / "_tmp").resolve()
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_file = tmp_dir / f"tmp_{uuid4().hex[:8]}_{name}"

    with tmp_file.open("wb") as f:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)

    rec = attachment_mgr.ingest(session_id=session_id, source_path=tmp_file)
    try:
        tmp_file.unlink(missing_ok=True)
    except Exception:
        pass

    return JSONResponse(
        {
            "attachment_id": rec.attachment_id,
            "original_name": rec.original_name,
            "stored_path": rec.stored_path,
        }
    )


@app.post("/api/chat/stream")
def chat_stream(payload: dict) -> StreamingResponse:
    session_id = str(payload.get("session_id", "default"))
    query = str(payload.get("query", "")).strip()
    if not query:
        raise HTTPException(status_code=400, detail="query is required")

    attachment_ref = payload.get("attachment_ref")

    def event_stream():
        phase = "thought"
        try:
            for chunk in stream_chat(
                query=query,
                image_path=None,
                session_id=session_id,
                attachment_paths=None,
                attachment_ref=attachment_ref,
                extra_params=None,
            ):
                if chunk.startswith("[结果图片]"):
                    img = chunk.replace("[结果图片]", "", 1).strip()
                    data = {"type": "image", "path": img}
                    yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
                    continue

                if chunk == "[最终结果]":
                    phase = "final"
                    data = {"type": "phase", "phase": "final"}
                    yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
                    continue

                if chunk.startswith("[深度思考]"):
                    phase = "thought"
                    text = chunk.replace("[深度思考]", "", 1).strip()
                    data = {"type": "delta", "phase": "thought", "text": text + "\n"}
                    yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
                    continue

                data = {"type": "delta", "phase": phase, "text": chunk}
                yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"

            yield f"data: {json.dumps({'type': 'done'}, ensure_ascii=False)}\n\n"
        except Exception as exc:  # pragma: no cover
            data = {"type": "error", "message": str(exc)}
            yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
