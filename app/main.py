"""FastAPI backend and SSE trace streaming server for NexusFlow."""

from __future__ import annotations

import json
import logging
import uuid
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException
from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import get_settings
from app.graph.workflow import open_async_graph

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="NexusFlow",
    description="Zero-cost, stateful multi-agent research and self-correcting code execution engine.",
    version="0.1.0",
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class RunRequest(BaseModel):
    """Input payload for executing a NexusFlow research and code workflow."""

    query: str = Field(..., min_length=1, description="Research and computation prompt.")
    thread_id: str | None = Field(
        default=None,
        description="Optional LangGraph checkpoint thread_id for stateful persistence.",
    )


def _format_sse(event: str, data: dict[str, Any]) -> str:
    """Format a Server-Sent Events frame."""
    encoded = json.dumps(jsonable_encoder(data), ensure_ascii=False)
    return f"event: {event}\ndata: {encoded}\n\n"


def _serialize_node_update(node_name: str, update: dict[str, Any]) -> dict[str, Any]:
    """Normalize a LangGraph node update dict into a JSON-safe SSE payload."""
    payload: dict[str, Any] = {"node": node_name}
    for key in (
        "plan",
        "research_notes",
        "current_code",
        "execution_result",
        "retry_count",
        "final_report",
        "trace_events",
    ):
        if key in update:
            val = update[key]
            if hasattr(val, "model_dump"):
                payload[key] = val.model_dump()
            elif isinstance(val, list):
                payload[key] = [
                    item.model_dump() if hasattr(item, "model_dump") else item
                    for item in val
                ]
            else:
                payload[key] = val
    return payload


@app.get("/", include_in_schema=False)
async def serve_console() -> FileResponse:
    """Serve the minimal single-page live trace console."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Trace UI not found at static/index.html")
    return FileResponse(index_path)


@app.get("/health")
async def health() -> dict[str, Any]:
    """Return service health and active configuration summary."""
    settings = get_settings()
    return {
        "status": "ok",
        "llm_provider": settings.llm_provider,
        "max_code_retries": settings.max_code_retries,
        "sandbox_timeout_seconds": settings.sandbox_timeout_seconds,
    }


@app.post("/api/run/stream")
async def run_stream(request: RunRequest) -> StreamingResponse:
    """Stream real-time LangGraph node updates, payloads, and retries via SSE."""
    thread_id = request.thread_id or f"nexus-{uuid.uuid4().hex[:12]}"

    async def event_generator() -> AsyncIterator[str]:
        initial_state: dict[str, Any] = {
            "query": request.query,
            "messages": [],
            "plan": None,
            "research_notes": [],
            "current_code": None,
            "execution_result": None,
            "retry_count": 0,
            "final_report": "",
            "trace_events": [],
        }
        config = {"configurable": {"thread_id": thread_id}}
        final_report = ""

        try:
            async with open_async_graph() as graph:
                async for chunk in graph.astream(initial_state, config=config, stream_mode="updates"):
                    for node_name, node_update in chunk.items():
                        serialized = _serialize_node_update(node_name, node_update or {})
                        if serialized.get("final_report"):
                            final_report = serialized["final_report"]
                        yield _format_sse("node_update", serialized)

            yield _format_sse(
                "done",
                {"thread_id": thread_id, "final_report": final_report},
            )
        except Exception as exc:
            logger.exception("Error during NexusFlow stream execution")
            yield _format_sse("error", {"thread_id": thread_id, "detail": str(exc)})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
