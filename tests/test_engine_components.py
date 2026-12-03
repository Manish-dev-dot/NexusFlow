"""Component tests for sandbox isolation, ChromaDB memory, and FastAPI SSE streaming."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.main import app
from app.memory.vector_store import LocalSentenceTransformerEF, LocalVectorMemory
from app.schemas import NumericalDataPoint, ResearchFindings
from app.tools.sandbox import execute_python_sandbox
from tests.test_self_correction import FakeCyclicLLM, _mock_external_io


@pytest.mark.asyncio
async def test_sandbox_timeout_enforcement() -> None:
    """Verify infinite or long-running scripts are killed when exceeding timeout."""
    result = await execute_python_sandbox(
        "import time\ntime.sleep(5)\nprint('unreachable')\n",
        timeout_seconds=1,
    )
    assert result.exit_code == -1
    assert "TimeoutError" in result.stderr


@pytest.mark.asyncio
async def test_sandbox_strips_secret_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify API keys from host environment are never leaked into sandbox subprocesses."""
    monkeypatch.setenv("GOOGLE_API_KEY", "super-secret-google-key")
    monkeypatch.setenv("GROQ_API_KEY", "super-secret-groq-key")

    result = await execute_python_sandbox(
        "import os\nprint(os.environ.get('GOOGLE_API_KEY', 'STRIPPED'))\nprint(os.environ.get('GROQ_API_KEY', 'STRIPPED'))\n"
    )
    assert result.exit_code == 0
    assert result.stdout.strip().splitlines() == ["STRIPPED", "STRIPPED"]


def test_local_vector_memory_roundtrip(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify ChromaDB PersistentClient stores and retrieves findings across sessions."""

    class _DummyEncoder:
        def encode(self, texts: list[str], normalize_embeddings: bool = True) -> Any:
            import numpy as np

            vecs = []
            for text in texts:
                lower = text.lower()
                vecs.append(
                    np.array(
                        [
                            float("solar" in lower),
                            float("battery" in lower),
                            float("wind" in lower),
                            max(1.0, float(len(lower) % 10)),
                        ],
                        dtype=float,
                    )
                )
            return vecs

    monkeypatch.setattr(LocalSentenceTransformerEF, "_get_model", lambda self: _DummyEncoder())

    persist_dir = str(tmp_path / "chroma_test")
    mem1 = LocalVectorMemory(persist_dir=persist_dir)
    assert mem1.retrieve_context("solar energy", k=4) == []

    stored = mem1.store_findings(
        "2024 global solar growth",
        ResearchFindings(
            sub_query="solar installations 2024",
            synthesized_facts=["Global solar PV additions reached 500 GW in 2024."],
            source_urls=["https://example.org/solar"],
            key_numerical_data=[NumericalDataPoint(label="additions", value="500", unit="GW")],
        ),
    )
    assert stored == 1

    # Re-open PersistentClient from disk to verify cross-session persistence
    mem2 = LocalVectorMemory(persist_dir=persist_dir)
    hits = mem2.retrieve_context("solar PV additions", k=4)
    assert len(hits) == 1
    assert "500 GW" in hits[0]["document"]


@pytest.mark.asyncio
async def test_fastapi_ui_and_sse_stream(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify `/` serves the UI and `/api/run/stream` streams SSE node_update + done events."""
    _mock_external_io(monkeypatch)
    fake_llm = FakeCyclicLLM(always_fail=False)

    from app.graph.workflow import open_async_graph

    db_path = str(tmp_path / "api_checkpoints.db")
    monkeypatch.setattr(
        "app.main.open_async_graph",
        lambda: open_async_graph(db_path=db_path, llm=fake_llm),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        ui_resp = await client.get("/")
        assert ui_resp.status_code == 200
        assert "NexusFlow" in ui_resp.text

        health_resp = await client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "ok"

        async with client.stream(
            "POST",
            "/api/run/stream",
            json={"query": "Verify solar average", "thread_id": "sse-test-1"},
        ) as resp:
            assert resp.status_code == 200
            body = (await resp.aread()).decode("utf-8")

    assert "event: node_update" in body
    assert "event: done" in body
    assert "Average: 25.00" in body
