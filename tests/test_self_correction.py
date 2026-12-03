"""Verification tests for cyclic self-correction and loop guards in NexusFlow."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage

from app.config import MAX_CODE_RETRIES
from app.graph.workflow import open_async_graph
from app.schemas import (
    CodeSubmission,
    ExecutionPlan,
    NumericalDataPoint,
    ResearchFindings,
    ResearchTask,
)
from app.tools.web_search import SearchPageResult


class _StructuredFakeRunnable:
    """Mimics LangChain's `.with_structured_output(schema)` runnable."""

    def __init__(self, schema: type[Any], parent: "FakeCyclicLLM") -> None:
        self.schema = schema
        self.parent = parent

    async def ainvoke(self, messages: list[Any], **kwargs: Any) -> Any:
        prompt_text = "\n".join(str(getattr(m, "content", m)) for m in messages)
        self.parent.recorded_prompts.append((self.schema.__name__, prompt_text))

        if self.schema is ExecutionPlan:
            return ExecutionPlan(
                sub_queries=[
                    ResearchTask(
                        sub_query="solar output 2024 test metric",
                        rationale="Obtain baseline figures for verification calculation.",
                    )
                ],
                coding_objective="Compute average output across active units.",
                expected_output_format="Average: <float>",
            )

        if self.schema is ResearchFindings:
            return ResearchFindings(
                sub_query="solar output 2024 test metric",
                synthesized_facts=["Total output reached 100 MWh across 4 active arrays."],
                source_urls=["https://example.org/solar-2024"],
                key_numerical_data=[
                    NumericalDataPoint(label="total_output", value="100", unit="MWh"),
                    NumericalDataPoint(label="active_arrays", value="4", unit="units"),
                ],
            )

        if self.schema is CodeSubmission:
            attempt = self.parent.coder_calls
            self.parent.coder_calls += 1

            if self.parent.always_fail:
                return CodeSubmission(
                    script=(
                        "data = {'total_output': 100}\n"
                        "print(data['missing_key'])\n"
                    ),
                    required_libraries=[],
                    explanation=f"Broken script attempt {attempt + 1} raising KeyError.",
                )

            if attempt == 0:
                return CodeSubmission(
                    script=(
                        "total_output = 100\n"
                        "active_arrays = 0  # Bug: triggers ZeroDivisionError\n"
                        "avg = total_output / active_arrays\n"
                        "print(f'Average: {avg:.2f}')\n"
                    ),
                    required_libraries=[],
                    explanation="Initial computation script.",
                )

            # Verify that stderr from the failed sandbox execution was fed back to the Coder.
            assert "ZeroDivisionError" in prompt_text, (
                "Expected previous ZeroDivisionError traceback in Coder self-correction prompt."
            )
            return CodeSubmission(
                script=(
                    "total_output = 100\n"
                    "active_arrays = 4\n"
                    "avg = total_output / active_arrays if active_arrays else 0.0\n"
                    "print(f'Average: {avg:.2f}')\n"
                ),
                required_libraries=[],
                explanation="Fixed division by zero by using verified active_arrays=4 with guard.",
            )

        raise TypeError(f"Unsupported schema in FakeCyclicLLM: {self.schema}")


class FakeCyclicLLM:
    """Deterministic fake LLM supporting `.with_structured_output()` and `.ainvoke()`."""

    def __init__(self, *, always_fail: bool = False) -> None:
        self.always_fail = always_fail
        self.coder_calls = 0
        self.recorded_prompts: list[tuple[str, str]] = []

    def with_structured_output(self, schema: type[Any], **kwargs: Any) -> _StructuredFakeRunnable:
        return _StructuredFakeRunnable(schema=schema, parent=self)

    async def ainvoke(self, messages: list[Any], **kwargs: Any) -> AIMessage:
        prompt_text = "\n".join(str(getattr(m, "content", m)) for m in messages)
        self.recorded_prompts.append(("Synthesizer", prompt_text))
        return AIMessage(
            content=(
                "# NexusFlow Verified Report\n\n"
                "- Source: https://example.org/solar-2024\n"
                "- Computed Output: Average: 25.00\n"
            )
        )


def _mock_external_io(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub vector memory and DuckDuckGo network IO so tests stay deterministic and offline."""

    async def fake_search_and_fetch(query: str, max_results: int = 3, **kwargs: Any) -> list[SearchPageResult]:
        return [
            SearchPageResult(
                title="Solar 2024 Output",
                url="https://example.org/solar-2024",
                snippet="Total output reached 100 MWh across 4 active arrays.",
                content="Total output reached 100 MWh across 4 active arrays.",
                fetch_status="ok",
            )
        ]

    monkeypatch.setattr("app.graph.nodes.retrieve_context", lambda query, k=4: [])
    monkeypatch.setattr("app.graph.nodes.store_findings", lambda query, findings: 1)
    monkeypatch.setattr("app.graph.nodes.search_and_fetch", fake_search_and_fetch)


@pytest.mark.asyncio
async def test_coder_self_corrects_zero_division_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify executor stderr routes back to coder, which patches ZeroDivisionError and passes."""
    _mock_external_io(monkeypatch)
    fake_llm = FakeCyclicLLM(always_fail=False)
    db_path = str(tmp_path / "test_checkpoints.db")

    initial_state = {
        "query": "Verify 2024 solar output average per array",
        "messages": [],
        "plan": None,
        "research_notes": [],
        "current_code": None,
        "execution_result": None,
        "retry_count": 0,
        "final_report": "",
        "trace_events": [],
    }
    config = {"configurable": {"thread_id": "test-self-correction-1"}}

    visited_nodes: list[str] = []
    executor_results: list[dict[str, Any]] = []

    async with open_async_graph(db_path=db_path, llm=fake_llm) as graph:
        async for chunk in graph.astream(initial_state, config=config, stream_mode="updates"):
            for node_name, update in chunk.items():
                visited_nodes.append(node_name)
                if node_name == "executor" and "execution_result" in update:
                    res = update["execution_result"]
                    executor_results.append(
                        {
                            "exit_code": res.exit_code,
                            "stdout": res.stdout,
                            "stderr": res.stderr,
                            "retry_count": update["retry_count"],
                        }
                    )

        final_snapshot = await graph.aget_state(config)
        final_values = final_snapshot.values

    assert visited_nodes == [
        "planner",
        "researcher",
        "coder",
        "executor",
        "coder",
        "executor",
        "synthesizer",
    ]
    assert len(executor_results) == 2
    assert executor_results[0]["exit_code"] != 0
    assert "ZeroDivisionError" in executor_results[0]["stderr"]
    assert executor_results[0]["retry_count"] == 1

    assert executor_results[1]["exit_code"] == 0
    assert "Average: 25.00" in executor_results[1]["stdout"]
    assert executor_results[1]["retry_count"] == 1

    assert fake_llm.coder_calls == 2
    assert final_values["retry_count"] == 1
    assert "Average: 25.00" in final_values["final_report"]


@pytest.mark.asyncio
async def test_max_code_retries_guard_stops_infinite_loop(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify conditional edge halts retries once retry_count reaches MAX_CODE_RETRIES."""
    _mock_external_io(monkeypatch)
    fake_llm = FakeCyclicLLM(always_fail=True)
    db_path = str(tmp_path / "test_guard_checkpoints.db")

    initial_state = {
        "query": "Trigger repeated KeyError to verify MAX_CODE_RETRIES guard",
        "messages": [],
        "plan": None,
        "research_notes": [],
        "current_code": None,
        "execution_result": None,
        "retry_count": 0,
        "final_report": "",
        "trace_events": [],
    }
    config = {"configurable": {"thread_id": "test-max-retries"}}

    visited_nodes: list[str] = []
    async with open_async_graph(db_path=db_path, llm=fake_llm) as graph:
        async for chunk in graph.astream(initial_state, config=config, stream_mode="updates"):
            visited_nodes.extend(chunk.keys())

        final_values = (await graph.aget_state(config)).values

    assert visited_nodes.count("executor") == MAX_CODE_RETRIES
    assert visited_nodes.count("coder") == MAX_CODE_RETRIES
    assert visited_nodes[-1] == "synthesizer"
    assert final_values["retry_count"] == MAX_CODE_RETRIES
    assert final_values["execution_result"].exit_code != 0
    assert "KeyError" in final_values["execution_result"].stderr
