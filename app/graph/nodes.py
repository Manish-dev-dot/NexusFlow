"""Specialized LangGraph agent nodes for NexusFlow."""

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from app.config import get_llm
from app.memory.vector_store import retrieve_context, store_findings
from app.schemas import (
    CodeSubmission,
    ExecutionPlan,
    ExecutionResult,
    NexusState,
    ResearchFindings,
    ResearchTask,
)
from app.tools.sandbox import execute_python_sandbox
from app.tools.web_search import SearchPageResult, search_and_fetch

logger = logging.getLogger(__name__)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resolve_llm(config: RunnableConfig | None, llm_override: BaseChatModel | None = None) -> BaseChatModel:
    """Resolve an LLM instance from explicit override, runnable config, or app settings."""
    if llm_override is not None:
        return llm_override
    if config and isinstance(config, dict):
        configurable = config.get("configurable") or {}
        if configurable.get("llm") is not None:
            return configurable["llm"]
    return get_llm()


def _make_trace(node: str, status: str, summary: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "timestamp": _utc_now(),
        "node": node,
        "status": status,
        "summary": summary,
        "payload": payload or {},
    }


async def planner_node(
    state: NexusState,
    config: Optional[RunnableConfig] = None,
    *,
    llm: Optional[BaseChatModel] = None,
) -> dict[str, Any]:
    """Retrieve prior ChromaDB context and produce a structured ExecutionPlan."""
    query = state["query"]
    prior_context: list[dict[str, Any]] = []
    try:
        prior_context = await asyncio.to_thread(retrieve_context, query, 4)
    except Exception as exc:
        logger.warning("Failed to retrieve ChromaDB context: %s", exc)

    context_text = (
        "\n\n".join(item["document"] for item in prior_context if item.get("document"))
        if prior_context
        else "No prior research memory found."
    )

    model = _resolve_llm(config, llm)
    structured_planner = model.with_structured_output(ExecutionPlan)

    system_prompt = (
        "You are the NexusFlow Lead Research Planner. "
        "Given a user query and any prior research memory, design a concise, actionable ExecutionPlan.\n"
        "- Break the problem into 1 to 4 targeted web search sub-queries.\n"
        "- Define a clear coding_objective for a self-contained Python 3.11+ script (using standard library only) "
        "that verifies, computes, or models quantitative insights from the research.\n"
        "- Specify the expected_output_format that the Python script should print to stdout."
    )
    user_prompt = (
        f"User Query:\n{query}\n\n"
        f"Prior Local Vector Memory (ChromaDB):\n{context_text}"
    )

    plan: ExecutionPlan = await structured_planner.ainvoke(
        [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    )

    trace = _make_trace(
        node="planner",
        status="completed",
        summary=f"Planned {len(plan.sub_queries)} sub-queries (retrieved {len(prior_context)} memory chunks).",
        payload=plan.model_dump(),
    )
    return {
        "plan": plan,
        "retry_count": state.get("retry_count", 0),
        "messages": [
            AIMessage(
                content=(
                    f"[Planner] Created plan with {len(plan.sub_queries)} sub-queries. "
                    f"Coding objective: {plan.coding_objective}"
                )
            )
        ],
        "trace_events": [trace],
    }


async def _research_single_task(
    task: ResearchTask,
    structured_researcher: Any,
) -> ResearchFindings:
    """Execute web search and synthesize structured ResearchFindings for one sub-query."""
    pages: list[SearchPageResult] = await search_and_fetch(task.sub_query, max_results=3)

    if not pages:
        return ResearchFindings(
            sub_query=task.sub_query,
            synthesized_facts=["No web search results returned for this sub-query."],
            source_urls=[],
            key_numerical_data=[],
        )

    evidence_blocks = []
    for idx, page in enumerate(pages, start=1):
        evidence_blocks.append(
            f"[Source {idx}] Title: {page.title}\n"
            f"URL: {page.url}\n"
            f"Status: {page.fetch_status}\n"
            f"Content:\n{page.content}"
        )
    evidence_text = "\n\n---\n\n".join(evidence_blocks)

    system_prompt = (
        "You are the NexusFlow Research Analyst. "
        "Synthesize accurate, verifiable facts, exact source URLs, and key numerical data from the search evidence. "
        "Do not fabricate URLs or numbers not present in the evidence."
    )
    user_prompt = (
        f"Sub-query: {task.sub_query}\n"
        f"Rationale: {task.rationale}\n\n"
        f"Web Evidence:\n{evidence_text}"
    )

    findings: ResearchFindings = await structured_researcher.ainvoke(
        [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    )
    return findings


async def researcher_node(
    state: NexusState,
    config: Optional[RunnableConfig] = None,
    *,
    llm: Optional[BaseChatModel] = None,
) -> dict[str, Any]:
    """Run DuckDuckGo research for each planned sub-query and persist findings to ChromaDB."""
    plan = state.get("plan")
    query = state["query"]
    tasks = plan.sub_queries if plan else [ResearchTask(sub_query=query, rationale="Direct user query")]

    model = _resolve_llm(config, llm)
    structured_researcher = model.with_structured_output(ResearchFindings)

    findings_list: list[ResearchFindings] = await asyncio.gather(
        *[_research_single_task(task, structured_researcher) for task in tasks]
    )

    stored_count = 0
    try:
        stored_count = await asyncio.to_thread(store_findings, query, findings_list)
    except Exception as exc:
        logger.warning("Failed to store findings in ChromaDB: %s", exc)

    trace = _make_trace(
        node="researcher",
        status="completed",
        summary=f"Synthesized {len(findings_list)} research findings ({stored_count} stored to ChromaDB).",
        payload={"findings": [f.model_dump() for f in findings_list], "stored_count": stored_count},
    )
    return {
        "research_notes": findings_list,
        "messages": [
            AIMessage(
                content=f"[Researcher] Completed {len(findings_list)} sub-queries and persisted {stored_count} entries."
            )
        ],
        "trace_events": [trace],
    }


async def coder_node(
    state: NexusState,
    config: Optional[RunnableConfig] = None,
    *,
    llm: Optional[BaseChatModel] = None,
) -> dict[str, Any]:
    """Generate a Python verification script, or repair failed code using stderr traceback."""
    query = state["query"]
    plan = state.get("plan")
    research_notes = state.get("research_notes", [])
    retry_count = state.get("retry_count", 0)
    previous_code = state.get("current_code")
    previous_result = state.get("execution_result")

    notes_text = "\n\n".join(
        f"Sub-query: {note.sub_query}\n"
        f"Facts: {'; '.join(note.synthesized_facts)}\n"
        f"Numbers: {', '.join(f'{m.label}={m.value} {m.unit}'.strip() for m in note.key_numerical_data)}\n"
        f"Sources: {', '.join(note.source_urls)}"
        for note in research_notes
    ) or "No structured research notes provided."

    model = _resolve_llm(config, llm)
    structured_coder = model.with_structured_output(CodeSubmission)

    if retry_count > 0 and previous_result is not None and previous_code is not None:
        system_prompt = (
            "You are the NexusFlow Self-Correction Python Engineer. "
            "Your previous Python script failed in the sandbox. "
            "Carefully analyze the stderr traceback, fix the root cause, and output a complete, "
            "self-contained Python 3.11+ script using ONLY Python standard library modules. "
            "Ensure the script handles edge cases cleanly and prints clear output to stdout."
        )
        user_prompt = (
            f"Original Query: {query}\n"
            f"Coding Objective: {plan.coding_objective if plan else 'Compute and verify research findings.'}\n"
            f"Retry Attempt: {retry_count}\n\n"
            f"Previous Script:\n```python\n{previous_code.script}\n```\n\n"
            f"Previous Exit Code: {previous_result.exit_code}\n"
            f"Previous Stdout:\n{previous_result.stdout}\n\n"
            f"Previous Stderr Traceback:\n{previous_result.stderr}\n\n"
            f"Research Notes:\n{notes_text}"
        )
        status = "self_correcting"
    else:
        system_prompt = (
            "You are the NexusFlow Python Engineer. "
            "Write a clean, self-contained Python 3.11+ script using ONLY Python standard library modules "
            "(e.g., math, statistics, json, datetime, collections, decimal) to compute, verify, or model "
            "the numerical data and objective from the research findings. "
            "Do not make network requests or read external files. Print clear structured results to stdout."
        )
        user_prompt = (
            f"User Query: {query}\n"
            f"Coding Objective: {plan.coding_objective if plan else 'Verify and summarize numerical findings.'}\n"
            f"Expected Output Format: {plan.expected_output_format if plan else 'Clear structured stdout summary.'}\n\n"
            f"Research Notes:\n{notes_text}"
        )
        status = "generated"

    submission: CodeSubmission = await structured_coder.ainvoke(
        [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    )

    trace = _make_trace(
        node="coder",
        status=status,
        summary=(
            f"Patched script on retry #{retry_count}: {submission.explanation}"
            if retry_count > 0
            else f"Generated initial script ({len(submission.script.splitlines())} lines)."
        ),
        payload={"retry_count": retry_count, **submission.model_dump()},
    )
    return {
        "current_code": submission,
        "messages": [
            AIMessage(
                content=(
                    f"[Coder] {'Self-corrected' if retry_count > 0 else 'Generated'} Python script "
                    f"(attempt {retry_count + 1}): {submission.explanation}"
                )
            )
        ],
        "trace_events": [trace],
    }


async def executor_node(
    state: NexusState,
    config: Optional[RunnableConfig] = None,
) -> dict[str, Any]:
    """Execute current_code in the isolated sandbox and increment retry_count on failure."""
    current_code = state.get("current_code")
    retry_count = state.get("retry_count", 0)

    if current_code is None or not current_code.script.strip():
        result = ExecutionResult(
            exit_code=1,
            stdout="",
            stderr="No Python script was provided to execute.",
            execution_time_ms=0.0,
        )
    else:
        result = await execute_python_sandbox(current_code.script)

    next_retry_count = retry_count + 1 if result.exit_code != 0 else retry_count
    status = "succeeded" if result.exit_code == 0 else "failed"

    trace = _make_trace(
        node="executor",
        status=status,
        summary=(
            f"Sandbox execution succeeded in {result.execution_time_ms:.1f} ms."
            if result.exit_code == 0
            else f"Sandbox failed (exit_code={result.exit_code}); retry_count={next_retry_count}."
        ),
        payload={"retry_count": next_retry_count, **result.model_dump()},
    )
    return {
        "execution_result": result,
        "retry_count": next_retry_count,
        "messages": [
            AIMessage(
                content=(
                    f"[Executor] Exit code {result.exit_code} ({result.execution_time_ms:.1f} ms). "
                    + (f"Stdout: {result.stdout[:200]}" if result.exit_code == 0 else f"Stderr: {result.stderr[:300]}")
                )
            )
        ],
        "trace_events": [trace],
    }


async def synthesizer_node(
    state: NexusState,
    config: Optional[RunnableConfig] = None,
    *,
    llm: Optional[BaseChatModel] = None,
) -> dict[str, Any]:
    """Compile the final verified Markdown report combining research and execution outputs."""
    query = state["query"]
    plan = state.get("plan")
    research_notes = state.get("research_notes", [])
    current_code = state.get("current_code")
    execution_result = state.get("execution_result")
    retry_count = state.get("retry_count", 0)

    model = _resolve_llm(config, llm)

    notes_summary = "\n\n".join(
        f"### Sub-query: {note.sub_query}\n"
        f"Facts:\n" + "\n".join(f"- {fact}" for fact in note.synthesized_facts) + "\n"
        f"Numerical Data:\n" + "\n".join(
            f"- {m.label}: {m.value} {m.unit}".strip() for m in note.key_numerical_data
        ) + "\n"
        f"Sources:\n" + "\n".join(f"- {url}" for url in note.source_urls)
        for note in research_notes
    )

    exec_status = "PASSED" if execution_result and execution_result.exit_code == 0 else "FAILED"
    system_prompt = (
        "You are the NexusFlow Executive Synthesizer. "
        "Write a clear, well-structured Markdown report answering the user's query using ONLY the "
        "verified research notes and sandboxed Python execution outputs provided below. "
        "Include inline citations/URLs for factual claims, present key numerical outputs clearly, "
        "and note whether code verification passed or failed."
    )
    user_prompt = (
        f"User Query: {query}\n\n"
        f"Coding Objective: {plan.coding_objective if plan else 'N/A'}\n\n"
        f"Research Findings:\n{notes_summary}\n\n"
        f"Executed Script:\n```python\n{current_code.script if current_code else ''}\n```\n\n"
        f"Execution Status: {exec_status} (retries used: {retry_count})\n"
        f"Exit Code: {execution_result.exit_code if execution_result else 'N/A'}\n"
        f"Stdout:\n{execution_result.stdout if execution_result else ''}\n"
        f"Stderr:\n{execution_result.stderr if execution_result else ''}"
    )

    response = await model.ainvoke(
        [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    )
    report_text = response.content if isinstance(response.content, str) else str(response.content)

    trace = _make_trace(
        node="synthesizer",
        status="completed",
        summary=f"Compiled final report ({len(report_text)} chars, execution={exec_status}).",
        payload={"execution_status": exec_status, "retry_count": retry_count},
    )
    return {
        "final_report": report_text,
        "messages": [AIMessage(content="[Synthesizer] Final report compiled.")],
        "trace_events": [trace],
    }
