"""Cyclic LangGraph StateGraph wiring and SqliteSaver checkpointing for NexusFlow."""

from __future__ import annotations

import sqlite3
from contextlib import asynccontextmanager
from functools import partial
from typing import Any, AsyncIterator, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph

from app.config import MAX_CODE_RETRIES, get_settings
from app.graph.nodes import (
    coder_node,
    executor_node,
    planner_node,
    researcher_node,
    synthesizer_node,
)
from app.schemas import NexusState


def route_after_execution(state: NexusState) -> Literal["coder", "synthesizer"]:
    """Route back to coder on failure while retry_count < MAX_CODE_RETRIES, else synthesize."""
    settings = get_settings()
    max_retries = settings.max_code_retries or MAX_CODE_RETRIES
    execution_result = state.get("execution_result")
    retry_count = state.get("retry_count", 0)

    if execution_result is not None and execution_result.exit_code != 0 and retry_count < max_retries:
        return "coder"
    return "synthesizer"


def build_workflow(llm: BaseChatModel | None = None) -> StateGraph:
    """Construct the cyclic NexusFlow StateGraph (uncompiled)."""
    workflow = StateGraph(NexusState)

    if llm is not None:
        workflow.add_node("planner", partial(planner_node, llm=llm))
        workflow.add_node("researcher", partial(researcher_node, llm=llm))
        workflow.add_node("coder", partial(coder_node, llm=llm))
        workflow.add_node("executor", executor_node)
        workflow.add_node("synthesizer", partial(synthesizer_node, llm=llm))
    else:
        workflow.add_node("planner", planner_node)
        workflow.add_node("researcher", researcher_node)
        workflow.add_node("coder", coder_node)
        workflow.add_node("executor", executor_node)
        workflow.add_node("synthesizer", synthesizer_node)

    workflow.add_edge(START, "planner")
    workflow.add_edge("planner", "researcher")
    workflow.add_edge("researcher", "coder")
    workflow.add_edge("coder", "executor")
    workflow.add_conditional_edges(
        "executor",
        route_after_execution,
        {
            "coder": "coder",
            "synthesizer": "synthesizer",
        },
    )
    workflow.add_edge("synthesizer", END)
    return workflow


def create_sqlite_checkpointer(db_path: str | None = None) -> SqliteSaver:
    """Create a persistent SqliteSaver backed by ``checkpoints.db``."""
    settings = get_settings()
    path = db_path or settings.checkpoint_db_path
    conn = sqlite3.connect(path, check_same_thread=False)
    return SqliteSaver(conn)


def compile_graph(
    checkpointer: Any = None,
    db_path: str | None = None,
    llm: BaseChatModel | None = None,
) -> Any:
    """Compile the NexusFlow graph with SqliteSaver checkpointing."""
    workflow = build_workflow(llm=llm)
    saver = checkpointer if checkpointer is not None else create_sqlite_checkpointer(db_path=db_path)
    return workflow.compile(checkpointer=saver)


@asynccontextmanager
async def open_async_graph(
    db_path: str | None = None,
    llm: BaseChatModel | None = None,
) -> AsyncIterator[Any]:
    """Async context manager yielding a compiled graph backed by AsyncSqliteSaver."""
    settings = get_settings()
    path = db_path or settings.checkpoint_db_path
    workflow = build_workflow(llm=llm)
    async with AsyncSqliteSaver.from_conn_string(path) as checkpointer:
        yield workflow.compile(checkpointer=checkpointer)
