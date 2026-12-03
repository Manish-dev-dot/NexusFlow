"""Zero-cost configuration, resilient LLM fallbacks, and deterministic loop guards for NexusFlow."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from functools import lru_cache
from typing import Any, Literal

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()

logger = logging.getLogger(__name__)

# Deterministic loop guards (enforced defaults)
MAX_CODE_RETRIES: int = 3
SANDBOX_TIMEOUT_SECONDS: int = 15

DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"
DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"


class Settings(BaseSettings):
    """Application configuration loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: Literal["gemini", "groq"] = Field(
        default="gemini",
        description="Free-tier LLM provider ('gemini' or 'groq').",
    )

    # Google Gemini (Free tier via Google AI Studio)
    google_api_key: str = Field(default="", description="Google AI Studio API key.")
    gemini_model: str = Field(
        default=DEFAULT_GEMINI_MODEL,
        description="Gemini model name (e.g. gemini-4-hydrogen, gemini-3.8-flash).",
    )

    # Groq (Free tier via GroqCloud)
    groq_api_key: str = Field(default="", description="Groq API key.")
    groq_model: str = Field(
        default=DEFAULT_GROQ_MODEL,
        description="Groq model name (e.g. qwen/qwen3.8-27b, openai/gpt-oss-120b).",
    )

    # Deterministic execution guards
    max_code_retries: int = Field(
        default=MAX_CODE_RETRIES,
        ge=1,
        le=10,
        description="Maximum self-correction retries for failed code execution.",
    )
    sandbox_timeout_seconds: int = Field(
        default=SANDBOX_TIMEOUT_SECONDS,
        ge=1,
        le=120,
        description="Hard timeout in seconds for sandboxed subprocess execution.",
    )
    sandbox_use_docker: bool = Field(
        default=False,
        description="Optional Docker container isolation for sandboxed execution.",
    )
    sandbox_docker_image: str = Field(
        default="python:3.11-slim",
        description="Docker image used when sandbox_use_docker is enabled.",
    )

    # Local zero-cost persistence paths
    chroma_persist_dir: str = Field(
        default="./chroma_data",
        description="Directory for persistent ChromaDB local vector store.",
    )
    checkpoint_db_path: str = Field(
        default="checkpoints.db",
        description="SQLite database path for LangGraph state checkpoints.",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()


def _is_valid_key(value: str | None, placeholder: str) -> bool:
    return bool(value and value.strip() and value.strip() != placeholder)


class _ResilientStructuredRunnable:
    """Executes `.with_structured_output()` runnables with automatic model failover."""

    def __init__(self, candidates: list[tuple[str, Any]]) -> None:
        self._candidates = candidates

    async def ainvoke(self, input_data: Any, **kwargs: Any) -> Any:
        last_exc: Exception | None = None
        for idx, (label, runnable) in enumerate(self._candidates):
            try:
                return await runnable.ainvoke(input_data, **kwargs)
            except Exception as exc:
                last_exc = exc
                logger.warning("Structured LLM candidate '%s' failed (%s); trying next fallback.", label, exc)
                if idx + 1 < len(self._candidates):
                    await asyncio.sleep(0.4)
        assert last_exc is not None
        raise last_exc

    def invoke(self, input_data: Any, **kwargs: Any) -> Any:
        last_exc: Exception | None = None
        for idx, (label, runnable) in enumerate(self._candidates):
            try:
                return runnable.invoke(input_data, **kwargs)
            except Exception as exc:
                last_exc = exc
                logger.warning("Structured LLM candidate '%s' failed (%s); trying next fallback.", label, exc)
                if idx + 1 < len(self._candidates):
                    time.sleep(0.4)
        assert last_exc is not None
        raise last_exc


class ResilientChatModel:
    """Wraps ordered chat model candidates with automatic cross-model/provider fallback."""

    def __init__(self, candidates: list[tuple[str, Any]]) -> None:
        if not candidates:
            raise ValueError("At least one LLM candidate is required.")
        self._candidates = candidates

    def with_structured_output(self, schema: type[Any], **kwargs: Any) -> _ResilientStructuredRunnable:
        structured: list[tuple[str, Any]] = []
        for label, model in self._candidates:
            if label.startswith("groq:") and "method" not in kwargs:
                # Groq tool-calling fails on large multiline Python strings; json_schema avoids tool_use_failed.
                structured.append((label, model.with_structured_output(schema, method="json_schema", **kwargs)))
            else:
                structured.append((label, model.with_structured_output(schema, **kwargs)))
        return _ResilientStructuredRunnable(structured)

    async def ainvoke(self, input_data: Any, **kwargs: Any) -> Any:
        last_exc: Exception | None = None
        for idx, (label, model) in enumerate(self._candidates):
            try:
                return await model.ainvoke(input_data, **kwargs)
            except Exception as exc:
                last_exc = exc
                logger.warning("Chat model candidate '%s' failed (%s); trying next fallback.", label, exc)
                if idx + 1 < len(self._candidates):
                    await asyncio.sleep(0.4)
        assert last_exc is not None
        raise last_exc

    def invoke(self, input_data: Any, **kwargs: Any) -> Any:
        last_exc: Exception | None = None
        for idx, (label, model) in enumerate(self._candidates):
            try:
                return model.invoke(input_data, **kwargs)
            except Exception as exc:
                last_exc = exc
                logger.warning("Chat model candidate '%s' failed (%s); trying next fallback.", label, exc)
                if idx + 1 < len(self._candidates):
                    time.sleep(0.4)
        assert last_exc is not None
        raise last_exc


def _build_gemini_model(model_name: str, api_key: str, temperature: float) -> Any:
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        temperature=temperature,
    )


def _build_groq_model(model_name: str, api_key: str, temperature: float) -> Any:
    from langchain_groq import ChatGroq

    return ChatGroq(
        model=model_name,
        groq_api_key=api_key,
        temperature=temperature,
    )


def get_llm(
    provider: str | None = None,
    temperature: float = 0.0,
) -> ResilientChatModel:
    """Instantiate the configured zero-cost LLM client with automatic fallbacks.

    Supports:
    - ``gemini`` via ``langchain-google-genai`` (default ``gemini-4-hydrogen``)
    - ``groq`` via ``langchain-groq`` (default ``qwen/qwen3.8-27b``)
    When both keys are configured, cross-provider failover activates automatically
    if the primary model returns transient ``503 UNAVAILABLE`` or rate-limit errors.
    """
    settings = get_settings()
    chosen_provider = (provider or os.getenv("LLM_PROVIDER") or settings.llm_provider).lower()

    google_key = os.getenv("GOOGLE_API_KEY") or settings.google_api_key
    groq_key = os.getenv("GROQ_API_KEY") or settings.groq_api_key
    has_google = _is_valid_key(google_key, "your_google_api_key_here")
    has_groq = _is_valid_key(groq_key, "your_groq_api_key_here")

    gemini_primary = os.getenv("GEMINI_MODEL") or settings.gemini_model or DEFAULT_GEMINI_MODEL
    groq_primary = os.getenv("GROQ_MODEL") or settings.groq_model or DEFAULT_GROQ_MODEL

    candidates: list[tuple[str, Any]] = []
    seen_labels: set[str] = set()

    def add_gemini(model_name: str) -> None:
        label = f"gemini:{model_name}"
        if label not in seen_labels and has_google:
            seen_labels.add(label)
            candidates.append((label, _build_gemini_model(model_name, google_key, temperature)))

    def add_groq(model_name: str) -> None:
        label = f"groq:{model_name}"
        if label not in seen_labels and has_groq:
            seen_labels.add(label)
            candidates.append((label, _build_groq_model(model_name, groq_key, temperature)))

    if chosen_provider == "gemini":
        if not has_google:
            raise ValueError(
                "GOOGLE_API_KEY is required when LLM_PROVIDER='gemini'. "
                "Set it in your .env file (free tier at https://aistudio.google.com)."
            )
        add_gemini(gemini_primary)
        add_gemini(DEFAULT_GEMINI_MODEL)
        add_gemini("gemini-4-argon")
        add_groq(groq_primary)
        add_groq(DEFAULT_GROQ_MODEL)
        add_groq("openai/gpt-oss-120b")
    elif chosen_provider == "groq":
        if not has_groq:
            raise ValueError(
                "GROQ_API_KEY is required when LLM_PROVIDER='groq'. "
                "Set it in your .env file (free tier at https://console.groq.com)."
            )
        add_groq(groq_primary)
        add_groq(DEFAULT_GROQ_MODEL)
        add_groq("openai/gpt-oss-120b")
        add_gemini(gemini_primary)
        add_gemini(DEFAULT_GEMINI_MODEL)
    else:
        raise ValueError(
            f"Unsupported LLM_PROVIDER '{chosen_provider}'. Expected 'gemini' or 'groq'."
        )

    return ResilientChatModel(candidates)
