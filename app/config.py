"""Zero-cost configuration and deterministic loop guards for NexusFlow."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Literal

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()

# Deterministic loop guards (enforced defaults)
MAX_CODE_RETRIES: int = 3
SANDBOX_TIMEOUT_SECONDS: int = 15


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
        default="gemini-3.8-flash",
        description="Gemini model name (e.g. gemini-3.8-flash, gemini-4-hydrogen).",
    )

    # Groq (Free tier via GroqCloud)
    groq_api_key: str = Field(default="", description="Groq API key.")
    groq_model: str = Field(
        default="llama-3.3-70b-versatile",
        description="Groq model name.",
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


def get_llm(
    provider: str | None = None,
    temperature: float = 0.0,
) -> BaseChatModel:
    """Instantiate the configured zero-cost LLM client.

    Supports:
    - ``gemini`` via ``langchain-google-genai`` (``gemini-3.8-flash``, ``gemini-4-hydrogen``, etc.)
    - ``groq`` via ``langchain-groq``
    """
    settings = get_settings()
    chosen_provider = (provider or os.getenv("LLM_PROVIDER") or settings.llm_provider).lower()

    if chosen_provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        api_key = os.getenv("GOOGLE_API_KEY") or settings.google_api_key
        if not api_key:
            raise ValueError(
                "GOOGLE_API_KEY is required when LLM_PROVIDER='gemini'. "
                "Set it in your .env file (free tier at https://aistudio.google.com)."
            )
        model_name = os.getenv("GEMINI_MODEL") or settings.gemini_model
        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=temperature,
        )

    if chosen_provider == "groq":
        from langchain_groq import ChatGroq

        api_key = os.getenv("GROQ_API_KEY") or settings.groq_api_key
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY is required when LLM_PROVIDER='groq'. "
                "Set it in your .env file (free tier at https://console.groq.com)."
            )
        model_name = os.getenv("GROQ_MODEL") or settings.groq_model
        return ChatGroq(
            model=model_name,
            groq_api_key=api_key,
            temperature=temperature,
        )

    raise ValueError(
        f"Unsupported LLM_PROVIDER '{chosen_provider}'. Expected 'gemini' or 'groq'."
    )
