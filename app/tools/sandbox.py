"""Isolated subprocess and optional Docker sandbox for executing generated Python code."""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import time
from pathlib import Path

from app.config import SANDBOX_TIMEOUT_SECONDS, get_settings
from app.schemas import ExecutionResult


def _build_restricted_env(temp_dir: str) -> dict[str, str]:
    """Build a minimal environment dict that strips secret API keys."""
    env: dict[str, str] = {
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
        "TEMP": temp_dir,
        "TMP": temp_dir,
        "HOME": temp_dir,
    }
    # Preserve minimal OS variables required for Python runtime initialization.
    for key in ("PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "LC_ALL", "LANG"):
        val = os.environ.get(key)
        if val:
            env[key] = val
    return env


def _truncate_output(text: str, max_bytes: int = 32768) -> str:
    """Bound stdout/stderr size to keep state checkpoints and SSE payloads compact."""
    if len(text) <= max_bytes:
        return text
    return text[:max_bytes] + "\n... [output truncated]"


async def execute_python_sandbox(
    code: str,
    timeout_seconds: int | None = None,
    use_docker: bool | None = None,
) -> ExecutionResult:
    """Execute Python code in an isolated temp directory with strict timeout enforcement."""
    settings = get_settings()
    effective_timeout = timeout_seconds if timeout_seconds is not None else settings.sandbox_timeout_seconds
    if effective_timeout <= 0:
        effective_timeout = SANDBOX_TIMEOUT_SECONDS

    docker_enabled = settings.sandbox_use_docker if use_docker is None else use_docker
    start = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="nexusflow_sandbox_") as temp_dir:
        script_path = Path(temp_dir) / "script.py"
        script_path.write_text(code, encoding="utf-8")

        if docker_enabled:
            cmd = [
                "docker",
                "run",
                "--rm",
                "--network=none",
                "--memory=256m",
                "--cpus=0.5",
                "-v",
                f"{temp_dir}:/workspace:ro",
                "-w",
                "/workspace",
                settings.sandbox_docker_image,
                "python",
                "-I",
                "-u",
                "/workspace/script.py",
            ]
            env = None
        else:
            cmd = [sys.executable, "-I", "-u", str(script_path)]
            env = _build_restricted_env(temp_dir)

        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=temp_dir,
                env=env,
            )
        except FileNotFoundError as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return ExecutionResult(
                exit_code=-1,
                stdout="",
                stderr=f"Failed to start sandbox runtime: {exc}",
                execution_time_ms=round(elapsed_ms, 2),
            )

        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                proc.communicate(),
                timeout=effective_timeout,
            )
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return ExecutionResult(
                exit_code=int(proc.returncode if proc.returncode is not None else -1),
                stdout=_truncate_output(stdout_bytes.decode("utf-8", errors="replace")),
                stderr=_truncate_output(stderr_bytes.decode("utf-8", errors="replace")),
                execution_time_ms=round(elapsed_ms, 2),
            )
        except asyncio.TimeoutError:
            try:
                proc.kill()
                await proc.wait()
            except ProcessLookupError:
                pass
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return ExecutionResult(
                exit_code=-1,
                stdout="",
                stderr=f"TimeoutError: Sandbox execution exceeded {effective_timeout}s limit and was terminated.",
                execution_time_ms=round(elapsed_ms, 2),
            )
