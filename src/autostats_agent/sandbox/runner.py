"""Prudent local sandbox for internal Python functions."""

from __future__ import annotations

import contextlib
import io
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from dataclasses import dataclass
from typing import Any


@dataclass
class SandboxResult:
    return_value: Any
    stdout: str
    stderr: str
    elapsed_seconds: float
    timed_out: bool = False
    error: str | None = None


class LocalSandboxRunner:
    """Runs trusted internal callables with timeout and captured output."""

    def __init__(self, timeout_seconds: int = 120) -> None:
        self.timeout_seconds = timeout_seconds

    def run_callable(self, func: Callable[..., Any], *args: Any, **kwargs: Any) -> SandboxResult:
        stdout = io.StringIO()
        stderr = io.StringIO()
        started = time.perf_counter()

        def invoke() -> Any:
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                return func(*args, **kwargs)

        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(invoke)
        try:
            value = future.result(timeout=self.timeout_seconds)
            return SandboxResult(
                return_value=value,
                stdout=stdout.getvalue(),
                stderr=stderr.getvalue(),
                elapsed_seconds=time.perf_counter() - started,
            )
        except TimeoutError:
            future.cancel()
            return SandboxResult(
                return_value=None,
                stdout=stdout.getvalue(),
                stderr=stderr.getvalue(),
                elapsed_seconds=time.perf_counter() - started,
                timed_out=True,
                error=f"Timed out after {self.timeout_seconds} seconds.",
            )
        except Exception as exc:  # pragma: no cover - error path is surfaced in reports
            return SandboxResult(
                return_value=None,
                stdout=stdout.getvalue(),
                stderr=stderr.getvalue(),
                elapsed_seconds=time.perf_counter() - started,
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
