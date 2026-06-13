"""Executor / Programador agent."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from autostats_agent.sandbox.runner import LocalSandboxRunner, SandboxResult


class ExecutorAgent:
    """Runs internal analysis functions through the local sandbox."""

    def __init__(self, timeout_seconds: int = 120) -> None:
        self.runner = LocalSandboxRunner(timeout_seconds=timeout_seconds)

    def run_callable(self, func: Callable[..., Any], *args: Any, **kwargs: Any) -> SandboxResult:
        return self.runner.run_callable(func, *args, **kwargs)
