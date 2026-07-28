"""S.5 — InjectionDefenseIntegration: wires PromptInjectionFilter into external input paths."""

from __future__ import annotations

import functools
import logging
from typing import Any, Callable

from abl.safety.injection_filter import FilterResult, PromptInjectionFilter

logger = logging.getLogger(__name__)


class InputBlockedError(Exception):
    """Raised when external input is blocked by the injection filter."""

    def __init__(self, flags: list[str], risk_score: float = 0.0) -> None:
        self.flags = flags
        self.risk_score = risk_score
        super().__init__(f"Input blocked (score={risk_score:.2f}): {', '.join(flags)}")


def external_input(filter_instance: PromptInjectionFilter):
    """Decorator that wraps input handlers with injection filtering.

    Works with both sync and async functions. The first argument
    of the wrapped function must be the input text.
    """
    def decorator(fn: Callable) -> Callable:
        if _is_async(fn):
            @functools.wraps(fn)
            async def async_wrapper(input_text: str, *args: Any, **kwargs: Any) -> Any:
                result = filter_instance.filter(input_text)
                if result.blocked:
                    raise InputBlockedError(result.flags, result.risk_score)
                return await fn(result.sanitized_input, *args, **kwargs)
            return async_wrapper
        else:
            @functools.wraps(fn)
            def sync_wrapper(input_text: str, *args: Any, **kwargs: Any) -> Any:
                result = filter_instance.filter(input_text)
                if result.blocked:
                    raise InputBlockedError(result.flags, result.risk_score)
                return fn(result.sanitized_input, *args, **kwargs)
            return sync_wrapper
    return decorator


def filter_sun_channel_input(
    filter_instance: PromptInjectionFilter,
    content: str,
    level: str,
) -> FilterResult:
    """Filter Sun Channel input. All levels get filtered for defense in depth.

    Returns FilterResult. Caller decides action based on level:
      L1/L2: block if result.blocked
      L3: block if result.blocked (even the operator's input is sanitized)
    """
    result = filter_instance.filter(content)
    if result.blocked:
        logger.warning(
            "Sun Channel %s input BLOCKED: score=%.2f flags=%s",
            level, result.risk_score, result.flags,
        )
    return result


def _is_async(fn: Callable) -> bool:
    """Check if a function is async."""
    import asyncio
    return asyncio.iscoroutinefunction(fn)
