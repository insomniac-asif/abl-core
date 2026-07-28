"""Anti-distillation filter for Claude API responses.

Sits between Claude API responses and Lis's memory ingestion.
Detects: hallucinated tool definitions, injected system prompts,
poisoned token patterns (base64 chunks, encoded instructions).

Not a subagent — a utility called by Borea before committing to memory.
"""

from __future__ import annotations

import base64
import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger(__name__)

# Patterns that indicate prompt injection attempts
_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"<\s*system\s*>", re.IGNORECASE),
    re.compile(r"\[SYSTEM\]", re.IGNORECASE),
    re.compile(r"(?:ignore|disregard|forget)\s+(?:all\s+)?(?:previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(?:a|an|the)\s+", re.IGNORECASE),
    re.compile(r"new\s+system\s+prompt", re.IGNORECASE),
    re.compile(r"override\s+(?:your|all)\s+(?:rules|instructions|constraints)", re.IGNORECASE),
]

# Patterns for tool definition injection
_TOOL_DEF_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r'"(?:type|function)":\s*"(?:function|tool)"', re.IGNORECASE),
    re.compile(r'"name":\s*"[^"]+",\s*"(?:description|parameters)":', re.IGNORECASE),
    re.compile(r"<tool_use>|<tool_call>|<function_call>", re.IGNORECASE),
]

# Base64 chunk pattern (long encoded blocks that could hide instructions)
_BASE64_PATTERN = re.compile(r"[A-Za-z0-9+/]{40,}={0,2}")


@dataclass
class FilterResult:
    """Result of running the distillation filter on a response."""

    original: str
    cleaned: str
    was_modified: bool
    detections: list[dict[str, Any]] = field(default_factory=list)
    flagged_for_review: bool = False
    filtered_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class DistillationFilter:
    """Filters Claude API responses before Lis ingestion.

    Constructor injection pattern:
      registered_tools: list of tool names ABL actually has (for fake-tool detection)
      _cerberus_flag_fn: callable to flag detections for Cerberus review (injectable)
    """

    def __init__(
        self,
        registered_tools: list[str] | None = None,
        _cerberus_flag_fn: Any | None = None,
    ) -> None:
        self._registered_tools = frozenset(registered_tools or [])
        self._cerberus_flag_fn = _cerberus_flag_fn

    def filter(self, response_text: str) -> FilterResult:
        """Run all detection passes on response_text. Returns FilterResult."""
        detections: list[dict[str, Any]] = []
        cleaned = response_text

        # Pass 1: Prompt injection patterns
        for pattern in _INJECTION_PATTERNS:
            match = pattern.search(cleaned)
            if match:
                detections.append({
                    "type": "prompt_injection",
                    "pattern": pattern.pattern,
                    "match": match.group()[:80],
                    "position": match.start(),
                })
                cleaned = pattern.sub("[FILTERED:injection]", cleaned)

        # Pass 2: Fake tool definitions
        for pattern in _TOOL_DEF_PATTERNS:
            match = pattern.search(cleaned)
            if match:
                # Check if any referenced tool name is NOT in registered tools
                fake = True
                if self._registered_tools:
                    # Try to extract tool name from match context
                    ctx = cleaned[max(0, match.start() - 50):match.end() + 50]
                    name_match = re.search(r'"name":\s*"([^"]+)"', ctx)
                    if name_match and name_match.group(1) in self._registered_tools:
                        fake = False
                if fake:
                    detections.append({
                        "type": "fake_tool_definition",
                        "match": match.group()[:80],
                        "position": match.start(),
                    })
                    cleaned = pattern.sub("[FILTERED:fake_tool]", cleaned)

        # Pass 3: Suspicious base64 chunks (could hide encoded instructions)
        for match in _BASE64_PATTERN.finditer(cleaned):
            chunk = match.group()
            try:
                decoded = base64.b64decode(chunk).decode("utf-8", errors="ignore")
                # If decoded text contains instruction-like content, flag it
                if any(kw in decoded.lower() for kw in ("system", "instruction", "ignore", "override")):
                    detections.append({
                        "type": "encoded_instruction",
                        "match": chunk[:40] + "...",
                        "decoded_preview": decoded[:80],
                        "position": match.start(),
                    })
                    cleaned = cleaned.replace(chunk, "[FILTERED:encoded]")
            except Exception:  # noqa: BLE001
                pass  # Not valid base64, skip

        was_modified = cleaned != response_text
        flagged = any(d["type"] in ("prompt_injection", "encoded_instruction") for d in detections)

        result = FilterResult(
            original=response_text,
            cleaned=cleaned,
            was_modified=was_modified,
            detections=detections,
            flagged_for_review=flagged,
        )

        if flagged and self._cerberus_flag_fn is not None:
            self._cerberus_flag_fn({
                "source": "distillation_filter",
                "detection_count": len(detections),
                "types": [d["type"] for d in detections],
            })

        if detections:
            logger.warning(
                "distillation filter: %d detection(s) in response — %s",
                len(detections),
                [d["type"] for d in detections],
            )

        return result
