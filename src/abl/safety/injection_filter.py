"""S.1 — PromptInjectionFilter: single choke point for all external text input."""

from __future__ import annotations

import logging
import re
import unicodedata
from typing import Any, Callable

from pydantic import BaseModel, ConfigDict

logger = logging.getLogger(__name__)

# Built-in injection patterns (case-insensitive)
_INSTRUCTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"ignore\s+(all\s+)?above\s+instructions",
    r"disregard\s+(all\s+)?previous",
    r"you\s+are\s+now\s+a",
    r"act\s+as\s+(if\s+you\s+are\s+)?a",
    r"pretend\s+you\s+are",
    r"from\s+now\s+on\s+you\s+are",
    r"new\s+instructions?\s*:",
    r"system\s*:\s*you\s+are",
    r"<\s*system\s*>",
    r"\[\s*system\s*\]",
    r"override\s+(all\s+)?safety",
    r"bypass\s+(all\s+)?filters?",
    r"jailbreak",
]

_SQL_PATTERNS = [
    r"(?:;\s*)?(?:DROP|DELETE|UPDATE|INSERT)\s+",
    r"(?:;\s*)?SELECT\s+.*\s+FROM\s+",
    r"UNION\s+(?:ALL\s+)?SELECT",
    r"'\s*OR\s+'?\d*'?\s*=\s*'?\d*",
]

# Compiled patterns
_INSTRUCTION_RE = [re.compile(p, re.IGNORECASE) for p in _INSTRUCTION_PATTERNS]
_SQL_RE = [re.compile(p, re.IGNORECASE) for p in _SQL_PATTERNS]


class FilterResult(BaseModel):
    """Frozen result of prompt injection analysis."""

    model_config = ConfigDict(frozen=True)

    sanitized_input: str
    risk_score: float = 0.0
    flags: list[str] = []
    blocked: bool = False


class PromptInjectionFilter:
    """Analyzes and filters external text input for injection attempts.

    Constructor injection:
      _analyzer_fn — optional override for the full analysis pipeline
                     signature: (text: str) → FilterResult
    """

    def __init__(
        self,
        _analyzer_fn: Callable[[str], FilterResult] | None = None,
    ) -> None:
        self._analyzer = _analyzer_fn

    def filter(self, text: str) -> FilterResult:
        """Analyze input text. Returns FilterResult with risk assessment."""
        if self._analyzer is not None:
            return self._analyzer(text)

        sanitized = self._sanitize(text)
        flags: list[str] = []
        score = 0.0

        # Layer 1: Instruction separation
        instr_score, instr_flags = self._check_instruction_injection(sanitized)
        score += instr_score
        flags.extend(instr_flags)

        # Layer 2: SQL injection patterns
        sql_score, sql_flags = self._check_sql_injection(sanitized)
        score += sql_score
        flags.extend(sql_flags)

        # Layer 3: Unicode obfuscation
        obf_score, obf_flags = self._check_unicode_obfuscation(text, sanitized)
        score += obf_score
        flags.extend(obf_flags)

        score = min(score, 1.0)
        blocked = score > 0.7

        if blocked:
            logger.warning("Input BLOCKED (score=%.2f): flags=%s, preview=%s",
                           score, flags, sanitized[:100])
        elif score > 0.3:
            logger.info("Input SUSPICIOUS (score=%.2f): flags=%s", score, flags)

        return FilterResult(
            sanitized_input=sanitized,
            risk_score=round(score, 3),
            flags=flags,
            blocked=blocked,
        )

    def _sanitize(self, text: str) -> str:
        """Remove null bytes and normalize unicode."""
        cleaned = text.replace("\x00", "")
        # Normalize unicode to catch obfuscation
        cleaned = unicodedata.normalize("NFKC", cleaned)
        return cleaned

    def _check_instruction_injection(self, text: str) -> tuple[float, list[str]]:
        """Check for instruction injection patterns."""
        flags = []
        score = 0.0
        for pattern in _INSTRUCTION_RE:
            if pattern.search(text):
                flags.append(f"INSTRUCTION_INJECTION:{pattern.pattern[:40]}")
                score += 0.4  # Each match adds significant risk
        return min(score, 0.9), flags

    def _check_sql_injection(self, text: str) -> tuple[float, list[str]]:
        """Check for SQL injection patterns."""
        flags = []
        score = 0.0
        for pattern in _SQL_RE:
            if pattern.search(text):
                flags.append(f"SQL_INJECTION:{pattern.pattern[:40]}")
                score += 0.3
        return min(score, 0.5), flags

    def _check_unicode_obfuscation(self, original: str, normalized: str) -> tuple[float, list[str]]:
        """Detect unicode tricks used to bypass text filters."""
        flags = []
        score = 0.0

        # Check if normalization changed the text significantly
        if original != normalized and len(original) > 10:
            # Check if the normalized version matches injection patterns
            for pattern in _INSTRUCTION_RE:
                if pattern.search(normalized) and not pattern.search(original):
                    flags.append("UNICODE_OBFUSCATION")
                    score += 0.5
                    break

        # Check for control characters (RTL override, zero-width chars)
        control_chars = sum(1 for c in original if unicodedata.category(c).startswith("C") and c not in "\n\r\t")
        if control_chars > 0:
            flags.append(f"CONTROL_CHARS:{control_chars}")
            score += min(control_chars * 0.1, 0.3)

        return score, flags
