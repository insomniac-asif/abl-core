"""Operator profile loader and prompt injection formatter.

Loads the transcript-derived operator profile from config/operator-profile.yaml
and formats it as concise behavioral constraints for agent system prompts.

VOX.4b — v0.11 "Aletheia"
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

DEFAULT_PROFILE_PATH = Path(__file__).resolve().parents[3] / "config" / "operator-profile.yaml"


def load_profile(path: Path | None = None) -> dict[str, Any]:
    """Load operator profile from YAML file.

    Args:
        path: Path to the YAML file. Defaults to config/operator-profile.yaml.

    Returns:
        Parsed profile dict. Empty dict if file missing or unparseable.
    """
    if yaml is None:
        logger.warning("PyYAML not installed — profile loading unavailable")
        return {}

    profile_path = path or DEFAULT_PROFILE_PATH

    if not profile_path.exists():
        logger.warning("Profile not found: %s", profile_path)
        return {}

    try:
        raw = profile_path.read_text(encoding="utf-8")
        data = yaml.safe_load(raw)
        if not isinstance(data, dict):
            logger.warning("Profile YAML is not a dict: %s", profile_path)
            return {}
        logger.info("Loaded operator profile from %s", profile_path)
        return data
    except Exception as exc:
        logger.warning("Failed to load profile %s: %s", profile_path, exc)
        return {}


def get_operator_name(profile: dict[str, Any]) -> str:
    """Extract the operator name from a loaded profile.

    Returns:
        Operator name, or empty string if not found.
    """
    operator = profile.get("operator", {})
    return operator.get("name", "")


def get_frustration_triggers(profile: dict[str, Any]) -> list[str]:
    """Extract frustration trigger patterns from a loaded profile.

    Returns:
        List of pattern strings (high severity first).
    """
    knowledge = profile.get("abl_self_knowledge", {})
    triggers = knowledge.get("frustration_triggers", [])
    # Sort high severity first
    severity_order = {"high": 0, "medium": 1, "low": 2}
    sorted_triggers = sorted(
        triggers,
        key=lambda t: severity_order.get(t.get("severity", "low"), 2),
    )
    return [t["pattern"] for t in sorted_triggers if "pattern" in t]


def get_response_style_rules(profile: dict[str, Any]) -> list[str]:
    """Extract response style rules from a loaded profile.

    Returns:
        List of rule strings.
    """
    knowledge = profile.get("abl_self_knowledge", {})
    return list(knowledge.get("response_style_rules", []))


def format_prompt_injection(profile: dict[str, Any]) -> str:
    """Format the profile as concise prompt injection text.

    Produces a compact block of behavioral constraints suitable for
    appending to an agent's system prompt context.

    Args:
        profile: Loaded profile dict from load_profile().

    Returns:
        Formatted string. Empty string if profile is empty.
    """
    if not profile:
        return ""

    operator = profile.get("operator", {})
    knowledge = profile.get("abl_self_knowledge", {})

    name = operator.get("name", "Operator")
    style = knowledge.get("communication_style", {})
    msg_length = style.get("message_length", "unknown")
    topic_switch = style.get("topic_switching", "unknown")

    # Build "never" list from high-severity frustration triggers
    triggers = knowledge.get("frustration_triggers", [])
    never_items = [
        t["pattern"]
        for t in triggers
        if t.get("severity") == "high" and "pattern" in t
    ]

    # Build response rules
    rules = knowledge.get("response_style_rules", [])

    lines = [
        "## Operator Communication Profile",
        f"{name} communicates: {msg_length}, {topic_switch}.",
    ]

    if rules:
        lines.append("Response rules: " + "; ".join(rules[:3]) + ".")

    if never_items:
        lines.append("Never: " + ", ".join(never_items) + ".")

    lines.append("If wrong: acknowledge, fix, don't repeat the mistake.")

    return "\n".join(lines)
