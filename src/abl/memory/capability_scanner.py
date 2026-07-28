"""Codebase capability scanner for ABL self-awareness.

Scans src/abl/cli/_app.py for registered CLI commands and agent configs
for model assignments. Produces a capabilities dict that Lis can inject
into agent context so agents know what ABL can actually do.

VOX.4d — v0.11 "Aletheia"
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore[assignment]

try:
    import tomllib
except ImportError:
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ImportError:  # pragma: no cover
        tomllib = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CLI_APP_PATH = PROJECT_ROOT / "src" / "abl" / "cli" / "_app.py"
CONFIG_DIR = PROJECT_ROOT / "config"
CAPABILITIES_PATH = CONFIG_DIR / "capabilities.yaml"

# Commands known to be deprecated (AD-251)
DEPRECATED_COMMANDS = {"ask"}

# Pattern: @app.command() or @app.command(name="foo")
_COMMAND_PATTERN = re.compile(
    r'@app\.command\(\s*(?:name\s*=\s*["\']([^"\']+)["\'])?\s*\)\s*\n'
    r'def\s+(\w+)\s*\(',
)

# Pattern for docstring on the line(s) after def
_DOCSTRING_PATTERN = re.compile(r'^\s+"""(.+?)"""', re.MULTILINE)


def scan_cli_commands(cli_path: Path | None = None) -> dict[str, dict[str, str]]:
    """Scan CLI app file for registered @app.command entries.

    Args:
        cli_path: Path to the CLI app file. Defaults to src/abl/cli/_app.py.

    Returns:
        Dict mapping command name -> {status, description}.
    """
    target = cli_path or CLI_APP_PATH

    if not target.exists():
        logger.warning("CLI app not found: %s", target)
        return {}

    try:
        source = target.read_text(encoding="utf-8")
    except Exception as exc:
        logger.warning("Failed to read CLI app %s: %s", target, exc)
        return {}

    commands: dict[str, dict[str, str]] = {}

    for match in _COMMAND_PATTERN.finditer(source):
        explicit_name = match.group(1)
        func_name = match.group(2)
        command_name = explicit_name or func_name

        # Extract docstring: search after the match
        after_match = source[match.end():]
        doc_match = _DOCSTRING_PATTERN.search(after_match[:500])
        description = doc_match.group(1).strip() if doc_match else ""

        if command_name in DEPRECATED_COMMANDS:
            status = "deprecated"
        else:
            status = "active"

        commands[command_name] = {
            "status": status,
            "description": description,
        }

    logger.info("Scanned %d CLI commands from %s", len(commands), target)
    return commands


def scan_agent_configs(config_dir: Path | None = None) -> dict[str, dict[str, str]]:
    """Scan agent TOML config files for model assignments.

    Args:
        config_dir: Directory containing agent TOML files. Defaults to config/.

    Returns:
        Dict mapping agent name -> {model, status}.
    """
    if tomllib is None:
        logger.warning("tomllib/tomli not available — cannot scan agent configs")
        return {}

    target_dir = config_dir or CONFIG_DIR
    agents: dict[str, dict[str, str]] = {}
    agent_files = ["aurora.toml", "borea.toml", "lis.toml"]

    for filename in agent_files:
        filepath = target_dir / filename
        agent_name = filename.replace(".toml", "")

        if not filepath.exists():
            agents[agent_name] = {"model": "unknown", "status": "missing"}
            continue

        try:
            raw = filepath.read_bytes()
            data = tomllib.loads(raw.decode("utf-8"))
            model = data.get("model", "unknown")
            agents[agent_name] = {"model": model, "status": "active"}
        except Exception as exc:
            logger.warning("Failed to parse %s: %s", filepath, exc)
            agents[agent_name] = {"model": "unknown", "status": "error"}

    logger.info("Scanned %d agent configs from %s", len(agents), target_dir)
    return agents


def build_capabilities(
    cli_path: Path | None = None,
    config_dir: Path | None = None,
) -> dict[str, Any]:
    """Build full capabilities dict from codebase scan.

    Returns:
        Dict with 'cli_commands' and 'agents' keys.
    """
    return {
        "cli_commands": scan_cli_commands(cli_path),
        "agents": scan_agent_configs(config_dir),
    }


def save(
    capabilities: dict[str, Any] | None = None,
    output_path: Path | None = None,
) -> Path:
    """Save capabilities dict as YAML.

    Args:
        capabilities: Pre-built capabilities dict, or None to scan fresh.
        output_path: Where to write. Defaults to config/capabilities.yaml.

    Returns:
        Path to the written file.

    Raises:
        RuntimeError: If PyYAML is not installed.
    """
    if yaml is None:
        raise RuntimeError("PyYAML required to save capabilities YAML")

    caps = capabilities if capabilities is not None else build_capabilities()
    target = output_path or CAPABILITIES_PATH

    target.parent.mkdir(parents=True, exist_ok=True)

    header = (
        "# ABL Capability Map — auto-generated from codebase scan\n"
        "# Used by Lis to help agents answer 'can you do X?' honestly\n"
        "# Regenerate: python -m abl.memory.capability_scanner\n\n"
    )

    body = yaml.dump(caps, default_flow_style=False, sort_keys=False)
    target.write_text(header + body, encoding="utf-8")

    logger.info("Saved capabilities to %s", target)
    return target


if __name__ == "__main__":
    caps = build_capabilities()
    out = save(caps)
    print(f"Capabilities written to {out}")
    print(f"  CLI commands: {len(caps.get('cli_commands', {}))}")
    print(f"  Agents: {len(caps.get('agents', {}))}")
