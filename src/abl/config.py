"""ABL configuration system — frozen Pydantic models with two-layer TOML loading."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, ValidationError

from abl.constants import DEFAULT_CONSENSUS_TIMEOUT, MAX_SPAWNED_AGENTS, SYSTEM_VERSION
from abl.providers.types import ProviderConfig


class ConfigError(Exception):
    """Raised when configuration loading or validation fails."""


# --- Config Models (all frozen) ---


class SystemConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    log_dir: str = "logs"
    memory_dir: str = "memory"
    bus_db_path: str = "bus.sqlite"
    hmac_secret: str = "abl-dev-secret-change-me"
    version: str = SYSTEM_VERSION
    max_spawned_agents: int = MAX_SPAWNED_AGENTS
    web_port: int = 8080
    screen_watch_session: str = ""  # tmux session to watch — empty = disabled


class OllamaConfig(ProviderConfig):
    base_url: str = "http://localhost:11434"
    timeout: int = 120
    health_check_interval: int = 30
    gpu_available: bool = False
    gpu_vram_mb: int = 0
    keep_alive: str = "5m"
    flash_attention: bool = False
    kv_cache_type: str = ""
    embedding_model: str = ""
    # MAC SATELLITE (Sec 6): route triplet embeddings to a dedicated endpoint
    # (e.g. the Mac at http://<MAC_IP>:11434) while chat stays on the desktop
    # GPU. Empty -> the embedder uses base_url, exactly as before. The embedder
    # ALWAYS falls back to base_url if this endpoint errors/unreachable, so a
    # sleeping Mac can never break ABL memory.
    embedding_base_url: str = ""  # falls back to base_url when empty
    # v0.16 Persona: context window per request. The composed system prompt
    # (persona + CAPABILITY_MANIFEST + RESPONSE_STYLE_RULES + memory context)
    # runs ~2-3k tokens; Ollama's small default num_ctx left almost no room
    # for generation, so answers got cut off mid-sentence. Set explicitly.
    num_ctx: int = 8192


class RemoteConfig(BaseModel):
    """Config for remote Ollama provider (e.g., Oracle Cloud via SSH tunnel)."""

    model_config = ConfigDict(frozen=True)

    base_url: str = "http://localhost:11435"
    timeout: int = 120
    latency_threshold_ms: int = 2000
    health_check_interval: int = 60


class AgentConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    model: str
    temperature: float = 0.7
    max_tokens: int = 4096
    capabilities: frozenset[str] = frozenset()
    escalation_provider: str = "none"
    system_prompt: str = ""
    provider_type: str = "local"


class ConsensusConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    timeout: int = DEFAULT_CONSENSUS_TIMEOUT
    require_human_for: list[str] = []
    require_unanimous: bool = True
    autonomy_mode: str = "supervised"


class VoiceConfig(BaseModel):
    """AD-313/316: Voice input via faster-whisper, CPU inference.

    v0.15 S6 AD-314: also carries voice-output (Piper TTS) fields.
    v0.16 S0 BL-115/116: per-agent voice trio + call mode default.
    """

    model_config = ConfigDict(frozen=True)

    # --- input (S5 AD-313/316; mode default flipped by BL-116) ---
    enabled: bool = False
    model_size: str = ""  # empty = auto-detect via select_model_for_system
    mode: str = "call"  # "call" (no wake word), "always_on" (alias), or "wake_word"
    wake_word: str = "abl"

    # --- output (S6 VT.1 AD-314; voices/output_speed added by BL-115) ---
    output_enabled: bool = False
    output_default_voice: str = "en_US-amy-medium"
    output_speed: float = 0.95
    voices: dict[str, str] = {
        "aurora": "en_US-amy-medium",
        "borea": "en_GB-jenny_dioco-medium",
        "lis": "en_US-kristin-medium",
    }
    global_mute: bool = False
    # BL-127 / Tier 2 SPEC §B — pluggable TTS backend. "piper" preserves
    # existing behavior; "kokoro" switches to Kokoro-82M (more natural
    # voices, requires kokoro-onnx + first-run ~350 MB model download).
    # See src/abl/voice/tts_backend.py for backend registry.
    tts_backend: str = "piper"


class ABLConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    system: SystemConfig = SystemConfig()
    ollama: OllamaConfig = OllamaConfig()
    remote: RemoteConfig = RemoteConfig()
    agents: dict[str, AgentConfig] = {}
    consensus: ConsensusConfig = ConsensusConfig()
    voice: VoiceConfig = VoiceConfig()
    project_root: Path


# --- Helpers ---


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override into base. Override wins for non-dict values."""
    result = dict(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _find_project_root(start: Path) -> Path:
    """Walk up from start looking for pyproject.toml. Raise ConfigError if not found."""
    current = start.resolve()
    while True:
        if (current / "pyproject.toml").exists():
            return current
        parent = current.parent
        if parent == current:
            raise ConfigError(
                f"Could not find pyproject.toml in {start} or any parent directory"
            )
        current = parent


def _read_toml(path: Path) -> dict[str, Any]:
    """Read a TOML file, returning empty dict if it doesn't exist."""
    if not path.exists():
        return {}
    with open(path, "rb") as f:
        return tomllib.load(f)


_ENV_VAR_MAP: dict[str, tuple[str, ...]] = {
    "ABL_LOG_DIR": ("system", "log_dir"),
    "ABL_MEMORY_DIR": ("system", "memory_dir"),
    "ABL_OLLAMA_BASE_URL": ("ollama", "base_url"),
    "ABL_OLLAMA_EMBED_BASE_URL": ("ollama", "embedding_base_url"),
    "ABL_OLLAMA_TIMEOUT": ("ollama", "timeout"),
    "ABL_HMAC_SECRET": ("system", "hmac_secret"),
}


def _apply_env_overrides(config_dict: dict[str, Any]) -> dict[str, Any]:
    """Apply ABL_ environment variables to the config dict."""
    for env_var, path in _ENV_VAR_MAP.items():
        value = os.environ.get(env_var)
        if value is not None:
            section, key = path
            if section not in config_dict:
                config_dict[section] = {}
            # Attempt int conversion for numeric fields
            try:
                config_dict[section][key] = int(value)
            except ValueError:
                config_dict[section][key] = value
    return config_dict


_AGENT_NAMES = ("aurora", "borea", "lis")


def _load_agent_configs(
    project_config_dir: Path, user_config_dir: Path
) -> dict[str, dict[str, Any]]:
    """Load and merge agent TOML files from project and user layers."""
    agents: dict[str, dict[str, Any]] = {}
    for name in _AGENT_NAMES:
        project_agent = _read_toml(project_config_dir / f"{name}.toml")
        user_agent = _read_toml(user_config_dir / f"{name}.toml")
        merged = _deep_merge(project_agent, user_agent) if user_agent else project_agent
        if merged:
            agents[name] = merged
    return agents


# --- Public API ---


def ensure_directories(config: ABLConfig) -> None:
    """Create log_dir and memory_dir if they don't exist."""
    root = config.project_root
    (root / config.system.log_dir).mkdir(parents=True, exist_ok=True)
    (root / config.system.memory_dir).mkdir(parents=True, exist_ok=True)


def validate_environment(config: ABLConfig) -> list[str]:
    """Check external dependencies. Returns list of error/warning strings.

    AD-294 (v0.14 S4): external escalation retired — this now only
    returns errors from provider checks. Ollama reachability is
    verified by :meth:`ABLOrchestrator._check_ollama_models` at startup.
    """
    errors: list[str] = []
    return errors


def load_config(project_root: Path | None = None) -> ABLConfig:
    """Load ABL configuration from TOML files, user overrides, and env vars.

    Loading priority (highest wins):
    1. Environment variables (ABL_ prefix)
    2. .env file in project root
    3. User TOML (~/.abl/*.toml)
    4. Project TOML (config/*.toml)
    5. Pydantic defaults
    """
    # Step 1: Discover project root
    if project_root is None:
        project_root = _find_project_root(Path.cwd())
    else:
        project_root = project_root.resolve()

    # Step 2: Load .env if present
    env_path = project_root / ".env"
    if env_path.exists():
        load_dotenv(env_path)

    # Step 3: Read project TOML
    project_config_dir = project_root / "config"
    system_config = _read_toml(project_config_dir / "system.toml")

    # Step 4: Read user TOML
    user_config_dir = Path.home() / ".abl"
    user_system = _read_toml(user_config_dir / "system.toml")

    # Step 5: Deep-merge system configs (user overrides project)
    merged = _deep_merge(system_config, user_system)

    # Step 6: Apply env var overrides
    merged = _apply_env_overrides(merged)

    # Load and merge agent configs
    agents = _load_agent_configs(project_config_dir, user_config_dir)

    # Step 7: Construct and validate ABLConfig
    try:
        config = ABLConfig(
            system=SystemConfig(**merged.get("system", {})),
            ollama=OllamaConfig(**merged.get("ollama", {})),
            remote=RemoteConfig(**merged.get("remote", {})),
            agents={name: AgentConfig(**data) for name, data in agents.items()},
            consensus=ConsensusConfig(**merged.get("consensus", {})),
            # BL-109: `[voice]` TOML section was never plumbed through
            # the config constructor, so `enabled`/`output_enabled`
            # always fell back to VoiceConfig() defaults (all False).
            # Caused "abl voice" to silently skip TTS wiring (step 13b
            # in the orchestrator) since v0.15 S5 shipped VoiceConfig.
            # Tests missed it because they construct ABLConfig directly.
            voice=VoiceConfig(**merged.get("voice", {})),
            project_root=project_root,
        )
    except ValidationError as e:
        raise ConfigError(f"Configuration validation failed:\n{e}") from e

    # Step 8: Create directories
    ensure_directories(config)

    return config
