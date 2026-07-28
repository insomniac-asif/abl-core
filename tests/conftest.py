"""Shared pytest fixtures for ABL tests."""

import os

import psutil
import pytest
from pathlib import Path


# --- ChromaDB Memory Safety ---
# ChromaDB loads PyTorch + embedding model (~500MB RAM). Combined with Ollama,
# this has crashed 32GB systems. These fixtures prevent OOM during test runs.

_LOW_MEMORY_THRESHOLD_GB = 6.0


@pytest.fixture(scope="session")
def shared_chroma_client():
    """Session-scoped ChromaDB client — loads the embedding model once for all tests.

    Use this instead of creating chromadb.Client() per test to avoid repeated
    model loading overhead (~500MB each time).
    """
    chromadb = pytest.importorskip(
        "chromadb",
        reason="chromadb is an optional dependency; vector-store tests skip without it",
    )

    try:
        client = chromadb.Client()
    except Exception as exc:  # http-only client build, missing backend, etc.
        pytest.skip(f"local chromadb client unavailable: {exc}")
    yield client


@pytest.fixture(autouse=True)
def skip_chroma_low_memory(request):
    """Auto-skip tests marked with @pytest.mark.chroma if available RAM < 6GB.

    Prevents OOM crashes when running on memory-constrained systems or when
    Ollama is consuming RAM alongside the test suite.
    """
    if request.node.get_closest_marker("chroma"):
        mem = psutil.virtual_memory()
        available_gb = mem.available / (1024 ** 3)
        if available_gb < _LOW_MEMORY_THRESHOLD_GB:
            pytest.skip(
                f"Skipping ChromaDB test: only {available_gb:.1f}GB RAM available "
                f"(need {_LOW_MEMORY_THRESHOLD_GB}GB)"
            )


# --- Project Structure Fixtures ---


@pytest.fixture
def tmp_project_root(tmp_path):
    """Creates a temporary directory mimicking ABL project structure."""
    (tmp_path / "config").mkdir()
    (tmp_path / "logs").mkdir()
    (tmp_path / "memory").mkdir()
    # Write a minimal pyproject.toml so project root discovery works
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "abl"\n')
    return tmp_path


@pytest.fixture
def sample_config_toml(tmp_project_root):
    """Writes minimal valid TOML files into tmp_project_root/config/."""
    config_dir = tmp_project_root / "config"
    (config_dir / "system.toml").write_text(
        '[system]\nlog_dir = "logs"\nmemory_dir = "memory"\n\n'
        '[ollama]\nbase_url = "http://localhost:11434"\n\n'
        "[consensus]\ntimeout = 60\n"
    )
    (config_dir / "aurora.toml").write_text(
        'model = "qwen2.5:14b"\ntemperature = 0.7\nmax_tokens = 4096\n'
    )
    (config_dir / "borea.toml").write_text(
        'model = "mistral:7b"\ntemperature = 0.4\nmax_tokens = 4096\n'
    )
    (config_dir / "lis.toml").write_text(
        'model = "qwen2.5:3b"\ntemperature = 0.3\nmax_tokens = 2048\n'
    )
    return config_dir


@pytest.fixture
def mock_env_vars(monkeypatch):
    """Patches ABL_ environment variables for testing."""
    monkeypatch.setenv("ABL_OLLAMA_BASE_URL", "http://test-host:11434")
    monkeypatch.setenv("ABL_OLLAMA_TIMEOUT", "30")
