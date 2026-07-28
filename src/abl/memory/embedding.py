"""Ollama embedding function for ChromaDB — uses httpx, no extra dependencies."""

from __future__ import annotations

import logging
import time
from typing import Any

import httpx

logger = logging.getLogger(__name__)


def _is_5xx(exc: Exception) -> bool:
    """True if the exception is an HTTP 5xx (the stuck-runner 'Compute error' shape
    the Mac satellite returns until its embedding model is reloaded)."""
    resp = getattr(exc, "response", None)
    code = getattr(resp, "status_code", 0) if resp is not None else 0
    return 500 <= code < 600


class OllamaEmbedder:
    """ChromaDB-compatible embedding function backed by Ollama's /api/embed endpoint."""

    def __init__(
        self,
        model: str = "qwen3-embedding:0.6b",
        base_url: str = "http://localhost:11434",
        timeout: float = 120.0,
        fallback_base_url: str = "",
    ) -> None:
        # BL-104: default timeout bumped 60→120s. Ollama's cold-load of
        # qwen3-embedding:0.6b can take 30-40s, and if multiple
        # subsystems call embeddings during orchestrator startup (Lis
        # memory subscription, stress detector topic bagging) they race
        # against the single-runner lazy load. 120s gives the cold path
        # headroom; subsequent warm calls return in <1s so the bump only
        # affects pathological cases.
        self._model = model
        self._base_url = base_url.rstrip("/")
        # MAC SATELLITE (Sec 6): if the primary base_url (e.g. the Mac) is
        # unreachable or errors, retry against this fallback (the desktop
        # ollama). Distinct from base_url, deduped so we don't double-hit the
        # same host. Empty / equal -> no fallback hop (original behaviour).
        _fb = (fallback_base_url or "").rstrip("/")
        self._fallback_base_url = _fb if _fb and _fb != self._base_url else ""
        self._timeout = timeout
        self._cached_dim: int | None = None
        self._warmed_up = False

    def warm_up(
        self,
        attempts: int = 3,
        backoff: float = 2.0,
        keep_alive: str | int = "1h",
    ) -> bool:
        """BL-104/BL-108: pre-warm the Ollama embedding runner before agents start.

        Issues up to ``attempts`` short embed probes to trigger the model
        load, sleeping ``backoff`` seconds between tries. A fresh restart,
        a gamemode-resume, or a still-busy GPU can make the very first
        probe race a cold load and 500/time-out; a couple of retries give
        the runner the few seconds it needs to come up. ``keep_alive`` pins
        the tiny 0.6b embedder resident for that TTL so the real embeds
        that fire during startup (Lis memory subscription, stress-detector
        topic bagging) hit a warm runner instead of racing the load again.

        NON-FATAL BY CONTRACT — this NEVER raises and must never be able to
        bring the app down. It is best-effort: on total failure it logs a
        warning and returns False; the caller proceeds, the first real
        embed re-triggers the load, and the zero-vector fallback in
        ``__call__`` still protects the live path. Returns True on the
        first successful probe (and flips the idempotent ``_warmed_up``
        flag so repeat calls are no-ops).
        """
        if self._warmed_up:
            return True
        # Bound the per-probe wait so N retries can't stall a synchronous
        # startup call for the full 120s timeout each time: 35s is ample for
        # the 0.6b cold-load, and a timed-out probe usually still kicked off
        # the server-side load that the next attempt then finds warm.
        probe_timeout = min(self._timeout, 35.0)
        attempts = max(1, attempts)
        last_exc: Exception | None = None
        for i in range(attempts):
            try:
                resp = httpx.post(
                    f"{self._base_url}/api/embed",
                    json={
                        "model": self._model,
                        "input": ["warmup"],
                        # Keep the runner resident so restart / resume races
                        # don't hit a cold load again seconds later.
                        "keep_alive": keep_alive,
                    },
                    timeout=probe_timeout,
                )
                resp.raise_for_status()
                self._warmed_up = True
                return True
            except Exception as e:  # noqa: BLE001 — best-effort, never fatal
                last_exc = e
                if i < attempts - 1:
                    try:
                        time.sleep(backoff)
                    except Exception:
                        # Even a bad backoff value must not escape warm_up.
                        pass
        # All probes exhausted — log once and give up gracefully. Wrapped so
        # even a logging failure can't turn best-effort warm-up into a crash.
        try:
            logger.warning(
                "OllamaEmbedder warm-up failed after %d attempt(s) (%s) — "
                "first real embed may still race with cold load. Check that "
                "the embedding model %r is pulled locally (`ollama list`).",
                attempts,
                type(last_exc).__name__ if last_exc else "unknown",
                self._model,
                exc_info=last_exc,
            )
        except Exception:
            pass
        return False

    def is_legacy(self) -> bool:
        return False

    def supported_spaces(self) -> list[str]:
        return ["cosine", "l2", "ip"]

    def get_config(self) -> dict:
        return {"model": self._model, "base_url": self._base_url}

    def name(self) -> str:
        return f"ollama/{self._model}"

    def _embed_via(self, base_url: str, input: list[str]) -> list[list[float]]:  # noqa: A002
        """One embed HTTP call against a specific Ollama endpoint.

        Raises on transport/HTTP error or a count mismatch so the caller can
        decide whether to retry against the fallback endpoint.
        """
        resp = httpx.post(
            f"{base_url}/api/embed",
            json={"model": self._model, "input": input},
            timeout=self._timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        embeddings: list[list[float]] = data.get("embeddings", [])
        if len(embeddings) != len(input):
            raise ValueError(
                f"embedding count mismatch: sent {len(input)}, "
                f"got {len(embeddings)}"
            )
        return embeddings

    def _self_heal_embed(self, base_url: str, input: list[str]) -> list[list[float]]:  # noqa: A002
        """Clear a stuck Ollama embed runner (HTTP 5xx 'Compute error') by forcing a
        keep_alive:0 unload, then retry ONE embed against the same endpoint. Verified
        2026-07-22: an unload+reload clears the Mac satellite's stuck state and returns
        real vectors. Raises if the retry still fails (caller falls back)."""
        try:
            httpx.post(f"{base_url}/api/embed",
                       json={"model": self._model, "input": ["ping"], "keep_alive": 0},
                       timeout=self._timeout)
        except Exception:  # noqa: BLE001 — the unload is best-effort; the retry is the test
            pass
        return self._embed_via(base_url, input)

    def __call__(self, input: list[str]) -> list[list[float]]:  # noqa: A002
        if not input:
            return []
        # MAC SATELLITE (Sec 6): try the primary endpoint (e.g. the Mac), then
        # — CRITICAL — fall back to the local/desktop endpoint if it errors or
        # is unreachable, so a sleeping Mac can NEVER break ABL memory. Only if
        # BOTH fail do we RAISE (C6-(d): never silently emit zeros — see below).
        endpoints = [self._base_url]
        if self._fallback_base_url:
            endpoints.append(self._fallback_base_url)
        last_exc: Exception | None = None
        for idx, base_url in enumerate(endpoints):
            try:
                embeddings = self._embed_via(base_url, input)
                if idx > 0:
                    logger.info(
                        "Ollama embedding fell back to %s after primary %s "
                        "failed (%s)",
                        base_url, self._base_url,
                        type(last_exc).__name__ if last_exc else "error",
                    )
                if embeddings and self._cached_dim is None:
                    self._cached_dim = len(embeddings[0])
                return embeddings
            except Exception as e:
                last_exc = e
                # SELF-HEAL (2026-07-22): a stuck Mac embed runner returns HTTP 5xx
                # ("Compute error") until its model is reloaded. On the PRIMARY endpoint,
                # force a keep_alive:0 unload + ONE retry before failing over — this clears
                # the stuck state and keeps embeddings ON the satellite instead of dumping
                # them onto the desktop GPU on every call. Best-effort: on failure we fall
                # through to the normal fallback / raise path below.
                if idx == 0 and _is_5xx(e):
                    try:
                        healed = self._self_heal_embed(base_url, input)
                        logger.info(
                            "Ollama embedding SELF-HEALED %s (reloaded a stuck runner)",
                            base_url)
                        if healed and self._cached_dim is None:
                            self._cached_dim = len(healed[0])
                        return healed
                    except Exception as he:  # noqa: BLE001 — heal failed; fall back below
                        last_exc = he
                # Not the last endpoint -> log softly and retry the fallback.
                if idx < len(endpoints) - 1:
                    logger.warning(
                        "Ollama embedding via %s failed (error=%s) — "
                        "retrying fallback endpoint.",
                        base_url, type(e).__name__,
                    )
                    continue
                # BL-103 / C6 root-cause (d), 2026-07-20: FAIL LOUD — raise instead
                # of silently returning zeros. The zero-vector fallback was a
                # ChromaDB-add-at-startup concession, but Chroma is no longer the
                # canonical backend, and a silent zero is strictly WORSE than a
                # raise: it becomes a PERMANENT, invisible dead vector (the 771-row
                # C6 defect — id present, so every reconciler/metric skips it,
                # census reports 100%, /reembed can't select it). Every backend
                # caller that matters already degrades gracefully on a raise:
                # `_embed` (abl_bridge) returns None -> empty query results;
                # `embed_pending` skips the batch -> rows stay uncovered + RETRYABLE
                # and the flush loop re-embeds them once the lane is back. Raising
                # removes the defect at its SOURCE rather than leaning on the
                # downstream zero-norm guard as the only line of defence.
                logger.warning(
                    "Ollama embedding failed for %d texts across all %d endpoint(s) "
                    "(error=%s) — raising, refusing to emit zero vectors. "
                    "First 60 chars: %r",
                    len(input), len(endpoints), type(e).__name__,
                    (input[0][:60] if input else "")[:60],
                    exc_info=True,
                )
        # Reached only when EVERY endpoint raised (a return happens on success).
        if last_exc is not None:
            raise last_exc
        raise RuntimeError(
            f"OllamaEmbedder: all {len(endpoints)} endpoint(s) failed to embed "
            f"{len(input)} text(s); refusing to return zero vectors")

    @property
    def model(self) -> str:
        return self._model

    def embed_one(self, text: str) -> list[float]:
        """Convenience: embed a single text and return its vector."""
        return self(input=[text])[0]

    # ChromaDB >= 0.5 requires embed_query / embed_documents (LangChain-
    # compatible) on top of the legacy __call__. Without these, query-time
    # embedding raises AttributeError and retrieval silently returns nothing.
    def embed_query(self, input: str | list[str]) -> list[float] | list[list[float]]:  # noqa: A002
        if isinstance(input, str):
            return self(input=[input])[0]
        return self(input=input)

    def embed_documents(self, input: list[str]) -> list[list[float]]:  # noqa: A002
        return self(input=input)

    def dimensions(self) -> int | None:
        """Probe the model for its output dimension. Returns None on failure."""
        try:
            vecs = self(input=["dimension probe"])
            return len(vecs[0]) if vecs and vecs[0] else None
        except Exception:
            return None
