"""core/egress_bootstrap.py — standalone classifier registration for SEPARATE ABL
processes (the sibling `abl_fusion` discovery loop + the cron harvesters) that route
their egress through core.egress_gateway but must NOT import the 7.5k-line abl_bridge
where the backend registers its real detectors.

A lone process that imports egress_gateway starts with NO classifiers registered, so
classify() returns UNKNOWN for everything — which under enforce would deny even a benign
public research query. This module vendors a MINIMAL personal detector + the owner
identity term so such a process still catches an obvious personal leak, while public
queries stay UNKNOWN (and, via egress_ok_public's block-personal policy, still flow).

Call ensure_registered() once at process start (idempotent; never raises; never clobbers a
richer in-process registration such as abl_bridge's). Circular-safe: egress_gateway is
stdlib-only and this module imports nothing heavy.

Created 2026-07-17 (Move 3b, Wave 4).
"""
from __future__ import annotations

from core import egress_gateway as _eg

# Minimal owner/personal cues for AUTONOMY egress. A research query rarely contains vent
# words, so the high-value catch is the owner's name (identity_terms) plus a few obvious
# personal/PII giveaways. Kept intentionally small + distinct; the FULL marker list lives
# in abl_bridge for the in-process backend. The duplication is deliberate — it keeps this
# module import-light and circular-safe. Keep roughly in sync with abl_bridge._PERSONAL_MARKERS.
_MARKERS = (
    "my therapist", "my girlfriend", "my boyfriend", "my ex ", "my mom", "my dad",
    "my address", "my phone number", "my ssn", "my email is", "my password",
    "i'm depressed", "im depressed", "i feel like", "my private", "my personal",
)


def _looks_personal(text: str) -> bool:
    low = (text or "").lower()
    return any(m in low for m in _MARKERS)


_registered = False


def ensure_registered() -> None:
    """Register the minimal classifiers into this process's egress_gateway. Idempotent,
    never raises. Does NOT overwrite a richer registration already present (so if this ever
    runs in a process that also loaded abl_bridge, the real detectors win)."""
    global _registered
    if _registered:
        return
    try:
        if getattr(_eg, "_personal_fn", None) is None:
            _eg.register_classifiers(personal_fn=_looks_personal, identity_terms=("operator",))
        _registered = True
    except Exception:
        pass
