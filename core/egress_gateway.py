"""core/egress_gateway.py — the single choke point for hosted-provider egress.

THE KEYSTONE. Every byte destined for a hosted LLM/search provider passes through
`hosted_reply()`. It classifies the FULL assembled outbound payload (not just the
current message) and, in enforce mode, permits egress ONLY for positively-asserted
VERIFIED_PUBLIC data — everything personal defaults local.

Why it exists: the verified HIGH leak. Personal-ness was classified from the CURRENT
message only (abl_bridge.py:6855) while the always-appended "Conversation so far"
block (:7136-7174) shipped to Groq/Gemini/Mistral — so a bare "why?" after a personal
turn egressed the transcript. Classifying the WHOLE payload here closes that: by wire
time the history text is inside `prompt`, so the same detectors catch it.

MODES:
  - "audit"   (default, ships first): classify + log + PASS THROUGH. Zero behavior
    change — safe to deploy against the live backend. Produces the ground-truth log
    that every later decision (financial policy, detector thresholds) is tuned on.
  - "enforce" (later, after the audit window): non-VERIFIED_PUBLIC → refused ('' or
    local reroute). Detector error/timeout/unknown ⇒ PERSONAL (fail-closed).

SELF-CONTAINED BY DESIGN: the real classifiers (_looks_personal / _looks_financial,
the _PERSONAL_CTX_MARK sentinel, the owner-identity terms, the PERSONAL_TURN
ContextVar getter) are INJECTED via register_classifiers() at wire time. So this
module imports instantly and is fully unit-testable offline WITHOUT importing the
7.5k-line abl_bridge. Wiring (the abl_bridge primitive rebinds) is a separate,
supervised step verified with a live two-turn probe.

Created 2026-07-14 (Phase 1). Audit log is hash-only — never content.
"""
from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Iterable, Optional


class Classification(str, Enum):
    VERIFIED_PUBLIC = "verified_public"   # the ONLY label allowed out in enforce mode
    PERSONAL = "personal"                 # memory/transcripts/people/voice/vision
    FINANCIAL = "financial"               # real account/P&L — local by policy
    TRANSCRIPT = "transcript"             # recalled conversation history
    LOCAL_ONLY = "local_only"             # explicitly pinned local
    UNKNOWN = "unknown"                   # fail-closed default → treated as PERSONAL


# "strict" enforce policy: ONLY this set may reach a hosted provider.
_ALLOWED_ENFORCE = frozenset({Classification.VERIFIED_PUBLIC})

# "block_personal" enforce policy (the operator's choice, 2026-07-18): deny only the positively
# personal classes; UNKNOWN still flows. WHY: nothing in the codebase asserts a
# VERIFIED_PUBLIC envelope, so "strict" would deny ~100% of hosted-LLM egress and make ABL
# local-only — a capability change he did not want. block_personal still closes the ORIGINAL
# verified leak (personal transcripts shipping to Groq/Gemini/Mistral) because TRANSCRIPT and
# PERSONAL are both denied, and the fail-closed paths degrade to PERSONAL => still denied.
_DENIED_BLOCK_PERSONAL = frozenset({
    Classification.PERSONAL,
    Classification.FINANCIAL,
    Classification.TRANSCRIPT,
    Classification.LOCAL_ONLY,
})

# Tailscale CGNAT range. Python's ipaddress.is_private does NOT cover 100.64.0.0/10
# (verified: 100.64.0.5 -> is_private=False), so is_local_endpoint checks it
# explicitly. the operator's tailnet == his device fleet, so a 100.64/10 destination is local.
_TAILSCALE_CGNAT = ipaddress.ip_network("100.64.0.0/10")

# Bare-hostname allowlist: hosts that are NOT IP literals but ARE local fleet nodes
# (they resolve to private IPs on this box). Extend at runtime via ABL_FLEET_HOSTS
# (comma-separated). Everything else that isn't an IP literal is treated as REMOTE.
_FLEET_HOSTNAMES = frozenset({
    "localhost", "windows-lane", "wsl-lane",
    "host.docker.internal", "host.wsl.internal",
    "abl-desktop",
})


@dataclass(frozen=True)
class PrivacyEnvelope:
    """An explicit classification asserted by a caller. The ONLY way to positively
    assert VERIFIED_PUBLIC — the gateway never infers 'public' from the mere absence
    of PII hits."""
    classification: Classification
    source: str
    reason: str = ""
    session_id: Optional[str] = None


# --------------------------------------------------------------------------- #
# Wire-time configuration (injected; all optional so tests stay hermetic)
# --------------------------------------------------------------------------- #
def _env_mode() -> str:
    """Resolve the egress mode from the environment, defaulting to the safe 'audit'.
    Making MODE env-driven means the enforce flip is a one-line config change
    (ABL_EGRESS_MODE=enforce) + restart — instantly reversible, no code edit."""
    m = (os.environ.get("ABL_EGRESS_MODE") or "audit").strip().lower()
    return m if m in ("audit", "enforce") else "audit"


MODE: str = _env_mode()                   # "audit" | "enforce" (flip via ABL_EGRESS_MODE)

# Which enforce RULE applies once MODE=enforce. "block_personal" (default, the operator 2026-07-18)
# denies only _DENIED_BLOCK_PERSONAL; "strict" allows only _ALLOWED_ENFORCE. Env-overridable
# so the stricter posture can be adopted later without a code change.
ENFORCE_POLICY: str = (os.environ.get("ABL_ENFORCE_POLICY") or "block_personal").strip().lower()
if ENFORCE_POLICY not in ("strict", "block_personal"):
    ENFORCE_POLICY = "block_personal"
AUDIT_PATH: str = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "egress_audit.jsonl")

_personal_fn: Optional[Callable[[str], bool]] = None
_financial_fn: Optional[Callable[[str], bool]] = None
_personal_turn_get: Optional[Callable[[], bool]] = None
_personal_mark: str = ""
_identity_terms: tuple[str, ...] = ()


def register_classifiers(*, personal_fn: Callable[[str], bool] | None = None,
                         financial_fn: Callable[[str], bool] | None = None,
                         personal_turn_get: Callable[[], bool] | None = None,
                         personal_mark: str = "",
                         identity_terms: Iterable[str] = ()) -> None:
    """Wire the real detectors in (called once at backend startup from abl_bridge).
    Everything is optional; an unregistered detector simply doesn't vote."""
    global _personal_fn, _financial_fn, _personal_turn_get, _personal_mark, _identity_terms
    if personal_fn is not None:
        _personal_fn = personal_fn
    if financial_fn is not None:
        _financial_fn = financial_fn
    if personal_turn_get is not None:
        _personal_turn_get = personal_turn_get
    if personal_mark:
        _personal_mark = personal_mark
    if identity_terms:
        _identity_terms = tuple(t for t in identity_terms if t)


def set_mode(mode: str) -> None:
    global MODE
    if mode not in ("audit", "enforce"):
        raise ValueError("mode must be 'audit' or 'enforce'")
    MODE = mode


def get_mode() -> str:
    return MODE


# --------------------------------------------------------------------------- #
# Classification — layered, deterministic, over the FULL payload
# --------------------------------------------------------------------------- #
def classify(text: str, *, envelope: PrivacyEnvelope | None = None) -> Classification:
    """Classify an outbound payload. Order matters: a positive VERIFIED_PUBLIC
    assertion wins; otherwise any personal signal (turn flag, byte-exact sentinel,
    detector, identity term) => PERSONAL; financial => FINANCIAL; else UNKNOWN
    (fail-closed). Every layer is wrapped so a detector fault can NEVER fall through
    to 'allowed' — it degrades toward PERSONAL."""
    # 1. Positive public assertion is the only path to VERIFIED_PUBLIC.
    if envelope is not None and envelope.classification == Classification.VERIFIED_PUBLIC:
        return Classification.VERIFIED_PUBLIC
    if envelope is not None and envelope.classification in (
            Classification.PERSONAL, Classification.FINANCIAL,
            Classification.LOCAL_ONLY, Classification.TRANSCRIPT):
        return envelope.classification

    t = text if isinstance(text, str) else ("" if text is None else str(text))

    # 2. Armed personal turn (request-path or background-loop) — highest-trust signal.
    try:
        if _personal_turn_get is not None and _personal_turn_get():
            return Classification.PERSONAL
    except Exception:
        return Classification.PERSONAL  # fail-closed

    # 3. Byte-exact personal sentinel (incl. its U+2063 separators — NO normalization).
    if _personal_mark and _personal_mark in t:
        return Classification.PERSONAL

    # 4. Financial detector (routed local by policy; kept distinct for the audit log).
    try:
        if _financial_fn is not None and _financial_fn(t):
            return Classification.FINANCIAL
    except Exception:
        return Classification.PERSONAL  # fail-closed

    # 5. Personal-content detector over the WHOLE payload — this is the leak fix.
    try:
        if _personal_fn is not None and _personal_fn(t):
            return Classification.PERSONAL
    except Exception:
        return Classification.PERSONAL  # fail-closed

    # 6. Owner-identity terms (names/handles/account fragments) anywhere in the payload.
    if _identity_terms:
        low = t.lower()
        for term in _identity_terms:
            if term and term.lower() in low:
                return Classification.PERSONAL

    # 7. Nothing asserted it public and nothing flagged it personal -> UNKNOWN.
    #    Fail-closed: enforce mode treats UNKNOWN like PERSONAL.
    return Classification.UNKNOWN


def _would_block(cls: Classification, policy: str = "strict") -> bool:
    """What ENFORCE would do to this classification, independent of the current MODE.
    `policy` is the CALL SITE's lane: "public" (autonomy/search — block only personal)
    vs "strict" (hosted LLM/text — governed by ENFORCE_POLICY)."""
    if policy == "public":
        return cls in (Classification.PERSONAL, Classification.FINANCIAL)
    if ENFORCE_POLICY == "strict":
        return cls not in _ALLOWED_ENFORCE
    return cls in _DENIED_BLOCK_PERSONAL


def _is_allowed(cls: Classification) -> bool:
    """Enforce-mode gate. Audit mode allows everything (logs only)."""
    if MODE == "audit":
        return True
    return not _would_block(cls, "strict")


def _audit(provider: str, cls: Classification, allowed: bool, payload: str,
           source: str, latency_ms: float | None = None, policy: str = "strict") -> None:
    """Append one hash-only line to the audit log. Best-effort — never raises,
    never records content (only a sha256 of the payload + its length)."""
    try:
        rec = {
            "ts": round(time.time(), 3),
            "provider": provider,
            "source": source,
            "classification": cls.value,
            "decision": "allow" if allowed else "deny",
            # Shadow-enforce signal: what enforce mode WOULD do, logged even in audit
            # mode so the accumulated log shows exactly what the flip will block.
            # MUST match the policy the CALL SITE actually uses, else the flip decision is
            # made on bad data: strict lanes (hosted_reply/note_egress/egress_ok) allow only
            # VERIFIED_PUBLIC; public-data lanes (egress_ok_public) block only PERSONAL/FINANCIAL.
            "would_block": _would_block(cls, policy),
            "policy": policy,
            "enforce_policy": ENFORCE_POLICY,
            "mode": MODE,
            "len": len(payload or ""),
            "sha256": hashlib.sha256((payload or "").encode("utf-8", "replace")).hexdigest(),
        }
        if latency_ms is not None:
            rec["latency_ms"] = round(latency_ms, 1)
        os.makedirs(os.path.dirname(AUDIT_PATH), exist_ok=True)
        with open(AUDIT_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# The choke point
# --------------------------------------------------------------------------- #
def hosted_reply(prompt: str, *, provider: str, call_fn: Callable[..., str],
                 envelope: PrivacyEnvelope | None = None, source: str = "",
                 **call_kwargs) -> str:
    """Route one hosted-provider call through the gateway.

    `call_fn` is the real provider primitive (e.g. abl_bridge._groq_reply_raw); at
    wire time each primitive is rebound to a shim that calls this. In AUDIT mode the
    payload always passes to call_fn (zero behavior change) after being classified +
    logged. In ENFORCE mode a non-VERIFIED_PUBLIC payload is refused with '' — the
    empty-string 'provider failed' contract every caller already tolerates — and the
    would-be call is logged as a deny.
    """
    cls = classify(prompt, envelope=envelope)
    allowed = _is_allowed(cls)
    src = source or provider
    if not allowed:
        _audit(provider, cls, False, prompt, src)
        return ""
    t0 = time.time()
    try:
        out = call_fn(prompt, **call_kwargs)
    finally:
        _audit(provider, cls, True, prompt, src, latency_ms=(time.time() - t0) * 1000.0)
    return out if isinstance(out, str) else ("" if out is None else str(out))


def would_egress(prompt: str, *, envelope: PrivacyEnvelope | None = None) -> tuple[bool, Classification]:
    """Read-only helper for tests/tools: (allowed?, classification) without calling out."""
    cls = classify(prompt, envelope=envelope)
    return _is_allowed(cls), cls


def _fleet_hostnames() -> frozenset[str]:
    extra = os.environ.get("ABL_FLEET_HOSTS") or ""
    if not extra:
        return _FLEET_HOSTNAMES
    return _FLEET_HOSTNAMES | frozenset(h.strip().lower() for h in extra.split(",") if h.strip())


def is_local_endpoint(url: str) -> bool:
    """True iff `url` targets a local/fleet host: a loopback / RFC1918 / link-local /
    Tailscale IP LITERAL, or an explicitly allow-listed local hostname (localhost, a
    *.local mDNS name, or a fleet node in _FLEET_HOSTNAMES / ABL_FLEET_HOSTS).

    SECURITY (was CVE-class bug): the old version prefix-matched the hostname STRING, so
    `10.evil.com` / `192.168.evil.com` / `172.16.evil.com` — attacker-controlled hosts —
    read as LOCAL and skipped the gateway. Now a name is parsed as an IP first; a value
    that merely LOOKS like a private IP but isn't an IP literal is a hostname, so unless it
    is explicitly allow-listed it is REMOTE. No DNS resolution is done on purpose: resolving
    a name to decide 'local' opens a DNS-rebinding / TOCTOU hole (resolve->private,
    connect->public). Locality is decided from the literal host + the explicit allowlist.

    Used by the non-LLM egress sites (STT / gallery vision / compaction) to treat a LOCAL
    model endpoint as no-egress. Stdlib-only; fail-closed (empty/unparseable -> remote)."""
    try:
        from urllib.parse import urlparse
        raw = url or ""
        host = (urlparse(raw if "://" in raw else "http://" + raw).hostname or "").strip().lower()
    except Exception:
        return False
    if not host:
        return False
    # 1) IP literal? Decide by parsed range — NEVER by string prefix.
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
    if ip is not None:
        if ip.is_loopback or ip.is_private or ip.is_link_local:
            return True
        if ip.version == 4 and ip in _TAILSCALE_CGNAT:   # 100.64/10 (is_private misses it)
            return True
        return False   # a global IP literal (8.8.8.8, ...) is remote
    # 2) Hostname (not an IP literal): local only if explicitly allow-listed / mDNS.
    if host in _fleet_hostnames() or host.endswith(".local"):
        return True
    return False


def decide(text: str, *, envelope: PrivacyEnvelope | None = None) -> tuple[bool, Classification]:
    """Fail-closed text decision: (allowed, classification). Belt-and-suspenders over
    classify()'s per-layer fail-closed — ANY exception degrades to PERSONAL (deny in
    enforce). Use this (not raw classify) wherever a call site must honor a verdict."""
    try:
        cls = classify(text, envelope=envelope)
    except Exception:
        cls = Classification.PERSONAL
    return _is_allowed(cls), cls


def egress_ok(text: str | None = None, *, provider: str, source: str = "",
              envelope: PrivacyEnvelope | None = None, kind: str = "text",
              endpoint: str | None = None) -> bool:
    """THE single-call enforcing preflight for egress call sites. Returns True if the
    caller may transmit, False if it MUST refuse (the hash-only audit line is already
    written either way). Designed to be impossible to misuse: one bool, honored inline.

      kind="text"   -> classify the actual outbound payload content (LLM / search text).
      kind="binary" -> audio/image have no text to classify, so classify by ENDPOINT
                       LOCALITY: a non-local endpoint => PERSONAL (the operator's voice/photos)
                       => denied in enforce; a local model endpoint => LOCAL_ONLY (allowed).

    Self-contained FAIL-CLOSED: any internal error => refuse in enforce mode, allow in
    audit mode (so audit-mode deploys can never break, enforce-mode can never leak on a
    fault). Callers use it as: `if not egress_ok(...): return <refusal>`."""
    try:
        if kind == "binary":
            ep = endpoint or provider
            # A LOCAL model endpoint is not egress at all -> always allowed (both modes).
            if is_local_endpoint(ep):
                _audit(provider, Classification.LOCAL_ONLY, True, ep or "", source or provider)
                return True
            # Audio/image to a NON-local endpoint = the operator's voice/photos leaving = PERSONAL.
            allowed = _is_allowed(Classification.PERSONAL)
            _audit(provider, Classification.PERSONAL, allowed, ep or "", source or provider)
            return allowed
        allowed, cls = decide(text or "", envelope=envelope)
        _audit(provider, cls, allowed, text or "", source or provider)
        return allowed
    except Exception:
        return MODE != "enforce"


def egress_ok_public(text: str | None = None, *, provider: str, source: str = "",
                     envelope: PrivacyEnvelope | None = None) -> bool:
    """Preflight for PUBLIC-DATA autonomy egress — the discovery / search / harvest loops
    that query PUBLIC services (Brave, DuckDuckGo, GitHub, Reddit, HN, YouTube) with a
    search term. Policy is BLOCK-PERSONAL, not ALLOW-ONLY-PUBLIC: the outbound is a query
    to a public endpoint, so it is allowed UNLESS the payload is positively classified
    PERSONAL or FINANCIAL (e.g. the operator's name or personal details leaked into the query).
    Without this, an autonomy query would classify UNKNOWN and be denied under enforce,
    breaking the research loops. Still hash-only audit-logged (with the would_block shadow
    field). Self-contained FAIL-CLOSED: any fault => refuse in enforce, allow in audit."""
    try:
        _, cls = decide(text or "", envelope=envelope)
        blocked = (MODE == "enforce") and cls in (Classification.PERSONAL, Classification.FINANCIAL)
        _audit(provider, cls, (not blocked), text or "", source or provider, policy="public")
        return not blocked
    except Exception:
        return MODE != "enforce"


def note_egress(text: str, *, provider: str, source: str = "",
                envelope: PrivacyEnvelope | None = None) -> tuple[bool, Classification]:
    """Preflight for a NON-LLM hosted egress that can't go through hosted_reply
    (there is no call_fn to wrap) — e.g. web_lookup's outbound Brave query.
    Classifies + appends the same hash-only audit line, and returns
    (allowed, classification). In audit mode `allowed` is always True (proceed
    unchanged); in enforce mode a non-VERIFIED_PUBLIC payload returns
    allowed=False so the caller can refuse via its own ''-on-failure path."""
    cls = classify(text, envelope=envelope)
    allowed = _is_allowed(cls)
    _audit(provider, cls, allowed, text or "", source or provider)
    return allowed, cls


def audit_only(prompt: str, *, provider: str, source: str = "",
               envelope: PrivacyEnvelope | None = None) -> Classification:
    """Preflight for STREAMING egress paths that cannot route through hosted_reply
    without wrapping/consuming a generator (e.g. _fast_tier's stream_fn, which gates
    the live financial lane). Classifies the fully-assembled outbound payload and
    appends the hash-only audit line, then returns the classification. It NEVER
    blocks the call and NEVER raises — audit semantics regardless of MODE; enforce
    for streaming paths is a later, separate step."""
    try:
        cls = classify(prompt, envelope=envelope)
    except Exception:
        cls = Classification.PERSONAL  # fail-closed label for the log
    _audit(provider, cls, True, prompt or "", source or provider)
    return cls


# --------------------------------------------------------------------------- #
# Sticky session taint (finding-A fix): a personal turn taints the session so a
# later benign follow-up ("why?", "go on") that carries the prior transcript in
# the always-appended history block routes LOCAL instead of egressing to a hosted
# provider. abl_bridge._chat calls tick_session() each turn and, when is_sticky(),
# prepends the personal mark so the existing arm site routes the turn local.
# In-memory (lost on restart) -> the per-line history scan in memory_context is the
# restart / cross-session backstop.
# --------------------------------------------------------------------------- #
_taint: dict = {}
_clock = time.time  # injectable in tests


def mark_personal(session_id, *, turns: int = 8, ttl_s: int = 1800) -> None:
    """Taint a session as personal for the next `turns` turns OR `ttl_s` seconds
    (whichever lasts longer). turns=8 because the convo-recall lane pulls ~6 turns —
    the window must outlast recall depth."""
    if not session_id:
        return
    _taint[str(session_id)] = {"turns": max(1, int(turns)), "expires": _clock() + ttl_s}


def is_sticky(session_id) -> bool:
    """True while the session is still tainted (turn window OR TTL still holds)."""
    if not session_id:
        return False
    t = _taint.get(str(session_id))
    if not t:
        return False
    if t["turns"] > 0 or _clock() < t["expires"]:
        return True
    _taint.pop(str(session_id), None)
    return False


def tick_session(session_id, *, personal: bool) -> None:
    """Call once per turn AFTER classification. A personal turn (re)marks the session;
    a non-personal turn decrements the turn window (the TTL still holds it sticky
    until it lapses)."""
    if not session_id:
        return
    sid = str(session_id)
    if personal:
        mark_personal(sid)
        return
    t = _taint.get(sid)
    if t:
        t["turns"] = max(0, t["turns"] - 1)
        if t["turns"] <= 0 and _clock() >= t["expires"]:
            _taint.pop(sid, None)


def clear_sticky(session_id) -> None:
    """Explicit un-taint (new session, or the owner says 'this thread is public now')."""
    _taint.pop(str(session_id), None)
