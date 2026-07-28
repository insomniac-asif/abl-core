"""Wave-1 hardening tests for core/egress_gateway.py (Move 3b enforcement).

Covers the three things the GPT-5.6 recheck flagged in the gateway core:
  * is_local_endpoint must NOT trust deceptive hostnames (10.evil.com etc.) and MUST
    recognize the real fleet (Tailscale 100.64/10, LAN, allow-listed hostnames).
  * decide() must be fail-closed (a detector fault => PERSONAL => deny in enforce).
  * egress_ok() must actually block in enforce mode and pass in audit mode, for both
    text payloads and binary (audio/image) endpoints, and fail closed on internal error.
Stdlib-only import; no backend needed.
"""
import os
import sys
import importlib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core import egress_gateway as eg  # noqa: E402

# Never write to the REAL audit log from tests — redirect to a throwaway file.
import tempfile as _tf  # noqa: E402
eg.AUDIT_PATH = _tf.mkstemp(suffix="-egress-test.jsonl")[1]


def _reset():
    """Restore a clean audit-mode gateway with no registered detectors."""
    eg.set_mode("audit")
    eg.register_classifiers(personal_fn=None, financial_fn=None,
                            personal_turn_get=None, personal_mark="", identity_terms=())
    # register_classifiers only *sets* non-None; force-clear the module globals directly.
    eg._personal_fn = None
    eg._financial_fn = None
    eg._personal_turn_get = None
    eg._personal_mark = ""
    eg._identity_terms = ()


# --------------------------------------------------------------------------- #
# is_local_endpoint — the security fix
# --------------------------------------------------------------------------- #
def test_deceptive_hostnames_are_remote():
    # The old prefix-match trusted these attacker-controlled hosts. They must be REMOTE.
    for bad in ("http://10.evil.com", "http://192.168.evil.com", "http://172.16.evil.com",
                "http://127.0.0.1.evil.com", "https://localhost.attacker.net",
                "http://100.64.0.1.evil.com"):
        assert eg.is_local_endpoint(bad) is False, bad


def test_real_private_and_loopback_are_local():
    for good in ("http://127.0.0.1:8099/v1", "http://10.255.255.254", "http://192.168.10.10:7788/v1",
                 "http://192.168.20.20", "http://172.16.0.9", "http://[::1]:8080", "http://169.254.1.1"):
        assert eg.is_local_endpoint(good) is True, good


def test_tailscale_cgnat_is_local():
    # ipaddress.is_private does NOT cover 100.64/10 — our explicit check must.
    for ts in ("http://100.64.0.5:11434", "http://100.64.1.7", "http://100.64.0.1"):
        assert eg.is_local_endpoint(ts) is True, ts
    # Tailscale IPv6 ULA (fd7a:...) is covered by is_private.
    assert eg.is_local_endpoint("http://[fd7a:115c:a1e0::9833:cb05]:7788") is True


def test_allowlisted_hostnames_and_mdns_are_local():
    for h in ("http://localhost:11434/v1", "http://windows-lane:8095/v1",
              "http://host.docker.internal:1234", "http://mac-studio.local:7788"):
        assert eg.is_local_endpoint(h) is True, h


def test_global_and_cloud_are_remote():
    for r in ("https://api.openai.com/v1", "https://api.groq.com", "http://8.8.8.8",
              "https://api.search.brave.com", "http://1.1.1.1", ""):
        assert eg.is_local_endpoint(r) is False, r


def test_env_fleet_hosts_extends_allowlist():
    os.environ["ABL_FLEET_HOSTS"] = "my-oracle-box, extra-node"
    try:
        assert eg.is_local_endpoint("http://my-oracle-box:8000") is True
        assert eg.is_local_endpoint("http://extra-node") is True
        assert eg.is_local_endpoint("http://not-listed-node") is False
    finally:
        os.environ.pop("ABL_FLEET_HOSTS", None)


# --------------------------------------------------------------------------- #
# decide() — fail-closed
# --------------------------------------------------------------------------- #
def test_decide_failclosed_on_detector_exception():
    _reset()
    def boom(_):
        raise RuntimeError("detector fault")
    eg.register_classifiers(personal_fn=boom)
    try:
        eg.set_mode("enforce")
        allowed, cls = eg.decide("anything at all")
        assert allowed is False
        assert cls == eg.Classification.PERSONAL
    finally:
        _reset()


def test_unknown_is_policy_dependent_in_enforce():
    """UNKNOWN: ALLOWED under 'block_personal' (the operator's chosen default — otherwise ~100% of
    hosted egress dies since nothing asserts VERIFIED_PUBLIC), DENIED under 'strict'."""
    _reset()
    old = eg.ENFORCE_POLICY
    try:
        eg.set_mode("audit")
        assert eg.decide("neutral text")[0] is True          # audit never blocks
        eg.set_mode("enforce")
        eg.ENFORCE_POLICY = "block_personal"
        allowed, cls = eg.decide("neutral text")
        assert cls == eg.Classification.UNKNOWN and allowed is True
        eg.ENFORCE_POLICY = "strict"
        assert eg.decide("neutral text")[0] is False
    finally:
        eg.ENFORCE_POLICY = old
        _reset()


def test_leak_classes_still_blocked_under_block_personal():
    """The whole point: the ORIGINAL verified leak (personal turns + recalled transcripts
    shipping to a hosted provider) must STILL be denied under the loosened policy."""
    _reset()
    old = eg.ENFORCE_POLICY
    eg.register_classifiers(identity_terms=("operator",))
    try:
        eg.set_mode("enforce")
        eg.ENFORCE_POLICY = "block_personal"
        assert eg.decide("some notes about operator")[0] is False        # PERSONAL
        for c in (eg.Classification.TRANSCRIPT, eg.Classification.FINANCIAL,
                  eg.Classification.LOCAL_ONLY):
            env = eg.PrivacyEnvelope(classification=c, source="t")
            assert eg.decide("payload", envelope=env)[0] is False, c
        pub = eg.PrivacyEnvelope(classification=eg.Classification.VERIFIED_PUBLIC, source="t")
        assert eg.decide("public fact", envelope=pub)[0] is True
    finally:
        eg.ENFORCE_POLICY = old
        _reset()


def test_decide_verified_public_allowed_in_enforce():
    _reset()
    try:
        eg.set_mode("enforce")
        env = eg.PrivacyEnvelope(classification=eg.Classification.VERIFIED_PUBLIC, source="test")
        assert eg.decide("public fact", envelope=env)[0] is True
    finally:
        _reset()


# --------------------------------------------------------------------------- #
# egress_ok() — the single-call preflight
# --------------------------------------------------------------------------- #
def test_egress_ok_binary_local_always_allowed():
    _reset()
    try:
        for mode in ("audit", "enforce"):
            eg.set_mode(mode)
            assert eg.egress_ok(kind="binary", provider="http://localhost:11434", source="t") is True
    finally:
        _reset()


def test_egress_ok_binary_cloud_blocked_only_in_enforce():
    _reset()
    try:
        eg.set_mode("audit")
        assert eg.egress_ok(kind="binary", provider="https://api.openai.com", source="stt") is True
        eg.set_mode("enforce")
        assert eg.egress_ok(kind="binary", provider="https://api.openai.com", source="stt") is False
    finally:
        _reset()


def test_egress_ok_text_personal_blocked_only_in_enforce():
    _reset()
    eg.register_classifiers(identity_terms=("operator",))
    try:
        payload = "notes about the operator's evening"
        eg.set_mode("audit")
        assert eg.egress_ok(payload, provider="https://api.groq.com", source="c") is True
        eg.set_mode("enforce")
        assert eg.egress_ok(payload, provider="https://api.groq.com", source="c") is False
    finally:
        _reset()


def test_egress_ok_failclosed_on_internal_error(monkeypatch=None):
    _reset()
    # Force an internal error by making decide raise via a broken classifier.
    def boom(_):
        raise RuntimeError("x")
    eg.register_classifiers(personal_fn=boom)
    try:
        eg.set_mode("enforce")
        assert eg.egress_ok("text", provider="https://api.groq.com", source="c") is False
        eg.set_mode("audit")
        assert eg.egress_ok("text", provider="https://api.groq.com", source="c") is True
    finally:
        _reset()


# --------------------------------------------------------------------------- #
# shadow-enforce log field + env mode
# --------------------------------------------------------------------------- #
def test_would_block_field_written(tmp_path=None):
    _reset()
    import json, tempfile
    old = eg.AUDIT_PATH
    fd, path = tempfile.mkstemp(suffix=".jsonl")
    os.close(fd)
    eg.AUDIT_PATH = path
    eg.register_classifiers(identity_terms=("operator",))
    try:
        eg.set_mode("audit")  # audit: allowed True, but would_block should be True for personal
        eg.egress_ok("the operator's stuff", provider="https://api.groq.com", source="c")
        rec = json.loads(open(path).read().strip().splitlines()[-1])
        assert rec["decision"] == "allow"
        assert rec["would_block"] is True
        assert rec["mode"] == "audit"
    finally:
        eg.AUDIT_PATH = old
        os.remove(path)
        _reset()


def test_env_mode_default_and_parse():
    assert eg._env_mode() in ("audit", "enforce")
    os.environ["ABL_EGRESS_MODE"] = "enforce"
    try:
        assert eg._env_mode() == "enforce"
    finally:
        os.environ["ABL_EGRESS_MODE"] = "bogus"
        assert eg._env_mode() == "audit"
        os.environ.pop("ABL_EGRESS_MODE", None)


# --------------------------------------------------------------------------- #
# egress_ok_public() — block-personal policy for autonomy/public-data egress
# --------------------------------------------------------------------------- #
def test_public_unknown_query_allowed_even_in_enforce():
    _reset()
    try:
        # A neutral research query is UNKNOWN; the strict policy would deny it, but the
        # public-data policy allows it (only PERSONAL/FINANCIAL are blocked).
        eg.set_mode("enforce")
        assert eg.egress_ok_public("latest local LLM releases 2026", provider="brave", source="search") is True
    finally:
        _reset()


def test_public_personal_query_blocked_in_enforce():
    _reset()
    eg.register_classifiers(identity_terms=("operator",))
    try:
        q = "operator home address and phone"
        eg.set_mode("audit")
        assert eg.egress_ok_public(q, provider="brave", source="search") is True   # audit never blocks
        eg.set_mode("enforce")
        assert eg.egress_ok_public(q, provider="brave", source="search") is False  # personal leaked into query
    finally:
        _reset()


def test_public_failclosed_on_error():
    _reset()
    def boom(_):
        raise RuntimeError("x")
    eg.register_classifiers(personal_fn=boom)
    try:
        eg.set_mode("enforce")
        assert eg.egress_ok_public("q", provider="brave", source="s") is False
        eg.set_mode("audit")
        assert eg.egress_ok_public("q", provider="brave", source="s") is True
    finally:
        _reset()


# --------------------------------------------------------------------------- #
# egress_bootstrap — standalone classifier registration for separate processes
# --------------------------------------------------------------------------- #
def test_bootstrap_registers_when_none_present():
    _reset()
    import core.egress_bootstrap as boot
    boot._registered = False
    try:
        eg.set_mode("enforce")
        # Before bootstrap: no classifiers -> owner's name is UNKNOWN (public policy allows).
        assert eg.egress_ok_public("operator secret notes", provider="brave", source="s") is True
        boot.ensure_registered()
        # After bootstrap: identity term 'operator' now classifies PERSONAL -> blocked.
        assert eg.decide("notes about operator")[1] == eg.Classification.PERSONAL
        assert eg.egress_ok_public("operator secret notes", provider="brave", source="s") is False
    finally:
        boot._registered = False
        _reset()


def test_bootstrap_does_not_clobber_existing():
    _reset()
    import core.egress_bootstrap as boot
    boot._registered = False
    sentinel = lambda _t: False  # a distinct existing personal_fn
    eg.register_classifiers(personal_fn=sentinel, identity_terms=("someoneelse",))
    try:
        boot.ensure_registered()
        assert eg._personal_fn is sentinel  # richer/prior registration preserved
    finally:
        boot._registered = False
        _reset()


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = 0
    for fn in fns:
        try:
            fn()
            print(f"  PASS {fn.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"  FAIL {fn.__name__}: {e!r}")
        except Exception as e:
            print(f"  ERROR {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{passed}/{len(fns)} passed")
    sys.exit(0 if passed == len(fns) else 1)
