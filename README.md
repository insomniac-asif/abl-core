# ABL — memory, safety, and egress control (public excerpt)

A curated, runnable excerpt from **ABL**, a local-first personal-AI platform I've been building since
April 2026. The full system is private because it holds my own data; this repository contains the
three parts that are about *engineering*, not about me:

| | what it is | lines |
|---|---|---|
| **`core/`** | **Egress gateway** — classifies every outbound request and blocks personal context from leaving the machine on the paths routed through it | ~650 |
| **`src/abl/memory/`** | **Long-term memory** — vector + structured recall, contradiction detection and supersession, confidence and decay | ~3,800 |
| **`src/abl/safety/`** | **Safety layer** — prompt-injection filtering, hallucination flags, escape detection, invariant checks | ~1,850 |
| **`tests/`** | 128 passing tests over the above | ~3,200 |

```bash
pip install -r requirements.txt
PYTHONPATH=src:. pytest tests/ -q
# 128 passed, 8 skipped   (the 8 need a local chromadb backend)
```

---

## Why these three

ABL's premise is that a personal AI is only useful if it **remembers you**, and only safe if that
memory **never leaves your machine**. Those two goals fight each other, and most of the interesting
engineering lives in that fight. Each module below is one side of it.

### 1. Egress gateway — `core/egress_gateway.py`

Every outbound HTTP call routed through the gateway is classified before it leaves: is the
destination local, is the payload personal, does the current mode permit it.

- **`is_local_endpoint`** distinguishes genuinely-local destinations from ones that merely *look*
  local. A tailnet address (`100.64.0.0/10`) is not private under `ipaddress.is_private`, so naive
  checks pass it — and a tailnet host is a *different machine*. That single misclassification is
  the difference between "stays on the box" and "silently left the box."
- Attacker-controlled hostnames like `192.168.evil.com` are rejected: the check is on the resolved
  address, not on a string that starts with something private-looking.
- Modes are explicit — `audit` (log only), `block_personal`, `enforce` (deny-by-default allowlist).

**Honest scope:** it gates calls *routed through it*, and ships zero content detectors by default.
It is a boundary you opt into, not an ambient guarantee — and the tests say so.

### 2. Memory — `src/abl/memory/`

The problem that drove most of this: an assistant that remembers *"X is my partner"* and then
cheerfully keeps saying it after you've told it that changed.

- **`contradiction.py`** — supersession detection. Not word-overlap: `"X is my partner"` and
  `"X is my ex"` share almost every token but mean opposite things, while `"X lives in Hawaii"` is
  not contradicted by a breakup. Antonym-class matching over relationship/status/life-change axes,
  with a fallback to content-word Jaccard, bounding over-retirement.
- **`retrieval.py`** — query-aware recall. `"who is Alice to me?"` matches nothing as a raw
  substring; entities are extracted from the question first, then retrieved context is injected
  into the *user* message, because small local models routinely ignore system-prompt-only context.
- **`people.py`** — per-person profiles with alias handling and operator-authority: a correction
  from the operator wins, and the superseded fact stops being recalled.
- **`gravity.py` / `forgetting.py` / `fsrs.py`** — decay, star-locking, and audited forgetting, so
  the store doesn't grow into noise.

### 3. Safety — `src/abl/safety/`

- **`injection_filter.py`** — layered prompt-injection handling, where even the operator's own input
  is sanitized at the strictest level (the operator is not a trusted channel just for being the operator).
- **`hallucination.py`** — severity-flagged claims escalated for human check rather than silently dropped.
- **`escape_detection.py`**, **`invariants.py`**, **`order_gate.py`** — sandbox-escape signals,
  invariant assertions, and a gate for irreversible actions.

---

## Provenance & honesty

- This is an **excerpt** of a private repo (452 commits, sole-authored), not a standalone product.
  Imports resolve and tests run, but you are looking at three subsystems, not the whole system.
- The egress gateway is my own code, written against a third-party MIT-licensed self-hosted
  workspace that ABL runs inside. That host project is not vendored here.
- Personal data has been removed for publication: example names in docstrings and tests are
  placeholders, and my own network addresses were replaced with equivalents from the same ranges.
  The logic is unchanged. **The private repo stays private — that's the whole point of the project.**
- Written with AI assistance, like most of my work. The design decisions, the debugging, and the
  calls about what's actually true are mine.

## License

MIT — see [LICENSE](LICENSE).
