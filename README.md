<div align="center">

# abl-core

**The memory, safety, and egress-control internals of ABL — a curated, runnable excerpt of a local-first personal AI.**

[![License: MIT](https://img.shields.io/badge/license-MIT-DC143C)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-136-DC143C)](tests/)
[![Design](https://img.shields.io/badge/design-fail--closed-DC143C)](#1-egress-gateway--core)

</div>

| | what it is | lines |
|---|---|---|
| **`core/`** | **Egress gateway** — classifies every outbound request routed through it and blocks personal context from leaving the machine | ~650 |
| **`src/abl/memory/`** | **Long-term memory** — vector + structured recall, contradiction detection and supersession, confidence, decay, audited forgetting | ~4,100 |
| **`src/abl/safety/`** | **Safety layer** — prompt-injection filtering, hallucination flags, escape detection, the 7 invariants, an order gate | ~1,850 |
| **`tests/`** | 136 tests over the above (128 run without chromadb) | ~1,700 |

## Why this exists

ABL is a personal-AI platform I run on my own hardware. The full system is private because it holds my own data; this repository contains the three parts that are about *engineering*, not about me.

The premise: a personal AI is only useful if it **remembers you**, and only safe if that memory **never leaves your machine**. Those two goals fight each other, and most of the interesting engineering lives in that fight. Each subsystem here is one side of it.

## The boundary

```mermaid
flowchart LR
    subgraph machine["THIS MACHINE  +  tailnet fleet (100.64.0.0/10)"]
        direction TB
        mem["memory recall<br/>src/abl/memory"]
        prompt["assembled outbound payload<br/>(message + history + recalled context)"]
        gw["egress gateway<br/>core/egress_gateway.py<br/>classify() over the FULL payload"]
        deny["refused ('')<br/>stays local"]
        log["audit log<br/>sha256 + length only — never content"]
        mem --> prompt --> gw
        gw -->|"PERSONAL / FINANCIAL / TRANSCRIPT /<br/>LOCAL_ONLY / UNKNOWN (fail-closed)"| deny
        gw -.->|every decision| log
    end
    gw -->|"VERIFIED_PUBLIC — asserted by an explicit<br/>PrivacyEnvelope, never inferred"| hosted["hosted providers"]

    classDef box fill:#2b2b33,stroke:#8b8b96,color:#e8e8ee;
    classDef hot fill:#2b2b33,stroke:#DC143C,color:#e8e8ee;
    class mem,prompt,log,hosted box;
    class gw,deny hot;
    style machine fill:#1b1b21,stroke:#8b8b96,color:#e8e8ee;
```

*Diagram shows enforce mode under the `strict` policy. The default enforce policy is `block_personal` — it denies the positively-personal classes but lets `UNKNOWN` flow (see the mode table below).*

## 1. Egress gateway — `core/`

Every outbound payload routed through the gateway is classified before it leaves: is the destination local, is the payload personal, does the current mode permit it. Classification is layered and each layer is fail-closed — a detector exception degrades to `PERSONAL`, never to "allowed."

- **`is_local_endpoint`** distinguishes genuinely-local destinations from ones that merely *look* local. A tailnet address (`100.64.0.0/10`) is not private under Python's `ipaddress.is_private`, so naive checks miss it — and a tailnet host is still *my* machine, so it should count as local. That single classification is the difference between "stays on the fleet" and "silently left it."
- Attacker-controlled hostnames like `192.168.evil.com` or `10.evil.com` are rejected: an IP literal is judged by its parsed range, never by string prefix, and a hostname is local only if explicitly allow-listed. No DNS resolution on purpose — resolving a name to decide "local" opens a DNS-rebinding / TOCTOU hole.
- **`VERIFIED_PUBLIC` cannot be inferred.** The only way a payload earns the label that permits egress is a caller-asserted `PrivacyEnvelope`; the gateway never concludes "public" from the mere absence of PII hits.
- The audit log is **hash-only**: timestamp, classification, decision, payload length, and a sha256 — never the content.
- **Sticky session taint**: one personal turn taints the session (8 turns / 30 minutes, whichever lasts longer), so a bare *"why?"* that carries personal history in the assembled prompt still routes local.

| mode | behavior |
|---|---|
| `audit` (default) | classify + log every call, always pass through — zero behavior change |
| `enforce` + `block_personal` policy (default) | deny `PERSONAL` / `FINANCIAL` / `TRANSCRIPT` / `LOCAL_ONLY`; `UNKNOWN` flows |
| `enforce` + `strict` policy | allow **only** `VERIFIED_PUBLIC`; everything else refused |

Both are environment flips (`ABL_EGRESS_MODE`, `ABL_ENFORCE_POLICY`) — instantly reversible, no code edit.

`core/` also ships `check_background_egress.py`, an AST-walking CI guard against the class of leak that motivated all this: a background loop calling a hosted provider outside any request, where the per-turn privacy gate never arms.

**Honest scope:** the gateway gates calls *routed through it*, and ships zero content detectors by default — the real classifiers are injected at wire time. It is a boundary you opt into, not an ambient guarantee, and the tests say so.

## 2. Memory — `src/abl/memory/`

The problem that drove most of this: an assistant that remembers *"X is my partner"* and then cheerfully keeps saying it after you've told it that changed.

- **`contradiction.py`** — supersession detection. Not word-overlap: `"X is my girlfriend"` and `"X is my ex"` share almost every token but mean opposite things, while `"X lives in Hawaii"` is *not* contradicted by a breakup. Two memories sharing a salient proper noun are treated as same-subject; opposing-state pairs (girlfriend↔ex, together↔apart, alive↔dead) fire only when one word appears in *each* memory, bounding over-retirement. Content-word Jaccard is the fallback, and the losing memory is actually retired — not just flagged.
- **`retrieval.py`** — query-aware recall. `"who is Alice to me?"` matches nothing as a raw substring; entities are extracted from the question first, then retrieved context is injected into the *user* message, because small local models routinely ignore system-prompt-only context.
- **`people.py`** — per-person profiles with an alias registry and operator authority: a correction from the operator wins, and the superseded fact stops being recalled.
- **`gravity.py` / `promotion.py` / `sweeper.py`** — a Star/Planet/Meteor/Gas tier lifecycle: a memory read 10+ times (or manually locked) is permanent; one never read at all is deleted on the next sweep.
- **`fsrs.py` / `forgetting.py` / `forgetting_audit.py`** — FSRS-style dual-strength decay (retrieval strength fades, storage strength accumulates), plus explicit `forget <topic>` with soft delete and an audit trail — so the store doesn't grow into noise, and nothing vanishes without a record.

## 3. Safety — `src/abl/safety/`

- **`injection_filter.py` / `injection_integration.py`** — a single choke point for external text input, with layered handling in which even the operator's own input is sanitized (the operator is not a trusted channel just for being the operator).
- **`hallucination.py`** — three independent layers (memory-grounding, capability-grounding, an opt-in local LLM judge) produce a severity; high-severity flags are escalated to the operator as a parallel human check rather than silently dropped. Advisory only — it never blocks. The nondeterministic judge can raise a flag from NONE to LOW but never drives the human-check on its own; only the deterministic layers do.
- **`invariants.py` / `checker.py`** — the 7 non-negotiable invariants (human veto always available, append-only bus, no self-modification of safety code, kill always delivered, …) and the checker that validates actions against all of them.
- **`order_gate.py`** — a typed-caps gate for irreversible actions. Decisions are gate-or-pass, never a silent block: a violation stages the action for out-of-band owner confirmation. Fail-closed when required fields are unknown; reversible (paper) actions pass.
- **`escape_detection.py` / `resource_misuse.py`** — sandbox-escape signals (crypto mining, SSH tunnels, exfiltration, port binding) and per-agent resource boundaries.

## Quickstart

```bash
git clone https://github.com/insomniac-asif/abl-core
cd abl-core
pip install -r requirements.txt
pytest -q        # 128 pass; the 8 marked `chroma` skip without a local chromadb backend
```

`pytest.ini` handles the path setup — no `PYTHONPATH` juggling. To run all 136, `pip install chromadb`; the chroma-marked tests also auto-skip below 6 GB of free RAM rather than thrash the box.

## Limitations

- **This is an excerpt, not a product.** Imports resolve and the tests run, but you are looking at three subsystems lifted from a larger private system — the agents, the bus, and the backend that wires these together are not here.
- The egress gateway's real content detectors live in the private backend and are **injected at wire time**; standalone, `classify()` returns `UNKNOWN` (fail-closed) for everything. `egress_bootstrap.py` shows the minimal standalone registration.
- The gateway covers the paths routed through it. Code that opens its own socket is out of scope here — that's what the `check_background_egress.py` CI guard and the audit log exist to catch.
- Retrieval's entity extraction is list-and-regex, not NER. That's a deliberate trade: deterministic and testable over clever.

## Provenance & honesty

- Excerpted from a private repo I author alone. The private repo stays private — **that's the whole point of the project.**
- The egress gateway is my own code, written against a third-party MIT-licensed self-hosted workspace that ABL runs inside. That host project is not vendored here.
- Personal data was removed for publication: names in docstrings and tests are placeholders, and my own network addresses were replaced with equivalents from the same ranges. The logic is unchanged.
- Written with AI assistance, like most of my work. The design decisions, the debugging, and the calls about what's actually true are mine.

## License

MIT — see [LICENSE](LICENSE).

---

<div align="center">

Part of [Absent Born Labs](https://absentbornlabs.org) · more at [github.com/insomniac-asif](https://github.com/insomniac-asif)

</div>
