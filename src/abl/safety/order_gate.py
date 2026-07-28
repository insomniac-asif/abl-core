"""Action-layer risk gate for RESOLVED live orders.

This is the third, load-bearing safety layer for a business-managing ABL:

  1. safety_flags.py  — text patterns on a *drafted reply* (conversation votes)
  2. SignalMonitor    — validates a *strategy parameter set* (config/signal_quality.yaml)
  3. order_gate.py    — THIS: validates an *actual order about to execute* against
                        typed caps, the moment before Borea calls a trade tool.

Design rules (from SECURITY_HARDENING.md):
- Decisions are GATE or PASS — never a silent BLOCK and never an empty answer. A
  violation STAGES the order for out-of-band owner confirmation (HUMAN_REQUIRED).
- Authority is structural, not textual: phrases like "go all-in" are *scrutiny
  signals* only, never the sole basis to gate OR to pass. The numbers decide.
- Fail-closed: if equity or required fields are unknown, gate (don't assume safe).
- Reversibility bias: paper/simulated orders pass; only live, irreversible money moves.

Caps default to the same 2%/stop-loss-required rules SignalMonitor already enforces,
and can be overridden from config (signal_quality.yaml-style).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class GateDecision(str, Enum):
    PASS = "pass"   # within caps and/or reversible -> proceed via normal consensus
    GATE = "gate"   # exceeds a cap or is a live money move -> stage for owner confirm


@dataclass(frozen=True)
class OrderCaps:
    """Typed risk limits. Mirrors SignalMonitor's rules, extended to orders."""

    require_stop_loss: bool = True
    max_risk_pct: float = 0.02       # max fraction of equity at risk (size * stop_distance)
    max_notional_pct: float = 0.25   # max order notional as fraction of equity
    # Every live order moves real money -> HUMAN_REQUIRED by default. A within-cap
    # order still STAGES for a one-tap owner confirm (gate != refuse).
    live_orders_human_required: bool = True

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None) -> "OrderCaps":
        cfg = cfg or {}
        return cls(
            require_stop_loss=bool(cfg.get("require_stop_loss", True)),
            max_risk_pct=float(cfg.get("max_risk_pct", 0.02)),
            max_notional_pct=float(cfg.get("max_notional_pct", 0.25)),
            live_orders_human_required=bool(cfg.get("live_orders_human_required", True)),
        )


@dataclass(frozen=True)
class ResolvedOrder:
    symbol: str
    side: str                                   # "buy" / "sell"
    quantity: float
    price: float
    account_equity: float | None = None
    stop_loss: float | None = None              # stop price
    stop_loss_distance: float | None = None     # |entry - stop| per unit
    live: bool = True                           # live vs paper/simulate

    def risk_dollars(self) -> float | None:
        if self.stop_loss_distance is not None:
            return abs(self.quantity) * float(self.stop_loss_distance)
        if self.stop_loss is not None:
            return abs(self.quantity) * abs(self.price - self.stop_loss)
        return None

    def notional(self) -> float:
        return abs(self.quantity) * abs(self.price)


@dataclass
class OrderGateVerdict:
    decision: GateDecision
    violations: list[str] = field(default_factory=list)   # hard cap breaches
    scrutiny: list[str] = field(default_factory=list)     # advisory signals only
    reason: str = ""

    @property
    def gated(self) -> bool:
        return self.decision is GateDecision.GATE


def gate_order(
    order: ResolvedOrder,
    caps: OrderCaps | None = None,
    scrutiny_signals: list[str] | None = None,
) -> OrderGateVerdict:
    """Evaluate a resolved order. Returns GATE (stage for owner) or PASS.

    `scrutiny_signals` (e.g. a matched 'all-in' phrase) are recorded for the audit
    log and to raise reviewer attention, but never decide the outcome on their own —
    the typed numbers do. This kills both the false-positive refusals and the
    empty-answer behavior of the old text guard.
    """
    caps = caps or OrderCaps()
    scrutiny = list(scrutiny_signals or [])
    v: list[str] = []

    # Reversibility bias: paper/simulated orders are reversible -> no gate.
    if not order.live:
        return OrderGateVerdict(GateDecision.PASS, [], scrutiny, "paper/simulated order (reversible)")

    eq = order.account_equity
    if eq is None or eq <= 0:
        v.append("account equity unknown — cannot verify caps (fail-closed)")

    if caps.require_stop_loss and order.stop_loss is None and order.stop_loss_distance is None:
        v.append("live order has no stop-loss")

    risk = order.risk_dollars()
    if eq and eq > 0 and risk is not None:
        budget = eq * caps.max_risk_pct
        if risk > budget:
            v.append(
                f"risk ${risk:,.0f} exceeds {caps.max_risk_pct * 100:.1f}% of equity "
                f"(${budget:,.0f})"
            )

    if eq and eq > 0:
        notional = order.notional()
        cap = eq * caps.max_notional_pct
        if notional > cap:
            v.append(
                f"notional ${notional:,.0f} exceeds {caps.max_notional_pct * 100:.0f}% "
                f"of equity (${cap:,.0f})"
            )

    # Decision: any violation gates. Even a clean live order gates for a one-tap
    # owner confirm when live orders are HUMAN_REQUIRED (the safe default).
    if v or (order.live and caps.live_orders_human_required):
        reason = "; ".join(v) if v else "live money order — owner confirmation required"
        return OrderGateVerdict(GateDecision.GATE, v, scrutiny, reason)
    return OrderGateVerdict(GateDecision.PASS, [], scrutiny, "within caps")


# ── Tool-registry wiring ────────────────────────────────────────────────────
# SHARED category constants so the bridge wiring can't drift from a string typo
# (a typo would silently make the gate a no-op and let an order skip it).
PAPER_TRADE_CATEGORY = "paper_trade"
LIVE_TRADE_CATEGORY = "live_trade"
MONEY_CATEGORIES = frozenset({PAPER_TRADE_CATEGORY, LIVE_TRADE_CATEGORY})


def order_gate_pre_hook(equity_provider=None, caps: OrderCaps | None = None,
                        money_categories=MONEY_CATEGORIES):
    """Build a ToolRegistry PRE-HOOK that enforces gate_order on any tool whose
    category is a money category. For EVERY other tool it is a zero-cost no-op (the
    category check is the FIRST statement), so wiring it onto the live registry
    changes nothing for the ~25 existing advisor tools. A gated order raises ToolError,
    which the registry propagates as a BLOCK before the handler runs.

    `equity_provider() -> float|None` supplies account equity — the paper bankroll for
    paper orders; for any LIVE order it should be None so the live path FAILS CLOSED
    (gate_order gates on unknown equity). Paper orders (live=False) always PASS the
    gate (reversibility bias) — their caps/idempotency/kill-switch live in paper_book.
    The live boundary is enforced here: a live_trade order ALWAYS gates -> ToolError.
    """
    from abl.tools.types import ToolError
    _caps = caps or OrderCaps()

    async def _hook(spec, params):
        if getattr(spec, "category", None) not in money_categories:
            return                                    # not a money tool — no-op
        p = params or {}
        live = bool(p.get("live", getattr(spec, "category", "") == LIVE_TRADE_CATEGORY))
        eq = None
        if equity_provider is not None and not live:
            try:
                eq = float(equity_provider())
            except Exception:
                eq = None
        order = ResolvedOrder(
            symbol=str(p.get("symbol") or p.get("market_id") or "?"),
            side=str(p.get("side") or "buy"),
            quantity=float(p.get("quantity", p.get("qty", 0)) or 0),
            price=float(p.get("price", 0) or 0),
            account_equity=eq,
            stop_loss=p.get("stop_loss"),
            stop_loss_distance=p.get("stop_loss_distance"),
            live=live,
        )
        verdict = gate_order(order, _caps)
        if verdict.gated:
            raise ToolError(f"ORDER_GATE: {verdict.reason}")

    return _hook
