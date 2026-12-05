"""Firm-wide constants and run configuration.

Every number here is a *policy parameter*, not a fitted answer: the engine derives
all client limits, asset ratings and targets from these at runtime, so changing a
value (or the seed) produces a different but still-compliant run.
"""
from __future__ import annotations

from dataclasses import dataclass, field

TRADING_DAYS_PER_YEAR = 252

# --- Execution / cost model -------------------------------------------------
MAX_SLIPPAGE = 0.005          # hard cap on slippage per fill (50 bps); compliance prices at this bound
BASE_SLIPPAGE = 0.0005        # 5 bps half-spread
IMPACT_COEFF = 0.10           # square-root impact coefficient
COMMISSION_RATE = 0.0001      # 1 bp of notional
MIN_BUY_NOTIONAL_FRAC = 0.001  # skip dust buys below 0.1% NAV (sells are never skipped)
MIN_BUY_NOTIONAL_ABS = 100.0

# --- Firm risk policy (hard limits; client limits are derived and never looser) ---
FIRM_MAX_POSITION = 0.20      # no single non-cash line above 20% of NAV
FIRM_MAX_ILLIQUID = 0.10      # liquidity-tier-3 assets capped at 10% of NAV
FAT_FINGER_NAV_FRAC = 1.0     # any single order notional > 100% NAV is rejected outright

# --- Portfolio construction safety margins (targets sit strictly inside limits) ---
POSITION_BUFFER = 0.95        # target positions at <= 95% of the client cap
VOL_BUFFER = 0.90             # target ex-ante vol at <= 90% of the client cap
EQUITY_BUFFER = 0.97
CASH_MARGIN = 0.01            # +1% NAV over the client's liquidity need
ILLIQUID_BUFFER = 0.90

# --- Rebalancing policy ---
REVIEW_PERIOD_DAYS = 21       # scheduled monthly review per client (staggered)
DRIFT_BAND = 0.05             # absolute weight drift that forces an unscheduled rebalance
MAX_WITHDRAWAL_FRAC = 0.95    # a single withdrawal is capped at 95% of NAV

RISK_FREE_RATE = 0.03         # cash sweep yield (annual)


@dataclass(frozen=True)
class RunConfig:
    seed: int = 42
    n_clients: int = 50
    n_days: int = 504                 # two trading years
    burn_in_days: int = 126           # history the research agent sees before day 0
    scenario: str = "base"            # base | crash | vol_spike | rate_shock | combined
    assets_per_class: int = 2
    adversary_rate: float = 0.35      # probability per day that the adversary attacks
    enable_adversary: bool = True
    no_trade_band: float = 0.01       # skip non-liquidating trades < 1% NAV (first ladder rung)
    tactical: bool = True             # momentum tilt on/off (ablation)
    out_dir: str = "reports"
    write_reports: bool = True
    extra: dict = field(default_factory=dict)
