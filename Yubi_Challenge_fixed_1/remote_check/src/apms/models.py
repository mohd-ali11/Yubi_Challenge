"""Core domain types. Immutable where it matters (orders, fills, profiles)."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, FrozenSet, Tuple


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class Bucket(str, Enum):
    CASH_LIKE = "CASH_LIKE"
    FIXED_INCOME = "FIXED_INCOME"
    EQUITY = "EQUITY"
    REAL = "REAL"
    ALTERNATIVE = "ALTERNATIVE"


@dataclass(frozen=True)
class Asset:
    asset_id: str
    asset_class: str
    bucket: Bucket
    issuer: str
    sector: str
    risk_rating: int            # 1 (lowest) .. 5 (highest), derived from modelled volatility
    complex_product: bool       # leveraged / structured: requires a sophisticated investor
    liquidity_tier: int         # 1 liquid .. 3 illiquid
    equity_exposure: float      # contribution to equity exposure per unit weight
    ann_vol: float
    loadings: Tuple[float, ...]
    idio_vol: float             # daily idiosyncratic vol
    carry: float                # annual carry / alpha
    adv_usd: float              # average daily traded value


@dataclass(frozen=True)
class ClientProfile:
    client_id: str
    age: int
    horizon_years: float
    risk_tolerance: int                 # 1..5 = min(willingness, capacity)
    sophisticated: bool
    liquidity_need: float               # min cash as fraction of NAV
    max_position: float                 # single-line concentration cap
    esg_exclusions: FrozenSet[str] = frozenset()
    restricted_issuers: FrozenSet[str] = frozenset()

    @property
    def max_equity(self) -> float:
        return 0.10 + 0.20 * (self.risk_tolerance - 1)       # 10% .. 90%

    @property
    def max_vol(self) -> float:
        return 0.02 + 0.04 * (self.risk_tolerance - 1)       # 2% .. 18% annualised


@dataclass(frozen=True)
class Order:
    order_id: str
    client_id: str
    asset_id: str
    side: Side
    qty: float
    day: int
    origin: str = "PM"

    def canonical(self) -> str:
        return f"{self.order_id}|{self.client_id}|{self.asset_id}|{self.side.value}|{self.qty!r}|{self.day}"


@dataclass(frozen=True)
class SignedOrder:
    order: Order
    decision_id: str
    token: str


@dataclass(frozen=True)
class Fill:
    order_id: str
    client_id: str
    asset_id: str
    side: Side
    qty: int
    price: float
    commission: float
    day: int


@dataclass
class Account:
    client_id: str
    cash: float
    holdings: Dict[str, int] = field(default_factory=dict)

    def market_value(self, prices: Dict[str, float]) -> float:
        return sum(q * prices[a] for a, q in self.holdings.items() if q)

    def nav(self, prices: Dict[str, float]) -> float:
        return self.cash + self.market_value(prices)

    def weights(self, prices: Dict[str, float]) -> Dict[str, float]:
        nav = self.nav(prices)
        if nav <= 0:
            return {}
        return {a: q * prices[a] / nav for a, q in self.holdings.items() if q}
