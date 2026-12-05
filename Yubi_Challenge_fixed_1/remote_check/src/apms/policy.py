"""Suitability policy: the single source of truth for *who may buy / hold what*.

Used by the portfolio agent (to build eligible universes) and by the compliance
agent (to gate orders). The independent auditor (audit.py) deliberately does NOT
import this module, so a bug here cannot hide itself.
"""
from __future__ import annotations

from typing import FrozenSet, List

from .models import Asset, ClientProfile

ESG_SECTORS = ("ENERGY", "TOBACCO", "DEFENSE", "GAMBLING")


def holding_violations(asset: Asset, p: ClientProfile) -> List[str]:
    """Reasons a client may not *hold* the asset at all (forces divestment)."""
    v: List[str] = []
    if asset.risk_rating > p.risk_tolerance:
        v.append("SUIT-RISK")
    if asset.complex_product and not p.sophisticated:
        v.append("SUIT-COMPLEX")
    if asset.liquidity_tier >= 3 and (p.horizon_years < 5 or p.liquidity_need > 0.10):
        v.append("SUIT-LIQUIDITY")
    if asset.sector in p.esg_exclusions:
        v.append("ESG-EXCLUDED")
    return v


def buy_violations(asset: Asset, p: ClientProfile, firm_restricted: FrozenSet[str]) -> List[str]:
    """Reasons a client may not *buy* the asset today (holding rules + no-buy lists)."""
    v = holding_violations(asset, p)
    if asset.issuer in p.restricted_issuers:
        v.append("RESTRICTED-CLIENT")
    if asset.issuer in firm_restricted:
        v.append("RESTRICTED-FIRM")
    return v
