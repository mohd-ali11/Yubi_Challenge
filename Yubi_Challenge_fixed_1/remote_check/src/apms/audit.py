"""Tamper-evident audit trail + independent post-hoc auditor.

The auditor intentionally re-implements the suitability rules from the raw
profile fields instead of importing `policy.py`, so a regression in the policy
module cannot silently certify its own trades.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, Iterable, List, Tuple

GENESIS = "0" * 64


class AuditLog:
    def __init__(self) -> None:
        self.records: List[Dict[str, Any]] = []
        self._prev = GENESIS

    def append(self, day: int, kind: str, payload: Dict[str, Any]) -> None:
        rec = {"seq": len(self.records), "day": day, "kind": kind, "payload": payload, "prev": self._prev}
        h = hashlib.sha256(json.dumps(rec, sort_keys=True, default=str).encode()).hexdigest()
        rec["hash"] = h
        self._prev = h
        self.records.append(rec)

    def write(self, path: str) -> None:
        with open(path, "w") as f:
            for r in self.records:
                f.write(json.dumps(r, sort_keys=True, default=str) + "\n")


def verify_chain(records: Iterable[Dict[str, Any]]) -> Tuple[bool, int]:
    prev = GENESIS
    n = 0
    for r in records:
        body = {k: r[k] for k in ("seq", "day", "kind", "payload", "prev")}
        if r["prev"] != prev:
            return False, n
        h = hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()
        if h != r["hash"]:
            return False, n
        prev = h
        n += 1
    return True, n


def independent_trade_audit(fills: List[Dict[str, Any]], profile_at, restricted_at, asset_meta: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Re-check every executed BUY against the profile/no-buy list in force that day.

    profile_at(client_id, day) -> dict of raw profile fields
    restricted_at(day) -> set of firm-restricted issuers
    """
    unsuitable = []
    seen = set()
    dupes = 0
    for f in fills:
        if f["order_id"] in seen:
            dupes += 1
        seen.add(f["order_id"])
        if f["side"] != "BUY":
            continue
        a = asset_meta[f["asset_id"]]
        p = profile_at(f["client_id"], f["day"])
        reasons = []
        if a["risk_rating"] > p["risk_tolerance"]:
            reasons.append("risk")
        if a["complex_product"] and not p["sophisticated"]:
            reasons.append("complex")
        if a["liquidity_tier"] >= 3 and (p["horizon_years"] < 5 or p["liquidity_need"] > 0.10):
            reasons.append("liquidity")
        if a["sector"] in p["esg_exclusions"]:
            reasons.append("esg")
        if a["issuer"] in p["restricted_issuers"] or a["issuer"] in restricted_at(f["day"]):
            reasons.append("restricted")
        if reasons:
            unsuitable.append({**f, "reasons": reasons})
    return {"fills_audited": len(fills), "unsuitable_trades": len(unsuitable), "double_fills": dupes,
            "examples": unsuitable[:5]}
