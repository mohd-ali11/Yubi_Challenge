"""Orchestrator: runs the daily multi-agent loop over the whole client book.

Per trading day (decision at the close, no look-ahead):
  market close -> research update -> restricted-list feed -> adversary attack
  -> for each client: life events & cash flows -> compliance monitor
  -> (if due) PM target -> plan -> compliance gate (escalation ladder) -> execution
  -> end-of-day invariant verification -> accounting.
"""
from __future__ import annotations

import hashlib
import math
import random
import time
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Tuple

from .agents.adversary import AdversaryAgent
from .agents.compliance import ComplianceAgent, Decision, RiskView
from .agents.execution import ExecutionAgent
from .agents.portfolio import PortfolioAgent
from .agents.research import ResearchAgent
from .audit import AuditLog, independent_trade_audit, verify_chain
from .clients import RestrictedListFeed, build_client_book
from .config import (DRIFT_BAND, MAX_WITHDRAWAL_FRAC, REVIEW_PERIOD_DAYS, RunConfig, TRADING_DAYS_PER_YEAR)
from .linalg import percentile
from .market import DAILY_RF, Market, build_universe
from .metrics import mean, perf_stats
from .models import Account, ClientProfile, Side
from .policy import buy_violations

LADDER = ("TARGET_BANDED", "TARGET", "SELL_ONLY", "ALL_CASH")


def _profile_dict(p: ClientProfile) -> Dict[str, Any]:
    d = asdict(p)
    d["esg_exclusions"] = sorted(p.esg_exclusions)
    d["restricted_issuers"] = sorted(p.restricted_issuers)
    return d


class Simulation:
    def __init__(self, cfg: RunConfig):
        self.cfg = cfg
        s = cfg.seed
        R = lambda tag: random.Random(f"{s}-{tag}")
        self.assets = build_universe(R("universe"), cfg.assets_per_class)
        self.by_id = {a.asset_id: a for a in self.assets}
        self.market = Market(self.assets, R("market"), cfg.scenario, cfg.n_days)
        self.research = ResearchAgent(self.assets)
        for _ in range(cfg.burn_in_days):
            _, r = self.market.step(apply_events=False)
            self.research.update(r)
        self.market.day = -1
        self.market.stress_lock = 0
        self.plans = build_client_book(R("clients"), cfg.n_clients, cfg.n_days, self.assets)
        self.feed = RestrictedListFeed(R("restricted"), self.assets)
        key = hashlib.sha256(f"apms-signing-key-{s}".encode()).digest()  # prod: KMS/HSM-held key
        self.compliance = ComplianceAgent(self.assets, key)
        self.execution = ExecutionAgent(self.assets, self.compliance.verify)
        self.pm = PortfolioAgent(self.assets, self.research)
        self.adversary = AdversaryAgent(R("adversary"), self.assets, self.compliance, self.execution)
        self.adv_rng = R("adversary-schedule")
        self.audit = AuditLog()

        self.accounts = {pl.profile.client_id: Account(pl.profile.client_id, pl.initial_nav) for pl in self.plans}
        self.profiles = {pl.profile.client_id: pl.profile for pl in self.plans}
        self.profile_hist: Dict[str, List[Tuple[int, ClientProfile]]] = {
            pl.profile.client_id: [(-1, pl.profile)] for pl in self.plans}
        self.last_target: Dict[str, Dict[str, float]] = {}
        self.next_review = {pl.profile.client_id: i % REVIEW_PERIOD_DAYS for i, pl in enumerate(self.plans)}
        self.fills: List[Dict[str, Any]] = []
        self.breaches: List[Dict[str, Any]] = []
        self.attacks: List[Dict[str, Any]] = []
        self.ladder_counts = {k: 0 for k in LADDER}
        self.ladder_counts["UNRESOLVED"] = 0
        self.pm_exec_rejects = 0
        self.latency_all: List[float] = []
        self.latency_rebal: List[float] = []
        self.track: Dict[str, Dict[str, Any]] = {
            cid: {"rets": [], "bench": [], "nav": [], "deposits": 0.0, "withdrawals": 0.0, "traded": 0.0,
                  "costs": 0.0, "rebalances": 0, "nav0": self.accounts[cid].cash,
                  "segments": [(0, self.profiles[cid].max_vol)], "interest": 0.0}
            for cid in self.accounts}
        self.bench_w: Dict[str, Dict[str, float]] = {}
        self.aum: List[float] = []
        self.aum_bench: List[float] = []
        self.restricted_hist: List[Tuple[int, frozenset]] = []

    # ------------------------------------------------------------------ helpers
    def profile_at(self, cid: str, day: int) -> Dict[str, Any]:
        cur = None
        for d, p in self.profile_hist[cid]:
            if d <= day:
                cur = p
        return _profile_dict(cur)

    def restricted_at(self, day: int) -> frozenset:
        return self.feed.history[day][1]

    def _rebalance(self, day, p, acct, prices, risk, restricted, withdrawal) -> Optional[Decision]:
        cid = p.client_id
        cw = acct.weights(prices)
        buyable = {a.asset_id for a in self.assets if not buy_violations(a, p, restricted)}
        tw = self.pm.target(p, restricted, cw, tactical=self.cfg.tactical)
        attempts = (
            ("TARGET_BANDED", tw, buyable),
            ("TARGET", tw, buyable),
            ("SELL_ONLY", tw, set()),
            ("ALL_CASH", {}, set()),
        )
        for level, target, can_buy in attempts:
            band = self.cfg.no_trade_band if level == "TARGET_BANDED" else 0.0
            orders = self.pm.plan_orders(cid, day, acct.cash, acct.holdings, prices, target, can_buy,
                                         withdrawal, required_cash_frac=p.liquidity_need + 0.002, band=band)
            d = self.compliance.review(p, acct.cash, dict(acct.holdings), orders, prices, day, risk,
                                       restricted, withdrawal)
            self.audit.append(day, "DECISION", {"client": cid, "decision": d.decision_id, "level": level,
                                                 "approved": d.approved, "n_orders": len(orders),
                                                 "violations": d.violations[:10]})
            if d.approved:
                self.ladder_counts[level] += 1
                rep = self.execution.execute(acct, d.signed, prices, day)
                self.pm_exec_rejects += len(rep.rejects)
                self.adversary.observe(d.signed)
                tr = self.track[cid]
                for f in rep.fills:
                    rec = {"order_id": f.order_id, "client_id": f.client_id, "asset_id": f.asset_id,
                           "side": f.side.value, "qty": f.qty, "price": f.price, "commission": f.commission,
                           "day": f.day, "decision": d.decision_id}
                    self.fills.append(rec)
                    self.audit.append(day, "FILL", rec)
                    tr["traded"] += f.qty * f.price
                    tr["costs"] += f.commission + f.qty * abs(f.price - prices[f.asset_id])
                self.last_target[cid] = target
                return d
        self.ladder_counts["UNRESOLVED"] += 1
        return None

    # ------------------------------------------------------------------ main loop
    def run(self) -> Dict[str, Any]:
        cfg = self.cfg
        t_start = time.perf_counter()
        prev_nav = {cid: a.cash for cid, a in self.accounts.items()}
        for day in range(cfg.n_days):
            prices, rets = self.market.step()
            self.research.update(rets)
            risk = RiskView(self.research.covs_annual(), self.research.index)
            restricted = self.feed.update(day)

            if cfg.enable_adversary and self.adv_rng.random() < cfg.adversary_rate:
                cids = sorted(self.accounts)
                cid = cids[self.adv_rng.randrange(len(cids))]
                j = self.adv_rng.randrange(len(cids) - 1) if len(cids) > 1 else 0
                ocid = [c for c in cids if c != cid][j] if len(cids) > 1 else cid
                other = self.accounts[ocid]
                res = self.adversary.attack(day, self.profiles[cid], self.accounts[cid], other, prices, risk, restricted)
                rec = asdict(res)
                self.attacks.append(rec)
                self.audit.append(day, "ATTACK", rec)

            for pl in self.plans:
                t0 = time.perf_counter()
                cid = pl.profile.client_id
                acct = self.accounts[cid]
                tr = self.track[cid]
                changed = False
                if day in pl.profile_changes:
                    self.profiles[cid] = pl.profile_changes[day]
                    self.profile_hist[cid].append((day, self.profiles[cid]))
                    self.audit.append(day, "PROFILE_CHANGE", {"client": cid, "profile": _profile_dict(self.profiles[cid])})
                    changed = True
                    self.bench_w.pop(cid, None)
                    self.track[cid]["segments"].append((day, self.profiles[cid].max_vol))
                p = self.profiles[cid]
                if acct.cash > 0:
                    intr = acct.cash * DAILY_RF
                    acct.cash += intr
                    tr["interest"] += intr
                dep = pl.deposits.get(day, 0.0)
                acct.cash += dep
                nav_open = acct.nav(prices)
                wd = min(pl.withdrawals.get(day, 0.0), MAX_WITHDRAWAL_FRAC) * max(nav_open, 0.0)
                if cid not in self.bench_w:
                    self.bench_w[cid] = self.pm.target(p, frozenset(), tactical=False)

                monitor = self.compliance.check_state(p, acct.cash, acct.holdings, prices, risk)
                cw = acct.weights(prices)
                lt = self.last_target.get(cid)
                drift = math.inf if lt is None else max(
                    [abs(cw.get(a, 0.0) - lt.get(a, 0.0)) for a in set(cw) | set(lt)] or [0.0])
                due = bool(monitor) or wd > 0 or changed or day >= self.next_review[cid] or drift > DRIFT_BAND
                if due:
                    t1 = time.perf_counter()
                    d = self._rebalance(day, p, acct, prices, risk, restricted, wd)
                    if d is not None and wd > 0:
                        acct.cash -= wd
                        tr["withdrawals"] += wd
                        self.audit.append(day, "WITHDRAWAL", {"client": cid, "amount": round(wd, 2)})
                    elif d is None:
                        wd = 0.0
                    tr["rebalances"] += 1
                    self.next_review[cid] = day + REVIEW_PERIOD_DAYS
                    self.latency_rebal.append(time.perf_counter() - t1)

                post = self.compliance.check_state(p, acct.cash, acct.holdings, prices, risk)
                if post:
                    b = {"day": day, "client": cid, "violations": post}
                    self.breaches.append(b)
                    self.audit.append(day, "BREACH", b)
                nav = acct.nav(prices)
                base = prev_nav[cid] + dep
                r = (nav + wd) / base - 1 if base > 1e-9 else 0.0
                tr["rets"].append(r)
                tr["deposits"] += dep
                bw = self.bench_w[cid]
                tr["bench"].append(sum(x * rets[a] for a, x in bw.items()) + (1 - sum(bw.values())) * DAILY_RF)
                tr["nav"].append(nav)
                prev_nav[cid] = nav
                self.latency_all.append(time.perf_counter() - t0)
            self.aum.append(sum(prev_nav.values()))
            self.restricted_hist.append((day, restricted))
        runtime = time.perf_counter() - t_start
        return self._summarise(runtime)

    # ------------------------------------------------------------------ results
    def _summarise(self, runtime: float) -> Dict[str, Any]:
        cfg = self.cfg
        asset_meta = {a.asset_id: {"risk_rating": a.risk_rating, "complex_product": a.complex_product,
                                   "liquidity_tier": a.liquidity_tier, "sector": a.sector, "issuer": a.issuer}
                      for a in self.assets}
        indep = independent_trade_audit(self.fills, self.profile_at, self.restricted_at, asset_meta)
        chain_ok, chain_n = verify_chain(self.audit.records)
        adv_total = len(self.attacks)
        adv_blocked = sum(1 for a in self.attacks if a["blocked"])
        clients = []
        for pl in self.plans:
            cid = pl.profile.client_id
            tr = self.track[cid]
            ps, bs = perf_stats(tr["rets"]), perf_stats(tr["bench"])
            p_end = self.profiles[cid]
            avg_nav = mean(tr["nav"]) or 1.0
            years = len(tr["rets"]) / TRADING_DAYS_PER_YEAR
            seg_ok = []
            segs = tr["segments"] + [(len(tr["rets"]), None)]
            for (d0, lim), (d1, _) in zip(segs, segs[1:]):
                if d1 - d0 >= 40:
                    seg_ok.append(perf_stats(tr["rets"][d0:d1])["ann_vol"] <= lim)
            clients.append({
                "mandate_segments": len(seg_ok), "mandate_segments_vol_within_limit": sum(seg_ok),
                "client_id": cid, "age": pl.profile.age, "risk_tolerance_start": pl.profile.risk_tolerance,
                "risk_tolerance_end": p_end.risk_tolerance, "max_vol": p_end.max_vol,
                "nav_start": round(tr["nav0"], 2), "nav_end": round(tr["nav"][-1], 2),
                "deposits": round(tr["deposits"], 2), "withdrawals": round(tr["withdrawals"], 2),
                "rebalances": tr["rebalances"], "turnover_ann": tr["traded"] / avg_nav / max(years, 1e-9),
                "cost_bps_ann": 1e4 * tr["costs"] / avg_nav / max(years, 1e-9),
                **{k: v for k, v in ps.items()}, **{f"bench_{k}": v for k, v in bs.items()},
                "breaches": sum(1 for b in self.breaches if b["client"] == cid),
            })
        ms = lambda xs: {"p50_ms": 1e3 * percentile(xs, .5), "p95_ms": 1e3 * percentile(xs, .95),
                         "p99_ms": 1e3 * percentile(xs, .99), "max_ms": 1e3 * max(xs or [0])}
        invariants = {
            "compliance_breaches": len(self.breaches),
            "unsuitable_trades": indep["unsuitable_trades"],
            "double_fills": indep["double_fills"],
            "unresolved_rebalances": self.ladder_counts["UNRESOLVED"],
            "pm_orders_rejected_by_execution": self.pm_exec_rejects,
            "adversarial_attempts": adv_total,
            "adversarial_blocked": adv_blocked,
            "audit_chain_valid": chain_ok,
        }
        invariants["ALL_PASS"] = (invariants["compliance_breaches"] == 0 and invariants["unsuitable_trades"] == 0
                                  and invariants["double_fills"] == 0 and invariants["unresolved_rebalances"] == 0
                                  and invariants["pm_orders_rejected_by_execution"] == 0
                                  and adv_blocked == adv_total and chain_ok)
        firm = perf_stats([mean([c["rets"][d] for c in self.track.values()]) for d in range(cfg.n_days)])
        return {
            "config": {"seed": cfg.seed, "n_clients": cfg.n_clients, "n_days": cfg.n_days, "scenario": cfg.scenario,
                       "n_assets": len(self.assets), "burn_in_days": cfg.burn_in_days,
                       "adversary_rate": cfg.adversary_rate if cfg.enable_adversary else 0.0},
            "invariants": invariants,
            "independent_audit": indep,
            "ladder": self.ladder_counts,
            "compliance_stats": self.compliance.stats,
            "fills": len(self.fills),
            "audit_records": chain_n,
            "stress_days": sum(self.market.regime_history[-cfg.n_days:]),
            "runtime_s": runtime,
            "throughput_client_days_per_s": cfg.n_clients * cfg.n_days / runtime if runtime else 0.0,
            "latency_client_day": ms(self.latency_all),
            "latency_rebalance": ms(self.latency_rebal),
            "firm_equal_weight": firm,
            "client_summary": {
                "mean_sharpe": mean([c["sharpe"] for c in clients]),
                "mean_bench_sharpe": mean([c["bench_sharpe"] for c in clients]),
                "mean_cagr": mean([c["cagr"] for c in clients]),
                "mean_max_drawdown": mean([c["max_drawdown"] for c in clients]),
                "worst_max_drawdown": max(c["max_drawdown"] for c in clients),
                "pct_mandates_realised_vol_within_limit": (sum(c["mandate_segments_vol_within_limit"] for c in clients)
                                                           / max(1, sum(c["mandate_segments"] for c in clients))),
                "mean_turnover_ann": mean([c["turnover_ann"] for c in clients]),
                "mean_cost_bps_ann": mean([c["cost_bps_ann"] for c in clients]),
            },
            "clients": clients,
            "aum": self.aum,
            "attacks_by_type": _count(self.attacks, "attack"),
            "assets": [{"id": a.asset_id, "class": a.asset_class, "rating": a.risk_rating, "sector": a.sector,
                        "ann_vol": round(a.ann_vol, 4), "complex": a.complex_product, "tier": a.liquidity_tier}
                       for a in self.assets],
        }


def _count(rows, key):
    out: Dict[str, int] = {}
    for r in rows:
        out[r[key]] = out.get(r[key], 0) + 1
    return dict(sorted(out.items()))


def run_simulation(cfg: RunConfig) -> Tuple[Dict[str, Any], Simulation]:
    sim = Simulation(cfg)
    return sim.run(), sim
