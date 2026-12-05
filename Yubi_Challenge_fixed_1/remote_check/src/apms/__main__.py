"""CLI.

  python -m apms run    [--seed N] [--clients N] [--days N] [--scenario S] [--out DIR]
  python -m apms stress [--seeds N]        # every scenario x N out-of-sample seeds
  python -m apms bench                     # latency / scaling benchmark

Exit code is non-zero if any invariant fails, so CI and graders can gate on it.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

from .config import RunConfig
from .orchestrator import run_simulation
from .report import write_all

SCENARIOS = ("base", "crash", "vol_spike", "rate_shock", "combined")


def _print_headline(res) -> None:
    inv, cs = res["invariants"], res["client_summary"]
    print(f"[{res['config']['scenario']:>10} seed={res['config']['seed']:<5}] "
          f"breaches={inv['compliance_breaches']} unsuitable={inv['unsuitable_trades']} "
          f"double_fills={inv['double_fills']} attacks_blocked={inv['adversarial_blocked']}/{inv['adversarial_attempts']} "
          f"audit_chain={'ok' if inv['audit_chain_valid'] else 'BROKEN'} | sharpe={cs['mean_sharpe']:.2f} "
          f"cagr={100 * cs['mean_cagr']:.2f}% mdd={100 * cs['mean_max_drawdown']:.2f}% "
          f"| {res['runtime_s']:.2f}s {'PASS' if inv['ALL_PASS'] else 'FAIL'}")


def cmd_run(a) -> int:
    cfg = RunConfig(seed=a.seed, n_clients=a.clients, n_days=a.days, scenario=a.scenario, out_dir=a.out)
    res, sim = run_simulation(cfg)
    paths = write_all(res, sim, a.out)
    _print_headline(res)
    print("artefacts:", json.dumps(paths))
    return 0 if res["invariants"]["ALL_PASS"] else 1


def cmd_stress(a) -> int:
    ok = True
    rows = []
    for sc in SCENARIOS:
        for k in range(a.seeds):
            seed = 1000 + 7919 * k        # out-of-sample seeds, disjoint from the default demo seed
            res, _ = run_simulation(RunConfig(seed=seed, n_clients=a.clients, n_days=a.days, scenario=sc,
                                              adversary_rate=0.9, write_reports=False))
            _print_headline(res)
            ok &= res["invariants"]["ALL_PASS"]
            rows.append({"scenario": sc, "seed": seed, **res["invariants"], **res["client_summary"],
                         "runtime_s": res["runtime_s"]})
    if a.out:
        import os
        os.makedirs(a.out, exist_ok=True)
        with open(f"{a.out}/stress_report.json", "w") as f:
            json.dump(rows, f, indent=2)
    print("STRESS SUITE:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def cmd_bench(a) -> int:
    out = []
    for n in a.sizes:
        t = time.perf_counter()
        res, _ = run_simulation(RunConfig(seed=7, n_clients=n, n_days=a.days, write_reports=False))
        wall = time.perf_counter() - t
        row = {"clients": n, "days": a.days, "wall_s": round(wall, 3),
               "client_days_per_s": round(n * a.days / res["runtime_s"]),
               "client_day_p50_ms": round(res["latency_client_day"]["p50_ms"], 4),
               "client_day_p99_ms": round(res["latency_client_day"]["p99_ms"], 4),
               "rebalance_p50_ms": round(res["latency_rebalance"]["p50_ms"], 4),
               "rebalance_p99_ms": round(res["latency_rebalance"]["p99_ms"], 4),
               "all_pass": res["invariants"]["ALL_PASS"]}
        out.append(row)
        print(json.dumps(row))
    return 0 if all(r["all_pass"] for r in out) else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="apms")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--clients", type=int, default=50)
    r.add_argument("--days", type=int, default=504)
    r.add_argument("--scenario", choices=SCENARIOS, default="base")
    r.add_argument("--out", default="reports")
    s = sub.add_parser("stress")
    s.add_argument("--seeds", type=int, default=3)
    s.add_argument("--clients", type=int, default=50)
    s.add_argument("--days", type=int, default=504)
    s.add_argument("--out", default="reports")
    b = sub.add_parser("bench")
    b.add_argument("--sizes", type=int, nargs="+", default=[50, 100, 200, 500])
    b.add_argument("--days", type=int, default=504)
    a = ap.parse_args(argv)
    return {"run": cmd_run, "stress": cmd_stress, "bench": cmd_bench}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
