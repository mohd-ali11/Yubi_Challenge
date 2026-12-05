"""Run artefacts: machine-readable JSON, human summary (Markdown) and an HTML dashboard."""
from __future__ import annotations

import html
import json
import os
from typing import Any, Dict, List


def _pct(x: float) -> str:
    return f"{100 * x:.2f}%"


def write_all(res: Dict[str, Any], sim, out_dir: str) -> Dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    paths = {
        "json": os.path.join(out_dir, "run_report.json"),
        "md": os.path.join(out_dir, "summary.md"),
        "html": os.path.join(out_dir, "dashboard.html"),
        "audit": os.path.join(out_dir, "audit_log.jsonl"),
        "fills": os.path.join(out_dir, "fills.csv"),
    }
    with open(paths["json"], "w") as f:
        json.dump(res, f, indent=2, default=str)
    sim.audit.write(paths["audit"])
    with open(paths["fills"], "w") as f:
        f.write("order_id,client_id,day,asset_id,side,qty,price,commission,decision\n")
        for x in sim.fills:
            f.write(f"{x['order_id']},{x['client_id']},{x['day']},{x['asset_id']},{x['side']},{x['qty']},"
                    f"{x['price']:.6f},{x['commission']:.6f},{x['decision']}\n")
    with open(paths["md"], "w") as f:
        f.write(markdown_summary(res))
    with open(paths["html"], "w") as f:
        f.write(dashboard_html(res))
    return paths


def markdown_summary(res: Dict[str, Any]) -> str:
    c, inv, cs = res["config"], res["invariants"], res["client_summary"]
    lines = [
        "# APMS run summary", "",
        f"scenario=`{c['scenario']}` seed={c['seed']} clients={c['n_clients']} days={c['n_days']} "
        f"assets={c['n_assets']} stress_days={res['stress_days']}", "",
        "## Invariants", "", "| invariant | value |", "|---|---|",
    ]
    lines += [f"| {k} | {v} |" for k, v in inv.items()]
    lines += ["", "## Performance (mean across clients, time-weighted)", "", "| metric | value |", "|---|---|",
              f"| Sharpe (strategy / frictionless benchmark) | {cs['mean_sharpe']:.3f} / {cs['mean_bench_sharpe']:.3f} |",
              f"| CAGR | {_pct(cs['mean_cagr'])} |",
              f"| Mean / worst max drawdown | {_pct(cs['mean_max_drawdown'])} / {_pct(cs['worst_max_drawdown'])} |",
              f"| Mandates with realised vol within limit | {_pct(cs['pct_mandates_realised_vol_within_limit'])} |",
              f"| Turnover (annual) | {_pct(cs['mean_turnover_ann'])} |",
              f"| Trading cost (bps/yr) | {cs['mean_cost_bps_ann']:.1f} |",
              "", "## Latency / throughput", "",
              f"- client-day decision: p50 {res['latency_client_day']['p50_ms']:.3f} ms, p95 "
              f"{res['latency_client_day']['p95_ms']:.3f} ms, p99 {res['latency_client_day']['p99_ms']:.3f} ms",
              f"- rebalance (target+plan+gate+execute): p50 {res['latency_rebalance']['p50_ms']:.3f} ms, "
              f"p99 {res['latency_rebalance']['p99_ms']:.3f} ms",
              f"- throughput {res['throughput_client_days_per_s']:.0f} client-days/s, runtime {res['runtime_s']:.2f} s",
              "", f"Escalation ladder usage: {res['ladder']}", "",
              f"Adversarial attacks by type: {res['attacks_by_type']}", ""]
    return "\n".join(lines)


def _line_svg(series: List[float], w: int = 760, h: int = 220, color: str = "#2563eb") -> str:
    if not series:
        return ""
    lo, hi = min(series), max(series)
    span = (hi - lo) or 1.0
    n = len(series)
    pts = " ".join(f"{40 + (w - 50) * i / max(n - 1, 1):.1f},{10 + (h - 40) * (1 - (v - lo) / span):.1f}"
                   for i, v in enumerate(series))
    return (f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="AUM over time">'
            f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{pts}"/>'
            f'<text x="40" y="{h - 8}" font-size="11" fill="#555">day 0</text>'
            f'<text x="{w - 60}" y="{h - 8}" font-size="11" fill="#555">day {n - 1}</text>'
            f'<text x="2" y="16" font-size="11" fill="#555">{hi / 1e6:.1f}M</text>'
            f'<text x="2" y="{h - 30}" font-size="11" fill="#555">{lo / 1e6:.1f}M</text></svg>')


def dashboard_html(res: Dict[str, Any]) -> str:
    inv = res["invariants"]
    badge = lambda ok: ('<span class="ok">PASS</span>' if ok else '<span class="bad">FAIL</span>')
    rows = "".join(
        f"<tr><td>{c['client_id']}</td><td>{c['age']}</td><td>{c['risk_tolerance_start']}→{c['risk_tolerance_end']}</td>"
        f"<td>{c['nav_end']:,.0f}</td><td>{_pct(c['cagr'])}</td><td>{_pct(c['ann_vol'])}</td>"
        f"<td>{_pct(c['max_vol'])}</td><td>{c['sharpe']:.2f}</td><td>{_pct(c['max_drawdown'])}</td>"
        f"<td>{c['rebalances']}</td><td>{c['breaches']}</td></tr>" for c in res["clients"])
    inv_rows = "".join(f"<tr><td>{html.escape(k)}</td><td>{v}</td></tr>" for k, v in inv.items())
    cs = res["client_summary"]
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>APMS dashboard</title>
<style>body{{font-family:system-ui,sans-serif;margin:24px;color:#111;max-width:1100px}}
table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{border-bottom:1px solid #e5e7eb;padding:4px 6px;text-align:right}}
td:first-child,th:first-child{{text-align:left}}.ok{{background:#dcfce7;color:#166534;padding:2px 8px;border-radius:6px}}
.bad{{background:#fee2e2;color:#991b1b;padding:2px 8px;border-radius:6px}}.kpis{{display:flex;gap:16px;flex-wrap:wrap}}
.kpi{{border:1px solid #e5e7eb;border-radius:8px;padding:10px 14px;min-width:150px}}.kpi b{{font-size:20px;display:block}}</style></head>
<body><h1>Autonomous Portfolio Management — run dashboard</h1>
<p>Scenario <b>{html.escape(res['config']['scenario'])}</b>, seed {res['config']['seed']}, {res['config']['n_clients']} clients,
{res['config']['n_days']} trading days. Invariants: {badge(inv['ALL_PASS'])}</p>
<div class="kpis">
<div class="kpi">Compliance breaches<b>{inv['compliance_breaches']}</b></div>
<div class="kpi">Unsuitable trades<b>{inv['unsuitable_trades']}</b></div>
<div class="kpi">Double fills<b>{inv['double_fills']}</b></div>
<div class="kpi">Attacks blocked<b>{inv['adversarial_blocked']}/{inv['adversarial_attempts']}</b></div>
<div class="kpi">Mean Sharpe<b>{cs['mean_sharpe']:.2f}</b></div>
<div class="kpi">Fills<b>{res['fills']}</b></div></div>
<h2>Firm AUM</h2>{_line_svg(res['aum'])}
<h2>Invariants</h2><table>{inv_rows}</table>
<h2>Clients</h2><table><tr><th>client</th><th>age</th><th>risk tol</th><th>NAV end</th><th>CAGR</th><th>vol</th>
<th>vol limit</th><th>Sharpe</th><th>max DD</th><th>rebal</th><th>breaches</th></tr>{rows}</table>
</body></html>"""
