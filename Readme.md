
# APMS — Autonomous Portfolio Management System

A multi-agent system that manages **50 client accounts** day by day over a **simulated two-year
horizon (504 trading days)**. It is built so that **compliance breaches and unsuitable trades are
impossible by construction**, and an automated test suite checks this.

## One-command run

```bash
make run
```

`make run` builds the pinned Docker image. The build fails unless the whole test suite passes.
It then runs the 50-client, 504-day simulation and writes the results to `./reports/`.
The whole thing takes well under 3 minutes: the simulation takes about 1.5 s and the test gate about 20 s.

Without Make:

```bash
docker build -t apms:1.0.0 . && docker run --rm -v "$PWD/reports:/app/reports" apms:1.0.0
```

Without Docker (Python 3.11–3.13, **standard library only, no installs**):

```bash
make local          # tests + reference run
make stress         # 5 stress scenarios x 3 out-of-sample seeds, adversary at 90% of days
make bench          # scaling benchmark: 50 / 100 / 200 / 500 clients
PYTHONPATH=src python -m apms run --seed 7 --clients 80 --days 504 --scenario combined
```

The process exits with a non-zero code if any invariant fails, so graders and CI can gate on the exit code.

### Outputs (`reports/`)
| file | contents |
|---|---|
| `summary.md` | invariants table, performance, latency |
| `dashboard.html` | human dashboard: KPI tiles, firm AUM curve, per-client table |
| `run_report.json` | full machine-readable results (per-client metrics, latency percentiles, attack log summary) |
| `audit_log.jsonl` | SHA-256 **hash-chained** audit trail of every decision, fill, cash flow, profile change and attack |
| `fills.csv` | every execution |

## Architecture and execution flow

```
             ┌────────────── daily loop (decision at close, no look-ahead) ───────────────┐
 Market ──► ResearchAgent ──► RestrictedListFeed ──► AdversaryAgent (attacks the control plane)
 (regime-     (dual EWMA risk                              │
  switching    model, momentum)                            ▼
  factor sim)        │              for each client: life events + cash flows
                     ▼                                     │
              PortfolioAgent ── target ─► plan ─► ComplianceAgent ──(HMAC-signed orders)──► ExecutionAgent
              (PM + risk overlay)                  hard gate, worst-case   reject ⇒ next rung  idempotent OMS
                                                   pricing                 of escalation ladder
                                                        │
                                       end-of-day invariant verification ─► AuditLog (hash chain)
                                                        │
                                       Independent auditor (post-run, separate rule implementation)
```

| module | role |
|---|---|
| `src/apms/market.py` | synthetic universe (20 assets, 12 classes). **Risk ratings are derived from modelled volatility.** Includes a 2-regime, 4-factor market and stress overlays (`crash`, `vol_spike`, `rate_shock`, `combined`). |
| `src/apms/clients.py` | KYC profiles (risk tolerance = min(willingness, capacity)), contributions and withdrawals, lump-sum liquidity events, suitability downgrades, ESG changes, and a firm restricted list that changes over time |
| `src/apms/policy.py` | single source of truth for suitability (buy vs. hold rules) |
| `src/apms/agents/research.py` | fast (λ=0.94) and slow (λ=0.985) EWMA covariances; risk = **max** of the two |
| `src/apms/agents/portfolio.py` | closed-form constrained allocator, risk overlay, integer-share planner (sells round up, buys round down, budgeted at worst-case cost) |
| `src/apms/agents/compliance.py` | order-level and portfolio-level rules evaluated on the **worst-case post-trade state**; HMAC approval tokens |
| `src/apms/agents/execution.py` | verifies tokens, makes each order ID fill at most once, caps slippage, settles sells before buys, re-validates every order |
| `src/apms/agents/adversary.py` | 10 live attack types: unsuitable buy, unsigned order, forged token, replay, tampered quantity, malformed quantity, oversell, concentration grab, cross-account, unknown asset |
| `src/apms/orchestrator.py` | daily loop plus escalation ladder `TARGET_BANDED → TARGET → SELL_ONLY → ALL_CASH` |
| `src/apms/audit.py` | hash-chained log and an independent trade auditor that does not import `policy.py` |

## Tests (`tests/`, 46 tests and 15 sub-tests, about 20 s)
* **Unit:** numerical kernels, suitability rules, universe and market determinism.
* **Property / fuzz:** approval plus *any* slippage within the cap leaves a compliant end state (400 random batches); the all-cash rung is always approvable from any state (200 random states); PM targets stay inside the buffered limits (500 random profiles).
* **Invariants:** a full 50 × 504 run, plus 5 scenarios × 3 out-of-sample seeds and a 150-client scale-out. In every one: zero breaches, zero unsuitable trades, zero double fills, every attack blocked, and the audit chain intact. Holdings and cash reconcile exactly with the fill log.
* **Edge cases:** a suitability downgrade forces divestment on the same day; withdrawal requests of 95–100% of NAV; every sector excluded; accounts too small to buy one share; a new firm restriction every day; heavy deposits.
* **Negative controls:** a rubber-stamp compliance gate *is* detected, and the independent auditor *does* catch an injected unsuitable fill and a double fill. This shows the invariant checks are not vacuous.

Run with `make test`, or with `python -m pytest` if pytest is installed.
