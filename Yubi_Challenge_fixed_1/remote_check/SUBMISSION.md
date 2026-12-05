**Submission Header:** Problem 10 — Autonomous Portfolio Management System
**Candidate Name:** Mohmmad Ali Shaikh
**Institution & Roll Identifier:** VIT Bhopal | 23BCE11776
**GitHub Repository Link:** https://github.com/mohd-ali11/Yubi_Challenge
**Target Commit Hash:** 1d709e1933d2f01f6c040cb95d5fb9a259202e08

## 1. Problem Definition
Manage 50 client accounts autonomously for 504 trading days. Each client has its own risk tolerance, horizon, liquidity need, ESG and restricted lists, cash flows and life events. The system must produce zero compliance breaches and zero unsuitable trades under stress, on unseen data, and against hostile agents.

## 2. Solution Approach
1. **Onboarding:** risk tolerance = min(willingness, capacity). All client limits are derived from it, never hand-set.
2. **Each day:** research updates the risk model, the PM builds a target, compliance approves or rejects the whole batch, and execution fills only HMAC-signed orders.
3. **Life events** (downgrade, ESG change, withdrawal) trigger same-day divestment.
4. **Escalation ladder:** banded target → target → sell-only → all-cash. All-cash is always compliant (property-tested), so a compliant action always exists.

**Trade-offs:** a closed-form allocator instead of a QP solver (deterministic, explainable, 0.15 ms); whole-batch rejection; a conservative max-of-two risk model, which gives slightly lower return.

## 3. User Interface
`reports/dashboard.html`: KPI tiles, AUM curve, per-client table; plus `summary.md`, `run_report.json` and a hash-chained `audit_log.jsonl`.

## 4. System Architecture & Technical Approach
- **Market:** a 4-factor model with a calm/stress Markov regime, streamed one day at a time (no look-ahead). Risk ratings are derived from volatility.
- **Allocation:** glide-path buckets plus a momentum tilt. Within buckets, inverse-volatility weights are water-filled under 0.95·cap. The repair and volatility-overlay steps only *reduce* risky weight, so the caps are preserved.
- **Risk:** σ = max over the fast (λ=0.94) and slow (λ=0.985) EWMA covariances.
- **Soundness:** batches are priced at worst case (±50 bp slippage plus commission), and execution caps slippage at 50 bp. So realised NAV ≥ worst-case NAV, and every realised weight, exposure and volatility is ≤ its approved value.
- **Implementation:** standard library only (no dependency drift), set-based idempotency, SHA-256 audit chain.

## 5. Invariants, Concurrency & Edge Conditions
Checked at end of day for every client:
- no shorts, cash ≥ 0
- position ≤ cap ≤ 20%
- equity exposure ≤ cap (leveraged products count 2×)
- illiquid ≤ 10%
- cash ≥ liquidity need
- ex-ante volatility ≤ cap
- no unsuitable holdings

Also enforced:
- every buy passes risk, complexity, liquidity, ESG and no-buy checks
- each order ID fills at most once
- forged or replayed tokens are rejected

**Tested:** slippage-soundness fuzz (400 batches); target fuzz (500 profiles); same-day divestment; withdrawals of 95–100% of NAV; every sector excluded; sub-share accounts; daily restricted-list churn; 10 attack types; ledger parity; determinism; negative controls (a rubber-stamp gate and injected bad fills are detected).

## 6. Empirical Benchmarks
**Setup:** Python 3.13, 1 vCPU; 50 clients, 20 assets, 504 days; risk-free rate 3%, commission 1 bp, slippage ≤ 50 bp. 20 seeds per scenario.

| scenario | pass | Sharpe (95% CI) | benchmark Sharpe | max DD | vol ≤ cap |
|---|---|---|---|---|---|
| base | 20/20 | 0.15±0.23 | 0.21 | 4.8% | 100% |
| crash | 20/20 | −0.08±0.21 | 0.00 | 6.3% | 99.7% |
| vol_spike | 20/20 | −0.11±0.24 | −0.05 | 6.6% | 100% |
| rate_shock | 20/20 | −0.35±0.18 | −0.26 | 8.2% | 91.7% |
| combined | 20/20 | −0.50±0.25 | −0.40 | 10.6% | 94.2% |

- **Invariants:** 0 breaches and 0 unsuitable trades across 253,743 fills; 17,365 of 17,365 attacks blocked.
- **Latency and throughput:** p99 0.32 ms per client-day; rebalance p99 0.65 ms; about 19k client-days/s, linear up to 500 clients.
- **Ablations:** the no-trade band cut turnover from 74.8% to 66.8%. The dual risk model raised volatility adherence under combined stress from 87.6% to 90.1%.
- **Cost of safety:** the Sharpe gap to the frictionless benchmark reflects costs and buffers.

## 7. Trade-Off Analysis & Scalability Limits
- **Ex-ante vs. realised risk:** volatility overshoots appear only under jump shocks.
- **10× clients:** runtime stays linear, but the in-memory audit log grows. **Fix:** shard clients across processes (independent within a day) and stream the log to append-only storage.
- **10× assets:** quadratic-form cost grows 100×. **Fix:** a factor model w'BFB'w + D, vectorised.
- **Keys:** in production, the HMAC key moves to a KMS/HSM.

## 8. AI Assistance Audit Log
Tool: Anthropic Claude (Opus 5.5) for design and code; every output was test-verified.
1. **Adversary bug.** `CROSS_ACCOUNT` could target the victim itself, so a legitimate order was approved and reported as an unblocked attack (161/162). **Fix:** sample from the other clients.
2. **No defence in depth.** Execution trusted upstream validation, and the negative-control test crashed with `KeyError: 'FAKE-99'`. **Fix:** execution now re-validates the asset and quantity.
3. **Vacuous property test.** The first fuzz approved only 5 of 400 batches. An `approved > 30` guard exposed this, and the generator was fixed.
