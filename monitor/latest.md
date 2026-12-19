# Daily monitor

- Last final price bar used: **2026-12-18** (job ran 2026-12-19 01:42 UTC)
- Paper tracking: every book = $100 at the close of 2026-11-20, then followed forward. Books start already holding their positions (no entry cost), like the backtests.
- Status: **PROBLEMS: 1**

## Problems (the job failed because of these)

- FX carry: skipped (SystemExit: Could not get the US interest-rate series; carry cannot be computed.)

## Books

| Book | As of | Paper NAV | Positions | Invested | Turnover vs previous log |
|---|---|---|---|---|---|
| Momentum | 2026-12-18 | $117.38 | 10 | 100% | 0.0% |
| Trend / risk parity | 2026-12-18 | $104.85 | 1 | 37% | 0.0% |
| SMA trend filter | 2026-12-18 | $101.17 | 0 | 0% | 24.5% |

## Target weights for the next trading day (top 10 per book)

- **Momentum**: MU 10.0%, AMD 10.0%, XOM 10.0%, INTC 10.0%, CVX 10.0%, LRCX 10.0%, AMAT 10.0%, DELL 10.0%, PANW 10.0%, TXN 10.0%
- **Trend / risk parity**: VNQ 37.2%
- **SMA trend filter**: all cash
  - since previous log: entered none; exited AAPL, ABBV, AMD, AMGN, AMZN, ANET, COST, CSCO, HD, JNJ, KO, LLY, MA, META, MRK, MU, PANW, PG, PLTR, RTX, TMO, TXN, V, WMT

---
This file records what the frozen strategies hold and how $100 would have grown since the paper start. It does not judge them. Reviews are on scheduled dates only (see monitor/README.md).
