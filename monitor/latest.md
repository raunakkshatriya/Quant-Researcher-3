# Daily monitor

- Last final price bar used: **2026-11-30** (job ran 2026-12-01 11:14 UTC)
- Paper tracking: every book = $100 at the close of 2026-11-20, then followed forward. Books start already holding their positions (no entry cost), like the backtests.
- Status: **OK**

## Books

| Book | As of | Paper NAV | Positions | Invested | Turnover vs previous log |
|---|---|---|---|---|---|
| Momentum | 2026-11-30 | $111.40 | 10 | 100% | 20.0% |
| Trend / risk parity | 2026-11-30 | $103.63 | 1 | 37% | 62.1% |
| SMA trend filter | 2026-11-30 | $102.16 | 27 | 55% | 1.0% |
| FX carry | 2026-11-30 | $100.01 | 6 | 0% | 0.0% |

## Target weights for the next trading day (top 10 per book)

- **Momentum**: MU 10.0%, AMD 10.0%, XOM 10.0%, INTC 10.0%, CVX 10.0%, LRCX 10.0%, AMAT 10.0%, DELL 10.0%, PANW 10.0%, TXN 10.0%
  - since previous log: entered CVX, XOM; exited GEV, MRK
- **Trend / risk parity**: VNQ 37.2%
  - since previous log: entered VNQ; exited DBC, EFA, SPY
- **SMA trend filter**: AAPL 2.0%, MSFT 2.0%, AMZN 2.0%, META 2.0%, TSLA 2.0%, LLY 2.0%, WMT 2.0%, V 2.0%, JNJ 2.0%, XOM 2.0%
  - since previous log: entered none; exited WFC
- **FX carry**: GBP 16.7%, JPY -16.7%, CHF -16.7%, AUD 16.7%, NOK 16.7%, SEK -16.7%

## Data notes (not failures)

- NVDA: +31% move on 2026-11-23 (check for a split or data error)

---
This file records what the frozen strategies hold and how $100 would have grown since the paper start. It does not judge them. Reviews are on scheduled dates only (see monitor/README.md).
