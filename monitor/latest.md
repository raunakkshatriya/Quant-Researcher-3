# Daily monitor

- Last final price bar used: **2026-12-31** (job ran 2027-01-01 03:16 UTC)
- Paper tracking: every book = $100 at the close of 2026-11-20, then followed forward. Books start already holding their positions (no entry cost), like the backtests.
- Status: **OK**

## Books

| Book | As of | Paper NAV | Positions | Invested | Turnover vs previous log |
|---|---|---|---|---|---|
| Momentum | 2026-12-31 | $113.23 | 10 | 100% | 20.0% |
| Trend / risk parity | 2026-12-31 | $104.98 | 1 | 32% | 34.7% |
| SMA trend filter | 2026-12-31 | $102.28 | 29 | 59% | 1.0% |
| FX carry | 2026-12-31 | $100.69 | 6 | 0% | 0.0% |

## Target weights for the next trading day (top 10 per book)

- **Momentum**: MU 10.0%, AMD 10.0%, XOM 10.0%, INTC 10.0%, CVX 10.0%, DELL 10.0%, PANW 10.0%, ANET 10.0%, AMGN 10.0%, TXN 10.0%
  - since previous log: entered AMGN, ANET; exited AMAT, LRCX
- **Trend / risk parity**: DBC 32.2%
  - since previous log: entered DBC; exited VNQ
- **SMA trend filter**: AAPL 2.0%, MSFT 2.0%, AMZN 2.0%, AVGO 2.0%, META 2.0%, TSLA 2.0%, LLY 2.0%, WMT 2.0%, AMD 2.0%, V 2.0%
  - since previous log: entered none; exited HD
- **FX carry**: GBP 16.7%, JPY -16.7%, CHF -16.7%, AUD 16.7%, NOK 16.7%, SEK -16.7%

---
This file records what the frozen strategies hold and how $100 would have grown since the paper start. It does not judge them. Reviews are on scheduled dates only (see monitor/README.md).
