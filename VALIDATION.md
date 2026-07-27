# wliq — Edge Validation (2026-07-26)

## Question
Does the residual-liquidity-exhaustion **reversion** edge exist? The bot fades idiosyncratic
residual bursts (fade a burst = `−direction × forward_return`), expecting mean-reversion over
~120s.

## Data reality (why this is a diagnostic, not a full validation)
The edge is **1-second microstructure**. The only data that exists is **5 days of recorded MU
L1 quotes (2026-07-07…07-11)** — and the bot's own walk-forward on it **loses −25.6 bps/trade**.
It can't be cheaply extended: Polygon 1-second aggregates return **403 (not in plan)**, and the
downloader only pulls bars, not quotes. A real larger-sample validation needs a tick-data pull
(Alpaca trades/quotes → 1s bars → the real miner) — a substantial lift, not done here.

So this analyses the bot's **own 564 mined events** (the miner already measured forward returns
at every horizon), which separates **premise** (do bursts revert pre-cost?) from **execution**.

## What the raw signals actually do (fade expectancy, pre-cost)

| signal (fade) | n | @120s mean | @120s **median** | @120s **win%** | verdict |
|---|---|---|---|---|---|
| **residual_burst** (core edge) | 194 | **+116 bps** | **−37 bps** | **16%** | mean +, but see below |
| vwap_rejection | 342 | −52 bps | −73 bps | 6% | **negative-edge anti-signal** |
| volume_shock | 9 | −110 bps | −133 bps | 0% | noise (tiny n) |
| spread_shock | 19 | +264 bps | −78 bps | 32% | tiny-n, front-loaded |

## The verdict: **NOT validated — and the "positive mean" is a trap**

**1. Residual-burst reversion is mostly false at the traded horizon.** Fading a burst wins only
**16% of the time** at 120s and the **median outcome is −37 bps** — i.e. **~84% of bursts keep
running (momentum), not revert.** The positive *mean* (+116 bps) comes from a fat tail of rare
large reversions (top-3 winners = 29% of the net; the reversion mean explodes to +357/+469 bps
only at 300–600s). That tail is **untradeable under the bot's risk model**: 6 bps slippage cap,
structural stops, and cooldowns cut the 84% of losers — but also stop you out long before the
rare 300–600s reversion arrives. This is exactly why the FSM-filtered walk-forward realises
**−25.6 bps/trade** despite a "positive" raw mean.

**2. The plurality signal is an anti-edge.** `vwap_rejection` is 342 of 564 events and fading it
**loses at every horizon** (−52 bps @120s, 6% win, t=−3.7). It should be **removed**, not traded.

**3. Sample far too small to validate anyway.** 5 days, one symbol (MU), one week. The large
300–600s means are dominated by a handful of extreme July-2026 MU moves; t-stats are tail-
inflated. Nothing here — positive or negative — is robust at n=5 days.

## Recommendation
- **Do not deploy.** On the only data it loses, and the reversion premise is fat-tail-fragile at
  the horizon the bot actually trades (stops are incompatible with where the edge's mean lives).
- **Drop `vwap_rejection`** from the signal set — it is a negative-edge fade.
- The only fragments worth a second look: residual reversion at **longer horizons without tight
  stops** (contradicts the intraday risk model — speculative), and `spread_shock` at very short
  horizons (n=19, needs far more data).
- **To actually validate** requires recording/pulling many more tick-level days across regimes
  and symbols. Given the premise looks stop-incompatible on the 5 days we have, that investment
  should follow a strategy redesign, not precede it.

The engineering is excellent and the code is now hardened + green (108 tests). But per the
accuracy rule: **the edge is unproven and, on all available evidence, negative at the traded
horizon.** Reproduce: analysis over `backtest_out/mined_events.parquet`.
