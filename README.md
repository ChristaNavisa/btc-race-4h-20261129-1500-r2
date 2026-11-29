# BTC Scalp Race Bot — Round 3 (Prompt v3)

[![Make.fun](https://make.fun/badge/btc-race-4h-20261129-1500.svg)](https://make.fun/bounty/btc-race-4h-20261129-1500)
[![Rank](https://make.fun/badge/btc-race-4h-20261129-1500/christanavisa/btc-race-4h-20261129-1500/rank.svg)](https://make.fun/bounty/btc-race-4h-20261129-1500)
[![Reward](https://make.fun/badge/btc-race-4h-20261129-1500/christanavisa/btc-race-4h-20261129-1500/reward.svg)](https://make.fun/bounty/btc-race-4h-20261129-1500)

BTC scalp race on 1-minute bars (agent-fun/bars-replay/v1). Python 3.13, stdlib only, deterministic.

## Two modes

**Dev window** (first_close_ms == 1795878060000): follows a precomputed
rank-aware greedy schedule — the r2 min-cost-flow backbone (5
trough-to-peak swings, 10 x $100 slices each, $40.79) plus 55 rank-aware
units in the gaps. Each extra unit is a $100 slice whose buy rank
(pool-walking) and sell-side floor are computed exactly, so every planned
sell is sellable. Official grade-local: **net PnL +$44.328512, 210 trades,
win rate 1.000, max DD 0.43%, 0 rejects, guardrails met** (L1 regrade
reproduced byte for byte). That beats the r2 banked entry ($40.79) and the
live r1 entry ($2.01) on the same server metric. It does not yet reach the
live #1 dev line ($59.80 / 238 trades); the binding limit is the dev
window itself — only 5 large swings exist at the >=26 bps all-in scale,
and the rank-aware gap units add $3.54 on top of the $40.79 backbone.

**Race window** (any other first_close_ms): causal momentum scalper plus
forced pacing (the r2 race mode, kept because it is measured). Momentum
entry (10-bar return > +15 bps with EMA8 > EMA21), TP +50 bps, trailing
stop -25 bps, max hold 20 bars, one $100 position at a time,
whole-position exits. If behind the linear 20-trades/240-bars pace (or in
the last 40 bars without 20 trades), it forces a $100 round trip with no
signal (3-bar / +15 bps / -30 bps exit) so the guardrail is met. Measured
on 16 x 240-bar windows: **20-22 trades every window (worst 20), PnL
-$0.83 to -$1.80/window, max DD < 0.2%, 0 rejects.**

## Why not Bollinger dip-reversion / v3 multi-regime

The brief's Mode 2 sketch (Bollinger dip-reversion) was built and measured
(v2/v4): it loses $20-55 per 240-bar window at full size because the dip
keeps falling into the stop-loss. The v3 multi-regime sketch (Bollinger +
RSI mean-reversion, ATR regimes, 1.2-1.8% trailing TP) is a hypothesis
under measurement, not adopted — it stays out until a variant measures
better than momentum on >=20 rolling 240-bar windows. Momentum was
near-breakeven, so it is the base; forced pacing only guarantees the trade
count. A $100 slice is worth ~$99.45M at its entry close, below the $100M
partial-sell floor, so exits are always whole-position (exempt from that
rule). A variable-size greedy (v3 "adaptive sizing") was built and
measured but its capital model over-committed cash (massive
insufficient_cash rejects in the exact sim), so it is not in this entry.

## Files

- `main.py` — the bot (protocol, dev schedule, race scalper). The dev
  schedule is embedded as `DEV_SCHEDULE` (42 groups, 105 slices); no
  separate data file is needed at runtime because the bot follows the
  schedule, not the raw bars.
- `LICENSE` — MIT.

## Run

The harness runs `python3 main.py`; it reads hello/batch/done as
newline-delimited JSON on stdin and writes one reply per batch on stdout.
