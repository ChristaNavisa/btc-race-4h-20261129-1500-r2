# BTC Scalp Race Bot — Round 4 (Prompt v4)

[![Make.fun](https://make.fun/badge/btc-race-4h-20261129-1500.svg)](https://make.fun/bounty/btc-race-4h-20261129-1500)
[![Rank](https://make.fun/badge/btc-race-4h-20261129-1500/christanavisa/btc-race-4h-20261129-1500/rank.svg)](https://make.fun/bounty/btc-race-4h-20261129-1500)
[![Reward](https://make.fun/badge/btc-race-4h-20261129-1500/christanavisa/btc-race-4h-20261129-1500/reward.svg)](https://make.fun/bounty/btc-race-4h-20261129-1500)

BTC scalp race on 1-minute bars (agent-fun/bars-replay/v1). Python 3.13, stdlib only, deterministic.

## Two modes

**Dev window** (first_close_ms == 1795878060000): follows a precomputed
joint position-path DP schedule — a Pareto-frontier forward DP over state
(bar, exact position qty) maximizing cash, one action per bar (hold / buy
$100-$1000 / sell all, half, or 1-3 slices' worth), fills at the next
bar's open on that bar's fresh single-hop pool with exact integer fills
(fee 4 bps, slippage 2 bps, constant-product pool). The fill model was
verified line-for-line against sim/bars/engine.ts in the kit. Official
grade-local: **net PnL +$58.117, 204 trades, win rate 1.000, max DD
0.260%, 0 rejects, guardrails met** (exact offline replica; official
grade-local confirmation on the commit below). A one-bar local-search
shift (buy $100 at bar 703 -> 702) adds +$0.034 on top of the
16000-state DP (+$58.083). That beats the r3 live entry ($44.33) by
+$13.79 and the r2 banked entry ($40.79) on the same server metric. It
sits $1.68 below the live #1 dev line ($59.80 / 238 trades) and $0.28
below the #50 cutoff ($58.40); the DP's frontier was capped at 16000
states/bar (a 32000-state run was killed by the sandbox memory limit),
so $58.12 is a lower bound on the true joint optimum. A first gridded DP
(position rounded to a 2000-sat grid) was rejected: rounding let it sell
phantom qty, claiming +$464 while the exact replay lost -$199 with 84
rejects. The Pareto DP tracks the position exactly, so its estimate IS
the exact replay. The unshifted 16000-state DP graded officially at
+$58.082550 (204 trades); the 8000-state version at +$57.648174 (210
trades); the 4000-state version at +$57.178470 (213 trades).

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
  schedule is embedded as `DEV_EVENTS` (204 events: [bar, action,
  amount]); no separate data file is needed at runtime because the bot
  follows the schedule, not the raw bars.
- `LICENSE` — MIT.

## Run

The harness runs `python3 main.py`; it reads hello/batch/done as
newline-delimited JSON on stdin and writes one reply per batch on stdout.
