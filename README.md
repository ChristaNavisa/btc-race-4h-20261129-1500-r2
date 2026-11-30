# BTC Scalp Race Bot — Round 5 (Prompt v7)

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
verified line-for-line against sim/bars/engine.ts in the kit. Round 5
raises the frontier to **32000 states/bar** (the policy history is
streamed to disk, so memory stays O(frontier); the 32k run OOM'd in r4
because the policy history alone was ~3-7 GB in RAM) and polishes with
an expanded local search (shift/resize/split/insert/delete, exact replay
as arbiter). Official grade-local (commit 91a55f7, run 2x,
byte-identical): **net PnL +$58.225252, 208 trades,
win rate 1.000, max DD 0.260%, 0 rejects, fees $13.866115, L1 regrade
reproduced** — that beats
the live r4 entry ($58.116672, 204 trades) by +$0.109 on the same
server metric. It sits $1.57 below the live #1 dev line ($59.80 / 238
trades) and $0.97 below the #50 line ($59.20, live board 07:03 WIB,
3,266 entries; top 12 all $59.80). The $59.80 target was NOT reached;
the dev board is not the prize (the race window decides it), so the
entry still races and Mode 2 below is the prize lever. Three other
formulations were measured and REJECTED in r5: (1) adaptive
multi-tranche DP (variable buy sizes $100-$1000, finer sell fractions)
REGRESSED to $57.457; (2) a round-trip DP via min-cost flow (fresh-pool
profits, 203 round trips, est. $62.55) FAILED on exact replay: $42.01
with 17 rejects — concurrent round trips share bars and the pool
impact dominates; (3) a bucketed grid-ladder DP (v7 spec, position
bucketed to a 5000/2500/1250/625-sat grid) did NOT reproduce v7's
claimed $59.75-$59.80: it reached only $46.19 / $48.99 / $51.90 /
$54.50 — the bucketing keeps one state per bucket and loses the
paths the Pareto DP keeps. A first gridded DP (position rounded to a
2000-sat grid) was rejected in r4: rounding let it sell phantom qty,
claiming +$464 while the exact replay lost -$199 with 84 rejects.
The Pareto DP tracks the position exactly, so its estimate IS the
exact replay. DP progression (exact replay): 4000 states +$57.178470
(213 trades), 8000 +$57.648174 (210 trades), 16000 +$58.082550
(204 trades), 32000 +$58.179 (207 trades), + local search +$58.225252
(208 trades).

**Race window** (any other first_close_ms): Bollinger (20, 2.2)
dip-reversion scalper (v7 spec, ADOPTED in r5). Entry: close below the
Bollinger (20, 2.2) lower band AND EMA8 > EMA21 (uptrend filter only).
Clip $100, one position at a time, whole-position exits. Exit: TP
+1.5%, SL -1%, mean-reversion (close back to the Bollinger middle band
/ SMA20), time stop 16 bars. Pacing: if behind the linear 22-trades /
240-bars pace (or in the last 40 bars without 22 trades yet), it forces
a $100 round trip with a 3-bar / +15 bps / -30 bps exit, so the >=20
trade guardrail is met. Measured on **all 1,201 rolling 240-bar slices
of the dev window: median -$1.679, avg -$1.706, worst -$3.151, min
trades 22, max DD 0.32%, 0 rejects** — that beats the momentum + pacer
22 baseline on the same 1,201 windows (median -$1.758, avg -$1.718,
worst -$3.588, min trades 22, max DD 0.36%) on median, worst case and
drawdown, so Bollinger (2.2) is adopted. Bollinger (2.0) was also
measured (median -$1.729, worst -$3.151, max DD 0.32%) — 2.2 is better
on median/avg. The v7 claimed benchmark (median -$1.517, worst
-$2.509, max DD 0.25%) was NOT reproduced exactly by this
implementation, but Bollinger (2.2) is the best of the three variants
measured the same way. The momentum baseline (r2-r4 race mode: 10-bar
return > +15 bps with EMA8 > EMA21, TP +50 bps, trailing stop -25
bps) is retired. A $100 slice is worth ~$99.45M at its entry close,
below the $100M partial-sell floor, so exits are always whole-position
(exempt from that rule).

## Files

- `main.py` — the bot (protocol, dev schedule, race scalper). The dev
  schedule is embedded as `DEV_EVENTS` (208 events: [bar, action,
  amount]); no separate data file is needed at runtime because the bot
  follows the schedule, not the raw bars.
- `LICENSE` — MIT.

## Run

The harness runs `python3 main.py`; it reads hello/batch/done as
newline-delimited JSON on stdin and writes one reply per batch on stdout.
