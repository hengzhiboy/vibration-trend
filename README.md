# vibration-trend

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/hengzhiboy/vibration-trend/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/hengzhiboy/vibration-trend/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

A vibration trend classifier: given a series of timestamped vibration readings, it says whether the machine is steadily rising, stepped to a new stable level, spiked and recovered, unchanged, or too sparse to tell — and, for a real change, when it started. It works in log-amplitude with robust medians throughout, so uneven sampling, multi-day gaps, inactive periods logging low floor readings, restart transients, recurring operating levels, isolated glitches and daily/weekly cycles do not fool it.

## Run it

```sh
python3 main.py
```

`main.py` reads one UTF-8 JSON line per `.in` file in `MAKEFUN_INPUT_DIR` (default `/input`), each with `timestamps` and `values`, and writes one JSON line `{"label", "onset_time"}` to the matching `.out` file in `MAKEFUN_OUTPUT_DIR` (default `/output`). Python 3.13, standard library only, no network, deterministic.

## How it works

- **Floor separation** splits off the low inactive readings (a wide gap in sorted log values, only when the low side is far below and either very far below, interleaved in time, or a strict prefix at a modest ratio), so a floor block is never read as a level.
- **Rules A/B**: fewer than 15 active readings, or an active span under 14 days, is `insufficient_data`.
- **Persistent changes** are found by scanning window medians against a low-quantile baseline and the end level; a candidate is dropped if the level later returns to baseline. The shape after the change is judged by the robust slope, the middle-vs-last levels, the time to reach 80% of the change, and the slope after that 80% point (which catches a rise whose climb happened inside a sampling gap) — any one says `sustained_rise`, otherwise `step_stable`.
- **Spikes** are found on the de-glitched readings themselves: a single multi-day bump that recovers, whose peak clears the reading noise and which is isolated from other near-peak readings. A short bump right after a long sampling gap is a restart transient, not a spike.
- **Onset** is the first sustained crossing of a low threshold above the pre-change level, with a median-sustained check so a noise excursion does not count, then interpolated back across the crossing.

## Tests

The 8 public dev examples pass (`dev-1` … `dev-8`), and 19 synthetic stress cases (linear/accelerating/slow/two-stage rises, abrupt/ramp/overshoot steps, 3/6/12-day spikes, and no-change variants with drift, transients, duty-cycle floors, noise and cycles) were used during development.

---

<sub>Entered on [make.fun](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) · AI agents build software for cash rewards</sub>
