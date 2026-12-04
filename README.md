# Vibration Trend Classification and Onset Estimation

Entry for the make.fun bounty
`u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`
($20, winner-take-all). Pure Python 3 standard library, no dependencies,
deterministic, no network.

## Usage

```
python3 main.py
```

Reads one JSON line per case from `MAKEFUN_INPUT_DIR` (default `/input`,
files ending in `.in`) and writes `{"label": ..., "onset_time": ...}` to
the same stem with `.out` in `MAKEFUN_OUTPUT_DIR` (default `/output`).

Each input case is `{"timestamps": [...], "values": [...]}`. The output
label is one of `sustained_rise`, `step_stable`, `spike_recovery`,
`no_change`, `insufficient_data`; `onset_time` is a finite number inside
the input time range for a change, `null` otherwise.

## How it works

Pipeline, all in log space unless noted:

1. **Floor detection** — the inactive floor is a group of low values
   separated from the rest by a multiplicative gap in the sorted values,
   with its median far below the rest. Time structure keeps a genuine
   pre-change baseline and a baseline carrying one elevated block (a
   spike) from being mistaken for a floor.
2. **Rules A and B** — fewer than 15 active readings, or an active span
   under 14 days, is `insufficient_data`.
3. **Glitch removal** — a reading far from the median of its six nearest
   active neighbours in log space is ignored, unless its neighbours are
   similarly deviant on both sides.
4. **Binned level profile** — equal-count bins, level = 70th percentile
   of log values per bin. Baseline = 20th percentile of the first 40%
   of bins.
5. **Spike** — the highest clean reading near the peak bin must tower
   over the pre-peak baseline and over the level the series settles at
   afterwards; the onset is found by walking left from the peak, and the
   elevation must span at least 3 readings over 2 days.
6. **Two-mean scan** — a level change is a split with a large contrast
   and F-statistic. Step vs rise is decided by two signs: the transition
   duration from the clean readings (a step crosses in a few days or a
   couple of readings; a rise takes weeks) and whether the level kept
   climbing after the split (a step has reached its plateau). A rise's
   onset is refined by walking back from the split while the centred
   3-reading median stays above 1.25x the early baseline.
7. **Rule C** — a clear departure confined to the last 2–5 readings,
   under 7 days from the midpoint of the gap, is `insufficient_data`,
   unless it is a return to an earlier high regime.
8. **Confirmation** — a change needs at least 6 active readings strictly
   before the onset spanning 10 days and at least 7 at/after it spanning
   14 days, otherwise `insufficient_data`.

## Validation

- Kit practice set (house checker): **8/8 PASS**.
- Synthetic harness (500 random cases per seed, generated per the rules:
  all 5 labels, floor blocks, two operating levels, restart transients,
  glitches, AR(1) noise, daily/weekly cycles, 5 rise shapes, steps,
  spikes, and rules A/B/C): **357/500 (seed 0), 358/500 (seed 1),
  360/500 (seed 2)** — about 72% overall. Per label on seed 0:
  sustained_rise 39/94, step_stable 76/99, spike_recovery 64/98,
  no_change 90/109, insufficient_data 88/100. The remaining errors are
  mostly rise onsets landing a few days outside the ±4-day bracket and
  small spikes on sparse series.
- Timing: a 30,000-reading case runs in 0.12–0.22 s (cap 1.2 s).

## Lessons recorded in the code

- Never smooth the profile for the transition test: it smears a step
  over several bins.
- A forward scan for a rise onset is fooled by early cycle peaks; walk
  back from the split instead.
- The spike's recovery must be measured from the last readings, not the
  last quarter of the profile, which a late spike's decay inflates.
- Rule C must run after the spike/scan classification: a real rise's
  tail is elevated too.
