#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Entry for make.fun competition
u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.

Reads one JSON line per case from MAKEFUN_INPUT_DIR (default /input),
files ending in .in, and writes {"label": ..., "onset_time": ...} to the
same stem with .out in MAKEFUN_OUTPUT_DIR (default /output).

Each case is {"timestamps": [...], "values": [...]}: irregularly sampled
vibration amplitudes over elapsed days.  The label is one of
sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data; onset_time is a finite number inside the input time
range for a change and null otherwise.

Method (all levels in log space unless noted):
  1. Floor detection: inactive low readings form a group separated from
     the rest by a multiplicative gap in the sorted values, with its
     median far below the rest.  A time-structure guard keeps a genuine
     pre-change baseline (low readings all before the high ones, high
     regime long) from being mistaken for a floor.
  2. Rules A and B: fewer than 15 active readings, or an active span
     under 14 days, is insufficient_data.
  3. Glitch removal: a reading far (in log space) from the medians of
     its neighbours on both sides is ignored; a reading that agrees
     with one side is a level transition, not a glitch.
  4. Binned level profile: equal-count bins of five clean readings,
     level = 70th percentile of log values per bin.  Baseline = 20th
     percentile of the first 40% of bins.
  5. Spike: the peak bin's highest clean reading must tower over the
     pre-peak baseline and over the level the series settles at
     afterwards, the series must recover toward the baseline, and the
     elevation must span at least 3 readings over 2 days.  Onset is
     found by walking left from the peak to the last baseline reading.
  6. Two-mean scan: the best split of the clean readings by
     F-statistic, requiring a real contrast.  Step vs rise is decided
     by whether the level keeps climbing at the end (last-window ratio)
     with the transition duration as a tie-breaker.  A rise onset is
     refined by walking back from the split while the centred
     3-reading median stays above 1.25x the early baseline; a step
     onset is the start of its transition.
  7. Rule C: a clear departure confined to the last 2-5 readings,
     under 7 days from the midpoint of the gap, is insufficient_data,
     unless it is a return to an earlier high regime or a decaying
     restart transient.  Rule C runs after the spike/scan
     classification, so a real change found earlier wins.
  8. Confirmation: a change needs at least 6 active readings strictly
     before the onset spanning 10 days and at least 7 at/after it
     spanning 14 days, otherwise insufficient_data.

Pure Python 3 standard library, deterministic, no network.
"""

import json
import math
import os
import sys

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)
CHANGES = ("sustained_rise", "step_stable", "spike_recovery")

# --- tunables -----------------------------------------------------------
FLOOR_GAP = 1.4        # smallest multiplicative gap that can mark a floor
FLOOR_RATIO = 2.0      # low-group median must be this far below the rest
FLOOR_MIN_LOW = 2      # smallest low group that can be a floor
FLOOR_GUARD_RATIO = 8.0  # a low-then-high split wider than this is a floor
FLOOR_GUARD_SPREAD = 4.0  # the later regime must be this compact to be real
GLITCH_LOG = math.log(2.5)   # log distance from both neighbours = glitch
BIN_SIZE = 5           # readings per profile bin
BASELINE_Q = 0.20      # baseline = this quantile of the first bins
BIN_Q = 0.70           # bin level = this quantile of log values
SPIKE_PRE = 1.8        # peak must tower this much over pre-peak baseline
SPIKE_POST = 1.5       # peak must tower this much over the settled level
SPIKE_RECOVER = 1.6    # settled level must be within this of the baseline
SPIKE_MIN_READINGS = 3
SPIKE_MIN_DAYS = 1.5
SPIKE_WALK = 1.15       # walk-back threshold above the pre-peak baseline
SCAN_MIN_CONTRAST = math.log(1.1)  # ranking bar (mean contrast)
SCAN_MEDIAN_CONTRAST = math.log(1.2)  # acceptance bar (median contrast)
SCAN_MIN_F = 20.0      # smallest F-statistic worth naming
SCAN_TOP = 5           # best splits re-checked with medians
SCAN_MIN_SIDE = 7      # readings each side of a candidate split
CLIMB_HIGH = 1.20      # end-window ratio that means "still climbing"
CLIMB_LOW = 1.05       # end-window ratio that means "plateau"
RISE_WALK = 1.25       # walk-back threshold above the early baseline
TRANSITION_LONG_DAYS = 14.0
CONFIRM_PRE_N = 6
CONFIRM_PRE_DAYS = 10.0
CONFIRM_POST_N = 7
CONFIRM_POST_DAYS = 14.0
RULE_C_MIN = 2
RULE_C_MAX = 5
RULE_C_DAYS = 7.0
RULE_C_RATIO = 1.5     # tail must be this far above the baseline
TAIL_RETURN_RATIO = 1.3  # tail level matching an earlier regime = return


# --- small helpers ------------------------------------------------------

def _median(xs):
    """Median of a non-empty sequence."""
    s = sorted(xs)
    n = len(s)
    mid = n // 2
    if n % 2:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def _quantile(xs, q):
    """Linear-interpolation quantile of a non-empty sequence."""
    s = sorted(xs)
    if len(s) == 1:
        return s[0]
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


# --- stage 1: floor detection -------------------------------------------

def find_floor(values):
    """Return the number of sorted values that belong to the floor.

    The floor is the low group below the lowest multiplicative gap
    that is wide enough and whose median sits far below the rest.
    Returns None when no gap qualifies.
    """
    n = len(values)
    if n < FLOOR_MIN_LOW + 1:
        return None
    sv = sorted(values)
    for i in range(FLOOR_MIN_LOW - 1, n - 1):
        lo_v, hi_v = sv[i], sv[i + 1]
        if lo_v <= 0 or hi_v <= lo_v * FLOOR_GAP:
            continue
        low = sv[: i + 1]
        high = sv[i + 1 :]
        if len(high) < 4:
            # A "floor" leaving only a couple of readings above it is
            # not a floor: it is the baseline with outliers above it.
            # (A mostly-inactive case still keeps a real active group.)
            continue
        if _median(high) < FLOOR_RATIO * _median(low):
            continue
        return i + 1
    return None


def floor_is_genuine_baseline(times, is_floor, values):
    """Time-structure guard: is the low group a real pre-change level?

    True only when every floor reading comes before every active
    reading, the active regime that follows is long (a step up), the
    later regime is a single compact level, and the jump is modest.
    A floor followed by several different levels (a transient, then a
    baseline) fails the compactness test and stays a floor.
    """
    floor_times = [t for t, f in zip(times, is_floor) if f]
    active_times = [t for t, f in zip(times, is_floor) if not f]
    if not floor_times or not active_times:
        return False
    if max(floor_times) >= min(active_times):
        return False
    span = active_times[-1] - active_times[0]
    if len(active_times) < 15 or span < 14.0:
        return False
    low_vals = [v for v, f in zip(values, is_floor) if f]
    high_vals = [v for v, f in zip(values, is_floor) if not f]
    if _median(high_vals) > FLOOR_GUARD_RATIO * _median(low_vals):
        return False
    if max(high_vals) > FLOOR_GUARD_SPREAD * min(high_vals):
        return False
    return True


# --- stage 3: glitch removal --------------------------------------------

def remove_glitches(times, logvals):
    """Return the indices kept after dropping isolated glitches.

    A reading is a glitch when its log value sits far from the median
    of its neighbours on BOTH sides (same direction).  Agreeing with
    either side means it belongs to a level or a transition.
    """
    n = len(logvals)
    keep = [True] * n
    for i in range(n):
        left = logvals[max(0, i - 3) : i]
        right = logvals[i + 1 : i + 4]
        if not left or not right:
            continue
        lm = _median(left)
        rm = _median(right)
        v = logvals[i]
        if v - lm > GLITCH_LOG and v - rm > GLITCH_LOG:
            keep[i] = False
        elif lm - v > GLITCH_LOG and rm - v > GLITCH_LOG:
            keep[i] = False
    return [i for i in range(n) if keep[i]]


# --- stage 4: binned level profile ----------------------------------------

def binned_profile(times, logvals):
    """Equal-count bins; returns (bin_times, bin_levels in log space)."""
    n = len(logvals)
    btimes = []
    blevels = []
    for start in range(0, n, BIN_SIZE):
        chunk_t = times[start : start + BIN_SIZE]
        chunk_v = logvals[start : start + BIN_SIZE]
        btimes.append(_median(chunk_t))
        blevels.append(_quantile(chunk_v, BIN_Q))
    return btimes, blevels


def profile_baseline(blevels):
    """20th percentile of the first 40% of bin levels."""
    if not blevels:
        return None
    k = max(1, int(math.ceil(0.4 * len(blevels))))
    return _quantile(blevels[:k], BASELINE_Q)


# --- stage 5: spike -------------------------------------------------------

def detect_spike(times, logvals, btimes, blevels, baseline_log):
    """Return (onset_time, peak_index) for a spike, else None."""
    if baseline_log is None or len(blevels) < 3:
        return None
    peak_bin = max(range(len(blevels)), key=lambda b: blevels[b])
    if peak_bin == 0:
        return None
    # Pre-peak baseline: 20th percentile of the bins before the peak.
    pre_bins = blevels[:peak_bin]
    pre_log = _quantile(pre_bins, BASELINE_Q) if len(pre_bins) >= 3 else baseline_log
    # Settled level: median of the last few clean readings.
    tail = logvals[-5:]
    post_log = _median(tail)
    # Highest clean reading in the peak bin (plus neighbours).
    lo_i = max(0, peak_bin * BIN_SIZE - BIN_SIZE)
    hi_i = min(len(logvals), (peak_bin + 1) * BIN_SIZE + BIN_SIZE)
    peak_val_log = max(logvals[lo_i:hi_i])
    if peak_val_log - pre_log < math.log(SPIKE_PRE):
        return None
    if peak_val_log - post_log < math.log(SPIKE_POST):
        return None
    if post_log - pre_log > math.log(SPIKE_RECOVER):
        return None
    # Walk left from the peak reading while readings stay elevated.
    peak_i = max(range(lo_i, hi_i), key=lambda i: logvals[i])
    thresh = pre_log + math.log(SPIKE_WALK)
    j = peak_i
    while j > 0 and logvals[j - 1] > thresh:
        j -= 1
    # Elevation must span at least 3 readings over 2 days.
    if peak_i - j + 1 < SPIKE_MIN_READINGS:
        return None
    if times[peak_i] - times[j] < SPIKE_MIN_DAYS:
        return None
    if j == 0:
        onset = times[0]
    else:
        onset = 0.5 * (times[j - 1] + times[j])
    return onset


# --- stage 6: two-mean scan ----------------------------------------------

def two_mean_scan(logvals):
    """Best split by F-statistic; returns (k, contrast_log, f) or None.

    k splits logvals[:k] / logvals[k:].  Prefix sums make the ranking
    O(n).  Splits are ranked by F among those with a real mean
    contrast; the best few are then re-checked with medians, which
    a restart transient cannot inflate the way it inflates a mean.
    """
    n = len(logvals)
    if n < 2 * SCAN_MIN_SIDE:
        return None
    pref = [0.0] * (n + 1)
    pref2 = [0.0] * (n + 1)
    for i, x in enumerate(logvals):
        pref[i + 1] = pref[i] + x
        pref2[i + 1] = pref2[i] + x * x
    total = pref[n]
    total2 = pref2[n]
    ranked = []
    for k in range(SCAN_MIN_SIDE, n - SCAN_MIN_SIDE + 1):
        n1, n2 = k, n - k
        s1, s2 = pref[k], total - pref[k]
        m1, m2 = s1 / n1, s2 / n2
        contrast = m2 - m1
        if contrast < SCAN_MIN_CONTRAST:
            continue
        # Between-group SS (1 df) over within-group SS (n-2 df).
        m = total / n
        ss_between = n1 * (m1 - m) ** 2 + n2 * (m2 - m) ** 2
        ss_within = (pref2[k] - n1 * m1 * m1) + (
            (total2 - pref2[k]) - n2 * m2 * m2
        )
        if ss_within <= 0:
            continue
        f = (ss_between / 1.0) / (ss_within / (n - 2))
        ranked.append((f, k, contrast))
    if not ranked:
        return None
    ranked.sort(reverse=True)
    for f, k, contrast in ranked[:SCAN_TOP]:
        if f < SCAN_MIN_F:
            continue
        med_contrast = _median(logvals[k:]) - _median(logvals[:k])
        if med_contrast < SCAN_MEDIAN_CONTRAST:
            continue
        return (k, med_contrast, f)
    return None


def _centred_median(logvals, i):
    """Median of log values at i-1, i, i+1 (clipped at the ends)."""
    lo = max(0, i - 1)
    hi = min(len(logvals), i + 2)
    return _median(logvals[lo:hi])


def transition_window(logvals, times, k, pre_log, post_log):
    """(t_start, t_end): when the smoothed level leaves the pre level
    and first reaches the post level.  Returns None if it never does."""
    n = len(logvals)
    band = math.log(1.2)
    t_start = None
    for i in range(k):
        if _centred_median(logvals, i) <= pre_log + band:
            t_start = times[i]
    if t_start is None:
        t_start = times[0]
    t_end = None
    for i in range(n):
        if times[i] < t_start:
            continue
        if _centred_median(logvals, i) >= post_log - band:
            t_end = times[i]
            break
    if t_end is None:
        return None
    return t_start, t_end


def end_climb_ratio(logvals, k):
    """Median of the last 20% of post-split readings over the median
    of the 20% before that: >1 means the level is still climbing."""
    post = logvals[k:]
    if len(post) < 10:
        return 1.0
    fifth = max(1, len(post) // 5)
    late = _median(post[-fifth:])
    prev = _median(post[-2 * fifth : -fifth])
    return math.exp(late - prev)


def classify_change(times, logvals, k, baseline_log):
    """Step vs rise for a scan split k; returns (label, onset)."""
    n = len(logvals)
    pre_n = max(1, k // 4)
    pre_log = _median(logvals[:pre_n])
    post_n = max(1, (n - k) // 4)
    post_log = _median(logvals[n - post_n :])
    window = transition_window(logvals, times, k, pre_log, post_log)
    if window is None:
        return "sustained_rise", times[k]
    t_start, t_end = window
    duration = t_end - t_start
    climb = end_climb_ratio(logvals, k)
    if climb >= CLIMB_HIGH:
        label = "sustained_rise"
    elif climb <= CLIMB_LOW:
        label = "step_stable"
    else:
        label = "sustained_rise" if duration >= TRANSITION_LONG_DAYS else "step_stable"
    if label == "step_stable":
        # Onset is when the transition begins: midpoint between the
        # last pre-transition reading and the first one after it.
        idx = 0
        for i in range(k):
            if times[i] <= t_start:
                idx = i
        if idx + 1 < n:
            onset = 0.5 * (times[idx] + times[idx + 1])
        else:
            onset = times[idx]
        return label, onset
    # Rise: walk back from the split while the centred 3-reading
    # median stays above 1.25x the early baseline.  The early baseline
    # is the lower of the binned baseline and the median of the first
    # quarter of pre-split readings: when a rise starts early, the
    # first 40% of bins already hold risen values and would inflate
    # the binned baseline, stopping the walk far too late.
    walk_base = min(baseline_log, pre_log)
    thresh = walk_base + math.log(RISE_WALK)
    j = k
    while j > 0 and _centred_median(logvals, j - 1) > thresh:
        j -= 1
    if j == 0:
        onset = times[0]
    else:
        onset = 0.5 * (times[j - 1] + times[j])
    return label, onset


# --- stage 7: rule C ------------------------------------------------------

def rule_c_triggered(times, logvals, active_times, baseline_log):
    """True when a clear departure is confined to the last 2-5 active
    readings, under 7 days from the midpoint of the gap."""
    if baseline_log is None or len(logvals) < 15:
        return False
    thresh = baseline_log + math.log(RULE_C_RATIO)
    tail_len = 0
    for i in range(len(logvals) - 1, -1, -1):
        if logvals[i] >= thresh:
            tail_len += 1
        else:
            break
    if tail_len < RULE_C_MIN or tail_len > RULE_C_MAX:
        return False
    tail = logvals[-tail_len:]
    # A decaying tail is a restart transient, not a departure.
    if tail[0] - tail[-1] > math.log(1.5):
        return False
    # A return to an earlier high regime is not a departure.
    tail_level = _median(tail)
    body = logvals[: len(logvals) - tail_len]
    for start in range(0, max(0, len(body) - 6)):
        window = body[start : start + 7]
        if len(window) >= 7 and abs(_median(window) - tail_level) < math.log(TAIL_RETURN_RATIO):
            return False
    t_first = active_times[len(active_times) - tail_len]
    t_pre = active_times[len(active_times) - tail_len - 1]
    t_last = active_times[-1]
    midpoint = 0.5 * (t_pre + t_first)
    return (t_last - midpoint) < RULE_C_DAYS


# --- stage 8: confirmation -------------------------------------------------

def confirmed(times, onset):
    """A change needs >=6 readings strictly before the onset spanning
    >=10 days and >=7 at/after it spanning >=14 days."""
    before = [t for t in times if t < onset]
    after = [t for t in times if t >= onset]
    if len(before) < CONFIRM_PRE_N or len(after) < CONFIRM_POST_N:
        return False
    if before[-1] - before[0] < CONFIRM_PRE_DAYS:
        return False
    if after[-1] - after[0] < CONFIRM_POST_DAYS:
        return False
    return True


# --- per-case classification ----------------------------------------------

def classify(timestamps, values):
    """Return (label, onset_time or None) for one case."""
    n = len(timestamps)
    if n == 0:
        return "insufficient_data", None
    # Stage 1: floor detection.
    cut = find_floor(values)
    is_floor = [False] * n
    if cut is not None:
        threshold = sorted(values)[cut - 1]
        is_floor = [v <= threshold for v in values]
        if floor_is_genuine_baseline(timestamps, is_floor, values):
            is_floor = [False] * n
    active_idx = [i for i in range(n) if not is_floor[i]]
    active_t = [timestamps[i] for i in active_idx]
    active_v = [values[i] for i in active_idx]
    # Stage 2: rules A and B.
    if len(active_idx) < 15:
        return "insufficient_data", None
    if active_t[-1] - active_t[0] < 14.0:
        return "insufficient_data", None
    # Stage 3: glitch removal (log space).
    active_log = [math.log(v) for v in active_v]
    keep = remove_glitches(active_t, active_log)
    clean_t = [active_t[i] for i in keep]
    clean_log = [active_log[i] for i in keep]
    if len(clean_t) < 15:
        return "insufficient_data", None
    # Stage 4: binned profile and baseline.
    btimes, blevels = binned_profile(clean_t, clean_log)
    baseline_log = profile_baseline(blevels)
    # Stage 5: spike.
    spike = detect_spike(clean_t, clean_log, btimes, blevels, baseline_log)
    if spike is not None:
        if confirmed(clean_t, spike):
            return "spike_recovery", spike
        return "insufficient_data", None
    # Stage 6: two-mean scan.
    scan = two_mean_scan(clean_log)
    if scan is not None:
        k, _contrast, _f = scan
        label, onset = classify_change(clean_t, clean_log, k, baseline_log)
        if confirmed(clean_t, onset):
            return label, onset
        return "insufficient_data", None
    # Stage 7: rule C, then no change.
    if rule_c_triggered(clean_t, clean_log, active_t, baseline_log):
        return "insufficient_data", None
    return "no_change", None


# --- entry point ------------------------------------------------------------

def process_case(case):
    timestamps = case["timestamps"]
    values = case["values"]
    label, onset = classify(timestamps, values)
    if onset is not None:
        onset = round(float(onset), 4)
    return {"label": label, "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(
        name for name in os.listdir(in_dir) if name.endswith(".in")
    )
    for name in names:
        stem = name[: -len(".in")]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            case = json.load(fh)
        answer = process_case(case)
        with open(
            os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8"
        ) as fh:
            fh.write(json.dumps(answer) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
