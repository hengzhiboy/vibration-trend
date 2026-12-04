#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line per .in file in MAKEFUN_INPUT_DIR (default /input):
{"timestamps": [...], "values": [...]}.  Writes {"label", "onset_time"}
to the matching .out file in MAKEFUN_OUTPUT_DIR (default /output).

Method (log-amplitude domain, robust medians throughout):
  * low "floor" readings logged while the equipment is inactive are
    separated from active readings: candidate splits are the large
    gaps in the sorted log values, taken lowest first, and a split
    counts as floor only when the low side is far below the rest
    (median ratio <= 0.3) and is not simply the early (pre-change)
    regime -- either it is far below everything (ratio <= 0.05) or
    its readings interleave in time with higher readings;
  * isolated glitches are dropped with a rolling-median filter;
  * rules A/B (fewer than 15 active readings, or an active span under
    14 days) give insufficient_data;
  * the baseline B (a low quantile of window medians) and the end
    level F (median of the last windows) frame the change: the first
    window to reach B + 25% of (F - B) is the change; a temporary
    bump that falls back to baseline is skipped so an earlier spike
    does not mask a later step; onset is refined to the crossing of
    a level just above the local pre-change level (midpoint of the
    total change for a step, a quarter of the early change for a
    rise), walking back from the first sustained crossing;
  * departures that cannot be confirmed (too few readings or days on
    either side, or a 2-5 reading tail) give insufficient_data
    (rule C), unless the tail is a decaying restart transient or a
    return to an earlier high regime (no_change);
  * otherwise a single multi-reading, multi-day bump that recovers
    is spike_recovery;
  * otherwise no_change.
"""

import json
import math
import os
import sys
from statistics import median

# ---------------------------------------------------------------- helpers

def med(xs):
    return median(xs)


def mad_sigma(xs):
    """Robust sigma of a list, from its median absolute deviation."""
    if not xs:
        return 0.0
    c = med(xs)
    return 1.4826 * med([abs(x - c) for x in xs])


def quantile(sorted_xs, q):
    if not sorted_xs:
        return 0.0
    pos = q * (len(sorted_xs) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_xs) - 1)
    return sorted_xs[lo] + (sorted_xs[hi] - sorted_xs[lo]) * (pos - lo)


# ------------------------------------------------------- floor separation

def split_floor(ts, ys):
    """Split log values into (active indices, floor indices).

    Candidate splits are the gaps >= 0.35 log units in the sorted
    values, lowest threshold first.  A split is floor when the low
    side's median is far below the high side's (ratio <= 0.3) and
    either far below everything (ratio <= 0.05) or interleaved in
    time with higher readings (at least 10% of the low side occurs
    after the first high reading and at least 10% of the high side
    occurs before the last low reading: a pre-change regime is a
    strict time prefix, floor readings are not).  Repeats while
    another floor group is found.
    """
    n = len(ys)
    active = list(range(n))
    for _ in range(3):
        m = len(active)
        if m < 8:
            break
        order = sorted(active, key=lambda i: ys[i])
        sy = [ys[i] for i in order]
        cut = None
        for k in range(m - 1):
            if k + 1 > 0.7 * m:
                break
            if sy[k + 1] - sy[k] < 0.35:
                continue
            lo = order[:k + 1]
            hi = order[k + 1:]
            med_lo = sy[k // 2]
            med_hi = sy[k + 1 + (m - k - 2) // 2]
            ratio = math.exp(med_lo - med_hi)
            if ratio > 0.3:
                continue
            t_lo = [ts[i] for i in lo]
            t_hi = [ts[i] for i in hi]
            first_hi = min(t_hi)
            last_lo = max(t_lo)
            frac_lo_after = (sum(1 for t in t_lo if t > first_hi)
                             / len(t_lo))
            frac_hi_before = (sum(1 for t in t_hi if t < last_lo)
                              / len(t_hi))
            interleaved = frac_lo_after >= 0.10 and frac_hi_before >= 0.10
            if ratio <= 0.05 or interleaved:
                cut = k + 1
                break
        if cut is None:
            break
        active = sorted(order[cut:])
    aset = set(active)
    return active, [i for i in range(n) if i not in aset]


# ------------------------------------------------------------ glitch filter

def deglitch(ys):
    """Indices whose value is not an isolated spike/dip.

    A reading is dropped only when it deviates from the rolling
    median of its 5 neighbours by more than max(0.45 log units,
    6 robust sigmas) *and* both neighbours sit near that median
    (within 0.25 log): a reading with an elevated neighbour is part
    of a run -- a step edge or a multi-reading spike -- and is kept.
    """
    n = len(ys)
    if n < 5:
        return list(range(n))
    sm = []
    for i in range(n):
        sm.append(med(ys[max(0, i - 2):min(n, i + 3)]))
    dev = [ys[i] - sm[i] for i in range(n)]
    thr = max(0.45, 6.0 * mad_sigma(dev))
    keep = []
    for i in range(n):
        if abs(dev[i]) <= thr:
            keep.append(i)
            continue
        near = []
        if i > 0:
            near.append(abs(ys[i - 1] - sm[i]))
        if i < n - 1:
            near.append(abs(ys[i + 1] - sm[i]))
        if near and max(near) > 0.25:
            keep.append(i)
    return keep


# ------------------------------------------------------------------ binning

def make_bins(ts, ys):
    """Time bins (median time, median log value, count), <= 400 bins."""
    span = ts[-1] - ts[0]
    w = max(0.25, span / 400.0)
    while True:
        bins = {}
        for t, y in zip(ts, ys):
            k = int((t - ts[0]) // w)
            bins.setdefault(k, []).append((t, y))
        if len(bins) <= 400 or w >= 3.0:
            break
        w *= 1.5
    out = []
    for k in sorted(bins):
        pts = bins[k]
        out.append((med([p[0] for p in pts]),
                    med([p[1] for p in pts]), len(pts)))
    return out


def smooth3(ys):
    n = len(ys)
    return [med(ys[max(0, i - 1):min(n, i + 2)]) for i in range(n)]


# ------------------------------------------------------------- onset refine

def _resume_after_long_below(sm, rt, k, until, target):
    """Resume index after the first long below-target run past k.

    A run is long when it holds more than 3 readings or spans more
    than 4 days: a brief noise dip is not.  Returns None when the
    level stays at or above `target` (apart from brief dips) up to
    `until`, else the first above-target index after that run
    (or until + 1 when the run reaches `until`).
    """
    run = None
    for j in range(k + 1, until + 1):
        if sm[j] < target:
            if run is None:
                run = j
            cnt = j - run + 1
            # Long in count, or long in time with dense sampling: a
            # few readings spread over a wide sampling gap are noise
            # around the new level, not a return to the old one.
            max_gap = max((rt[m] - rt[m - 1] for m in range(run + 1, j + 1)),
                          default=0.0)
            if cnt > 4 or (cnt >= 3 and rt[j] - rt[run] > 4.0
                           and max_gap <= 3.0):
                m = j + 1
                while m <= until and sm[m] < target:
                    m += 1
                return m
        else:
            run = None
    return None


def refine_onset(rt, ry, target, t_until, med_window=0, floor_level=None):
    """First time the series departs to `target` and stays there.

    Finds the first index whose 3-point smoothed log value is at or
    above `target` for two readings in a row and whose level does not
    fall back below `target` for a long stretch before `t_until`
    (so a brief transient or a noise excursion before the real
    departure does not count); then walks back while the smoothed
    value stays at or above `target` and interpolates the crossing.
    With med_window > 0 the median of the next med_window smoothed
    readings must also reach `floor_level` (default `target`), so a
    lone noise excursion that the level then leaves does not count
    even when the dips between are short.  For a slowly accelerating
    rise the floor is the pre-change level, not the target: the
    level stays barely above baseline for days, but it does not go
    back below it.
    """
    sm = smooth3(ry)
    n = len(rt)
    until = n - 1
    while until > 0 and rt[until] > t_until:
        until -= 1
    k = 0
    while k <= until:
        while k <= until and not (
                sm[k] >= target and (k + 1 > until or sm[k + 1] >= target)):
            k += 1
        if k > until:
            return rt[until]
        if med_window:
            fl = target if floor_level is None else floor_level
            if med(sm[k:min(until + 1, k + med_window)]) < fl:
                k += 1
                continue
        resume = _resume_after_long_below(sm, rt, k, until, target)
        if resume is None:
            break
        k = resume
    if k > until:
        return rt[until]
    while k > 0 and sm[k - 1] >= target:
        k -= 1
    if k == 0:
        return rt[0]
    if sm[k] <= sm[k - 1]:
        return rt[k]
    f = (target - sm[k - 1]) / (sm[k] - sm[k - 1])
    f = min(max(f, 0.0), 1.0)
    return rt[k - 1] + f * (rt[k] - rt[k - 1])


# -------------------------------------------------------------- confirmation

def confirm(at, onset):
    """(n_pre, span_pre, n_post, span_post) around an onset estimate."""
    pre = [t for t in at if t < onset]
    post = [t for t in at if t >= onset]
    n_pre, n_post = len(pre), len(post)
    span_pre = (max(pre) - min(pre)) if n_pre >= 2 else 0.0
    span_post = (max(post) - min(post)) if n_post >= 2 else 0.0
    return n_pre, span_pre, n_post, span_post


def confirmed(at, onset):
    n_pre, span_pre, n_post, span_post = confirm(at, onset)
    return n_pre >= 6 and span_pre >= 10.0 and n_post >= 7 and span_post >= 14.0


# ------------------------------------------------------- persistent changes

def scan_persistent(bt, by):
    """First sustained upward departure, or None.

    B is a low quantile of the W-window medians (the baseline), F
    the median of the last W windows (the end level).  Returns
    (index, base, local_pre, post_ref, end_level, threshold, W).
    A candidate is dropped when its post window is barely above its
    local pre level, or when the level later returns to baseline
    after a clear elevation (a temporary bump before a real step).
    """
    m = len(by)
    if m < 6:
        return None
    W = max(3, min(8, m // 6))
    wm = [med(by[j:j + W]) for j in range(m - W + 1)]
    if not wm:
        return None
    # Noise of a window median, from the (overlapping) window medians'
    # own differences: consecutive windows share W-1 bins, so their
    # differences understate a median's spread about twofold.
    sig_w = mad_sigma([wm[i + 1] - wm[i] for i in range(len(wm) - 1)])
    thr = max(0.09, 6.0 * sig_w)
    base = quantile(sorted(wm), 0.10)
    end_level = med(by[-W:])
    if end_level - base <= max(0.12, 6.0 * sig_w):
        return None
    level = base + 0.25 * (end_level - base)
    j = 0
    while j < len(wm):
        while j < len(wm) and not (
                wm[j] >= level
                and (j + 1 >= len(wm) or wm[j + 1] >= base + 0.2 * (end_level - base))):
            j += 1
        if j >= len(wm):
            return None
        pre = by[max(0, j - W):j] or [base]
        post = by[j:min(m, j + W)]
        pre_l, post_l = med(pre), med(post)
        if post_l - pre_l <= thr:
            j += 1
            continue
        # Return to baseline after a clear elevation?  A later window
        # is back at baseline when it sits at most halfway from the
        # local pre level to the post level, for two windows running,
        # after a window that reached three quarters of the way: a
        # temporary bump (a spike before a real step) qualifies, a
        # noisy slow rise does not.
        dip = None
        dip_level = pre_l + 0.5 * (post_l - pre_l)
        high_level = pre_l + 0.75 * (post_l - pre_l)
        for k in range(j, len(wm) - 1):
            if wm[k] <= dip_level and wm[k + 1] <= dip_level:
                if any(wm[q] >= high_level for q in range(j, k)):
                    dip = k
                break
        if dip is not None:
            j = dip + W
            continue
        return j, base, pre_l, post_l, end_level, thr, W
    return None


def step_or_rise(bt, by, t_scan, pre, end_level, dt=None, dy=None):
    """sustained_rise if the level keeps climbing after onset, else step.

    Measured from the first bin to reach the midpoint of the total
    change, so a sampling gap before the change cannot stretch the
    rise.  Three views of the post-change shape, any one of which
    says rise: the robust (Theil-Sen) slope over the post segment,
    the middle-vs-last third levels, and the time to reach 80% of
    the total change (interpolated between smoothed bins, so a gap
    after the change cannot stretch it either).
    """
    d = end_level - pre
    mid_level = pre + 0.5 * d
    t_from = None
    for t, y in zip(bt, by):
        if t >= t_scan and y >= mid_level:
            t_from = t
            break
    if t_from is None:
        t_from = t_scan
    post = [(t, y) for t, y in zip(bt, by) if t >= t_from]
    if len(post) < 6:
        return "step_stable"
    t0 = post[0][0]
    t1 = post[-1][0]
    span = t1 - t0
    if span <= 0:
        return "step_stable"
    # Noise of a bin, from second differences (a linear trend does
    # not inflate them).
    sig = 0.0
    if len(by) >= 3:
        sig = mad_sigma([by[i + 2] - 2 * by[i + 1] + by[i]
                         for i in range(len(by) - 2)]) / math.sqrt(6.0)

    def _se(xs):
        return 1.25 * sig / math.sqrt(max(3, len(xs))) if xs else 0.0

    third = span / 3.0
    mid = [y for t, y in post if third <= t - t0 < 2 * third]
    last = [y for t, y in post if t - t0 >= 2 * third]
    end_diff = (med(last) - med(mid)) if mid and last else 0.0
    end_thr = max(0.08, 0.12 * d, 2.0 * (_se(mid) + _se(last)))
    # Theil-Sen slope over the post segment (subsampled): a step's
    # plateau has ~zero slope even when its ramp tail is included,
    # a rise keeps climbing.
    pts = post
    if len(pts) > 60:
        step = len(pts) / 60.0
        pts = [post[int(i * step)] for i in range(60)]
    slopes = []
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            if pts[j][0] > pts[i][0]:
                slopes.append((pts[j][1] - pts[i][1])
                              / (pts[j][0] - pts[i][0]))
    slope_change = 0.0
    se_change = 0.0
    if slopes:
        slope_change = med(slopes) * span
        mean_t = sum(t for t, _ in post) / len(post)
        sxx = sum((t - mean_t) ** 2 for t, _ in post)
        if sxx > 0:
            se_change = sig * span / math.sqrt(sxx)
    slope_thr = max(0.25, 0.30 * d, 2.5 * se_change)
    # Time to reach 80% of the total change, interpolated between
    # raw bins: smoothing lags across a sampling gap and would make
    # a step read as a rise.
    target = pre + 0.8 * d
    t80 = None
    for k in range(len(post)):
        if post[k][1] >= target:
            if k == 0:
                t80 = post[0][0]
            else:
                t_prev, y_prev = post[k - 1]
                t_cur, y_cur = post[k]
                if y_cur <= y_prev:
                    t80 = t_cur
                else:
                    f = (target - y_prev) / (y_cur - y_prev)
                    t80 = t_prev + min(max(f, 0.0), 1.0) * (t_cur - t_prev)
            break
    t80frac = 1.0 if t80 is None else (t80 - t0) / span
    # Tail slope: after the level first reaches 80% of the change,
    # a rise keeps climbing while a step's plateau is flat.  This is
    # the discriminator when the climb itself happened inside a
    # sampling gap and the post segment otherwise looks flat.
    tail_change = 0.0
    tail_thr = 0.0
    if t80 is not None and dt is not None and dy is not None and len(dt) >= 6:
        tail = [(t, y) for t, y in zip(dt, dy) if t >= t80]
        if len(tail) >= 6:
            span_t = tail[-1][0] - tail[0][0]
            if span_t > 0:
                pts = tail
                if len(pts) > 60:
                    st = len(pts) / 60.0
                    pts = [tail[int(i * st)] for i in range(60)]
                slopes_t = []
                for i in range(len(pts)):
                    for k in range(i + 1, len(pts)):
                        if pts[k][0] > pts[i][0]:
                            slopes_t.append((pts[k][1] - pts[i][1])
                                            / (pts[k][0] - pts[i][0]))
                if slopes_t:
                    tail_change = med(slopes_t) * span_t
                    sig_r = 0.0
                    if len(dy) >= 3:
                        sig_r = mad_sigma([dy[i + 1] - dy[i]
                                           for i in range(len(dy) - 1)]) \
                            / math.sqrt(2.0)
                    mean_t = sum(t for t, _ in tail) / len(tail)
                    sxx_t = sum((t - mean_t) ** 2 for t, _ in tail)
                    se_t = (sig_r * span_t / math.sqrt(sxx_t)
                            if sxx_t > 0 else 0.0)
                    tail_thr = max(0.15, 0.10 * d, 2.5 * se_t)
    if (slope_change > slope_thr
            or end_diff > end_thr
            or t80frac > 0.45
            or tail_change > tail_thr):
        return "sustained_rise"
    return "step_stable"


# -------------------------------------------------------------------- spike

def find_spike(dt, dy, thr):
    """A single multi-day bump that recovers, or None.

    Works on the de-glitched readings themselves, so a narrow bump
    is not smoothed away by binning.  Returns (onset, base, peak).
    """
    n = len(dy)
    if n < 6:
        return None
    base = med(dy)
    sm = smooth3(dy)
    pk = max(range(n), key=lambda i: sm[i])
    peak = sm[pk]
    # The peak must clear the reading noise as well as the scan
    # threshold: a cycle crest or noise excursion is not a spike.
    sig_raw = 0.0
    if n >= 3:
        sig_raw = mad_sigma([dy[i + 1] - dy[i]
                             for i in range(n - 1)]) / math.sqrt(2.0)
    if peak - base <= max(thr, 3.0 * sig_raw):
        return None
    cut = base + 0.5 * (peak - base)
    lo = pk
    while lo > 0 and sm[lo - 1] > cut:
        lo -= 1
    hi = pk
    while hi < n - 1 and sm[hi + 1] > cut:
        hi += 1
    # The bump's extent runs to the midpoints of the gaps to the
    # neighbouring baseline readings, so a sparsely sampled bump
    # still spans the days it covers.
    start = dt[lo] if lo == 0 else 0.5 * (dt[lo - 1] + dt[lo])
    end = dt[hi] if hi == n - 1 else 0.5 * (dt[hi] + dt[hi + 1])
    dur = end - start
    cnt = hi - lo + 1
    if dur < 2.0 or cnt < 2:
        return None
    # A short bump whose first reading follows a long sampling gap
    # is a restart transient, not a spike.
    if lo > 0 and cnt < 4 and dt[lo] - dt[lo - 1] > 5.0:
        return None
    end_level = med(dy[max(0, n - n // 5):])
    if end_level - base > 0.5 * (peak - base):
        return None
    # Isolated, not a recurring cycle: few readings outside the bump
    # come even halfway to the peak (a cycle has many near-peak crests).
    high_cut = base + 0.5 * (peak - base)
    outside = [sm[i] for i in range(n) if i < lo or i > hi]
    if outside and sum(1 for v in outside if v > high_cut) / len(outside) > 0.10:
        return None
    onset = refine_onset(dt, dy, base + 0.5 * (peak - base), dt[lo])
    # The post-onset group must show both elevation and recovery.
    post = [(t, y) for t, y in zip(dt, dy) if t >= onset]
    if not any(y > cut for _, y in post):
        return None
    if not any(y < cut for t, y in post if t > dt[hi]):
        return None
    return onset, base, peak


# ------------------------------------------------------------------ classify

def classify(ts, vs):
    ys = [math.log(v) for v in vs]
    act, _floor = split_floor(ts, ys)
    # Rules A/B: active readings (glitches counted) decide sufficiency.
    at = [ts[i] for i in act]
    if len(at) < 15 or at[-1] - at[0] < 14.0:
        return "insufficient_data", None
    ay = [ys[i] for i in act]
    dg = deglitch(ay)
    if len(dg) < 4:
        return "insufficient_data", None
    dt = [at[i] for i in dg]
    dy = [ay[i] for i in dg]
    bins = make_bins(dt, dy)
    bt = [b[0] for b in bins]
    by = [b[1] for b in bins]

    cand = scan_persistent(bt, by)
    if cand is not None:
        j, _base, pre, post_l, end_level, thr, _W = cand
        t_from = bt[j]
        label_shape = step_or_rise(bt, by, t_from, pre, end_level, dt, dy)
        if label_shape == "step_stable":
            target = pre + 0.5 * (end_level - pre)
        else:
            sig_raw = 0.0
            if len(dy) >= 3:
                sig_raw = mad_sigma([dy[i + 1] - dy[i]
                                     for i in range(len(dy) - 1)]) \
                    / math.sqrt(2.0)
            target = pre + min(max(0.10 * (post_l - pre), 1.0 * sig_raw),
                               0.5 * (post_l - pre))
        onset = refine_onset(dt, dy, target, ts[-1], med_window=8,
                             floor_level=pre)
        onset = min(max(onset, ts[0]), ts[-1])
        # Return to an earlier high regime: the tail level matches a
        # level seen early on while the middle was lower: no change.
        span = bt[-1] - bt[0]
        early = [y for t, y in zip(bt, by) if t - bt[0] < 0.25 * span]
        mid = [y for t, y in zip(bt, by)
               if 0.25 * span <= t - bt[0] < 0.75 * span]
        if (early and mid and abs(med(early) - end_level) <= thr
                and med(mid) < end_level - thr):
            return "no_change", None
        if confirmed(at, onset):
            return label_shape, onset
        # Unconfirmed departure: a decaying tail is a restart transient,
        # otherwise rule C (or an ambiguous tail): insufficient data.
        d = end_level - pre
        elev = [(t, y) for t, y in zip(dt, dy)
                if t >= onset and y > pre + 0.5 * d]
        if len(elev) >= 2 and elev[-1][1] < elev[0][1] - max(thr, 0.25 * d):
            return "no_change", None
        return "insufficient_data", None

    m = len(by)
    W = max(3, min(8, m // 6))
    wm = [med(by[j:j + W]) for j in range(m - W + 1)]
    sig_w = (mad_sigma([wm[i + 1] - wm[i] for i in range(len(wm) - 1)])
             if len(wm) > 1 else 0.0)
    thr = max(0.09, 6.0 * sig_w)
    spike = find_spike(dt, dy, thr)
    if spike is not None:
        onset, _base, _peak = spike
        onset = min(max(onset, ts[0]), ts[-1])
        if confirmed(at, onset):
            return "spike_recovery", onset
        return "insufficient_data", None

    return "no_change", None


# ---------------------------------------------------------------------- main

def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    except OSError as exc:
        sys.stderr.write("cannot list input dir %s: %s\n" % (in_dir, exc))
        return 1
    if not names:
        sys.stderr.write("no .in file in %s\n" % in_dir)
        return 1
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        ts = data["timestamps"]
        vs = data["values"]
        label, onset = classify(ts, vs)
        out = {"label": label,
               "onset_time": None if onset is None else round(onset, 4)}
        stem = name[:-3]
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
