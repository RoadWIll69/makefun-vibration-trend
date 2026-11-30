#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one irregularly sampled vibration series (timestamps in elapsed days,
positive amplitudes) and writes {"label": ..., "onset_time": ...}.

Labels: sustained_rise, step_stable, spike_recovery, no_change, insufficient_data.
Standard library only. Deterministic. No network, no wall clock.
"""
import json
import math
import os
import statistics

LABELS_CHANGE = ("sustained_rise", "step_stable", "spike_recovery")


def med(a):
    return statistics.median(a)


def log10(x):
    return math.log10(x) if x > 0 else float("-inf")


# ---------------------------------------------------------------- floor / active
def active_mask(values):
    """True for readings at the operating level; False for low inactive (floor)
    readings. The floor sits far below the operating level. A reading is floor
    when it is under 30% of the series median, OR when it falls below the
    largest multiplicative gap in the sorted values (which catches a floor
    that is the majority of the readings, where the median itself is a floor
    value)."""
    if not values:
        return []
    m = med(values)
    thr_med = 0.3 * m
    # largest gap in the sorted log-values
    sv = sorted(values)
    thr_gap = None
    best_gap = 0.0
    best_i = -1
    for i in range(len(sv) - 1):
        if sv[i] <= 0 or sv[i + 1] <= 0:
            continue
        g = math.log10(sv[i + 1]) - math.log10(sv[i])
        if g > best_gap:
            best_gap = g
            best_i = i
    if best_gap > 0.4 and best_i >= 0:
        thr_gap = math.sqrt(sv[best_i] * sv[best_i + 1])
    out = []
    for v in values:
        is_floor = v < thr_med
        if thr_gap is not None and v < thr_gap:
            is_floor = True
        out.append(not is_floor)
    return out


# ---------------------------------------------------------------- glitches
def glitch_mask(active_values):
    """True for an isolated sensor glitch: a reading far from both neighbours
    while the neighbours agree with each other. Consecutive excursions (a
    real step, a spike, a restart transient) are not glitches."""
    n = len(active_values)
    out = [False] * n
    if n < 5:
        return out
    for i in range(1, n - 1):
        v = active_values[i]
        prev_v = active_values[i - 1]
        next_v = active_values[i + 1]
        if prev_v <= 0 or next_v <= 0 or v <= 0:
            continue
        # neighbours agree (within 1.6x)
        if max(prev_v, next_v) / min(prev_v, next_v) > 1.6:
            continue
        neigh = med([prev_v, next_v])
        if v > 3.0 * neigh or v < neigh / 3.0:
            out[i] = True
    return out


# ---------------------------------------------------------------- rolling median
def rolling_median(vals, w):
    n = len(vals)
    if n == 0:
        return []
    if w < 1:
        w = 1
    if w % 2 == 0:
        w += 1
    half = w // 2
    out = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append(med(vals[lo:hi]))
    return out


# ---------------------------------------------------------------- change point
def best_split(times, vals):
    """Best single split of the series (by index) maximising the evidence for
    a level change. Returns (k, med_before, med_after, score, dlog) where
    score is a rough z-score for the log-mean difference of the two sides.
    k is the index of the first reading after the split. Uses prefix sums so
    it is O(n) even for 30000 readings."""
    n = len(vals)
    if n < 8:
        return None
    logv = [log10(v) for v in vals]
    ps = [0.0] * (n + 1)
    ps2 = [0.0] * (n + 1)
    for i, x in enumerate(logv):
        ps[i + 1] = ps[i] + x
        ps2[i + 1] = ps2[i] + x * x

    def mean_var(a, b):
        cnt = b - a
        if cnt <= 0:
            return 0.0, 0.0
        s = ps[b] - ps[a]
        s2 = ps2[b] - ps2[a]
        m = s / cnt
        var = s2 / cnt - m * m
        return m, var if var > 0 else 0.0

    lo_i = max(3, int(0.12 * n))
    hi_i = min(n - 3, int(0.88 * n))
    if hi_i <= lo_i:
        return None
    step = max(1, (hi_i - lo_i) // 60)
    best = None
    for k in range(lo_i, hi_i + 1, step):
        mb, vb = mean_var(0, k)
        ma, va = mean_var(k, n)
        se = math.sqrt(vb / k + va / (n - k))
        if se <= 1e-12:
            se = 1e-12
        score = abs(ma - mb) / se
        if best is None or score > best[3]:
            best = (k, mb, ma, score)
    if best is None:
        return None
    k, mb, ma, score = best
    med_before = med(logv[:k])
    med_after = med(logv[k:])
    return (k, 10 ** med_before, 10 ** med_after, score, ma - mb)


def level_features(times, vals):
    """Robust baseline features from the (clean) active series."""
    n = len(vals)
    if n == 0:
        return None
    w = max(3, min(31, n // 10))
    s = rolling_median(vals, w)

    def seg(f0, f1):
        a = int(n * f0)
        b = max(a + 1, int(n * f1))
        return med(s[a:b])

    early = seg(0.0, 0.15)
    mid = seg(0.425, 0.575)
    midlate = seg(0.50, 0.75)
    late = seg(0.85, 1.0)
    mx = max(s)
    mn = min(s)
    # late slope: relative change of the smoothed baseline over the last 30%
    span = times[-1] - times[0] if n > 1 else 0.0
    t0 = times[-1] - 0.30 * span
    idx = [j for j, t in enumerate(times) if t >= t0]
    if len(idx) >= 2:
        s0 = s[idx[0]]
        s1 = s[idx[-1]]
        late_rel = (s1 - s0) / s0 if s0 > 0 else 0.0
    else:
        late_rel = 0.0
    return {
        "early": early, "mid": mid, "midlate": midlate, "late": late,
        "max": mx, "min": mn,
        "late_rel": late_rel, "smooth": s, "n": n,
    }


def classify(ts, vs):
    n = len(ts)
    if n < 4:
        return "insufficient_data", None
    # ---- active readings (exclude low floor) ----
    act = active_mask(vs)
    at = [t for t, a in zip(ts, act) if a]
    av = [v for v, a in zip(vs, act) if a]
    na = len(at)
    # Rule A: fewer than 15 active readings.
    if na < 15:
        return "insufficient_data", None
    # Rule B: active span under 14 days.
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None
    # ---- glitches (counted for A/B, excluded from the baseline) ----
    gl = glitch_mask(av)
    ct = [t for t, g in zip(at, gl) if not g]
    cv = [v for v, g in zip(av, gl) if not g]
    if len(ct) < 15:
        # too few clean readings to judge: fall back to the active set
        ct, cv = at, av
    feat = level_features(ct, cv)
    if feat is None:
        return "insufficient_data", None
    early = feat["early"]
    late = feat["late"]
    midlate = feat["midlate"]
    mx = feat["max"]
    late_rel = feat["late_rel"]
    s = feat["smooth"]
    if early <= 0 or late <= 0:
        return "insufficient_data", None
    r_le = late / early
    r_me = mx / early
    r_ml = mx / late if late > 0 else 1.0
    # still climbing at the end? (late baseline above the mid-late baseline,
    # or a clear upward slope in the last 30% of the span)
    r_late_midlate = late / midlate if midlate > 0 else 1.0
    still_climbing = late_rel > 0.05 or r_late_midlate > 1.06

    # ---- Rule C: a clear upward departure only at the very end, with 2-5
    # elevated active readings and a short tail (< 7 days from the midpoint
    # between the last pre-departure reading and the first elevated one).
    # Detect it before committing to a change label.
    tail = rule_c_tail(at, av, gl, early, late)
    if tail:
        return "insufficient_data", None

    # ---- shape classification ----
    # A change is a level the series leaves and does not come back from
    # (step/rise) or leaves and returns from (spike). Check the spike first:
    # its peak stands well above both the early and the late level, and the
    # series recovers a good part of the way back toward the early level.
    recovery = (mx - late) / (mx - early) if mx > early else 0.0
    if r_me > 1.4 and r_ml > 1.3 and recovery > 0.40:
        label = "spike_recovery"
    elif r_le > 1.25:
        # late level clearly above early level: step or sustained rise.
        if still_climbing:
            label = "sustained_rise"
        else:
            label = "step_stable"
    elif r_le < 0.80:
        # a fall is not one of the change labels; treat as no change unless
        # a clear excursion above the early level is present.
        if r_me > 1.4 and r_ml > 1.4:
            label = "spike_recovery"
        else:
            label = "no_change"
    else:
        # late level back near early level: spike, or no change.
        if r_me > 1.4 and r_ml > 1.4:
            label = "spike_recovery"
        else:
            # Small but statistically clean step? Use the change-point score.
            split = best_split(ct, cv)
            if split is not None:
                k, mb, ma, score, dl = split
                ratio = ma / mb if mb > 0 else 1.0
                if score > 6.0 and ratio > 1.12:
                    label = "step_stable"
                elif score > 6.0 and ratio < 0.89:
                    label = "no_change"
                else:
                    label = "no_change"
            else:
                label = "no_change"

    if label == "no_change":
        return "no_change", None

    # ---- onset ----
    onset = estimate_onset(ct, cv, s, feat, label, early, late)
    if onset is None:
        onset = ct[0]
    # clamp into the input range
    onset = max(ts[0], min(ts[-1], onset))
    return label, onset


def rule_c_tail(at, av, gl, early, late):
    """Return True when rule C applies: a clear upward departure only at the
    very end, 2-5 elevated active readings (glitches excluded), and the tail
    shorter than 7 days from the midpoint between the last pre-departure
    active reading and the first elevated tail reading."""
    # Use the clean (non-glitch) active readings for the tail count, but the
    # full active timestamps for the time calculation.
    n = len(at)
    if n < 4:
        return False
    # elevated threshold: clearly above the early baseline
    thr = early * 1.35
    # find the tail: trailing run of clean elevated readings
    clean = [(t, v) for t, v, g in zip(at, av, gl) if not g]
    if len(clean) < 2:
        return False
    # count trailing elevated clean readings
    cnt = 0
    j = len(clean) - 1
    while j >= 0 and clean[j][1] >= thr:
        cnt += 1
        j -= 1
    if cnt < 2 or cnt > 5:
        return False
    # the departure must be only at the very end: everything before the tail
    # is at or near the early baseline (no earlier confirmed change). Check
    # that no earlier clean reading (before the tail) exceeds the threshold
    # by a sustained run.
    tail_start_idx = len(clean) - cnt
    pre = clean[:tail_start_idx]
    # an earlier sustained elevation (>=3 readings above thr) means an
    # earlier change, not a tail-only departure
    run = 0
    for _, v in pre:
        if v >= thr:
            run += 1
            if run >= 3:
                return False
        else:
            run = 0
    # time: last active timestamp minus midpoint(last pre-departure active
    # timestamp, first elevated tail timestamp), using full active timestamps
    first_tail_t = clean[tail_start_idx][0]
    # last pre-departure active timestamp: the last active reading strictly
    # before first_tail_t
    pre_t = None
    for t in at:
        if t < first_tail_t:
            pre_t = t
        else:
            break
    if pre_t is None:
        return False
    mid = 0.5 * (pre_t + first_tail_t)
    if at[-1] - mid < 7.0:
        return True
    return False


def estimate_onset(ct, cv, s, feat, label, early, late):
    """Estimate when the baseline first departs. Uses the smoothed baseline:
    the first time it leaves the early level by a clear margin and stays out."""
    n = len(ct)
    if n == 0:
        return None
    if label == "spike_recovery":
        # onset is when the elevation begins: first time the smoothed
        # baseline rises clearly above the early level
        thr = early * 1.25
        for i in range(n):
            if s[i] >= thr:
                return ct[i]
        return ct[0]
    if label == "sustained_rise":
        # First sustained departure from the early level: the smoothed
        # baseline clears 1.35x the early level and stays above 1.25x for
        # the next readings, so an early plateau or noise does not trigger it.
        thr_hi = early * 1.35
        thr_lo = early * 1.25
        for i in range(n):
            if s[i] >= thr_hi:
                ok = True
                for j in range(i + 1, min(n, i + 5)):
                    if s[j] < thr_lo:
                        ok = False
                        break
                if ok:
                    return ct[i - 1] if i > 0 else ct[i]
        # fallback: first crossing of the midpoint
        mid = 0.5 * (early + late)
        for i in range(n):
            if s[i] >= mid:
                return ct[i - 1] if i > 0 else ct[i]
        return ct[0]
    # step_stable: the change point from the best split
    split = best_split(ct, cv)
    if split is not None:
        k = split[0]
        if 0 < k < n:
            return ct[k - 1]
        return ct[k] if k < n else ct[-1]
    # fallback: first time the smoothed baseline clears the midpoint
    mid = 0.5 * (early + late)
    for i in range(n):
        if s[i] >= mid:
            return ct[i] if i == 0 else ct[i - 1]
    return ct[0]


def main():
    inp_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = [f for f in os.listdir(inp_dir) if f.endswith(".in")]
    except FileNotFoundError:
        names = []
    if not names:
        return
    names.sort()
    in_path = os.path.join(inp_dir, names[0])
    stem = names[0][:-3]
    with open(in_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    ts = data["timestamps"]
    vs = data["values"]
    label, onset = classify(ts, vs)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, stem + ".out")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"label": label, "onset_time": onset}))


if __name__ == "__main__":
    main()
