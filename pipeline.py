import numpy as np

def bin_view(phase, f, lo, hi, nbins):
    edges = np.linspace(lo, hi, nbins + 1)
    idx = np.digitize(phase, edges) - 1
    ok = (idx >= 0) & (idx < nbins)
    view = np.full(nbins, np.nan)
    for b in range(nbins):
        vals = f[ok & (idx == b)]
        if len(vals):
            view[b] = np.median(vals)
    good = ~np.isnan(view)
    if good.sum() < nbins * 0.5:
        return None
    return np.interp(np.arange(nbins), np.arange(nbins)[good], view[good]) - 1.0

from scipy.ndimage import median_filter

def detrend(t, f, mask, window_days, gap_days=0.5):
    """Divide out the star's slow brightness changes.
    mask=True marks in-transit points, which are ignored when measuring the trend."""
    trend = np.full(len(f), np.nan)
    breaks = np.where(np.diff(t) > gap_days)[0] + 1          # split at data gaps
    for seg in np.split(np.arange(len(t)), breaks):
        good = seg[~mask[seg]]
        if len(good) < 20:                                    # too little data in this piece: drop it
            continue
        cadence = np.median(np.diff(t[good]))
        w = int(np.clip(window_days / cadence, 3, len(good)))
        smooth = median_filter(f[good], size=w, mode="nearest")
        trend[seg] = np.interp(t[seg], t[good], smooth)       # fill in the trend under the transits
    ok = np.isfinite(trend) & (trend > 0)
    return t[ok], f[ok] / trend[ok]

def make_views(lc, period, t0, dur_h):
    """Detrend, fold and bin a light curve into a global (201) and local (101) view."""
    dur = dur_h / 24.0
    t = np.asarray(lc.time.value, dtype=float)
    f = np.asarray(lc.flux.value, dtype=float)
    ok = np.isfinite(t) & np.isfinite(f)
    t, f = t[ok], f[ok]

    phase = ((t - t0 + 0.5 * period) % period) - 0.5 * period
    in_transit = np.abs(phase) < 0.75 * dur                   # transit plus a margin
    t, f = detrend(t, f, in_transit, window_days=max(2.0, 3 * dur))

    # remove upward spikes only (transits and eclipses only go DOWN, so keep all dips)
    med = np.median(f)
    sigma = 1.4826 * np.median(np.abs(f - med))
    keep = f < med + 4 * sigma
    t, f = t[keep], f[keep]

    phase = ((t - t0 + 0.5 * period) % period) - 0.5 * period
    g = bin_view(phase, f, -0.5 * period, 0.5 * period, 201)
    half = min(2.5 * dur, 0.5 * period)
    l = bin_view(phase, f, -half, half, 101)
    return g, l

def mask_others(lc, others):
    """Remove the transits of other planets on the same star.
    others: list of (period, t0, duration_hours)."""
    for period, t0, dur_h in others:
        m = lc.create_transit_mask(period=period, transit_time=t0, duration=dur_h / 24 * 1.5)
        lc = lc[~m]
    return lc

def norm(v):
    """Median 0, deepest point -1. Returns None if there is no dip."""
    v = v - np.median(v)
    depth = -v.min()
    return v / depth if depth > 0 else None