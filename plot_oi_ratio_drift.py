#!/usr/bin/env python
"""Two keogram diagnostics for one day (paper figures): the 630.0/557.7 ratio, and the meridional drift of an arc.

Run (from l3_converter/):
  python plot_oi_ratio_drift.py 20251116                                   # ratio figure only
  python plot_oi_ratio_drift.py 20251116 --t-start 19:30 --t-end 19:50 --za-min -10 --za-max 10
  python plot_oi_ratio_drift.py 20251116 --t-start 19:30 --t-end 19:50 --geometry flat   # x = h tan(za)
-> plots/l3_ratio_<date>.png/.pdf, and with a time window plots/l3_drift_<date>_<HHMM>-<HHMM>.png/.pdf

1. Ratio keogram R = B(630.0) / B(557.7), on the full (tstamp, za) grid. A cell is kept only if
     * both lines have quality == 0 (and the za row is not in INTERP_ZA: those rows are blanked, not interpolated),
     * 557.7 nm is detected: B / total_err >= --snr-min (default 3), and B >= --min-green kR if given,
     * B(630.0) > 0 and the ratio's relative error sqrt((e630/B630)^2 + (e557/B557)^2) <= --max-rel-err (0.5).
   The denominator cut keeps noise in a faint 557.7 nm from blowing the ratio up; the relative-error cut removes
   cells where 630.0 nm is too noisy to give a ratio. The second cut biases the kept ratios slightly high where
   630.0 nm is weak (low ratios need more 630.0 nm signal to pass), so read faint regions with care.
   Colour: one hue (blue), light -> dark, on a log scale (--ratio-range, default the 2-98th percentile).

2. Arc drift (needs --t-start/--t-end, UTC on the date): in each frame of the window, the 557.7 nm peak within
   --za-min..--za-max (quality == 0, peak SNR >= --track-snr, not on the edge of the za range), refined to a
   fraction of a bin with a parabola through the peak and its two neighbours. The peak za is turned into a
   northward distance x at the emission height --h (default 110 km), and a straight line x(t) gives the speed.

   Geometry (--geometry):
     slit (default)  the measured direction of each za bin on the sky (slit_pos/slit_on_sky.py, mima9 star
                     calibration), traced to the height h over a spherical Earth: x = northward ground distance
                     of the pierce point. L3 za is NOT a true zenith angle: za 0 looks 12.7 deg east of the zenith
                     and one za degree spans ~1.30 deg of sky (slit_pos/README.md), so this is the default.
     flat            x = h tan(za), flat Earth, za taken as the zenith angle towards +za (north). Only for
                     comparison: with the slit geometry above it underestimates distances by ~30 %.
   +x is north for both (+za points to azimuth 357 deg).

   Uncertainty: the 1-sigma error of the slope from the scatter about the line (scipy.stats.linregress). It assumes
   independent residuals; arc structure makes neighbouring residuals correlated, so it is a lower limit. The
   assumed emission height is not included: x scales roughly with h, so a +-10 km error in h is a +-9 % error in the
   speed (the script prints the speed at h +- 10 km).

Grey cells: no value. Dashed lines: SZA 96 deg and 108 deg. Time axis HH:MM UTC.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import warnings
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, Normalize
from scipy.stats import linregress

# importing plot_oi_keograms also selects the Agg backend
from plot_oi_keograms import GREENS, INTERP_ZA, REDS, _hhmm_date, _ramp, load, sza_lines
from l3_plots import C_BG, INK, INK2, RAYLEIGH, _style, keogram, times

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
RE = 6371.0                     # km, Earth radius
# one hue, light -> dark (the reference palette's blue ramp, as BLUES in l3_plots, with the no-value grey)
BLUES = _ramp('seq_blue', ['#eef5fe', '#cce3fd', '#84b9f3', '#338ced', '#2370cd', '#1757ac', '#0e3d7e'])


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('date', help='YYYYMMDD')
    p.add_argument('--l3dir', default='~/local_data/hmsao-v2/l3')
    p.add_argument('--prefix', default='hmsaov2')
    p.add_argument('--snr-min', type=float, default=3.0, help='557.7 nm B/total_err needed for a ratio value')
    p.add_argument('--min-green', type=float, default=None, help='kR; 557.7 nm below this gets no ratio value')
    p.add_argument('--max-rel-err', type=float, default=0.5, help='largest relative error of the ratio kept')
    p.add_argument('--ratio-range', type=float, nargs=2, default=None, metavar=('LO', 'HI'),
                   help='ratio colour range (log); default the 2-98th percentile of the kept values')
    p.add_argument('--vmax', type=float, default=None,
                   help='557.7 nm colour top in kR (630.0 nm: 0.35 x this); default the 99th percentile of 557.7')
    p.add_argument('--t-start', default=None, help='drift window start, HH:MM[:SS] UTC on the date')
    p.add_argument('--t-end', default=None, help='drift window end, HH:MM[:SS] UTC on the date')
    p.add_argument('--za-min', type=float, default=-14.5, help='drift: lowest za bin searched for the peak')
    p.add_argument('--za-max', type=float, default=13.5, help='drift: highest za bin searched for the peak')
    p.add_argument('--track-snr', type=float, default=5.0, help='drift: peak 557.7 nm SNR needed to use a frame')
    p.add_argument('--h', type=float, default=110.0, help='drift: emission height [km]')
    p.add_argument('--geometry', choices=['slit', 'flat'], default='slit',
                   help='za -> distance: measured slit direction over a spherical Earth (default), or h tan(za)')
    p.add_argument('--outdir', default=str(HERE / 'plots'))
    return p


# --------------------------------------------------------------------------- data
def lines(date: str, a) -> tuple[dict, dict, dict]:
    """557.7 and 630.0 nm: datasets, brightness [kR] and total_err [kR] with flagged values and INTERP_ZA rows NaN."""
    l3dir = Path(a.l3dir).expanduser()
    ds = {tag: load(l3dir, a.prefix, date, tag) for tag in ('5577', '6300')}
    if not np.array_equal(ds['5577'].tstamp.values, ds['6300'].tstamp.values):
        raise ValueError(f'{date}: 5577 and 6300 tstamps differ')
    B, E = {}, {}
    for tag, d in ds.items():
        ok = d[f'{tag}_quality'].values == 0
        for z in INTERP_ZA.get((date, tag), []):      # known bad rows: blank for a quantitative product
            ok[:, int(np.argmin(np.abs(d.za.values - z)))] = False
            print(f'{date} {tag}: za {z:+.1f} left out (INTERP_ZA)')
        B[tag] = np.where(ok, d[tag].values, np.nan) / RAYLEIGH / 1e3
        E[tag] = np.where(ok, d[f'{tag}_total_err'].values, np.nan) / RAYLEIGH / 1e3
    return ds, B, E


def ratio(B: dict, E: dict, a) -> np.ndarray:
    """630.0 / 557.7 with the cuts of the docstring; NaN where a cut fails."""
    g, r, eg, er = B['5577'], B['6300'], E['5577'], E['6300']
    with np.errstate(invalid='ignore', divide='ignore'):
        R = r / g
        rel = np.hypot(er / r, eg / g)
        keep = (g / eg >= a.snr_min) & (r > 0) & (rel <= a.max_rel_err)
    if a.min_green is not None:
        keep &= g >= a.min_green
    return np.where(keep, R, np.nan)


def utc(date: str, hhmm: str) -> float:
    fmt = '%Y%m%d %H:%M:%S' if hhmm.count(':') == 2 else '%Y%m%d %H:%M'
    return datetime.strptime(f'{date} {hhmm}', fmt).replace(tzinfo=timezone.utc).timestamp()


# --------------------------------------------------------------------------- geometry
def slit_north_km(za: np.ndarray, h: float, geometry: str) -> np.ndarray:
    """Northward distance [km] of each za bin at height h."""
    if geometry == 'flat':
        # flat Earth, za taken as the true zenith angle towards +za (north); see the docstring for why this is off
        return h * np.tan(np.deg2rad(za))
    # measured slit directions (east, north, up) per za bin: the top part of slit_on_sky.py, as in
    # calib_validation/gnss/gnss_r11_20251116.py (it only reads the two small fit files in slit_pos/products)
    src = (REPO / 'slit_pos/slit_on_sky.py').read_text().split('#%% figure')[0]
    g = {'__file__': str(REPO / 'slit_pos/slit_on_sky.py')}
    with contextlib.redirect_stdout(io.StringIO()), matplotlib.rc_context():   # it sets global fonts: keep ours
        exec(src, g)
    S, zs = g['S'], g['za']
    e, n, u = S['e'], S['n'], S['u']
    el = np.arcsin(np.clip(u, -1, 1))
    psi = np.pi / 2 - el - np.arcsin(RE / (RE + h) * np.cos(el))     # Earth-centre angle to the pierce point
    north = RE * psi * np.cos(np.arctan2(e, n))                       # northward ground distance
    if not np.all(np.diff(north) > 0):
        raise ValueError('slit north distance is not monotonic in za')
    return np.interp(za, zs, north)


def za_to_km(zp: np.ndarray, za: np.ndarray, north: np.ndarray) -> np.ndarray:
    """Fractional za -> distance by linear interpolation between bin centres."""
    return np.interp(zp, za, north)


# --------------------------------------------------------------------------- arc tracking
def track_peak(ts, za, B, E, t0, t1, zlo, zhi, snr_min):
    """Per frame in [t0, t1]: (tstamp, peak za) of 557.7 nm within [zlo, zhi], sub-bin by a parabola."""
    tsel = np.where((ts >= t0) & (ts <= t1))[0]
    zsel = np.where((za >= zlo - 1e-6) & (za <= zhi + 1e-6))[0]
    if len(zsel) < 3:
        raise ValueError('need at least 3 za bins in --za-min..--za-max')
    dz = float(np.median(np.diff(za)))
    out_t, out_z = [], []
    for i in tsel:
        y, e = B[i, zsel], E[i, zsel]
        if not np.isfinite(y).any():
            continue
        k = int(np.nanargmax(y))
        if k in (0, len(zsel) - 1) or not (y[k] / e[k] >= snr_min):   # on the edge: the arc may be outside
            continue
        ym, y0, yp = y[k - 1], y[k], y[k + 1]
        den = ym - 2 * y0 + yp
        off = 0.5 * (ym - yp) / den if np.isfinite(den) and den < 0 else 0.0
        out_t.append(ts[i])
        out_z.append(za[zsel[k]] + np.clip(off, -0.5, 0.5) * dz)
    return np.array(out_t), np.array(out_z)


def drift(tp, xp_km):
    """Straight-line fit x(t): (speed m/s, 1-sigma m/s, fit result). t in s, x in km."""
    if len(tp) < 3:
        raise ValueError(f'only {len(tp)} frames with a tracked peak: widen the window or lower --track-snr')
    f = linregress(tp - tp[0], xp_km * 1e3)
    return f.slope, f.stderr, f


# --------------------------------------------------------------------------- figures
def _tidy_time(ax):
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=5, maxticks=10))
    ax.xaxis.set_major_formatter(_hhmm_date)
    ax.set_xlabel('time [UTC]', color=INK, fontsize=9)


def fig_ratio(date, ds, B, R, a, window=None):
    ts, za, sza = ds['5577'].tstamp.values, ds['5577'].za.values, ds['5577'].sza.values
    vmax = a.vmax if a.vmax is not None else float(np.nanpercentile(B['5577'], 99))
    fin = R[np.isfinite(R)]
    lo, hi = a.ratio_range if a.ratio_range else (np.percentile(fin, [2, 98]) if fin.size else (0.1, 10))
    fig, axs = plt.subplots(3, 1, figsize=(11, 7.4), sharex=True, gridspec_kw=dict(hspace=0.12))
    keogram(axs[0], ts, za, B['6300'], REDS, Normalize(0, 0.35 * vmax), 'O I 630.0 nm\nbrightness [kR]', fig, sza)
    keogram(axs[1], ts, za, B['5577'], GREENS, Normalize(0, vmax), 'O I 557.7 nm\nbrightness [kR]', fig, sza)
    im = keogram(axs[2], ts, za, R, BLUES, LogNorm(lo, hi), 'ratio\n630.0 / 557.7', fig, sza)
    ticks = [t for t in (0.05, 0.1, 0.2, 0.3, 0.5, 1, 2, 3, 5, 10) if lo <= t <= hi]
    im.colorbar.set_ticks(ticks, labels=[f'{t:g}' for t in ticks])
    im.colorbar.ax.minorticks_off()
    if window is not None:
        for ax in axs:
            for t in window:
                ax.axvline(times(np.array([t]))[0], color=INK, lw=0.8)
    for ax in axs:
        ax.set_facecolor('#f4f4f4')
    _tidy_time(axs[-1])
    print(f'ratio: {fin.size} of {R.size} cells kept; colour range {lo:.3g}-{hi:.3g} (log); '
          f'median {np.median(fin):.3g}' if fin.size else 'ratio: no cells kept')
    return fig


def fig_drift(date, ds, B, tp, zp, xp, north, res, a, t0, t1):
    ts, za, sza = ds['5577'].tstamp.values, ds['5577'].za.values, ds['5577'].sza.values
    v, ev, f = res
    sel = (ts >= t0 - 300) & (ts <= t1 + 300)                  # 5 min margin around the window
    vmax = a.vmax if a.vmax is not None else float(np.nanpercentile(B['5577'][sel], 99))
    fig, axs = plt.subplots(2, 1, figsize=(8, 6.4), sharex=True, gridspec_kw=dict(height_ratios=[1.3, 1], hspace=0.1))
    ax = axs[0]
    keogram(ax, ts[sel], za, B['5577'][sel], GREENS, Normalize(0, vmax), 'O I 557.7 nm\nbrightness [kR]', fig, sza[sel])
    ax.set_facecolor('#f4f4f4')
    # fitted trajectory, back from distance to za (north is monotonic in za)
    tl = np.linspace(tp[0], tp[-1], 50)
    zl = np.interp((f.intercept + f.slope * (tl - tp[0])) / 1e3, north, za, left=np.nan, right=np.nan)  # off-slit: not drawn
    ax.plot(times(tp), zp, 'o', ms=4, mfc=INK, mec='white', mew=0.8, label='557.7 nm peak')
    ax.plot(times(tl), zl, '--', color=C_BG, lw=2, label='linear fit')
    for zb in (a.za_min, a.za_max):
        ax.axhline(zb, color=INK2, lw=0.6, ls=':')
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1.0), ncol=2, fontsize=7.5, frameon=False, labelcolor=INK)
    # x(t) with the fit
    ax = axs[1]
    ax.plot(times(tp), xp, 'o', ms=4, mfc=INK2, mec='white', mew=0.8)
    ax.plot(times(tl), (f.intercept + f.slope * (tl - tp[0])) / 1e3, '-', color=C_BG, lw=2)
    geo = 'slit geometry, spherical Earth' if a.geometry == 'slit' else 'flat Earth, h tan(za)'
    ax.set_title(f'v = {v:+.0f} ± {ev:.0f} m/s  (+ = north; h = {a.h:g} km, {geo}; N = {len(tp)} frames)',
                 loc='left', fontsize=8, color=INK)
    ax.set_ylabel(f'northward distance\nat {a.h:g} km [km]', color=INK, fontsize=9)
    ax.grid(True, color='#e6e6e6', lw=0.5)
    _style(ax)
    fig.colorbar(plt.cm.ScalarMappable(cmap=GREENS), ax=ax, pad=0.01, fraction=0.03).ax.set_visible(False)
    ax.set_xlim(times(np.array([t0 - 300, t1 + 300])))
    _tidy_time(ax)
    return fig


def main(argv=None):
    a = parser().parse_args(argv)
    out = Path(a.outdir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    ds, B, E = lines(a.date, a)
    R = ratio(B, E, a)

    window = None
    if a.t_start or a.t_end:
        if not (a.t_start and a.t_end):
            raise ValueError('give both --t-start and --t-end')
        t0, t1 = utc(a.date, a.t_start), utc(a.date, a.t_end)
        window = (t0, t1)
        za = ds['5577'].za.values
        tp, zp = track_peak(ds['5577'].tstamp.values, za, B['5577'], E['5577'], t0, t1, a.za_min, a.za_max,
                            a.track_snr)
        north = slit_north_km(za, a.h, a.geometry)
        xp = za_to_km(zp, za, north)
        res = drift(tp, xp)
        v, ev, f = res
        print(f'drift {a.t_start}-{a.t_end} UTC, za {a.za_min:g}..{a.za_max:g}: {len(tp)} frames tracked; '
              f'v = {v:+.1f} ± {ev:.1f} m/s (+ = north), r = {f.rvalue:.3f}  [{a.geometry}, h = {a.h:g} km]')
        for dh in (-10, 10):                                       # emission-height sensitivity
            vh = drift(tp, za_to_km(zp, za, slit_north_km(za, a.h + dh, a.geometry)))[0]
            print(f'   at h = {a.h + dh:g} km: v = {vh:+.1f} m/s')
        fig = fig_drift(a.date, ds, B, tp, zp, xp, north, res, a, t0, t1)
        stem = out / f'l3_drift_{a.date}_{a.t_start.replace(":", "")[:4]}-{a.t_end.replace(":", "")[:4]}'
        for ext in ('png', 'pdf'):
            fig.savefig(f'{stem}.{ext}', dpi=200, bbox_inches='tight')
        plt.close(fig)
        print(f'wrote {stem}.png / .pdf')

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        fig = fig_ratio(a.date, ds, B, R, a, window)
    stem = out / f'l3_ratio_{a.date}'
    for ext in ('png', 'pdf'):
        fig.savefig(f'{stem}.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'wrote {stem}.png / .pdf')


if __name__ == '__main__':
    main()
