"""Thesis figure: individual fits of different line-shape models on the same emission spectra.

Run (from l3_converter/):
  python compare_line_models.py 20251116 6300
  python compare_line_models.py 20251116 5577 --frames "97,-10;115,-10;115,10;aurora 22:10,0"

Models (all: unit-area profile × area + constant, fitted on the line mask ± 0.10 nm, telluric pixels out):
  Gaussian, Voigt, Gaussian ⊗ exponential red tail (EMG), skewed Gaussian,
  two free Gaussians, two tied Gaussians (the L3 main model, from line_intensity_calc_oi_single.fit_line).
The emission spectra come from the converter's own background step, so only the line model differs.

Frame spec: "<SZA>,<za>" (evening branch) or "aurora HH:MM,<za>", separated by ';'.
Writes plots/l3_model_comparison_<date>_<win>.png/.pdf
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402
from scipy.special import voigt_profile  # noqa: E402
from scipy.stats import exponnorm, skewnorm  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import l3_plots as P  # noqa: E402
from hmsao_l3_converter import FEATURES, L3Config, prepare  # noqa: E402
from twilight import fit_two_gaussians, gaussian  # noqa: E402


def _vp_fit(wl, y, s, m, prof, x0, lo, hi, starts=(1.0,)):
    """Variable projection: nonlinear shape params, linear areas + constant. Returns (model, chi2_red, area)."""
    wm, ym, sm = wl[m], y[m], s[m]
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)

    def X(w, p):
        return np.column_stack(prof(w, *p) + [np.ones_like(w)])

    def resid(p):
        A = X(wm, p) / sm[:, None]
        return ym / sm - A @ np.linalg.lstsq(A, ym / sm, rcond=None)[0]
    best = None
    for f in starts:
        x = np.array(x0, float)
        x[1] *= f
        r = least_squares(resid, np.clip(x, lo + 1e-9, hi - 1e-9), bounds=(lo, hi))
        if best is None or r.cost < best.cost:
            best = r
    A = X(wm, best.x) / sm[:, None]
    coef = np.linalg.lstsq(A, ym / sm, rcond=None)[0]
    chi2 = float(np.sum((ym / sm - A @ coef) ** 2)) / max(m.sum() - len(best.x) - len(coef), 1)
    return X(wl, best.x) @ coef, chi2, float(np.sum(coef[:-1]))


def all_models(wl, em, noise, m, shape, tied_fit):
    """{name: (model curve, note)} for the six models. `shape` = template (centre, σ1, sep, σ2, frac2)."""
    c, s1 = shape[0], shape[1]
    out = {}
    specs = {
        'Gaussian': (lambda w, c_, s_: [gaussian(w, c_, s_)], [c, s1], [c - .03, .005], [c + .03, .12], (1.0,)),
        'Voigt': (lambda w, c_, s_, g_: [voigt_profile(w - c_, s_, g_)], [c, .8 * s1, .005], [c - .03, .004, 0],
                  [c + .03, .12, .06], (1.0,)),
        'Gauss+exp tail': (lambda w, c_, s_, t_: [exponnorm.pdf(w, t_ / s_, loc=c_, scale=s_)], [c - .01, s1, .02],
                           [c - .05, .004, .001], [c + .03, .12, .12], (1.0, 0.7)),
        'skewed Gauss': (lambda w, c_, s_, a_: [skewnorm.pdf(w, a_, loc=c_, scale=s_)], [c - .02, 1.5 * s1, 2.0],
                         [c - .08, .005, -10], [c + .05, .15, 10], (1.0, 0.7)),
        '2 Gauss free': (lambda w, c_, s_, d_, t_: [gaussian(w, c_, s_), gaussian(w, c_ + d_, t_)],
                         [c, s1, .05, .04], [c - .03, .005, 0, .01], [c + .03, .1, .2, .15], (1.0, 0.7, 1.4)),
    }
    for name, (prof, x0, lo, hi, st) in specs.items():
        model, chi2, area = _vp_fit(wl, em, noise, m, prof, x0, lo, hi, st)
        out[name] = (model, f'χ² {chi2:.2f}  {area / P.RAYLEIGH:,.0f} R')
    out['2 Gauss tied (L3)'] = (tied_fit.model, f'χ² {tied_fit.chi2_red:.2f}  {tied_fit.total / P.RAYLEIGH:,.0f} R')
    return out


p = argparse.ArgumentParser()
p.add_argument('date')
p.add_argument('win', help='feature (6300 or 5577)')
p.add_argument('--l1cdir', default='~/local_data/hmsao-v2/l1c')
p.add_argument('--location', type=float, nargs=3, default=(67.8, 20.4, 420.0))
p.add_argument('--frames', default='97,-10;115,-10;115,10;aurora 22:10,0')
a = p.parse_args()

cfg = L3Config(rootdir=a.l1cdir, destdir='', dest_prefix='', overwrite=False, features=[a.win], dates=[a.date],
               obs_location=tuple(a.location))
day = prepare([a.win], a.date, cfg)
feat = FEATURES[a.win].module
st, opts = day.setups[a.win], day.opts[a.win]
hhmm = np.array([str((t * 1e9).astype('datetime64[ns]'))[11:16] for t in day.tstamp])
ev = np.arange(int(np.argmin(day.sza)), len(day.sza))
panels = []
for spec in a.frames.split(';'):
    when, za = spec.rsplit(',', 1)
    if when.startswith('aurora'):
        i = int(np.argmin([abs(int(h[:2]) * 60 + int(h[3:]) - (int(when.split()[1][:2]) * 60 + int(when.split()[1][3:])))
                           for h in hhmm]))
        tag = f'aurora {hhmm[i]} UTC'
    else:
        i = int(ev[np.argmin(np.abs(day.sza[ev] - float(when)))])
        tag = f'{hhmm[i]} UTC'
    k = int(np.argmin(np.abs(day.za - float(za))))
    I, S, C = day.frames([i])
    r = feat.process_frame(I[0, k], S[0, k], None, st, k, opts)
    m = r.line.fit_mask
    panels.append(dict(label=f'SZA {day.sza[i]:.1f}°, za {day.za[k]:.1f}°\n{tag}', emission=r.bg.emission,
                       noise=r.bg.noise, fit_mask=m,
                       models=all_models(day.wl, r.bg.emission, r.bg.noise, m, st.shape[k], r.line)))
lm = st.line_mask
fig = P.fig_model_comparison(day.wl, panels, title=f'{a.date} {a.win}: line-shape models on the same emission '
                             f'spectra (window sum reference: line mask {lm[0]}–{lm[1]} nm)',
                             xlim=(lm[0] - 0.12, lm[1] + 0.12))
out = HERE / 'plots'
for ext in ('png', 'pdf'):
    fig.savefig(out / f'l3_model_comparison_{a.date}_{a.win}.{ext}', dpi=150)
print(f'wrote plots/l3_model_comparison_{a.date}_{a.win}.png/.pdf')
