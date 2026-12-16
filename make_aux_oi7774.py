"""Auxiliary file for line_intensity_calc_oi7774.py: reference for the O I 777.4 nm triplet fit.

The triplet is night only, so there is no twilight template. The fit needs three things from a reference
night with bright 777.4 emission, all per za bin:

  * line shape: the two-Gaussian shape (core σ1, offset `sep` and width σ2 of the second Gaussian),
    the same description as for 6300 / 5577. There is no isolated line in this window, so it is measured
    on the triplet itself. Downstream, sep/σ1 and σ2/σ1 are FIXED; centre, σ1 and both areas are free.
  * spacing scale: the triplet spacing on the instrument wavelength scale ÷ the NIST spacing. The 7774
    window is near the detector edge, where the L1C dispersion is less accurate (~5% here). The NIST
    positions are kept; only the separations are scaled. (6300 / 5577 are not affected.)
  * background template: the mean of the faintest night frames with their weak triplet removed. The
    background around the triplet has structure (bump ~776.8, dip 777.6-777.9, line ~778.1 nm) that a
    straight line cannot follow; downstream it is scaled per frame, together with a linear term.

Steps:
  1. night frames (SZA > --night-sza, exposure ≥ 1 s), ranked by the za-median continuum-subtracted sum
     over the triplet; bright mean = --nframes brightest, faint mean = faintest --faint-frac;
     both also averaged over --zasmooth neighbouring za bins (running mean, 1 deg grid kept)
  2. bright mean, linear background: spacing scale per za (free two-Gaussian shape)
  3. faint mean: fit the triplet (that spacing, linear background), template = faint mean - triplet
  4. bright mean, template + linear background: final spacing scale, shape and centre per za
  5. spacing scale smoothed along the slit with a quadratic in za (dispersion varies smoothly)
  6. shape smoothed along the slit: robust quadratics in za for d = sep/σ1, k = σ2/σ1, σ1, frac2 and the
     centre (bins where the second Gaussian flips side or collapses are rejected); check: tied fit of
     the bright mean with the smoothed d, k (free centre, σ1, areas) vs the free-shape fit
The ratio is fixed at 7:5:3 (upper-level statistical weights, equal A_ki). The ~778.1 nm line is left
out of every fit (--bg-mask). Areas ≥ 0 in the reference fits. The second Gaussian may sit on either
side of the core: the stronger one is called the core (frac2 ≤ 0.5, sep may be < 0).

Output: <outdir>/hmsaov2_reference_<date>_7774.nc

python make_aux_oi7774.py --date 20251116 --win 7774
"""
from __future__ import annotations

import argparse
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import annoray as ar
import numpy as np
from scipy.optimize import minimize_scalar

from twilight import _bin_rows, binned_za, fit_two_gaussians, l1c_files, solar_zenith_angle, za_nbin

HERE = Path(__file__).resolve().parent
WIN = '7774'
LINES = np.array([777.194, 777.417, 777.539])    # nm, air (NIST)
WEIGHTS = np.array([7.0, 5.0, 3.0])              # statistical weights g_k of the upper levels (equal A_ki)
RAYLEIGH = 1e6 / (4 * np.pi)
SCALE_RANGE = (0.90, 1.06)


def git_rev() -> str:
    try:
        return subprocess.check_output(['git', '-C', str(HERE), 'rev-parse', '--short', 'HEAD'], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return 'unknown'


def continuum_sum(wl, I, S, cont, inl):
    """Sum over `inl` after removing a weighted linear fit to `cont` (per spectrum, NaN-safe)."""
    m = cont & np.isfinite(I) & np.isfinite(S) & (S > 0)
    if m.sum() < 20:
        return np.nan
    p = np.polyfit(wl[m], I[m], 1, w=1 / S[m])
    r = I - np.polyval(p, wl)
    return float(np.nansum(r[inl & np.isfinite(r)]) * np.mean(np.diff(wl)))


def components(scale: float):
    return (LINES - LINES[0]) * scale, WEIGHTS


def triplet_fit(wl, y, e, m, scale, bg_cols=None):
    """Free two-Gaussian 7:5:3 triplet + const + slope [+ bg_cols]; best of a few starting centres."""
    best = None
    for c0 in (LINES[0], LINES[0] + 0.02, LINES[0] + 0.04):          # instrument offset ~ +20 pm
        g = fit_two_gaussians(wl, y, e, m, [c0, 0.04, 0.05, 0.03], [LINES[0] - 0.08, 0.008, -0.15, 0.008],
                              [LINES[0] + 0.12, 0.10, 0.15, 0.10], fixed_below=None, nonneg=True,
                              components=components(scale), slope=True, bg_cols=bg_cols)
        if g.ok and (best is None or g.chi2_red < best.chi2_red):
            best = g
    return best


def fit_scale(wl, y, e, m, bg_cols=None):
    """Spacing scale minimising χ² (free shape at each trial scale). Returns (scale, fit)."""
    def chi(sc):
        g = triplet_fit(wl, y, e, m, sc, bg_cols)
        return np.inf if g is None else g.chi2_red
    grid = np.linspace(*SCALE_RANGE, 17)
    c = np.array([chi(g) for g in grid])
    j = int(np.argmin(c))
    r = minimize_scalar(chi, bounds=(grid[max(j - 1, 0)], grid[min(j + 1, len(grid) - 1)]), method='bounded',
                        options=dict(xatol=1e-4))
    return float(r.x), triplet_fit(wl, y, e, m, float(r.x), bg_cols)


def mean_and_noise(I, S, h):
    n = np.isfinite(I).sum(0)
    Im = np.nanmean(I, 0)
    Sm = np.sqrt(np.nansum(S ** 2, 0)) / np.maximum(n, 1)
    nz = Im.shape[0]
    Im = np.array([np.nanmean(Im[max(k - h, 0):k + h + 1], 0) for k in range(nz)])
    Sm = np.array([np.sqrt(np.nansum(Sm[max(k - h, 0):k + h + 1] ** 2, 0)) / len(Sm[max(k - h, 0):k + h + 1])
                   for k in range(nz)])
    return Im, Sm


KIND = 'reference'               # file kind read by the converter (feature AUX)


def aux_filename(date: str, win: str = WIN) -> str:
    return f'hmsaov2_{KIND}_{date}_{win}.nc'


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--date', required=True, help='YYYYMMDD of a night with bright 777.4 emission')
    p.add_argument('--win', default=WIN, choices=[WIN])
    p.add_argument('--l1cdir', default='~/local_data/hmsao-v2/l1c')
    p.add_argument('--outdir', default=str(HERE / 'templates' / '1deg'))
    p.add_argument('--zabinsize', type=float, default=1.0, help='deg')
    p.add_argument('--location', type=float, nargs=2, default=(67.8, 20.4), help='lat lon [deg]')
    p.add_argument('--night-sza', type=float, default=108.0)
    p.add_argument('--nframes', type=int, default=60, help='brightest frames averaged')
    p.add_argument('--faint-frac', type=float, default=0.4, help='fraction of faintest frames for the background')
    p.add_argument('--zasmooth', type=int, default=3, help='za bins in the running mean (odd)')
    p.add_argument('--fit-range', type=float, nargs=2, default=(776.6, 778.4), help='nm')
    p.add_argument('--bg-mask', type=float, nargs=2, default=(777.98, 778.22), help='nm, nightglow line left out')
    p.add_argument('--window-range', type=float, nargs=2, default=(776.4, 778.6),
                   help='nm, wavelengths the converter loads for this feature')
    p.add_argument('--overwrite', action='store_true')
    return p


def build(date: str, win: str = WIN, **kw) -> Path:
    """Build the reference from Python (the converter calls this); keyword names as the CLI options
    with '-' -> '_' (l1cdir, outdir, zabinsize, location, overwrite, ...). Returns the file written."""
    a = parser().parse_args(['--date', date, '--win', win])
    for k, v in kw.items():
        if not hasattr(a, k):
            raise TypeError(f'unknown option {k}')
        setattr(a, k, v)
    return _run(a)


def _run(a: argparse.Namespace) -> Path:
    outdir = Path(a.outdir).expanduser()
    outdir.mkdir(parents=True, exist_ok=True)
    outfn = outdir / aux_filename(a.date, a.win)
    if outfn.exists() and not a.overwrite:
        raise FileExistsError(f'{outfn} exists; use --overwrite')

    fns = l1c_files(a.l1cdir, a.date, WIN)
    if not fns:
        raise FileNotFoundError(f'no L1C files for {a.date} {WIN} in {a.l1cdir}')
    ds = ar.open_mfdataset(fns).sel(wavelength=slice(*a.window_range))
    wl, ts = ds.wavelength.values, ds.tstamp.values
    nbin = za_nbin(ds, a.zabinsize)
    za = binned_za(ds, nbin)
    nz = len(za)
    sza = solar_zenith_angle(ts, lat=a.location[0], lon=a.location[1])
    night = np.where((sza > a.night_sza) & (ds.exposure.values >= 1.0))[0]
    print(f'{a.date}: {len(night)} night frames, {nz} za bins, {len(wl)} wavelengths')

    fr = (wl >= a.fit_range[0]) & (wl <= a.fit_range[1])
    bgm = (wl >= a.bg_mask[0]) & (wl <= a.bg_mask[1])
    inl = (wl >= LINES[0] - 0.09) & (wl <= LINES[2] + 0.08)
    cont = fr & ~bgm & ~((wl >= LINES[0] - 0.12) & (wl <= LINES[2] + 0.22))

    # 1. rank night frames; bright and faint means
    score = np.full(len(night), np.nan)
    for s in range(0, len(night), 60):
        idx = night[s:s + 60]
        I, S = _bin_rows(ds.isel(tstamp=idx).intensity.values, ds.isel(tstamp=idx).noise.values, nbin)
        for t in range(len(idx)):
            score[s + t] = np.nanmedian([continuum_sum(wl, I[t, k], S[t, k], cont, inl) for k in range(nz)])
    order = night[np.argsort(np.nan_to_num(score, nan=np.inf))]
    faint = np.sort(order[:int(a.faint_frac * len(order))])
    best = np.sort(night[np.argsort(-np.nan_to_num(score, nan=-np.inf))[:a.nframes]])
    sc_of = dict(zip(night, score))
    print(f'bright: {len(best)} frames, triplet {min(sc_of[i] for i in best) / RAYLEIGH:.0f}-'
          f'{max(sc_of[i] for i in best) / RAYLEIGH:.0f} R;  faint: {len(faint)} frames, median '
          f'{np.median([sc_of[i] for i in faint]) / RAYLEIGH:.0f} R')

    def load_mean(idx):
        Io, So = [], []
        for s in range(0, len(idx), 60):
            I, S = _bin_rows(ds.isel(tstamp=idx[s:s + 60]).intensity.values,
                             ds.isel(tstamp=idx[s:s + 60]).noise.values, nbin)
            Io.append(I)
            So.append(S)
        return mean_and_noise(np.concatenate(Io), np.concatenate(So), a.zasmooth // 2)

    Ib, Sb = load_mean(best)
    If, Sf = load_mean(faint)

    names = ('centre', 'sigma1', 'sep', 'sigma2', 'frac2', 'chi2', 'det_sigma', 'scale_raw', 'scale_linear_bg',
             'chi2_linear_bg', 'bg_scale')
    out = {k: np.full(nz, np.nan) for k in names}
    bright = np.full(nz, np.nan)
    template = np.full((nz, len(wl)), np.nan)
    for k in range(nz):
        m = fr & ~bgm & np.isfinite(Ib[k]) & np.isfinite(If[k])
        if m.sum() < 50:
            continue
        # 2. spacing with a linear background
        sc1, g1 = fit_scale(wl, Ib[k], Sb[k], m)
        out['scale_linear_bg'][k], out['chi2_linear_bg'][k] = sc1, g1.chi2_red
        # 3. background template: faint mean minus its triplet (fitted at that spacing)
        gf = triplet_fit(wl, If[k], Sf[k], m, sc1)
        trip = gf.model - (gf.bg_coef[0] + gf.bg_coef[1] * (wl - np.mean(wl[gf.fit_mask])))
        template[k] = If[k] - trip
        # 4. final fit: template + linear background
        sc, g = fit_scale(wl, Ib[k], Sb[k], m & np.isfinite(template[k]), bg_cols=[template[k]])
        c, s1, sep, s2 = g.params
        f2 = g.frac2
        if f2 > 0.5:                     # same model with the two Gaussians swapped: stronger one = core
            c, s1, sep, s2, f2 = c + sep, s2, -sep, s1, 1 - f2
        out['centre'][k], out['sigma1'][k], out['sep'][k], out['sigma2'][k] = c, s1, sep, s2
        out['frac2'][k], out['chi2'][k], out['det_sigma'][k] = f2, g.chi2_red, g.det_sigma
        out['scale_raw'][k], out['bg_scale'][k] = sc, g.bg_coef[2]
        bright[k] = g.total / RAYLEIGH
        print(f'  za {za[k]:+5.1f}: {bright[k]:4.0f} R  scale {sc:.3f} (lin bg {sc1:.3f}, χ² {g1.chi2_red:4.1f} -> '
              f'{g.chi2_red:4.1f})  c {c:.4f}  σ1 {s1 * 1e3:4.1f}  sep {sep * 1e3:+5.1f}  σ2 {s2 * 1e3:4.1f} pm  '
              f'frac2 {f2:.2f}  bg×{g.bg_coef[2]:.2f}', flush=True)

    # 5. smooth spacing scale along the slit (quadratic in za, weighted by detection)
    ok = np.isfinite(out['scale_raw'])
    pc = np.polyfit(za[ok], out['scale_raw'][ok], 2)
    scale = np.polyval(pc, za)
    print(f'spacing scale: raw {np.nanmin(out["scale_raw"]):.3f}-{np.nanmax(out["scale_raw"]):.3f}, '
          f'smoothed {scale.min():.3f}-{scale.max():.3f}; rms about the quadratic '
          f'{np.nanstd(out["scale_raw"] - scale):.4f}')

    # 6. smooth the shape along the slit
    def robust_quad(y, good, nit=4):
        keep = good & np.isfinite(y)
        for _ in range(nit):
            pc_ = np.polyfit(za[keep], y[keep], 2)
            r = y - np.polyval(pc_, za)
            mad = 1.4826 * np.nanmedian(np.abs(r[keep]))
            new = good & np.isfinite(y) & (np.abs(r) < 3 * max(mad, 1e-12))
            if new.sum() < 6 or np.array_equal(new, keep):
                break
            keep = new
        return np.polyval(np.polyfit(za[keep], y[keep], 2), za), keep

    d_raw, k_raw = out['sep'] / out['sigma1'], out['sigma2'] / out['sigma1']
    good = (out['sep'] > 0) & (out['frac2'] < 0.45) & (out['sigma2'] > 0.015)
    d_s, keep_d = robust_quad(d_raw, good)
    k_s, keep_k = robust_quad(k_raw, good)
    s1_s, _ = robust_quad(out['sigma1'], good)
    f2_s, _ = robust_quad(out['frac2'], good)
    c_s, _ = robust_quad(out['centre'], good)
    used = keep_d & keep_k
    print(f'shape smoothing: {used.sum()}/{nz} za bins used; d {d_s.min():.2f}-{d_s.max():.2f}, '
          f'k {k_s.min():.2f}-{k_s.max():.2f}, σ1 {s1_s.min()*1e3:.1f}-{s1_s.max()*1e3:.1f} pm')
    chi_tied = np.full(nz, np.nan)
    tot_tied = np.full(nz, np.nan)
    for k in range(nz):
        m = fr & ~bgm & np.isfinite(Ib[k]) & np.isfinite(template[k])
        if m.sum() < 50 or not np.isfinite(out['scale_raw'][k]):
            continue
        g = fit_two_gaussians(wl, Ib[k], Sb[k], m, [c_s[k], s1_s[k], 0, 0],
                              [c_s[k] - 0.04, 0.5 * s1_s[k], 0, 0], [c_s[k] + 0.04, 2.0 * s1_s[k], 1, 1],
                              fixed_below=None, components=components(scale[k]), slope=True,
                              bg_cols=[template[k]], tied=(d_s[k], k_s[k]))
        chi_tied[k], tot_tied[k] = g.chi2_red, g.total / RAYLEIGH
    print(f'check, bright mean: χ² free shape {np.nanmedian(out["chi2"]):.2f} (median), tied smoothed shape '
          f'{np.nanmedian(chi_tied):.2f}; brightness tied ÷ free {np.nanmedian(tot_tied / bright):.3f} '
          f'({np.nanmin(tot_tied / bright):.3f}-{np.nanmax(tot_tied / bright):.3f})')
    raw = {k: out[k].copy() for k in ('centre', 'sigma1', 'sep', 'sigma2', 'frac2')}
    out['centre'], out['sigma1'], out['frac2'] = c_s, s1_s, np.clip(f2_s, 0.0, 0.5)
    out['sep'], out['sigma2'] = d_s * s1_s, k_s * s1_s

    desc = {'centre': ('nm', 'core centre of the 777.194 nm component (instrument wavelength scale)'),
            'sigma1': ('nm', 'core Gaussian sigma'),
            'sep': ('nm', 'offset of the second Gaussian from the core (same for all components; < 0: blue side)'),
            'sigma2': ('nm', 'second Gaussian sigma'), 'frac2': ('1', 'area fraction of the second Gaussian'),
            'chi2': ('1', 'reduced chi2 of the final reference fit (template + linear background)'),
            'det_sigma': ('1', 'detection significance of the final reference fit'),
            'scale_raw': ('1', 'triplet spacing / NIST spacing, fitted per za bin'),
            'scale_linear_bg': ('1', 'spacing scale fitted with a linear background only (step 2)'),
            'chi2_linear_bg': ('1', 'reduced chi2 of the linear-background fit (step 2)'),
            'bg_scale': ('1', 'background-template scale in the final fit of the bright mean')}
    data = {f'line2g_{k}': ('za', out[k], dict(units=desc[k][0], long_name=desc[k][1]))
            for k in ('centre', 'sigma1', 'sep', 'sigma2', 'frac2', 'chi2', 'det_sigma')}
    data.update({k: ('za', out[k], dict(units=desc[k][0], long_name=desc[k][1]))
                 for k in ('scale_raw', 'scale_linear_bg', 'chi2_linear_bg', 'bg_scale')})
    for k_ in raw:
        data[f'line2g_{k_}_raw'] = ('za', raw[k_], dict(units=desc[k_][0], long_name=desc[k_][1] + ' (free fit, before smoothing)'))
    data['shape_used_in_smoothing'] = ('za', used.astype('int8'), dict(units='1', long_name='1 if this za bin was used for the shape quadratics'))
    data['chi2_tied_check'] = ('za', chi_tied, dict(units='1', long_name='reduced chi2 of the bright mean with the smoothed, tied shape'))
    data['spacing_scale'] = ('za', scale, dict(units='1', long_name='triplet spacing scale used downstream',
                                               description='quadratic in za fitted to scale_raw'))
    data['mean_brightness'] = ('za', bright, dict(units='R', long_name='triplet brightness of the bright mean'))
    data['background'] = (('za', 'wavelength'), template, dict(
        units=ds.intensity.attrs.get('units', ''), long_name='background template',
        description='mean of the faintest night frames minus their fitted triplet (its linear background kept)'))
    res = ar.Dataset(
        data,
        coords={'za': ('za', za, dict(units='degrees', long_name='Zenith Angle',
                                      description=f'centre of each {a.zabinsize} deg bin (mean of {nbin} L1C za rows)')),
                'wavelength': ('wavelength', wl, dict(units='nm', long_name='wavelength in air'))},
        attrs=dict(
            Description='HMSAO 777.4 nm triplet reference (line shape, spacing scale, background template)',
            date=a.date, window=WIN, zabinsize=a.zabinsize, zasmooth=a.zasmooth, lines_nm=LINES, weights=WEIGHTS,
            fit_range=np.array(a.fit_range), bg_mask=np.array(a.bg_mask), window_range=np.array(a.window_range),
            nframes=len(best), frame_tstamps=ts[best].astype(float), faint_frames=len(faint),
            night_sza=a.night_sza, spacing_scale_poly=pc,
            model='per za: triplet (ratio 7:5:3, NIST spacing x spacing scale) of two-Gaussian lines '
                  '[core G(c+o_j, sigma1) + second G(c+o_j+sep, sigma2)] + background template + linear; areas >= 0',
            FileCreationDate=datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'), git_commit=git_rev()))
    res.to_netcdf(outfn)
    print(f'wrote {outfn}')
    return outfn


if __name__ == '__main__':
    _run(parser().parse_args())
