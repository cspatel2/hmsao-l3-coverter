"""Auxiliary file for line_intensity_calc_n2p7826.py: reference for the N₂⁺ Meinel (2,0) band fit.

The band (782-786 nm, 7774 L1C window) is night only and only present on some nights, so everything is
taken from one reference night with the band, all per za bin (model: n2p_band.py):

  * line list: PGOPHER (2,0) lines on a temperature grid (50-1200 K), vacuum -> air, strengths normalised
    to 1 over the whole band at each T. Stored here, so the converter does not need PGOPHER.
  * line shape: the O I 777.4 nm two-Gaussian shape of the same za bin (7774 reference, same detector
    region), with one width factor fitted on the band (check: should be close to 1).
  * wavelength mapping: line position = LAM0 + scale·(λ_air − LAM0) + delta (the 7774 window is near the
    detector edge, where the L1C dispersion is less accurate).
  * background template: the mean of the night's faintest frames with their (weak) band removed.

Steps:
  1. PGOPHER line list on the T grid
  2. night frames (SZA > --night-sza, exposure ≥ 1 s); whole-slit night mean: delta and scale with a linear
     background (grid in delta, then simplex in delta, scale), T profiled
  3. every frame and za bin: band brightness at the night-mean T with a linear background; frames ranked by
     the za-median; bright mean = --nframes brightest, faint mean = faintest --faint-frac (both averaged over
     --zasmooth neighbouring za bins)
  4. faint mean: band fitted (linear background) and removed -> background template
  5. bright mean, template + linear background: delta, scale and width per za (simplex, T profiled); also
     with width fixed at 1 (the 7774 shape as it is) for comparison
  6. delta, scale, width smoothed along the slit (robust quadratics in za)
  Steps 4-6 run twice: pass 1 removes the faint band with the night-mean mapping and width 1, pass 2 with
  the smoothed mapping and width of pass 1. Then a check fit with the final smoothed values.

The 7774 reference used for the line shape: --lsf-ref, else <outdir>/hmsaov2_reference_<date>_7774.nc, else
the only *_reference_*_7774.nc in <outdir>; if there is none it is built first (make_aux_oi7774).

Output: <outdir>/hmsaov2_n2pref_<date>_7826.nc

python make_aux_n2p7826.py --date 20251116 --win 7774
"""
from __future__ import annotations

import argparse
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import annoray as ar
import numpy as np
from scipy.optimize import minimize

import n2p_band as nb
from twilight import _bin_rows, binned_za, l1c_files, solar_zenith_angle, za_nbin

HERE = Path(__file__).resolve().parent
WIN = '7774'                    # L1C window the band is read from
FEATURE = '7826'                # L3 feature name (aux files are named by feature)
KIND = 'n2pref'
RAYLEIGH = 1e6 / (4 * np.pi)
WIDTH_RANGE = (0.3, 2.0)        # allowed width factor on the 7774 line shape


def aux_filename(date: str, feature: str = FEATURE) -> str:
    return f'hmsaov2_{KIND}_{date}_{FEATURE}.nc'


def git_rev() -> str:
    try:
        return subprocess.check_output(['git', '-C', str(HERE), 'rev-parse', '--short', 'HEAD'], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return 'unknown'


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--date', required=True, help='YYYYMMDD of a night with the N2+ band')
    p.add_argument('--win', default=WIN, choices=[WIN])
    p.add_argument('--l1cdir', default='~/local_data/hmsao-v2/l1c')
    p.add_argument('--outdir', default=str(HERE / 'templates' / '1deg'))
    p.add_argument('--zabinsize', type=float, default=1.0, help='deg')
    p.add_argument('--location', type=float, nargs=2, default=(67.8, 20.4), help='lat lon [deg]')
    p.add_argument('--pgo', default=str(nb.PGO_DEFAULT), help='PGOPHER file of the (2,0) band')
    p.add_argument('--lsf-ref', default=None, help='7774 reference file for the line shape (default: see above)')
    p.add_argument('--night-sza', type=float, default=108.0)
    p.add_argument('--nframes', type=int, default=60, help='brightest frames averaged')
    p.add_argument('--faint-frac', type=float, default=0.4, help='fraction of faintest frames for the background')
    p.add_argument('--zasmooth', type=int, default=3, help='za bins in the running mean (odd)')
    p.add_argument('--fit-range', type=float, nargs=2, default=(782.3, 786.3), help='nm')
    p.add_argument('--masks', type=float, nargs='*', default=[782.45, 782.56, 783.23, 783.27],
                   help='nm, lo hi pairs left out of every fit (lines that are not N2+)')
    p.add_argument('--window-range', type=float, nargs=2, default=(781.9, 786.7),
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


def find_lsf_ref(a) -> Path:
    if a.lsf_ref:
        return Path(a.lsf_ref).expanduser()
    outdir = Path(a.outdir).expanduser()
    import make_aux_oi7774 as r7774
    same = outdir / r7774.aux_filename(a.date, WIN)
    if same.exists():
        return same
    fns = sorted(outdir.glob(f'*_{r7774.KIND}_*_{WIN}.nc'))
    if len(fns) == 1:
        return fns[0]
    if len(fns) > 1:
        raise FileNotFoundError(f'several 7774 references in {outdir} ({", ".join(f.name for f in fns)}); '
                                f'give --lsf-ref')
    print(f'no 7774 reference in {outdir}: building it from {a.date} first')
    return r7774.build(a.date, WIN, l1cdir=a.l1cdir, outdir=str(outdir), zabinsize=a.zabinsize,
                       location=tuple(a.location), overwrite=True)


def running_mean(I, S, h):
    """Mean over frames, then a running mean over 2h+1 za bins; noise of the mean."""
    n = np.isfinite(I).sum(0)
    Im = np.nanmean(I, 0)
    Sm = np.sqrt(np.nansum(S ** 2, 0)) / np.maximum(n, 1)
    nz = Im.shape[0]
    lo = [max(k - h, 0) for k in range(nz)]
    hi = [min(k + h + 1, nz) for k in range(nz)]
    Ir = np.array([np.nanmean(Im[lo[k]:hi[k]], 0) for k in range(nz)])
    Sr = np.array([np.sqrt(np.nansum(Sm[lo[k]:hi[k]] ** 2, 0)) / (hi[k] - lo[k]) for k in range(nz)])
    return Ir, Sr


def _run(a: argparse.Namespace) -> Path:
    t0 = perf_counter()
    outdir = Path(a.outdir).expanduser()
    outdir.mkdir(parents=True, exist_ok=True)
    outfn = outdir / aux_filename(a.date)
    if outfn.exists() and not a.overwrite:
        raise FileExistsError(f'{outfn} exists; use --overwrite')
    if len(a.masks) % 2:
        raise ValueError('--masks needs lo hi pairs')
    masks = [(a.masks[i], a.masks[i + 1]) for i in range(0, len(a.masks), 2)]

    # 1. line list
    temps = nb.T_GRID
    lam, S, raw = nb.synthesize(a.pgo, temps)
    tc = slice(None, None, 2)                          # 10 K grid for the searches
    print(f'PGOPHER: {len(lam)} lines, {lam.min():.2f}-{lam.max():.2f} nm (air), {len(temps)} temperatures '
          f'[{perf_counter() - t0:.0f} s]', flush=True)

    # line shape from the 7774 reference
    lsf_fn = find_lsf_ref(a)
    ref = ar.load_dataset(lsf_fn)

    # 2. data
    fns = l1c_files(a.l1cdir, a.date, WIN)
    if not fns:
        raise FileNotFoundError(f'no L1C files for {a.date} {WIN} in {a.l1cdir}')
    ds = ar.open_mfdataset(fns).sel(wavelength=slice(*a.window_range))
    wl, ts = ds.wavelength.values, ds.tstamp.values
    nbin = za_nbin(ds, a.zabinsize)
    za = binned_za(ds, nbin)
    nz = len(za)
    if abs(float(ref.attrs['zabinsize']) - a.zabinsize) > 1e-6:
        raise ValueError(f'{lsf_fn.name} has za bins of {ref.attrs["zabinsize"]} deg, not {a.zabinsize}')
    kmap = np.array([int(np.argmin(np.abs(ref.za.values - z))) for z in za])
    shp = {v: ref[f'line2g_{v}'].values[kmap] for v in ('sigma1', 'sep', 'sigma2', 'frac2')}
    scale0 = float(np.nanmedian(ref['spacing_scale'].values))
    sza = solar_zenith_angle(ts, lat=a.location[0], lon=a.location[1])
    night = np.where((sza > a.night_sza) & (ds.exposure.values >= 1.0))[0]
    if len(night) < 20:
        raise ValueError(f'only {len(night)} night frames on {a.date}')
    Ia, Sa = [], []
    for s in range(0, len(night), 60):
        sub = ds.isel(tstamp=night[s:s + 60])
        I, E = _bin_rows(sub.intensity.values, sub.noise.values, nbin)
        Ia.append(I)
        Sa.append(E)
    Ia, Sa = np.concatenate(Ia), np.concatenate(Sa)          # (nt, nz, nw)
    print(f'{a.date}: {len(night)} night frames, {nz} za bins, {len(wl)} wavelengths ({wl[0]:.2f}-{wl[-1]:.2f} nm) '
          f'[{perf_counter() - t0:.0f} s]', flush=True)

    fr = (wl >= a.fit_range[0]) & (wl <= a.fit_range[1])
    for lo, hi in masks:
        fr &= ~((wl >= lo) & (wl <= hi))

    def shape(k, delta, scale, width=1.0):
        return nb.Shape(sigma1=shp['sigma1'][k], sep=shp['sep'][k], sigma2=shp['sigma2'][k], frac2=shp['frac2'][k],
                        width=width, delta=delta, scale=scale)

    def fit(k, y, e, sh, bg_extra=(), tsel=slice(None), nonneg=True):
        m = fr & np.isfinite(y) & np.isfinite(e)
        P = nb.band_profiles(wl, lam, S[tsel], sh)
        return nb.profile_fit(y, e, m, P, list(bg_extra) + nb.linear_bg(wl, m), temps[tsel], nonneg=nonneg)

    # whole-slit night mean (central za bins, where the shape is best known): delta, scale
    kc = int(np.argmin(np.abs(za)))
    cz = np.abs(za) <= 5
    Iw = np.nanmean(np.nanmean(Ia[:, cz], 0), 0)
    Sw = np.sqrt(np.nansum(np.nanmean(Sa[:, cz] ** 2, 0), 0)) / np.sqrt(len(night)) / cz.sum()
    grid = np.arange(-0.50, 0.5001, 0.004)
    c2 = [fit(kc, Iw, Sw, shape(kc, d, scale0), tsel=tc).chi2 for d in grid]
    d0 = float(grid[int(np.nanargmin(c2))])
    res = minimize(lambda p: fit(kc, Iw, Sw, shape(kc, p[0], p[1]), tsel=tc).chi2, [d0, scale0], method='Nelder-Mead',
                   options=dict(xatol=1e-4, fatol=1e-3, initial_simplex=[[d0, scale0], [d0 + 0.01, scale0],
                                                                          [d0, scale0 + 0.01]]))
    delta_n, scale_n = float(res.x[0]), float(res.x[1])
    gn = fit(kc, Iw, Sw, shape(kc, delta_n, scale_n))
    print(f'night mean (|za| ≤ 5°): delta {delta_n * 1e3:+.1f} pm (grid {d0 * 1e3:+.0f}), scale {scale_n:.4f} '
          f'(7774: {scale0:.4f}), T {gn.T:.0f} K, band {gn.B / RAYLEIGH:.0f} R, χ²_red {gn.chi2_red:.2f}, '
          f'det {gn.det_sigma:.0f}σ [{perf_counter() - t0:.0f} s]', flush=True)
    if not gn.ok or gn.det_sigma < 10:
        raise ValueError(f'N2+ band not clearly detected in the {a.date} night mean ({gn.det_sigma:.1f}σ): '
                         f'choose a reference night with the band')
    iT = int(np.argmin(np.abs(temps - gn.T)))

    # 3. rank frames: band brightness at the night-mean T, linear background, za-median
    Bf = np.full((len(night), nz), np.nan)
    for k in range(nz):
        P = nb.band_profiles(wl, lam, S[iT], shape(k, delta_n, scale_n))[0]
        for t in range(len(night)):
            y, e = Ia[t, k], Sa[t, k]
            m = fr & np.isfinite(y) & np.isfinite(e) & (e > 0)
            if m.sum() < 0.7 * fr.sum():
                continue
            X = np.column_stack([P] + nb.linear_bg(wl, m))[m] / e[m, None]
            Bf[t, k] = np.linalg.lstsq(X, y[m] / e[m], rcond=None)[0][0]
    score = np.nanmedian(Bf, 1)
    order = np.argsort(np.nan_to_num(score, nan=np.inf))
    faint = np.sort(order[:int(a.faint_frac * len(order))])
    best = np.sort(np.argsort(-np.nan_to_num(score, nan=-np.inf))[:a.nframes])
    print(f'bright: {len(best)} frames, band {np.min(score[best]) / RAYLEIGH:.0f}-{np.max(score[best]) / RAYLEIGH:.0f} R; '
          f'faint: {len(faint)} frames, median {np.median(score[faint]) / RAYLEIGH:.0f} R (za-median, total band) '
          f'[{perf_counter() - t0:.0f} s]', flush=True)
    Ib, Sb = running_mean(Ia[best], Sa[best], a.zasmooth // 2)
    If, Sf = running_mean(Ia[faint], Sa[faint], a.zasmooth // 2)

    names = ('T', 'T_lo', 'T_hi', 'B', 'B_err', 'chi2', 'det_sigma', 'delta_raw', 'scale_raw', 'width_raw',
             'chi2_width1', 'bg_scale', 'faint_T', 'faint_B', 'faint_det')
    # pass 1: faint band removed with the night-mean mapping and the 7774 width; pass 2: with the smoothed
    # mapping and width of pass 1 (a wrong width leaves band in the template / removes background structure)
    fmap = [(delta_n, scale_n, 1.0)] * nz
    for npass in (1, 2):
        out = {k: np.full(nz, np.nan) for k in names}
        template = np.full((nz, len(wl)), np.nan)
        print(f'pass {npass}:', flush=True)
        for k in range(nz):
            if (np.isfinite(Ib[k]) & np.isfinite(If[k]) & fr).sum() < 0.7 * fr.sum() or not np.isfinite(shp['sigma1'][k]):
                continue
            # 4. background template: faint mean minus its band (linear background kept)
            gf = fit(k, If[k], Sf[k], shape(k, *fmap[k]))
            template[k] = If[k] - (gf.band if gf.ok else 0.0)
            out['faint_T'][k], out['faint_B'][k], out['faint_det'][k] = gf.T, gf.B / RAYLEIGH, gf.det_sigma
            # 5. bright mean, template + linear background: delta, scale, width
            bgx = (template[k],)

            def chi(p, width=None):
                w = p[2] if width is None else width
                if not (WIDTH_RANGE[0] < w < WIDTH_RANGE[1] and 0.85 < p[1] < 1.15):
                    return np.inf
                g = fit(k, Ib[k], Sb[k], shape(k, p[0], p[1], w), bgx, tsel=tc)
                return g.chi2 if g.ok else np.inf
            x0 = list(fmap[k])
            r3 = minimize(chi, x0, method='Nelder-Mead',
                          options=dict(xatol=1e-4, fatol=1e-2, initial_simplex=[x0, [x0[0] + 0.01, x0[1], x0[2]],
                                       [x0[0], x0[1] + 0.01, x0[2]], [x0[0], x0[1], x0[2] * 1.1]]))
            r2 = minimize(lambda p: chi(p, 1.0), r3.x[:2], method='Nelder-Mead',
                          options=dict(xatol=1e-4, fatol=1e-2, initial_simplex=[r3.x[:2], r3.x[:2] + [0.01, 0],
                                                                                r3.x[:2] + [0, 0.01]]))
            d, sc, w = (float(x) for x in r3.x)
            g = fit(k, Ib[k], Sb[k], shape(k, d, sc, w), bgx)
            out['delta_raw'][k], out['scale_raw'][k], out['width_raw'][k] = d, sc, w
            out['T'][k], out['T_lo'][k], out['T_hi'][k] = g.T, g.T_lo, g.T_hi
            out['B'][k], out['B_err'][k] = g.B / RAYLEIGH, g.B_err / RAYLEIGH
            out['chi2'][k], out['det_sigma'][k], out['bg_scale'][k] = g.chi2_red, g.det_sigma, g.bg_coef[0]
            out['chi2_width1'][k] = r2.fun / max(g.npix - 6, 1)
            print(f'  za {za[k]:+5.1f}: band {g.B / RAYLEIGH:5.0f} R  T {g.T:4.0f} K ({g.T_lo:.0f}-{g.T_hi:.0f})  '
                  f'delta {d * 1e3:+6.1f} pm  scale {sc:.4f}  width {w:.3f}  χ² {g.chi2_red:.2f} (width 1: '
                  f'{out["chi2_width1"][k]:.2f})  faint: {gf.B / RAYLEIGH:4.0f} R, {gf.T:.0f} K  bg×{g.bg_coef[0]:.2f}',
                  flush=True)

        # 6. smooth along the slit
        good = np.isfinite(out['delta_raw']) & (out['det_sigma'] > 10)
        delta_s, kd = nb.robust_quad(za, out['delta_raw'], good)
        scale_s, ks = nb.robust_quad(za, out['scale_raw'], good)
        width_s, kw = nb.robust_quad(za, out['width_raw'], good)
        print(f'smoothed (pass {npass}): delta {np.nanmin(delta_s) * 1e3:+.1f} to {np.nanmax(delta_s) * 1e3:+.1f} pm, '
              f'scale {np.nanmin(scale_s):.4f}-{np.nanmax(scale_s):.4f}, width {np.nanmin(width_s):.3f}-'
              f'{np.nanmax(width_s):.3f} ({good.sum()} za bins used; rms about the quadratics '
              f'{np.nanstd((out["delta_raw"] - delta_s)[good]) * 1e3:.1f} pm, '
              f'{np.nanstd((out["scale_raw"] - scale_s)[good]):.4f}, {np.nanstd((out["width_raw"] - width_s)[good]):.3f})',
              flush=True)
        fmap = [(delta_s[k], scale_s[k], width_s[k]) if np.isfinite(delta_s[k]) else (delta_n, scale_n, 1.0)
                for k in range(nz)]
    chk_chi2, chk_B, chk_T = (np.full(nz, np.nan) for _ in range(3))
    for k in range(nz):
        if not np.isfinite(template[k]).any() or not np.isfinite(delta_s[k]):
            continue
        g = fit(k, Ib[k], Sb[k], shape(k, delta_s[k], scale_s[k], width_s[k]), (template[k],))
        if g.ok:
            chk_chi2[k], chk_B[k], chk_T[k] = g.chi2_red, g.B / RAYLEIGH, g.T
    with np.errstate(invalid='ignore', divide='ignore'):
        rB = chk_B / out['B']
    print(f'check, bright mean with the smoothed mapping: χ² {np.nanmedian(chk_chi2):.2f} (free per za '
          f'{np.nanmedian(out["chi2"]):.2f}; 7774 width as is {np.nanmedian(out["chi2_width1"]):.2f}); band smoothed ÷ '
          f'free {np.nanmedian(rB):.3f} ({np.nanmin(rB):.3f}-{np.nanmax(rB):.3f}); T {np.nanmedian(chk_T):.0f} K')

    # band fraction in the fit range at the reference mapping (za of the slit centre)
    frac = nb.band_fraction(lam, S, *a.fit_range, shape(kc, delta_s[kc], scale_s[kc], width_s[kc]))

    # write
    units = ds.intensity.attrs.get('units', '')
    D = lambda units_, long, desc='': dict(units=units_, long_name=long, description=desc)  # noqa: E731
    data = {
        'line_wavelength': ('line', lam, D('nm', 'N2+ (2,0) line wavelength in air',
                                           'PGOPHER vacuum wavenumber -> air (Morton 2000)')),
        'line_strength': (('temperature', 'line'), S, D('1', 'relative line strength',
                                                        'PGOPHER, normalised to sum 1 over all lines at each T')),
        'pgo_strength_sum': ('temperature', raw, D('1', 'PGOPHER strength sum before normalising',
                                                   'constant unless lines are lost at the J limit')),
        'band_fraction_fit_range': ('temperature', frac, D('1', 'fraction of the band in the fit range',
                                    'line strength with centres in fit_range (slit-centre mapping) / whole band')),
        'background': (('za', 'wavelength'), template, D(units, 'background template',
                       'mean of the faintest night frames minus their fitted band (linear background kept)')),
        'delta': ('za', delta_s, D('nm', 'wavelength offset at lam0', 'quadratic in za fitted to delta_raw')),
        'scale': ('za', scale_s, D('1', 'wavelength scale factor about lam0', 'quadratic in za fitted to scale_raw')),
        'width': ('za', width_s, D('1', 'line-shape width factor', 'multiplies sigma1, sep, sigma2 of the 7774 '
                                   'shape; quadratic in za fitted to width_raw')),
        'delta_raw': ('za', out['delta_raw'], D('nm', 'wavelength offset, fitted per za (bright mean)')),
        'scale_raw': ('za', out['scale_raw'], D('1', 'wavelength scale factor, fitted per za (bright mean)')),
        'width_raw': ('za', out['width_raw'], D('1', 'width factor, fitted per za (bright mean)')),
        'used_in_smoothing': ('za', (kd & ks & kw).astype('int8'), D('1', '1 if used for the quadratics')),
    }
    for v in ('sigma1', 'sep', 'sigma2', 'frac2'):
        data[f'lsf_{v}'] = ('za', shp[v], D('1' if v == 'frac2' else 'nm', f'line shape {v} (from the 7774 reference)'))
    diag = {'T': ('K', 'band temperature of the bright mean'), 'T_lo': ('K', 'Δχ²=1 lower limit'),
            'T_hi': ('K', 'Δχ²=1 upper limit'), 'B': ('R', 'total band brightness of the bright mean'),
            'B_err': ('R', '1-sigma of B'), 'chi2': ('1', 'reduced chi2, bright mean (free delta, scale, width)'),
            'det_sigma': ('1', 'band detection significance, bright mean'),
            'chi2_width1': ('1', 'reduced chi2, bright mean, width fixed at 1 (7774 shape as it is)'),
            'bg_scale': ('1', 'background-template scale in the bright-mean fit'),
            'faint_T': ('K', 'band temperature fitted in the faint mean'),
            'faint_B': ('R', 'total band brightness in the faint mean (removed from the template)'),
            'faint_det': ('1', 'band detection significance in the faint mean')}
    for k_, (u_, ln) in diag.items():
        data[f'ref_{k_}'] = ('za', out[k_], D(u_, ln))
    data['check_chi2'] = ('za', chk_chi2, D('1', 'reduced chi2 of the bright mean with the smoothed mapping'))
    data['check_B'] = ('za', chk_B, D('R', 'total band brightness of the bright mean with the smoothed mapping'))
    res = ar.Dataset(
        data,
        coords={'za': ('za', za, dict(units='degrees', long_name='Zenith Angle',
                                      description=f'centre of each {a.zabinsize} deg bin (mean of {nbin} L1C za rows)')),
                'wavelength': ('wavelength', wl, dict(units='nm', long_name='wavelength in air')),
                'temperature': ('temperature', temps, dict(units='K', long_name='rotational temperature grid')),
                'line': ('line', np.arange(len(lam)))},
        attrs=dict(
            Description='HMSAO N2+ Meinel (2,0) band reference (line list, line shape, wavelength mapping, '
                        'background template)',
            date=a.date, window=WIN, zabinsize=a.zabinsize, zasmooth=a.zasmooth, lam0=nb.LAM0, A_band=nb.A_BAND,
            fit_range=np.array(a.fit_range), masks=np.array(a.masks, float), window_range=np.array(a.window_range),
            pgo_file=Path(a.pgo).name, pgo_sha1=nb.file_sha1(a.pgo), lsf_reference=lsf_fn.name,
            night_mean_delta=delta_n, night_mean_scale=scale_n, night_mean_T=gn.T,
            nframes=len(best), frame_tstamps=ts[night[best]].astype(float), faint_frames=len(faint),
            night_sza=a.night_sza,
            model='per za: B * sum_i S_i(T) L(lambda - c_i) + a*template + c + b*(lambda - lambda_m); '
                  'c_i = lam0 + scale*(lambda_i,air - lam0) + delta; L = 7774 two-Gaussian shape x width; '
                  'sum_i S_i = 1 over the whole band, so B is the total band brightness',
            FileCreationDate=datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'), git_commit=git_rev()))
    res.to_netcdf(outfn)
    print(f'wrote {outfn} [{perf_counter() - t0:.0f} s]')
    return outfn


if __name__ == '__main__':
    _run(parser().parse_args())
