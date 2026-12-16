#!/usr/bin/env python
"""Extract twilight emission spectra for one day and window, using a template from make_aux_oi_single.py.

For every frame with SZA in [--sza-min, --sza-max) and every za bin of the template:
    bg = (a + bΔλ)·B(λ-δ) + c   fitted on the window, excluding the line mask and the telluric masks
    emission = data - bg        (no line shape assumed; fit Gaussian/Voigt downstream)

Errors, per pixel (kept separate; combine as needed downstream):
  noise          random: sqrt(σ_data² + (a·σ_B)²)
  bg_model_err   background-model uncertainty from the fit covariance (correlated across λ)
  dayglow_err    template systematic: a·e_day_sys·L_template(λ)  (dayglow left in / taken out of the template;
                 correlated across λ, grows with the template scale a, i.e. toward the sun)
Per (tstamp, za) quick-look over the line mask:
  line_sum, line_sum_noise, line_sum_bg_err, line_sum_dayglow_err, line_sum_snr
  line_sum_snr = line_sum / sqrt( (noise² + bg_err²)·max(χ²,1) + dayglow_err² )
  chi2 (background fit), a, b, c, shift, n_fit
  quality bits: 1 = χ² > --chi2-max, 2 = fit failed, 4 = template dayglow unconstrained (alignment at bound)

Example:
  python extract_twilight.py --date 20251116 --win 6300 --template templates/1deg/hmsaov2_template_20260301_6300.nc
"""
from __future__ import annotations

import argparse
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import annoray as ar
import numpy as np

from twilight import (_bin_rows, attr_to_masks, binned_za, fit_background, load_template, open_l1c,
                      solar_zenith_angle, za_nbin)

HERE = Path(__file__).resolve().parent


def git_rev() -> str:
    try:
        return subprocess.check_output(['git', '-C', str(HERE), 'rev-parse', '--short', 'HEAD'],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return 'unknown'


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--date', required=True)
    p.add_argument('--win', required=True)
    p.add_argument('--template', required=True)
    p.add_argument('--l1cdir', default='~/local_data/hmsao-v2/l1c')
    p.add_argument('--outdir', default='~/local_data/hmsao-v2/l3_twilight')
    p.add_argument('--sza-min', type=float, default=0.0)
    p.add_argument('--sza-max', type=float, default=110.0, help='include a little night for continuity')
    p.add_argument('--chi2-max', type=float, default=2.0, help='quality bit 1 above this background-fit χ²')
    p.add_argument('--max-shift', type=float, default=0.02, help='nm, template-to-frame shift bound')
    p.add_argument('--chunk', type=int, default=40, help='frames read at a time')
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args()

    tpl = load_template(args.template)
    TA = tpl.attrs
    if str(TA['window']) != args.win:
        raise SystemExit(f'template is for window {TA["window"]}, not {args.win}')
    window = tuple(float(x) for x in np.atleast_1d(TA['window_range']))
    line_mask = tuple(float(x) for x in np.atleast_1d(TA['line_mask']))
    tel = attr_to_masks(TA.get('telluric_mask', []))
    zabinsize = float(TA['zabinsize'])

    outdir = Path(args.outdir).expanduser()
    outdir.mkdir(parents=True, exist_ok=True)
    outfn = outdir / f'hmsaov2_l3tw_{args.date}_{args.win}.nc'
    if outfn.exists() and not args.overwrite:
        raise SystemExit(f'{outfn} exists; use --overwrite')

    ds = open_l1c(args.l1cdir, args.date, args.win, slice(*window))
    wl = ds.wavelength.values
    dwl = float(np.mean(np.diff(wl)))
    nbin = za_nbin(ds, zabinsize)
    za = binned_za(ds, nbin)
    tz = tpl.za.values
    kmap = np.array([int(np.argmin(np.abs(tz - z))) for z in za])          # data bin -> template bin
    if np.max(np.abs(tz[kmap] - za)) > 0.5 * zabinsize:
        print('warning: data za bins do not line up with the template bins')

    sza_all = solar_zenith_angle(ds.tstamp.values)
    tidx = np.where((sza_all >= args.sza_min) & (sza_all < args.sza_max))[0]
    nt, nz, nw = len(tidx), len(za), len(wl)
    print(f'{args.date} {args.win}: {nt} frames (SZA {args.sza_min}-{args.sza_max}), {nz} za bins of {zabinsize}°, '
          f'{nw} λ; telluric masks: {", ".join(f"{a:.3f}-{b:.3f}" for a, b in tel) or "none"}')

    # template quantities on the data wavelength grid, per data za bin
    def on_grid(var, k):
        return np.interp(wl, tpl.wavelength.values, tpl[var].values[k], left=np.nan, right=np.nan)

    B = np.array([on_grid('template', k) for k in kmap])
    sB = np.array([on_grid('template_noise', k) for k in kmap])
    Lt = np.nan_to_num(np.array([on_grid('lsf', k) for k in kmap]))
    esys = tpl.e_day_sys.values[kmap]
    unconstrained = tpl.shift_at_bound.values[kmap] > 0

    inmask = (wl >= line_mask[0]) & (wl <= line_mask[1])
    shp3, shp2 = (nt, nz, nw), (nt, nz)
    E, N, BE, DE = (np.full(shp3, np.nan) for _ in range(4))
    q2 = {k: np.full(shp2, np.nan) for k in ('a', 'b', 'c', 'shift', 'chi2', 'n_fit')}
    quality = np.zeros(shp2, dtype=np.int16)

    for s in range(0, nt, args.chunk):
        sub = ds.isel(tstamp=tidx[s:s + args.chunk])
        I, S = _bin_rows(sub.intensity.values, sub.noise.values, nbin)
        for j in range(I.shape[0]):
            t = s + j
            for k in range(nz):
                y, sy = I[j, k], S[j, k]
                if np.isfinite(y).sum() < 20 or not np.isfinite(B[k]).any():
                    quality[t, k] |= 2
                    continue
                f = fit_background(wl, y, sy, B[k], sB[k], line_mask=line_mask, fit_range=window,
                                   max_shift=args.max_shift, exclude=tel)
                if not f.ok:
                    quality[t, k] |= 2
                    continue
                E[t, k], N[t, k], BE[t, k] = f.emission, f.noise, f.bg_sigma
                DE[t, k] = abs(f.a) * esys[k] * Lt[k]
                q2['a'][t, k], q2['b'][t, k], q2['c'][t, k] = f.a, f.b, f.c
                q2['shift'][t, k], q2['chi2'][t, k], q2['n_fit'][t, k] = f.shift, f.chi2_red, f.n_fit
                if f.chi2_red > args.chi2_max:
                    quality[t, k] |= 1
                if unconstrained[k]:
                    quality[t, k] |= 4
        print(f'  {min(s + args.chunk, nt)}/{nt} frames')

    # quick-look sums over the line mask
    ls = np.nansum(E[..., inmask], -1) * dwl
    ls_n = np.sqrt(np.nansum(N[..., inmask] ** 2, -1)) * dwl
    ls_b = np.nansum(BE[..., inmask], -1) * dwl                 # correlated -> linear
    ls_d = np.nansum(DE[..., inmask], -1) * dwl                 # correlated -> linear
    infl = np.maximum(np.nan_to_num(q2['chi2'], nan=1.0), 1.0)
    ls_tot = np.sqrt((ls_n ** 2 + ls_b ** 2) * infl + ls_d ** 2)
    failed = (quality & 2) > 0
    for arr in (ls, ls_n, ls_b, ls_d, ls_tot):
        arr[failed] = np.nan

    units = ds.intensity.attrs.get('units', '')
    d3, d2 = ('tstamp', 'za', 'wavelength'), ('tstamp', 'za')
    U = dict(units=units)
    UN = dict(units=f'{units} nm')
    out = ar.Dataset(
        {
            'emission': (d3, E, dict(long_name='data minus fitted background', **U)),
            'noise': (d3, N, dict(long_name='random 1-sigma per pixel', **U)),
            'bg_model_err': (d3, BE, dict(long_name='background-model 1-sigma (correlated across wavelength)', **U)),
            'dayglow_err': (d3, DE, dict(long_name='template dayglow systematic a*e_day_sys*L (correlated)', **U)),
            'line_sum': (d2, ls, dict(long_name='emission summed over the line mask', **UN)),
            'line_sum_noise': (d2, ls_n, UN),
            'line_sum_bg_err': (d2, ls_b, UN),
            'line_sum_dayglow_err': (d2, ls_d, UN),
            'line_sum_snr': (d2, ls / ls_tot, dict(long_name='line_sum / total 1-sigma (random and bg inflated by sqrt(max(chi2,1)))')),
            'chi2': (d2, q2['chi2'], dict(long_name='reduced chi2 of the background fit (non-masked pixels)')),
            'a': (d2, q2['a'], dict(long_name='template scale')),
            'b': (d2, q2['b'], dict(long_name='template scale slope', units='1/nm')),
            'c': (d2, q2['c'], dict(long_name='additive offset', **U)),
            'shift': (d2, q2['shift'], dict(long_name='template-to-frame shift', units='nm')),
            'n_fit': (d2, q2['n_fit'], dict(long_name='pixels in the background fit')),
            'quality': (d2, quality, dict(long_name='bits: 1 chi2>chi2_max, 2 fit failed, 4 template dayglow unconstrained')),
            'sza': ('tstamp', sza_all[tidx], dict(units='deg', long_name='solar zenith angle')),
            'exposure': ('tstamp', ds.exposure.values[tidx], dict(units='s')),
        },
        coords={'tstamp': ds.tstamp.values[tidx], 'za': za, 'wavelength': wl},
        attrs=dict(
            date=args.date, window=args.win, window_range=np.asarray(window), line_mask=np.asarray(line_mask),
            telluric_mask=np.asarray(TA.get('telluric_mask', np.zeros(0)), dtype=float),
            zabinsize=zabinsize, chi2_max=args.chi2_max, max_shift=args.max_shift,
            template=str(Path(args.template).name), template_date=str(TA['date']),
            template_git_commit=str(TA.get('git_commit', '')),
            l1cdir=str(Path(args.l1cdir).expanduser()), git_commit=git_rev(),
            created=datetime.now(timezone.utc).isoformat(timespec='seconds'),
            method='bg = (a + b*dwl)*B(wl-shift) + c fitted outside line and telluric masks; emission = data - bg',
        ),
    )
    out.to_netcdf(outfn)
    print(f'wrote {outfn}')

    # summary by SZA
    edges = [86, 88, 90, 92, 94, 96, 100, 108, 110]
    sz = sza_all[tidx]
    print(f'\n{"SZA":>9} | {"frames":>6} | {"median χ²":>9} | {"median SNR":>10} | {"good (q=0) %":>12} | {"dayglow err / total %":>21}')
    for a_, b_ in zip(edges[:-1], edges[1:]):
        m = (sz >= a_) & (sz < b_)
        if not m.any():
            continue
        frac = 100 * np.nanmedian((ls_d / ls_tot)[m])
        print(f'{a_:4d}-{b_:<4d} | {m.sum():6d} | {np.nanmedian(q2["chi2"][m]):9.2f} | {np.nanmedian((ls / ls_tot)[m]):10.1f} | '
              f'{100 * np.mean(quality[m] == 0):12.0f} | {frac:21.0f}')


if __name__ == '__main__':
    main()
