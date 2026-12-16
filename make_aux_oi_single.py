#!/usr/bin/env python
"""Auxiliary file for line_intensity_calc_oi_single.py (6300, 5577): build a background (scattered-sunlight) template for twilight extraction from one day of L1C.

Steps:
  0. telluric masks   : from the whole-slit mean spectra on this day, find absorption that deepens as
                        the sun gets lower (twilight.detect_telluric). One mask list per window.
Then per za bin:
  1. day spectrum D   : mean of frames within `--dsza` deg of that day's minimum SZA
                        (or an explicit --tstart/--tend window)
  2. line profile L   : mean of night frames (SZA > --night-sza), linear bg removed, unit area
  3. dayglow removal  : fit D = (a+bΔλ)·(Ref⊗L)(λ-δ) + c + e_day·L with the telluric masks excluded
                        (the reference has no atmosphere); Ref⊗L uses the night line as the instrument LSF
  4. template B       : D - e_day·L

e_day systematic (e_day_sys): the formal error scaled by √max(χ²,1), combined with the change in
e_day between the masked and unmasked fits. If the reference shift sits at its bound the alignment
failed and e_day is unconstrained: e_day_sys is set to at least |e_day| and shift_at_bound = 1.

Output (one netCDF per date/window), dims (za, wavelength) unless noted:
  template, template_noise   cleaned background B and its 1-σ (random)
  day, day_noise             raw time-averaged day spectrum D
  lsf                        line profile L of the template day [1/nm]
  line2g_*                   two-Gaussian night-line shape per za: family 'wing' (far red tail) or 'near'
                             (close shoulder) with one switch point along the slit, each side smoothed in za
  ref_conv                   fitted (a+bΔλ)·Ref⊗L + c (diagnostic)
  e_day, e_day_err, e_day_sys, e_day_nomask       dayglow removed from D (dims: za)
  fit_chi2, fit_shift, fit_scale, shift_at_bound  cleaning-fit diagnostics (dims: za)
  telluric_growth            detection signal (dims: wavelength)
attrs: date, window, line_mask, telluric_mask (flat lo,hi,...), SZA ranges, frame counts, reference, git commit.

Example:
  python make_aux_oi_single.py --date 20260301 --win 6300
"""
from __future__ import annotations

import argparse
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import annoray as ar
import numpy as np

from n2p_band import robust_quad
from twilight import (binned_za, clean_template, detect_telluric, exclude_mask, fit_two_gaussians, line_profile,
                      load_reference, masks_to_attr, mean_frames, open_l1c, solar_zenith_angle, za_nbin)

HERE = Path(__file__).resolve().parent

# wavelength window, nominal line centre and line mask [nm] per filter window
WINDOWS = {
    '6300': dict(wl=(629.5, 631.0), centre=630.03, line=(629.93, 630.19)),   # widened: red tail to ~630.18 (20251116)
    '5577': dict(wl=(557.2, 558.4), centre=557.73, line=(557.62, 557.93)),   # widened: red wing to 557.93 in bright aurora (20251116)
}


def git_rev() -> str:
    try:
        return subprocess.check_output(['git', '-C', str(HERE), 'rev-parse', '--short', 'HEAD'],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return 'unknown'


KIND = 'template'                # file kind read by the converter (feature AUX)


def aux_filename(date: str, win: str) -> str:
    return f'hmsaov2_{KIND}_{date}_{win}.nc'


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--date', required=True, help='YYYYMMDD of the template day')
    p.add_argument('--win', default='6300', choices=WINDOWS)
    p.add_argument('--l1cdir', default='~/local_data/hmsao-v2/l1c')
    p.add_argument('--ref', default=str(HERE / 'solar_spectra_air.nc'), help='high-res solar reference (wavelength, irradiance)')
    p.add_argument('--outdir', default=str(HERE / 'templates' / '1deg'))
    p.add_argument('--zabinsize', type=float, default=1.0, help='deg')
    p.add_argument('--dsza', type=float, default=1.0, help='use day frames within this many deg of the minimum SZA')
    p.add_argument('--tstart', help='ISO UTC time; overrides --dsza selection together with --tend')
    p.add_argument('--tend')
    p.add_argument('--night-sza', type=float, default=108.0, help='frames with SZA above this build the line profile')
    p.add_argument('--line-halfwidth', type=float, default=0.12, help='nm, half-width of the line profile window')
    p.add_argument('--max-shift', type=float, default=0.05, help='nm, max instrument-vs-reference wavelength shift')
    p.add_argument('--det-groups', default='auto',
                   help="SZA groups for telluric detection, 'lo,hi;lo,hi;...' in increasing SZA, or 'auto' "
                        "(three 2° groups from min SZA+6° up to 91°), or 'none' for no masks")
    p.add_argument('--det-prom', type=float, default=5.0, help='telluric detection threshold [σ of growth noise]')
    p.add_argument('--location', type=float, nargs=2, default=(67.8, 20.4), help='lat lon [deg]')
    p.add_argument('--overwrite', action='store_true')
    return p


def build(date: str, win: str, **kw) -> Path:
    """Build the template from Python (the converter calls this); keyword names as the CLI options
    with '-' -> '_' (l1cdir, outdir, zabinsize, location, overwrite, ...). Returns the file written."""
    args = parser().parse_args(['--date', date, '--win', win])
    for k, v in kw.items():
        if not hasattr(args, k):
            raise TypeError(f'unknown option {k}')
        setattr(args, k, v)
    return _run(args)


def main() -> None:
    _run(parser().parse_args())


def _run(args: argparse.Namespace) -> Path:
    w = WINDOWS[args.win]
    outdir = Path(args.outdir).expanduser()
    outdir.mkdir(parents=True, exist_ok=True)
    outfn = outdir / f'hmsaov2_template_{args.date}_{args.win}.nc'
    if outfn.exists() and not args.overwrite:
        raise FileExistsError(f'{outfn} exists; use --overwrite')

    ds = open_l1c(args.l1cdir, args.date, args.win, slice(*w['wl']))
    tstamp = ds.tstamp.values
    sza = solar_zenith_angle(tstamp, lat=args.location[0], lon=args.location[1])
    nbin = za_nbin(ds, args.zabinsize)
    wl = ds.wavelength.values

    # ---- day frames
    if args.tstart or args.tend:
        if not (args.tstart and args.tend):
            raise ValueError('give both --tstart and --tend')
        t0 = datetime.fromisoformat(args.tstart).replace(tzinfo=timezone.utc).timestamp()
        t1 = datetime.fromisoformat(args.tend).replace(tzinfo=timezone.utc).timestamp()
        dmask = (tstamp >= t0) & (tstamp <= t1)
        selection = f'tstamp {args.tstart} .. {args.tend} UTC'
    else:
        dmask = sza <= np.nanmin(sza) + args.dsza
        selection = f'SZA <= min(SZA) + {args.dsza} deg'
    nmask = sza > args.night_sza
    if dmask.sum() == 0:
        raise ValueError('no day frames selected')
    if nmask.sum() == 0:
        raise ValueError(f'no night frames with SZA > {args.night_sza} on {args.date}')
    print(f'day frames: {dmask.sum()}  (SZA {sza[dmask].min():.2f}-{sza[dmask].max():.2f})   night frames: {nmask.sum()}')

    # ---- 0. telluric masks from whole-slit means
    nrows = len(ds.za.values)
    tel_masks, growth, groups_used = [], np.full(len(wl), np.nan), []
    if args.det_groups != 'none':
        if args.det_groups == 'auto':
            s0 = float(np.nanmin(sza)) + 6.0
            groups = [(s0, s0 + 2.0), (0.5 * (s0 + 89.0), 0.5 * (s0 + 89.0) + 2.0), (89.0, 91.0)]
        else:
            groups = [tuple(float(x) for x in g.split(',')) for g in args.det_groups.split(';')]
        specs = []
        for g in groups:
            idx = np.where((sza >= g[0]) & (sza < g[1]))[0]
            if len(idx) >= 3:
                specs.append(mean_frames(ds, idx, nrows)[0][0])
                groups_used.append(g)
            else:
                print(f'  detection group SZA {g[0]:.1f}-{g[1]:.1f}: {len(idx)} frames, skipped')
        if len(specs) >= 2:
            base = mean_frames(ds, np.where(dmask)[0], nrows)[0][0]
            tel_masks, info = detect_telluric(wl, base, specs, w['line'], prom=args.det_prom)
            growth = info['growth']
            print(f'telluric detection, groups {[f"{a:.1f}-{b:.1f}" for a, b in groups_used]}, '
                  f'threshold {100 * info["threshold"]:.3f} %: {len(tel_masks)} masks')
            for (a, b), c in zip(tel_masks, info['centres']):
                print(f'  {a:.3f}-{b:.3f} nm')
        else:
            print('telluric detection skipped: fewer than 2 usable SZA groups')

    # ---- per za bin
    dayI, dayS = mean_frames(ds, np.where(dmask)[0], nbin)
    nightI, nightS = mean_frames(ds, np.where(nmask)[0], nbin)
    ref_wl, ref_f = load_reference(args.ref)
    za = binned_za(ds, nbin)
    nza, nwl = len(za), len(wl)
    out = {k: np.full((nza, nwl), np.nan) for k in ('template', 'template_noise', 'lsf', 'ref_conv')}
    diag = {k: np.full(nza, np.nan) for k in ('e_day', 'e_day_err', 'e_day_sys', 'e_day_nomask',
                                               'fit_chi2', 'fit_shift', 'fit_scale', 'shift_at_bound')}
    fits = {f: {k: np.full(nza, np.nan) for k in ('centre', 'sigma1', 'sep', 'sigma2', 'frac2', 'chi2')}
            for f in ('wing', 'near')}
    lm = w['line']
    m2g = (wl >= lm[0] - 0.10) & (wl <= lm[1] + 0.10) & ~exclude_mask(wl, tel_masks)

    for i in range(nza):
        D, sD, N, sN = dayI[i], dayS[i], nightI[i], nightS[i]
        if np.isfinite(D).sum() < 20 or np.isfinite(N).sum() < 20:
            continue
        L = line_profile(wl, N, line_halfwidth=args.line_halfwidth, centre_guess=w['centre'])
        B, fit = clean_template(wl, D, sD, L, ref_wl, ref_f, max_shift=args.max_shift, exclude=tel_masks)
        _, fit0 = clean_template(wl, D, sD, L, ref_wl, ref_f, max_shift=args.max_shift)
        at_bound = abs(fit.shift) >= 0.98 * args.max_shift
        esys = np.hypot(fit.sigma_I * np.sqrt(max(fit.chi2_red, 1.0)), fit.I - fit0.I)
        if at_bound:
            esys = max(esys, abs(fit.I))
        out['template'][i] = B
        out['template_noise'][i] = np.sqrt(sD ** 2 + (fit.sigma_I * L) ** 2)
        out['lsf'][i] = L
        out['ref_conv'][i] = fit.bg
        diag['e_day'][i], diag['e_day_err'][i], diag['e_day_sys'][i] = fit.I, fit.sigma_I, esys
        diag['e_day_nomask'][i] = fit0.I
        diag['fit_chi2'][i], diag['fit_shift'][i], diag['fit_scale'][i] = fit.chi2_red, fit.shift, fit.a
        diag['shift_at_bound'][i] = float(at_bound)
        # two-Gaussian line shape of the night line (full red tail; L above is cut at ±line_halfwidth)
        inl = (wl >= lm[0]) & (wl <= lm[1]) & np.isfinite(N)
        m2w = m2g & np.isfinite(N) & np.isfinite(sN) & (sN > 0)   # noise-weighted (the wings count for the area)
        c0 = float(wl[inl][np.argmax(N[inl])])
        # identifiable reference shape: amplitudes ≥ 0, second Gaussian ≥ 15 pm away and ≥ 15 pm wide.
        # Two families of solutions exist and an unconstrained fit flips between them along the slit:
        #   'wing': second Gaussian ≥ 2 σ1 to the red (the far red tail);
        #   'near': second Gaussian within 1.5 σ1 (core asymmetry, no far tail).
        # Both are fitted here; below, one switch point along the slit separates the two.
        g0 = fit_two_gaussians(wl, N, sN, m2w, [c0, 0.025, 0.05, 0.04],
                               [c0 - 0.03, 0.006, 0.015, 0.015], [c0 + 0.03, 0.08, 0.15, 0.12],
                               fixed_below=None, nonneg=True)
        s1u = float(g0.params[1]) if g0.ok else 0.03
        fam = {'wing': ([c0, s1u, 2.5 * s1u, 1.5 * s1u], [c0 - 0.03, 0.006, max(0.015, 2.0 * s1u), 0.015],
                        [c0 + 0.03, 0.08, 0.20, 0.15]),
               'near': ([c0, s1u, 0.8 * s1u, 0.6 * s1u], [c0 - 0.03, 0.006, 0.015, 0.015],
                        [c0 + 0.03, 0.08, max(0.02, 1.5 * s1u), 0.12])}
        for name, (p0, lo2, hi2) in fam.items():
            p0 = list(np.clip(p0, np.array(lo2) + 1e-6, np.array(hi2) - 1e-6))
            g = fit_two_gaussians(wl, N, sN, m2w, p0, lo2, hi2, fixed_below=None, nonneg=True)
            if g.ok:
                fits[name]['centre'][i], fits[name]['sigma1'][i], fits[name]['sep'][i], fits[name]['sigma2'][i] = g.params
                fits[name]['frac2'][i], fits[name]['chi2'][i] = g.frac2, g.chi2_red

    # family per za: the line shape changes character along the slit (far red wing at one end, close shoulder
    # at the other). One switch point is chosen (least total log χ² penalty), and each side is smoothed
    # separately along za (robust quadratics in za of d = sep/σ1, k = σ2/σ1, σ1, frac2 and the centre).
    with np.errstate(invalid='ignore', divide='ignore'):
        lr = np.log(fits['wing']['chi2'] / fits['near']['chi2'])
    lr0 = np.nan_to_num(lr)
    best = None
    for s in range(nza + 1):
        for lo_fam in ('wing', 'near'):
            fam_k = np.where(np.arange(nza) < s, lo_fam, 'near' if lo_fam == 'wing' else 'wing')
            cost = np.sum(np.where(fam_k == 'wing', np.maximum(lr0, 0), np.maximum(-lr0, 0)))
            if best is None or cost < best[0] - 1e-12:
                best = (cost, fam_k)
    family = best[1]
    raw = {v: np.where(family == 'wing', fits['wing'][v], fits['near'][v]) for v in fits['wing']}
    shape = {v: np.full(nza, np.nan) for v in ('centre', 'sigma1', 'sep', 'sigma2', 'frac2')}
    used = np.zeros(nza, bool)
    for fam in ('wing', 'near'):
        seg = family == fam
        if not seg.any():
            continue
        good = seg & np.isfinite(raw['sigma1']) & (raw['frac2'] > 0.01)
        d_s, kd = robust_quad(za, raw['sep'] / raw['sigma1'], good)
        k_s, kk = robust_quad(za, raw['sigma2'] / raw['sigma1'], good)
        s1_s, _ = robust_quad(za, raw['sigma1'], good)
        f2_s, _ = robust_quad(za, raw['frac2'], good)
        c_s, _ = robust_quad(za, raw['centre'], good)
        shape['centre'][seg], shape['sigma1'][seg] = c_s[seg], s1_s[seg]
        shape['sep'][seg], shape['sigma2'][seg] = (d_s * s1_s)[seg], (k_s * s1_s)[seg]
        shape['frac2'][seg] = np.clip(f2_s, 0.0, 0.5)[seg]
        used |= kd & kk
        print(f'line shape, family {fam!r}: za {za[seg].min():+.1f} to {za[seg].max():+.1f} ({seg.sum()} bins, '
              f'{int((kd & kk).sum())} used); d {np.nanmin(d_s[seg]):.2f}-{np.nanmax(d_s[seg]):.2f}, '
              f'k {np.nanmin(k_s[seg]):.2f}-{np.nanmax(k_s[seg]):.2f}, frac2 {np.nanmin(f2_s[seg]):.3f}-'
              f'{np.nanmax(f2_s[seg]):.3f}, σ1 {np.nanmin(s1_s[seg]) * 1e3:.1f}-{np.nanmax(s1_s[seg]) * 1e3:.1f} pm')
    shape['chi2'] = raw['chi2']
    fam_code = (family == 'near').astype('int8')

    units = ds.intensity.attrs.get('units', '')
    dims = ('za', 'wavelength')
    ze = dict(units=f'{units} nm')
    res = ar.Dataset(
        {
            'template': (dims, out['template'], dict(units=units, long_name='background template B = D - e_day*L')),
            'template_noise': (dims, out['template_noise'], dict(units=units)),
            'day': (dims, dayI, dict(units=units, long_name='time-averaged day spectrum D')),
            'day_noise': (dims, dayS, dict(units=units)),
            'lsf': (dims, out['lsf'], dict(units='1/nm', long_name='night line profile (instrument LSF), unit area')),
            'ref_conv': (dims, out['ref_conv'], dict(units=units, long_name='fitted (a+b*dwl)*Ref(x)L + c')),
            'e_day': ('za', diag['e_day'], dict(long_name='dayglow line removed from D (telluric-masked fit)', **ze)),
            'e_day_err': ('za', diag['e_day_err'], dict(long_name='formal 1-sigma', **ze)),
            'e_day_sys': ('za', diag['e_day_sys'], dict(long_name='systematic 1-sigma used downstream', **ze)),
            'e_day_nomask': ('za', diag['e_day_nomask'], dict(long_name='e_day without telluric masks', **ze)),
            'fit_chi2': ('za', diag['fit_chi2'], dict(long_name='reduced chi2 of cleaning fit')),
            'fit_shift': ('za', diag['fit_shift'], dict(units='nm', long_name='reference-to-instrument shift')),
            'fit_scale': ('za', diag['fit_scale'], dict(long_name='reference scale a')),
            'shift_at_bound': ('za', diag['shift_at_bound'], dict(long_name='1 if reference alignment hit --max-shift')),
            'telluric_growth': ('wavelength', growth, dict(long_name='ratio change between lowest and highest detection SZA group')),
            'line2g_centre': ('za', shape['centre'], dict(units='nm', long_name='night line, two-Gaussian fit: core centre')),
            'line2g_sigma1': ('za', shape['sigma1'], dict(units='nm', long_name='core Gaussian sigma')),
            'line2g_sep': ('za', shape['sep'], dict(units='nm', long_name='offset of the second (red) Gaussian from the core')),
            'line2g_sigma2': ('za', shape['sigma2'], dict(units='nm', long_name='second Gaussian sigma')),
            'line2g_frac2': ('za', shape['frac2'], dict(long_name='area fraction of the second Gaussian')),
            'line2g_chi2': ('za', shape['chi2'], dict(long_name='reduced chi2 of the two-Gaussian fit (night-mean noise)')),
            **{f'line2g_{v}_raw': ('za', raw[v], dict(units='1' if v == 'frac2' else 'nm',
                                                      long_name=f'{v} of the chosen family, per za before smoothing'))
               for v in ('centre', 'sigma1', 'sep', 'sigma2', 'frac2')},
            'line2g_chi2_wing': ('za', fits['wing']['chi2'], dict(long_name='reduced chi2, family wing (sep >= 2 sigma1)')),
            'line2g_chi2_near': ('za', fits['near']['chi2'], dict(long_name='reduced chi2, family near (sep <= 1.5 sigma1)')),
            'line2g_used_in_smoothing': ('za', used.astype('int8'), dict(long_name='1 if used for the quadratics')),
            'line2g_family': ('za', fam_code, dict(long_name='two-Gaussian family', flag_values=[0, 1],
                                                    flag_meanings='wing near',
                                                    description='wing: second Gaussian >= 2 sigma1 to the red; near: '
                                                                'within 1.5 sigma1. One switch point along the slit.')),
        },
        coords={'za': za, 'wavelength': wl},
        attrs=dict(
            date=args.date, window=args.win,
            window_range=np.asarray(w['wl'], dtype=float), line_mask=np.asarray(w['line'], dtype=float),
            telluric_mask=masks_to_attr(tel_masks),
            telluric_groups=masks_to_attr(groups_used), telluric_det_prom=args.det_prom,
            day_selection=selection,
            day_sza_min=float(sza[dmask].min()), day_sza_max=float(sza[dmask].max()),
            n_day_frames=int(dmask.sum()), n_night_frames=int(nmask.sum()), night_sza_min=args.night_sza,
            zabinsize=args.zabinsize, line_halfwidth=args.line_halfwidth, max_shift=args.max_shift,
            line2g_model='family per za (line2g_family, one switch point), each family smoothed along za (robust '
                'quadratics in za of d=sep/sigma1, k=sigma2/sigma1, sigma1, frac2, centre); raw values in line2g_*_raw',
            reference=str(Path(args.ref).name), l1cdir=str(Path(args.l1cdir).expanduser()),
            git_commit=git_rev(), created=datetime.now(timezone.utc).isoformat(timespec='seconds'),
        ),
    )
    res.to_netcdf(outfn)
    print(f'wrote {outfn}')
    good = np.isfinite(diag['e_day'])
    print(f'za bins: {good.sum()}/{nza}   median e_day = {np.nanmedian(diag["e_day"]):.3g} '
          f'(no mask {np.nanmedian(diag["e_day_nomask"]):.3g})   median e_day_sys = {np.nanmedian(diag["e_day_sys"]):.3g}   '
          f'median chi2 = {np.nanmedian(diag["fit_chi2"]):.0f}   shift at bound: {int(np.nansum(diag["shift_at_bound"]))} bins')
    return outfn


if __name__ == '__main__':
    main()
