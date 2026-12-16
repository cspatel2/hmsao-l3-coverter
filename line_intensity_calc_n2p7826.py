"""Band brightness, rotational temperature and column of the N₂⁺ Meinel (2,0) band (782-786 nm), night only.

Calculation only: no file I/O. `hmsao_l3_converter.py` loads the data (7774 L1C window, shared with the O I
777.4 nm triplet) and the reference file (make_aux_n2p7826.py) and writes the output under the tag '7826'.

Per frame and za bin, on the fit range of the reference (782.3-786.3 nm; lines that are not N₂⁺ masked):

  model = B · P_T(λ) + a·Tpl(λ) + c + b·(λ − λ_m)

  P_T   = Σ_i S_i(T) L(λ − c_i): PGOPHER (2,0) line strengths at rotational temperature T, normalised to 1 over the
          WHOLE band (so B is the total band brightness, also the part outside the window), on the instrument
          wavelength scale (c_i = λ0 + scale·(λ_i − λ0) + delta) with the instrument line shape L of the za bin
          (n2p_band.py; all per za from the reference, delta moved by one offset per day)
  Tpl   = background template of the reference (faint night frames, band removed)

B, a, c, b enter linearly and are integrated out exactly (flat priors); T has a flat prior on 50-1200 K. The
result is the marginal posterior an MCMC over (T, B, a, c, b) would sample, computed on a 1 K grid
(n2p_band.posterior). Reported: posterior median and 16-84 % interval of T; posterior mean and sd of B.
Band not detected (< det_threshold σ): T is fixed at the night's temperature (same-day night mean, or the
reference) and only B is fitted (`fixed_T` = 1, temperature NaN), so a missing band reads 0 ± σ.

Column: N = 4π·B / A, A = 4.058e4 s⁻¹ (A²Π v=2 -> X²Σ v=0): the slant column of N₂⁺(A²Π, v=2) emitting the band.

Brightness units: L1C intensity units × nm (photons/s.cm2.sr); 1 R = 1e6/4π = 7.96e4 of these.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import annoray as ar
import numpy as np
from scipy.optimize import minimize_scalar

import n2p_band as nb
from twilight import FloatArray, _fill_nan, line_chi2_limit

NAME = 'n2p7826'
WINDOWS = ('7774',)
NIGHT_ONLY = True
AUX = 'n2pref'                       # make_aux_n2p7826.py output
AUX_BUILDER = 'make_aux_n2p7826'
NEEDS_NIGHT_MEAN = True              # same-day night mean: wavelength offset and temperature of the night
TAG = '7826'


def tags(win: str) -> list[str]:
    return [TAG]


@dataclass
class Options:
    det_threshold: float = 5.0          # band detection (σ) needed to fit T; below: T fixed at the night value
    line_chi2_max: float = 5.0          # χ²_red above this sets quality bit 16
    line_shape_tol: float = 0.02        # bit 16 limit grows as line_chi2_max + (line_shape_tol·SNR)²
    day_min_det: float = 15.0           # night-mean band must be this significant (per za) to set the day's values
    day_shift_range: float = 0.04       # nm, search range of the day's wavelength offset
    t_step: float = 1.0                 # K, posterior grid
    save_spectra: bool = False


@dataclass
class Setup:
    win: str
    wl: FloatArray                      # full data grid
    za: FloatArray
    sl: slice                           # data pixels of the fit range
    fit: np.ndarray                     # (n_sl,) bool: used pixels within sl (masks excluded)
    temps: FloatArray                   # (nT,) K
    P: np.ndarray                       # (nz, nT, n_sl) float32 band profiles per unit total band brightness [1/nm]
    Tpl: np.ndarray                     # (nz, n_sl) background template
    T_fixed: float = np.nan             # K, temperature used where the band is not detected
    day_shift: float = 0.0              # nm, this day's offset from the reference
    fit_range: tuple[float, float] = (782.3, 786.3)
    masks: tuple = ()
    A_band: float = nb.A_BAND
    attrs: dict = field(default_factory=dict)

    @property
    def dwl(self) -> float:
        return float(np.mean(np.diff(self.wl)))

    @property
    def wls(self) -> FloatArray:
        return self.wl[self.sl]


def wavelength_range(ref: ar.Dataset) -> tuple[float, float]:
    return tuple(float(x) for x in np.atleast_1d(ref.attrs['window_range']))


def _shapes(ref: ar.Dataset, kmap: np.ndarray, shift: float = 0.0) -> list[nb.Shape]:
    return [nb.Shape(sigma1=float(ref.lsf_sigma1.values[r]), sep=float(ref.lsf_sep.values[r]),
                     sigma2=float(ref.lsf_sigma2.values[r]), frac2=float(ref.lsf_frac2.values[r]),
                     width=float(ref.width.values[r]), delta=float(ref.delta.values[r]) + shift,
                     scale=float(ref.scale.values[r])) for r in kmap]


def _bg_cols(st: Setup, k: int, m: np.ndarray) -> list[np.ndarray]:
    return [st.Tpl[k]] + nb.linear_bg(st.wls, m)


def setup(ref: ar.Dataset, wl: FloatArray, za: FloatArray, win: str, night: FloatArray | None = None,
          night_noise: FloatArray | None = None) -> Setup:
    """Reference on the data grid. With the same-day night mean (band ≥ day_min_det σ in at least a third of the
    za bins): one wavelength offset for the day (χ² summed over those bins) and the night's temperature
    (median over those bins of the posterior median); otherwise the reference values."""
    A = ref.attrs
    if str(A['window']) != win:
        raise ValueError(f'N2+ reference is for window {A["window"]}, not {win}')
    rz = ref.za.values
    kmap = np.array([int(np.argmin(np.abs(rz - z))) for z in za])
    if np.max(np.abs(rz[kmap] - za)) > 0.5 * float(A['zabinsize']):
        raise ValueError('data za bins do not line up with the N2+ reference za bins')
    fr = tuple(float(x) for x in A['fit_range'])
    idx = np.where((wl >= fr[0]) & (wl <= fr[1]))[0]
    sl = slice(int(idx[0]), int(idx[-1]) + 1)
    wls = wl[sl]
    mk = np.atleast_1d(A['masks']).astype(float)
    masks = tuple((float(mk[i]), float(mk[i + 1])) for i in range(0, len(mk), 2))
    fit = np.ones(len(wls), bool)
    for lo, hi in masks:
        fit &= ~((wls >= lo) & (wls <= hi))
    rw = ref.wavelength.values
    Tpl = np.array([_fill_nan(wls, np.interp(wls, rw, ref.background.values[r], left=np.nan, right=np.nan))
                    for r in kmap])
    lam, S, temps = ref.line_wavelength.values, ref.line_strength.values, ref.temperature.values

    def profiles(shift, every=1):
        return np.array([nb.band_profiles(wls, lam, S[::every], sh) for sh in _shapes(ref, kmap, shift)])

    st = Setup(win=win, wl=wl, za=za, sl=sl, fit=fit, temps=temps, P=profiles(0.0).astype(np.float32), Tpl=Tpl,
               fit_range=fr, masks=masks)
    T_ref = float(np.nanmedian(ref.ref_T.values))
    st.T_fixed = T_ref
    source = 'reference (night mean not used)'
    if night is not None and night_noise is not None:
        opts = Options()
        yN, sN = night[:, sl], night_noise[:, sl]

        def post(k, P, temps_):
            m = fit & np.isfinite(yN[k]) & np.isfinite(sN[k])
            return nb.posterior(yN[k], sN[k], m, P, _bg_cols(st, k, m), temps_, st.dwl)
        first = [post(k, st.P[k].astype(float), temps) for k in range(len(za))]
        clear = [k for k, g in enumerate(first) if g.ok and g.det_sigma >= opts.day_min_det]
        if len(clear) >= max(3, len(za) // 3):
            tc = temps[::2]

            def chi(shift):
                Ps = profiles(shift, every=2)
                return sum(post(k, Ps[k], tc).chi2 for k in clear)
            st.day_shift = float(minimize_scalar(chi, bounds=(-opts.day_shift_range, opts.day_shift_range),
                                                 method='bounded', options=dict(xatol=2e-4)).x)
            st.P = profiles(st.day_shift).astype(np.float32)
            Tn = []
            for k in clear:
                tf, Pf = nb.fine_profiles(st.P[k].astype(float), temps, opts.t_step)
                g = post(k, Pf, tf)
                if g.ok and not g.T_at_edge:
                    Tn.append(g.T_med)
            if Tn:
                st.T_fixed = float(np.median(Tn))
            source = f'same-day night mean ({len(clear)} za bins with the band >= {opts.day_min_det:g} sigma)'
        else:
            source = f'reference (band clear in only {len(clear)} za bins of the night mean)'
    # band fraction with the line centres on the instrument scale of the central za bin (as the fitted pixels)
    shc = _shapes(ref, kmap[[int(np.argmin(np.abs(za)))]], st.day_shift)[0]
    frac_fixed = float(nb.band_fraction(lam, nb.strengths_at(S, temps, st.T_fixed), *fr, shc)[0])
    fr_tab = {int(t): float(nb.band_fraction(lam, nb.strengths_at(S, temps, t), *fr, shc)[0])
              for t in (150, 200, 300, 500, 1000)}
    st.attrs = dict(
        reference_date=str(A['date']), reference_git_commit=str(A.get('git_commit', '')),
        pgo_file=str(A.get('pgo_file', '')), pgo_sha1=str(A.get('pgo_sha1', '')), A_band=float(A['A_band']),
        fit_range=np.asarray(fr), masks=np.asarray(mk), lsf_reference=str(A.get('lsf_reference', '')),
        band_model='PGOPHER (2,0) lines (strengths sum 1 over the whole band) at rotational temperature T, '
                   'instrument line shape = 7774 two-Gaussian shape x width, wavelength mapping delta/scale per za '
                   '(reference) + one offset per day; background = a*template + const + slope',
        day_offset_and_T_source=source, day_shift_nm=float(st.day_shift), T_fixed_K=float(st.T_fixed),
        band_fraction_note=(f'Fraction of the band (PGOPHER line strength) with line centres in {fr[0]:.1f}-'
                            f'{fr[1]:.1f} nm: {frac_fixed:.3f} at the night temperature {st.T_fixed:.0f} K; '
                            + ', '.join(f'{v:.3f} at {t} K' for t, v in fr_tab.items())
                            + '. The total band brightness (<tag>) includes the part outside the window, taken '
                              'from the band model at the fitted (or fixed) T. Table per T and za: '
                              'band_fraction_n2p7826.py.'),
        band_fraction_at_T_fixed=frac_fixed)
    return st


# --------------------------------------------------------------------------- single frame
@dataclass
class FrameResult:
    post: nb.Posterior
    T_used: float
    bg: FloatArray              # fitted background on the fit-range pixels (st.wls)
    band: FloatArray            # fitted band on st.wls
    values: dict


def _solve_at(y, s, m, Prow, bgc):
    X = np.column_stack([Prow] + bgc)
    w = 1.0 / s[m]
    coef, *_ = np.linalg.lstsq(X[m] * w[:, None], y[m] * w, rcond=None)
    return coef, X


def process_frame(y: FloatArray, s: FloatArray, c: FloatArray | None, st: Setup, k: int,
                  opts: Options | None = None) -> FrameResult | None:
    """All steps for one spectrum (full data grid). None if the spectrum is unusable."""
    opts = opts or Options()
    y, s = y[st.sl], s[st.sl]
    m = st.fit & np.isfinite(y) & np.isfinite(s) & (s > 0) & np.isfinite(st.Tpl[k])
    if m.sum() < 0.7 * st.fit.sum():
        return None
    bgc = _bg_cols(st, k, m)
    tf, Pf = nb.fine_profiles(st.P[k].astype(float), st.temps, opts.t_step)
    g = nb.posterior(y, s, m, Pf, bgc, tf, st.dwl)
    if not g.ok:
        return None
    v = {}
    fixed = g.det_sigma < opts.det_threshold
    if fixed:
        i = int(np.argmin(np.abs(tf - st.T_fixed)))
        gf = nb.posterior(y, s, m, Pf[i:i + 1], bgc, tf[i:i + 1], st.dwl)
        B, Berr, W, Werr, chi2, T_used, i_used = gf.B, gf.B_err, gf.W, gf.W_err, gf.chi2, float(tf[i]), i
        v.update(temperature=np.nan, temperature_err=np.nan, temperature_lo=np.nan, temperature_hi=np.nan)
        dof = int(m.sum()) - 4
    else:
        B, Berr, W, Werr, chi2, T_used, i_used = g.B, g.B_err, g.W, g.W_err, g.chi2, g.T_med, g.i_mode
        v.update(temperature=g.T_med, temperature_err=0.5 * (g.T_hi - g.T_lo), temperature_lo=g.T_lo,
                 temperature_hi=g.T_hi)
        dof = int(m.sum()) - 5
    coef, X = _solve_at(y, s, m, Pf[i_used], bgc)
    band = coef[0] * Pf[i_used]
    bg = X[:, 1:] @ coef[1:]
    chi2_red = chi2 / max(dof, 1)
    infl = np.sqrt(max(chi2_red, 1.0))
    v.update(brightness=B, err=Berr, total_err=Berr * infl, window_brightness=W, window_brightness_err=Werr * infl,
             column=4 * np.pi * B / st.A_band, column_err=4 * np.pi * Berr * infl / st.A_band,
             det_sigma=g.det_sigma, fixed_T=int(fixed), chi2=chi2_red, bg_scale=float(coef[1]))
    em = y - bg
    v.update(window_sum=float(np.nansum(em[m]) * st.dwl),
             window_sum_err=float(np.sqrt(np.nansum(s[m] ** 2)) * st.dwl * infl))
    if c is not None:
        cc = c[st.sl]
        with np.errstate(invalid='ignore', divide='ignore'):
            r = np.abs(cc / y)
        wgt = np.abs(band[m])
        cal_rel = float(np.nansum(r[m] * wgt) / np.nansum(wgt)) if np.nansum(wgt) > 0 else np.nan
        v['cal_err'] = abs(B) * cal_rel
    q = 0
    if not fixed and g.T_at_edge:
        q |= 8
    if chi2_red > line_chi2_limit(B, Berr, opts.line_chi2_max, opts.line_shape_tol):
        q |= 16
    v['quality'] = q
    return FrameResult(post=g, T_used=T_used, bg=bg, band=band, values=v)


# --------------------------------------------------------------------------- whole arrays
# key -> attrs; dims (tstamp, za). units 'B' = brightness units (filled in by the converter); {placeholders} from
# attr_context(setup, opts). 'dtype' is the stored type (default float32).
_MODEL = ('fit on {fit_lo}-{fit_hi} nm (masked: {masks}): B*P_T + a*template + c + b*(lambda - lambda_m); P_T = '
          'PGOPHER N2+ (2,0) band at rotational temperature T with strengths normalised to 1 over the WHOLE band, '
          'instrument line shape and wavelength mapping per za from the reference ({ref_date}); B, a, c, b '
          'integrated out analytically (flat priors), T flat prior 50-1200 K: exact marginal posterior on a '
          '{t_step:g} K grid')
OUTPUTS: dict[str, dict] = {
    'brightness': dict(units='B', long_name='N2+ Meinel (2,0) total band brightness',
                       description='posterior mean of B, the brightness of the WHOLE (2,0) band (also outside the '
                                   'window, from the band model at T). ' + _MODEL + '. Band below {det_threshold} '
                                   'sigma: T fixed at T_fixed_K (fixed_T = 1). Negative values allowed.'),
    'total_err': dict(units='B', long_name='total 1-sigma error of a single value',
                      description='err * sqrt(max(chi2, 1)). Calibration (cal_err) NOT included.'),
    'err': dict(units='B', long_name='1-sigma error (posterior sd)',
                description='posterior standard deviation of B: L1C noise, background terms and the T uncertainty '
                            '(B moves with T through the band fraction outside the window)'),
    'cal_err': dict(units='B', long_name='calibration 1-sigma error',
                    description='|B| * r, r = band-weighted mean of |cal_err/intensity| over the fitted pixels. Fully '
                                'correlated in time and za.'),
    'window_brightness': dict(units='B', long_name='band brightness on the fitted pixels',
                              description='posterior mean of B * integral of P_T over the fitted pixels: the part of '
                                          'the band actually observed (much less dependent on T than B); compare '
                                          'with window_sum'),
    'window_brightness_err': dict(units='B', long_name='1-sigma error of window_brightness',
                                  description='posterior sd * sqrt(max(chi2, 1))'),
    'column': dict(units='cm-2', long_name='slant column of emitting N2+(A2Pi, v=2)',
                   description='4*pi*B / A, A = {A_band:.4g} s-1 (Einstein A of the (2,0) band); B in photons/s.cm2.sr'),
    'column_err': dict(units='cm-2', long_name='1-sigma error of column', description='4*pi*total_err / A'),
    'temperature': dict(units='K', long_name='N2+ rotational temperature',
                        description='posterior median of T (flat prior 50-1200 K). NaN where fixed_T = 1'),
    'temperature_err': dict(units='K', long_name='1-sigma error of temperature',
                            description='half of the 15.9-84.1 % posterior interval (statistical only; the line '
                                        'list and line shape add systematic errors)'),
    'temperature_lo': dict(units='K', long_name='15.9 % point of the T posterior'),
    'temperature_hi': dict(units='K', long_name='84.1 % point of the T posterior'),
    'det_sigma': dict(units='1', long_name='band detection significance',
                      description='Gaussian-equivalent sigma of the chi2 improvement of the band fit over the '
                                  'background alone (2 extra parameters: B, T); sign = sign of B'),
    'fixed_T': dict(units='1', long_name='temperature fixed', dtype='int8', flag_values=[0, 1],
                    flag_meanings='T_fitted T_fixed',
                    description='1: band below {det_threshold} sigma, B fitted at T = T_fixed_K (attribute)'),
    'chi2': dict(units='1', long_name='reduced chi2 of the fit', description='at the most probable T (or T_fixed)'),
    'window_sum': dict(units='B', long_name='window sum (cross-check)',
                       description='sum of (data - fitted background) * dlambda over the fitted pixels; no band model'),
    'window_sum_err': dict(units='B', long_name='1-sigma error of window_sum',
                           description='sqrt(sum(noise^2)) * dlambda * sqrt(max(chi2, 1)); background uncertainty not included'),
    'bg_scale': dict(units='1', long_name='background-template scale a',
                     description='a in the fit: background structure relative to the reference faint-night mean'),
    'quality': dict(units='1', long_name='quality flags (bitmask)', dtype='int16',
                    flag_masks=[2, 8, 16], flag_meanings='fit_failed T_at_prior_edge chi2_high',
                    description='0 = clean. 2: fit failed (no value; e.g. too few valid pixels); 8: T posterior '
                                '16-84 % interval reaches the end of the 50-1200 K prior; 16: chi2 > {line_chi2_max} + ({line_shape_tol}*SNR)^2, SNR = |brightness|/err'),
}
SPECTRA = {
    'emission': dict(units='I', long_name='emission spectrum', description='data - fitted background (fit range)'),
    'line_model': dict(units='I', long_name='fitted band model', description='B * P_T (fit range)'),
}


def attr_context(st: Setup, opts: Options) -> dict:
    ctx = {k: getattr(opts, k) for k in opts.__dataclass_fields__}
    ctx.update(fit_lo=f'{st.fit_range[0]:.2f}', fit_hi=f'{st.fit_range[1]:.2f}',
               masks=', '.join(f'{a:.2f}-{b:.2f}' for a, b in st.masks) or 'none',
               ref_date=st.attrs.get('reference_date', '?'), A_band=st.A_band)
    return ctx


def calc(wl: FloatArray, I: FloatArray, S: FloatArray, C: FloatArray | None, sza: FloatArray, za: FloatArray,
         st: Setup, opts: Options | None = None) -> dict[str, FloatArray]:
    """process_frame over (tstamp, za). I, S, C: (nt, nz, nw) za-binned (full data grid). Night frames only."""
    opts = opts or Options()
    nt, nz, nw = I.shape
    out = {k: np.full((nt, nz), np.nan) for k in OUTPUTS}
    out['quality'] = np.zeros((nt, nz), dtype=np.int16)
    out['fixed_T'] = np.zeros((nt, nz), dtype=np.int8)
    spec = {k: np.full((nt, nz, nw), np.nan) for k in SPECTRA} if opts.save_spectra else {}
    for t in range(nt):
        for k in range(nz):
            r = process_frame(I[t, k], S[t, k], None if C is None else C[t, k], st, k, opts)
            if r is None:
                out['quality'][t, k] |= 2
                continue
            for key, val in r.values.items():
                if key in out:
                    out[key][t, k] = val
            if spec:
                spec['emission'][t, k, st.sl] = I[t, k, st.sl] - r.bg
                spec['line_model'][t, k, st.sl] = r.band
    out.update(spec)
    return out
