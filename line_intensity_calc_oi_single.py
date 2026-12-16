"""Line intensity of a single O I line (630.0 or 557.7 nm), twilight and night.

Calculation only: no file I/O. `hmsao_l3_converter.py` loads the data and the template and writes the
output; plots call the single-frame step functions directly.

Per frame and za bin:
  1. extract_emission : background (a + bΔλ)·B(λ-δ) + c from the day template B, fitted outside the line
                        and telluric masks; emission = data - background (twilight.fit_background).
                        At night a -> 0 and this is a flat background.
  2. fit_line         : main brightness. Two Gaussians (core + second component) + constant, with the
                        second component TIED to the core: offset = d·σ1, σ2 = k·σ1, where (d, k) are this
                        za bin's ratios from the template day (template file, same for all data). Free per
                        frame: centre, σ1 (the whole shape can broaden, e.g. in aurora), both areas (the
                        tail strength can change). Weak/absent lines (< 3σ or at a bound) fall back to the
                        template-day shape with one area (twilight.fit_two_gaussians).
     fit_gauss        : one free Gaussian + constant. Not run by the converter (plots / comparisons only).
  3. window sum       : cross-check: emission summed over the line mask (model-free).
  4. errors           : random (L1C noise), background model (fit covariance, correlated), template
                        dayglow systematic (a·e_day_sys·L), calibration (cal_err, fully correlated).

Why tied two Gaussians (20251116 tests): a single Gaussian is biased by ±10% along the slit (the
instrument line has a red tail and its shape changes with za); a fully free two-Gaussian fit reads
+3% high at SNR 24 and +9% at SNR 12; the tied fit is unbiased to ~1-2% from SNR 6 to 120, also for a
line 30% broader with a stronger tail. A fixed template-day shape would read -24% low on such a line.

Brightness units: L1C intensity units × nm (photons/s.cm2.sr); 1 R = 1e6/4π = 7.96e4 of these.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import annoray as ar
import numpy as np

from twilight import (BgFit, FloatArray, GaussFit, LineFit, _fill_nan, attr_to_masks, exclude_mask, fit_background,
                      fit_gaussians, fit_two_gaussians, line_chi2_limit)

NAME = 'oi_single'
WINDOWS = ('6300', '5577')
NIGHT_ONLY = False          # twilight extraction is possible
AUX = 'template'            # the converter passes the day template (make_aux_oi_single.py) as `aux`
AUX_BUILDER = 'make_aux_oi_single'   # module that builds the aux file (build(date, win, ...))
NEEDS_NIGHT_MEAN = True     # the converter passes this day's mean night spectrum (wavelength offset only)


def tags(win: str) -> list[str]:
    """Output variable prefixes for this window (L2 convention: the window name)."""
    return [win]


@dataclass
class Options:
    bg_max_shift: float = 0.02          # nm, template-to-frame shift bound
    chi2_max: float = 2.0               # background-fit χ² above this sets quality bit 1
    line_max_shift: float = 0.03        # nm, line centre bound around the expected centre
    sigma_range: tuple[float, float] = (0.5, 2.5)   # core σ bounds, × the template-day core σ
    fit_margin: float = 0.10            # nm added each side of the line mask for the line fits
    det_threshold: float = 3.0          # `detected` if the detection significance ≥ this
    sys_frac: float = 0.5               # quality bit 4 if the unconstrained dayglow error is > this of the total ...
    scale_sig_min: float = 3.0          # ... and the template scale a is at least this many σ from 0
    line_chi2_max: float = 5.0          # line-fit χ² above this sets quality bit 16 (shape not matched, e.g. bright aurora)
    line_shape_tol: float = 0.02        # bit 16 limit grows as line_chi2_max + (line_shape_tol·SNR)²
    save_spectra: bool = False


@dataclass
class Setup:
    """Everything the fit needs, on the data wavelength grid, per data za bin."""
    win: str
    wl: FloatArray
    za: FloatArray
    window: tuple[float, float]
    line_mask: tuple[float, float]
    telluric: list[tuple[float, float]]
    B: FloatArray               # (nz, nw) template
    sB: FloatArray              # (nz, nw) template noise
    L: FloatArray               # (nz, nw) template-day night line profile, unit area (dayglow pattern)
    e_day_sys: FloatArray       # (nz,) template dayglow systematic
    unconstrained: FloatArray   # (nz,) bool, template dayglow alignment hit its bound
    shape: FloatArray           # (nz, 5) template-day two-Gaussian shape (centre, σ1, sep, σ2, frac2), centre
                                #         moved by this day's wavelength offset
    day_shift: FloatArray       # (nz,) this day's line-centre offset from the template day [nm]
    attrs: dict = field(default_factory=dict)

    @property
    def dwl(self) -> float:
        return float(np.mean(np.diff(self.wl)))

    @property
    def in_line(self):
        return (self.wl >= self.line_mask[0]) & (self.wl <= self.line_mask[1])

    def fit_pixels(self, margin: float) -> np.ndarray:
        lo, hi = self.line_mask[0] - margin, self.line_mask[1] + margin
        return (self.wl >= lo) & (self.wl <= hi) & ~exclude_mask(self.wl, self.telluric)

    def tie(self, k: int) -> tuple[float, float]:
        c, s1, sep, s2, _ = self.shape[k]
        return sep / s1, s2 / s1


def wavelength_range(tpl: ar.Dataset) -> tuple[float, float]:
    return tuple(float(x) for x in np.atleast_1d(tpl.attrs['window_range']))


def _bounds(st: Setup, k: int, opts: Options):
    c, s1, sep, s2, _ = st.shape[k]
    lo = [c - opts.line_max_shift, s1 * opts.sigma_range[0], 0.0, 0.0]
    hi = [c + opts.line_max_shift, s1 * opts.sigma_range[1], 1.0, 1.0]     # entries 3-4 unused when tied
    return [c, s1, sep, s2], lo, hi


def setup(tpl: ar.Dataset, wl: FloatArray, za: FloatArray, win: str,
          night: FloatArray | None = None, night_noise: FloatArray | None = None) -> Setup:
    """Put the template on the data grid (nearest template za bin for each data za bin).

    `night`: (nz, nw) mean night spectrum of the SAME day, used ONLY for this day's wavelength offset of
    the line (the calibration moves by a few pm between days). The line shape always comes from the
    template file, so it is the same for all data.
    `night_noise` is accepted for a uniform interface and not used.
    """
    A = tpl.attrs
    if str(A['window']) != win:
        raise ValueError(f'template is for window {A["window"]}, not {win}')
    if 'line2g_centre' not in tpl.data_vars:
        raise ValueError('template has no two-Gaussian line shape: rebuild it with the current make_aux_oi_single.py')
    tz, tw = tpl.za.values, tpl.wavelength.values
    kmap = np.array([int(np.argmin(np.abs(tz - z))) for z in za])
    zab = float(A['zabinsize'])
    if np.max(np.abs(tz[kmap] - za)) > 0.5 * zab:
        raise ValueError('data za bins do not line up with the template za bins')

    def grid(var):
        return np.array([np.interp(wl, tw, tpl[var].values[k], left=np.nan, right=np.nan) for k in kmap])

    shape = np.column_stack([tpl[v].values[kmap] for v in
                             ('line2g_centre', 'line2g_sigma1', 'line2g_sep', 'line2g_sigma2', 'line2g_frac2')])
    st = Setup(
        win=win, wl=wl, za=za, window=wavelength_range(tpl),
        line_mask=tuple(float(x) for x in np.atleast_1d(A['line_mask'])),
        telluric=attr_to_masks(A.get('telluric_mask', [])),
        B=np.array([_fill_nan(wl, b) for b in grid('template')]), sB=np.nan_to_num(grid('template_noise')),
        L=np.nan_to_num(grid('lsf')), e_day_sys=tpl.e_day_sys.values[kmap],
        unconstrained=tpl.shift_at_bound.values[kmap] > 0, shape=shape, day_shift=np.zeros(len(za)),
    )
    # this day's wavelength offset: tied fit (free centre and σ1) to the same-day night mean, per za
    if night is not None:
        m = st.fit_pixels(Options.fit_margin)
        opts = Options()
        for k in range(len(za)):
            if not np.all(np.isfinite(shape[k])) or not np.isfinite(night[k][m]).all():
                continue
            p0, lo, hi = _bounds(st, k, opts)
            g = fit_two_gaussians(wl, night[k], np.ones_like(wl), m, p0, lo, hi, fixed_below=None, tied=st.tie(k))
            if g.ok and not g.at_bound:
                st.day_shift[k] = g.params[0] - shape[k, 0]
        st.shape[:, 0] += st.day_shift
    st.attrs = dict(template_date=str(A['date']), template_zabinsize=zab, line_mask=np.asarray(st.line_mask),
                    telluric_mask=np.asarray(A.get('telluric_mask', np.zeros(0)), dtype=float),
                    window_range=np.asarray(st.window), template_git_commit=str(A.get('git_commit', '')),
                    line_model='two Gaussians, second tied to the core (sep = d*sigma1, sigma2 = k*sigma1; '
                               'd, k per za from the template); free centre, sigma1 and both areas',
                    wavelength_offset_source='same-day night mean' if night is not None else 'none (0)',
                    median_day_shift_nm=float(np.median(st.day_shift)),
                    template_sigma1_nm=np.asarray(st.shape[:, 1], dtype=float))
    return st


# --------------------------------------------------------------------------- single-frame steps
def extract_emission(y: FloatArray, s: FloatArray, st: Setup, k: int, opts: Options) -> tuple[BgFit, FloatArray]:
    """Step 1: background fit + subtraction. Returns (BgFit, dayglow error pattern a·e_day_sys·L)."""
    f = fit_background(st.wl, y, s, st.B[k], st.sB[k], line_mask=st.line_mask, fit_range=st.window,
                       max_shift=opts.bg_max_shift, exclude=st.telluric)
    dayglow = abs(f.a) * st.e_day_sys[k] * st.L[k] if f.ok else np.full_like(st.wl, np.nan)
    return f, dayglow


def fit_line(em: FloatArray, noise: FloatArray, st: Setup, k: int, opts: Options) -> LineFit:
    """Step 2: main brightness, tied two-Gaussian + constant (line mask ± margin, telluric pixels left out)."""
    p0, lo, hi = _bounds(st, k, opts)
    return fit_two_gaussians(st.wl, em, noise, st.fit_pixels(opts.fit_margin), p0, lo, hi, fixed=st.shape[k],
                             fixed_below=opts.det_threshold, tied=st.tie(k))


def fit_gauss(em: FloatArray, noise: FloatArray, st: Setup, k: int, opts: Options) -> GaussFit:
    """One free Gaussian + constant on the same pixels (plots and model comparisons; not saved to L3)."""
    c, s1 = st.shape[k, :2]
    return fit_gaussians(st.wl, em, noise, st.fit_pixels(opts.fit_margin), [c], s1,
                         max_shift=opts.line_max_shift, sigma_range=opts.sigma_range, fixed_below=None)


@dataclass
class FrameResult:
    bg: BgFit
    dayglow: FloatArray         # per-pixel template-dayglow error pattern
    line: LineFit               # main (tied two-Gaussian)
    cal_rel: float              # relative calibration error of the emission in the line mask
    values: dict                # the scalar outputs (keys of OUTPUTS)


def _errors(gain: FloatArray, bg: BgFit, dayglow: FloatArray, noise: FloatArray) -> tuple[float, float, float]:
    """(random, bg-model, dayglow) errors of the linear functional Σ gain·emission."""
    g = np.where(np.isfinite(gain), gain, 0.0)
    rnd = float(np.sqrt(np.nansum((g * noise) ** 2)))
    return rnd, bg.propagated_err(g), float(abs(np.nansum(g * dayglow)))


def process_frame(y: FloatArray, s: FloatArray, c: FloatArray | None, st: Setup, k: int,
                  opts: Options | None = None) -> FrameResult | None:
    """All steps for one spectrum (one tstamp, one za bin). None if the spectrum is unusable."""
    opts = opts or Options()
    if np.isfinite(y).sum() < 20 or not np.isfinite(st.B[k]).any() or not np.all(np.isfinite(st.shape[k])):
        return None
    bg, dayglow = extract_emission(y, s, st, k, opts)
    if not bg.ok:
        return None
    em, noise = bg.emission, bg.noise
    line = fit_line(em, noise, st, k, opts)
    inl = st.in_line & np.isfinite(em)

    # calibration: cal_err = |I|·k_err/k, the template shares the calibration -> δem = (k_err/k)·em
    if c is not None:
        with np.errstate(invalid='ignore', divide='ignore'):
            r = np.abs(c / y)
        w = np.abs(em[inl])
        cal_rel = float(np.nansum(r[inl] * w) / np.nansum(w)) if np.nansum(w) > 0 else np.nan
    else:
        cal_rel = np.nan

    infl = max(bg.chi2_red, 1.0)
    v = dict(bg_chi2=bg.chi2_red, bg_scale=bg.a)

    gw = np.where(inl, st.dwl, 0.0)
    w_rnd, w_bg, w_sys = _errors(gw, bg, dayglow, noise)
    v.update(window_sum=float(np.nansum(em[inl]) * st.dwl),
             window_sum_err=float(np.sqrt((w_rnd ** 2 + w_bg ** 2) * infl + w_sys ** 2)))

    if line.ok:
        b_rnd, b_bg, b_sys = _errors(line.gain, bg, dayglow, noise)
        tot = np.sqrt((b_rnd ** 2 + b_bg ** 2) * infl + b_sys ** 2)
        c0, s1, sep, s2 = line.params
        v.update(brightness=line.total, err=b_rnd, bg_err=b_bg, sys_err=b_sys, total_err=float(tot),
                 cal_err=abs(line.total) * cal_rel, det_sigma=line.det_sigma,
                 fixed_shape=int(line.fixed_shape), chi2=line.chi2_red, centre=c0, width=s1)
    q = 0
    if bg.chi2_red > opts.chi2_max:
        q |= 1
    if not line.ok:
        q |= 2
    elif (st.unconstrained[k] and abs(bg.a) >= opts.scale_sig_min * np.sqrt(max(bg.cov[0, 0], 0.0))
          and v['sys_err'] > opts.sys_frac * np.sqrt((v['err'] ** 2 + v['bg_err'] ** 2) * infl + v['sys_err'] ** 2)):
        q |= 4
    if line.ok and line.at_bound and not line.fixed_shape:
        q |= 8
    if line.ok and line.chi2_red > line_chi2_limit(line.total, b_rnd, opts.line_chi2_max, opts.line_shape_tol):
        q |= 16
    v['quality'] = q
    return FrameResult(bg=bg, dayglow=dayglow, line=line, cal_rel=cal_rel, values=v)


# --------------------------------------------------------------------------- whole arrays
# key -> attrs; dims are (tstamp, za). units 'B' = brightness units (filled in by the converter). Text in
# {braces} is filled from `attr_context(setup, opts)`, so descriptions always state the values actually used.
# 'dtype' is the stored type (popped by the converter); default float32.
_B_MODEL = ('emission E(λ) = data − background; line model on the line mask ± {fit_margin} nm (telluric pixels '
            'excluded): A1·G(λ; c, σ1) + A2·G(λ; c + d·σ1, k·σ1) + const, G = unit-area Gaussian, d and k fixed '
            'per za from the template day ({template_date}), c, σ1, A1, A2, const free')
OUTPUTS: dict[str, dict] = {
    'brightness': dict(units='B', long_name='line brightness',
                       description='B = A1 + A2 (area of the tied two-Gaussian line model). ' + _B_MODEL + '. '
                                   'Weak/absent line (det_sigma < {det_threshold}) or fit at a bound: one area '
                                   'with the template-day shape (see fixed_shape). Negative values allowed.'),
    'total_err': dict(units='B', long_name='total 1-sigma error of a single value',
                      description='sqrt((err^2 + bg_err^2) * max(bg_chi2, 1) + sys_err^2). Calibration (cal_err) '
                                  'NOT included.',
                      comment='when averaging use the parts: err averages down, bg_err and sys_err only partly '
                              '(correlated), cal_err not at all (fully correlated)'),
    'err': dict(units='B', long_name='random 1-sigma error',
                description='L1C noise (+ template noise scaled by bg_scale) propagated through the line fit: '
                            'sqrt(sum_i (g_i * noise_i)^2), g = linear response of B to the emission spectrum'),
    'bg_err': dict(units='B', long_name='background-model 1-sigma error',
                   description='sqrt(v^T C v), v = J^T g, J = d(background)/d(a, b, c, shift), C = background-fit '
                               'covariance: how well the line-free pixels fix the background under the line'),
    'sys_err': dict(units='B', long_name='template dayglow systematic 1-sigma error',
                    description='|sum_i g_i * |a| * e_day_sys * L_i|: uncertainty of the O I dayglow removed from '
                                'the template day, scaled by the template scale a (bg_scale); L = line shape, '
                                'e_day_sys from the template file'),
    'cal_err': dict(units='B', long_name='calibration 1-sigma error',
                    description='|B| * r, r = sum(|cal_err/intensity| * |E|) / sum(|E|) over the line mask '
                                '(L1C cal_err). Fully correlated in time and za: add linearly when averaging.'),
    'det_sigma': dict(units='1', long_name='line detection significance',
                      description='Gaussian-equivalent sigma (two-sided) of the chi2 improvement of the line fit '
                                  'over a constant: delta_chi2 with 4 extra parameters; sign = sign of B. '
                                  'Detected if >= {det_threshold}.'),
    'fixed_shape': dict(units='1', long_name='fixed-shape fallback used', dtype='int8',
                        flag_values=[0, 1], flag_meanings='free_shape fixed_template_shape',
                        description='1: B is the single area of the template-day line shape (free fit below '
                                    '{det_threshold} sigma or at a bound); centre and width are then the template values'),
    'chi2': dict(units='1', long_name='reduced chi2 of the line fit',
                 description='sum(((E - model)/noise)^2) / (N_pixels - N_parameters), line mask ± {fit_margin} nm'),
    'centre': dict(units='nm', long_name='line centre',
                   description='fitted centre c of the core Gaussian (air wavelength, L1C wavelength scale)'),
    'width': dict(units='nm', long_name='line width',
                  description='fitted sigma1 of the core Gaussian; the template-day value per za is in the file '
                              'attribute <tag>_template_sigma1_nm'),
    'window_sum': dict(units='B', long_name='window sum (model-free cross-check)',
                       description='sum of E(λ)·Δλ over the line mask {line_mask_lo}-{line_mask_hi} nm '
                                   '(all pixels in the mask; no line model)'),
    'window_sum_err': dict(units='B', long_name='total 1-sigma error of window_sum',
                           description='same terms and formula as total_err; calibration not included'),
    'bg_chi2': dict(units='1', long_name='reduced chi2 of the background fit',
                    description='background = (a + b·(λ - λ0))·T(λ - shift) + c, T = day template; fitted on '
                                'pixels outside the line mask and telluric masks; chi2 / (N - 4)'),
    'bg_scale': dict(units='1', long_name='template scale a',
                     description='a in the background model (see bg_chi2): solar spectrum relative to the template '
                                 'day ({template_date}); ~0 at night'),
    'quality': dict(units='1', long_name='quality flags (bitmask)', dtype='int16',
                    flag_masks=[1, 2, 4, 8, 16],
                    flag_meanings='bg_chi2_high fit_failed dayglow_dominates line_fit_at_bound line_chi2_high',
                    description='0 = clean. 1: bg_chi2 > {chi2_max}; 2: fit failed (no value); 4: unconstrained '
                                'template dayglow (sys_err) > {sys_frac} of the total error and |a| >= '
                                '{scale_sig_min} sigma; 8: line centre or width at a fit bound; 16: line chi2 > '
                                '{line_chi2_max} + ({line_shape_tol}*SNR)^2, SNR = |brightness|/err (line shape not '
                                'matched beyond {line_shape_tol}, e.g. very bright aurora)'),
}


def attr_context(st: Setup, opts: Options) -> dict:
    """Values substituted into the OUTPUTS descriptions."""
    ctx = {k: getattr(opts, k) for k in opts.__dataclass_fields__}
    ctx.update(line_mask_lo=f'{st.line_mask[0]:.2f}', line_mask_hi=f'{st.line_mask[1]:.2f}',
               template_date=st.attrs.get('template_date', '?'))
    return ctx


SPECTRA = {   # only with save_spectra; dims (tstamp, za, wavelength)
    'emission': dict(units='I', long_name='emission spectrum', description='E = data - fitted background'),
    'noise': dict(units='I', long_name='random 1-sigma per pixel',
                  description='sqrt(noise_L1C^2 + (a * template_noise)^2)'),
    'bg_model_err': dict(units='I', long_name='background-model 1-sigma per pixel',
                         description='from the background-fit covariance; correlated across wavelength'),
    'dayglow_err': dict(units='I', long_name='template dayglow systematic per pixel',
                        description='|a| * e_day_sys * L(λ); fully correlated across wavelength'),
    'line_model': dict(units='I', long_name='fitted line model',
                       description='tied two-Gaussian + constant (see brightness)'),
}


def calc(wl: FloatArray, I: FloatArray, S: FloatArray, C: FloatArray | None, sza: FloatArray, za: FloatArray,
         st: Setup, opts: Options | None = None) -> dict[str, FloatArray]:
    """Run process_frame over (tstamp, za). I, S, C: (nt, nz, nw) za-binned intensity, noise, cal_err.

    Returns {key: array (nt, nz)} for every key in OUTPUTS, plus (nt, nz, nw) arrays for SPECTRA if
    opts.save_spectra. Frames are assumed already selected by the converter's SZA rules.
    """
    opts = opts or Options()
    nt, nz, nw = I.shape
    out = {k: np.full((nt, nz), np.nan) for k in OUTPUTS}
    out['quality'] = np.zeros((nt, nz), dtype=np.int16)
    out['fixed_shape'] = np.zeros((nt, nz), dtype=np.int8)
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
                spec['emission'][t, k] = r.bg.emission
                spec['noise'][t, k] = r.bg.noise
                spec['bg_model_err'][t, k] = r.bg.bg_sigma
                spec['dayglow_err'][t, k] = r.dayglow
                spec['line_model'][t, k] = r.line.model
    out.update(spec)
    return out
