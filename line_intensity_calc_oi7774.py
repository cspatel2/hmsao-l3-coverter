"""Line intensity of the O I 777.4 nm triplet (777.194, 777.417, 777.539 nm), night only.

Calculation only: no file I/O. `hmsao_l3_converter.py` loads the data and the reference file
(make_aux_oi7774.py) and writes the output; plots call the single-frame functions directly.

Per frame and za bin, one joint fit on 776.6-778.4 nm (the ~778.1 nm nightglow line left out):

  model = A1·P1(λ) + A2·P2(λ) + a·T(λ) + c + b·(λ - λ0)

  P1 = Σ_j w_j G(λ; c_j, σ1)            core of the triplet, unit area
  P2 = Σ_j w_j G(λ; c_j + d·σ1, k·σ1)   second Gaussian of each line (the instrument tail), unit area
  c_j = centre + s·(λ_j - λ_1)          λ_j NIST air wavelengths, s = spacing scale (instrument dispersion
                                        near the detector edge; ~0.96), w_j = 7:5:3 (statistical weights)
  T   = background template (faint night frames of the reference day, triplet removed)

Fixed per za bin from the reference: d, k (smoothed along the slit), s. Moved per day: centre (wavelength
offset) and s, from the same-day night mean when it shows the triplet clearly. Free per frame: centre,
σ1, A1, A2, a, c, b. Brightness B = A1 + A2. Weak/absent triplet (< det_threshold σ or fit at a bound):
B from the reference shape with one area (`fixed_shape`), so a missing line reads 0 ± σ.

Why this model (20251116 tests on the mean of the 60 brightest frames):
  * ratio 7:5:3 fits as well as free amplitudes; NIST "Rel. Int." 870:810:750 doubles χ²
  * one Gaussian per line reads 3-6% high with χ² ~30; the two-Gaussian shape is needed
  * a straight background cannot follow the structure around the triplet (χ² 9-14); with the template,
    χ² ~1.8 and the same brightness (±1%). A narrow window instead reads 11-19% high
  * the NIST spacing ×0.96 lowers χ² by ~30% (brightness changes 1-2%)

Brightness units: L1C intensity units × nm (photons/s.cm2.sr); 1 R = 1e6/4π = 7.96e4 of these.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import annoray as ar
import numpy as np
from scipy.optimize import minimize_scalar

from twilight import FloatArray, LineFit, _fill_nan, _linear_fit, fit_two_gaussians, gaussian, line_chi2_limit

NAME = 'oi7774'
WINDOWS = ('7774',)
NIGHT_ONLY = True               # no twilight extraction for this line
AUX = 'reference'               # make_aux_oi7774.py output
AUX_BUILDER = 'make_aux_oi7774'      # module that builds the aux file (build(date, win, ...))
NEEDS_NIGHT_MEAN = True         # same-day night mean: wavelength offset and spacing scale of the day


def tags(win: str) -> list[str]:
    return [win]


@dataclass
class Options:
    line_max_shift: float = 0.04        # nm, centre bound around the expected centre
    sigma_range: tuple[float, float] = (0.5, 2.5)   # σ1 bounds, × the reference σ1
    det_threshold: float = 3.0          # `detected` / free fit used if the detection significance ≥ this
    line_chi2_max: float = 5.0          # line-fit χ² above this sets quality bit 16
    line_shape_tol: float = 0.02        # bit 16 limit grows as line_chi2_max + (line_shape_tol·SNR)²
    day_min_det: float = 15.0           # night-mean triplet must be this significant to set the day's offset/scale
    day_scale_range: tuple[float, float] = (0.97, 1.03)   # day's spacing factor relative to the reference
    save_spectra: bool = False


@dataclass
class Setup:
    """Everything the fit needs, on the data wavelength grid, per data za bin."""
    win: str
    wl: FloatArray
    za: FloatArray
    lines: FloatArray           # NIST air wavelengths
    weights: FloatArray         # 7:5:3
    fit_range: tuple[float, float]
    bg_mask: tuple[float, float]
    window: tuple[float, float]  # window-sum range
    T: FloatArray               # (nz, nw) background template
    shape: FloatArray           # (nz, 5) reference shape (centre, σ1, sep, σ2, frac2), centre moved by day_shift
    scale: FloatArray           # (nz,) spacing scale used (reference × day factor)
    day_shift: FloatArray       # (nz,) this day's centre offset from the reference [nm] (one value for the day)
    day_scale: float = 1.0      # this day's spacing factor relative to the reference
    attrs: dict = field(default_factory=dict)

    @property
    def dwl(self) -> float:
        return float(np.mean(np.diff(self.wl)))

    @property
    def fit_pixels(self) -> np.ndarray:
        return ((self.wl >= self.fit_range[0]) & (self.wl <= self.fit_range[1])
                & ~((self.wl >= self.bg_mask[0]) & (self.wl <= self.bg_mask[1])))

    @property
    def in_window(self) -> np.ndarray:
        return (self.wl >= self.window[0]) & (self.wl <= self.window[1])

    def tie(self, k: int) -> tuple[float, float]:
        c, s1, sep, s2, _ = self.shape[k]
        return sep / s1, s2 / s1

    def components(self, k: int):
        return (self.lines - self.lines[0]) * self.scale[k], self.weights


def wavelength_range(ref: ar.Dataset) -> tuple[float, float]:
    return tuple(float(x) for x in np.atleast_1d(ref.attrs['window_range']))


def _bounds(st: Setup, k: int, opts: Options):
    c, s1, sep, s2, _ = st.shape[k]
    lo = [c - opts.line_max_shift, s1 * opts.sigma_range[0], 0.0, 0.0]
    hi = [c + opts.line_max_shift, s1 * opts.sigma_range[1], 1.0, 1.0]     # entries 3-4 unused when tied
    return [c, s1, sep, s2], lo, hi


def _fit(wl, y, s, st: Setup, k: int, opts: Options, fixed_below, scale=None) -> LineFit:
    p0, lo, hi = _bounds(st, k, opts)
    comps = st.components(k) if scale is None else ((st.lines - st.lines[0]) * scale, st.weights)
    return fit_two_gaussians(wl, y, s, st.fit_pixels, p0, lo, hi, fixed=st.shape[k], fixed_below=fixed_below,
                             tied=st.tie(k), components=comps, slope=True, bg_cols=[st.T[k]])


def setup(ref: ar.Dataset, wl: FloatArray, za: FloatArray, win: str, night: FloatArray | None = None,
          night_noise: FloatArray | None = None) -> Setup:
    """Put the reference on the data grid (nearest reference za bin for each data za bin).

    `night`, `night_noise`: (nz, nw) mean night spectrum of the SAME day and its noise. If the triplet is
    clear in it (≥ day_min_det σ in at least a third of the za bins), they set this day's wavelength offset
    and spacing factor (one value each for the day); otherwise the reference values are used.
    """
    A = ref.attrs
    if str(A['window']) != win:
        raise ValueError(f'reference is for window {A["window"]}, not {win}')
    rz, rw = ref.za.values, ref.wavelength.values
    kmap = np.array([int(np.argmin(np.abs(rz - z))) for z in za])
    zab = float(A['zabinsize'])
    if np.max(np.abs(rz[kmap] - za)) > 0.5 * zab:
        raise ValueError('data za bins do not line up with the reference za bins')
    T = np.array([_fill_nan(wl, np.interp(wl, rw, ref.background.values[k], left=np.nan, right=np.nan))
                  for k in kmap])
    shape = np.column_stack([ref[v].values[kmap] for v in
                             ('line2g_centre', 'line2g_sigma1', 'line2g_sep', 'line2g_sigma2', 'line2g_frac2')])
    st = Setup(win=win, wl=wl, za=za, lines=np.asarray(A['lines_nm'], float), weights=np.asarray(A['weights'], float),
               fit_range=tuple(float(x) for x in A['fit_range']), bg_mask=tuple(float(x) for x in A['bg_mask']),
               window=(float(A['lines_nm'][0]) - 0.12, float(A['lines_nm'][2]) + 0.22),
               T=T, shape=shape, scale=ref.spacing_scale.values[kmap].astype(float).copy(),
               day_shift=np.zeros(len(za)))
    source = 'reference (night mean not used)'
    if night is not None and night_noise is not None:
        opts = Options()
        # spacing factor of the day: one value, χ² summed over za bins where the triplet is clear
        first = [_fit(wl, night[k], night_noise[k], st, k, opts, None) for k in range(len(za))]
        clear = [k for k, g in enumerate(first) if g.ok and g.det_sigma >= opts.day_min_det and not g.at_bound]
        if len(clear) >= max(3, len(za) // 3):
            def chi(f):
                return sum(_fit(wl, night[k], night_noise[k], st, k, opts, None, scale=st.scale[k] * f).chi2_red
                           for k in clear)
            st.day_scale = float(minimize_scalar(chi, bounds=opts.day_scale_range, method='bounded',
                                                 options=dict(xatol=2e-4)).x)
            st.scale *= st.day_scale
            # wavelength offset of the day: one value (median over the clear za bins). Per-bin values scatter
            # by tens of pm (centre and shape trade off); the along-slit shape is already in the reference.
            dsh = []
            for k in clear:
                g = _fit(wl, night[k], night_noise[k], st, k, opts, None)
                if g.ok and not g.at_bound:
                    dsh.append(g.params[0] - shape[k, 0])
            if dsh:
                st.day_shift[:] = float(np.median(dsh))
            st.shape[:, 0] += st.day_shift
            source = f'same-day night mean ({len(clear)} za bins with the triplet ≥ {opts.day_min_det:g} sigma)'
        else:
            source = f'reference (triplet clear in only {len(clear)} za bins of the night mean)'
    st.attrs = dict(reference_date=str(A['date']), reference_zabinsize=zab, reference_git_commit=str(A.get('git_commit', '')),
                    lines_nm=st.lines, weights=st.weights, fit_range=np.asarray(st.fit_range),
                    bg_mask=np.asarray(st.bg_mask), window_range=np.asarray(st.window),
                    line_model='triplet 7:5:3 of two-Gaussian lines (second Gaussian tied: sep = d*sigma1, '
                               'sigma2 = k*sigma1, d, k per za from the reference); NIST spacing x spacing scale; '
                               'background = a*template + const + slope; free centre, sigma1, both areas',
                    day_offset_and_scale_source=source, day_spacing_factor=float(st.day_scale),
                    spacing_scale_median=float(np.median(st.scale)),
                    median_day_shift_nm=float(np.median(st.day_shift)),
                    reference_sigma1_nm=np.asarray(shape[:, 1], float))
    return st


# --------------------------------------------------------------------------- single-frame steps
def fit_line(y: FloatArray, s: FloatArray, st: Setup, k: int, opts: Options) -> LineFit:
    """Joint fit: triplet (tied two-Gaussian, 7:5:3) + template + linear background."""
    return _fit(st.wl, y, s, st, k, opts, opts.det_threshold)


def background(line: LineFit, st: Setup, k: int) -> FloatArray:
    """The fitted background (template + const + slope) on the full grid."""
    c, b, a = line.bg_coef
    w0 = float(np.mean(st.wl[line.fit_mask]))
    return a * st.T[k] + c + b * (st.wl - w0)


def ratio_check(y: FloatArray, s: FloatArray, line: LineFit, st: Setup, k: int) -> float:
    """A(777.194) / [A(777.417) + A(777.539)] with the fitted shape held fixed and the three areas free
    (7:5:3 gives 0.875). NaN if the brightness came from the fixed-shape fallback."""
    if line.fixed_shape or not line.ok:
        return np.nan
    c, s1, sep, s2 = line.params
    f2 = line.frac2 if np.isfinite(line.frac2) else 0.0
    offs = (st.lines - st.lines[0]) * st.scale[k]
    m = line.fit_mask
    cols = [(1 - f2) * gaussian(st.wl, c + o, s1) + f2 * gaussian(st.wl, c + o + sep, s2) for o in offs]
    X = np.column_stack(cols + [st.T[k], np.ones_like(st.wl), st.wl - np.mean(st.wl[m])])
    coef = _linear_fit(X[m], y[m], s[m])[0]
    den = coef[1] + coef[2]
    return float(coef[0] / den) if den > 0 else np.nan


@dataclass
class FrameResult:
    line: LineFit
    bg: FloatArray              # fitted background on wl
    values: dict                # the scalar outputs (keys of OUTPUTS)


def process_frame(y: FloatArray, s: FloatArray, c: FloatArray | None, st: Setup, k: int,
                  opts: Options | None = None) -> FrameResult | None:
    """All steps for one spectrum (one tstamp, one za bin). None if the spectrum is unusable."""
    opts = opts or Options()
    fp = st.fit_pixels
    if (np.isfinite(y[fp]) & np.isfinite(s[fp])).sum() < 0.8 * fp.sum() or not np.all(np.isfinite(st.shape[k])) \
            or not np.isfinite(st.T[k][fp]).all():
        return None
    line = fit_line(y, s, st, k, opts)
    if not line.ok:
        return None
    bg = background(line, st, k)
    em = y - bg
    inw = st.in_window & np.isfinite(em)
    v = dict(bg_scale=float(line.bg_coef[2]))
    infl = np.sqrt(max(line.chi2_red, 1.0))
    v.update(brightness=line.total, err=line.total_err, total_err=line.total_err * infl, det_sigma=line.det_sigma,
             fixed_shape=int(line.fixed_shape), chi2=line.chi2_red, centre=line.params[0], width=line.params[1],
             ratio_check=ratio_check(y, s, line, st, k))
    v.update(window_sum=float(np.nansum(em[inw]) * st.dwl),
             window_sum_err=float(np.sqrt(np.nansum(s[inw] ** 2)) * st.dwl * infl))
    if c is not None:                                   # calibration: δem = (k_err/k)·em, as for oi_single
        with np.errstate(invalid='ignore', divide='ignore'):
            r = np.abs(c / y)
        w = np.abs(em[inw])
        cal_rel = float(np.nansum(r[inw] * w) / np.nansum(w)) if np.nansum(w) > 0 else np.nan
        v['cal_err'] = abs(line.total) * cal_rel
    q = 0
    if line.at_bound and not line.fixed_shape:
        q |= 8
    if line.chi2_red > line_chi2_limit(line.total, line.total_err, opts.line_chi2_max, opts.line_shape_tol):
        q |= 16
    v['quality'] = q
    return FrameResult(line=line, bg=bg, values=v)


# --------------------------------------------------------------------------- whole arrays
# key -> attrs; dims (tstamp, za). units 'B' = brightness units (filled in by the converter). Text in {braces}
# is filled from `attr_context(setup, opts)`. 'dtype' is the stored type (default float32).
_MODEL = ('joint fit on {fit_lo}-{fit_hi} nm ({bg_lo}-{bg_hi} nm left out): A1*P1 + A2*P2 + a*T + c + '
          'b*(λ - λ0); P1 = sum_j w_j G(λ; c_j, σ1), P2 = sum_j w_j G(λ; c_j + d*σ1, k*σ1), unit areas; '
          'c_j = centre + s*(λ_j - 777.194), λ_j = 777.194, 777.417, 777.539 nm (NIST, air), w_j = 7:5:3, '
          's = spacing scale (median {spacing:.4f}); d, k per za from the reference ({ref_date}); T = background '
          'template from the reference')
OUTPUTS: dict[str, dict] = {
    'brightness': dict(units='B', long_name='O I 777.4 nm triplet brightness',
                       description='B = A1 + A2 (all three lines). ' + _MODEL + '. Free: centre, σ1, A1, A2, a, c, '
                                   'b. Weak/absent triplet (det_sigma < {det_threshold}) or fit at a bound: one '
                                   'area with the reference shape (see fixed_shape). Negative values allowed.'),
    'total_err': dict(units='B', long_name='total 1-sigma error of a single value',
                      description='err * sqrt(max(chi2, 1)). Calibration (cal_err) NOT included.'),
    'err': dict(units='B', long_name='1-sigma error from the fit covariance',
                description='L1C noise propagated through the joint fit; the background terms (a, c, b) are fitted '
                            'together with the line, so their uncertainty is included'),
    'cal_err': dict(units='B', long_name='calibration 1-sigma error',
                    description='|B| * r, r = sum(|cal_err/intensity| * |E|) / sum(|E|) over the window-sum range '
                                '(E = data - fitted background). Fully correlated in time and za.'),
    'det_sigma': dict(units='1', long_name='triplet detection significance',
                      description='Gaussian-equivalent sigma (two-sided) of the chi2 improvement of the free line '
                                  'fit over the background alone (4 extra parameters); sign = sign of B. '
                                  'Detected if >= {det_threshold}.'),
    'fixed_shape': dict(units='1', long_name='fixed-shape fallback used', dtype='int8',
                        flag_values=[0, 1], flag_meanings='free_shape fixed_reference_shape',
                        description='1: B is the single area of the reference shape (free fit below '
                                    '{det_threshold} sigma or at a bound); centre and width are then the reference values'),
    'chi2': dict(units='1', long_name='reduced chi2 of the joint fit',
                 description='sum(((data - model)/noise)^2) / (N_pixels - 7)'),
    'centre': dict(units='nm', long_name='triplet centre',
                   description='fitted core centre of the 777.194 nm line (instrument wavelength scale)'),
    'width': dict(units='nm', long_name='line width',
                  description='fitted core sigma σ1 (reference value per za in attribute <tag>_reference_sigma1_nm)'),
    'ratio_check': dict(units='1', long_name='777.194 / (777.417 + 777.539) area ratio (check)',
                        description='refit with the fitted shape held fixed and the three areas free; 7:5:3 gives '
                                    '0.875. NaN when fixed_shape = 1. Noisy for weak lines.'),
    'window_sum': dict(units='B', long_name='window sum (cross-check)',
                       description='sum of (data - fitted background) * Δλ over {win_lo}-{win_hi} nm; no line model'),
    'window_sum_err': dict(units='B', long_name='1-sigma error of window_sum',
                           description='sqrt(sum(noise^2)) * Δλ * sqrt(max(chi2, 1)); background uncertainty not included'),
    'bg_scale': dict(units='1', long_name='background-template scale a',
                     description='a in the joint fit: background structure relative to the reference faint-night mean'),
    'quality': dict(units='1', long_name='quality flags (bitmask)', dtype='int16',
                    flag_masks=[2, 8, 16], flag_meanings='fit_failed line_fit_at_bound line_chi2_high',
                    description='0 = clean. 2: fit failed (no value; e.g. too few valid pixels); 8: line centre or '
                                'width at a fit bound; 16: chi2 > {line_chi2_max} + ({line_shape_tol}*SNR)^2, SNR = |brightness|/err. (Bits 1 and 4 of the 6300/5577 '
                                'files are not used here: there is no separate background fit or dayglow.)'),
}
SPECTRA = {   # only with save_spectra; dims (tstamp, za, wavelength)
    'emission': dict(units='I', long_name='emission spectrum', description='data - fitted background'),
    'line_model': dict(units='I', long_name='fitted triplet model', description='A1*P1 + A2*P2 (see brightness)'),
}


def attr_context(st: Setup, opts: Options) -> dict:
    ctx = {k: getattr(opts, k) for k in opts.__dataclass_fields__}
    ctx.update(fit_lo=f'{st.fit_range[0]:.2f}', fit_hi=f'{st.fit_range[1]:.2f}', bg_lo=f'{st.bg_mask[0]:.2f}',
               bg_hi=f'{st.bg_mask[1]:.2f}', win_lo=f'{st.window[0]:.2f}', win_hi=f'{st.window[1]:.2f}',
               spacing=float(np.median(st.scale)), ref_date=st.attrs.get('reference_date', '?'))
    return ctx


def calc(wl: FloatArray, I: FloatArray, S: FloatArray, C: FloatArray | None, sza: FloatArray, za: FloatArray,
         st: Setup, opts: Options | None = None) -> dict[str, FloatArray]:
    """Run process_frame over (tstamp, za). I, S, C: (nt, nz, nw) za-binned intensity, noise, cal_err.
    Frames are assumed already selected by the converter (night only)."""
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
                spec['emission'][t, k] = I[t, k] - r.bg
                spec['line_model'][t, k] = r.line.model - r.bg
    out.update(spec)
    return out
