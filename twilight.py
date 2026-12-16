"""Twilight extraction of an airglow line on top of scattered sunlight.

Two steps, both using the same (a + b·Δλ)·T(λ - δ) + c background model:

1. Template (make_aux_oi_single.py, once per template day):
       D = (a+bΔλ)·(Ref⊗L)(λ-δ) + c + e_day·L   ->   B = D - e_day·L      (`clean_template`)
   D : daytime mean spectrum,  Ref : high-res solar reference (Kurucz),
   L : night line profile, unit area [1/nm] = instrument line-spread function.
   Telluric lines are found from how the spectrum changes with SZA (`detect_telluric`) and masked.

2. Extraction (extract_twilight.py, any day):
       bg = (a+bΔλ)·B(λ-δ) + c   fitted outside the line and telluric masks   (`fit_background`)
       emission = data - bg      no line shape assumed

Fits are weighted by the L1C `noise`, so the errors are absolute 1-σ.
"""
#%%
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import annoray as ar
from numpy.typing import NDArray
from scipy.optimize import least_squares, lsq_linear, minimize_scalar
from scipy.special import ndtri_exp
from scipy.stats import chi2 as chi2_dist
from scipy.signal import find_peaks

FloatArray = NDArray[np.float64]

SITE = dict(lat=67.8, lon=20.4)  # config_requirements/config.toml obs_location


# --------------------------------------------------------------------------- geometry
def solar_zenith_angle(tstamp: FloatArray, lat: float = SITE['lat'], lon: float = SITE['lon']) -> FloatArray:
    """SZA [deg] from unix timestamps (NOAA low-precision formula, ~0.1 deg; no refraction).

    Vectorised and import-free, unlike l2_converter/sza.py (astropy can stall on IERS downloads).
    """
    t = np.asarray(tstamp, dtype=float)
    dt64 = (t * 1e9).astype('datetime64[ns]')
    year_start = dt64.astype('datetime64[Y]')
    doy = (dt64 - year_start).astype('timedelta64[s]').astype(float) / 86400.0  # fractional, 0-based
    hour = (doy % 1.0) * 24.0
    g = 2 * np.pi / 365.0 * (np.floor(doy) + (hour - 12) / 24.0)
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    eot = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                    - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))  # minutes
    tst = hour * 60.0 + eot + 4.0 * lon
    ha = np.radians(tst / 4.0 - 180.0)
    la = np.radians(lat)
    cosz = np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha)
    return np.degrees(np.arccos(np.clip(cosz, -1, 1)))


# --------------------------------------------------------------------------- quality
def line_chi2_limit(brightness: float, err: float, base: float, shape_tol: float) -> float:
    """χ²_red limit of quality bit 16: base + (shape_tol·SNR)², SNR = |brightness|/err.

    A model shape that is off by a fraction ε of the signal adds about (ε·SNR)² to χ²_red, so a fixed limit flags
    every bright frame for a percent-level shape mismatch that does not affect the brightness. shape_tol is the
    shape mismatch accepted (0.02 = 2 %); faint frames keep the plain limit `base`."""
    snr = abs(brightness) / err if err and np.isfinite(err) and err > 0 and np.isfinite(brightness) else 0.0
    return base + (shape_tol * snr) ** 2


# --------------------------------------------------------------------------- loading
# annoray does the file I/O and coordinate selection; za binning and time averaging are done
# in numpy (σ² arithmetic on unit-tagged arrays is avoided, and time is chunked to bound memory).
def l1c_files(l1cdir: str | Path, date: str, win: str, root_glob: str = '') -> list[Path]:
    """L1C files of one window and date: the daily file <...>_<date>_<win>.nc, else the older per-100-frame
    files <...>_<date>_<win>[NN].nc. If both are present the daily file is used."""
    root = Path(l1cdir).expanduser()
    daily = sorted(root.glob(root_glob + f'*_{date}_{win}.nc'))
    split = sorted(root.glob(root_glob + f'*_{date}_{win}[[]*[]].nc'))
    if daily and split:
        print(f'  {date} {win}: daily and per-100-frame L1C files both present; using the daily file')
    return daily or split


def open_l1c(l1cdir: str | Path, date: str, win: str, wlslice: slice, za: slice | None = None) -> ar.Dataset:
    """Lazy L1C dataset for one day/window, cut to `wlslice` (and `za`, if given)."""
    fns = l1c_files(l1cdir, date, win)
    if not fns:
        raise FileNotFoundError(f'no L1C files for {date} {win} in {l1cdir}')
    ds = ar.open_mfdataset(fns).sel(wavelength=wlslice)
    return ds if za is None else ds.sel(za=za)


def za_nbin(ds: ar.Dataset, zabinsize: float) -> int:
    """Rows per za bin (round, as in L2)."""
    return max(1, int(round(zabinsize / abs(float(np.mean(np.diff(ds.za.values)))))))


def binned_za(ds: ar.Dataset, nbin: int) -> FloatArray:
    """Centres of the za bins (trailing rows that do not fill a bin are dropped, like coarsen 'trim')."""
    z = ds.za.values
    n = (len(z) // nbin) * nbin
    return z[:n].reshape(-1, nbin).mean(1)


def _bin_rows(I: FloatArray, S: FloatArray, nbin: int) -> tuple[FloatArray, FloatArray]:
    """(t, za, wl) -> (t, za/nbin, wl): nanmean intensity, noise sqrt(Σσ²)/N over valid pixels.
    Computed in float64 (L1C may be stored as float32)."""
    I, S = np.asarray(I, dtype=np.float64), np.asarray(S, dtype=np.float64)
    nt, nz, nw = I.shape
    n = (nz // nbin) * nbin
    I = I[:, :n].reshape(nt, -1, nbin, nw)
    S = S[:, :n].reshape(nt, -1, nbin, nw)
    valid = np.isfinite(I) & np.isfinite(S)
    cnt = valid.sum(2)
    with np.errstate(invalid='ignore', divide='ignore'):
        mean = np.where(valid, I, 0).sum(2) / cnt
        sig = np.sqrt(np.where(valid, S ** 2, 0).sum(2)) / cnt
    mean[cnt == 0] = np.nan
    sig[cnt == 0] = np.nan
    return mean, sig


def bin_mean(A: FloatArray, nbin: int) -> FloatArray:
    """(t, za, wl) -> (t, za/nbin, wl) nanmean. For fully correlated quantities such as `cal_err`."""
    A = np.asarray(A, dtype=np.float64)
    nt, nz, nw = A.shape
    n = (nz // nbin) * nbin
    with np.errstate(invalid='ignore'):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            return np.nanmean(A[:, :n].reshape(nt, -1, nbin, nw), axis=2)


def load_frames(ds: ar.Dataset, tidx, nbin: int) -> tuple[FloatArray, FloatArray]:
    """za-binned intensity and noise for the frames `tidx`: arrays (t, za_bin, wl)."""
    tidx = np.atleast_1d(np.asarray(tidx))
    sub = ds.isel(tstamp=tidx)
    return _bin_rows(sub.intensity.values, sub.noise.values, nbin)


def mean_frames(ds: ar.Dataset, tidx, nbin: int, chunk: int = 50) -> tuple[FloatArray, FloatArray]:
    """Time mean of the za-binned frames `tidx`, read `chunk` frames at a time.

    Returns (mean, noise_of_mean), each (za_bin, wl); noise = sqrt(Σ_t σ_t²)/N_t over valid frames.
    """
    tidx = np.atleast_1d(np.asarray(tidx))
    s = q = n = None
    for k in range(0, len(tidx), chunk):
        I, S = load_frames(ds, tidx[k:k + chunk], nbin)
        v = np.isfinite(I) & np.isfinite(S)
        ds_, dq, dn = np.where(v, I, 0).sum(0), np.where(v, S ** 2, 0).sum(0), v.sum(0)
        s, q, n = (ds_, dq, dn) if s is None else (s + ds_, q + dq, n + dn)
    with np.errstate(invalid='ignore', divide='ignore'):
        mean, sig = s / n, np.sqrt(q) / n
    mean[n == 0] = np.nan
    sig[n == 0] = np.nan
    return mean, sig


# --------------------------------------------------------------------------- line profile
def line_profile(wl: FloatArray, night: FloatArray, line_halfwidth: float = 0.12,
                 taper: float = 0.03, centre_guess: float | None = None,
                 search: float = 0.1) -> FloatArray:
    """Unit-area line profile from a (time-averaged) night spectrum.

    The peak is searched within ±`search` nm of `centre_guess` (whole window if None), so a
    neighbouring OH line cannot be picked up. A linear continuum is fitted outside
    ±line_halfwidth of the peak and removed; the profile is kept inside that window with a
    cosine taper of width `taper` nm at the edges (no hard cut, no clipping of negative noise).
    """
    ok = np.isfinite(night)
    w, y = wl[ok], night[ok]
    near = np.ones_like(w, dtype=bool) if centre_guess is None else np.abs(w - centre_guess) <= search
    c0 = w[near][np.argmax(y[near])]
    side = np.abs(w - c0) > line_halfwidth
    y = y - np.polyval(np.polyfit(w[side], y[side], 1), w)
    d = np.abs(w - c0)
    win = np.where(d <= line_halfwidth - taper, 1.0,
                   np.where(d <= line_halfwidth, 0.5 * (1 + np.cos(np.pi * (d - line_halfwidth + taper) / taper)), 0.0))
    prof = np.zeros_like(wl, dtype=float)
    prof[ok] = y * win
    prof /= np.trapezoid(prof, wl)
    return prof


def convolve_reference(ref_wl: FloatArray, ref: FloatArray, wl: FloatArray, lsf: FloatArray) -> FloatArray:
    """Convolve a high-res reference with the instrument LSF (night line profile) and sample on `wl`."""
    m = (ref_wl > wl.min() - 0.5) & (ref_wl < wl.max() + 0.5)
    rw, rf = ref_wl[m], ref[m]
    step = float(np.median(np.diff(rw)))
    fine = np.arange(rw[0], rw[-1], step)
    rf = np.interp(fine, rw, rf)
    centre = np.trapezoid(lsf * wl, wl)  # centroid -> kernel centred at 0, no shift introduced
    half = 0.5 * (wl.max() - wl.min())
    k_off = np.arange(-half, half + step, step)
    kern = np.interp(k_off, wl - centre, lsf, left=0.0, right=0.0)
    kern /= kern.sum()
    conv = np.convolve(rf, kern, mode='same')
    return np.interp(wl, fine, conv)


# --------------------------------------------------------------------------- core fit
def _fill_nan(wl: FloatArray, arr: FloatArray) -> FloatArray:
    """Fill NaNs by linear interpolation/edge extension so a shifted template does not smear NaNs into
    fitted pixels. Pixels that were NaN are still excluded from the fit by the caller's mask."""
    ok = np.isfinite(arr)
    if ok.all() or not ok.any():
        return arr
    out = arr.copy()
    out[~ok] = np.interp(wl[~ok], wl[ok], arr[ok])
    return out


def exclude_mask(wl: FloatArray, ranges: list[tuple[float, float]] | None) -> NDArray[np.bool_]:
    """True where wl falls in any of the (lo, hi) ranges."""
    m = np.zeros_like(wl, dtype=bool)
    for lo, hi in ranges or []:
        m |= (wl >= lo) & (wl <= hi)
    return m


@dataclass
class FitResult:
    I: float            # line amplitude (integrated brightness)
    sigma_I: float      # 1-σ, absolute (noise-weighted)
    a: float
    b: float
    c: float
    shift: float        # nm, template shift δ
    chi2_red: float
    bg: FloatArray      # fitted background on wl
    line: FloatArray    # fitted line on wl
    ok: bool


def _design(wl: FloatArray, template: FloatArray, w0: float, d: float, extra: list[FloatArray]) -> FloatArray:
    """Columns of the linear part: T(λ-δ), (λ-w0)·T(λ-δ), 1, extra..."""
    Td = np.interp(wl - d, wl, template)
    return np.column_stack([Td, (wl - w0) * Td, np.ones_like(wl), *extra])


def _wls(X: FloatArray, y: FloatArray, s: FloatArray, m) -> tuple[FloatArray, float]:
    """Weighted linear least squares on pixels m, with column scaling for conditioning."""
    A = X[m] / s[m, None]
    bv = y[m] / s[m]
    sc = np.sqrt((A ** 2).sum(0))
    sc[sc == 0] = 1.0
    coef = np.linalg.lstsq(A / sc, bv, rcond=None)[0] / sc
    r = bv - A @ coef
    return coef, float(r @ r)


def _shift_linear_fit(wl, y, sigma, m, template, tsig, extra, max_shift, ngrid: int = 25):
    """Model y = X(δ)·coef, linear in coef for fixed δ. δ: grid search over ±max_shift, then bounded 1-D refine.

    No starting guesses are needed (the linear part is solved exactly), so masks or a negative line
    amplitude cannot leave the fit stuck. One δ search, weighted by the data noise; then the template
    noise scaled by a is added to the weights and the linear part is re-solved at that δ. (A second
    δ search with the new weights changed nothing, so it was dropped.)
    Returns coef, δ, covariance of (coef..., δ), chi², final per-pixel sigma, w0.
    """
    w0 = float(np.mean(wl[m]))
    s = sigma
    d = 0.0

    def chi(dd):
        return _wls(_design(wl, template, w0, dd, extra), y, s, m)[1]
    if max_shift > 0:
        grid = np.linspace(-max_shift, max_shift, ngrid)
        c = np.array([chi(g) for g in grid])
        j = int(np.argmin(c))
        lo, hi = grid[max(j - 1, 0)], grid[min(j + 1, ngrid - 1)]
        d = float(minimize_scalar(chi, bounds=(lo, hi), method='bounded', options=dict(xatol=1e-6)).x)
    X = _design(wl, template, w0, d, extra)
    coef, _ = _wls(X, y, s, m)
    s = np.sqrt(sigma ** 2 + (coef[0] * tsig) ** 2)
    coef, c2 = _wls(X, y, s, m)
    # covariance of (coef, δ) from the weighted Jacobian at the solution
    h = 1e-5
    dmod = (_design(wl, template, w0, d + h, extra) @ coef - _design(wl, template, w0, d - h, extra) @ coef) / (2 * h)
    J = np.column_stack([_design(wl, template, w0, d, extra), dmod])[m] / s[m, None]
    sc = np.sqrt((J ** 2).sum(0))
    sc[sc == 0] = 1.0
    Js = J / sc
    cov = np.linalg.pinv(Js.T @ Js) / np.outer(sc, sc)
    return coef, d, cov, c2, s, w0


def fit_bg_plus_line(wl: FloatArray, y: FloatArray, sigma: FloatArray, template: FloatArray,
                     lsf: FloatArray, template_sigma: FloatArray | None = None,
                     fit_range: tuple[float, float] | None = None, max_shift: float = 0.02,
                     exclude: list[tuple[float, float]] | None = None) -> FitResult:
    """Fit y = (a + bΔλ)·T(λ-δ) + c + I·L(λ). Template noise is folded into the weights after the δ search.

    `exclude`: wavelength ranges left out of the fit (e.g. telluric lines).
    """
    m = np.isfinite(y) & np.isfinite(sigma) & (sigma > 0) & np.isfinite(template)
    if fit_range is not None:
        m &= (wl >= fit_range[0]) & (wl <= fit_range[1])
    m &= ~exclude_mask(wl, exclude)
    nan = np.full_like(wl, np.nan, dtype=float)
    if m.sum() < 10:
        return FitResult(np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, nan, nan, False)
    tsig = np.zeros_like(wl) if template_sigma is None else np.nan_to_num(template_sigma)
    template = _fill_nan(wl, template)
    lsf = np.nan_to_num(lsf)
    coef, d, cov, c2, s, w0 = _shift_linear_fit(wl, y, sigma, m, template, tsig, [lsf], max_shift)
    a, b, c, I = coef
    dof = max(int(m.sum()) - 5, 1)
    sI = float(np.sqrt(cov[3, 3])) if cov[3, 3] >= 0 else np.nan
    bg = (a + b * (wl - w0)) * np.interp(wl - d, wl, template) + c
    return FitResult(float(I), sI, a, b, c, d, c2 / dof, bg, I * lsf, True)


# --------------------------------------------------------------------------- emission extraction
@dataclass
class BgFit:
    emission: FloatArray      # y - bg inside fit_range, NaN outside
    noise: FloatArray         # per-pixel random: sqrt(σ_y² + (a·σ_B)²)
    bg: FloatArray            # fitted background on wl
    bg_sigma: FloatArray      # 1-σ of the background MODEL from the fit covariance (correlated across λ)
    a: float
    b: float
    c: float
    shift: float
    chi2_red: float           # over the background (non-line) pixels only
    n_fit: int
    ok: bool
    jac: FloatArray | None = None   # (nw, 4) ∂bg/∂(a, b, c, δ): with `cov`, the full correlated bg error
    cov: FloatArray | None = None   # (4, 4) covariance of (a, b, c, δ)

    def propagated_err(self, gain: FloatArray) -> float:
        """1-σ background-model error of a linear functional Σ gain_i·emission_i (correlations included)."""
        if self.jac is None or self.cov is None:
            return np.nan
        g = np.where(np.isfinite(gain), gain, 0.0)
        v = self.jac.T @ g
        return float(np.sqrt(max(v @ self.cov @ v, 0.0)))


def fit_background(wl: FloatArray, y: FloatArray, sigma: FloatArray, template: FloatArray,
                   template_sigma: FloatArray | None = None,
                   line_mask: tuple[float, float] = (629.93, 630.13),
                   fit_range: tuple[float, float] | None = None, max_shift: float = 0.02,
                   exclude: list[tuple[float, float]] | None = None) -> BgFit:
    """Fit bg = (a + bΔλ)·T(λ-δ) + c on pixels OUTSIDE `line_mask`, subtract it everywhere in `fit_range`.

    No line shape is assumed: the emission spectrum is what is left. Template noise is folded into the
    weights after the δ search. bg_sigma propagates the parameter covariance (incl. δ) to every pixel,
    i.e. how well the wings pin the background under the line.
    """
    fin = np.isfinite(y) & np.isfinite(sigma) & (sigma > 0) & np.isfinite(template)
    inr = np.ones_like(wl, dtype=bool) if fit_range is None else (wl >= fit_range[0]) & (wl <= fit_range[1])
    m = fin & inr & ~((wl >= line_mask[0]) & (wl <= line_mask[1])) & ~exclude_mask(wl, exclude)
    nan = np.full_like(wl, np.nan, dtype=float)
    if m.sum() < 10:
        return BgFit(nan, nan, nan, nan, np.nan, np.nan, np.nan, np.nan, np.nan, int(m.sum()), False)
    tsig = np.zeros_like(wl) if template_sigma is None else np.nan_to_num(template_sigma)
    template = _fill_nan(wl, template)
    coef, d, cov, c2, s, w0 = _shift_linear_fit(wl, y, sigma, m, template, tsig, [], max_shift)
    a, b, c = coef
    X = _design(wl, template, w0, d, [])
    bg = X @ coef
    h = 1e-5
    dmod = (_design(wl, template, w0, d + h, []) @ coef - _design(wl, template, w0, d - h, []) @ coef) / (2 * h)
    Jf = np.column_stack([X, dmod])
    bg_sigma = np.sqrt(np.clip(np.einsum('ij,jk,ik->i', Jf, cov, Jf), 0, None))
    out = np.where(inr & fin, 1.0, np.nan)
    dof = max(int(m.sum()) - 4, 1)
    return BgFit(emission=(y - bg) * out, noise=s * out, bg=bg, bg_sigma=bg_sigma * out,
                 a=a, b=b, c=c, shift=d, chi2_red=c2 / dof, n_fit=int(m.sum()), ok=True, jac=Jf, cov=cov)


# --------------------------------------------------------------------------- telluric detection
def detect_telluric(wl: FloatArray, base: FloatArray, groups: list[FloatArray], line_mask: tuple[float, float],
                    prom: float = 5.0, poly: int = 3) -> tuple[list[tuple[float, float]], dict]:
    """Find telluric absorption from how spectra change with SZA on one day.

    base   : mean spectrum at the highest sun (the template frames)
    groups : mean spectra at increasing SZA (lower sun, longer path)
    Each group is divided by `base` and detrended with a polynomial (smooth colour change).
    growth = ratio[last] - ratio[first]: telluric lines deepen with path length -> negative growth;
    Ring-effect filling of solar lines -> positive. A line is a minimum of growth below -prom·σ,
    with σ the pixel-to-pixel noise of growth; its mask is the contiguous run of pixels below -prom·σ.
    The emission-line region is ignored (dayglow changes with SZA too).

    Returns (masks, info); masks are merged (lo, hi) ranges in nm.
    """
    keep = ~exclude_mask(wl, [line_mask]) & np.isfinite(base)
    ratios = []
    for g in groups:
        r = g / base
        ok = keep & np.isfinite(r)
        ratios.append(r / np.polyval(np.polyfit(wl[ok], r[ok], poly), wl))
    growth = ratios[-1] - ratios[0]
    good = keep & np.isfinite(growth)
    gk = np.where(good, growth, 0.0)
    noise = float(1.4826 * np.nanmedian(np.abs(np.diff(growth[good]))) / np.sqrt(2))
    thr = prom * noise
    pk, _ = find_peaks(np.pad(-gk, 1), prominence=thr, distance=8)   # pad: dips at the window edge count
    pk = pk - 1
    pk = pk[(pk >= 0) & (pk < len(gk))]
    pk = pk[gk[pk] < -thr]
    spans = []
    for p in pk:
        lo, hi = p, p
        while lo > 0 and gk[lo - 1] < -thr:
            lo -= 1
        while hi < len(gk) - 1 and gk[hi + 1] < -thr:
            hi += 1
        spans.append((float(wl[lo]), float(wl[hi])))
    masks: list[tuple[float, float]] = []
    for a, b in sorted(spans):
        if masks and a <= masks[-1][1]:
            masks[-1] = (masks[-1][0], max(b, masks[-1][1]))
        else:
            masks.append((a, b))
    return masks, dict(growth=growth, noise=noise, threshold=thr, centres=wl[pk], ratios=ratios)


def masks_to_attr(masks: list[tuple[float, float]]) -> FloatArray:
    """[(lo, hi), ...] -> flat array for a netCDF attribute."""
    return np.asarray(masks, dtype=float).ravel() if masks else np.zeros(0)


def attr_to_masks(arr) -> list[tuple[float, float]]:
    a = np.atleast_1d(np.asarray(arr, dtype=float)).ravel()
    return [(float(a[i]), float(a[i + 1])) for i in range(0, len(a) - 1, 2)]


# --------------------------------------------------------------------------- template
def clean_template(wl: FloatArray, day: FloatArray, day_sigma: FloatArray, lsf: FloatArray,
                   ref_wl: FloatArray, ref: FloatArray, **kw) -> tuple[FloatArray, FitResult]:
    """Remove the dayglow from a daytime template using the LSF-convolved reference.

    Returns (B, fit) with B = day - e_day·L; fit.I is e_day (dayglow in the template).
    """
    ref_c = convolve_reference(ref_wl, ref, wl, lsf)
    fit = fit_bg_plus_line(wl, day, day_sigma, ref_c, lsf, **kw)
    return day - fit.I * lsf, fit


def load_template(path: str | Path) -> ar.Dataset:
    """Load a template file written by make_aux_oi_single.py."""
    return ar.load_dataset(Path(path).expanduser())


def load_reference(path: str | Path) -> tuple[FloatArray, FloatArray]:
    """High-res solar reference -> (wavelength [nm, air], irradiance) as numpy."""
    ref = ar.load_dataset(Path(path).expanduser())
    return ref.wavelength.values, ref.irradiance.values


# --------------------------------------------------------------------------- line fitting
def gaussian(wl: FloatArray, centre: float, sigma: float) -> FloatArray:
    """Unit-area Gaussian [1/nm]."""
    return np.exp(-0.5 * ((wl - centre) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))


@dataclass
class GaussFit:
    total: float              # summed area of all components [y units × nm]
    total_err: float          # 1-σ random, from the fit covariance
    areas: FloatArray         # area of each component (fixed-ratio mode: total × ratio)
    areas_err: FloatArray
    offset: float             # constant under the line (0 if not fitted)
    shift: float              # nm, shared shift of all centres
    shift_err: float
    sigma: float              # nm, shared Gaussian σ
    sigma_err: float
    chi2_red: float
    dchi2: float              # χ²(offset only) − χ²(full): evidence for the line
    dof_line: int             # parameters the line adds (for the detection significance)
    gain: FloatArray          # (nw,) ∂total/∂y_i: propagates any correlated error pattern to `total`
    model: FloatArray         # fitted model on wl
    fit_mask: NDArray[np.bool_]
    at_bound: bool            # free fit: shift or σ within 1% of its bound
    ok: bool
    fixed_shape: bool = False  # True: reported values come from the fixed-shape fit (see fit_gaussians)
    det_sigma: float = np.nan  # detection significance of the free fit (signed)


def _gauss_fail(wl: FloatArray, k: int, m) -> GaussFit:
    nan = np.full(k, np.nan)
    return GaussFit(np.nan, np.nan, nan, nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 0,
                    np.full_like(wl, np.nan), np.full_like(wl, np.nan), m, False, False)


def fit_gaussians(wl: FloatArray, y: FloatArray, s: FloatArray, m: NDArray[np.bool_], centres, sigma0: float,
                  ratios=None, max_shift: float = 0.03, sigma_range: tuple[float, float] = (0.6, 1.6),
                  offset: bool = True, fixed_below: float | None = 3.0) -> GaussFit:
    """Fit K Gaussians at fixed relative `centres` (one shared shift, one shared σ) + optional constant.

    Areas (and the constant) are linear: for each (shift, σ) they are solved exactly, so there are no
    amplitude starting guesses and an absent line gives area ≈ 0 ± σ (negative values allowed).
    (shift, σ) are bounded: |shift| ≤ max_shift, σ in sigma_range × sigma0; a coarse grid picks the
    start, then a bounded least-squares refines it.
    `ratios`: fix the relative areas (e.g. 7:5:3 for the O I 777.4 triplet); one area is then fitted.
    Pixels used: `m` & finite & s > 0.

    Weak or absent lines: with no line the free (shift, σ) wander to their bounds and the quoted error is
    too small (synthetic test: 0.018 vs a true scatter of 0.032). So if the free fit is at a bound or its
    detection is below `fixed_below` σ, the reported values come from a FIXED-shape fit (shift 0, σ = sigma0),
    which is linear: unbiased, with a correct error. `fixed_shape` marks this; `dchi2`/`det_sigma` stay
    those of the free fit. `fixed_below=None` disables the fallback.
    """
    centres = np.atleast_1d(np.asarray(centres, dtype=float))
    K = len(centres)
    m = m & np.isfinite(y) & np.isfinite(s) & (s > 0)
    namp = 1 if ratios is not None else K
    npar = namp + int(offset) + 2
    if m.sum() < npar + 3 or not np.isfinite(sigma0) or sigma0 <= 0:
        return _gauss_fail(wl, K, m)
    r = None if ratios is None else np.asarray(ratios, dtype=float) / np.sum(ratios)
    ym, sm, wm = y[m], s[m], wl[m]

    def design(w, sh, sg):
        G = [gaussian(w, c + sh, sg) for c in centres]
        cols = [np.sum([ri * g for ri, g in zip(r, G)], 0)] if r is not None else G
        if offset:
            cols.append(np.ones_like(w))
        return np.column_stack(cols)

    def solve(sh, sg):
        A = design(wm, sh, sg) / sm[:, None]
        coef = np.linalg.lstsq(A, ym / sm, rcond=None)[0]
        return coef, ym / sm - A @ coef

    lo = np.array([-max_shift, sigma0 * sigma_range[0]])
    hi = np.array([max_shift, sigma0 * sigma_range[1]])
    grid = [(a_, b_) for a_ in np.linspace(lo[0], hi[0], 9) for b_ in np.linspace(lo[1], hi[1], 5)]
    x0 = np.array(min(grid, key=lambda p: float(np.sum(solve(*p)[1] ** 2))))
    x0 = np.clip(x0, lo + 1e-9, hi - 1e-9)
    sol = least_squares(lambda p: solve(*p)[1], x0, bounds=(lo, hi), x_scale=[sigma0 * 0.1, sigma0 * 0.1])
    sh, sg = sol.x
    coef, res = solve(sh, sg)
    c2 = float(res @ res)

    # covariance of (amplitudes, offset, shift, σ) from the weighted Jacobian at the solution
    X = design(wl, sh, sg)
    h = 1e-6
    dsh = (design(wl, sh + h, sg) @ coef - design(wl, sh - h, sg) @ coef) / (2 * h)
    dsg = (design(wl, sh, sg + h) @ coef - design(wl, sh, sg - h) @ coef) / (2 * h)
    J = np.column_stack([X, dsh, dsg])
    Jw = J[m] / sm[:, None]
    sc = np.sqrt((Jw ** 2).sum(0))
    sc[sc == 0] = 1.0
    cov = np.linalg.pinv((Jw / sc).T @ (Jw / sc)) / np.outer(sc, sc)
    gain_all = np.zeros((J.shape[1], len(wl)))
    gain_all[:, m] = cov @ (Jw / sm[:, None]).T          # ∂params/∂y on the fitted pixels

    amp, amp_cov = coef[:namp], cov[:namp, :namp]
    if r is not None:
        total, total_err = float(amp[0]), float(np.sqrt(max(amp_cov[0, 0], 0)))
        areas, areas_err = total * r, total_err * r
        gain = gain_all[0]
    else:
        total = float(amp.sum())
        total_err = float(np.sqrt(max(amp_cov.sum(), 0)))
        areas, areas_err = amp, np.sqrt(np.clip(np.diag(amp_cov), 0, None))
        gain = gain_all[:namp].sum(0)

    # χ² without the line (offset only, or nothing)
    if offset:
        c0 = float(np.sum(((ym - np.average(ym, weights=1 / sm ** 2)) / sm) ** 2))
    else:
        c0 = float(np.sum((ym / sm) ** 2))
    at_bound = bool(np.any(np.isclose(sol.x, lo, rtol=0, atol=0.01 * (hi - lo)) |
                        np.isclose(sol.x, hi, rtol=0, atol=0.01 * (hi - lo))))
    det = detection_sigma(c0 - c2, namp + 2, total)
    out = GaussFit(total=total, total_err=total_err, areas=areas, areas_err=areas_err,
                   offset=float(coef[namp]) if offset else 0.0,
                   shift=float(sh), shift_err=float(np.sqrt(max(cov[-2, -2], 0))),
                   sigma=float(sg), sigma_err=float(np.sqrt(max(cov[-1, -1], 0))),
                   chi2_red=c2 / max(int(m.sum()) - npar, 1), dchi2=c0 - c2, dof_line=namp + 2,
                   gain=gain, model=X @ coef, fit_mask=m, at_bound=at_bound, ok=True, det_sigma=det)
    if fixed_below is None or (not at_bound and det >= fixed_below):
        return out

    # fixed-shape fit: shift 0, σ = sigma0, amplitudes (+ offset) linear
    Xf = design(wl, 0.0, sigma0)
    Aw = Xf[m] / sm[:, None]
    covf = np.linalg.pinv(Aw.T @ Aw)
    cf = covf @ Aw.T @ (ym / sm)
    rf = ym / sm - Aw @ cf
    gf = np.zeros((Xf.shape[1], len(wl)))
    gf[:, m] = covf @ (Aw / sm[:, None]).T
    if r is not None:
        out.total, out.total_err = float(cf[0]), float(np.sqrt(max(covf[0, 0], 0)))
        out.areas, out.areas_err, out.gain = out.total * r, out.total_err * r, gf[0]
    else:
        out.total, out.total_err = float(cf[:namp].sum()), float(np.sqrt(max(covf[:namp, :namp].sum(), 0)))
        out.areas, out.areas_err = cf[:namp], np.sqrt(np.clip(np.diag(covf)[:namp], 0, None))
        out.gain = gf[:namp].sum(0)
    out.offset = float(cf[namp]) if offset else 0.0
    out.shift, out.shift_err, out.sigma, out.sigma_err = 0.0, np.nan, float(sigma0), np.nan
    out.chi2_red = float(rf @ rf) / max(int(m.sum()) - (namp + int(offset)), 1)
    out.model = Xf @ cf
    out.fixed_shape = True
    return out


def detection_sigma(dchi2: float, dof: int, sign: float = 1.0) -> float:
    """Gaussian-equivalent significance of a Δχ² with `dof` extra parameters, signed by the line area.

    Uses log-probabilities, so very strong lines do not overflow (σ ≈ √Δχ² for large Δχ²).
    """
    if not np.isfinite(dchi2) or dof < 1:
        return np.nan
    logp = float(chi2_dist.logsf(max(dchi2, 0.0), dof)) - np.log(2.0)   # two-sided: Δχ²=9, dof=1 -> 3σ
    if not np.isfinite(logp):
        z = float(np.sqrt(max(dchi2, 0.0)))
    else:
        z = float(-ndtri_exp(logp)) if logp < np.log(0.5) else 0.0
    return float(np.copysign(max(z, 0.0), sign))


# --------------------------------------------------------------------------- two-Gaussian line model
TWO_GAUSS_PARAMS = ('centre', 'sigma1', 'sep', 'sigma2')   # core centre/σ, red-component offset/σ [nm]


def two_gaussians(wl: FloatArray, c: float, s1: float, dc: float, s2: float) -> list[FloatArray]:
    """Unit-area core Gaussian at c (σ1) and a second Gaussian at c + dc (σ2, dc ≥ 0: the red tail)."""
    return [gaussian(wl, c, s1), gaussian(wl, c + dc, s2)]


@dataclass
class LineFit:
    total: float              # summed area of both components [y units × nm]
    total_err: float          # 1-σ random, from the fit covariance
    amps: FloatArray          # (2,) component areas
    params: FloatArray        # (centre, sigma1, sep, sigma2) [nm]
    params_err: FloatArray
    offset: float
    chi2_red: float
    dchi2: float              # χ²(offset only) − χ²(full)
    dof_line: int
    det_sigma: float          # detection significance of the free fit (signed)
    gain: FloatArray          # (nw,) ∂total/∂y_i
    model: FloatArray         # fitted model on wl
    fit_mask: NDArray[np.bool_]
    at_bound: bool            # free fit: core centre or σ1 within 1% of its bound
    ok: bool
    fixed_shape: bool = False
    bg_coef: FloatArray | None = None   # baseline coefficients: [const, slope,] then one per extra bg column
    amps_err: FloatArray | None = None     # (2,) 1-σ of the two areas (diagnostic; fallback: the shared area split)
    bg_coef_err: FloatArray | None = None  # 1-σ of bg_coef (diagnostic)
    dof: int = 0                           # pixels − fitted parameters (denominator of chi2_red)

    @property
    def frac2(self) -> float:
        return float(self.amps[1] / self.total) if self.total else np.nan


def _line_fail(wl, m) -> LineFit:
    nan4 = np.full(4, np.nan)
    return LineFit(np.nan, np.nan, np.full(2, np.nan), nan4, nan4, np.nan, np.nan, np.nan, 0, np.nan,
                   np.full_like(wl, np.nan), np.full_like(wl, np.nan), m, False, False)


def _linear_fit(Xm: FloatArray, ym: FloatArray, sm: FloatArray):
    """Weighted linear LS on fitted pixels: (coef, cov, chi², gain rows ∂coef/∂y_m)."""
    Aw = Xm / sm[:, None]
    sc = np.sqrt((Aw ** 2).sum(0))
    sc[sc == 0] = 1.0
    cov = np.linalg.pinv((Aw / sc).T @ (Aw / sc)) / np.outer(sc, sc)
    coef = cov @ Aw.T @ (ym / sm)
    r = ym / sm - Aw @ coef
    return coef, cov, float(r @ r), cov @ (Aw / sm[:, None]).T


def fit_two_gaussians(wl: FloatArray, y: FloatArray, s: FloatArray, m: NDArray[np.bool_], p0, lo, hi,
                      fixed=None, fixed_below: float | None = 3.0, offset: bool = True,
                      tied: tuple[float, float] | None = None, nonneg: bool = False,
                      components: tuple | None = None, slope: bool = False,
                      bg_cols: list | None = None) -> LineFit:
    """Fit y = A1·G(c, σ1) + A2·G(c+dc, σ2) [+ const] on pixels m. Brightness = A1 + A2.

    p0, lo, hi : (centre, sigma1, sep, sigma2) start and bounds. Amplitudes are linear (solved exactly
                 for each shape), so weak or absent lines give total ≈ 0 ± σ; A2 may be negative.
    tied       : (d, k): sep = d·σ1 and σ2 = k·σ1, so only (centre, σ1) are nonlinear while both amplitudes
                 stay free. Stable at moderate SNR (the fully free fit reads +3% high at SNR 24, +9% at 12).
                 p0/lo/hi then still have 4 entries; only the first two are used.
    nonneg     : both amplitudes ≥ 0 (for defining a reference shape: stops the two components from
                 cancelling each other). The covariance is then that of the unconstrained solution.
    components : (offsets, weights) for a multiplet: the two-Gaussian shape is repeated at c + offset_j with
                 fixed relative weights w_j (normalised to sum 1), so A1, A2 are the core and tail areas of the
                 whole multiplet and the brightness is still A1 + A2. `centre` is that of the offset-0 line.
    slope      : add a linear background term (λ - mean λ of the fitted pixels) next to the constant.
    bg_cols    : extra background columns on the `wl` grid (e.g. a background template), each with a free
                 linear scale; their coefficients are in LineFit.bg_coef after [const, slope].
    fixed      : (centre, sigma1, sep, sigma2, frac2) fallback shape. If the free fit is at a bound or
                 below `fixed_below` σ, the reported total comes from this fixed shape (one linear
                 amplitude): unbiased with a correct error. `fixed_shape` marks it.
    """
    m = m & np.isfinite(y) & np.isfinite(s) & (s > 0)
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    nb0 = int(offset) + int(bool(slope and offset))         # polynomial baseline columns: const [, slope]
    extra = [] if bg_cols is None else [np.nan_to_num(np.asarray(c, float)) for c in bg_cols]
    nb = nb0 + len(extra)
    npar = (2 if tied is not None else 4) + 2 + nb
    if m.sum() < npar + 3:
        return _line_fail(wl, m)
    wm, ym, sm = wl[m], y[m], s[m]
    w0 = float(np.mean(wm))
    if components is None:
        offs, wts = np.zeros(1), np.ones(1)
    else:
        offs, wts = np.asarray(components[0], float), np.asarray(components[1], float)
        wts = wts / wts.sum()

    def profile(w, c, s1, dc, s2):
        """[core, tail] columns of the (multiplet) line, each of unit area."""
        g1 = sum(wj * gaussian(w, c + oj, s1) for oj, wj in zip(offs, wts))
        g2 = sum(wj * gaussian(w, c + oj + dc, s2) for oj, wj in zip(offs, wts))
        return [g1, g2]

    def base(w):
        """Background columns on `w` (either the fitted pixels wm or the full grid wl)."""
        sub = w is wm
        return [np.ones_like(w), w - w0][:nb0] + [c[m] if sub else c for c in extra]

    nfree = 2 if tied is not None else 4

    def full(q):
        if tied is None:
            return q
        return np.array([q[0], q[1], tied[0] * q[1], tied[1] * q[1]])

    def X(w, q):
        return np.column_stack(profile(w, *full(q)) + base(w))

    def solve(q, A_unscaled):
        A = A_unscaled / sm[:, None]
        if not nonneg:
            return np.linalg.lstsq(A, ym / sm, rcond=None)[0]
        # line areas ≥ 0, baseline free
        lb = np.r_[0.0, 0.0, np.full(nb, -np.inf)]
        return lsq_linear(A, ym / sm, bounds=(lb, np.full(2 + nb, np.inf))).x

    def resid(q):
        A = X(wm, q)
        return ym / sm - (A / sm[:, None]) @ solve(q, A)

    best = None
    p0 = np.asarray(p0, float)[:nfree]
    lo, hi = lo[:nfree], hi[:nfree]
    for f in (1.0, 0.7, 1.4):                      # a few starts in core width
        x = p0.copy()
        x[1] *= f
        x = np.clip(x, lo + 1e-9, hi - 1e-9)
        r = least_squares(resid, x, bounds=(lo, hi), x_scale=np.maximum(hi - lo, 1e-6) * 0.1)
        if best is None or r.cost < best.cost:
            best = r
    q = best.x
    p = full(q)
    Xf = X(wl, q)
    coef, _, c2, _ = _linear_fit(Xf[m], ym, sm)
    if nonneg:
        coef = solve(q, Xf[m])
        rr = ym / sm - (Xf[m] / sm[:, None]) @ coef
        c2 = float(rr @ rr)

    # full covariance of (A1, A2, [const], c, σ1, dc, σ2) from the weighted Jacobian
    h = 1e-6
    dcols = []
    for j in range(nfree):
        dq = np.zeros(nfree)
        dq[j] = h
        dcols.append((X(wl, q + dq) @ coef - X(wl, q - dq) @ coef) / (2 * h))
    J = np.column_stack([Xf] + dcols)
    Jw = J[m] / sm[:, None]
    sc = np.sqrt((Jw ** 2).sum(0))
    sc[sc == 0] = 1.0
    cov = np.linalg.pinv((Jw / sc).T @ (Jw / sc)) / np.outer(sc, sc)
    gain_all = np.zeros((J.shape[1], len(wl)))
    gain_all[:, m] = cov @ (Jw / sm[:, None]).T
    total = float(coef[0] + coef[1])
    total_err = float(np.sqrt(max(cov[0, 0] + cov[1, 1] + 2 * cov[0, 1], 0)))
    nl = Xf.shape[1]
    qerr = np.sqrt(np.clip(np.diag(cov)[nl:nl + nfree], 0, None))
    perr = qerr if tied is None else np.array([qerr[0], qerr[1], tied[0] * qerr[1], tied[1] * qerr[1]])
    if nb:
        c0 = _linear_fit(np.column_stack(base(wm)), ym, sm)[2]   # χ² of the baseline alone
    else:
        c0 = float(np.sum((ym / sm) ** 2))
    dchi2 = c0 - c2
    det = detection_sigma(dchi2, 2 + nfree, total)
    span = hi - lo
    near = (np.abs(q - lo) < 0.01 * span) | (np.abs(q - hi) < 0.01 * span)
    at_bound = bool(near[:2].any())          # core centre / σ1; sep = 0 or σ2 at a bound are benign
    out = LineFit(total=total, total_err=total_err, amps=coef[:2].copy(), params=p.copy(), params_err=perr,
                  offset=float(coef[2]) if nb0 else 0.0, chi2_red=c2 / max(int(m.sum()) - npar, 1),
                  dchi2=dchi2, dof_line=2 + nfree, det_sigma=det, gain=gain_all[0] + gain_all[1], model=Xf @ coef,
                  fit_mask=m, at_bound=at_bound, ok=True, bg_coef=np.asarray(coef[2:], float).copy(),
                  amps_err=np.sqrt(np.clip(np.diag(cov)[:2], 0, None)),
                  bg_coef_err=np.sqrt(np.clip(np.diag(cov)[2:nl], 0, None)), dof=max(int(m.sum()) - npar, 1))
    if fixed is None or fixed_below is None or (not at_bound and det >= fixed_below):
        return out

    # fixed-shape fallback: one amplitude for the fixed two-component profile
    fc, fs1, fdc, fs2, ff2 = fixed
    g1, g2 = profile(wl, fc, fs1, fdc, fs2)
    cols = [(1 - ff2) * g1 + ff2 * g2] + base(wl)
    Xx = np.column_stack(cols)
    cf, covf, c2f, gf = _linear_fit(Xx[m], ym, sm)
    gain = np.zeros(len(wl))
    gain[m] = gf[0]
    out.total, out.total_err = float(cf[0]), float(np.sqrt(max(covf[0, 0], 0)))
    out.amps = np.array([(1 - ff2) * cf[0], ff2 * cf[0]])
    out.params, out.params_err = np.array([fc, fs1, fdc, fs2]), np.full(4, np.nan)
    out.offset = float(cf[1]) if nb0 else 0.0
    out.bg_coef = np.asarray(cf[1:], float).copy()
    out.amps_err = np.array([1 - ff2, ff2]) * out.total_err
    out.bg_coef_err = np.sqrt(np.clip(np.diag(covf)[1:], 0, None))
    out.dof = max(int(m.sum()) - len(cf), 1)
    out.chi2_red = c2f / out.dof
    out.gain, out.model, out.fixed_shape = gain, Xx @ cf, True
    return out

