"""N₂⁺ Meinel (2,0) band model, shared by make_aux_n2p7826.py, line_intensity_calc_n2p7826.py and
band_fraction_n2p7826.py.

Model of one spectrum (one tstamp, one za bin), data units per nm:

    y(λ) = B · P_T(λ) + background(λ)
    P_T(λ) = Σ_i S_i(T) · L(λ − c_i),    Σ_i S_i(T) = 1 over the WHOLE band (all PGOPHER lines)

  S_i(T)   relative line strengths from PGOPHER at rotational temperature T (vacuum wavenumbers -> air nm)
  c_i      = LAM0 + scale · (λ_i,air − LAM0) + delta: line position on the instrument wavelength scale
  L        unit-area instrument line shape: the O I 777.4 nm two-Gaussian shape of the same za bin
           (7774 reference) with its widths and offset multiplied by `width`:
           (1 − frac2)·G(0, width·σ1) + frac2·G(width·sep, width·σ2)
  B        TOTAL band brightness (whole band, also the part outside the window) [data units × nm];
           the part inside the observed window is B · f(T), f = band_fraction().

B enters linearly (as do the background terms), so for every T on a grid the best B and background are
solved exactly by weighted least squares (`profile_fit`); T is the grid minimum of χ², refined with a parabola.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.optimize import brentq
from scipy.special import gammaln

HERE = Path(__file__).resolve().parent
PGO_DEFAULT = HERE.parent / 'molecular' / 'pgo' / 'N2plus_2_0.pgo'
A_BAND = 4.058e4          # s⁻¹, Einstein A of N₂⁺ A²Π (v=2) -> X²Σ (v=0) (as molecular/mcmc_routine_pygopher_updated.py)
LAM0 = 784.0              # nm, pivot of the wavelength scale factor
T_GRID = np.arange(50.0, 1200.1, 5.0)   # K


# --------------------------------------------------------------------------- line list
def vac_to_air(lam_nm):
    """Vacuum -> air wavelength [nm] (Morton 2000 / Ciddor-type dispersion, standard air)."""
    s2 = (1e3 / np.asarray(lam_nm, float)) ** 2      # (1/µm)²
    n = 1 + 8.34254e-5 + 2.406147e-2 / (130 - s2) + 1.5998e-4 / (38.9 - s2)
    return np.asarray(lam_nm, float) / n


def synthesize(pgo_path: str | Path = PGO_DEFAULT, temps=T_GRID):
    """PGOPHER line list on a temperature grid.

    Returns lam_air (nl,) [nm], strength (nT, nl) normalised to sum 1 over all lines at each T, and the raw
    PGOPHER strength sum per T (constant if no lines are lost at the J limit). Lines at the same wavelength
    (degenerate transitions) are merged.
    """
    import astropy.units as u
    from pygopher.io import synthesize_pgo_observations
    temps = np.asarray(temps, float)
    per_t, keys = [], set()
    for T in temps:
        obs = synthesize_pgo_observations(str(pgo_path), temperature_k=float(T) * u.K, uncertainty=0.05 / u.cm,
                                          frequency_unit='cm-1').observations
        nu = np.array([o.frequency_value('cm-1') for o in obs])
        inten = np.array([o.intensity_value() or 0.0 for o in obs], float)
        k = np.round(1e7 / nu, 7)
        per_t.append((k, inten))
        keys.update(k.tolist())
    lam_vac = np.array(sorted(keys))
    idx = {v: i for i, v in enumerate(lam_vac)}
    S = np.zeros((len(temps), len(lam_vac)))
    raw = np.zeros(len(temps))
    for t, (k, inten) in enumerate(per_t):
        np.add.at(S[t], [idx[v] for v in k.tolist()], inten)
        raw[t] = inten.sum()
        S[t] /= raw[t]
    return vac_to_air(lam_vac), S, raw


def file_sha1(path: str | Path) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()[:12]


def strengths_at(S: np.ndarray, temps: np.ndarray, T: float) -> np.ndarray:
    """Line strengths at T (linear interpolation in the grid, clamped to its ends)."""
    t = np.clip((T - temps[0]) / (temps[1] - temps[0]), 0, len(temps) - 1)
    i = min(int(t), len(temps) - 2)
    w = t - i
    return (1 - w) * S[i] + w * S[i + 1]


# --------------------------------------------------------------------------- model
@dataclass
class Shape:
    """Instrument line shape of one za bin (from the 7774 reference) and the band's wavelength mapping."""
    sigma1: float
    sep: float
    sigma2: float
    frac2: float
    width: float = 1.0      # factor on sigma1, sep, sigma2
    delta: float = 0.0      # nm, offset at LAM0
    scale: float = 1.0      # wavelength scale factor about LAM0


def centres(lam_air: np.ndarray, sh: Shape) -> np.ndarray:
    return LAM0 + sh.scale * (lam_air - LAM0) + sh.delta


def line_matrix(wl: np.ndarray, lam_air: np.ndarray, sh: Shape, margin: float = 1.0):
    """(index of lines used, M (n_used, nw)): unit-area profile of each line within `margin` nm of the grid."""
    c = centres(lam_air, sh)
    use = np.where((c > wl[0] - margin) & (c < wl[-1] + margin))[0]
    x = wl[None, :] - c[use, None]
    s1, s2, sep = sh.width * sh.sigma1, sh.width * sh.sigma2, sh.width * sh.sep
    g1 = np.exp(-0.5 * (x / s1) ** 2) / (s1 * np.sqrt(2 * np.pi))
    g2 = np.exp(-0.5 * ((x - sep) / s2) ** 2) / (s2 * np.sqrt(2 * np.pi))
    return use, (1 - sh.frac2) * g1 + sh.frac2 * g2


def band_profiles(wl: np.ndarray, lam_air: np.ndarray, S: np.ndarray, sh: Shape) -> np.ndarray:
    """P_T(λ) for every row of S: (nT, nw) [1/nm]. ∫P dλ over the grid = fraction of the band on the grid."""
    use, M = line_matrix(wl, lam_air, sh)
    return np.atleast_2d(S)[:, use] @ M


def band_fraction(lam_air: np.ndarray, S: np.ndarray, lo: float, hi: float, sh: Shape | None = None) -> np.ndarray:
    """Fraction of the band strength whose line centres fall in [lo, hi] nm (instrument scale if `sh` given)."""
    c = lam_air if sh is None else centres(lam_air, sh)
    return np.atleast_2d(S)[:, (c >= lo) & (c <= hi)].sum(1)


# --------------------------------------------------------------------------- fit
@dataclass
class BandFit:
    ok: bool
    T: float = np.nan              # K, χ² minimum (parabola-refined); NaN if not constrained
    T_lo: float = np.nan           # Δχ² = 1 interval (grid resolution)
    T_hi: float = np.nan
    T_at_edge: bool = False        # minimum at the end of the T grid
    B: float = np.nan              # total band brightness at T
    B_err: float = np.nan          # 1σ: fit covariance at T, combined with the B change over the T interval
    B_err_fixedT: float = np.nan   # 1σ at fixed T (covariance only)
    chi2: float = np.nan           # χ² (not reduced) at the best T
    chi2_red: float = np.nan
    chi2_bg: float = np.nan        # χ² of the background alone
    det_sigma: float = np.nan      # Gaussian-equivalent significance of the band (Δχ², 2 extra parameters), sign of B
    bg_coef: np.ndarray | None = None
    model: np.ndarray | None = None      # full model on wl
    band: np.ndarray | None = None       # B · P_T on wl
    npix: int = 0


def _sigma_from_dchi2(dchi2: float, dof: int) -> float:
    if not np.isfinite(dchi2) or dchi2 <= 0:
        return 0.0
    lp = float(stats.chi2.logsf(dchi2, dof))        # log space: no floor for very bright frames
    if not np.isfinite(lp):                         # underflow: leading term of the asymptotic series (exact for dof 2)
        h = dof / 2
        lp = (h - 1) * np.log(dchi2 / 2) - dchi2 / 2 - float(gammaln(h))
    if lp > -600:
        return float(stats.norm.isf(np.exp(lp) / 2))
    return float(brentq(lambda z: stats.norm.logsf(z) + np.log(2) - lp, 1.0, 10 * np.sqrt(dchi2) + 10))


def profile_fit(y: np.ndarray, s: np.ndarray, m: np.ndarray, P: np.ndarray, bg_cols: list[np.ndarray],
                temps: np.ndarray, fixed_T_index: int | None = None, nonneg: bool = False) -> BandFit:
    """Weighted LSQ of y = B·P_T + Σ a_j bg_j for every T row of P; best T by χ².

    m: pixels used. bg_cols: background columns on the full grid. fixed_T_index: use only that T (no T fit).
    nonneg: B ≥ 0 (for reference fits; L3 values are unconstrained).
    """
    m = m & np.isfinite(y) & np.isfinite(s) & (s > 0)
    for b in bg_cols:
        m &= np.isfinite(b)
    n = int(m.sum())
    nb = len(bg_cols)
    if n < 3 * (nb + 2):
        return BandFit(ok=False, npix=n)
    w = 1.0 / s[m]
    yw = y[m] * w
    G = np.column_stack([b[m] * w for b in bg_cols])
    Q, _ = np.linalg.qr(G)
    ry = yw - Q @ (Q.T @ yw)
    chi2_bg = float(ry @ ry)
    Pw = P[:, m] * w[None, :]
    RP = Pw - (Pw @ Q) @ Q.T
    pp = np.einsum('ij,ij->i', RP, RP)
    py = RP @ ry
    with np.errstate(divide='ignore', invalid='ignore'):
        Bt = py / pp
        chi2_t = chi2_bg - py * py / pp
    if nonneg:
        chi2_t = np.where(Bt < 0, chi2_bg, chi2_t)
        Bt = np.maximum(Bt, 0)
    chi2_t = np.where(np.isfinite(chi2_t), chi2_t, np.inf)
    if fixed_T_index is not None:
        sel = np.zeros(len(temps), bool)
        sel[fixed_T_index] = True
        chi2_t = np.where(sel, chi2_t, np.inf)
    k = int(np.argmin(chi2_t))
    if not np.isfinite(chi2_t[k]):
        return BandFit(ok=False, npix=n)
    # T: parabola through the neighbours; Δχ² = 1 interval on the grid
    T = float(temps[k])
    edge = fixed_T_index is None and (k == 0 or k == len(temps) - 1)
    T_lo = T_hi = np.nan
    if fixed_T_index is None:
        if 0 < k < len(temps) - 1:
            c0, c1, c2 = chi2_t[k - 1], chi2_t[k], chi2_t[k + 1]
            den = c0 - 2 * c1 + c2
            if den > 0:
                T = float(temps[k] + 0.5 * (temps[1] - temps[0]) * (c0 - c2) / den)
        inside = np.where(chi2_t <= chi2_t[k] + 1.0)[0]
        T_lo, T_hi = float(temps[inside.min()]), float(temps[inside.max()])
        dB = float(np.max(np.abs(Bt[inside] - Bt[k])))
    else:
        dB = 0.0
    B_err_T = float(1 / np.sqrt(pp[k])) if pp[k] > 0 else np.nan
    # full solution at the best grid T (background coefficients, model)
    X = np.column_stack([P[k]] + list(bg_cols))
    coef, *_ = np.linalg.lstsq(X[m] * w[:, None], yw, rcond=None)
    if nonneg and coef[0] < 0:
        coef = np.concatenate([[0.0], np.linalg.lstsq(G, yw, rcond=None)[0]])
    model = np.where(np.all(np.isfinite(X), 1), X @ coef, np.nan)
    chi2 = float(chi2_t[k])
    dof = n - nb - (1 if fixed_T_index is not None else 2)
    det = _sigma_from_dchi2(chi2_bg - chi2, 1 if fixed_T_index is not None else 2) * np.sign(coef[0])
    return BandFit(ok=True, T=T, T_lo=T_lo, T_hi=T_hi, T_at_edge=edge, B=float(coef[0]),
                   B_err=float(np.hypot(B_err_T, dB)), B_err_fixedT=B_err_T, chi2=chi2, chi2_red=chi2 / max(dof, 1),
                   chi2_bg=chi2_bg, det_sigma=float(det), bg_coef=coef[1:], model=model, band=coef[0] * P[k], npix=n)


def fine_profiles(P: np.ndarray, temps: np.ndarray, step: float = 1.0):
    """P on a finer T grid. Line strengths are interpolated linearly in T, so P (linear in the strengths) is too."""
    tf = np.arange(temps[0], temps[-1] + 1e-9, step)
    t = np.clip((tf - temps[0]) / (temps[1] - temps[0]), 0, len(temps) - 1)
    i = np.minimum(t.astype(int), len(temps) - 2)
    w = (t - i)[:, None]
    return tf, (1 - w) * P[i] + w * P[i + 1]


@dataclass
class Posterior:
    """Marginal posterior of one spectrum: flat priors on B and the background coefficients (integrated out
    exactly: they enter linearly) and on T over the grid. p(T) ∝ exp(−χ²_min(T)/2) / sqrt(F_BB(T)), where F_BB is
    the Fisher information of B after projecting out the background. This is what an MCMC over
    (T, B, background) would sample, without sampling noise."""
    ok: bool
    T_med: float = np.nan
    T_lo: float = np.nan          # 15.87 % / 84.13 % points
    T_hi: float = np.nan
    T_mode: float = np.nan        # χ² minimum on the fine grid
    T_at_edge: bool = False       # 16-84 % interval touches the end of the grid
    B: float = np.nan             # posterior mean of B (marginal over T)
    B_err: float = np.nan         # posterior sd of B
    W: float = np.nan             # posterior mean of B·∫P over the fitted pixels (band brightness on those pixels)
    W_err: float = np.nan
    chi2: float = np.nan          # χ² at T_mode
    chi2_bg: float = np.nan
    det_sigma: float = np.nan
    npix: int = 0
    i_mode: int = -1


def posterior(y: np.ndarray, s: np.ndarray, m: np.ndarray, P: np.ndarray, bg_cols: list[np.ndarray],
              temps: np.ndarray, dwl: float) -> Posterior:
    """Grid posterior over T (rows of P on `temps`) with B and the background marginalised analytically."""
    m = m & np.isfinite(y) & np.isfinite(s) & (s > 0)
    for b in bg_cols:
        m &= np.isfinite(b)
    n = int(m.sum())
    if n < 3 * (len(bg_cols) + 2):
        return Posterior(ok=False, npix=n)
    w = 1.0 / s[m]
    yw = y[m] * w
    Q, _ = np.linalg.qr(np.column_stack([b[m] * w for b in bg_cols]))
    ry = yw - Q @ (Q.T @ yw)
    chi2_bg = float(ry @ ry)
    Pw = P[:, m] * w[None, :]
    RP = Pw - (Pw @ Q) @ Q.T
    pp = np.einsum('ij,ij->i', RP, RP)
    py = RP @ ry
    ok = pp > 0
    if not ok.any():
        return Posterior(ok=False, npix=n)
    Bt = np.where(ok, py / np.where(ok, pp, 1), np.nan)
    chi2 = np.where(ok, chi2_bg - py * Bt, np.inf)
    k = int(np.argmin(chi2))
    logp = np.where(ok, -0.5 * (chi2 - chi2[k]) - 0.5 * np.log(np.where(ok, pp, 1)), -np.inf)
    p = np.exp(logp - np.max(logp))
    p /= p.sum()
    cdf = np.cumsum(p)
    q = np.interp([0.1587, 0.5, 0.8413], cdf, temps)
    sP = P[:, m].sum(1) * dwl                         # ∫P over the fitted pixels, per T
    varB = np.where(ok, 1.0 / np.where(ok, pp, 1), 0)
    Bm = float(np.nansum(p * Bt))
    Bv = float(np.nansum(p * (varB + (Bt - Bm) ** 2)))
    Wt = Bt * sP
    Wm = float(np.nansum(p * Wt))
    Wv = float(np.nansum(p * (varB * sP ** 2 + (Wt - Wm) ** 2)))
    edge = bool(q[0] <= temps[0] + 1e-6 or q[2] >= temps[-1] - 1e-6)
    det = _sigma_from_dchi2(chi2_bg - chi2[k], 2) * np.sign(Bt[k])
    return Posterior(ok=True, T_med=float(q[1]), T_lo=float(q[0]), T_hi=float(q[2]), T_mode=float(temps[k]),
                     T_at_edge=edge, B=Bm, B_err=float(np.sqrt(Bv)), W=Wm, W_err=float(np.sqrt(Wv)),
                     chi2=float(chi2[k]), chi2_bg=chi2_bg, det_sigma=float(det), npix=n, i_mode=k)


def linear_bg(wl: np.ndarray, m: np.ndarray) -> list[np.ndarray]:
    """Constant and slope columns (slope centred on the fitted pixels)."""
    w0 = float(np.mean(wl[m])) if m.any() else float(np.mean(wl))
    return [np.ones_like(wl), wl - w0]


def robust_quad(x: np.ndarray, y: np.ndarray, good: np.ndarray, nit: int = 4):
    """Quadratic in x fitted to y[good] with 3·MAD clipping. Returns (smoothed y on x, bins kept)."""
    keep = good & np.isfinite(y)
    if keep.sum() < 4:
        return np.full_like(y, np.nanmedian(y[keep]) if keep.any() else np.nan), keep
    for _ in range(nit):
        pc = np.polyfit(x[keep], y[keep], 2)
        r = y - np.polyval(pc, x)
        mad = 1.4826 * np.nanmedian(np.abs(r[keep]))
        new = good & np.isfinite(y) & (np.abs(r) < 3 * max(mad, 1e-12))
        if new.sum() < 6 or np.array_equal(new, keep):
            break
        keep = new
    return np.polyval(np.polyfit(x[keep], y[keep], 2), x), keep
