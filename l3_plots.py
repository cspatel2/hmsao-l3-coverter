"""Plot functions for the L3 pipeline. Each takes arrays / step results (not files), so the same functions
serve quick-looks and thesis figures. Not run on its own.

Run (from l3_converter/), through the scripts that use it:
  python quicklook_l3.py 20251116 6300                      # fig_keograms, fig_frame_fits
  python plot_oi_keograms.py 20260301                       # keogram

  keogram            one (time × za) panel on a given axis
  fig_keograms       brightness and fit-quality keograms for one L3 file (tag = '6300', '5577', ...)
  fig_frame_fits     data + background, emission + Gaussian, residual: one column per frame
"""
from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, LogNorm, Normalize, TwoSlopeNorm

RAYLEIGH = 1e6 / (4 * np.pi)            # photons/s.cm2.sr per R

# colours: reference palette (dataviz skill), first three categorical slots + text inks
INK = '#191919'
INK2 = '#666666'
C_BG = '#f47230'        # background model (orange, slot 2)
C_LINE = '#257de0'      # Gaussian model (blue, slot 1)
C_WIN = '#00b894'       # window-sum region (aqua, slot 3)
MASK_GREY = '#e6e6e6'
NAN_GREY = '#f4f4f4'

# sequential: one hue light -> dark (blue for magnitude, orange for the second context); diverging blue-gray-red
BLUES = LinearSegmentedColormap.from_list('seq_blue', ['#eef5fe', '#cce3fd', '#84b9f3', '#338ced', '#2370cd',
                                                       '#1757ac', '#0e3d7e'])
ORANGES = LinearSegmentedColormap.from_list('seq_orange', ['#fff3ec', '#fcd2bb', '#f8a77c', '#f47230', '#c9521a',
                                                           '#8f3a12'])
DIVERGING = LinearSegmentedColormap.from_list('div_blue_red', ['#0e3d7e', '#338ced', '#efefef', '#ec4647', '#8f1d1e'])
for cm in (BLUES, ORANGES, DIVERGING):
    cm.set_bad(NAN_GREY)


def _style(ax):
    ax.tick_params(colors=INK2, labelcolor=INK, labelsize=8)
    for sp in ax.spines.values():
        sp.set_color(INK2)
        sp.set_linewidth(0.6)


def times(tstamp: np.ndarray) -> np.ndarray:
    return (np.asarray(tstamp) * 1e9).astype('datetime64[ns]')


def _cell_edges(ts: np.ndarray, gap: float = 3.0) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Split frame times (s) into runs without data gaps and return (indices, cell edges) per run.

    A gap is a spacing > `gap` × the local spacing (median of the 10 neighbouring spacings), so a
    cadence that changes during the day (15 s in bright twilight, 120 s at night) is not a gap.
    Cell edges are midpoints between frames; a run's end cells extend half the local spacing.
    """
    d = np.diff(ts)
    if len(d) == 0:
        return [np.arange(len(ts))], [np.array([ts[0] - 30, ts[0] + 30])]
    pad = np.pad(d, 5, mode='edge')
    local = np.array([np.median(pad[i:i + 11]) for i in range(len(d))])
    # the gap itself must not set the local spacing: use the smaller neighbour run median
    left = np.array([np.median(d[max(i - 5, 0):i]) if i > 0 else d[i] for i in range(len(d))])
    right = np.array([np.median(d[i + 1:i + 6]) if i < len(d) - 1 else d[i] for i in range(len(d))])
    local = np.minimum(local, np.maximum(left, right))
    cut = np.where(d > gap * local)[0]
    idx, edges = [], []
    for p in np.split(np.arange(len(ts)), cut + 1):
        tp = ts[p]
        if len(p) == 1:
            h = 0.5 * float(np.median(d))
            e = np.array([tp[0] - h, tp[0] + h])
        else:
            mid = 0.5 * (tp[1:] + tp[:-1])
            e = np.concatenate([[tp[0] - (mid[0] - tp[0])], mid, [tp[-1] + (tp[-1] - mid[-1])]])
        idx.append(p)
        edges.append(e)
    return idx, edges


def keogram(ax, tstamp, za, Z, cmap, norm, label: str, fig=None, sza=None, sza_marks=(96, 108)):
    """Time on x, za on y, Z (nt, nz) as colour. Each frame is drawn as its own cell (edges halfway to its
    neighbours); data gaps (> 3× the local frame spacing) stay blank. Optional dashed lines where SZA
    crosses `sza_marks`."""
    ts = np.asarray(tstamp, dtype=float)
    t = times(ts)
    Zp = np.ma.masked_invalid(np.asarray(Z, dtype=float).T)
    za = np.asarray(za, dtype=float)
    dz = np.diff(za)
    zedge = np.concatenate([[za[0] - dz[0] / 2], 0.5 * (za[1:] + za[:-1]), [za[-1] + dz[-1] / 2]])
    im = None
    for p, e in zip(*_cell_edges(ts)):
        im = ax.pcolormesh(times(e), zedge, Zp[:, p], cmap=cmap, norm=norm, shading='flat', rasterized=True)
    if sza is not None:
        for mark in sza_marks:
            cross = np.where(np.diff(np.sign(np.asarray(sza) - mark)) != 0)[0]
            for c in cross:
                ax.axvline(t[c], color=INK2, lw=0.8, ls='--')
    ax.set_ylabel('za [deg]', color=INK, fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    _style(ax)
    cb = (fig or ax.figure).colorbar(im, ax=ax, pad=0.01, fraction=0.03)
    cb.set_label(label, color=INK, fontsize=8)
    cb.ax.tick_params(labelsize=7, colors=INK2, labelcolor=INK)
    cb.outline.set_linewidth(0.5)
    return im


def fig_keograms(ds, tag: str, title: str = '', vmax_pct: float = 99.0):
    """Keograms from an L3 dataset (annoray/xarray-like): brightness [R] and fit quality.

    Panels: SZA, brightness (R), SNR, brightness ÷ window sum, line width ÷ template/reference width (if
    present), background-fit χ² (if present, else detection σ), line-fit χ², quality flags (bit names from
    the file's flag_masks / flag_meanings).
    """
    ts, za, sza = ds.tstamp.values, ds.za.values, ds.sza.values
    B = ds[tag].values / RAYLEIGH
    snr = ds[tag].values / ds[f'{tag}_total_err'].values
    ratio = ds[tag].values / ds[f'{tag}_window_sum'].values
    bgc = ds[f'{tag}_bg_chi2'].values if f'{tag}_bg_chi2' in ds.data_vars else None
    det = ds[f'{tag}_det_sigma'].values
    lc = ds[f'{tag}_chi2'].values
    q = ds[f'{tag}_quality'].values.astype(float)
    q[~np.isfinite(B)] = np.nan
    s1 = ds.attrs.get(f'{tag}_template_sigma1_nm', ds.attrs.get(f'{tag}_reference_sigma1_nm'))
    wsc = (ds[f'{tag}_width'].values / np.asarray(s1, float)[None, :]
           if s1 is not None and f'{tag}_width' in ds.data_vars else None)
    if wsc is not None:
        wsc = np.where(ds[f'{tag}_fixed_shape'].values > 0, np.nan, wsc)   # fixed shape: width not measured

    n = 8 if wsc is not None else 7
    fig, axs = plt.subplots(n, 1, figsize=(11, 2.15 * n), sharex=True,
                            gridspec_kw=dict(height_ratios=[0.6] + [1] * (n - 1)))
    t = times(ts)
    # SZA strip with the processing regions
    ax = axs[0]
    ax.plot(t, sza, color=INK, lw=1.2)
    for lo, hi, lab in [(0, 96, 'NaN (SZA < 96°)'), (96, 108, 'twilight'), (108, 180, 'night')]:
        ax.axhspan(lo, hi, color={'twilight': '#fcd2bb', 'night': '#cce3fd'}.get(lab, MASK_GREY), lw=0, zorder=0)
    ax.set_ylim(np.nanmin(sza) - 2, np.nanmax(sza) + 2)
    ax.invert_yaxis()
    ax.set_ylabel('SZA [deg]', color=INK, fontsize=9)
    ax.set_title('shading: grey NaN (SZA < 96°) · orange twilight 96–108° · blue night > 108°   '
                 '(dashed lines below: SZA 96° and 108°)', fontsize=8, color=INK2, loc='left')
    _style(ax)
    fig.colorbar(plt.cm.ScalarMappable(cmap=BLUES), ax=ax, pad=0.01, fraction=0.03).ax.set_visible(False)

    fin = B[np.isfinite(B)]
    vmax = np.percentile(fin, vmax_pct) if fin.size else 1
    keogram(axs[1], ts, za, B, BLUES, Normalize(0, vmax), f'{tag} brightness [R]', fig, sza)
    keogram(axs[2], ts, za, snr, BLUES, LogNorm(1, 100), 'SNR (total error)', fig, sza)
    keogram(axs[3], ts, za, ratio, DIVERGING, TwoSlopeNorm(1.0, 0.85, 1.15), 'line fit ÷ window sum', fig, sza)
    j = 4
    if wsc is not None:
        keogram(axs[j], ts, za, wsc, DIVERGING, TwoSlopeNorm(1.0, 0.7, 1.3), 'line width ÷ reference width', fig, sza)
        j += 1
    if bgc is not None:
        keogram(axs[j], ts, za, bgc, ORANGES, LogNorm(0.3, 10), 'background-fit χ²_red', fig, sza)
    else:
        keogram(axs[j], ts, za, det, BLUES, Normalize(0, 10), 'detection σ (≥ 3: detected)', fig, sza)
    keogram(axs[j + 1], ts, za, lc, ORANGES, LogNorm(0.3, 10), 'line-fit χ²_red', fig, sza)
    # quality: 0 clean, otherwise flagged (bits listed in the label)
    qcm = ListedColormap(['#ffffff', '#8f3a12'])
    qcm.set_bad(NAN_GREY)
    im = keogram(axs[-1], ts, za, np.where(np.isfinite(q), (q > 0).astype(float), np.nan), qcm,
                 BoundaryNorm([-0.5, 0.5, 1.5], 2), 'quality', fig, sza)
    cb = im.colorbar
    cb.set_ticks([0, 1])
    cb.set_ticklabels(['clean', 'flagged'])
    axs[-1].set_xlabel('time [UTC]', color=INK, fontsize=9)
    qi, valid = np.nan_to_num(q).astype(int), np.isfinite(q)
    qa = ds[f'{tag}_quality'].attrs
    masks = [int(x) for x in np.atleast_1d(qa.get('flag_masks', [1, 2, 4, 8, 16, 32]))]
    names = str(qa.get('flag_meanings', '')).split() or [str(b) for b in masks]
    parts = [f'{b} {nm.replace("_", " ")} ({100 * np.mean(((qi & b) > 0)[valid]):.1f}%)' for b, nm in zip(masks, names)]
    axs[-1].set_title('flag bits: ' + ', '.join(parts), fontsize=8, color=INK2, loc='left')
    fig.suptitle(title or f'{tag}: L3 brightness and fit quality', color=INK, fontsize=12, x=0.01, ha='left')
    fig.tight_layout()
    return fig


def fig_frame_fits(wl, frames: list[dict], setup, title: str = ''):
    """One column per frame. Each item of `frames`: dict(y=, result=FrameResult, k=za index, label=str).

    Rows: (a) data and fitted background (telluric masks grey, line mask aqua);
          (b) emission and Gaussian model; (c) (emission − model) / noise on the fitted pixels.
    """
    n = len(frames)
    fig, axs = plt.subplots(3, n, figsize=(3.4 * n, 8), sharex=True,
                            gridspec_kw=dict(height_ratios=[1.2, 1.2, 0.6]), squeeze=False)
    lm = setup.line_mask
    for j, fr in enumerate(frames):
        r, y = fr['result'], fr['y']
        bg, line = r.bg, r.line
        sc = 1 / RAYLEIGH                     # spectra shown in R/nm
        for i in range(3):
            ax = axs[i, j]
            for a_, b_ in setup.telluric:
                ax.axvspan(a_, b_, color=MASK_GREY, lw=0, zorder=0)
            ax.axvspan(*lm, color=C_WIN, alpha=0.12, lw=0, zorder=0)
            _style(ax)
        ax = axs[0, j]
        ax.plot(wl, y * sc, color=INK, lw=0.9, label='data')
        ax.plot(wl, bg.bg * sc, color=C_BG, lw=1.6, label='background fit')
        ax.set_title(fr.get('label', ''), fontsize=9, color=INK)
        ax = axs[1, j]
        ax.plot(wl, bg.emission * sc, color=INK, lw=0.9, label='emission (data − bg)')
        mfit = line.fit_mask
        ax.plot(wl[mfit], line.model[mfit] * sc, color=C_LINE, lw=1.6, label='line fit + const')
        ax.axhline(0, color=INK2, lw=0.5)
        v = r.values
        snr = v['brightness'] / v['total_err'] if v.get('total_err', 0) > 0 else np.nan
        ax.text(0.02, 0.97,
                f'line {v["brightness"] / RAYLEIGH:,.0f} ± {v["total_err"] / RAYLEIGH:,.0f} R\n'
                f'window {v["window_sum"] / RAYLEIGH:,.0f} R\n'
                f'SNR {snr:.0f}   det {v["det_sigma"]:.0f}σ\n'
                f'χ² bg {v["bg_chi2"]:.2f}  line {v["chi2"]:.2f}'
                + ('\nfixed shape' if v.get('fixed_shape') else ''),
                transform=ax.transAxes, va='top', fontsize=7.5, color=INK,
                bbox=dict(fc='white', ec='none', alpha=0.8, pad=1.5))
        ax = axs[2, j]
        with np.errstate(invalid='ignore'):
            res = (bg.emission - line.model) / bg.noise
        ax.plot(wl[mfit], res[mfit], color=INK, lw=0.8, drawstyle='steps-mid')
        ax.axhline(0, color=INK2, lw=0.5)
        ax.set_ylim(-4, 4)
        ax.set_xlabel('wavelength [nm]', color=INK, fontsize=8)
        ax.set_xlim(lm[0] - 0.25, lm[1] + 0.25)
    axs[0, 0].set_ylabel('R/nm', color=INK, fontsize=9)
    axs[1, 0].set_ylabel('R/nm', color=INK, fontsize=9)
    axs[2, 0].set_ylabel('residual / σ', color=INK, fontsize=9)
    h0, l0 = axs[0, 0].get_legend_handles_labels()
    h1, l1 = axs[1, 0].get_legend_handles_labels()
    fig.legend(h0 + h1, l0 + l1, loc='upper right', ncol=4, fontsize=8, frameon=False)
    fig.suptitle(title + '   (grey: telluric masks, aqua: line mask)', color=INK, fontsize=11, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


def fig_multiplet_fits(wl, frames: list[dict], setup, title: str = ''):
    """Joint-fit multiplet frames (e.g. O I 777.4), one column per frame.

    Each item of `frames`: dict(y=, s=, result=FrameResult, k=za index, label=str). `setup` needs lines,
    fit_range, bg_mask, window and components(k). Rows: (a) data, fitted background (template + linear) and
    full model; (b) emission (data − background) with the multiplet model and each line drawn separately;
    (c) (data − model) / noise on the fitted pixels. Grey: left out of the fit; aqua: window-sum range.
    """
    n = len(frames)
    fig, axs = plt.subplots(3, n, figsize=(3.4 * n, 8), sharex=True,
                            gridspec_kw=dict(height_ratios=[1.2, 1.2, 0.6]), squeeze=False)
    sc = 1 / RAYLEIGH
    xlim = (setup.fit_range[0] - 0.1, setup.fit_range[1] + 0.1)
    for j, fr in enumerate(frames):
        r, y, s, k = fr['result'], fr['y'], fr['s'], fr['k']
        line, bg, v = r.line, r.bg, r.values
        m = line.fit_mask
        for i in range(3):
            ax = axs[i, j]
            ax.axvspan(*setup.bg_mask, color=MASK_GREY, lw=0, zorder=0)
            ax.axvspan(*setup.window, color=C_WIN, alpha=0.10, lw=0, zorder=0)
            _style(ax)
        sel = (wl >= xlim[0]) & (wl <= xlim[1])
        ax = axs[0, j]
        ax.plot(wl[sel], y[sel] * sc, color=INK, lw=0.9, label='data')
        ax.plot(wl[sel], bg[sel] * sc, color=C_BG, lw=1.6, label='background (template + linear)')
        ax.plot(wl[m], line.model[m] * sc, color=C_LINE, lw=1.2, label='full model')
        ax.set_title(fr.get('label', ''), fontsize=9, color=INK)
        ax = axs[1, j]
        em, lm = y - bg, line.model - bg
        ax.plot(wl[sel], em[sel] * sc, color=INK, lw=0.9, drawstyle='steps-mid', label='emission (data − bg)')
        ax.fill_between(wl[sel], (em - s)[sel] * sc, (em + s)[sel] * sc, color=INK, alpha=0.10, lw=0, step='mid',
                        label='±1σ noise')
        ax.plot(wl[m], lm[m] * sc, color=C_LINE, lw=1.6, label='triplet model')
        # each line: same tied shape at c + offset_j, area ∝ w_j; scaled so the three add up to the model
        c, s1, sep, s2 = line.params
        f2 = line.frac2 if np.isfinite(line.frac2) else 0.0
        offs, w = setup.components(k)
        w = np.asarray(w, float) / np.sum(w)
        prof = [(1 - f2) * _gauss(wl, c + o, s1) + f2 * _gauss(wl, c + o + sep, s2) for o in offs]
        den = np.sum([wj * p[m].sum() for wj, p in zip(w, prof)])
        norm = lm[m].sum() / den if den else 0.0
        for jj, (wj, p) in enumerate(zip(w, prof)):
            ax.plot(wl[m], wj * p[m] * norm * sc, color=C_LINE, lw=0.8, ls='--',
                    label='single lines (7:5:3)' if jj == 0 else None)
        for o in offs:
            ax.axvline(c + o, color=INK2, lw=0.5, ls=':', zorder=1)
        ax.axhline(0, color=INK2, lw=0.5)
        snr = v['brightness'] / v['total_err'] if v['total_err'] > 0 else np.nan
        ax.text(0.02, 0.97,
                f'triplet {v["brightness"] / RAYLEIGH:,.0f} ± {v["total_err"] / RAYLEIGH:,.0f} R\n'
                f'window {v["window_sum"] / RAYLEIGH:,.0f} ± {v["window_sum_err"] / RAYLEIGH:,.0f} R\n'
                f'SNR {snr:.1f}   det {v["det_sigma"]:.1f}σ   χ² {v["chi2"]:.2f}\n'
                + (f'ratio {v["ratio_check"]:.2f} (7:5:3 → 0.875)' if np.isfinite(v['ratio_check'])
                   else 'fixed reference shape')
                + (f'\nquality {v["quality"]}' if v['quality'] else ''),
                transform=ax.transAxes, va='top', fontsize=7.5, color=INK,
                bbox=dict(fc='white', ec='none', alpha=0.8, pad=1.5))
        ax = axs[2, j]
        with np.errstate(invalid='ignore'):
            res = np.where(m, (y - line.model) / s, np.nan)
        ax.plot(wl[sel], res[sel], color=INK, lw=0.8, drawstyle='steps-mid')
        ax.axhline(0, color=INK2, lw=0.5)
        ax.set_ylim(-4, 4)
        ax.set_xlabel('wavelength [nm]', color=INK, fontsize=8)
        ax.set_xlim(*xlim)
        ax.xaxis.set_major_locator(plt.MultipleLocator(0.5))
    axs[0, 0].set_ylabel('R/nm', color=INK, fontsize=9)
    axs[1, 0].set_ylabel('R/nm', color=INK, fontsize=9)
    axs[2, 0].set_ylabel('residual / σ', color=INK, fontsize=9)
    h0, l0 = axs[0, 0].get_legend_handles_labels()
    h1, l1 = axs[1, 0].get_legend_handles_labels()
    fig.legend(h0 + h1, l0 + l1, loc='upper right', ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(1, 1))
    fig.suptitle(title + '\n(grey: left out of the fit, aqua: window-sum range, dotted: line positions)',
                 color=INK, fontsize=11, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    return fig


def fig_band_fits(wl, frames: list[dict], setup, title: str = ''):
    """N2+ band fits (line_intensity_calc_n2p7826), one column per frame.

    Each item of `frames`: dict(y=, s=, result=FrameResult, k=za index, label=str). Rows: (a) data, fitted
    background (template + linear) and full model; (b) emission (data − background) with the band model at the
    fitted (or fixed) T; (c) (data − model) / noise on the fitted pixels. Grey: masked (not N2+) lines.
    """
    n = len(frames)
    fig, axs = plt.subplots(3, n, figsize=(3.6 * n, 8), sharex=True,
                            gridspec_kw=dict(height_ratios=[1.2, 1.2, 0.6]), squeeze=False)
    sc = 1 / RAYLEIGH
    w = setup.wls
    xlim = (setup.fit_range[0] - 0.05, setup.fit_range[1] + 0.05)
    for j, fr in enumerate(frames):
        r, k = fr['result'], fr['k']
        y, s = fr['y'][setup.sl], fr['s'][setup.sl]
        v, bg, band = r.values, r.bg, r.band
        m = setup.fit & np.isfinite(y) & np.isfinite(s)
        for i in range(3):
            ax = axs[i, j]
            for lo, hi in setup.masks:
                ax.axvspan(lo, hi, color=MASK_GREY, lw=0, zorder=0)
            _style(ax)
        ax = axs[0, j]
        ax.plot(w, y * sc, color=INK, lw=0.8, label='data')
        ax.plot(w, bg * sc, color=C_BG, lw=1.4, label='background (template + linear)')
        ax.plot(w, (bg + band) * sc, color=C_LINE, lw=1.0, label='full model')
        ax.set_title(fr.get('label', ''), fontsize=9, color=INK)
        ax = axs[1, j]
        em = y - bg
        ax.plot(w, em * sc, color=INK, lw=0.8, drawstyle='steps-mid', label='emission (data − bg)')
        ax.fill_between(w, (em - s) * sc, (em + s) * sc, color=INK, alpha=0.10, lw=0, step='mid', label='±1σ noise')
        ax.plot(w, band * sc, color=C_LINE, lw=1.3, label='N₂⁺ (2,0) band model')
        ax.axhline(0, color=INK2, lw=0.5)
        Ttxt = (f'T {v["temperature"]:.0f} K ({v["temperature_lo"]:.0f}–{v["temperature_hi"]:.0f})'
                if v['fixed_T'] == 0 else f'T fixed at {r.T_used:.0f} K (< det threshold)')
        snr = v['brightness'] / v['total_err'] if v['total_err'] > 0 else np.nan
        ax.text(0.02, 0.97,
                f'band (total) {v["brightness"] / RAYLEIGH:,.0f} ± {v["total_err"] / RAYLEIGH:,.0f} R\n'
                f'on fitted pixels {v["window_brightness"] / RAYLEIGH:,.0f} ± '
                f'{v["window_brightness_err"] / RAYLEIGH:,.0f} R\n'
                f'{Ttxt}\nSNR {snr:.1f}   det {v["det_sigma"]:.1f}σ   χ² {v["chi2"]:.2f}'
                + (f'\nquality {v["quality"]}' if v['quality'] else ''),
                transform=ax.transAxes, va='top', fontsize=7.5, color=INK,
                bbox=dict(fc='white', ec='none', alpha=0.8, pad=1.5))
        ax = axs[2, j]
        with np.errstate(invalid='ignore'):
            res = np.where(m, (y - bg - band) / s, np.nan)
        ax.plot(w, res, color=INK, lw=0.7, drawstyle='steps-mid')
        ax.axhline(0, color=INK2, lw=0.5)
        ax.set_ylim(-4, 4)
        ax.set_xlabel('wavelength [nm]', color=INK, fontsize=8)
        ax.set_xlim(*xlim)
        ax.xaxis.set_major_locator(plt.MultipleLocator(1.0))
    axs[0, 0].set_ylabel('R/nm', color=INK, fontsize=9)
    axs[1, 0].set_ylabel('R/nm', color=INK, fontsize=9)
    axs[2, 0].set_ylabel('residual / σ', color=INK, fontsize=9)
    h0, l0 = axs[0, 0].get_legend_handles_labels()
    h1, l1 = axs[1, 0].get_legend_handles_labels()
    fig.legend(h0 + h1, l0 + l1, loc='upper right', ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(1, 1))
    fig.suptitle(title + '\n(grey: masked lines, not N₂⁺)', color=INK, fontsize=11, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    return fig


def _gauss(x, c, s):
    return np.exp(-0.5 * ((x - c) / s) ** 2) / (s * np.sqrt(2 * np.pi))


MODEL_COLOURS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#6a4ce2']   # palette slots 1-5, 7


def fig_model_comparison(wl, panels: list[dict], title: str = '', xlim=None):
    """Individual fits of several line models on the same emission spectra.

    Each item of `panels`: dict(label=str, emission=, noise=, fit_mask=, models={name: (model curve, note)}).
    Top row: emission (black) and every model. Bottom row: (emission − model)/noise per model, offset
    vertically and labelled, so identity never rests on colour alone.
    """
    n = len(panels)
    names = list(panels[0]['models'])
    fig, axs = plt.subplots(2, n, figsize=(3.6 * n, 9.5), sharex=True, squeeze=False,
                            gridspec_kw=dict(height_ratios=[1, 1.5]))
    for j, pnl in enumerate(panels):
        em, nz, m = pnl['emission'] / RAYLEIGH, pnl['noise'] / RAYLEIGH, pnl['fit_mask']
        ax = axs[0, j]
        ax.plot(wl, em, color=INK, lw=0.9, label='emission')
        for i, name in enumerate(names):
            curve, _ = pnl['models'][name]
            ax.plot(wl[m], curve[m] / RAYLEIGH, color=MODEL_COLOURS[i], lw=1.4, label=name)
        ax.axhline(0, color=INK2, lw=0.5)
        ax.set_title(pnl['label'], fontsize=9, color=INK)
        _style(ax)
        ax = axs[1, j]
        for i, name in enumerate(names):
            curve, note = pnl['models'][name]
            off = -5.0 * i
            with np.errstate(invalid='ignore'):
                r = (em - curve / RAYLEIGH) / nz
            ax.plot(wl[m], r[m] + off, color=MODEL_COLOURS[i], lw=0.8, drawstyle='steps-mid')
            ax.axhline(off, color=INK2, lw=0.4)
            ax.text(0.99, (off + 1.6 + 5 * (len(names) - 1)) / (5 * len(names)), f'{name}  {note}',
                    transform=ax.transAxes, ha='right', va='bottom', fontsize=7, color=INK)
        ax.set_ylim(-5.0 * (len(names) - 1) - 3, 3)
        ax.set_yticks([])
        ax.set_xlabel('wavelength [nm]', color=INK, fontsize=8)
        _style(ax)
        if xlim:
            ax.set_xlim(*xlim)
    axs[0, 0].set_ylabel('R/nm', color=INK, fontsize=9)
    axs[1, 0].set_ylabel('residual / σ (each model offset by 5)', color=INK, fontsize=9)
    h, l_ = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l_, loc='upper right', ncol=len(names) + 1, fontsize=8, frameon=False)
    fig.suptitle(title, color=INK, fontsize=11, x=0.01, ha='left')
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig
