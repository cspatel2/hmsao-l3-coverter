"""Shared code for the example-fit figures (paper figures): plot_oi_fits.py (O I lines) and plot_n2p_fits.py
(N2+ Meinel band). Not run on its own.

Run (from l3_converter/), through the two scripts that use it:
  python plot_oi_fits.py --dates 20251116 20260301          # -> plots/oi_fits.png, .pdf
  python plot_n2p_fits.py --dates 20251116                  # -> plots/n2p_fits.png, .pdf

Rows: features. Columns: SNR classes (default: the highest SNR, ~10, ~3).
Each panel shows one spectrum (one tstamp, one za bin) as the converter fits it:

  data             za-binned L1C intensity with its 1-sigma noise
  total fit        background + line model
  background       6300/5577: scaled day template (a + b·Δλ)·T(λ − δ) + c, plus the line fit's constant;
                   7774/7826: a·template + c + b·(λ − λ0) from the joint fit
  components       drawn on top of the background:
                     6300/5577  core Gaussian A1·G(c, σ1) and second Gaussian A2·G(c + d·σ1, k·σ1)
                     7774       the same two Gaussians for each of the three lines (weights 7:5:3)
                     7826       the individual rotational lines B·S_i(T)·L(λ − c_i) (lines above
                                --line-min of the strongest are drawn)
  residual         (data − total fit) / noise on the fitted pixels, below each panel
  grey bands       pixels left out of the fit: telluric absorption (6300/5577), the ~778.1 nm line (7774),
                   lines that are not N2+ (7826)

Frames are chosen from the L3 files: SNR = brightness / total_err, quality = 0 (also bit 32: exposure ≥ 1 s),
over all za bins (or only --za) and all --dates. 'max' takes the highest SNR; a number takes the frame
whose SNR is closest to it. Each frame is then refitted from the L1C with the converter's own setup
(prepare + process_frame) and the brightness is checked against the L3 file.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import annoray as ar
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import n2p_band as nb  # noqa: E402
from hmsao_l3_converter import FEATURES, L3Config, prepare  # noqa: E402
from l3_plots import C_BG, C_LINE, C_WIN, INK, INK2, MASK_GREY, RAYLEIGH, _style  # noqa: E402
from twilight import gaussian, line_chi2_limit  # noqa: E402

HERE = Path(__file__).resolve().parent
C_DATA = '#9c9c9c'
C_TOTAL = INK
C_CORE = C_LINE          # slot 1
C_WING = C_WIN           # slot 3 (second Gaussian)
LONG = {'6300': 'O I 630.0 nm', '5577': 'O I 557.7 nm', '7774': 'O I 777.4 nm',
        '7826': 'N$_2^+$ Meinel (2,0)'}


def parser(doc: str, features: list[str], out: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dates', nargs='+', default=['20251116', '20260301'])
    p.add_argument('--features', nargs='+', default=features, choices=features)
    p.add_argument('--snr', default='max,10,3', help="comma list of SNR targets ('max' or a number)")
    p.add_argument('--za', type=float, default=None, help='deg; only this za bin (default: all)')
    p.add_argument('--l1cdir', default='~/local_data/hmsao-v2/l1c')
    p.add_argument('--l3dir', default='~/local_data/hmsao-v2/l3')
    p.add_argument('--prefix', default='hmsaov2')
    p.add_argument('--template-dir', default=str(HERE / 'templates' / '1deg'))
    p.add_argument('--location', type=float, nargs=3, default=(67.84, 20.41, 420.0))
    p.add_argument('--line-min', type=float, default=0.03, help='7826: draw lines above this fraction of the strongest')
    p.add_argument('--out', default=str(HERE / 'plots' / out), help='output path without extension')
    return p


# --------------------------------------------------------------------------- frame selection
def l3_file(l3dir: Path, prefix: str, date: str, feature: str) -> Path | None:
    fns = sorted(l3dir.glob(f'**/{prefix}_l3_{date}_{feature}.nc'))
    return fns[0] if fns else None


def pick_frames(feature: str, dates, targets, a) -> list[dict | None]:
    """One frame per SNR target: dict(date, t, k, snr, B, err) from the L3 files (quality 0 only)."""
    rows = []
    for d in dates:
        fn = l3_file(Path(a.l3dir).expanduser(), a.prefix, d, feature)
        if fn is None:
            continue
        ds = ar.load_dataset(fn)
        B, E = ds[feature].values.astype(float), ds[f'{feature}_total_err'].values.astype(float)
        q = ds[f'{feature}_quality'].values
        za = ds.za.values
        with np.errstate(invalid='ignore', divide='ignore'):
            snr = B / E
        ok = np.isfinite(snr) & (q == 0)
        if a.za is not None:
            ok &= (np.abs(za - a.za) == np.min(np.abs(za - a.za)))[None, :]
        t, k = np.where(ok)
        rows += [dict(date=d, t=int(ti), k=int(ki), za=float(za[ki]), tstamp=float(ds.tstamp.values[ti]),
                      snr=float(snr[ti, ki]), B=float(B[ti, ki]), err=float(E[ti, ki])) for ti, ki in zip(t, k)]
    out = []
    if not rows:
        return [None] * len(targets)
    s = np.array([r['snr'] for r in rows])
    for tg in targets:
        j = int(np.argmax(s)) if tg == 'max' else int(np.argmin(np.abs(s - float(tg))))
        out.append(rows[j])
    return out


# --------------------------------------------------------------------------- per-feature model pieces
def pieces_oi_single(r, st, k):
    """(x, background, total, [(label, colour, style, component), ...], fit mask, excluded ranges)."""
    line, bg = r.line, r.bg
    m = line.fit_mask
    x = st.wl
    back = bg.bg + line.offset
    total = bg.bg + line.model
    c, s1, sep, s2 = line.params
    comps = [('core Gaussian', C_CORE, '-', line.amps[0] * gaussian(x, c, s1)),
             ('second Gaussian', C_WING, '--', line.amps[1] * gaussian(x, c + sep, s2))]
    span = (line.fit_mask.nonzero()[0][[0, -1]])
    rng = (st.window[0], st.window[1])
    return dict(x=x, y_bg=back, total=total, comps=comps, fit=m, model_span=(x[span[0]], x[span[1]]),
                xlim=rng, excl=list(st.telluric))


def pieces_oi7774(r, st, k):
    line = r.line
    x = st.wl
    c, s1, sep, s2 = line.params
    offs, w = st.components(k)
    w = np.asarray(w, float) / np.sum(w)
    comps = []
    for j, (o, wj) in enumerate(zip(offs, w)):
        lab = (j == 0)
        comps.append(('core Gaussian' if lab else None, C_CORE, '-', line.amps[0] * wj * gaussian(x, c + o, s1)))
        comps.append(('second Gaussian' if lab else None, C_WING, '--',
                      line.amps[1] * wj * gaussian(x, c + o + sep, s2)))
    return dict(x=x, y_bg=r.bg, total=line.model, comps=comps, fit=line.fit_mask, model_span=st.fit_range,
                xlim=st.fit_range, excl=[st.bg_mask],
                marks=[(c + o, f'{lam:.3f}') for o, lam in zip(offs, st.lines)])


def pieces_n2p(r, st, k, ref, line_min):
    x = st.wls
    rz = ref.za.values
    kr = int(np.argmin(np.abs(rz - st.za[k])))
    sh = nb.Shape(sigma1=float(ref.lsf_sigma1.values[kr]), sep=float(ref.lsf_sep.values[kr]),
                  sigma2=float(ref.lsf_sigma2.values[kr]), frac2=float(ref.lsf_frac2.values[kr]),
                  width=float(ref.width.values[kr]), delta=float(ref.delta.values[kr]) + st.day_shift,
                  scale=float(ref.scale.values[kr]))
    lam, S, temps = ref.line_wavelength.values, ref.line_strength.values, ref.temperature.values
    use, M = nb.line_matrix(x, lam, sh)
    lines = nb.strengths_at(S, temps, r.T_used)[use, None] * M          # per unit B
    tot = lines.sum(0)
    Bfit = float(r.band @ tot / (tot @ tot)) if (tot @ tot) > 0 else 0.0  # B of the drawn solution
    lines *= Bfit
    peak = np.nanmax(lines, 1)
    keep = peak >= line_min * np.nanmax(peak)
    comps = [('rotational lines' if i == 0 else None, C_CORE, '-', ln) for i, ln in enumerate(lines[keep])]
    fit = st.fit.copy()
    return dict(x=x, y_bg=r.bg, total=r.bg + r.band, comps=comps, fit=fit, model_span=st.fit_range,
                xlim=st.fit_range, excl=list(st.masks), nlines=(int(keep.sum()), len(use)))


# --------------------------------------------------------------------------- fitted values and fit statistics
def _R(x):
    """photons/s.cm2.sr -> R, as text."""
    return f'{x / RAYLEIGH:,.0f}'


def _sci(x, e):
    """(x ± e)×10^n, n from x."""
    n = int(np.floor(np.log10(abs(x)))) if x else 0
    return f'({x / 10 ** n:.2f} ± {e / 10 ** n:.2f})×10$^{{{n}}}$'


def _centre_width(line, what):
    c, s1 = line.params[:2]
    if line.fixed_shape:
        return [f'c = {c:.4f} nm ({what})', f'σ$_1$ = {s1 * 1e3:.1f} pm ({what})']
    ec, es1 = line.params_err[:2]
    return [f'c = {c:.4f} nm ± {ec * 1e3:.1f} pm', f'σ$_1$ = {s1 * 1e3:.1f} ± {es1 * 1e3:.1f} pm']


def stats_oi_single(r, st, k, v, opts):
    """(left lines, right lines) of fitted values (±1σ) and fit statistics for one panel."""
    L, bg = r.line, r.bg
    d, kk = st.tie(k)
    left = [f'B = A$_1$+A$_2$ = {_R(v["brightness"])} ± {_R(v["total_err"])} R',
            f'A$_1$ = {_R(L.amps[0])} ± {_R(L.amps_err[0])} R',
            f'A$_2$ = {_R(L.amps[1])} ± {_R(L.amps_err[1])} R',
            f'window sum = {_R(v["window_sum"])} ± {_R(v["window_sum_err"])} R',
            f'det = {v["det_sigma"]:.1f}σ   SNR = {v["brightness"] / v["total_err"]:.1f}']
    ea = np.sqrt(max(bg.cov[0, 0], 0.0))
    right = _centre_width(L, 'template') + [
        f'd = {d:.2f}, k = {kk:.2f} (template)' + ('   fixed-shape fallback' if L.fixed_shape else ''),
        f'line χ$^2_r$ = {L.chi2_red:.2f} (ν = {L.dof}),  limit '
        f'{line_chi2_limit(v["brightness"], v["err"], opts.line_chi2_max, opts.line_shape_tol):.1f}',
        f'bg χ$^2_r$ = {bg.chi2_red:.2f} (ν = {bg.n_fit - 4}),  a = {_sci(bg.a, ea)}']
    return left, right


def stats_oi7774(r, st, k, v, opts):
    L = r.line
    left = [f'B = A$_1$+A$_2$ = {_R(v["brightness"])} ± {_R(v["total_err"])} R',
            f'A$_1$ = {_R(L.amps[0])} ± {_R(L.amps_err[0])} R',
            f'A$_2$ = {_R(L.amps[1])} ± {_R(L.amps_err[1])} R',
            f'window sum = {_R(v["window_sum"])} ± {_R(v["window_sum_err"])} R',
            f'det = {v["det_sigma"]:.1f}σ   SNR = {v["brightness"] / v["total_err"]:.1f}']
    rc = v.get('ratio_check', np.nan)
    right = _centre_width(L, 'reference') + [
        f'spacing s = {st.scale[k]:.4f};  ratio check {rc:.2f} (7:5:3 → 0.875)' if np.isfinite(rc)
        else f'spacing s = {st.scale[k]:.4f}' + ('   fixed-shape fallback' if L.fixed_shape else ''),
        f'χ$^2_r$ = {L.chi2_red:.2f} (ν = {L.dof}),  limit '
        f'{line_chi2_limit(v["brightness"], v["err"], opts.line_chi2_max, opts.line_shape_tol):.1f}',
        f'bg: a = {L.bg_coef[2]:.3f} ± {L.bg_coef_err[2]:.3f} (template scale)']
    return left, right


def stats_n2p(r, st, k, v, opts, y, s):
    p = r.post
    fixed = bool(v['fixed_T'])
    nu = max(p.npix - (4 if fixed else 5), 1)
    # background-template scale and its 1σ at the T used (B and background solved jointly at that T)
    m = st.fit & np.isfinite(y) & np.isfinite(s) & (s > 0) & np.isfinite(st.Tpl[k])
    X = np.column_stack([r.band] + [c for c in nb.linear_bg(st.wls, m)] + [st.Tpl[k]])[m] / s[m, None]
    cov = np.linalg.pinv(X.T @ X)
    ea = float(np.sqrt(max(cov[-1, -1], 0.0)))
    left = [f'B whole band (model) = {_R(v["brightness"])} ± {_R(v["total_err"])} R',
            f'B in fit range = {_R(v["window_brightness"])} ± {_R(v["window_brightness_err"])} R',
            f'window sum = {_R(v["window_sum"])} ± {_R(v["window_sum_err"])} R',
            f'column = {_sci(v["column"], v["column_err"])} cm$^{{-2}}$',
            f'det = {v["det_sigma"]:.1f}σ   SNR = {v["brightness"] / v["total_err"]:.1f}']
    right = [f'T fixed at {r.T_used:.0f} K (night; band < {opts.det_threshold:g}σ)' if fixed else
             f'T = {v["temperature"]:.0f} K  (16–84 %: {v["temperature_lo"]:.0f}–{v["temperature_hi"]:.0f} K)',
             f'χ$^2_r$ = {v["chi2"]:.2f} (ν = {nu}),  limit '
             f'{line_chi2_limit(v["brightness"], v["err"], opts.line_chi2_max, opts.line_shape_tol):.1f}',
             f'bg: a = {v["bg_scale"]:.3f} ± {ea:.3f} (template scale)',
             f'day shift {st.day_shift * 1e3:+.1f} pm (night mean)']
    return left, right


def draw_stats(rax, left, right):
    """Two text columns below the residual panel (fixed offset in points, below the x label)."""
    kw = dict(xycoords='axes fraction', textcoords='offset points', va='top', fontsize=6.6, color=INK,
              linespacing=1.45, annotation_clip=False)
    rax.annotate('\n'.join(left), (0.0, 0.0), xytext=(-4, -31), ha='left', **kw)
    rax.annotate('\n'.join(right), (0.48, 0.0), xytext=(0, -31), ha='left', **kw)


# --------------------------------------------------------------------------- drawing
def draw(ax, rax, y, s, pc, title, note):
    x, fit = pc['x'], pc['fit']
    xl = pc['xlim']
    sel = (x >= xl[0]) & (x <= xl[1]) & np.isfinite(y)
    for i, (lo, hi) in enumerate(pc['excl']):
        for a_ in (ax, rax):
            a_.axvspan(lo, hi, color=MASK_GREY, lw=0, zorder=0)
    ax.errorbar(x[sel] , y[sel] / RAYLEIGH, s[sel] / RAYLEIGH, fmt='o', ms=2.2, color=C_DATA, ecolor=C_DATA,
                elinewidth=0.6, lw=0, zorder=2, label='data')
    ms = (x >= pc['model_span'][0]) & (x <= pc['model_span'][1])
    ax.plot(x[sel], pc['y_bg'][sel] / RAYLEIGH, color=C_BG, lw=1.3, zorder=6, label='background')
    alpha = 0.55 if len(pc['comps']) > 8 else 1.0
    lw = 0.8 if len(pc['comps']) > 8 else 1.2
    for lab, col, ls, cy in pc['comps']:
        ax.plot(x[ms], (pc['y_bg'][ms] + cy[ms]) / RAYLEIGH, color=col, ls=ls, lw=lw, alpha=alpha, zorder=4,
                label=lab)
    ax.plot(x[ms], pc['total'][ms] / RAYLEIGH, color=C_TOTAL, lw=1.5, zorder=5, label='total fit')
    for xm, lab in pc.get('marks', []):
        ax.axvline(xm, color=INK2, lw=0.5, ls=':', zorder=1)
    ax.set_xlim(*xl)
    # y range from the model and the bulk of the data (single hot pixels do not set the scale)
    lo_, hi_ = np.nanpercentile(y[sel] / RAYLEIGH, [1, 99])
    lo_ = min(lo_, np.nanmin(pc['y_bg'][sel] / RAYLEIGH))
    hi_ = max(hi_, np.nanmax(pc['total'][ms] / RAYLEIGH))
    pad = 0.08 * (hi_ - lo_)
    ax.set_ylim(lo_ - pad, hi_ + 1.5 * pad)
    ax.set_title(title, fontsize=8, color=INK, loc='left')
    ax.text(0.99, 0.97, note, transform=ax.transAxes, ha='right', va='top', fontsize=7, color=INK)
    rm = fit & ms & np.isfinite(y) & np.isfinite(pc['total'])
    res = (y - pc['total']) / s
    rax.plot(x[rm], res[rm], 'o', ms=1.6, color=C_DATA)
    rax.axhline(0, color=INK, lw=0.7)
    for v in (-3, 3):
        rax.axhline(v, color=INK2, lw=0.5, ls=':')
    rax.set_xlim(*xl)
    rr = np.nanpercentile(np.abs(res[rm]), 99) if rm.any() else 3
    rax.set_ylim(-max(4, 1.1 * rr), max(4, 1.1 * rr))
    for a_ in (ax, rax):
        _style(a_)
    ax.tick_params(labelbottom=False)


def run(doc: str, features: list[str], out: str, panel_w: float = 4.1, panel_h: float = 3.05, argv=None):
    """Make the figure for `features` (rows) from the command line `argv`; `out` = default file name in plots/."""
    a = parser(doc, features, out).parse_args(argv)
    targets = [t.strip() for t in a.snr.split(',')]
    feats = [f for f in a.features if f in FEATURES]
    picks = {f: pick_frames(f, a.dates, targets, a) for f in feats}
    for f in feats:
        for tg, p in zip(targets, picks[f]):
            print(f'{f} SNR {tg}: ' + ('none' if p is None else
                  f'{p["date"]} t={p["t"]} za {p["za"]:+.1f}  SNR {p["snr"]:.1f}  B {p["B"] / RAYLEIGH:.0f} R'))

    # one prepare() per (window, date): the converter's own setup (aux files, night mean, day offsets)
    days = {}
    for f in feats:
        for p in picks[f]:
            if p is None:
                continue
            win = FEATURES[f].window
            key = (win, p['date'])
            if key not in days:
                names = [g for g in feats if FEATURES[g].window == win]
                aux_dates = {}
                for g in names:
                    fn = l3_file(Path(a.l3dir).expanduser(), a.prefix, p['date'], g)
                    auxname = str(ar.load_dataset(fn).attrs.get(f'{g}_aux_file', '')) if fn else ''
                    if auxname.count('_') >= 3:
                        aux_dates[g] = auxname.split('_')[-2]
                cfg = L3Config(rootdir=a.l1cdir, destdir=a.l3dir, dest_prefix=a.prefix, overwrite=False,
                               features=names, dates=[p['date']], obs_location=tuple(a.location),
                               template_dir=a.template_dir, aux_dates=aux_dates or None)
                print(f'preparing {win} {p["date"]} ({", ".join(names)}) ...', flush=True)
                days[key] = prepare(names, p['date'], cfg)

    nr, nc = len(feats), len(targets)
    # margins in inches (column titles on top; x label and legend at the bottom), so 1 or 4 rows lay out alike
    # below each panel: x label and the block of fitted values / fit statistics (5 lines)
    top_in, stats_in, legend_in = 0.65, 1.25, 0.45
    gap_in = stats_in + 0.35                      # stats block + next row's title
    bot_in = stats_in + legend_in
    W = panel_w * nc + 1.3
    H = panel_h * nr + gap_in * (nr - 1) + top_in + bot_in
    fig = plt.figure(figsize=(W, H))
    outer = fig.add_gridspec(nr, nc, hspace=gap_in / panel_h, wspace=0.22, left=1.0 / W, right=1 - 0.3 / W,
                             top=1 - top_in / H, bottom=bot_in / H)
    handles = {}
    for i, f in enumerate(feats):
        mod = FEATURES[f].module
        for j, (tg, p) in enumerate(zip(targets, picks[f])):
            inner = outer[i, j].subgridspec(2, 1, height_ratios=(3.2, 1), hspace=0.06)
            ax, rax = fig.add_subplot(inner[0]), fig.add_subplot(inner[1])
            if p is None:
                ax.text(0.5, 0.5, 'no frame', ha='center', transform=ax.transAxes)
                continue
            day = days[(FEATURES[f].window, p['date'])]
            st, opts = day.setups[f], day.opts[f]
            t = int(np.argmin(np.abs(day.tstamp - p['tstamp'])))
            k = int(np.argmin(np.abs(day.za - p['za'])))
            I, S, C = day.frames([t])
            y, s = I[0, k], S[0, k]
            r = mod.process_frame(y, s, None if C is None else C[0, k], st, k, opts)
            v = r.values
            if abs(v['brightness'] - p['B']) > 0.02 * p['err']:
                print(f'  warning {f} {p["date"]} t={t} k={k}: refit {v["brightness"] / RAYLEIGH:.1f} R vs L3 '
                      f'{p["B"] / RAYLEIGH:.1f} R')
            if f == '7826':
                pc = pieces_n2p(r, st, k, ar.load_dataset(day.aux[f]), a.line_min)
                y, s = y[st.sl], s[st.sl]
                left, right = stats_n2p(r, st, k, v, opts, y, s)
                note = f'{pc["nlines"][0]} of {pc["nlines"][1]} lines drawn'
            elif mod.NAME == 'oi7774':
                pc = pieces_oi7774(r, st, k)
                left, right = stats_oi7774(r, st, k, v, opts)
                note = ''
            else:
                pc = pieces_oi_single(r, st, k)
                left, right = stats_oi_single(r, st, k, v, opts)
                note = ''
            when = np.datetime64(int(p['tstamp']), 's').astype(str).replace('T', ' ')
            region = {1: 'twilight', 2: 'night'}.get(int(day.region[t]), '')
            title = f'{when} UTC  za {p["za"]:+.1f}°  SZA {day.sza[t]:.0f}° ({region})'
            draw(ax, rax, y, s, pc, title, note)
            rax.set_xlabel('wavelength in air [nm]', fontsize=7.5, color=INK, labelpad=1)
            draw_stats(rax, left, right)
            hh, ll = ax.get_legend_handles_labels()
            for h_, l_ in zip(hh, ll):
                handles.setdefault(l_, h_)
            handles.setdefault('excluded from the fit', Patch(color=MASK_GREY))
            if j == 0:
                ax.set_ylabel(f'{LONG[f]}\nR nm$^{{-1}}$', fontsize=8, color=INK)
                rax.set_ylabel('resid./σ', fontsize=7, color=INK)
            if i == 0:
                ax.annotate(f'SNR {"highest" if tg == "max" else "≈ " + tg}', (0.5, 1.0), xycoords='axes fraction', xytext=(0, 24), textcoords='offset points',
                            ha='center', fontsize=10, color=INK, weight='bold')
    order = ['data', 'total fit', 'background', 'core Gaussian', 'second Gaussian', 'rotational lines']
    hl = [(handles[k], k) for k in order if k in handles] + \
         [(h, k) for k, h in handles.items() if k not in order]
    fig.legend([h for h, _ in hl], [k for _, k in hl], loc='lower center', ncol=len(hl), frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 0.0))
    out = Path(a.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(f'{out}.{ext}', dpi=200)
    print(f'wrote {out}.png / .pdf')
