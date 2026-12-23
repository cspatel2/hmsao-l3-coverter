#!/usr/bin/env python
"""Keograms of the three O I lines for one day, with the KRN all-sky camera along the slit (paper figure).

Run (from l3_converter/):
  python plot_oi_keograms.py 20260301                         # -> plots/l3_oi_keograms_20260301_masked.png, .pdf
  python plot_oi_keograms.py 20251116 20251223 20260301        # one colour range for all lines and dates
  python plot_oi_keograms.py 20251116 20251223 20260301 --no-mask-flagged --vmax 10.1
  python plot_oi_keograms.py 20251223 --line-frac 6300=0.5 7774=0.2   # 630.0 / 777.4 tops at 50 % / 20 % of 557.7
  python plot_oi_keograms.py 20251116 --no-krn                # without the KRN panel
  (KRN frames first, once per date: python ../visualize/alis4d/get_krn.py 20260301)

One column:
  row 1  solar zenith angle with the processing regions (grey: not processed, SZA < 96°; orange: twilight
         96-108°; blue: night > 108°)
  row 2  O I 630.0 nm brightness [kR]  (red colormap)
  row 3  O I 557.7 nm brightness [kR]  (green colormap)
  row 4  O I 777.4 nm brightness [kR]  (violet colormap; night only)
  row 5  IRF Kiruna all-sky camera (KRN, RGB, no filter) sampled along the HMSAO slit: one column per KRN frame
         (one a minute); each za bin is the mean colour of n_sub points spread along that bin's track in the image.
         The track (slit az/ze -> KRN pixels) comes from ../slit_pos/draw_slit_on_krn.py: by default the latest
         KRN star calibration on or before the date (2025-11-16 or 2026-03-01 so far; --krn-track to choose).
         The JPEGs are auto-exposed and gamma-encoded, so the colours are qualitative, not a brightness scale.
         Get the frames with ../visualize/alis4d/get_krn.py <date>; --no-krn leaves the panel out.

Each colormap is one hue, light (faint) to dark (bright), so the colour says which line it is and the
lightness says how bright. All three lines and all dates of a run share one colour range, 0 to vmax kR: the
--vmax-pct percentile of all their values pooled (printed; --vmax sets it directly). --line-frac LINE=F
tops a line at F × vmax instead (default 6300=0.35 7774=0.15, about their peak ratio to 557.7). Brighter values saturate.

Known bad za rows (INTERP_ZA, or --interp-za) are replaced by the mean of the rows above and below (linear
interpolation in za), for display only. Default: 6300 za +0.5 on 2025-12-23 and za −0.5 on 2025-12-24, where the
line fit reads high (December line ~20 pm redder and 15-20 % broader than the 2026-03-01 template expects).
--no-interp shows the rows as they are.
Dashed lines: SZA 96° and 108°. Grey cells: no value (not processed, or a data gap). Values with a non-zero
quality flag are greyed out too (--no-mask-flagged keeps them). The time axis is labelled HH:MM, with the date
under every 00:00 tick.
"""
from __future__ import annotations

import argparse
import re
import warnings
from datetime import datetime, timezone
from pathlib import Path

import annoray as ar
import matplotlib

matplotlib.use('Agg')
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.ndimage import map_coordinates  # noqa: E402

from l3_plots import INK, INK2, MASK_GREY, NAN_GREY, RAYLEIGH, _cell_edges, _style, keogram, times  # noqa: E402

HERE = Path(__file__).resolve().parent
KRN_TRACKS = HERE.parent / 'slit_pos/products'      # krn_slit_track_<YYYY-MM-DDTHH.MM.SS>.npz


def krn_track_for(date: str) -> Path:
    """The KRN slit track from the latest KRN star calibration on or before `date` (else the earliest one)."""
    fns = sorted(KRN_TRACKS.glob('krn_slit_track_*.npz'))
    if not fns:
        raise FileNotFoundError(f'no krn_slit_track_*.npz in {KRN_TRACKS}: run slit_pos/draw_slit_on_krn.py')
    stamp = lambda f: f.stem.split('_')[-1][:10].replace('-', '')
    before = [f for f in fns if stamp(f) <= date]
    return before[-1] if before else fns[0]


def _ramp(name, colours):
    cm = LinearSegmentedColormap.from_list(name, colours)
    cm.set_bad(NAN_GREY)
    return cm


# one hue per line, light -> dark (steps from the reference palette ramps: red, green, violet)
REDS = _ramp('seq_red', ['#fff1f1', '#fdcfcf', '#f69a9a', '#ec4647', '#c92a2b', '#8f1d1e', '#5c1213'])
GREENS = _ramp('seq_green', ['#effaf1', '#c9eed2', '#8fd9a2', '#3fb85e', '#0a9a2a', '#006b13', '#00460c'])
VIOLETS = _ramp('seq_violet', ['#f4f1fe', '#dcd4fb', '#b6a6f4', '#8c74ec', '#6a4ce2', '#4b2fb5', '#2e1a78'])

LINES = [('6300', 'O I 630.0 nm', REDS), ('5577', 'O I 557.7 nm', GREENS), ('7774', 'O I 777.4 nm', VIOLETS)]


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('dates', nargs='+', help='YYYYMMDD (one figure per date)')
    p.add_argument('--l3dir', default='~/local_data/hmsao-v2/l3')
    p.add_argument('--prefix', default='hmsaov2')
    p.add_argument('--vmax-pct', type=float, default=99.0,
                   help='colour scale top: this percentile of all values of all three lines and all dates of the run')
    p.add_argument('--vmax', type=float, default=None,
                   help='colour scale top in kR (overrides --vmax-pct), e.g. to match figures made in another run')
    p.add_argument('--line-frac', nargs='+', default=['6300=0.35', '7774=0.15'], metavar='LINE=F',
                   help='top of the colour scale of a line as a fraction of vmax (default 6300=0.35 7774=0.15; '
                        'lines not given use 1)')
    p.add_argument('--interp-za', nargs='+', default=None, metavar='DATE:LINE:ZA',
                   help='za rows to replace by the mean of their neighbours, e.g. 20251223:6300:0.5 '
                        '(default: the INTERP_ZA table)')
    p.add_argument('--interp', action=argparse.BooleanOptionalAction, default=True,
                   help='interpolate the known bad za rows (default; --no-interp shows them as they are)')
    p.add_argument('--mask-flagged', action=argparse.BooleanOptionalAction, default=True,
                   help='grey out values with quality != 0 (default; --no-mask-flagged keeps them)')
    p.add_argument('--krn', action=argparse.BooleanOptionalAction, default=True,
                   help='last panel: KRN all-sky RGB keogram along the slit (default; --no-krn leaves it out)')
    p.add_argument('--krndir', default='~/local_data/alis4d/krn', help='KRN JPEGs in <krndir>/<YYYYMMDD>/')
    p.add_argument('--krn-size', default='_medium', choices=['', '_medium', '_small'], help='KRN JPEG size to use')
    p.add_argument('--krn-track', default=None,
                   help='slit track in KRN pixels (draw_slit_on_krn.py); default: the latest KRN calibration on or '
                        'before the date, from ../slit_pos/products')
    p.add_argument('--krn-gain', type=float, default=1.0, help='multiply the KRN colours by this (clipped at 1)')
    p.add_argument('--outdir', default=str(HERE / 'plots'))
    return p


def load(l3dir: Path, prefix: str, date: str, tag: str):
    fns = sorted(l3dir.glob(f'**/{prefix}_l3_{date}_{tag}.nc'))
    if not fns:
        raise FileNotFoundError(f'no L3 file {prefix}_l3_{date}_{tag}.nc under {l3dir}')
    return ar.load_dataset(fns[0])


@mdates.ticker.FuncFormatter
def _hhmm_date(x, pos=None):
    """HH:MM; at 00:00 the date goes underneath."""
    t = mdates.num2date(x)
    return t.strftime('%H:%M\n%Y-%m-%d') if (t.hour, t.minute) == (0, 0) else t.strftime('%H:%M')


def sza_lines(ax, ts, sza, marks=(96, 108)):
    """Dashed vertical lines where the SZA crosses the processing boundaries (same as in the keograms)."""
    t = times(ts)
    for mark in marks:
        for c in np.where(np.diff(np.sign(np.asarray(sza) - mark)) != 0)[0]:
            ax.axvline(t[c], color=INK2, lw=0.8, ls='--')


def krn_keogram(date: str, krndir: Path, size: str, track: Path):
    """KRN RGB along the slit: (tstamp [s], za, rgb (nt, nz, 3) in 0-1), or None without KRN frames."""
    fns = sorted((krndir / date).glob(f'*KRN{size}.jpeg'))
    if not fns:
        return None
    tr = np.load(track)
    za, x0, y0, W0 = tr['za'], tr['x'], tr['y'], float(tr['krn_size'][0])
    ts, rows = [], []
    for fn in fns:
        m = re.search(r'(\d{4})-(\d{2})-(\d{2})T(\d{2})\.(\d{2})\.(\d{2})', fn.name)
        ts.append(datetime(*map(int, m.groups()), tzinfo=timezone.utc).timestamp())
        img = np.asarray(Image.open(fn).convert('RGB'), float) / 255.0
        k = img.shape[1] / W0                                       # full-res pixel centres -> this image size
        yx = [((y0 + 0.5) * k - 0.5).ravel(), ((x0 + 0.5) * k - 0.5).ravel()]
        rgb = np.stack([map_coordinates(img[..., c], yx, order=1) for c in range(3)], -1)
        rows.append(rgb.reshape(*x0.shape, 3).mean(1))             # mean over the n_sub points of each za bin
    return np.array(ts), za, np.stack(rows)


def krn_panel(ax, fig, date: str, a, ts_hm, sza):
    """Last row: KRN RGB keogram along the slit (or a note if there are no KRN frames for the date)."""
    ax.set_ylabel('za [deg]', color=INK, fontsize=9)
    _style(ax)
    # keep the x extent equal to the keograms (they have a colorbar)
    fig.colorbar(plt.cm.ScalarMappable(cmap=REDS), ax=ax, pad=0.01, fraction=0.03).ax.set_visible(False)
    track = Path(a.krn_track).expanduser() if a.krn_track else krn_track_for(date)
    print(f'{date}: KRN slit track {track.name}')
    k = krn_keogram(date, Path(a.krndir).expanduser(), a.krn_size, track)
    if k is None:
        ax.text(0.5, 0.5, f'no KRN images for {date} in {a.krndir}', transform=ax.transAxes, ha='center',
                va='center', color=INK2, fontsize=8)
        ax.set_ylim(-15, 14)
        return
    ts, za, rgb = k
    rgb = np.clip(rgb * a.krn_gain, 0, 1)
    dz = np.diff(za)
    zedge = np.concatenate([[za[0] - dz[0] / 2], 0.5 * (za[1:] + za[:-1]), [za[-1] + dz[-1] / 2]])
    ax.set_facecolor(NAN_GREY)
    for p, e in zip(*_cell_edges(ts)):
        ax.pcolormesh(times(e), zedge, rgb[p].transpose(1, 0, 2), shading='flat', rasterized=True)
    sza_lines(ax, ts_hm, sza)
    # label on the right, where the other rows have their colorbar labels
    ax.text(1.05, 0.5, 'KRN RGB ASI\n(along slit)', transform=ax.transAxes, ha='center', va='center',
            rotation=90, fontsize=8, color=INK)


# Known bad za rows (date, line) -> za bin centres, replaced in the figure by the mean of the neighbouring rows.
# 6300 on 2025-12-23/24: the line fit reads 13-84 % above the window sum in one bin next to the template's
# line-shape family switch (December line ~20 pm redder and 15-20 % broader than the 2026-03-01 template expects).
# Not fixed in L3 yet; see L3_METHODS.md section 11.
INTERP_ZA = {('20251223', '6300'): [0.5], ('20251224', '6300'): [-0.5]}


def interp_rows(B: np.ndarray, za: np.ndarray, rows: list[float], label: str = '') -> np.ndarray:
    """B (time, za) with each za row in `rows` replaced by the mean of the rows above and below (only one of them
    where the other is NaN or off the slit). Display only."""
    B = B.copy()
    for z in rows:
        k = int(np.argmin(np.abs(za - z)))
        nb = [B[:, j] for j in (k - 1, k + 1) if 0 <= j < za.size]
        with np.errstate(invalid='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)          # all-NaN columns stay NaN
            B[:, k] = np.nanmean(np.stack(nb), 0)
        print(f'{label}: za {za[k]:+.1f} interpolated from its neighbours')
    return B


def brightness(date: str, a) -> tuple[dict, dict]:
    """The day's L3 datasets and the brightness [kR] per line as drawn: flagged values NaN (--mask-flagged),
    known bad za rows interpolated (--interp)."""
    l3dir = Path(a.l3dir).expanduser()
    table = INTERP_ZA if a.interp_za is None else {}
    for s in a.interp_za or []:
        dd, tag, z = s.split(':')
        table.setdefault((dd, tag), []).append(float(z))
    ds = {tag: load(l3dir, a.prefix, date, tag) for tag, _, _ in LINES}
    ts = ds['6300'].tstamp.values
    out = {}
    for tag, _, _ in LINES:
        d = ds[tag]
        if not np.array_equal(d.tstamp.values, ts):
            raise ValueError(f'{date} {tag}: tstamps differ from 6300')
        B = d[tag].values.astype(float) / RAYLEIGH / 1e3        # kR
        if a.mask_flagged:
            B = np.where(d[f'{tag}_quality'].values == 0, B, np.nan)
        if a.interp:
            B = interp_rows(B, d.za.values, table.get((date, tag), []), f'{date} {tag}')
        out[tag] = B
    return ds, out


def figure(date: str, a, ds: dict, Bs: dict, vmax: float) -> plt.Figure:
    """One day; a brightness panel uses the colour range 0 to frac × vmax [kR] (frac from --line-frac, else 1)."""
    fracs = {k: float(v) for k, v in (s.split("=") for s in a.line_frac)}
    ref = ds['6300']
    ts, sza = ref.tstamp.values, ref.sza.values

    nk = 1 if a.krn else 0
    fig, axs = plt.subplots(4 + nk, 1, figsize=(11, 9.2 + 2.2 * nk), sharex=True,
                            gridspec_kw=dict(height_ratios=[0.55, 1, 1, 1] + [1] * nk, hspace=0.12))
    # row 1: SZA with the processing regions
    ax = axs[0]
    ax.plot(times(ts), sza, color=INK, lw=1.2)
    regions = [(0, 96, MASK_GREY, 'not processed (SZA < 96°)'), (96, 108, '#fcd2bb', 'twilight (96–108°)'),
               (108, 180, '#cce3fd', 'night (> 108°)')]
    for lo, hi, col, _ in regions:
        ax.axhspan(lo, hi, color=col, lw=0, zorder=0)
    ax.set_ylim(np.nanmin(sza) - 2, np.nanmax(sza) + 2)
    ax.invert_yaxis()
    sza_lines(ax, ts, sza)
    ax.set_ylabel('SZA [deg]', color=INK, fontsize=9)
    ax.legend([Patch(color=c) for *_, c, _ in [(r[0], r[1], r[2], r[3]) for r in regions]],
              [r[3] for r in regions], loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False,
              fontsize=7.5, handlelength=1.2, columnspacing=1.5)
    _style(ax)
    # keep the x extent equal to the keograms (they have a colorbar)
    fig.colorbar(plt.cm.ScalarMappable(cmap=REDS), ax=ax, pad=0.01, fraction=0.03).ax.set_visible(False)

    # rows 2-4: brightness keograms
    for ax, (tag, name, cmap) in zip(axs[1:4], LINES):
        keogram(ax, ts, ds[tag].za.values, Bs[tag], cmap, Normalize(0, fracs.get(tag, 1.0) * vmax),
                f'{name}\nbrightness [kR]', fig, sza)
    if a.krn:
        krn_panel(axs[4], fig, date, a, ts, sza)
    # set after keogram() (it installs its own HH:MM formatter); the x axis is shared, so once is enough
    axs[-1].xaxis.set_major_locator(mdates.AutoDateLocator(minticks=6, maxticks=10))
    axs[-1].xaxis.set_major_formatter(_hhmm_date)
    axs[-1].set_xlabel('time [UTC]', color=INK, fontsize=9)
    return fig


def main(argv=None):
    a = parser().parse_args(argv)
    out = Path(a.outdir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    data = {date: brightness(date, a) for date in a.dates}
    if a.vmax is None:                   # one range for all lines and all dates of this run
        pooled = np.concatenate([B[np.isfinite(B)] for _, Bs in data.values() for B in Bs.values()])
        vmax = float(np.percentile(pooled, a.vmax_pct)) if pooled.size else 1.0
        print(f'colour range 0-{vmax:.2f} kR ({a.vmax_pct:g}th percentile of all lines, {", ".join(a.dates)}); '
              f'--vmax {vmax:.2f} reproduces it')
    else:
        vmax = a.vmax
    for date in a.dates:
        fig = figure(date, a, *data[date], vmax)
        stem = out / f'l3_oi_keograms_{date}' if not a.mask_flagged else out / f'l3_oi_keograms_{date}_masked'
        for ext in ('png', 'pdf'):
            fig.savefig(f'{stem}.{ext}', dpi=200, bbox_inches='tight')
        plt.close(fig)
        print(f'wrote {stem}.png / .pdf')


if __name__ == '__main__':
    main()
