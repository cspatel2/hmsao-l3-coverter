#!/usr/bin/env python
"""Keograms of the three O I lines for one day (paper figure), one column:

  row 1  solar zenith angle with the processing regions (grey: not processed, SZA < 96°; orange: twilight
         96-108°; blue: night > 108°)
  row 2  O I 630.0 nm brightness [R]   (red colormap)
  row 3  O I 557.7 nm brightness [R]   (green colormap)
  row 4  O I 777.4 nm brightness [R]   (violet colormap; night only)

Each colormap is one hue, light (faint) to dark (bright), so the colour says which line it is and the
lightness says how bright. The colour scale runs from 0 to the --vmax-pct percentile of the day's values
(separately per line); brighter values saturate. Dashed lines: SZA 96° and 108°. Grey cells: no value
(not processed, or a data gap). --mask-flagged also greys out values with a non-zero quality flag.

python plot_oi_keograms.py 20251116
python plot_oi_keograms.py 20251116 20260301 --vmax-pct 99.5 --mask-flagged
"""
from __future__ import annotations

import argparse
from pathlib import Path

import annoray as ar
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from l3_plots import INK, INK2, MASK_GREY, NAN_GREY, RAYLEIGH, _style, keogram, times  # noqa: E402

HERE = Path(__file__).resolve().parent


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
    p.add_argument('--vmax-pct', type=float, default=99.0, help='colour scale top: this percentile of the values')
    p.add_argument('--mask-flagged', action='store_true', help='grey out values with quality != 0')
    p.add_argument('--outdir', default=str(HERE / 'plots'))
    return p


def load(l3dir: Path, prefix: str, date: str, tag: str):
    fns = sorted(l3dir.glob(f'**/{prefix}_l3_{date}_{tag}.nc'))
    if not fns:
        raise FileNotFoundError(f'no L3 file {prefix}_l3_{date}_{tag}.nc under {l3dir}')
    return ar.load_dataset(fns[0])


def figure(date: str, a) -> plt.Figure:
    l3dir = Path(a.l3dir).expanduser()
    ds = {tag: load(l3dir, a.prefix, date, tag) for tag, _, _ in LINES}
    ref = ds['6300']
    ts, sza = ref.tstamp.values, ref.sza.values

    fig, axs = plt.subplots(4, 1, figsize=(11, 9.2), sharex=True,
                            gridspec_kw=dict(height_ratios=[0.55, 1, 1, 1], hspace=0.12, top=0.93))
    # row 1: SZA with the processing regions
    ax = axs[0]
    ax.plot(times(ts), sza, color=INK, lw=1.2)
    regions = [(0, 96, MASK_GREY, 'not processed (SZA < 96°)'), (96, 108, '#fcd2bb', 'twilight (96–108°)'),
               (108, 180, '#cce3fd', 'night (> 108°)')]
    for lo, hi, col, _ in regions:
        ax.axhspan(lo, hi, color=col, lw=0, zorder=0)
    ax.set_ylim(np.nanmin(sza) - 2, np.nanmax(sza) + 2)
    ax.invert_yaxis()
    ax.set_ylabel('SZA [deg]', color=INK, fontsize=9)
    ax.legend([Patch(color=c) for *_, c, _ in [(r[0], r[1], r[2], r[3]) for r in regions]],
              [r[3] for r in regions], loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False,
              fontsize=7.5, handlelength=1.2, columnspacing=1.5)
    _style(ax)
    # keep the x extent equal to the keograms (they have a colorbar)
    fig.colorbar(plt.cm.ScalarMappable(cmap=REDS), ax=ax, pad=0.01, fraction=0.03).ax.set_visible(False)

    # rows 2-4: brightness keograms
    for ax, (tag, name, cmap) in zip(axs[1:], LINES):
        d = ds[tag]
        if not np.array_equal(d.tstamp.values, ts):
            raise ValueError(f'{date} {tag}: tstamps differ from 6300')
        B = d[tag].values.astype(float) / RAYLEIGH
        if a.mask_flagged:
            B = np.where(d[f'{tag}_quality'].values == 0, B, np.nan)
        fin = B[np.isfinite(B)]
        vmax = float(np.percentile(fin, a.vmax_pct)) if fin.size else 1.0
        keogram(ax, ts, d.za.values, B, cmap, Normalize(0, vmax), f'{name}\nbrightness [R]', fig, sza)
        ax.text(0.005, 0.96, name, transform=ax.transAxes, ha='left', va='top', fontsize=8.5, color=INK,
                bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.8))
    axs[-1].set_xlabel('time [UTC]', color=INK, fontsize=9)
    nice = f'{date[:4]}-{date[4:6]}-{date[6:]}'
    note = ' (flagged values masked)' if a.mask_flagged else ''
    fig.suptitle(f'HMSAO-V2 O I brightness, {nice}{note}', x=0.06, ha='left', y=0.985, fontsize=11, color=INK)
    return fig


def main(argv=None):
    a = parser().parse_args(argv)
    out = Path(a.outdir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    for date in a.dates:
        fig = figure(date, a)
        stem = out / f'l3_oi_keograms_{date}' if not a.mask_flagged else out / f'l3_oi_keograms_{date}_masked'
        for ext in ('png', 'pdf'):
            fig.savefig(f'{stem}.{ext}', dpi=200, bbox_inches='tight')
        plt.close(fig)
        print(f'wrote {stem}.png / .pdf')


if __name__ == '__main__':
    main()
