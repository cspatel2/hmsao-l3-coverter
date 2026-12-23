#!/usr/bin/env python
"""How the twilight fits change with za and with SZA, from an extract_twilight.py file.

Run (from l3_converter/; the input file comes from extract_twilight.py, see its docstring):
  python plot_l3tw_maps.py ~/local_data/hmsao-v2/l3_twilight/hmsaov2_l3tw_20251116_6300.nc
  python plot_l3tw_maps.py ~/local_data/hmsao-v2/l3_twilight/hmsaov2_l3tw_20251116_6300.nc --snr 10

Figures (saved to plots/):
  maps      : line_sum, SNR, background-fit χ², template scale a, shift — za vs SZA, morning | evening
  limit     : per za bin, the smallest SZA (deepest into twilight) with SNR ≥ --snr, morning and evening
  spec_za   : emission spectra across za at a few SZAs (evening), each spectrum ÷ its line_sum
  spec_sza  : emission spectra across SZA at a few za (evening), each spectrum ÷ its line_sum
"""
import argparse
from pathlib import Path

import annoray as ar
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, TwoSlopeNorm

p = argparse.ArgumentParser()
p.add_argument('file')
p.add_argument('--snr', type=float, default=10.0)
p.add_argument('--sza-range', default='86,110')
p.add_argument('--show-sza', default='90,92,94,96,100')
p.add_argument('--show-za', default='-10,-5,0,5,10')
args = p.parse_args()

ds = ar.load_dataset(Path(args.file).expanduser())
A = ds.attrs
tag = f'{A["date"]}_{A["window"]}'
title = f'{A["date"]} {A["window"]}, template {A["template_date"]}, {float(A["zabinsize"]):g}° za bins'
PLOT = Path(__file__).resolve().parent / 'plots'
PLOT.mkdir(exist_ok=True)
s0, s1 = (float(x) for x in args.sza_range.split(','))

sza, za, wl = ds.sza.values, ds.za.values, ds.wavelength.values
inoon = int(np.argmin(sza))
branches = {'morning': np.arange(0, inoon + 1), 'evening': np.arange(inoon, len(sza))}
V = {
    'line_sum': (ds.line_sum.values, dict(norm='log'), 'line_sum'),
    'snr': (ds.line_sum_snr.values, dict(norm='log', vmin=0.3, vmax=100), 'SNR (total)'),
    'chi2': (ds.chi2.values, dict(norm='log', vmin=0.3, vmax=30), 'bg-fit χ²_red'),
    'a': (ds.a.values, dict(norm='log'), 'template scale a'),
    'shift': (1e3 * ds['shift'].values, dict(norm='div'), 'shift [pm]'),
}

# ------------------------------------------------------------------ 1. maps
fig, axs = plt.subplots(len(V), 2, figsize=(13, 3.0 * len(V)), sharey=True)
for j, (bname, idx) in enumerate(branches.items()):
    idx = idx[(sza[idx] >= s0) & (sza[idx] <= s1)]
    order = idx[np.argsort(sza[idx])]
    x = sza[order]
    for i, (key, (arr, opt, lab)) in enumerate(V.items()):
        ax = axs[i, j]
        d = arr[order].T
        fin = d[np.isfinite(d)]
        if opt['norm'] == 'log':
            pos = fin[fin > 0]
            norm = LogNorm(vmin=opt.get('vmin', np.percentile(pos, 1)), vmax=opt.get('vmax', np.percentile(pos, 99)))
            cmap = 'viridis'
        else:
            lim = np.percentile(np.abs(fin), 99)
            norm, cmap = TwoSlopeNorm(0, -lim, lim), 'RdBu_r'
        im = ax.pcolormesh(x, za, np.ma.masked_invalid(d), norm=norm, cmap=cmap, shading='nearest')
        if key == 'snr':
            ax.contour(x, za, np.nan_to_num(d), levels=[args.snr], colors='r', linewidths=0.8)
        fig.colorbar(im, ax=ax, label=lab, pad=0.01)
        if j == 0:
            ax.set_ylabel('za [deg]')
        if i == 0:
            ax.set_title(f'{bname} twilight' + (f'   (red: SNR = {args.snr:g})' if j == 1 else ''))
    axs[-1, j].set_xlabel('SZA [deg]')
fig.suptitle(title)
fig.tight_layout()
fig.savefig(PLOT / f'l3tw_maps_{tag}.png', dpi=130)

# ------------------------------------------------------------------ 2. usable limit per za
snr = ds.line_sum_snr.values
good = (snr >= args.snr) & ((ds.quality.values & 3) == 0)   # bit 4 ignored: already in the SNR
fig, ax = plt.subplots(figsize=(6, 6))
print(f'\ndeepest SZA with SNR ≥ {args.snr:g} (and χ² ok), per za bin')
print(f'{"za":>7} | {"morning":>8} | {"evening":>8}')
lim = {}
for bname, idx in branches.items():
    lim[bname] = np.array([np.min(sza[idx][good[idx, k]]) if good[idx, k].any() else np.nan for k in range(len(za))])
    ax.plot(lim[bname], za, 'o-', ms=3, label=bname)
for k in range(len(za)):
    print(f'{za[k]:7.2f} | {lim["morning"][k]:8.1f} | {lim["evening"][k]:8.1f}')
ax.set(xlabel=f'smallest SZA with SNR ≥ {args.snr:g}', ylabel='za [deg]', title=f'usable twilight limit\n{title}')
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(PLOT / f'l3tw_limit_{tag}.png', dpi=130)

# ------------------------------------------------------------------ 3./4. spectra across za and SZA (evening)
lm = np.atleast_1d(A['line_mask'])
tel = np.atleast_1d(A.get('telluric_mask', np.zeros(0)))
ev = branches['evening']
E = ds.emission.values
LS = ds.line_sum.values


def shade(ax):
    ax.axvspan(lm[0], lm[1], color='0.85', alpha=0.5, zorder=0)
    for a_, b_ in zip(tel[0::2], tel[1::2]):
        ax.axvspan(a_, b_, color='tab:red', alpha=0.12, zorder=0)


def norm_spec(i, k):
    return E[i, k] / LS[i, k] if np.isfinite(LS[i, k]) and LS[i, k] > 0 else np.full(len(wl), np.nan)


shows = [float(x) for x in args.show_sza.split(',')]
fig, axs = plt.subplots(2, len(shows), figsize=(4.2 * len(shows), 8), sharex=True)
for c, zz in enumerate(shows):
    i = ev[np.argmin(np.abs(sza[ev] - zz))]
    img = np.array([norm_spec(i, k) for k in range(len(za))])
    lim_ = np.nanpercentile(np.abs(img), 99)
    axs[0, c].pcolormesh(wl, za, img, cmap='RdBu_r', norm=TwoSlopeNorm(0, -lim_, lim_), shading='nearest')
    axs[0, c].set_title(f'SZA {sza[i]:.1f}, median SNR {np.nanmedian(snr[i]):.1f}', fontsize=9)
    cols = plt.cm.viridis(np.linspace(0, 1, len(za)))
    for k in range(len(za)):
        axs[1, c].plot(wl, img[k], color=cols[k], lw=0.6)
    shade(axs[1, c])
    axs[1, c].axhline(0, color='k', lw=0.5)
    axs[1, c].set_xlabel('wavelength [nm]')
axs[0, 0].set_ylabel('za [deg]')
axs[1, 0].set_ylabel('emission / line_sum  [1/nm]\n(colour = za, purple → yellow = low → high)')
fig.suptitle(f'emission spectra across za, evening — {title}')
fig.tight_layout()
fig.savefig(PLOT / f'l3tw_spec_za_{tag}.png', dpi=130)

zas = [float(x) for x in args.show_za.split(',')]
evs = ev[(sza[ev] >= s0) & (sza[ev] <= s1)]
evs = evs[np.argsort(sza[evs])]
fig, axs = plt.subplots(2, len(zas), figsize=(4.2 * len(zas), 8), sharex=True)
for c, zz in enumerate(zas):
    k = int(np.argmin(np.abs(za - zz)))
    img = np.array([norm_spec(i, k) for i in evs])
    lim_ = np.nanpercentile(np.abs(img), 99)
    axs[0, c].pcolormesh(wl, sza[evs], img, cmap='RdBu_r', norm=TwoSlopeNorm(0, -lim_, lim_), shading='nearest')
    axs[0, c].set_title(f'za {za[k]:.1f}°', fontsize=9)
    picks = [evs[np.argmin(np.abs(sza[evs] - s))] for s in shows]
    cols = plt.cm.plasma(np.linspace(0, 0.85, len(picks)))
    for col, i in zip(cols, picks):
        axs[1, c].plot(wl, norm_spec(i, k), color=col, lw=0.8, label=f'SZA {sza[i]:.0f} (SNR {snr[i, k]:.1f})')
    shade(axs[1, c])
    axs[1, c].axhline(0, color='k', lw=0.5)
    axs[1, c].legend(fontsize=7)
    axs[1, c].set_xlabel('wavelength [nm]')
axs[0, 0].set_ylabel('SZA [deg]')
axs[1, 0].set_ylabel('emission / line_sum  [1/nm]')
fig.suptitle(f'emission spectra across SZA, evening — {title}')
fig.tight_layout()
fig.savefig(PLOT / f'l3tw_spec_sza_{tag}.png', dpi=130)
print(f'wrote plots/l3tw_{{maps,limit,spec_za,spec_sza}}_{tag}.png')
plt.show()
