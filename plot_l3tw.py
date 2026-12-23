#!/usr/bin/env python
"""Quick-look of an extract_twilight.py output file.

Run (from l3_converter/; the input file comes from extract_twilight.py, see its docstring):
  python plot_l3tw.py ~/local_data/hmsao-v2/l3_twilight/hmsaov2_l3tw_20251116_6300.nc
  python plot_l3tw.py ~/local_data/hmsao-v2/l3_twilight/hmsaov2_l3tw_20251116_6300.nc --za 0.5 --snr 10

Panels: line_sum vs SZA (good / flagged), SNR vs SZA with the chosen SNR limit, error budget vs SZA,
and emission spectra at a few SZAs (evening) with their total error band.
"""
import argparse
from pathlib import Path

import annoray as ar
import matplotlib.pyplot as plt
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('file')
p.add_argument('--za', type=float, default=0.5)
p.add_argument('--snr', type=float, default=10.0, help='SNR limit drawn on the plots')
p.add_argument('--show-sza', default='90,92,94,96,100')
args = p.parse_args()

ds = ar.load_dataset(Path(args.file).expanduser())
k = int(np.argmin(np.abs(ds.za.values - args.za)))
z = float(ds.za.values[k])
sza = ds.sza.values
wl = ds.wavelength.values
ls = ds.line_sum.values[:, k]
snr = ds.line_sum_snr.values[:, k]
q = ds.quality.values[:, k]
chi = np.maximum(np.nan_to_num(ds.chi2.values[:, k], nan=1.0), 1.0)
rn = ds.line_sum_noise.values[:, k] * np.sqrt(chi)
rb = ds.line_sum_bg_err.values[:, k] * np.sqrt(chi)
rd = ds.line_sum_dayglow_err.values[:, k]
good = (q == 0) & (snr >= args.snr)

fig, axs = plt.subplots(2, 2, figsize=(13, 9))
ax = axs[0, 0]
ax.plot(sza[good], ls[good], '.', ms=3, label=f'q=0 and SNR≥{args.snr:g}')
ax.plot(sza[~good], ls[~good], '.', ms=3, color='0.6', label='flagged or SNR below limit')
ax.set(yscale='log', xlabel='SZA', ylabel='line_sum', title='integrated emission over the line mask')
ax.legend(fontsize=8)
ax = axs[0, 1]
ax.plot(sza, snr, '.', ms=3)
ax.axhline(args.snr, color='r', lw=0.8)
ax.set(yscale='log', xlabel='SZA', ylabel='SNR (total error)', title='SNR incl. template-dayglow systematic')
ax = axs[1, 0]
for e, lab in ((rn, 'random (×√χ²)'), (rb, 'bg model (×√χ²)'), (rd, 'template dayglow')):
    ax.plot(sza, e / np.abs(ls), '.', ms=3, label=lab)
ax.set(yscale='log', xlabel='SZA', ylabel='error / line_sum', title='error budget')
ax.legend(fontsize=8)
ax = axs[1, 1]
ev = np.where(np.arange(len(sza)) > np.argmin(sza))[0]
for zz in [float(x) for x in args.show_sza.split(',')]:
    i = ev[np.argmin(np.abs(sza[ev] - zz))]
    e = ds.emission.values[i, k]
    tot = np.sqrt((ds.noise.values[i, k] ** 2 + ds.bg_model_err.values[i, k] ** 2) * chi[i] + ds.dayglow_err.values[i, k] ** 2)
    sc = np.nanmax(np.abs(e))
    l, = ax.plot(wl, e / sc, lw=0.8, label=f'SZA {sza[i]:.1f} (÷{sc:.2g}, SNR {snr[i]:.1f})')
    ax.fill_between(wl, (e - tot) / sc, (e + tot) / sc, color=l.get_color(), alpha=0.2, lw=0)
lm = np.atleast_1d(ds.attrs['line_mask'])
ax.axvspan(lm[0], lm[1], color='0.92', zorder=0)
ax.axhline(0, color='k', lw=0.5)
ax.set(xlabel='wavelength [nm]', ylabel='emission (normalised)', title='emission spectra ± total error')
ax.legend(fontsize=7)
for a in axs.flat[:3]:
    a.grid(alpha=0.3)
    a.set_xlim(85, 111)
fig.suptitle(f'{ds.attrs["date"]} {ds.attrs["window"]}, za {z:.2f}°, template {ds.attrs["template_date"]}')
fig.tight_layout()
out = Path(__file__).resolve().parent / 'plots' / f'l3tw_{ds.attrs["date"]}_{ds.attrs["window"]}.png'
fig.savefig(out, dpi=150)
print(f'wrote {out}')
for lo, hi in [(90, 92), (92, 94), (94, 96), (96, 100), (100, 110)]:
    m = (sza >= lo) & (sza < hi)
    print(f'SZA {lo}-{hi}: {100 * np.mean(good[m]):.0f}% pass (q=0, SNR≥{args.snr:g}), median SNR {np.nanmedian(snr[m]):.1f}')
plt.show()
