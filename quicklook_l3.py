"""Quick-look plots of an L3 day: keograms (brightness and fit quality) and example frame fits.

Run (from l3_converter/):
  python quicklook_l3.py 20251116 6300
  python quicklook_l3.py 20251116 5577 --sza 96.5,98,100,104,115 --za 0.5
  python quicklook_l3.py 20251116 7774 --snr max,10,5,3,1,0     # night-only features: frames picked by SNR
  python quicklook_l3.py 20251116 7826 --snr max,20,10,5,3,0
  python quicklook_l3.py 20260301 6300 --no-fits                # keograms only

The frame fits are recomputed with the converter's own setup (`hmsao_l3_converter.prepare`) and the
feature script's `process_frame`, so they show exactly what the converter did.

Writes plots/l3_keogram_<date>_<feature>.png/.pdf and plots/l3_fits_<date>_<feature>_za<za>.png/.pdf
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import annoray as ar
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import l3_plots as P  # noqa: E402
from hmsao_l3_converter import FEATURES, L3Config, prepare  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('date')
p.add_argument('feature', help='L3 feature: 6300, 5577, 7774 or 7826')
p.add_argument('--l3dir', default='~/local_data/hmsao-v2/l3')
p.add_argument('--l1cdir', default='~/local_data/hmsao-v2/l1c')
p.add_argument('--prefix', default='hmsaov2_l3')
p.add_argument('--location', type=float, nargs=3, default=(67.8, 20.4, 420.0))
p.add_argument('--sza', default='96.5,98,100,104,115', help='SZAs of the example frames (evening branch)')
p.add_argument('--snr', default='max,10,5,3,1,0',
               help='night-only features: SNR (brightness/total_err) of the example frames; "max" = brightest')
p.add_argument('--za', type=float, default=0.5, help='za of the example frames')
p.add_argument('--template-dir', default=str(HERE / 'templates' / '1deg'), help='aux files (as for the converter)')
p.add_argument('--no-fits', action='store_true')
a = p.parse_args()

out = HERE / 'plots'
out.mkdir(exist_ok=True)
date, tag = a.date, a.feature
fn = Path(a.l3dir).expanduser() / date[:6] / f'{a.prefix}_{date}_{tag}.nc'
ds = ar.load_dataset(fn)
F = FEATURES[tag]
feat = F.module
win = F.window
win_tag = tag                                     # file-name part

# ---- keograms
fig = P.fig_keograms(ds, tag, title=f'{date} {win_tag}: L3 brightness and fit quality ('
                    + (f'template {ds.attrs[f"{tag}_template_date"]}' if f'{tag}_template_date' in ds.attrs
                       else f'reference {ds.attrs.get(f"{tag}_reference_date", "?")}') + ')')
for ext in ('png', 'pdf'):
    fig.savefig(out / f'l3_keogram_{date}_{win_tag}.{ext}', dpi=150)
plt.close(fig)
print(f'wrote plots/l3_keogram_{date}_{win_tag}.png/.pdf')

if a.no_fits:
    sys.exit()

# ---- example frame fits (evening branch: after the SZA minimum)
# the aux file the L3 file was made with (hmsaov2_<kind>_<date>_<feature>.nc)
auxname = str(ds.attrs.get(f'{tag}_aux_file', ''))
auxdate = auxname.split('_')[-2] if auxname.count('_') >= 3 else None
cfg = L3Config(rootdir=a.l1cdir, destdir=a.l3dir, dest_prefix=a.prefix, overwrite=False, features=[tag],
               dates=[date], obs_location=tuple(a.location), template_dir=a.template_dir,
               aux_dates={tag: auxdate} if auxdate else None)
day = prepare([tag], date, cfg)
st, opts = day.setups[tag], day.opts[tag]
k = int(np.argmin(np.abs(day.za - a.za)))
frames = []
if getattr(feat, 'NIGHT_ONLY', False):
    # frames picked by the SNR stored in the L3 file (brightness / total_err) at this za
    zk = int(np.argmin(np.abs(ds.za.values - day.za[k])))
    with np.errstate(invalid='ignore', divide='ignore'):
        snr = ds[tag].values[:, zk] / ds[f'{tag}_total_err'].values[:, zk]
    ts3 = ds.tstamp.values
    picked = []
    for target in a.snr.split(','):
        cand = np.where(np.isfinite(snr))[0]
        cand = cand[~np.isin(cand, picked)]
        if not len(cand):
            break
        j3 = cand[np.argmax(snr[cand])] if target.strip() == 'max' else cand[np.argmin(np.abs(snr[cand] - float(target)))]
        picked.append(int(j3))
    for j3 in sorted(picked, key=lambda j: -snr[j]):
        i = int(np.argmin(np.abs(day.tstamp - ts3[j3])))
        I, S, C = day.frames([i])
        r = feat.process_frame(I[0, k], S[0, k], None if C is None else C[0, k], st, k, opts)
        if r is None:
            continue
        t = str(P.times([day.tstamp[i]])[0])[11:19]
        frames.append(dict(y=I[0, k], s=S[0, k], result=r, k=k,
                           label=f'SNR {snr[j3]:.1f}: {t} UTC, SZA {day.sza[i]:.0f}°'))
    if tag == '7826':
        fig = P.fig_band_fits(day.wl, frames, st, title=f'{date} {win_tag} N₂⁺ Meinel (2,0), za {day.za[k]:.1f}°: '
                                                        f'band fits, high to low SNR')
    else:
        fig = P.fig_multiplet_fits(day.wl, frames, st, title=f'{date} {win}, za {day.za[k]:.1f}°: joint fits, '
                                                             f'high to low SNR')
else:
    inoon = int(np.argmin(day.sza))
    ev = np.arange(inoon, len(day.sza))
    for target in (float(x) for x in a.sza.split(',')):
        i = int(ev[np.argmin(np.abs(day.sza[ev] - target))])
        I, S, C = day.frames([i])
        r = feat.process_frame(I[0, k], S[0, k], None if C is None else C[0, k], st, k, opts)
        if r is None:
            continue
        t = str(P.times([day.tstamp[i]])[0])[11:16]
        frames.append(dict(y=I[0, k], result=r, k=k, label=f'SZA {day.sza[i]:.1f}°  ({t} UTC)'))
    fig = P.fig_frame_fits(day.wl, frames, st, title=f'{date} {win}, za {day.za[k]:.1f}°: background and line fits')
for ext in ('png', 'pdf'):
    fig.savefig(out / f'l3_fits_{date}_{win_tag}_za{day.za[k]:+.1f}.{ext}', dpi=150)
plt.close(fig)
print(f'wrote plots/l3_fits_{date}_{win_tag}_za{day.za[k]:+.1f}.png/.pdf')
