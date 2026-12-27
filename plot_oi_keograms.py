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
  row 6  IMF Bz (GSM) [nT], OMNI 1-min (NASA CDAWeb, OMNI_HRO_1MIN). OMNI is time-shifted to the bow-shock nose,
         so the ionosphere responds a few (~5-10) minutes later than the time shown.
  row 7  Kiruna (KIR, IRF / INTERMAGNET) ground magnetometer ΔH [nT], 1-min, H = sqrt(X² + Y²), from the BGS
         INTERMAGNET service ('best available': definitive when published). ΔH = H - median H over
         --h-baseline UT hours of the same day (default 06-14 UT, ~08:30-16:30 MLT, usually quiet at Kiruna);
         a rough baseline, not a quiet-day curve. Negative bays = westward electrojet (substorm expansion).
         Both are downloaded once per date to --geodir (omni_bz_<date>.csv, kir_<date>.txt); --no-geo leaves
         rows 6-7 out. If a download fails the panel says so and the figure is still made.
         Substorm phases from the SUBSTORM_PHASES table (chosen by hand, not from an index) are marked by short
         ticks on the edges of rows 2-7 and named by |__| brackets under the last row; --phase-style picks
         other markings, --no-phases leaves them out.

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
from matplotlib.ticker import MultipleLocator  # noqa: E402
from matplotlib.transforms import offset_copy  # noqa: E402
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
    p.add_argument('--geo', action=argparse.BooleanOptionalAction, default=True,
                   help='last rows: IMF Bz (OMNI) and Kiruna ΔH (default; --no-geo leaves them out)')
    p.add_argument('--geodir', default='~/local_data/geomag', help='download cache for OMNI and KIR files')
    p.add_argument('--phases', action=argparse.BooleanOptionalAction, default=True,
                   help='mark the SUBSTORM_PHASES of the date (default; --no-phases: off)')
    p.add_argument('--phase-style', default='ticks', choices=PHASE_STYLES,
                   help='ticks: short marks on the panel edges, named by |__| brackets under the last panel (default); '
                        'bar: a thin row of phase blocks under the SZA row; split: thick lines in Bz/ΔH, thin dotted in the images; shade: tints in '
                        'Bz/ΔH, edge marks on the images; lines: thick lines through all panels')
    p.add_argument('--geo-smooth', type=float, default=5,
                   help='running mean [min] drawn over the 1-min Bz and ΔH (default 5; 1: raw values only)')
    p.add_argument('--h-baseline', type=float, nargs=2, default=[6.0, 14.0], metavar=('UT0', 'UT1'),
                   help='UT hours whose median H is the ΔH baseline (default 6 14)')
    p.add_argument('--outdir', default=str(HERE / 'plots'))
    return p


# --------------------------------------------------------------------------- IMF Bz and Kiruna magnetometer
OMNI_URL = ('https://cdaweb.gsfc.nasa.gov/hapi/data?id=OMNI_HRO_1MIN&parameters=BZ_GSM'
            '&time.min={d0}T00:00:00Z&time.max={d1}T00:00:00Z&format=csv')
KIR_URL = ('https://imag-data.bgs.ac.uk/GIN_V1/GINServices?Request=GetData&format=iaga2002&testObsys=0'
           '&observatoryIagaCode=KIR&samplesPerDay=minute&publicationState=best-avail&dataStartDate={d}'
           '&dataDuration=1&orientation=native')


def _fetch(url: str, fn: Path) -> Path:
    """Download `url` to `fn` once (cache)."""
    if not fn.exists():
        import urllib.request
        fn.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (research-script)'})
        with urllib.request.urlopen(req, timeout=60) as r:
            body = r.read()
        if not body.strip():
            raise ValueError(f'empty response from {url}')
        fn.write_bytes(body)
    return fn


def _day(date: str) -> tuple[str, str, float]:
    t0 = datetime.strptime(date, '%Y%m%d').replace(tzinfo=timezone.utc)
    d1 = datetime.fromtimestamp(t0.timestamp() + 86400, tz=timezone.utc)
    return t0.strftime('%Y-%m-%d'), d1.strftime('%Y-%m-%d'), t0.timestamp()


def imf_bz(date: str, geodir: Path) -> tuple[np.ndarray, np.ndarray]:
    """OMNI 1-min IMF Bz GSM: (tstamp [s], Bz [nT]); fill values NaN."""
    d0, d1, _ = _day(date)
    fn = _fetch(OMNI_URL.format(d0=d0, d1=d1), geodir / f'omni_bz_{date}.csv')
    ts, bz = [], []
    for line in fn.read_text().splitlines():
        t, v = line.split(',')
        ts.append(datetime.fromisoformat(t.replace('Z', '+00:00')).timestamp())
        bz.append(float(v))
    bz = np.array(bz)
    bz[np.abs(bz) > 999] = np.nan                      # OMNI fill 9999.99
    return np.array(ts), bz


def kir_dh(date: str, geodir: Path, baseline=(6.0, 14.0)) -> tuple[np.ndarray, np.ndarray, float]:
    """Kiruna 1-min ΔH [nT] (IAGA-2002 X, Y): (tstamp [s], ΔH, baseline H)."""
    d0, _, t_day = _day(date)
    fn = _fetch(KIR_URL.format(d=d0), geodir / f'kir_{date}.txt')
    lines = fn.read_text().splitlines()
    hdr = next(i for i, l in enumerate(lines) if l.startswith('DATE'))
    cols = lines[hdr].replace('|', '').split()
    ix, iy = cols.index('KIRX'), cols.index('KIRY')
    ts, X, Y = [], [], []
    for l in lines[hdr + 1:]:
        f = l.split()
        if len(f) <= iy:
            continue
        ts.append(datetime.fromisoformat(f'{f[0]}T{f[1]}').replace(tzinfo=timezone.utc).timestamp())
        X.append(float(f[ix]))
        Y.append(float(f[iy]))
    ts, X, Y = np.array(ts), np.array(X), np.array(Y)
    X[X >= 88888], Y[Y >= 88888] = np.nan, np.nan       # IAGA-2002 missing values (99999.00, 88888.00)
    H = np.hypot(X, Y)
    q = (ts >= t_day + 3600 * baseline[0]) & (ts < t_day + 3600 * baseline[1]) & np.isfinite(H)
    if not q.any():
        raise ValueError(f'no KIR data in the baseline hours {baseline[0]:g}-{baseline[1]:g} UT')
    h0 = float(np.median(H[q]))
    return ts, H - h0, h0


# Substorm phases (date) -> [(start UT, end UT, name)], chosen BY HAND from IMF Bz, KIR ΔH and the keograms;
# marked in rows 2-7 (see --phase-style; --no-phases leaves them out). Add rows here for other dates.
SUBSTORM_PHASES = {
    '20251223': [('16:00', '18:15', 'growth'), ('18:15', '19:20', 'expansion')],
}
PHASE_LABEL = '#c0392b'        # phase names (bold red)
# Sizes at the final size: the figure is drawn at the paper's \textwidth (AGU draft: 5.5 in), so it is not
# scaled when included with width=\textwidth. Text [pt]: tick labels 8, other text 9, panel letters 10.
FIG_W = 5.5
FS_TICK, FS, FS_LETTER = 8, 9, 10
PHASE_COLOURS = {'growth': '#fde9b5', 'expansion': '#c8efe5', 'recovery': '#e6e6e6'}   # light tints
PHASE_STYLES = ('bar', 'ticks', 'split', 'shade', 'lines')


def _phases(date: str):
    """[(t0, t1, name)] of `date` as matplotlib times."""
    out = []
    for t0, t1, name in SUBSTORM_PHASES.get(date, []):
        e = [datetime.strptime(f'{date} {t}', '%Y%m%d %H:%M').replace(tzinfo=timezone.utc).timestamp() for t in (t0, t1)]
        tt = times(np.array(e))
        out.append((tt[0], tt[1], name))
    return out


def spacer_colorbar(fig, ax, label: str = ''):
    """An empty colorbar slot, so the axis has the same x extent as the keograms (they have a colorbar);
    `label` is written where the keograms have their colorbar labels."""
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=REDS), ax=ax, pad=0.01, fraction=0.03)
    cb.solids.set_visible(False)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=FS_TICK, labelcolor='none')   # same width as the real ones
    cb.set_ticks([0, 0.5, 1], labels=['0', '00', '0'])
    if label:
        cb.set_label(label, color=INK, fontsize=FS)
    return cb


def phase_names(ax, date: str):
    """Name each phase above `ax`, just right of its start."""
    tr = offset_copy(ax.get_xaxis_transform(), fig=ax.figure, x=3, units='points')
    for t0, _, name in _phases(date):
        ax.text(t0, 1.02, name, ha='left', va='bottom', transform=tr, fontsize=FS, fontweight='bold',
                color=PHASE_LABEL)


def _edges(date: str):
    """Phase boundaries; one shared by two phases counts once."""
    return sorted({t for t0, t1, _ in _phases(date) for t in (t0, t1)})


def phase_lines(ax, date: str, lw=1.2, ls='-', color=INK):
    for t in _edges(date):
        ax.axvline(t, color=color, lw=lw, ls=ls, zorder=4)


def phase_ticks(ax, date: str, length=0.1):
    """Short thick marks at the top and bottom edges of `ax`, at the phase boundaries."""
    tr = ax.get_xaxis_transform()
    for t in _edges(date):
        for y0, y1 in ((1 - length, 1), (0, length)):
            ax.plot([t, t], [y0, y1], transform=tr, color=INK, lw=1.5, solid_capstyle='butt', zorder=6,
                    clip_on=False)


def phase_brackets(ax, date: str, y=-28, cap=4, gap_min=8.0):
    """A |____| bracket under `ax` for each phase (y points below the axis, below the tick labels),
    the phase name under it from its left end, or ending at its right end if the next phase follows on,
    so that neighbouring names part at the shared boundary (a long name may run past a short bracket).
    Neighbouring brackets keep a gap of `gap_min` minutes."""
    fig = ax.figure
    g = np.timedelta64(int(gap_min * 30), 's')          # half the gap
    base = offset_copy(ax.get_xaxis_transform(), fig=fig, y=y, units='points')
    label = offset_copy(ax.get_xaxis_transform(), fig=fig, x=1, y=y - 2, units='points')
    label_r = offset_copy(ax.get_xaxis_transform(), fig=fig, x=-1, y=y - 2, units='points')
    up = [(0, 0), (0, 1)]                               # a path marker from its anchor upward, ms/2 long
    ph = _phases(date)
    for i, (t0, t1, name) in enumerate(ph):
        a0, a1 = t0 + g, t1 - g
        ax.plot([a0, a1], [0, 0], transform=base, color=INK, lw=1.0, clip_on=False)
        ax.plot([a0, a1], [0, 0], transform=base, ls='none', marker=up, ms=2 * cap, mew=1.0, mec=INK,
                clip_on=False)                          # the caps, in points (positions settle only at draw)
        right = i + 1 < len(ph) and ph[i + 1][0] == t1      # the next phase follows on: name ends here
        ax.text(a1 if right else a0, 0, name, transform=label_r if right else label,
                ha='right' if right else 'left', va='top', fontsize=FS,
                fontweight='bold', color=PHASE_LABEL)


def phase_shade(ax, date: str):
    for t0, t1, name in _phases(date):
        ax.axvspan(t0, t1, color=PHASE_COLOURS.get(name, '#e6e6e6'), lw=0, zorder=0)


def phase_bar(ax, fig, date: str):
    """A thin row: one tinted block per phase, outlined, on a blank axis."""
    for t0, t1, name in _phases(date):
        ax.axvspan(t0, t1, ymin=0.1, ymax=0.9, fc=PHASE_COLOURS.get(name, '#e6e6e6'), ec=INK, lw=0.8)
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(axis='x', length=0)
    spacer_colorbar(fig, ax)
    phase_names(ax, date)


def running_mean(y: np.ndarray, n: int) -> np.ndarray:
    """Centred running mean over `n` samples, ignoring NaN (NaN where the whole window is NaN)."""
    if n <= 1:
        return y
    ok = np.isfinite(y)
    k = np.ones(n)
    num = np.convolve(np.where(ok, y, 0.0), k, mode='same')
    den = np.convolve(ok.astype(float), k, mode='same')
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, num / den, np.nan)


def geo_panel(ax, fig, kind: str, date: str, a, ts_hm, sza):
    """IMF Bz ('bz') or Kiruna ΔH ('dh') against time, with the SZA marks of the keograms."""
    _style(ax)
    # keep the x extent equal to the keograms (they have a colorbar)
    spacer_colorbar(fig, ax)
    ax.axhline(0, color=INK2, lw=0.5)
    ax.grid(True, axis='y', color=MASK_GREY, lw=0.5)
    geodir = Path(a.geodir).expanduser()
    try:
        if kind == 'bz':
            t, y = imf_bz(date, geodir)
            ax.set_ylabel('IMF $B_z$\n[nT]', color=INK, fontsize=FS)
            note = 'OMNI 1-min, GSM, bow-shock shifted'
        else:
            t, y, h0 = kir_dh(date, geodir, a.h_baseline)
            ax.set_ylabel('KIR $\\Delta H$\n[nT]', color=INK, fontsize=FS)
            note = f'baseline: median H {a.h_baseline[0]:02.0f}–{a.h_baseline[1]:02.0f} UT ({h0:.0f} nT)'
    except Exception as e:                              # no network / no data: keep the figure
        print(f'{date}: {kind} panel skipped: {e}')
        ax.text(0.5, 0.5, f'no {"IMF Bz" if kind == "bz" else "KIR ΔH"} data ({type(e).__name__})',
                transform=ax.transAxes, ha='center', va='center', color=INK2, fontsize=FS)
        return
    n = int(round(a.geo_smooth))                       # the series are 1-min
    if n > 1:
        ax.plot(times(t), y, color='#b4b4b4', lw=0.4)  # 1-min values, faint
    ax.plot(times(t), running_mean(y, n), color=INK, lw=0.8)
    if kind == 'bz':                                   # room under the data for the note
        lo, hi = np.nanmin(y), np.nanmax(y)
        ax.set_ylim(lo - 0.45 * (hi - lo), hi + 0.08 * (hi - lo))
        ax.yaxis.set_major_locator(MultipleLocator(5))
    ax.text(0.008, 0.04, note, transform=ax.transAxes, ha='left', va='bottom', fontsize=FS_TICK, color=INK2, zorder=5,
            bbox=dict(fc='white', ec='none', alpha=0.85, pad=1.5))
    sza_lines(ax, ts_hm, sza)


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
            ax.axvline(t[c], color=INK2, lw=0.6, ls='--')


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
    ax.set_ylabel('za [°]', color=INK, fontsize=FS)
    _style(ax)
    # keep the x extent equal to the keograms (they have a colorbar)
    spacer_colorbar(fig, ax, 'KRN RGB ASI\n(along slit)')
    track = Path(a.krn_track).expanduser() if a.krn_track else krn_track_for(date)
    print(f'{date}: KRN slit track {track.name}')
    k = krn_keogram(date, Path(a.krndir).expanduser(), a.krn_size, track)
    if k is None:
        ax.text(0.5, 0.5, f'no KRN images for {date} in {a.krndir}', transform=ax.transAxes, ha='center',
                va='center', color=INK2, fontsize=FS)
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
    ng = 2 if a.geo else 0
    phases = a.phases and date in SUBSTORM_PHASES
    style = a.phase_style if phases else None
    if style in ('split', 'shade') and not a.geo:
        style = 'lines'
    nb = 1 if style == 'bar' else 0                     # the phase bar: a thin row under the SZA row
    nbr = 1 if style == 'ticks' else 0                  # room for the |__| brackets under the last row
    fig, all_axs = plt.subplots(4 + nb + nk + ng, 1, sharex=True, layout='constrained',
                                figsize=(FIG_W, 1.5 + 0.25 * nb + 1.1 * (3 + nk) + 0.85 * ng + 0.3 * nbr),
                                gridspec_kw=dict(
                                    height_ratios=[0.8] + [0.14] * nb + [1, 1, 1] + [1] * nk + [0.75] * ng))
    fig.get_layout_engine().set(h_pad=0.02, hspace=0.0, w_pad=0.02)
    if nb:
        phase_bar(all_axs[1], fig, date)
    axs = np.delete(all_axs, 1) if nb else all_axs      # the data panels (a), (b), ...
    # row 1: SZA with the processing regions
    ax = axs[0]
    ax.plot(times(ts), sza, color=INK, lw=1.0)
    regions = [(0, 96, MASK_GREY, 'not processed (< 96°)'), (96, 108, '#fcd2bb', 'twilight (96–108°)'),
               (108, 180, '#cce3fd', 'night (> 108°)')]
    y0, y1 = np.nanmin(sza) - 6, np.nanmax(sza) + 2     # room above the curve for the top band's name
    ax.set_ylim(y0, y1)
    ax.invert_yaxis()
    for lo, hi, col, name in regions:                  # each band named at the right, clear of the curve
        ax.axhspan(lo, hi, color=col, lw=0, zorder=0)
        lo_, hi_ = max(lo, y0), min(hi, y1)
        if hi_ > lo_:
            ax.text(0.992, (lo_ + hi_) / 2 if name.startswith('night') is False else lo_ + 0.3 * (hi_ - lo_),
                    name, transform=ax.get_yaxis_transform(), ha='right', va='center', fontsize=FS_TICK,
                    color=INK, zorder=5)
    sza_lines(ax, ts, sza)
    ax.set_ylabel('SZA [°]', color=INK, fontsize=FS)
    _style(ax)
    # keep the x extent equal to the keograms (they have a colorbar)
    spacer_colorbar(fig, ax)

    # rows 2-4: brightness keograms
    for ax, (tag, name, cmap) in zip(axs[1:4], LINES):
        im = keogram(ax, ts, ds[tag].za.values, Bs[tag], cmap, Normalize(0, fracs.get(tag, 1.0) * vmax),
                     f'{name}\n[kR]', fig, sza)
        ax.set_ylabel('za [°]', color=INK, fontsize=FS)
        for ln in ax.lines:                            # keogram()'s SZA marks, thinner at this size
            ln.set_linewidth(0.6)
        im.colorbar.set_label(f'{name}\n[kR]', color=INK, fontsize=FS)
        im.colorbar.ax.tick_params(labelsize=FS_TICK)
    if a.krn:
        krn_panel(axs[4], fig, date, a, ts, sza)
    if a.geo:
        geo_panel(axs[4 + nk], fig, 'bz', date, a, ts, sza)
        geo_panel(axs[5 + nk], fig, 'dh', date, a, ts, sza)
        axs[-1].set_xlim(times(ts[[0, -1]]))           # the line panels cover the whole UTC day
    geo_axs = list(axs[4 + nk:]) if a.geo else []
    img_axs = list(axs[1:4 + nk])                      # keograms and KRN
    if style == 'lines':                               # thick black lines through panels (b) on
        for ax in axs[1:]:
            phase_lines(ax, date)
        phase_names(geo_axs[0] if geo_axs else axs[1], date)
    elif style == 'ticks':                             # short marks on the edges of panels (b) on
        for ax in axs[1:]:
            phase_ticks(ax, date)
        phase_brackets(axs[-1], date)                  # |____| brackets with names under the last panel
    elif style == 'split':                             # thick lines in Bz/ΔH, thin dotted in the images
        for ax in geo_axs:
            phase_lines(ax, date)
        for ax in img_axs:
            phase_lines(ax, date, lw=0.9, ls=':')
        phase_names(geo_axs[0], date)
    elif style == 'shade':                             # tints in Bz/ΔH, edge marks on the images
        for ax in geo_axs:
            phase_shade(ax, date)
        for ax in img_axs:
            phase_ticks(ax, date)
        phase_names(geo_axs[0], date)
    for i, ax in enumerate(axs):                       # panel letters (a), (b), ... in the top-left corner
        ax.text(0.008, 0.93, f'({chr(ord("a") + i)})', transform=ax.transAxes, ha='left', va='top',
                fontsize=FS_LETTER, fontweight='bold', color=INK, zorder=6,
                bbox=dict(fc='white', ec='none', alpha=0.85, pad=1.0))
    # set after keogram() (it installs its own HH:MM formatter); the x axis is shared, so once is enough
    axs[-1].xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 3)))
    axs[-1].xaxis.set_major_formatter(_hhmm_date)
    axs[-1].set_xlabel('Time [UTC]', color=INK, fontsize=FS)
    if style == 'shade':
        for ax in geo_axs:                             # the tint sits behind the line, not over it
            ax.set_axisbelow(True)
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
        if a.phases and date in SUBSTORM_PHASES:      # phase lines drawn: say so in the name
            stem = stem.with_name(stem.name + '_phases')
        for ext in ('png', 'pdf'):
            fig.savefig(f'{stem}.{ext}', dpi=300)       # no bbox_inches: the canvas stays FIG_W wide
        plt.close(fig)
        print(f'wrote {stem}.png / .pdf')


if __name__ == '__main__':
    main()
