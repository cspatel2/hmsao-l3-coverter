"""HMSAO-V2 L1C -> L3: brightness of spectral FEATURES, night and (6300/5577) twilight.

Laid out like l2_converter/hmsao_l2_converter.py. This script does everything about data and files
(finding files, loading, SZA, za binning, SZA rules, writing); the physics is in one
`line_intensity_calc_<type>.py` script per feature type, chosen by the FEATURES table.

L3 is organised by feature, not by L1C window: one output file per feature and day,
<prefix>_<date>_<feature>.nc. Features and the L1C window they are read from:

  6300  O I 630.0 nm            (window 6300)
  5577  O I 557.7 nm            (window 5577)
  7774  O I 777.4 nm triplet    (window 7774)
  7826  N2+ Meinel (2,0) band   (window 7774)

Features from the same window are computed together (each frame is read once) and written to separate files.
The window appears only as the attribute `source_window`.

SZA rules (frames outside them are NaN in the output):
  every feature                : NaN for SZA < --sza-cut (96°)
  twilight-capable (6300, 5577): processed for SZA ≥ 96° (twilight 96–108°, night > 108°)
  night-only (7774, 7826)      : processed for SZA > --night-sza (108°) only

Example:
  python hmsao_l3_converter.py ~/local_data/hmsao-v2/l1c ~/local_data/hmsao-v2/l3 hmsaov2 \\
      --features 6300,5577,7774,7826 --dates 20251116,20260301 --location 67.84 20.41 420 \\
      --aux-date 6300:20260301,5577:20260301,7774:20251116,7826:20251116

Aux files (day template for 6300/5577, triplet reference for 7774, band reference for 7826) are named by
feature and come from --aux-date; a missing one is built first with the feature's make_aux_<type>.py, so one
command runs everything.
"""
from __future__ import annotations

import argparse
import importlib
import multiprocessing as mp
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from types import ModuleType
from typing import List, Tuple

import annoray as ar
import numpy as np
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import line_intensity_calc_oi_single as oi_single  # noqa: E402
import line_intensity_calc_oi7774 as oi7774  # noqa: E402
import line_intensity_calc_n2p7826 as n2p7826  # noqa: E402
from twilight import _bin_rows, bin_mean, binned_za, l1c_files, mean_frames, solar_zenith_angle, za_nbin  # noqa: E402

@dataclass(frozen=True)
class Feature:
    name: str               # L3 feature name: output file, variable prefix, aux file name
    window: str             # L1C window it is read from
    module: ModuleType      # line_intensity_calc_<type>
    long_name: str


FEATURES: dict[str, Feature] = {f.name: f for f in (
    Feature('6300', '6300', oi_single, 'O I 630.0 nm (red line)'),
    Feature('5577', '5577', oi_single, 'O I 557.7 nm (green line)'),
    Feature('7774', '7774', oi7774, 'O I 777.4 nm triplet'),
    Feature('7826', '7774', n2p7826, 'N2+ Meinel (2,0) band, 782-786 nm'),
)}


@dataclass
class L3Config:
    """Configuration for L3 conversion.

    rootdir      : L1C directory (searched recursively if it has no .nc files itself)
    destdir      : L3 output root; files go to destdir/YYYYMM/<prefix>_<date>_<feature>.nc
    dest_prefix  : output filename prefix ('_l3' is appended if missing)
    overwrite    : overwrite existing output, else skip
    features     : features to process, e.g. ['6300', '7826'] (None: all whose L1C window has data)
    dates        : YYYYMMDD dates (None: all available)
    obs_location : (lat, lon, elev) of the site
    template_dir : aux files (day templates, references) of the feature scripts (make_aux_<feature>.py)
    aux_dates    : feature -> YYYYMMDD of the aux file to use ('*' = every feature), e.g.
                   {'6300': '20260301', '5577': '20260301', '7774': '20251116', '7826': '20251116'}. A missing
                   aux file is built first (make_aux_<type>.build). None: the single aux file per feature in
                   template_dir.
    rebuild_aux  : rebuild the aux files of aux_dates even if they exist (once per run)
    aux_zabinsize: za bin size [deg] of aux files built here
    sza_cut      : NaN below this SZA for every feature
    night_sza    : night-only features are processed above this SZA
    save_spectra : also save the per-pixel emission spectra (large)
    min_exposure : s; shorter frames get quality bit 32 in every feature (e.g. 0.1 s test frames)
    chunk        : frames per task when running in this process (workers = 1)
    workers      : parallel worker processes for the fits (1: run in this process)
    block        : frames per worker task
    progress     : show a tqdm progress bar
    """
    rootdir: str | Path
    destdir: str | Path
    dest_prefix: str | None
    overwrite: bool
    features: List[str] | None
    dates: List[str] | None
    obs_location: Tuple[float, float, float]
    template_dir: str | Path = HERE / 'templates' / '1deg'
    aux_dates: dict | None = None
    rebuild_aux: bool = False
    aux_zabinsize: float = 1.0
    sza_cut: float = 96.0
    night_sza: float = 108.0
    save_spectra: bool = False
    min_exposure: float = 1.0
    chunk: int = 40
    workers: int = max(1, min((os.cpu_count() or 2) - 2, 16))
    block: int = 2
    progress: bool = True
    night_mean_frames: int = 60      # night frames averaged for the same-day line shape
    min_night_frames: int = 10       # fewer than this: use the template day's line shape
    save: bool = True
    feature_options: dict = field(default_factory=dict)   # feature name -> Options kwargs


def str2bool(value: str) -> bool:
    if value.lower() in ('true', '1', 't', 'y', 'yes'):
        return True
    if value.lower() in ('false', '0', 'f', 'n', 'no'):
        return False
    raise ValueError(f'Invalid boolean value: {value}')


_L1C_NAME = re.compile(r'_(\d{8})_(\d{4})(?:\[\d+\])?$')   # ..._<date>_<win>.nc or ..._<date>_<win>[NN].nc


def get_win_from_fn(fn: str | Path) -> str:
    m = _L1C_NAME.search(Path(fn).stem)
    return m.group(2) if m else ''


def get_date_from_fn(fn: str | Path) -> str:
    m = _L1C_NAME.search(Path(fn).stem)
    return m.group(1) if m else ''


def git_rev() -> str:
    try:
        rev = subprocess.check_output(['git', '-C', str(HERE), 'rev-parse', '--short', 'HEAD'],
                                      text=True, stderr=subprocess.DEVNULL).strip()
        # '-dirty' if any L3 code here differs from the commit or is untracked
        status = subprocess.check_output(['git', '-C', str(HERE), 'status', '--porcelain', '--', '*.py'],
                                         text=True, stderr=subprocess.DEVNULL).strip()
        return rev + ('-dirty' if status else '')
    except Exception:
        return 'unknown'


def brightness_units(intensity_units: str) -> str:
    """photons/s.cm2.sr.nm -> photons/s.cm2.sr (as L2)."""
    return intensity_units.replace('nm', '').replace('/.', '').rstrip('/.')


def aux_date(feature: str, config: L3Config) -> str | None:
    d = config.aux_dates or {}
    return d.get(feature, d.get('*'))


_AUX_DONE: set = set()      # aux files built (or checked) in this run


def find_aux(feat: Feature, config: L3Config) -> Path:
    """The aux file of feature `feat`.

    With an aux date for this feature (config.aux_dates): <template_dir>/hmsaov2_<kind>_<date>_<feature>.nc,
    built first with the feature's make_aux module (from its L1C window) if it is missing (or once per run with
    rebuild_aux). Without: the single *_<kind>_*_<feature>.nc in template_dir.
    """
    mod, name, win = feat.module, feat.name, feat.window
    kind = mod.AUX
    tdir = Path(config.template_dir).expanduser()
    date = aux_date(name, config)
    if date is None:
        fns = sorted(tdir.glob(f'*_{kind}_*_{name}.nc'))
        if len(fns) != 1:
            raise FileNotFoundError(f'need exactly one {kind} for {name} in {tdir}, found {len(fns)} '
                                    f'({", ".join(f.name for f in fns)}); give --aux-date to choose or build one')
        return fns[0]
    builder = importlib.import_module(mod.AUX_BUILDER)
    fn = tdir / builder.aux_filename(date, name)
    key = (mod.AUX_BUILDER, date, name)
    if key not in _AUX_DONE and (config.rebuild_aux or not fn.exists()):
        root = Path(config.rootdir).expanduser()
        src = l1c_files(root, date, win) or l1c_files(root, date, win, '**/')
        if not src:
            raise FileNotFoundError(f'cannot build the {kind} for {name}: no L1C files for {date} {win} under {root}')
        print(f'building {kind} for {name} from {date} ({mod.AUX_BUILDER}) ...', flush=True)
        t0 = perf_counter()
        fn = builder.build(date, win, l1cdir=str(src[0].parent), outdir=str(tdir), zabinsize=config.aux_zabinsize,
                           location=tuple(config.obs_location[:2]), overwrite=True)
        print(f'  {kind} built in {perf_counter() - t0:.0f} s: {fn.name}', flush=True)
    _AUX_DONE.add(key)
    return fn


def sza_region(sza: np.ndarray, config: L3Config) -> np.ndarray:
    """0: SZA < sza_cut (not processed), 1: twilight (sza_cut ≤ SZA ≤ night_sza), 2: night (> night_sza)."""
    return np.where(sza < config.sza_cut, 0, np.where(sza <= config.night_sza, 1, 2)).astype(np.int8)


def processed_frames(feat: Feature, sza: np.ndarray, config: L3Config) -> np.ndarray:
    return (sza > config.night_sza) if feat.module.NIGHT_ONLY else (sza >= config.sza_cut)


@dataclass
class DayInputs:
    """Everything needed to process (or plot) the features of one L1C window on one day, set up exactly as the
    converter does."""
    window: str
    date: str
    feats: list                     # Feature
    ds: ar.Dataset                  # lazy L1C, cut to the features' wavelength range
    wl: np.ndarray
    za: np.ndarray                  # za bin centres
    nbin: int                       # L1C rows per za bin
    zabinsize: float
    tstamp: np.ndarray
    sza: np.ndarray
    region: np.ndarray              # 0 / 1 / 2, see sza_region
    setups: dict                    # feature name -> Setup
    opts: dict                      # feature name -> Options
    use: dict                       # feature name -> bool (nt,), frames the SZA rules select
    aux: dict                       # feature name -> aux file (Path)
    has_cal: bool
    location: tuple
    fnames: list = field(default_factory=list)          # L1C files (workers open them themselves)
    wlslice: tuple = (None, None)                       # wavelength range read

    def frames(self, idx) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """za-binned (intensity, noise, cal_err) for tstamp indices `idx`: arrays (t, za, wl)."""
        return read_frames(self.ds, idx, self.nbin, self.has_cal)


def open_l1c(fnames, wlslice) -> ar.Dataset:
    """Lazy L1C of one window and day (one daily file, or the older per-100-frame files), cut in wavelength."""
    return ar.open_mfdataset(list(fnames)).sel(wavelength=slice(*wlslice))


def read_frames(ds: ar.Dataset, idx, nbin: int, has_cal: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """za-binned (intensity, noise, cal_err) for tstamp indices `idx`, arrays (t, za, wl), float64."""
    sub = ds.isel(tstamp=np.atleast_1d(np.asarray(idx)))
    I, S = _bin_rows(sub.intensity.values, sub.noise.values, nbin)
    C = bin_mean(sub.cal_err.values, nbin) if has_cal else None
    return I, S, C


def prepare(features: list[str], date: str, config: L3Config, root_glob: str = '') -> DayInputs | None:
    """Load aux files and L1C (lazily), compute SZA, za bins, the same-day night mean and each feature's setup.
    All `features` must come from the same L1C window."""
    feats = [FEATURES[n] for n in features]
    wins = {f.window for f in feats}
    if len(wins) != 1:
        raise ValueError(f'features {features} come from different L1C windows {sorted(wins)}')
    win = wins.pop()
    lat, lon, elev = (float(x) for x in config.obs_location)

    # aux inputs (templates) and the wavelength range they need
    auxfn = {f.name: find_aux(f, config) for f in feats}
    aux = {n: ar.load_dataset(fn) for n, fn in auxfn.items()}
    ranges = [f.module.wavelength_range(aux[f.name]) for f in feats]
    wlslice = (min(r[0] for r in ranges), max(r[1] for r in ranges))
    zabinsizes = {float(a.attrs['zabinsize']) for a in aux.values()}
    if len(zabinsizes) != 1:
        raise ValueError(f'aux files disagree on za bin size: {zabinsizes}')
    zabinsize = zabinsizes.pop()

    fnames = l1c_files(config.rootdir, date, win, root_glob)
    if not fnames:
        print(f'no L1C files for {date} (window {win})')
        return None
    ds = open_l1c(fnames, wlslice)
    wl = ds.wavelength.values
    nbin = za_nbin(ds, zabinsize)
    za = binned_za(ds, nbin)
    tstamp = ds.tstamp.values
    sza = solar_zenith_angle(tstamp, lat=lat, lon=lon)

    # same-day mean night spectrum (line centre/width), from a sample of SZA > night_sza frames
    night = night_noise = None
    if any(getattr(f.module, 'NEEDS_NIGHT_MEAN', False) for f in feats):
        expo = ds.exposure.values if 'exposure' in ds.data_vars else np.full(len(sza), np.inf)
        inight = np.where((sza > config.night_sza) & (expo >= config.min_exposure))[0]
        if len(inight) >= config.min_night_frames:
            step = max(1, len(inight) // config.night_mean_frames)
            night, night_noise = mean_frames(ds, inight[::step], nbin)
        else:
            print(f'  only {len(inight)} night frames: using the template day line shape')
    setups = {}
    for f in feats:
        m = f.module
        setups[f.name] = (m.setup(aux[f.name], wl, za, win, night=night, night_noise=night_noise)
                          if getattr(m, 'NEEDS_NIGHT_MEAN', False) else m.setup(aux[f.name], wl, za, win))
    opts = {f.name: f.module.Options(save_spectra=config.save_spectra, **config.feature_options.get(f.name, {}))
            for f in feats}
    use = {f.name: processed_frames(f, sza, config) for f in feats}
    return DayInputs(window=win, date=date, feats=feats, ds=ds, wl=wl, za=za, nbin=nbin, zabinsize=zabinsize,
                     tstamp=tstamp, sza=sza, region=sza_region(sza, config), setups=setups, opts=opts, use=use,
                     aux=auxfn, has_cal='cal_err' in ds.data_vars, location=(lat, lon, elev), fnames=fnames,
                     wlslice=wlslice)


# --------------------------------------------------------------------------- parallel fits
_W: dict = {}   # per-worker state: wl, za, setups, opts, L1C source (sent once, at worker start)


def _worker_init(wl, za, setups, opts, src, ds=None) -> None:
    """src = (fnames, wlslice, nbin, has_cal). Each worker opens the L1C itself (on its first task) and reads
    and bins its own frames, so reading runs in parallel and no frame data passes between processes."""
    _W.update(wl=wl, za=za, setups=setups, opts=opts, src=src, ds=ds)


def _block_task(idx, sza, uses: dict, modules: dict):
    """Read frames `idx` once and run every feature that uses any of them.
    Returns (idx, {feature NAME: (positions within idx, calc result)})."""
    fnames, wlslice, nbin, has_cal = _W['src']
    if _W['ds'] is None:
        _W['ds'] = open_l1c(fnames, wlslice)
    I, S, C = read_frames(_W['ds'], idx, nbin, has_cal)
    out = {}
    for name, use in uses.items():
        j = np.where(use)[0]
        if not len(j):
            continue
        f = importlib.import_module(modules[name])
        out[name] = (j, f.calc(_W['wl'], I[j], S[j], None if C is None else C[j], sza[j], _W['za'],
                               _W['setups'][name], _W['opts'][name]))
    return idx, out


def _block_star(args):
    return _block_task(*args)


def _make_pool(config: L3Config, wl, za, setups, opts, src):
    """Worker pool, started with 'spawn' and single-threaded BLAS (the fits are small; one process per core
    is faster than threads inside numpy, and many BLAS threads per worker would oversubscribe the CPU)."""
    keys = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')
    saved = {k: os.environ.get(k) for k in keys}
    os.environ.update({k: '1' for k in keys})
    try:
        return mp.get_context('spawn').Pool(config.workers, initializer=_worker_init,
                                            initargs=(wl, za, setups, opts, src))
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def l3_filename(config: L3Config, date: str, feature: str) -> Path:
    yymm = datetime.strptime(date, '%Y%m%d').strftime('%Y%m')
    return Path(config.destdir).joinpath(yymm, f'{config.dest_prefix}_{date}_{feature}.nc')


def l1c_to_l3_converter(features: list[str], date: str, config: L3Config,
                        root_glob: str = '') -> dict[str, ar.Dataset]:
    """Features of ONE L1C window on one day -> one L3 file per feature. Features whose file exists are
    skipped unless config.overwrite. Returns {feature: dataset}."""
    todo = []
    for n in features:
        fn = l3_filename(config, date, n)
        if fn.exists() and not config.overwrite:
            print(f'{fn} exists, skipping...')
        else:
            todo.append(n)
    if not todo:
        return {}

    day = prepare(todo, date, config, root_glob)
    if day is None:
        return {}
    win = day.window
    ds, wl, za, tstamp, sza, region = day.ds, day.wl, day.za, day.tstamp, day.sza, day.region
    feats, setups, opts, use, zabinsize = day.feats, day.setups, day.opts, day.use, day.zabinsize
    short = (ds.exposure.values < config.min_exposure) if 'exposure' in ds.data_vars else np.zeros(len(tstamp), bool)
    nt, nz, nw = len(tstamp), len(za), len(wl)
    need = np.where(np.any(list(use.values()), axis=0))[0]
    rule = ', '.join(f'{f.name}: SZA > {config.night_sza}°' if f.module.NIGHT_ONLY
                     else f'{f.name}: SZA ≥ {config.sza_cut}°' for f in feats)
    label = ','.join(f.name for f in feats)
    print(f'{date} {label} (L1C window {win}): {nt} frames, {len(need)} processed ({rule}), {nz} za bins of '
          f'{zabinsize}°, {nw} λ')

    # ---- run the feature scripts chunk by chunk (fits in parallel worker processes)
    results: dict[str, dict[str, np.ndarray]] = {}
    t0 = perf_counter()

    def store(name: str, frames: np.ndarray, r: dict[str, np.ndarray]) -> None:
        res = results.setdefault(name, {})
        for key, arr in r.items():
            if key not in res:
                fill = 0 if arr.dtype.kind == 'i' else np.nan
                res[key] = np.full((nt,) + arr.shape[1:], fill, dtype=arr.dtype)
            res[key][frames] = arr

    src = (list(day.fnames), day.wlslice, day.nbin, day.has_cal)
    pool = _make_pool(config, wl, za, setups, opts, src) if config.workers > 1 else None
    if pool is None:
        _worker_init(wl, za, setups, opts, src, ds=ds)
    bar = tqdm(total=len(need), unit='frame', desc=f'{date} {label}', disable=not config.progress,
               dynamic_ncols=True)
    step = config.block if pool else config.chunk
    tasks = [(idx, sza[idx], {f.name: use[f.name][idx] for f in feats}, {f.name: f.module.__name__ for f in feats})
             for idx in (need[s:s + step] for s in range(0, len(need), step))]
    ndone, last = 0, perf_counter()
    try:
        it = pool.imap_unordered(_block_star, tasks) if pool else map(_block_star, tasks)
        for idx, out in it:
            for name, (j, r) in out.items():
                store(name, idx[j], r)
            ndone += len(idx)
            bar.update(len(idx))
            if not config.progress and (perf_counter() - last > 10 or ndone == len(need)):
                last = perf_counter()
                print(f'  {ndone}/{len(need)} frames  [{last - t0:.0f} s]', flush=True)
    finally:
        bar.close()
        if pool is not None:
            pool.close()
            pool.join()
    print(f'  fits done in {perf_counter() - t0:.0f} s ({config.workers} worker{"s" if config.workers > 1 else ""})')

    # ---- assemble the output: one file per feature
    iunits = str(ds.intensity.attrs.get('units', ''))
    bunits = brightness_units(iunits)
    d2, d3 = ('tstamp', 'za'), ('tstamp', 'za', 'wavelength')
    common = {}
    common['sza'] = ('tstamp', sza.astype('float32'), dict(
        units='degrees', long_name='solar zenith angle',
        description='NOAA solar position formula at lat {} deg, lon {} deg, for each tstamp; no refraction'.format(*day.location[:2])))
    common['sza_region'] = ('tstamp', region.astype('int8'), dict(
        units='1', long_name='processing region', flag_values=[0, 1, 2],
        flag_meanings='day_not_processed twilight night',
        description=f'0: SZA < {config.sza_cut} deg, all values NaN; 1: twilight {config.sza_cut}-{config.night_sza} '
                    f'deg (template background fit); 2: night SZA > {config.night_sza} deg'))
    extra = dict(exposure=dict(long_name='exposure time', description='camera exposure time of the frame (from L1C)'),
                 ccdtemp=dict(long_name='CCD temperature', description='detector temperature of the frame (from L1C)'))
    for v in ('exposure', 'ccdtemp'):
        if v in ds.data_vars:
            common[v] = ('tstamp', ds[v].values.astype('float32'), {**dict(ds[v].attrs), **extra[v]})
    coords = {
        'tstamp': ('tstamp', tstamp, dict(
            units='s', long_name='Timestamp',
            description='Seconds since UNIX epoch 1970-01-01 00:00:00 UTC (frame time, as in L1C)')),
        'za': ('za', za, dict(
            units='degrees', long_name='Zenith Angle',
            description=f'Zenith angle along the slit (signed; 0 = zenith), centre of each {zabinsize} deg '
                        f'bin = mean of {day.nbin} L1C za rows')),
    }
    if config.save_spectra:
        coords['wavelength'] = ('wavelength', wl, dict(units='nm', long_name='wavelength in air'))
    base_attrs = {k: v for k, v in ds.attrs.items()
                  if k not in ('Description', 'note', 'Note', 'units', 'source_files', 'storage')}
    l1c_names = ', '.join(Path(f).name for f in day.fnames)

    outs = {}
    for f in feats:
        tag, m = f.name, f.module
        res = results.get(tag, {})
        st = setups[tag]
        ctx = m.attr_context(st, opts[tag]) if hasattr(m, 'attr_context') else {}
        fill = lambda v: v.format(**ctx) if isinstance(v, str) else v   # noqa: E731
        data_vars = {}
        attrs_feat = {}
        for key, a in m.OUTPUTS.items():
            if key not in res:
                continue
            at = {k_: fill(v_) for k_, v_ in a.items()}
            dtype = at.pop('dtype', 'float32')
            if at.get('units') == 'B':
                at['units'] = bunits
            name = tag if key == 'brightness' else f'{tag}_{key}'
            arr = res[key].astype(dtype)
            if key == 'quality':   # converter-level bit
                arr = arr | np.where(short & (region > 0), 32, 0).astype(arr.dtype)[:, None]
                at['flag_masks'] = list(at.get('flag_masks', [])) + [32]
                at['flag_meanings'] = (at.get('flag_meanings', '') + ' short_exposure').strip()
                at['description'] = at.get('description', '') + f'; 32: exposure < {config.min_exposure} s'
            data_vars[name] = (d2, arr, at)
        for key, a in getattr(m, 'SPECTRA', {}).items():
            if key in res:
                at = {k_: fill(v_) for k_, v_ in a.items()}
                at['units'] = iunits
                data_vars[f'{tag}_{key}'] = (d3, res[key].astype('float32'), at)
        for k_, v_ in st.attrs.items():
            attrs_feat[f'{tag}_{k_}'] = v_
        attrs_feat[f'{tag}_method'] = m.NAME
        attrs_feat[f'{tag}_options'] = str(opts[tag])
        attrs_feat[f'{tag}_aux_file'] = day.aux[tag].name
        attrs = dict(base_attrs)
        attrs.update(
            Description='HMSAO data', DataProcessingLevel='L3 - Feature Brightness (night + twilight)',
            FileCreationDate=datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
            Location='lat: {} deg, lon: {} deg, elev: {} m'.format(*day.location),
            date=date, feature=tag, feature_long_name=f.long_name, source_window=win,
            source_window_note=f'L1C window {win}' + (
                f'; features from the same window: {", ".join(g.name for g in FEATURES.values() if g.window == win)}'),
            l1c_files=l1c_names, zabinsize=zabinsize, sza_cut=config.sza_cut, night_sza=config.night_sza,
            brightness_units_note='1 R = 1e6/(4*pi) = 7.96e4 photons/s.cm2.sr',
            git_commit=git_rev(), **attrs_feat)
        out = ar.Dataset({**data_vars, **common}, coords=coords, attrs=attrs)
        outs[tag] = out
        if config.save:
            outfn = l3_filename(config, date, tag)
            outfn.parent.mkdir(parents=True, exist_ok=True)
            print(f'Saving {outfn.name}...', end=' ', flush=True)
            t1 = perf_counter()
            if outfn.exists():
                outfn.unlink()
            out.to_netcdf(outfn, compress={'compression': 'zstd', 'complevel': 3})
            print(f'Done. [{perf_counter() - t1:.1f} s]')
    return outs


def main(config: L3Config) -> None:
    config.destdir = Path(config.destdir).expanduser()
    config.destdir.mkdir(parents=True, exist_ok=True)
    config.rootdir = Path(config.rootdir).expanduser()
    if not config.rootdir.is_dir():
        raise ValueError(f'Root directory {config.rootdir} does not exist or is not a directory.')
    root_glob = ''
    l1c_files_all = sorted(config.rootdir.glob('*.nc'))
    if not l1c_files_all:
        root_glob = '**/'
        l1c_files_all = sorted(config.rootdir.glob(root_glob + '*.nc'))
        if not l1c_files_all:
            raise ValueError(f'No L1C files found in {config.rootdir} or its subdirectories.')

    have = {(get_date_from_fn(f), get_win_from_fn(f)) for f in l1c_files_all} - {('', '')}
    wins = {w for _, w in have}
    if not config.features or config.features == ['']:
        config.features = [n for n, f in FEATURES.items() if f.window in wins]
    else:
        unknown = [n for n in config.features if n not in FEATURES]
        if unknown:
            raise ValueError(f'unknown features {unknown}; known: {list(FEATURES)}')
        config.features = [n for n in config.features if FEATURES[n].window in wins]
    print(f'Processing features: {config.features}')

    dates = sorted({d for d, _ in have})
    config.dates = dates if not config.dates or config.dates == [''] else [d for d in config.dates if d in dates]
    print(f'Processing dates: {config.dates}')

    prefix = config.dest_prefix or 'hmsao'
    config.dest_prefix = prefix if 'l3' in prefix.lower() else prefix + '_l3'

    # features of one window are computed together (each frame read once)
    by_window: dict[str, list[str]] = {}
    for n in config.features:
        by_window.setdefault(FEATURES[n].window, []).append(n)
    for win, names in by_window.items():
        for date in config.dates:
            if (date, win) in have:
                l1c_to_l3_converter(names, date, config, root_glob=root_glob)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Convert L1C data to L3 data (feature brightness, night + twilight).')
    p.add_argument('rootdir', type=str, help='Root directory of L1C data')
    p.add_argument('destdir', type=str, nargs='?', default=str(Path.cwd()), help='Root directory for L3 data')
    p.add_argument('dest_prefix', type=str, nargs='?', default=None, help='Prefix of the saved L3 filename')
    p.add_argument('--overwrite', type=str2bool, nargs='?', const=True, default=False)

    def list_of_strings(arg: str) -> List[str]:
        return arg.split(',')
    p.add_argument('--features', type=list_of_strings, default=None,
                   help=f'comma separated, from {",".join(FEATURES)} (default: all with data)')
    p.add_argument('--dates', type=list_of_strings, default=None, help='YYYYMMDD, comma separated')
    p.add_argument('--location', type=float, nargs=3, required=True, help='lat (deg) lon (deg) elev (m)')
    p.add_argument('--template-dir', type=str, default=str(HERE / 'templates' / '1deg'))

    def aux_dates(arg: str) -> dict:
        out = {}
        for item in arg.split(','):
            feat, _, d = item.rpartition(':')
            out[feat or '*'] = d
        return out
    p.add_argument('--aux-date', type=aux_dates, default=None,
                   help='date of the aux files: "20260301" for every feature, or per feature '
                        '"6300:20260301,5577:20260301,7774:20251116,7826:20251116". Built first if missing.')
    p.add_argument('--rebuild-aux', action='store_true', help='rebuild the --aux-date files even if they exist')
    p.add_argument('--sza-cut', type=float, default=96.0, help='NaN below this SZA for every feature')
    p.add_argument('--night-sza', type=float, default=108.0, help='night-only features above this SZA')
    p.add_argument('--save-spectra', type=str2bool, nargs='?', const=True, default=False)
    p.add_argument('--chunk', type=int, default=40)
    p.add_argument('--workers', type=int, default=L3Config.workers, help='parallel processes for the fits')
    p.add_argument('--no-progress', action='store_true', help='plain log lines instead of a progress bar')
    p.add_argument('--min-exposure', type=float, default=1.0, help='s; shorter frames get quality bit 32')
    a = p.parse_args()
    main(L3Config(rootdir=a.rootdir, destdir=a.destdir, dest_prefix=a.dest_prefix, overwrite=a.overwrite,
                  features=a.features, dates=a.dates, obs_location=tuple(a.location), template_dir=a.template_dir,
                  aux_dates=a.aux_date, rebuild_aux=a.rebuild_aux,
                  sza_cut=a.sza_cut, night_sza=a.night_sza, save_spectra=a.save_spectra, chunk=a.chunk,
                  min_exposure=a.min_exposure, workers=a.workers, progress=not a.no_progress))
