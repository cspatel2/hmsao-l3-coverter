"""Fraction of the N₂⁺ Meinel (2,0) band inside the HMSAO 7774 fit range, per rotational temperature and za.

Uses the same band model as line_intensity_calc_n2p7826.py (n2p_band.py and the n2pref reference file): PGOPHER
line strengths normalised to 1 over the whole band, line centres on the instrument wavelength scale of each za bin.
Two fractions are given:

  fraction_lines   sum of the strengths of the lines whose centre falls in the fit range
  fraction_pixels  integral of the band profile over the fit-range pixels that are used in the fit (masks
                   excluded, instrument line shape included): window_brightness / brightness in the L3 file

Usage:
  python band_fraction_n2p7826.py templates/1deg/hmsaov2_n2pref_20251116_7774.nc [--temps 100 200 300 500 1000]
                                  [--out band_fraction.nc]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import annoray as ar
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import n2p_band as nb  # noqa: E402
from line_intensity_calc_n2p7826 import _shapes  # noqa: E402


def band_fraction_table(ref: ar.Dataset, temps: np.ndarray, dwl: float = 0.0064) -> dict[str, np.ndarray]:
    """(nT, nz) fractions for the reference's za bins. dwl: pixel step (nm) for the pixel fraction."""
    A = ref.attrs
    fr = tuple(float(x) for x in A['fit_range'])
    mk = np.atleast_1d(A['masks']).astype(float)
    wl = ref.wavelength.values
    wl = wl[(wl >= fr[0]) & (wl <= fr[1])]
    use = np.ones(len(wl), bool)
    for i in range(0, len(mk), 2):
        use &= ~((wl >= mk[i]) & (wl <= mk[i + 1]))
    dwl = float(np.mean(np.diff(wl)))
    lam, S, tg = ref.line_wavelength.values, ref.line_strength.values, ref.temperature.values
    St = np.array([nb.strengths_at(S, tg, t) for t in temps])
    shapes = _shapes(ref, np.arange(ref.sizes['za']))
    fl = np.array([nb.band_fraction(lam, St, *fr, sh) for sh in shapes]).T
    fp = np.array([nb.band_profiles(wl, lam, St, sh)[:, use].sum(1) * dwl for sh in shapes]).T
    return dict(fraction_lines=fl, fraction_pixels=fp, fit_range=np.asarray(fr), masks=mk)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('ref', help='n2pref reference file (make_aux_n2p7826.py)')
    p.add_argument('--temps', type=float, nargs='+', default=[100, 150, 200, 250, 300, 400, 500, 700, 1000])
    p.add_argument('--out', default=None, help='also save the table as netCDF')
    a = p.parse_args(argv)
    ref = ar.open_dataset(a.ref)
    temps = np.asarray(a.temps, float)
    tab = band_fraction_table(ref, temps)
    za = ref.za.values
    fr = tab['fit_range']
    print(f'N2+ (2,0) band fraction in {fr[0]:.2f}-{fr[1]:.2f} nm ({Path(a.ref).name})')
    print(f'{"T (K)":>7} {"lines, za 0":>12} {"lines min-max over za":>23} {"pixels, za 0":>13} '
          f'{"pixels min-max":>16}')
    k0 = int(np.argmin(np.abs(za)))
    for i, t in enumerate(temps):
        fl, fp = tab['fraction_lines'][i], tab['fraction_pixels'][i]
        print(f'{t:7.0f} {fl[k0]:12.3f} {fl.min():11.3f}-{fl.max():.3f} {fp[k0]:13.3f} {fp.min():8.3f}-{fp.max():.3f}')
    if a.out:
        ds = ar.Dataset(
            data_vars=dict(
                fraction_lines=(('temperature', 'za'), tab['fraction_lines'].astype('float32'), dict(
                    units='1', long_name='band fraction (line centres in the fit range)',
                    description='sum of the normalised PGOPHER line strengths with instrument-scale centres in the '
                                'fit range')),
                fraction_pixels=(('temperature', 'za'), tab['fraction_pixels'].astype('float32'), dict(
                    units='1', long_name='band fraction on the fitted pixels',
                    description='integral of the band profile (line shape included) over the fit-range pixels used '
                                'in the fit (masks excluded) = window_brightness / brightness'))),
            coords=dict(temperature=('temperature', temps.astype('float32'), dict(units='K', long_name='rotational temperature')),
                        za=('za', za.astype('float32'), dict(units='degrees', long_name='zenith angle bin centre'))),
            attrs=dict(reference=Path(a.ref).name, fit_range=fr, masks=tab['masks']))
        ds.to_netcdf(a.out)
        print(f'saved {a.out}')


if __name__ == '__main__':
    main()
