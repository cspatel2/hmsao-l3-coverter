#!/usr/bin/env python
"""Example L3 fits of the O I lines (630.0, 557.7 and 777.4 nm) at high, medium and low SNR (paper figure).

Run (from l3_converter/):
  python plot_oi_fits.py                                   # -> plots/oi_fits.png, .pdf
  python plot_oi_fits.py --dates 20251116 --snr max,20,5 --za 0.5

Rows: 6300, 5577, 7774. Columns: SNR classes (default: the highest SNR, ~10, ~3). Each panel shows one spectrum
(one tstamp, one za bin) refitted from the L1C with the converter's own setup:

  data             za-binned L1C intensity with its 1-sigma noise
  total fit        background + line model
  background       6300/5577: scaled day template (a + b·Δλ)·T(λ − δ) + c, plus the line fit's constant;
                   7774: a·template + c + b·(λ − λ0) from the joint fit
  components       drawn on top of the background: core Gaussian A1·G(c, σ1) and second Gaussian
                   A2·G(c + d·σ1, k·σ1); for 7774 one pair per triplet line (weights 7:5:3, dotted lines at the
                   fitted line centres)
  residual         (data − total fit) / noise on the fitted pixels
  grey bands       pixels left out of the fit: telluric absorption (6300/5577), the ~778.1 nm line (7774)

Frames come from the L3 files: SNR = brightness / total_err, quality = 0, over all za bins (or only --za) and all
--dates. 'max' takes the highest SNR; a number takes the frame whose SNR is closest to it.
"""
from feature_fit_figure import run

if __name__ == '__main__':
    run(__doc__, ['6300', '5577', '7774'], 'oi_fits', panel_w=4.8, panel_h=3.0)
