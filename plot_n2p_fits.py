#!/usr/bin/env python
"""Example L3 fits of the N2+ Meinel (2,0) band (782-786 nm) at high, medium and low SNR (paper figure).

Run (from l3_converter/):
  python plot_n2p_fits.py                                  # -> plots/n2p_fits.png, .pdf
  python plot_n2p_fits.py --dates 20251116 --snr max,20,5 --line-min 0.01

One row, columns = SNR classes (default: the highest SNR, ~10, ~3). Each panel shows one spectrum (one tstamp,
one za bin) refitted from the L1C with the converter's own setup:

  data               za-binned L1C intensity with its 1-sigma noise
  total fit          B·P_T + background, at the most probable T (or the night T when the band is below 5 sigma)
  background         a·template + c + b·(λ − λm)
  rotational lines   individual lines B·S_i(T)·L(λ − c_i), drawn on top of the background (lines above --line-min
                     of the strongest)
  residual           (data − total fit) / noise on the fitted pixels
  grey bands         masked lines that are not N2+ (782.45-782.56, 783.23-783.27 nm)

Frames come from the L3 files: SNR = brightness / total_err, quality = 0, over all za bins (or only --za) and all
--dates. 'max' takes the highest SNR; a number takes the frame whose SNR is closest to it.
"""
from feature_fit_figure import run

if __name__ == '__main__':
    run(__doc__, ['7826'], 'n2p_fits', panel_w=5.2, panel_h=3.4)
