# N₂⁺ Meinel (2,0) band (feature 7826): open issues for later

Feature 7826 is read from the L1C 7774 window, fitted by `line_intensity_calc_n2p7826.py`, with the reference
from `make_aux_n2p7826.py` (`templates/1deg/hmsaov2_n2pref_<date>_7826.nc`). Status and results up to
2026-12-16 are in `L3_CONVERTER_PLAN.md` (log entries for N2+). The items below were deliberately put off.

## 1. MCMC for bright frames

- **Now:** every frame gets the exact marginal posterior on a 1 K grid (50-1200 K). B and the background terms
  are integrated out analytically, so this is what emcee would sample for this model, with no sampling noise.
  No emcee step is run.
- **What MCMC would add:** freeing the parameters that are now fixed from the reference and night mean, for frames
  above ~15 sigma:
  - the wavelength offset (delta) per frame, instead of one per day
  - the line width per frame
  - possibly a second temperature component (aurora may not be one Boltzmann temperature)

  The temperature errors would then include the line-shape and wavelength uncertainty; now they are statistical
  only.
- **Proposed order:**
  1. Cross-check: emcee (as in `molecular/mcmc_routine_pygopher_updated.py`) on a few bright 20251116 frames with
     the same model. It should match the grid posterior.
  2. Then add MCMC with delta and width free for frames above ~15 sigma, with a flag saying which method set T.

## 2. Bias near 10 sigma

- **Synthetic tests (za +0.5):** around 10 sigma the flat-prior temperature posterior is skewed high. The true
  value is recovered from about 30 sigma on.

  | True T | Fitted T at ~10 sigma | Bias in total brightness B |
  |---|---|---|
  | 200 K | 217 K | +0.8 sigma |
  | 400 K | 548 K | +2.2 sigma |

  B is biased because the part of the band outside the window depends on T.
- **Fixed-T frames:** below 5 sigma, frames whose true T is far from the night T are also biased (an 800 K band
  fitted at the night T reads ~1.4 sigma low). Nothing flags this.
- **Options:**
  - (A) Fit T only above ~15 sigma and fix it below. Recommended.
  - (B) Keep 5 sigma and point users to `7826_window_brightness` (band on the fitted pixels, nearly T-independent)
    for faint frames.

## 3. L1C noise looks ~1.5x too large on the 7774 window

- **Evidence:** median chi2_red is ~0.4 for both 7774 and 7826 on 20251116 and 20260301. The quoted errors are
  probably conservative.
- **Options:** leave the errors and add a note to the attributes (recommended), or rescale them. Any real fix
  belongs in L1A/L1B noise, not L3.

## 6. Band model mismatches at high SNR

- **Where:** the brightest frame (20251116 22:57:40, za +0.5, SNR 53) shows 2-3 sigma residuals at the same places
  as the first single-frame check:
  - 784.9 nm: model too strong
  - 785.2 nm: data above the model
  - 785.7-786.2 nm: data above the model
- **When it matters:** only above SNR ~20, where the model, not the noise, limits the temperature.
- **Possible causes:** PGOPHER line positions or strengths (rotational constants), or a blend with something that
  is not N₂⁺ near 786 nm (OH?).
- **Options:** adjust the PGOPHER constants or line list; mask the worst pixels; or document and leave it.

## Related, decided elsewhere

- **Quality bit 16** now scales with SNR: chi2_red > 5 + (0.02·SNR)² (all features).
- **Wavelength scale of 7774 vs 7826:** each feature keeps its own per-za mapping from its own reference (see the
  discussion in the log).
