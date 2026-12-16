# HMSAO-V2 L3 converter: plan and build log

Working document for building the L3 converter. Update the checklist and the log (§9) as we go.
Background on the twilight method is in `TWILIGHT_EXTRACTION_NOTES.md`.

Started 2026-12-15.

## 1. Goal

One L3 converter that takes L1C data and produces line/band brightness for each spectral feature, for each (tstamp, za bin):

- **6300 and 5577:** night and twilight. The twilight background is removed with the day template.
- **7774 (O I 777.4 triplet) and 7826 (N₂⁺ Meinel band):** night only. Both are in the same L1C window (774.4–786.8 nm).

The same functions are used by the converter and by stand-alone plotting for the thesis. Every step can be run on one frame and plotted.

## 2. Decisions so far

| Topic | Decision |
|---|---|
| SZA < 96° | NaN for every feature (twilight extraction isn't reliable there; see notes §5) |
| 6300 / 5577, 96° ≤ SZA ≤ 108° | twilight extraction: template background fit, then line fit |
| 6300 / 5577, SZA > 108° | night: the same fit (template scale goes to about 0, so effectively a flat background) |
| 7774 / 7826 | NaN for SZA ≤ 108°; fitted only at night (SZA > 108°) |
| Background template | one template from a chosen day (`make_aux_oi_single.py`, currently 20260301), applied to all data. Not Kurucz⊗LSF: it fits worse (notes §4) |
| Telluric masks | keep (6300 is 7–11% too bright at the limit without them) |
| Line shape (night profile) | keep; only used to clean the template |
| Fit pieces kept | template scale a, tilt b, offset c, shift δ. One δ search only (second weighting pass removed 2026-12-15: identical results, background fit 2× faster) |
| Quality bits | 1 bg χ² > 2; 2 failed; 4 unconstrained dayglow dominates **and** template scale ≥ 3σ; 8 line fit at a bound; 16 line χ² > 5; 32 exposure < 1 s (set by the converter) |
| Data library | annoray + numpy, no xarray |
| za bins | 1°, set by the template |
| Lines missing on some nights | always report brightness ± error (negative values allowed); add a `detected` flag; never set non-detections to NaN |
| Code structure | one common converter, which calls one `line_intensity_calc_*` script per feature type |
| Line model (6300 / 5577) | **tied two-Gaussian**: core G(c, σ1) + second G(c + d·σ1, k·σ1). d and k are fixed per za bin from the template day's night line; c, σ1 and both areas are free. The same shape rule applies to every day, so numbers are comparable even when aurora broadens the line. Brightness = A1 + A2 |
| Line masks | 6300: 629.93–630.19 nm; 5577: 557.62–557.93 nm (both widened for broad auroral lines) |

## 3. Code structure

```
l3_converter/
  twilight.py                         shared library: L1C loading, SZA, za binning, line profile,
                                      telluric detection, template cleaning, background fit,
                                      detection test, shared line shapes
  make_aux_oi_single.py               aux for line_intensity_calc_oi_single: day template for 6300 / 5577
  make_aux_oi7774.py                  aux for line_intensity_calc_oi7774: triplet reference (shape, spacing, bg)
                                      naming rule: make_aux_<feature>.py ↔ line_intensity_calc_<feature>.py
  hmsao_l3_converter.py               the converter (new)
  line_intensity_calc_oi_single.py    6300 and 5577 (new)
  line_intensity_calc_oi7774.py       777.4 triplet (new)
  line_intensity_calc_n2p7826.py      782.6 N₂⁺ Meinel band (new)
  l3_plots.py                         one plot function per step; takes step results, not files (new)
  thesis_figures.py                   runs the steps on chosen frames and saves figures (new)
```

To be removed once their replacements work: `extract_twilight.py`, `plot_l3tw.py`, `plot_l3tw_maps.py`.

### 3.1 Converter (`hmsao_l3_converter.py`): everything about data and files

- CLI and `L3Config` dataclass, with the same arguments as `l2_converter/hmsao_l2_converter.py`: `rootdir destdir dest_prefix --overwrite --windows --dates --location`.
- New arguments: `--template-dir`, `--night-bg-dir`, `--sza-cut 96`, `--night-sza 108`, `--save-spectra` (off by default; spectra are about 220 MB per day per window).
- File discovery by window and date; opens L1C with annoray.
- SZA: uses `twilight.solar_zenith_angle` (NOAA, numpy). Check it against `l2_converter/sza.py` once.
- za binning (bin size from the template).
- Applies the SZA rules in §2 (sets NaN and passes only the needed frames to the feature script).
- Dispatch table, window → feature scripts:
  - `'6300': [oi_single]`
  - `'5577': [oi_single]`
  - `'7774': [oi7774, n2p7826]`
- Merges results; adds `sza`, `exposure`, `ccdtemp`, `cal_err` propagation (as in L2) and attributes (template file, git commit, settings).
- Writes `<prefix>_l3_<date>_<win>.nc` in a `YYYYMM/` folder.

### 3.2 Feature scripts: calculation only, no file I/O

Shared interface (as built in step 1). Each feature module defines:

```python
NAME, WINDOWS, NIGHT_ONLY, AUX            # AUX = 'template' (6300/5577); the converter finds and loads it
NEEDS_NIGHT_MEAN                          # optional: converter passes this day's mean night spectrum to setup
tags(win) -> list[str]                    # output prefixes, e.g. ['6300'], later ['7774', '7826']
Options                                   # dataclass of fit settings
wavelength_range(aux) -> (lo, hi)         # what the converter cuts from L1C
setup(aux, wl, za, win, night=None) -> Setup               # aux on the data grid, per za bin
process_frame(y, s, c, setup, k, opts) -> FrameResult      # ONE spectrum: all steps (used by plots)
calc(wl, I, S, C, sza, za, setup, opts) -> dict[key, (nt, nz) array]   # loops process_frame
OUTPUTS, SPECTRA                          # key -> attrs; units 'B' (brightness) / 'I' (intensity) filled in
```

- `I, S, C`: za-binned intensity, noise, cal_err, shape (nt, nz, nw), only the frames the SZA rules select.
- **Output variable names** (L2 convention, prefix = tag): `{tag}` (brightness), `{tag}_err` (random), `{tag}_bg_err`, `{tag}_sys_err`, `{tag}_cal_err`, `{tag}_snr`, `{tag}_det_sigma`, `{tag}_detected`, `{tag}_chi2`, `{tag}_quality`, plus feature extras. Common: `sza`, `sza_region` (0 NaN, 1 twilight, 2 night), `exposure`, `ccdtemp`.
- Shared fitting helpers live in `twilight.py`: `fit_background` (now also returns its Jacobian and covariance, so correlated background errors propagate exactly), `fit_gaussians` (K Gaussians, fixed relative centres, shared shift and σ, linear areas, fixed-shape fallback), `detection_sigma`, `bin_mean`.

## 4. Feature scripts

### 4.1 `line_intensity_calc_oi_single.py`: 6300 and 5577

Steps for each frame and za bin:
1. **Background:** `fit_background` with the day template, outside the line and telluric masks → emission spectrum + background errors.
2. **Line fit on the emission spectrum.** *Now the tied two-Gaussian (see §2 and the 2026-12-15 log entry "Line model").* The Gaussian below is still saved as `{tag}_gauss` for comparison. Original design:
   - **Gaussian** (area, shift, σ) + constant over the line mask ± 0.10 nm, telluric pixels left out. Areas are solved linearly, so there are no amplitude starting guesses.
   - Start/fixed values per za bin (centre0, σ0) come from a Gaussian fit to the **same day's** mean night spectrum. The template day's line was 15–20% wider and up to 13 pm off.
   - **Fixed-shape fallback:** if the free fit is at a bound or below 3σ, the area comes from a linear fit with centre0 and σ0 fixed (`{tag}_fixed_shape` = 1).
   - **Window sum** (no model) is also saved, with the same error terms.
   - Voigt / instrument-profile fit: not added (yet).
3. **Detection test:** Δχ² (free Gaussian vs constant only) → two-sided Gaussian-equivalent σ with dof = 3 (`det_sigma`); `detected` = det_sigma ≥ 3.
4. **Errors** (each propagated through the fit's linear response, `gain`):
   - random: L1C noise (+ template noise)
   - background model: full fit covariance, correlations included
   - template dayglow systematic: `a·e_day_sys·L`
   - calibration: `cal_err = |I|·k_err/k`; the template shares the calibration, so δemission = (k_err/k)·emission
   - `snr` = brightness / √((err² + bg_err²)·max(bg_chi2, 1) + sys_err²). Calibration is left out because it's a common scale.
5. **Quality bits:** 1 bg χ² > 2; 2 fit failed; 4 unconstrained template dayglow is > 50% of the total error (5577); 8 free Gaussian at a bound.

Validation:
- At night, compare the Gaussian, window-sum and L2 brightness for the same frames. The night line is the instrument profile (small shoulder, e.g. at 557.68), so check the Gaussian bias.
- Check that results are continuous across 108°.
- Check against the current `extract_twilight` output for 20251116.

### 4.2 `line_intensity_calc_oi7774.py`: O I 777.4 triplet (night only)

- **Background:** the window has OH lines. First try: scale the quiet-night background (`fit_background`, same as twilight). Fallback: mask the OH lines and fit a smooth background.
- **Line model:** 3 Gaussians, constrained:
  - centres at 777.194, 777.417 and 777.539 nm, with one shared shift
  - one shared width
  - free amplitudes, with an option to fix them to 7:5:3

  That's about 5 parameters, not 9.
- **Outputs:** total triplet brightness, the three components, width, shift, and detection.
- **Line present only on some nights:** always report the value ± error, plus `detected`.

### 4.3 `line_intensity_calc_n2p7826.py`: N₂⁺ Meinel band (night only)

- `l2_converter/fitting_molecular.py` only sums the intensity over a wavelength range: no background subtraction, and it uses xarray. So this script is a modified version of it.
  - **Band integral** over the band window, minus the background.
  - **Background:** quiet-night background scaled outside the band, or OH lines masked plus a smooth background.
- **Outputs:** band brightness ± error, plus `detected`.
- A band-shape fit (which needs a rotational-temperature model) is deferred.

## 5. Inputs built once

| File | Built by | Used for |
|---|---|---|
| `templates/1deg/hmsaov2_template_<day>_{6300,5577}.nc` | `make_aux_oi_single.py` (exists) | twilight background, line mask, telluric masks, dayglow systematic |
| quiet-night background for the 7774 window | `make_night_background.py` (new) | background for 777.4 and 782.6 |

## 6. Thesis plots (one function per step in `l3_plots.py`)

| Step | Figure |
|---|---|
| Frame sorting | SZA vs time for one day, with the regions shaded (NaN < 96°, twilight 96–108°, night > 108°) |
| Line profile | night line shape per za bin; how its width changes along the slit |
| Telluric detection | growth signal, threshold, masks |
| Template cleaning | day spectrum, Kurucz⊗L fit, removed dayglow, final template |
| Background fit | data, fitted background, masks, emission, at a few SZAs (e.g. 96, 98, 100, 110°) |
| Line fit | emission + model + residual (Gaussian, window sum, Voigt) |
| 7774 triplet | data, background, 3-component fit, residual; one night with the line and one without |
| 7826 band | data, background, band window, residual |
| Detection | detection significance over a night; brightness of an absent line scattering around 0 |
| Results | brightness vs time/SZA with errors; za × SZA maps; error budget; night comparison with L2 |

Output as PDF (vector) and PNG, in one consistent style.

## 7. Order of work

- [x] 1. Converter skeleton (CLI, config, loading, SZA rules, dispatch, writer) together with `line_intensity_calc_oi_single.py`
- [ ] 2. Validate oi_single: Gaussian vs window sum vs L2 at night; continuity at 108°; compare with `extract_twilight` on 20251116 *(partly done: window sum = extract_twilight exactly; Gaussian vs window sum done; L2 comparison needs an L2 file for 20251116)*
- [ ] 3. Plot functions for steps 0–5 (6300/5577) and the first thesis figures
- [ ] 4. `make_night_background.py`, then `line_intensity_calc_oi7774.py` (needs a night with 777.4 and one without)
- [ ] 5. `line_intensity_calc_n2p7826.py`
- [ ] 6. Run on 20251116 and 20260301 (and more days); check the output files *(both days done 2026-12-15; more days still to do)*
- [ ] 7. Remove `extract_twilight.py`, `plot_l3tw.py`, `plot_l3tw_maps.py`; update both .md files
- [x] 8. Remove the second weighting pass from the extraction fit (done 2026-12-15)

## 8. Open questions

- Which nights have 777.4 and/or 782.6 visible? (Otherwise find them from the data.)
- Which SZA cut should 7774/7826 use: only `> 108°`, or also a darker cut on some dates?
- The dayglow systematic for 5577 is unconstrained (notes §6 item 1). Should 5577 between 96° and ~97° still be marked in `quality`?
- Should 6300/5577 night values from L3 replace the L2 night values, or sit alongside them?
- *Resolved 2026-12-15: main model = tied two-Gaussian; both masks widened.* The three items below are kept for history.
- **5577 at high za** (+7 to +10°) has a blue shoulder / double hump that the tied model doesn't fully capture (χ² 1.06 vs 0.43 for a free two-Gaussian). The brightness still agrees with the window sum (1.008), so it's a shape issue rather than a flux issue so far. Watch it.
- **Very bright aurora** (22:10 UTC on 20251116): every model has χ² ≫ 1 (tied 13, free 9.5, Gaussian 22). The line looks flat-topped or blended. *Now flagged with bit 16 (line χ² > 5).*
- **Main brightness model.** The keograms show a ±10% za-dependent Gaussian bias (see log). Options:
  - **(a)** the window sum as the main value
  - **(b)** an instrument-profile fit: the same-day night line shape for each za bin, fitting only the amplitude and a small shift. It matches the true shape at every za, so it shouldn't carry the Gaussian bias.
  - **(c)** keep the Gaussian and document the bias
- **Widen the 5577 line mask** (e.g. to 557.62–557.88)? That needs the template rebuilt with the new mask.
- **Gaussian or window sum as the main brightness?** The Gaussian reads 3% below the window sum for 6300 (1–2% for 5577), because the line isn't exactly Gaussian (night-mean fit χ² 30–900). The L2 comparison should decide.
- 5577 at night: 15% of values have bg χ² > 2, and 8% get bit 4 (the large, unconstrained 5577 e_day_sys times a small nonzero a). Check whether bit 4 should require a minimum `a`, and what drives the night χ². *Done: bit 4 now needs |a| ≥ 3σ_a (75–82% of the old bit-4 flags had a consistent with 0).*

## 9. Log

- **2026-12-15** — Variable attributes completed. Every coordinate and variable has `units` ('1' if dimensionless), a short `long_name` and a `description` with the equation. Thresholds and masks are filled in from the run's Options and setup (`attr_context()` in the feature script), so the text always matches the values used. `quality`, `fixed_shape` and `sza_region` have CF `flag_masks` / `flag_values` + `flag_meanings`; the converter appends bit 32 (short_exposure). `sza` is in degrees with the site and formula; `exposure` / `ccdtemp` keep their L1C units and get long_name and description. All four files rerun.

- **2026-12-15** — L3 file contents trimmed (agreed with Charmi).
  - **Per (tstamp, za), per tag (15):** brightness, total_err, err, bg_err, sys_err, cal_err, det_sigma, fixed_shape, chi2, centre, width, window_sum, window_sum_err, bg_chi2, bg_scale, quality. Per tstamp: sza, sza_region, exposure, ccdtemp.
  - **New:** `total_err` = √((err² + bg_err²)·max(bg_χ², 1) + sys_err²), the error to use for single values; calibration is left out, with a note saying so. `window_sum_err` is now the same combined error. The template-day σ1 per za is in the attribute `<tag>_template_sigma1_nm`.
  - **Dropped:** snr, detected (= det_sigma ≥ 3), all single-Gaussian outputs (that fit is no longer run, which saves ~20% of fit time; `fit_gauss` stays for plots), window_sum_bg_err / _sys_err, centre_err, width_err, frac2, width_scale, bg_shift.
  - **Storage:** float32 (tstamp and za stay float64), int8 flags, int16 quality. Units stay photons/s.cm2.sr. All frames kept (NaN below SZA 96°). Files 0.8–1.1 MB (were 2.3–3.1 MB).
  - **Attributes:** tstamp and za now have units / long_name / description, matching L1A. `git_commit` gets `-dirty` when L3 .py files are modified or untracked.
  - **Rerun:** 20251116 and 20260301, 6300 + 5577; 19–24 s of fitting per file, ~2 min for all four. Results unchanged (same flag fractions and fit ÷ window-sum ratios).

- **2026-12-15** — Converter runs fits in parallel; tqdm progress bar.
  - **Bottleneck:** the per-spectrum fits, about 15 ms each: tied two-Gaussian ~8 ms (three starting widths), single-Gaussian diagnostic ~4 ms, background ~2.3 ms. Reading and binning L1C is ~6 ms per *frame* (29 spectra), so negligible.
  - **Parallel fits:** `--workers` (default min(cores − 2, 16)). Frames go to a `spawn` pool in blocks of 2, with BLAS limited to one thread per worker; the next chunk is read while the previous one is fitted. Output is bit-for-bit identical to the single-process run.
  - **Timing (20251116 6300, 483 frames):** 204 s → 28 s of fitting, 37 s in total. 8 workers 33 s, 16 workers 28 s, 22 workers 31 s.
  - **Not done (would change results):** fewer starting widths in the tied fit. The 2nd or 3rd start gives the lowest χ² in about two-thirds of spectra.
  - **Possible later:** make the single-Gaussian diagnostic optional (~28% of fit time).

- **2026-12-15** — oi_single finalised; 20251116 and 20260301 run.
  - **Second weighting pass removed:** one δ search, then a linear refit with the template noise in the weights. Identical results (brightness change < 1e-6 σ), and the background fit runs in 2.3 ms instead of 4.4 ms. Run time is now 3.4–3.7 min per window per day (was ~4.2).
  - **Quality bits:** bit 4 needs |a| ≥ 3σ_a; new bit 16 (line χ² > 5) and bit 32 (exposure < 1 s, set by the converter).
  - **Keogram fix:** frames are cells with edges halfway to their neighbours, and a gap is > 3× the *local* spacing. 20260301's cadence goes from 15 s to 120 s, so the old rule (3× the day's median) had drawn every night frame as an empty single-column piece.
  - **Results** (tied ÷ window sum, low / mid / high za, night):

    | | 6300 | 5577 |
    |---|---|---|
    | 20251116 | 0.965 / 0.949 / 0.993 | 0.975 / 0.968 / 1.004 |
    | 20260301 | 0.992 / 0.994 / 1.028 | 0.999 / 0.982 / 1.020 |

    The width scale is about 1.00 on 20260301 (the template day, as it should be) and 0.80–0.87 on 20251116.
  - **108° crossing:** tied ÷ window sum is the same before and after on both days (within 0.01). Brightness steps at the crossing are 0.3–2.7× the typical frame-to-frame change, i.e. normal variability. The 5577 20251116 evening crossing shows 1.034 → 0.984, which is 5577 high-za twilight noise.
  - **20260301 5577 aurora (00:00–03:00 UTC, up to ~12 kR):** line χ² 5–10, so bit 16 is 8.4% of the day. Tied ÷ window sum stays at 0.97–1.0 there, so the flux holds. At SNR ~100 a 2% shape residual already gives χ² ~5. The threshold may need to scale with SNR (open question).
  - **20260301 6300:** za −11.5° has bg χ² > 2 all day (bit 1; the known bad za bin).

- **2026-12-15** — Line model: tied two-Gaussian; masks widened.
  - **Masks:** 6300 → 629.93–630.19, 5577 → 557.62–557.93. Both templates rebuilt (old ones backed up in scratch). `make_aux_oi_single.py` now also stores a per-za two-Gaussian fit of the night line (`line2g_*`).
  - **Why tied:** on synthetic lines a free four-parameter two-Gaussian is biased (+2.5% at SNR 24, +8% at SNR 12). The tied version is within 1–2% from SNR 6 to 120, including a line 30% broader with a stronger tail. A fixed template shape on a broadened line is −24%.
  - **Model comparison** (`compare_line_models.py`, `plots/l3_model_comparison_20251116_*`): Gaussian, Voigt and skewed Gaussian all leave a structured residual in the red tail. Both two-Gaussian versions fit it.
  - **Rerun 20251116** (~4.2 min per window). For SZA ≥ 96°:

    | | 6300 | 5577 |
    |---|---|---|
    | tied ÷ window sum, za low / mid / high | 0.965 / 0.950 / 0.994 | 0.976 / 0.969 / 1.008 |
    | Gaussian ÷ window sum, same | 0.862 / 0.912 / 0.987 | 0.871 / 0.948 / 1.005 |
    | median line χ² | 0.5–0.6 | 0.8–1.0 |
    | fixed-shape fallback | 0.2–0.4% | 0.2–0.8% |
    | q = 0 | 99% | 95% (bit 4: 5%) |
    | median SNR | 22.5 | 44.7 |

  - The za-dependent bias goes from ~13% (Gaussian) to ~4%. The fitted σ1 is 0.80–0.87 × the template day's σ1 (20251116's line is narrower than 20260301's), which the free σ1 absorbs.
  - The 5577 background χ² flags (bit 1) fell from 11% to 0.3% with the wider mask.

- **2026-12-15** — First plots.
  - **New files:** `l3_plots.py` (keogram, `fig_keograms`, `fig_frame_fits`) and `quicklook_l3.py <date> <win>`. The quick-look recomputes example frames with the converter's own `prepare()` (the converter's loading code now lives in `prepare()` / `DayInputs`, so plots and converter set up a day identically).
  - **Output:** `plots/l3_keogram_<date>_<win>` and `plots/l3_fits_<date>_<win>_za<za>`, PNG + PDF.
  - **Findings, 20251116:**
    - **The Gaussian brightness has a za-dependent bias.** Gaussian ÷ window sum goes from ~0.90 at low za to ~1.10 at high za, in every frame and in both lines. The Gaussian χ² is highest at low za, where the line is narrowest. The instrument line shape isn't Gaussian, and its shape changes along the slit.
    - **The 5577 line mask is too narrow for bright 5577.** The line has a red wing to ~557.86 nm, past the mask edge at 557.83, plus the blue shoulder at 557.68. When 5577 is bright (00:30–02:45, 18:00–19:30, after 22:10 UTC) the wing leaks into the background fit, and the background χ² and flags (11% bit 1) rise.
    - **Bright event around 22:05–22:15 UTC in both lines** (likely aurora): χ² spikes and it gets flagged.
    - **6300 za −11.5° bin has a persistently high background χ²** (already listed in notes §6 item 3).
    - **One frame near 00:40 UTC is blank** in the SNR keogram (6300 and 5577). *Checked: a 0.1 s exposure (others 16–120 s), SNR 0.4. Kept with its error; quality bit 32.*
- **2026-12-15** — Step 1 done.
  - **New files:** `hmsao_l3_converter.py` and `line_intensity_calc_oi_single.py`. `twilight.py` gained `fit_gaussians`, `detection_sigma` and `bin_mean`; `BgFit` gained `jac`, `cov` and `propagated_err`.
  - **Synthetic Gaussian tests** (1000 trials per level): unbiased from 0 to 20σ lines. Without the fixed-shape fallback, a missing line's error was underestimated (0.018 vs 0.032 scatter). With it, 0.019 vs 0.019.
  - **Run:** 20251116, 6300 + 5577, about 2.2 min per window; output files ~2 MB at `~/local_data/hmsao-v2/l3/202511/`.
  - **Checks:**
    - NaN for all SZA < 96°; 100% filled at SZA ≥ 96°.
    - The window sum matches `extract_twilight` line_sum to 1e-15.
    - Same-day σ0 matches single-frame widths within 1% (6300 1.011, 5577 0.986), centre within 1 pm.
  - **Results by SZA:**

    | | 6300 | 5577 |
    |---|---|---|
    | Gaussian ÷ window sum | 0.97–0.98 | 0.98–1.00 |
    | median SNR | 17–35 | 18–53 |
    | detected | 100% | 100% |
    | q = 0, twilight / night | 98–100% | 73–90% (bit 4) / 77% at night |
    | cal_err ÷ brightness | 2.1% | 2.1% |

- **2026-12-15** — Plan written. Earlier work (template method, telluric masks, line-shape and Kurucz⊗LSF tests, removed unused functions and test scripts) is in `TWILIGHT_EXTRACTION_NOTES.md`.

### 2026-12-15: O I 777.4 nm triplet (line_intensity_calc_oi7774.py, make_aux_oi7774.py)
- Model: tied two-Gaussian shape repeated at the NIST air wavelengths 777.194/777.417/777.539 nm with fixed
  7:5:3 areas (g_k, equal A). The NIST Rel.Int. 870:810:750 was tried and doubles chi2. Joint fit with a
  background template (the reference faint-night mean with its triplet removed) + const + slope; 778.0-778.2 nm
  is left out of the fit. Night only (SZA > 108°).
- Spacing scale (7774 ONLY; agreed with the user: the calibration is worse near the detector edge): the line
  separations are multiplied by s ≈ 0.96 per za (reference, quadratic in za) × a day factor (0.99 on both days).
  6300/5577 calibration is unchanged.
- Reference: make_aux_oi7774.py → templates/1deg/hmsaov2_reference_20251116_7774.nc (bright 20251116 frames;
  d, k, σ1, frac2, centre smoothed in za). Per day: one wavelength offset (median over za) and one spacing factor,
  both from the night mean.
- No truly quiet night exists in the data (20251116 quiet stack ≈ 110 R, 20260301 ≈ 40 R).
- Synthetic test: null reads 0 ± σ, 0.2% false detections, pull RMS ≈ 1; bias ≤ 2.5% (−2 to −5% for a 30% broader line).
- Results (za 0.5): 20251116 median 193 R, 1σ 45 R, 63% detected; 20260301 median 94 R, 1σ 47 R, 37% detected.
  chi2 ≈ 0.4 (L1C noise seems overestimated by ~1.6×). Fit/window sum = 1.01 on bright frames.
- quicklook_l3.py: night-only features choose example frames by SNR (--snr max,10,5,3,1,0) → l3_plots.fig_multiplet_fits.
- The 6300/5577 night mean now excludes exposures < min_exposure. Rerun: 20260301 identical, 20251116 day shift
  −0.15 pm, median brightness change 1e-7.

### 2026-12-16: builder scripts renamed
- make_template.py → make_aux_oi_single.py, make_reference_7774.py → make_aux_oi7774.py (one aux builder per
  feature script, same suffix). Not merged: they share no steps (day frames + solar reference + telluric
  detection vs bright/faint night frames + triplet spacing). Both take --date --win --l1cdir --outdir
  (default templates/1deg) --zabinsize --overwrite. Output file names are unchanged (template / reference).
- Stale untested 7774 entry removed from make_aux_oi_single.WINDOWS.
- Converter builds aux files itself: `--aux-date 6300:20260301,5577:20260301,7774:20251116` (or one date for
  every window). Each feature script names its builder (AUX_BUILDER); each builder has `build(date, win, ...)`
  and `aux_filename(date, win)`. A missing aux file is built into --template-dir before the run;
  `--rebuild-aux` rebuilds once per run. Without --aux-date: the old rule (exactly one file per window).
  Several template/reference dates can now sit in templates/1deg side by side.

### 2026-12-16: N2+ Meinel (2,0) reference (make_aux_n2p7826.py, n2p_band.py)
- n2p_band.py: shared band model (PGOPHER line list on 50-1200 K, vacuum->air, strengths sum 1 over the whole band, so
  B = TOTAL band brightness; line shape = 7774 two-Gaussian shape x width; c_i = 784 + scale(λ_i - 784) + delta);
  profile fit: B and background solved linearly for every T, T = chi2 minimum. Decided: profile fit on every frame,
  MCMC only on detected frames; L3 keeps T, column density, total band brightness; band fraction via a separate script.
- make_aux_n2p7826.py --date 20251116 -> hmsaov2_n2pref_20251116_7774.nc (45 s): frames ranked automatically, background
  template = faint mean minus its band (two passes), delta/scale/width per za smoothed with quadratics.
- Result 20251116: the 7774 line shape does NOT carry over as is: width factor 1.03 (za -14.5) -> 0.46 (+13.5);
  core sigma at 784 nm 55 -> 24 pm vs 49-54 pm (flat) at 777.4 and 18 -> 48 pm at 630.0. Fitted width: chi2 ~3-6;
  7774 width: up to 14, and B +25% at za +0.5/+10.5. delta +257..+282 pm (mostly the known PGOPHER position offset;
  -216 pm vac->air already applied), scale 1.001-1.008 (7774 triplet spacing gave 0.96: open question).
  Bright mean 2.0-2.8 kR (total band), T 187-228 K. Band fraction in 782.3-786.3: 0.48 (100 K), 0.46 (200 K), 0.22 (1200 K).
- Found while testing --aux-date: the 6300/5577 templates (15 Dec 21:03) predate the nnls -> lsq_linear change in
  fit_two_gaussians; a rebuild changes line2g_* in ~14/29 za bins and 6300 brightness by up to -10% (za +8.5).
  The two-Gaussian 6300 shape is poorly determined per za -> smooth along za as for 7774/N2+ (pending user).

### 2026-12-16: 6300/5577 line shape smoothed; 7774 shape checked; N2+ single frames
- make_aux_oi_single.py: the night-line two-Gaussian fit has two families of solutions ('wing': second Gaussian
  >= 2 sigma1 to the red, the far tail; 'near': within 1.5 sigma1, core asymmetry). Both are fitted per za,
  noise-weighted with the night-mean noise (so the wings count), ONE switch point along the slit is chosen (least
  total log chi2 penalty), and each side is smoothed with robust quadratics in za (d, k, sigma1, frac2, centre).
  Raw values in line2g_*_raw, family in line2g_family. 20260301: 6300 wing for za <= -0.5; 5577 wing for <= -2.5.
- Check (night frames, SNR > 20, fit/window per za): spread over za 0.029->0.026, 0.022->0.021, 0.030->0.028,
  0.019->0.016; line chi2 5577 1.13->1.01 and 1.55->1.42; most bins change < 2%. (Unit weights were tried first:
  worse.) Templates rebuilt, 6300/5577 rerun for 20251116 and 20260301 (old templates kept in the session scratch).
- 7774: the triplet prefers a spacing of 0.945-0.97 at every za; the N2+ band scale (1.005) is chi2_red 0.4-1.2
  worse. The band scale is relative to the PGOPHER positions (rotational constants), the triplet to NIST, so 7774
  stays as is. Brightness differs only 1-5% between the two. Lamp lines in 777-786 nm would settle the dispersion.
- N2+ single frames (za +0.5, 1 deg bin): 22:57:40 UTC 14.4 +- 0.25 kR total band, T 194 K (190-200), chi2_red
  0.96; 1 sigma ~200-260 R per frame; 40% of night frames >= 5 sigma. Weak frames: T unconstrained -> fix T.
  Remaining model mismatches: 784.9 nm (model too strong), 785.2 and 785.7-786.2 nm (data above model).

### 2026-12-16: N2+ (2,0) feature in the converter (tag 7826 on window 7774)
- line_intensity_calc_n2p7826.py: model B*P_T + a*template + c + slope. B, a, c, slope integrated out analytically
  (flat priors), flat T prior 50-1200 K on a 1 K grid (n2p_band.posterior): the exact marginal posterior an MCMC over
  (T, B, background) would sample, so it runs on every frame instead of MCMC on detected frames only. T = posterior
  median (16-84%), B = posterior mean +- sd. Below 5 sigma: T fixed at the night T (same-day night mean, else the
  reference), fixed_T = 1, temperature NaN. One wavelength offset per day from the night mean.
  Outputs: 7826 (total band), errors, window_brightness (band on the fitted pixels), column = 4 pi B / A,
  temperature (+err, lo, hi), det_sigma, fixed_T, chi2, window_sum, bg_scale, quality (2, 8, 16, +32).
  Band-fraction note in the attributes; band_fraction_n2p7826.py prints/saves the fraction per T and za.
- find_aux: glob *_<kind>_*_<win>.nc (any kind). n2pref file installed in templates/1deg.
- Synthetic (za +0.5): null B/err sd 1.02, 0/300 false >= 5 sigma; 30-100 sigma injections recover B and T (pulls
  ~1). Near 10 sigma the T posterior is skewed high (217 K for 200 K, 548 K for 400 K) and B biased +0.8 to +2.2 sigma;
  window_brightness is the safer number there. Fixed-T frames are biased if the true T is far from the night T.
- 20251116: 22:57:40 14395 +- 269 R, T 194 K (188-202): same as the single-frame check. 42% of values >= 5 sigma,
  median err 192 R, median chi2 0.40 (L1C noise overestimated, as for 7774). Night T 208 K, offset +0.8 pm.
- 20260301: night T 211 K, offset -2.7 pm, 33% >= 5 sigma, up to ~5.8 kR at za +0.5 in the early-UTC block.
- det_sigma was capped at 37.3 (p floor 1e-300): now computed in log space (n2p_band._sigma_from_dchi2).

### 2026-12-16: daily L1C files, parallel reading, L3 by feature, SNR-scaled bit 16
- L1C (l1c_converter/hmsao_l1C_converter.py): ONE file per UTC date and window, hmsaov2_l1c_<date>_<win>.nc,
  streamed file by file (a day never sits in memory; written as .part and renamed when complete). Layout: one
  chunk per frame (wavelength split to <= 2 MiB), byte-shuffle + Zstd(3), frame variables float32 (switch:
  dtype='float64'); tstamp/exposure/ccdtemp/za/wavelength stay float64. `--merge-l1c` turns existing
  per-100-frame L1C into daily files without recalibrating (20251116 has no L1B here). Old layout: daily=False.
  - Why: the old files had float64 and h5py auto-chunks of (4 frames, 30 za, 123 wl); reading one frame
    decompressed ~500 chunks per variable holding 4 frames each (120 ms raw h5py, ~470 ms via annoray).
    New: 11 ms raw, ~54 ms via annoray. Size 32.4 -> 13.7 MB/frame (7774).
  - Checked: 20260301 (from L1B, recalibrated) and 20251116 (merged) equal the old L1C to float32 rounding
    (<= 6e-8 relative), same NaN pattern, identical tstamp/exposure/ccdtemp; 2.5-2.7x smaller.
    Run time: 20260301 from L1B 9 min (3 windows); 20251116 merge 3.7 min.
  - Daily files are in ~/local_data/hmsao-v2/l1c_daily for now (old files untouched in l1c).
- L3 reading: workers open the L1C themselves and read + bin their own frames (block of 2), each frame once for
  all features of the window; no frame data passes between processes. Binning in float64 (twilight._bin_rows).
  20251116, all four features: 2 min 4 s in total (7774+7826 fits 58 s, were 68-98 s; 6300/5577 25 s each).
- L3 is organised by FEATURE: one file per feature and day, <prefix>_<date>_<feature>.nc, features 6300, 5577,
  7774, 7826 (FEATURES table: name, L1C window, module, long name). Features of one window are computed together.
  Global attrs: feature, feature_long_name, source_window, source_window_note, l1c_files (no `window`).
  CLI/config: --features (was --windows); --aux-date and feature_options keyed by feature. Aux files are named by
  feature: hmsaov2_n2pref_20251116_7826.nc (renamed from ..._7774). quicklook_l3.py takes date + feature.
  L1C lookup (twilight.l1c_files): the daily file, else the [NN] files; daily wins if both are present.
  - Checked against the previous L3 (20251116): same NaN pattern; |dB|/err median 0, max 1e-3 (6300),
    5e-4 (5577), 1e-6 (7826); 7774 one faint value moved 0.27 sigma (335 -> 325 R, same chi2: flat minimum of the
    nonlinear fit, float32 input), all others < 0.01 sigma.
- Quality bit 16 (all features): chi2_red > line_chi2_max + (line_shape_tol * SNR)^2, defaults 5 and 0.02,
  SNR = |brightness|/err (twilight.line_chi2_limit). 20251116: 6300 37 -> 7, 5577 271 -> 10, 7774 6 -> 6,
  7826 14 -> 13 values. Other bits unchanged.
- N2+ open items (MCMC, ~10 sigma bias, 7774-window noise, band-model mismatches) moved to N2P_7826_OPEN.md.
- Production: daily L1C moved into ~/local_data/hmsao-v2/l1c (old per-100-frame files deleted, user approved);
  L3 in ~/local_data/hmsao-v2/l3 replaced by the per-feature files (6300, 5577, 7774, 7826) for both days.

### 2026-12-16: sci_pipeline.py + config_requirements/sci_config.toml
- sci_pipeline.py (repo root), the L1C -> L3 counterpart of pipeline.py. Stages by [run_flags]: RUN_AUX (build or
  check the aux files of [aux.dates], 7774 before 7826), RUN_L3 (hmsao_l3_converter.main), RUN_QUICKLOOK
  (quicklook_l3.py per date and feature; a failed plot is reported and the run goes on). '**' values come from
  [common], as in config.toml. Every feature's Options are listed in [l3_converter.feature_options."<feature>"]
  with the current defaults. Nothing runs on import; `--config` selects another TOML (used for tests).
- quicklook_l3.py uses the aux file recorded in the L3 file (<feature>_aux_file) and takes --template-dir.
- Fixed: l3_plots.fig_frame_fits read `snr`, dropped from the outputs on 15 Dec (KeyError for 6300/5577 fits);
  SNR is now brightness/total_err and the line error shown is total_err.
- Test (scratch config: 20251116, features 6300 + 7826, all three stages): 1 min 31 s; the L3 files are
  identical to production (all variables; only FileCreationDate differs).
