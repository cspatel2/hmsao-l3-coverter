# HMSAO-V2 L3: file structure and methods

Reference for the science/methods section. It describes what the L3 files contain and how each number in them is
computed, with the equations as the code implements them. File and function names are given so each statement can be
checked against the source. Numbers quoted for the instrument and references are from the production run on
20251116 and 20260301.

Contents

1. Overview: from L1C to L3
2. Common processing (za binning, solar zenith angle, processing regions, noise)
3. L3 file structure (dimensions, common variables, global attributes, quality flags)
4. O I 630.0 nm and 557.7 nm (`oi_single`)
5. O I 777.4 nm triplet (`oi7774`)
6. N₂⁺ Meinel (2,0) band (`n2p7826`)
7. Auxiliary (reference) files and how they are built
8. Validation
9. Known limitations and open items
10. Figures: example fits (`plot_oi_fits.py`, `plot_n2p_fits.py`)

---

## 1. Overview: from L1C to L3

L3 reports the brightness of four emission **features** per frame and per zenith-angle (za) bin. A feature is
a line or band. An L1C **window** is a spectral image from one filter/detector region, and a window can contain
more than one feature:

| feature | what it is | L1C window | method module |
|---|---|---|---|
| `6300` | O I 630.0 nm (red line), O(¹D → ³P) | 6300 (628.2–631.7 nm) | `line_intensity_calc_oi_single.py` |
| `5577` | O I 557.7 nm (green line), O(¹S → ¹D) | 5577 (556.4–559.4 nm) | `line_intensity_calc_oi_single.py` |
| `7774` | O I 777.4 nm triplet, O(⁵P → ⁵S°) | 7774 (774.4–786.8 nm) | `line_intensity_calc_oi7774.py` |
| `7826` | N₂⁺ Meinel A²Π (v′=2) → X²Σ (v″=0) band, 782–786 nm | 7774 (same window) | `line_intensity_calc_n2p7826.py` |

Processing chain (`sci_pipeline.py`, settings in `config_requirements/sci_config.toml`):

1. **Auxiliary files** (once per reference date): a twilight background template and line shape for 6300 and
   5577, a triplet reference for 7774, and a band reference for 7826 (Section 7).
2. **Converter** (`hmsao_l3_converter.py`), per day and window: read the daily L1C file, bin to 1° in za, compute
   the solar zenith angle, set up each feature from its aux file and the same-day night mean, then fit every
   (frame, za bin) spectrum independently. Every frame is read once for all features of its window.
3. **Quick-looks** (`quicklook_l3.py`): keograms and example fits. Paper figures: example fits (Section 10) and
   the O I keograms with the KRN all-sky camera along the slit (`plot_oi_keograms.py`, Section 11).

Output: one netCDF file per feature and day, `hmsaov2_l3_<YYYYMMDD>_<feature>.nc`, in `l3/<YYYYMM>/`.

Input L1C: one file per UTC day and window, `hmsaov2_l1c_<YYYYMMDD>_<window>.nc`, with intensity, noise and
calibration error on (tstamp, za, wavelength). Intensity units are photons s⁻¹ cm⁻² sr⁻¹ nm⁻¹. Wavelengths are
in air. The L1C pixel scales are:

| window | wavelength step | za rows | za step |
|---|---|---|---|
| 6300 | 4.54 pm | 929 (−15° to +15°) | 0.0323° |
| 5577 | 3.83 pm | 929 | 0.0323° |
| 7774 | 6.38 pm | 929 | 0.0323° |

Cadence on the two production days:

- 20251116: about 121 s, exposures of about 16–17 s.
- 20260301: about 15 s, exposures of about 2.6–3.2 s.

## 2. Common processing

### 2.1 Zenith-angle binning

L1C rows are averaged in groups of N = round(Δza_bin / Δza_row) = 31 rows, giving 1° bins
(`twilight._bin_rows`). Trailing rows that do not fill a bin are dropped, which leaves 29 bins with centres at
−14.49° to +13.53°. For each wavelength pixel, using only the valid (finite) rows n:

$$\bar I = \frac{1}{n}\sum_{r} I_r ,\qquad \sigma_{\bar I} = \frac{1}{n}\sqrt{\sum_r \sigma_r^2}$$

Calibration errors are fully correlated between rows, so they are averaged, not added in quadrature
(`bin_mean`). The za coordinate in L3 is the mean za of the 31 rows. Binning is done in float64.

### 2.2 Solar zenith angle and processing regions

SZA is computed for each frame time with the NOAA low-precision solar position formula (about 0.1°, no
refraction) at 67.84° N, 20.41° E (`twilight.solar_zenith_angle`). Each frame is assigned a region
(`sza_region`):

| region | SZA | treatment |
|---|---|---|
| 0 | < 96° | not processed, all values NaN |
| 1 | 96°–108° (twilight) | 6300 and 5577 only: scattered-sunlight background from the day template |
| 2 | > 108° (night) | all features |

7774 and 7826 are night-only: in regions 0 and 1 they are NaN.

Frames with exposure < 1 s are processed but get quality bit 32 in every feature.

### 2.3 Same-day night mean

For every day and window the converter averages up to 60 night frames (SZA > 108°, exposure ≥ 1 s), evenly spaced
through the night (`prepare`, `mean_frames`). This mean is used only to set that day's small instrument
corrections:

- 6300/5577: the wavelength offset of the line, per za.
- 7774: one wavelength offset and one spacing factor for the day.
- 7826: one wavelength offset and the night's rotational temperature.

The line shapes always come from the aux files, so every day is fitted with the same shape model.

### 2.4 Noise model and error inflation

All fits are weighted least squares with the za-binned L1C noise σᵢ. In every module, reduced χ² values larger
than 1 inflate the errors by √χ²_red. They are never deflated. Calibration uncertainty is reported separately
(`*_cal_err`) and is **not** included in `total_err`, because it is fully correlated in time and za and must be
added linearly when averaging.

## 3. L3 file structure

### 3.1 Dimensions and coordinates

| name | dims | type | units | content |
|---|---|---|---|---|
| `tstamp` | (tstamp) | float64 | s | frame time, seconds since 1970-01-01 00:00 UTC (as in L1C) |
| `za` | (za) | float64 | degrees | za bin centre along the slit, signed, 0 = zenith |

All frames of the day are kept; a frame that is not processed has NaN values.

### 3.2 Per-frame variables (all features)

| name | type | units | content |
|---|---|---|---|
| `sza` | float32 | degrees | solar zenith angle |
| `sza_region` | int8 | 1 | 0 / 1 / 2 (Section 2.2) |
| `exposure` | float32 | s | exposure time |
| `ccdtemp` | float32 | °C | CCD temperature |

### 3.3 Feature variables

All (tstamp, za) variables are float32 except the flags (int8/int16). Brightness units are
photons s⁻¹ cm⁻² sr⁻¹; 1 R = 10⁶/4π = 7.96 × 10⁴ photons s⁻¹ cm⁻² sr⁻¹. The variable named after the feature
(`6300`, `5577`, `7774`, `7826`) is the brightness. All other names are `<feature>_<key>`:

| key | 6300 | 5577 | 7774 | 7826 | meaning |
|---|:-:|:-:|:-:|:-:|---|
| *(none)* | ✓ | ✓ | ✓ | ✓ | brightness B |
| `total_err` | ✓ | ✓ | ✓ | ✓ | total 1σ of a single value (calibration not included) |
| `err` | ✓ | ✓ | ✓ | ✓ | random 1σ |
| `bg_err` | ✓ | ✓ | | | background-model 1σ |
| `sys_err` | ✓ | ✓ | | | template dayglow systematic 1σ |
| `cal_err` | ✓ | ✓ | ✓ | ✓ | calibration 1σ (correlated) |
| `det_sigma` | ✓ | ✓ | ✓ | ✓ | detection significance (signed) |
| `fixed_shape` | ✓ | ✓ | ✓ | | 1 = fixed-shape fallback used |
| `fixed_T` | | | | ✓ | 1 = temperature fixed at the night value |
| `chi2` | ✓ | ✓ | ✓ | ✓ | reduced χ² of the line/band fit |
| `centre`, `width` | ✓ | ✓ | ✓ | | fitted core centre and σ₁ |
| `ratio_check` | | | ✓ | | 777.194 / (777.417 + 777.539) area ratio |
| `temperature`, `_err`, `_lo`, `_hi` | | | | ✓ | N₂⁺ rotational temperature |
| `window_brightness`, `_err` | | | | ✓ | band brightness on the fitted pixels |
| `column`, `column_err` | | | | ✓ | slant column of N₂⁺(A²Π, v=2), cm⁻² |
| `window_sum`, `window_sum_err` | ✓ | ✓ | ✓ | ✓ | model-free sum (cross-check) |
| `bg_chi2` | ✓ | ✓ | | | reduced χ² of the background fit |
| `bg_scale` | ✓ | ✓ | ✓ | ✓ | background-template scale a |
| `quality` | ✓ | ✓ | ✓ | ✓ | bitmask (Section 3.5) |

Every variable has `units`, `long_name` and a `description` that gives its equation.

### 3.4 Global attributes

- **Common:**
  - `date`, `feature`, `feature_long_name`
  - `source_window` (the L1C window) and `source_window_note`, which lists the other features from the same window
  - `l1c_files`, `zabinsize`, `sza_cut`, `night_sza`, `brightness_units_note`
  - `git_commit`, the location, and the L1C instrument attributes
- **Feature-specific** (prefix `<feature>_`):
  - `aux_file` and the reference date
  - `method` (module name) and `options` (every fit setting used)
  - the model description, masks and fit ranges
  - the day corrections found from the night mean (e.g. `6300_median_day_shift_nm`, `7774_day_spacing_factor`,
    `7826_day_shift_nm`, `7826_T_fixed_K`)
  - for 7826, `band_fraction_note`.

### 3.5 Quality flags (`<feature>_quality`, bitmask; 0 = clean)

| bit | 6300/5577 | 7774 | 7826 |
|---|---|---|---|
| 1 | background χ²_red > 2 | — | — |
| 2 | fit failed (value NaN) | fit failed | fit failed |
| 4 | template dayglow uncertainty dominates (see 4.5) | — | — |
| 8 | line centre or σ₁ at a fit bound (free fit) | same | T 16–84 % interval reaches the edge of the 50–1200 K prior |
| 16 | line-fit χ²_red above the SNR-scaled limit (below) | same | same |
| 32 | exposure < 1 s | same | same |

**Bit 16.** The limit scales with SNR because the line-shape model is never perfect. A fixed fractional mismatch
ε between the true and modelled profile adds about (ε·SNR)² to χ²_red, so a fixed limit would flag every bright
frame. The limit is

$$\chi^2_\text{red} > \chi^2_0 + (\epsilon\,\mathrm{SNR})^2,\qquad \chi^2_0 = 5,\ \epsilon = 0.02,\ \mathrm{SNR} = |B|/\sigma_\text{err}$$

(`twilight.line_chi2_limit`). Bit 16 therefore marks shapes that differ from the model by more than about 2 %, for
example very bright aurora with a distorted profile. Counts on 20251116: 6300 7, 5577 10, 7774 6, 7826 13
(frame × za values).

---

## 4. O I 630.0 nm and 557.7 nm (`oi_single`)

Both lines are processed at night and in twilight (SZA 96°–108°). The method has two steps:

1. Fit and remove the background, which in twilight is mostly scattered sunlight.
2. Fit the line in the emission spectrum E(λ) = data − background.

| | 6300 | 5577 |
|---|---|---|
| window (fit range) | 629.5–631.0 nm | 557.2–558.4 nm |
| line mask | 629.93–630.19 nm | 557.62–557.93 nm |
| line-fit pixels | line mask ± 0.10 nm | line mask ± 0.10 nm |
| telluric masks | 5 ranges (file attribute) | 4 ranges (file attribute) |

### 4.1 Background

On the pixels of the window outside the line mask and the telluric masks (`twilight.fit_background`):

$$\mathrm{bg}(\lambda) = \big(a + b(\lambda-\lambda_0)\big)\,T_z(\lambda-\delta) + c$$

- T_z is the day template of this za bin (Section 7.1), so the solar Fraunhofer structure is modelled rather than
  interpolated.
- a scales it (≈ 0 at night).
- b allows a slow colour change.
- c absorbs any flat offset.
- δ is a wavelength shift between the frame and the template.

Fitting procedure:

1. Search δ on a grid of 25 points over ±0.02 nm, then refine it with a bounded 1-D minimisation. For each δ,
   (a, b, c) are solved exactly by weighted linear least squares.
2. Add the template noise scaled by a to the weights, σ² = σ_y² + (a σ_T)², and re-solve.
3. Take the parameter covariance C of (a, b, c, δ) from the Jacobian J = ∂bg/∂(a, b, c, δ). This gives the
   background-model uncertainty at every pixel, which is correlated across λ.

`bg_chi2` is χ²/(N − 4) of this fit. `bg_scale` = a.

### 4.2 Line model

On E(λ), over the line mask ± 0.10 nm, excluding telluric pixels (`twilight.fit_two_gaussians`, `tied=(d, k)`):

$$E(\lambda) = A_1\,G(\lambda; c, \sigma_1) + A_2\,G(\lambda; c + d\,\sigma_1, k\,\sigma_1) + \text{const}$$

G is a unit-area Gaussian. The instrument line shape is not a single Gaussian: it has a weaker second component
offset from the core. Its shape, d = sep/σ₁ and k = σ₂/σ₁, is fixed per za from the template day (Section 7.1).

- Free parameters: the centre c (within ±0.03 nm of the template centre), σ₁ (0.5–2.5 × the template σ₁), both
  areas A₁ and A₂, and the constant.
- A₁, A₂ and the constant enter linearly, so they are solved exactly for each (c, σ₁).
- The non-linear part is minimised from three starting widths (×1, ×0.7, ×1.4 of the template σ₁).
- The constant absorbs any residual background level under the line.

**Brightness:** B = A₁ + A₂, the total line area. `centre` = c and `width` = σ₁.

**Fallback.** The free fit is replaced when it is not significant (det_sigma < 3) or when the centre or σ₁ is
within 1 % of a bound. The fallback uses the template-day shape (centre, σ₁, sep, σ₂, frac₂) with one free
amplitude and `fixed_shape` = 1. This keeps weak lines unbiased: a free shape fitted to noise is biased high. Weak
or absent lines are still reported as B ± σ (which can be negative), never as NaN.

**Day wavelength offset.** Before fitting the day, the tied model (free c and σ₁) is fitted to the same-day night
mean in each za bin. The difference between the fitted and template centres is added to the template centre for
that day. Median offset on 20251116: −1.6 pm.

### 4.3 Detection significance

The line model improves χ² over a constant alone by Δχ² = χ²_const − χ²_line. With 4 extra parameters (2 areas,
c, σ₁), the chance probability is p = P(χ²₄ > Δχ²). This is converted to a two-sided Gaussian-equivalent
significance with the sign of B (`twilight.detection_sigma`, computed with logarithms so very bright lines do not
saturate). A line counts as detected if `det_sigma` ≥ 3.

### 4.4 Errors

B is a linear function of the emission spectrum for the fitted shape: B = Σᵢ gᵢ Eᵢ, with gain gᵢ = ∂B/∂Eᵢ taken
from the fit covariance. The error terms are:

- **Random:** err = √(Σᵢ (gᵢ σᵢ)²), with σᵢ including the template noise term.
- **Background model:** bg_err = √(vᵀ C v), with v = Jᵀ g. This is how well the line-free pixels fix the background
  under the line, including the shift δ.
- **Template dayglow systematic:** sys_err = |Σᵢ gᵢ |a| e_day,sys Lᵢ|. The template was cleaned of the day's own
  O I dayglow (Section 7.1), and e_day,sys is the uncertainty of that removal; it scales with the template scale a.
- **Total:** total_err = √((err² + bg_err²)·max(χ²_bg,red, 1) + sys_err²).
- **Calibration:** cal_err = |B|·r, where r = Σ(|cal_errᵢ/Iᵢ|·|Eᵢ|)/Σ|Eᵢ| over the line mask, the emission-weighted
  relative L1C calibration error.

### 4.5 Window sum (model-free cross-check)

window_sum = Σ Eᵢ Δλ over the line mask (all pixels, no line model). Its error uses the same terms and formula as
total_err, with gᵢ = Δλ inside the mask.

**Quality bit 4** is set when all three of these hold:

- the template's dayglow alignment was unconstrained (`shift_at_bound`, Section 7.1);
- |a| ≥ 3σ_a;
- sys_err > 0.5 × total_err.

---

## 5. O I 777.4 nm triplet (`oi7774`)

The triplet is night-only (SZA > 108°) and usually faint. It is fitted jointly with its background on 776.6–778.4 nm.
The nightglow line at about 778.1 nm (777.98–778.22 nm) is left out.

### 5.1 Model

$$y(\lambda) = A_1 P_1(\lambda) + A_2 P_2(\lambda) + a\,T_z(\lambda) + c + b(\lambda-\lambda_0)$$

$$P_1 = \sum_{j=1}^{3} w_j\,G(\lambda; c_j, \sigma_1),\qquad P_2 = \sum_{j} w_j\,G(\lambda; c_j + d\sigma_1, k\sigma_1),\qquad c_j = c + s\,(\lambda_j - \lambda_1)$$

- **Lines:** λⱼ = 777.194, 777.417 and 777.539 nm (NIST, air).
- **Weights:** wⱼ = 7 : 5 : 3, normalised to sum 1. These are the statistical weights g = 2J+1 of the upper levels
  ⁵P₃,₂,₁. The three lines share one upper term and have almost equal A values, so the ratio is fixed by the
  level populations, which are statistical.
- **Spacing scale s:** the triplet spacing on the instrument wavelength scale divided by the NIST spacing (about
  0.953 on 20251116). The 7774 window is near the detector edge, where the L1C dispersion is less accurate.
  Only the spacing is scaled; the NIST positions are not changed. This does not affect 6300 or 5577.
- **Line shape:** each line has the same two-Gaussian shape as Section 4.2, with d and k per za from the 7774
  reference (Section 7.2).
- **Background:** T_z is a background template (the reference's faint-night mean with the triplet removed). It
  follows the structure around the triplet (a bump near 776.8 nm and a dip at 777.6–777.9 nm), which a straight
  line cannot. a, c and b are free.
- **Free parameters:** c (±0.04 nm), σ₁ (0.5–2.5 × the reference), A₁, A₂, a, c and b.

**Brightness:** B = A₁ + A₂, the summed area of all three lines.

Fallback below 3σ or at a bound: one amplitude for the reference shape, `fixed_shape` = 1, as in Section 4.2.

**Day corrections.** The triplet may be clear in the same-day night mean: ≥ 15σ in at least a third of the za bins.
If so, two values are fitted for the day from those bins, otherwise the reference values are used:

- one spacing factor (bounded 0.97–1.03, minimising the summed χ²);
- one wavelength offset (the median of the per-bin centre offsets).

On 20251116 the spacing factor was 0.992 and the offset +2.3 pm.

### 5.2 Errors and derived values

- err: from the full covariance of the joint fit, so the background-template, constant and slope uncertainties
  are included. total_err = err·√max(χ²_red, 1).
- det_sigma: from Δχ² of the line fit over the background alone, with 4 extra parameters.
- window_sum = Σ (y − bg) Δλ over 777.074–777.759 nm (λ₁ − 0.12 to λ₃ + 0.22 nm), with bg the fitted background.
  window_sum_err = √(Σσᵢ²)·Δλ·√max(χ²_red, 1). The background error is not included.
- `ratio_check`: refit with the fitted shape held fixed and three free areas. It gives A(777.194)/[A(777.417) +
  A(777.539)]; the assumed 7 : 5 : 3 corresponds to 0.875. It is a consistency check, noisy for weak lines and NaN
  when `fixed_shape` = 1.
- cal_err: as in Section 4.4, over the window-sum range.

Quality bits used: 8, 16 and 32.

---

## 6. N₂⁺ Meinel (2,0) band (`n2p7826`)

The band is night-only and present on only some nights. It is fitted on 782.3–786.3 nm of the 7774 window.
Two narrow ranges hold lines that are not N₂⁺ and are masked: 782.45–782.56 nm and 783.23–783.27 nm.

### 6.1 Band model

$$y(\lambda) = B\,P_T(\lambda) + a\,T_z(\lambda) + c + b(\lambda-\lambda_m),\qquad P_T(\lambda) = \sum_i S_i(T)\,L_z(\lambda - c_i)$$

- **Line list:** the (2,0) band from PGOPHER (`molecular/pgo/N2plus_2_0.pgo`). It has 393 lines, converted from
  vacuum wavenumbers to air wavelengths (Morton 2000) and computed on a 50–1200 K grid in 5 K steps.
- **Strengths:** S_i(T) are normalised so that Σᵢ Sᵢ(T) = 1 over the **whole** band at each T. B is therefore the
  total band brightness, including the part outside the observed range (Section 6.4).
- **Line shape:** L_z is the 7774 two-Gaussian shape of the same za bin (the same detector region), with σ₁, sep
  and σ₂ multiplied by one width factor fitted on the band (Section 7.3).
- **Line positions:** cᵢ = 784 nm + scale·(λᵢ − 784 nm) + δ, with scale and δ per za from the reference, plus one
  wavelength offset per day fitted on the same-day night mean.
- **Background:** T_z is a template from the reference night's faint frames with their band removed. a, c and b
  are free.

### 6.2 Temperature and brightness: marginal posterior

B and the background coefficients enter linearly, so they can be integrated out exactly. With flat priors on B,
the background coefficients, and T over 50–1200 K (`n2p_band.posterior`):

$$p(T \mid y) \propto \exp\!\big(-\tfrac12\chi^2_\text{min}(T)\big)\,/\sqrt{F_{BB}(T)}$$

- χ²_min(T) is the best χ² at T (B and the background solved).
- F_BB(T) = P̃ᵀP̃ is the Fisher information of B after projecting the background columns out of the weighted band
  profile P̃.
- The posterior is evaluated on a 1 K grid. The band profiles are interpolated linearly in T between the 5 K
  PGOPHER grid points, which is exact for the strengths' linear interpolation.

This is exactly the distribution an MCMC over (T, B, background) would sample, but without sampling noise and at
about 5 ms per spectrum.

Reported values:

- `temperature` = posterior median of T; `temperature_lo` / `temperature_hi` = 15.9 % / 84.1 % points;
  `temperature_err` = half their difference (statistical only).
- B (`7826`) = posterior mean, $\bar B = \sum_T p(T)\hat B(T)$.
- err = posterior standard deviation, $\sqrt{\sum_T p(T)[\sigma_B^2(T) + (\hat B(T)-\bar B)^2]}$. It includes the
  T uncertainty, because B moves with T through the part of the band outside the window.
- total_err = err·√max(χ²_red, 1), with χ²_red at the most probable T.
- `window_brightness` = posterior mean of B·∫P_T dλ over the fitted pixels: the band brightness actually observed,
  which depends much less on T than B does. Its error is the posterior sd × √max(χ²_red, 1).
- `column` = 4πB/A, with A = 4.058 × 10⁴ s⁻¹ (Einstein A of the (2,0) band): the slant column of N₂⁺(A²Π, v=2)
  in cm⁻². column_err = 4π·total_err/A.
- `det_sigma`: from Δχ² of the band over the background alone, with 2 extra parameters (B, T). Computed in log space,
  using the asymptotic tail when the χ² survival function underflows.

**Weak band (det_sigma < 5):** T is fixed at the night's temperature (`fixed_T` = 1, `temperature` = NaN) and only
B is fitted. The night temperature is the median posterior T over za bins where the same-day night mean has the
band ≥ 15σ (207.7 K on 20251116, attribute `7826_T_fixed_K`).

Quality bits used:

- 8: the T 16–84 % interval reaches the prior edge;
- 16 and 32: as for all features.

### 6.3 Window sum

window_sum = Σ (y − bg) Δλ over the fitted pixels, with no band model. It is directly comparable to
`window_brightness`. Its error is √(Σσᵢ²)·Δλ·√max(χ²_red, 1).

### 6.4 Band fraction

Only part of the band falls in 782.3–786.3 nm, and that fraction depends on T. The fraction of line strength with
centres inside the fit range (slit-centre mapping) is:

| T (K) | 150 | 200 | 208 (night, 20251116) | 300 | 500 | 1000 |
|---|---|---|---|---|---|---|
| fraction | 0.477 | 0.464 | 0.462 | 0.429 | 0.360 | 0.249 |

The total band brightness B is therefore partly a model extrapolation: about 54 % comes from outside the window at
200 K. The extrapolation is exact if the PGOPHER line strengths and the rotational temperature describe the band.
`window_brightness` is the observation-only quantity.

The table is in the attribute `7826_band_fraction_note`. A full table per T and za, as line fraction and as
fraction of P on the fitted pixels, comes from `band_fraction_n2p7826.py`.

---

## 7. Auxiliary (reference) files

Each feature uses one aux file built from a chosen reference date (`[aux.dates]` in `sci_config.toml`). All are
on the same 1° za grid. The converter builds them automatically if they are missing (`find_aux`).

| feature | file | builder | reference date (production) |
|---|---|---|---|
| 6300 / 5577 | `hmsaov2_template_<date>_<feature>.nc` | `make_aux_oi_single.py` | 20260301 |
| 7774 | `hmsaov2_reference_<date>_7774.nc` | `make_aux_oi7774.py` | 20251116 |
| 7826 | `hmsaov2_n2pref_<date>_7826.nc` | `make_aux_n2p7826.py` | 20251116 |

### 7.1 Twilight template and line shape (6300, 5577)

Built from one day that has both daylight and night (20260301): 621 day frames at SZA 75.7°–76.7°, 241 night frames.

1. **Telluric masks.** Find absorption that deepens as the sun gets lower (`twilight.detect_telluric`): the
   ratio of whole-slit mean spectra at low and high sun is compared, and features above 5σ of the ratio noise
   become masks: 5 ranges for 6300 and 4 for 5577. They are left out of the background fit and the line fit.
2. **Day spectrum** D_z: mean of the frames within 1° of the day's minimum SZA, per za.
3. **Night line profile** L_z: mean of the night frames (SZA > 108°), with a linear continuum removed, normalised
   to unit area.
4. **Dayglow removal.** The day spectrum contains the O I line's own dayglow, which must not stay in a template
   that is later scaled to twilight. Fit

   $$D = \big(a + b\Delta\lambda\big)\,(\mathrm{Ref}\otimes L)(\lambda-\delta) + c + e_\text{day}\,L$$

   where Ref is a high-resolution solar spectrum (`solar_spectra_air.nc`) convolved with the night line profile
   as the instrument function. Telluric pixels are masked, because the reference has no atmosphere.

   The template is B_z = D_z − e_day L_z. The systematic e_day,sys is the formal error × √max(χ², 1), combined in
   quadrature with the change in e_day between the masked and unmasked fits. If δ is at its bound the alignment
   failed: e_day,sys is set to at least |e_day| and `shift_at_bound` = 1 (used by quality bit 4).
5. **Two-Gaussian line shape** per za, fitted to the night mean with non-negative areas. Two families are tried:
   - "wing": second Gaussian far in the red tail, sep ≥ 2σ₁;
   - "near": a close shoulder, sep ≤ 1.5σ₁.

   One switch point along the slit is chosen by a penalised χ². d = sep/σ₁, k = σ₂/σ₁, σ₁, frac₂ (clipped to
   0–0.5) and the centre are then smoothed along the slit with robust quadratics in za (3·MAD clipping). Core
   σ₁ ranges along the slit from 17.6 to 50.7 pm (6300) and 21.1 to 51.0 pm (5577).

### 7.2 777.4 nm reference

Built from one night with bright 777.4 nm emission (20251116):

1. **Rank the night frames** by the za-median continuum-subtracted sum over the triplet. Then:
   - bright mean = the 60 brightest frames;
   - faint mean = the faintest 40 % (138 frames);
   - both are also averaged over 3 neighbouring za bins.
2. **Spacing scale** per za from the bright mean, with a free two-Gaussian shape and a linear background: χ²
   minimised over s ∈ [0.90, 1.06].
3. **Background template:** the faint mean minus its fitted (weak) triplet.
4. **Final fit** of the bright mean with template + linear background gives the spacing, shape and centre per za.
   The stronger Gaussian is called the core (frac₂ ≤ 0.5).
5. **Smoothing:** s is smoothed along the slit with a quadratic in za (0.958–0.961). d, k, σ₁, frac₂ and the
   centre are smoothed with robust quadratics; bins where the second Gaussian flips side or collapses are rejected.
6. **Check:** a tied fit of the bright mean with the smoothed shape is compared with the free-shape fit.

σ₁ ranges along the slit from 43.7 to 53.7 pm.

### 7.3 N₂⁺ band reference

Built from a night with the band (20251116); it needs the 7774 reference for the line shape:

1. Compute the PGOPHER line list on the T grid.
2. **Whole-slit night mean** (|za| ≤ 5°): find δ and scale with a linear background and T profiled. The search is
   a grid in δ followed by a simplex in (δ, scale). Result on 20251116: δ = +275 pm, scale 1.018, T = 230 K.
   The large δ shows how far the L1C wavelength scale is off at 784 nm. The reference is refused if the band is
   below 10σ.
3. **Rank the frames** by band brightness at the night-mean T. Bright mean = the 60 brightest frames; faint mean =
   the faintest 40 %.
4. **Background template:** the faint mean minus its fitted band.
5. **Bright mean**, template + linear background: fit δ, scale and the width factor per za (simplex, T profiled).
6. **Smoothing:** robust quadratics in za over bins with det > 10σ.

Steps 4–6 run twice. The second pass removes the faint band with the smoothed mapping from the first pass.

Result on 20251116:

- width factor 0.46–1.13 along the slit;
- δ from +256 to +281 pm;
- scale 1.001–1.008.

The reference stores the line list (`line_wavelength`, `line_strength`), so the converter does not need PGOPHER.

---

## 8. Validation

**Reproducibility.** Re-running the converter after the switch to daily float32 L1C files and feature-based
processing reproduced the earlier L3 values:

- 6300, 5577 and 7826: |ΔB| < 3 × 10⁻³ σ for every value.
- 7774: one faint value moved by 0.27σ (335 → 325 R, same χ²); all others < 0.01σ.

**Example fits.** The figure in Section 10 shows each feature at the highest SNR, at SNR ≈ 10 and at SNR ≈ 3, refitted
from L1C with the converter's own setup. The refitted B equals the stored value to within 2 % of σ in every panel.

**N₂⁺ synthetic tests** (band injected into real night spectra):

- Null test: B/σ has standard deviation 1.02, and 0 of 300 spectra exceed 5σ, so the errors are calibrated and
  there are no false detections.
- Strong injections are recovered without bias in B or T.
- Near the 10σ detection level, T is biased high (217 K recovered for 200 K injected, 548 K for 400 K). See
  Section 9.

**N₂⁺ real data:**

- 20251116 22:57:40 UTC: B = 14,395 ± 269 R, T = 194 K (188–202 K).
- 20260301, brightest frame: 5,645 ± 229 R, T = 188 K.
- Median χ²_red 0.4.

**Model-free checks.** `window_sum` (all features), `window_brightness` vs `window_sum` (7826) and `ratio_check`
(7774) are stored so the line models can be checked against the data frame by frame.

## 9. Known limitations and open items

- **Line-shape mismatch at very high SNR.** The two-Gaussian shape is an approximation. The brightest aurora frames
  show structured residuals: the brightest 5577 example has χ²_red = 42 at SNR 337, which is within the
  SNR-scaled limit of bit 16. The brightness error from such a mismatch is about ε·B with ε ≲ 2 %, which is not
  included in `total_err`.
- **One reference date per feature.** The line shapes, the 7774 spacing scale and the N₂⁺ mapping come from one
  reference day each. Day-to-day drift is corrected only through the small same-day offsets (Sections 4.2, 5.1,
  6.2). How to choose reference dates for long series is still open.
- **N₂⁺ items** (details in `N2P_7826_OPEN.md`):
  - T bias near 10σ;
  - the noise in the 7774 window is about 1.5 × the χ²-implied value;
  - model mismatch at high SNR;
  - whether MCMC adds anything over the exact grid posterior.
- **Dispersion near the detector edge.** The 7774 window needs a spacing scale (about 0.95) and the N₂⁺ band an
  offset of about +0.27 nm. Arc-lamp lines would fix the dispersion independently.
- **Calibration** errors are reported but not included in `total_err`. Add them linearly when averaging over time
  or za.

## 10. Figures: example fits

Two scripts, sharing their code in `feature_fit_figure.py`:

| script | rows | output |
|---|---|---|
| `plot_oi_fits.py` | 6300, 5577, 7774 | `plots/oi_fits.png`, `.pdf` |
| `plot_n2p_fits.py` | 7826 | `plots/n2p_fits.png`, `.pdf` |

The columns are the highest SNR, SNR ≈ 10 and SNR ≈ 3, chosen from quality-0 values in the L3 files of both
production days. Each frame is refitted from the L1C with the converter's own setup, and the refitted brightness
is checked against the stored value.

Each panel shows:

- the data with 1σ noise;
- the total fit (black);
- the background (orange);
- the components drawn on top of the background:
  - core Gaussian(s) (blue) and second Gaussian(s) (dashed aqua);
  - for 7774, one pair per line, with dotted lines at the fitted line centres;
  - for 7826, the individual rotational lines (blue), those above 3 % of the strongest (`--line-min`);
- pixels excluded from the fit (grey bands);
- the normalised residual below each panel;
- under each panel, the fitted values with 1σ errors and the fit statistics:
  - all features: B ± total_err, window sum ± error, det_sigma, SNR, reduced χ² with its degrees of freedom ν,
    and the bit-16 χ² limit for that SNR;
  - 6300/5577 and 7774: the areas A₁ and A₂, the centre c and σ₁ (marked as template/reference values in the
    fixed-shape fallback), the tied ratios d and k (6300/5577) or the spacing scale and ratio check (7774), and
    the background-template scale a;
  - 6300/5577 also: the background-fit χ²_r and ν;
  - 7826: B for the whole band and in the fit range, the column, T with its 16–84 % interval (or the fixed night
    T), the background-template scale a and the day wavelength shift.

  The errors on A₁, A₂, c, σ₁ and a are random 1σ values from the fit covariance (`LineFit.amps_err`,
  `params_err`, `bg_coef_err`); for 7826, a's error is at the temperature used. In the fixed-shape fallback, A₁ and
  A₂ are fixed fractions of one area, so their errors are fully correlated.

```
python plot_oi_fits.py                            # -> plots/oi_fits.png, .pdf
python plot_n2p_fits.py                           # -> plots/n2p_fits.png, .pdf
python plot_oi_fits.py --za 0.5 --snr max,20,5 --dates 20251116
```

Suggested caption, O I figure: *Example L3 fits of the O I 630.0, 557.7 and 777.4 nm emissions at high, medium
and low signal-to-noise ratio. Grey points: za-binned L1C spectrum (1σ error bars). Black: total fit. Orange:
background (630.0 and 557.7 nm: scaled twilight template + constant; 777.4 nm: background template + linear term).
Blue and aqua: core and second Gaussian of the instrument line shape (777.4 nm: one pair per triplet line,
7 : 5 : 3). Grey bands: pixels excluded from the fit. Lower panels: residuals in units of the noise.*

Suggested caption, N₂⁺ figure: *Example L3 fits of the N₂⁺ Meinel (2,0) band at high, medium and low
signal-to-noise ratio. Grey points: za-binned L1C spectrum (1σ error bars). Black: total fit at the most probable
rotational temperature (right panel: band below 5σ, temperature fixed at the night value). Orange: background
template + linear term. Blue: individual rotational lines. Grey bands: masked non-N₂⁺ lines. Lower panels:
residuals in units of the noise.*

## 11. Figure: O I keograms with the KRN all-sky camera

`plot_oi_keograms.py <date> [<date> ...]` draws one day as a single column of five panels with a shared time
axis (UTC):

1. solar zenith angle, shaded by processing region (not processed SZA < 96°, twilight 96–108°, night > 108°);
2. O I 630.0 nm brightness [R] (red ramp);
3. O I 557.7 nm brightness [R] (green ramp);
4. O I 777.4 nm brightness [R] (violet ramp, night only);
5. the IRF Kiruna all-sky camera (KRN, RGB, unfiltered) sampled along the HMSAO slit, labelled "KRN RGB ASI
   (along slit)" on the right.

Brightness is in kR. All dates share one colour range: 557.7 nm runs from 0 to vmax kR, and 630.0 and 777.4 nm
from 0 to a fraction of it (`--line-frac`, default 6300=0.35 7774=0.15, about the ratio of their peak brightness to 557.7 nm, so each
line fills its own colour range). By default vmax is the `--vmax-pct`
percentile (default 99) of all values of all three lines on all dates of the run, pooled; `--vmax` sets it in kR.
For the three production days it is 10.09 kR (`plot_oi_keograms.py 20251116 20251223 20260301`; the unmasked
figures use `--vmax 10.09` so that all six match). A colour therefore reads the same brightness on every date.
Values with a non-zero quality flag are greyed out unless `--no-mask-flagged` is given. Dashed lines mark the
SZA 96° and 108° crossings in every panel.

**Interpolated rows (display only).** Known bad za rows are replaced in the figure by the mean of the rows above
and below (linear interpolation in za); the L3 files are not changed. The list is `INTERP_ZA` in the script
(`--interp-za DATE:LINE:ZA` replaces it, `--no-interp` turns it off). It now holds 6300 za +0.5 on 2025-12-23 and
za −0.5 on 2025-12-24. In those bins the line fit reads 13–84 % above the window sum: the December line is about
20 pm redder and 15–20 % broader than the 2026-03-01 template expects, and next to the template's line-shape
family switch the fitted constant goes negative and the line area grows. The bias is not fixed in L3 yet; the
figure caption should say that one za row is interpolated.

**KRN panel.** KRN takes one frame a minute. The slit's position on the sky (azimuth and zenith angle for each
za bin, from `../slit_pos`) is converted to KRN pixels with a star calibration of a full-resolution KRN image
(`../slit_pos/draw_slit_on_krn.py`, product `../slit_pos/products/krn_slit_track_<time>.npz`). For each frame,
each za bin is the mean colour of 5 bilinear samples spread along that bin's track. By default the figure uses
the latest KRN calibration on or before the date (now 2025-11-16 and 2026-03-01; `--krn-track` overrides this).
The two calibrations put the slit about 0.7° apart (half a za bin). The JPEGs are auto-exposed and
gamma-encoded, so the colours show where and when emission or cloud is on the slit, not how bright it is.
Moonlit cloud shows as white or grey streaks; on 2026-03-01 at 20–21:40 UT these probably hide faint aurora.
KRN frames are read from `~/local_data/alis4d/krn/<date>/` and downloaded with
`../visualize/alis4d/get_krn.py <date>` (924 px medium JPEGs by default). Without frames for a date the panel
shows a note; `--no-krn` leaves the panel out.

```
python ../visualize/alis4d/get_krn.py 20260301               # once per date
python plot_oi_keograms.py 20260301                          # -> plots/l3_oi_keograms_20260301_masked.png, .pdf
python plot_oi_keograms.py 20251116 20251223 20260301 --no-mask-flagged
```

Check: on 2026-03-01 the arc that drifts across za between about 01:15 and 01:50 UT drifts the same way in KRN
as in all three O I lines. On 2025-11-16 and 2025-12-23 the bright green structures in KRN line up with the
557.7 nm bands.
