# Twilight emission extraction: notes and results (2026-12-14)

How the twilight extraction of the 630.0 nm and 557.7 nm lines was built and tested, what was found at each step, and what still needs work.

All numbers are from **20251116** (target day), using a background template from **20260301**, unless stated otherwise.

---

## 1. Goal

At night the airglow lines sit on a dark background and are easy to extract. In daytime the scattered sunlight (with its Fraunhofer lines) is far brighter than the line, and our resolution is too low to remove it reliably. In twilight the line is bright enough to show above a fading solar background.

The questions were:
1. How do we extract the twilight emission spectrum?
2. How far toward the sun (lower SZA) can we go before the result is unreliable, expressed as an SNR limit with honest errors?

The product is **emission spectra** (data minus background) with errors. Gaussian/Voigt line fitting is done downstream, so the extraction assumes no line shape.

## 2. Site geometry and data

- Site: 67.8° N, 20.4° E (Kiruna). Solar zenith angle comes from `twilight.solar_zenith_angle` (NOAA formula, ~0.1° accuracy). It replaces `l2_converter/sza.py`, whose astropy dependency stalled on IERS downloads.
- **20251116:** the sun never rises far. The minimum SZA is 86.4° at about 10:30 UTC, so the whole "day" is low-sun twilight. Evening twilight runs through SZA 90° at about 13:10 UTC and 100° at about 15:05 UTC.
- **20260301:** the minimum SZA is 75.7°. This day is used as the "daytime" template.
- Input: L1C from `~/local_data/hmsao-v2/l1c`, read with **annoray**, not xarray. Variables are `intensity`, `noise` and `cal_err` in photons/s/cm²/sr/nm. About 1058 frames/day, 929 za rows (0.032°/row) and a wavelength step of about 4.5 pm (6300) or 3.8 pm (5577).
- Windows: 6300 = 629.50–631.00 nm (line mask 629.93–630.13); 5577 = 557.2–558.4 nm (line mask 557.63–557.83; data are valid from about 557.30).
- Unit conversion used in the text: 1 R = 10⁶/4π photons/s/cm²/sr = 7.96×10⁴ in these units.

## 3. Method (final version)

### 3.1 Template: `make_aux_oi_single.py`

One file per window, built once from a high-sun day:

1. **Day spectrum D:** mean of the frames within 1° of that day's minimum SZA (621 frames, SZA 75.70–76.69° for 20260301), per 1° za bin.
2. **Telluric masks:** from the whole-slit mean spectra, divide spectra at lower sun (SZA groups of about 82–84°, 85–87° and 89–91°) by the template spectrum. Remove a cubic trend. Telluric O₂ absorption **deepens as the light path gets longer**; solar Fraunhofer lines do not. A pixel run is masked where the deepening ("growth") is more negative than 5σ of the pixel-to-pixel noise. Masks cover each dip's full width and are stored in the file.
3. **Line profile L:** mean of night frames (SZA > 108°), with a linear background removed, normalised to unit area. The airglow line is intrinsically much narrower than our resolution, so this is the instrument line-spread function. It is only used to clean the template.
4. **Dayglow removal:** the day spectrum still contains 630/557.7 dayglow. Fit D = (a + bΔλ)·(Ref⊗L)(λ−δ) + c + e_day·L, with the telluric masks excluded. Ref is the high-res solar reference, which has no atmosphere. Then template B = D − e_day·L.
5. **e_day systematic (`e_day_sys`):** the formal error × √max(χ², 1), combined in quadrature with the change in e_day between the masked and unmasked fits. If the reference alignment hits its bound, the dayglow is unconstrained: `e_day_sys ≥ |e_day|` and `shift_at_bound = 1`.

### 3.2 Extraction: `extract_twilight.py`

For each frame and each 1° za bin:

- **Background fit:** bg = (a + bΔλ)·B(λ−δ) + c, fitted only on pixels **outside** the line mask and the telluric masks.
- **Emission:** emission = data − bg over the whole window. No line shape is assumed.
- **Solver:** the model is linear in a, b, c for a fixed shift δ. Each δ is solved exactly with weighted least squares; δ is found by a grid search over ±max_shift plus a 1-D refinement. There are no starting guesses, so the fit cannot get stuck (see §4.6).
- **Weights:** the first pass uses the L1C noise; the second pass adds the template noise scaled by a.

**Errors, per pixel, kept separate:**

| variable | meaning |
|---|---|
| `noise` | random: √(σ_data² + (a·σ_B)²) |
| `bg_model_err` | uncertainty of the fitted background under the line, from the fit covariance (including δ); correlated across λ |
| `dayglow_err` | template systematic a·e_day_sys·L(λ); correlated, and grows with a, i.e. toward the sun |

**Quick-look values per (time, za)**, summed over the line mask:

- `line_sum` plus its three errors
- `line_sum_snr = line_sum / √((noise² + bg_err²)·max(χ², 1) + dayglow_err²)`
- `chi2`, `a`, `b`, `c`, `shift`, `n_fit`
- `quality` bits: 1 = χ² > 2, 2 = fit failed, 4 = template dayglow unconstrained

Output: `~/local_data/hmsao-v2/l3_twilight/hmsaov2_l3tw_<date>_<win>.nc` (about 220 MB per day per window).

### 3.3 How to run

```bash
cd l3_converter
python make_aux_oi_single.py   --date 20260301 --win 6300 --outdir templates/1deg        # once per window
python extract_twilight.py --date 20251116 --win 6300 \
       --template templates/1deg/hmsaov2_template_20260301_6300.nc
python plot_l3tw.py      ~/local_data/hmsao-v2/l3_twilight/hmsaov2_l3tw_20251116_6300.nc --snr 10
python plot_l3tw_maps.py ~/local_data/hmsao-v2/l3_twilight/hmsaov2_l3tw_20251116_6300.nc --snr 10
```

## 4. What was tried, in order, and what it showed

### 4.1 First version: fit a line model I·L plus template (0.25° bin, za 0.12°)

Script: `test_twilight.py` (since removed). Model: y = (a + bΔλ)·B(λ−δ) + c + I·L.

- **SZA ≥ 94°:** χ² ≈ 0.5 (same as night), flat residuals, morning and evening agree, and the result joins the night values smoothly.
- **SZA < 93°:** χ² rises to 5–10 with structured ±5σ residuals at the Fraunhofer lines. The formal SNR **stays at 20–40**, so SNR alone does not show the failure.
- **Brightness is unphysical:** I at SZA 88° ≈ 1×10¹⁰, about 125 kR.
- **Template dayglow is unphysical:** e_day ≈ 2.85×10¹⁰ (about 360 kR), with cleaning χ² ≈ 6600 and a reference shift of 43 pm.
- **Line shapes differ between days:** the night line on 20251116 is 5.7% narrower (rms 30.4 pm vs 32.2 pm) and shifted +3.2 pm relative to 20260301.
- **Night χ² ≈ 0.45:** the L1C noise looks ~1.5× too large, or neighbouring pixels are correlated.
- **Fit vs classic night window integral:** −6.5% at SZA > 100°.
- **Injection test (noise only):** no bias (|bias|/σ < 0.4); scatter/σ = 0.8–1.1.
- **Diagnosis:** a dayglow error Δe in the template turns into a twilight bias of a(t)·Δe. That is negligible past SZA ~96° (a < 10⁻⁴) and dominant at 88–90°.

### 4.2 za bin width (0.25° to 4°)

Script: `test_zabin.py`. Median χ² by SZA:

| bin | rows | 86–88 | 88–90 | 90–92 | 92–94 | 94–96 | 96–100 | 100–108 |
|---|---|---|---|---|---|---|---|---|
| 0.25° | 8 | 4.3 | 6.3 | 5.0 | 0.85 | 0.48 | 0.50 | 0.40 |
| 1° | 31 | 14 | 21 | 17 | 2.2 | 0.60 | 0.56 | 0.45 |
| 4° | 124 | 53 | 82 | 67 | 7.3 | 1.1 | 0.78 | 0.57 |

- **The twilight problem is systematic.** χ² grows in proportion to the number of rows; the residual spectrum at SZA 90° is the same ±3% pattern at every bin width; I below 94° does not change.
- **Where the fit works, SNR grows as √N:** night median 16 (0.25°), 31 (1°) and 62 (4°).
- **Wider bins expose the template mismatch at slightly larger SZA**, and average over aurora structure.
- **Decision: 1° bins.**

### 4.3 Fit-window size

Script: `test_window.py` (since removed). Switched to "fit background outside the line, subtract", 1° bin.

- **SZA ≥ 95°:** ±0.50 and ±0.35 nm windows agree with the full window within ~1%. The ±0.25 and ±0.18 windows are 5–10% low and much noisier: their background error under the line is 2–5× the pixel noise.
- **SZA < 94°:** the windows disagree by tens of percent (+71% / −44%). Smaller windows only change which mismatched solar features the fit lines up on.
- **Decision: keep the original window**, 629.50–631.00 (and 557.2–558.4 for 5577).

### 4.4 Telluric lines

Script: `test_telluric.py` (since removed). Broadening and wavelength-stretch terms were **rejected** because they act like calibration changes; masking only changes which pixels enter the fits.

**6300.** Detected dips that deepen with SZA, single 1° bin:

| centre [nm] | deepening (SZA 82–84° → 89–91°) | note |
|---|---|---|
| 629.587 | −0.56% | |
| 629.905 | −0.95% | the strongest; right on the blue edge of the 630.03 line |
| 630.233 | −0.67% | the O₂ 630.201/630.276 pair, blended at our resolution |
| 630.610 | −0.82% | |
| ~631.00 | −0.61% | at the window edge |

- The production masks come from the whole-slit mean: 629.546–629.651, 629.846–629.928, 630.196–630.305, 630.555–630.691 and 630.851–630.941 (threshold 0.151%). The whole-slit run picked up 630.85–630.94 instead of the edge line; see §6.
- **Template:** e_day goes from 2.65×10¹⁰ without masks to 1.22×10¹⁰ with them (median over za; e_day_sys = 1.67×10¹⁰). Single-bin cleaning χ² goes from 25,100 to 7,100.
- **Twilight (single bin):** masks in both the cleaning and the twilight fit reduce χ² at SZA 88–90° from 22.9 to 9.0, at 90–92° from 19.1 to 6.4, and at 92–94° from 2.0 to 1.15. The emission drops 65–73% at SZA < 92° and 42% at 92–94°; it was mostly telluric artefact. It changes only 1–8% at SZA ≥ 94°.
- Masking keeps the tellurics out of the fit but does not correct them. The depth mismatch still shows in the masked pixels of the emission spectrum below ~93°.

**5577.** Tellurics are weak:
- 557.40 nm clearly deepens (−0.43%). The other detections (558.07, 558.10, 558.30) are close to threshold and may be Ring-effect changes rather than absorption.
- Production masks: 557.393–557.500, 557.936–558.112 and 558.261–558.349 (threshold 0.064%).
- Masking in the twilight fit changes the emission by only 3–7%.
- **The reference alignment fails at 5577:** Kurucz has almost no structure there, and the shift hits ±50 pm in 19 of 29 za bins. e_day (4–7×10¹⁰) is meaningless and is flagged.

### 4.5 Approaches considered and not adopted

- **Fitted telluric optical-depth term** (background × exp(−k·τ(λ)), with τ from the detection signal). It is physical and doesn't touch calibration, but it is only defined where tellurics exist (6300, probably 7774), not at 5577. Deferred; masking was chosen as the method that works for every window.
- **Smaller windows and wider za bins:** see §4.2 and §4.3.

### 4.6 Fitting-method change

The iterative least-squares fit got stuck at e_day = 0 (with a NaN error) for 5577 once masks were on: the starting guess was clipped to 0 and never moved. It was replaced with the exact linear solve plus shift search (§3.2). A synthetic test recovers the injected values (dayglow 29.95 ± 0.13 vs 30; shift 10.1 pm vs 10 pm; line sum 19.8 vs 20), with or without masks, in about 8 ms per fit.

### 4.7 Which steps are needed: telluric masks and line shape

**Telluric masks: keep.** Test: built the template with `--det-groups none` and reran the full 20251116 extraction (template and twilight fit both unmasked). The test outputs were deleted afterwards.

| SZA | 6300 χ² (mask → none) | 6300 line sum, none ÷ mask | 5577 line sum, none ÷ mask |
|---|---|---|---|
| 86–92 | 8–11 → 16–22 | 3.4–4.1× | 1.40–1.45× |
| 92–94 | 1.5 → 2.5 | 1.85× | 1.31× |
| 94–96 | 0.55 → 0.64 | 1.12× | 1.11× |
| ≥ 96 | unchanged | 1.01× | 1.00× |

- **6300:** without masks the line sum is too high by 7% (morning) and 11% (evening) within 1° of the SNR ≥ 10 limit, and up to 18% in some za bins. That's 2.2σ of the random error at SZA 94–96°. The extra signal is telluric misfit, not airglow.
- **Without masks the 6300 SNR limit appears to move ~1° deeper (94.5° → 93.5°). That's not real.** Two things push the SNR up:
  - The line sum is inflated.
  - `e_day_sys` falls from 1.67×10¹⁰ to 5.3×10⁹, because the masked-vs-unmasked term is zero when there's no masked fit.
- **5577:** the masks barely matter. The limit is unchanged (96.3° vs 96.4° in the morning, 94.9° vs 95.2° in the evening). At the limit the line sum moves +3% (−5% to +9% across za), under 0.5σ of the total error.
- **Cost:** the masks take no extra time. Detection runs once per template (the whole build takes ~6 s). Extraction takes ~100 s per day per window with or without masks.

**Line shape L: keep.** The twilight extraction itself never uses a line shape (emission = data − bg). L is used only when the template is built:
1. **To remove the template's own dayglow.** The day spectrum contains 630.0 / 557.7 dayglow. If the template is left uncleaned, the twilight fit subtracts `a × e_day × L` from exactly the line pixels, along with the background.
2. **To blur Kurucz to our resolution.** The blurred spectrum is what lets the cleaning fit tell solar structure from dayglow under the line.

L is measured from the template day's night frames (where the line is the only feature), so it's measured, not assumed, and building it takes a fraction of a second.

Emission that would be subtracted with an uncleaned template (median over za; computed as `line_sum_dayglow_err × e_day / e_day_sys`):

| SZA | 6300 | 5577 |
|---|---|---|
| 90–92 | 77% | 110% |
| 92–94 | 26% | 84% |
| 94–96 | 2.6% | 18% |
| ≥ 96 | < 0.5% | ~1% |

The 5577 values are rough, because e_day at 5577 is unconstrained (§4.4 and §6 item 1).

## 5. Production results, 20251116

### 5.1 Single bin (za 0.5°), median SNR including all errors

| SZA | 6300 SNR | 6300 pass (q=0, SNR ≥ 10) | 5577 SNR |
|---|---|---|---|
| 90–92 | 1.0 | 0% | 0.9 |
| 92–94 | 2.5 | 0% | 1.2 |
| 94–96 | 16.7 | 75% | 4.4 |
| 96–100 | 34 | 100% | 27 |
| 100–110 | 21 | 99% | 25 |

- **Below SZA ~95° the template-dayglow systematic is 96–100% of the total error** in both windows.
- **Above ~96° the total error is 2–5% of the line**, mostly random and background-model error.

### 5.2 Across za and SZA (`plot_l3tw_maps.py`)

**Deepest SZA with SNR ≥ 10, over all 29 za bins:**

| | morning | evening |
|---|---|---|
| 6300 | 94.5–95.1° | 94.2–94.7° |
| 5577 | 95.7–96.6° | 93.9–95.8° |

- **The limit is set by SZA**, nearly independent of za. For 6300, high za reaches ~0.4° less deep than low za.
- **The template scale a falls by ~4 decades from SZA 87° to 96°** and is about 0 beyond 97°. Twilight extraction only matters between ~92° and 97°; beyond that the emission is effectively data minus a constant.
- **5577 in the evening also drops below SNR 10 at SZA 101–108°.** The line is faint there (about 2×10⁷), so it is brightness-limited, not method-limited.

**Current answer:** with the 20260301 template, twilight emission spectra are reliable to about **SZA 94.5–95° for 630.0 nm** and **about SZA 95–96° for 557.7 nm**, using SNR ≥ 10 on the total error.

## 6. To look into (most important first)

1. **Template dayglow correction is the limit.** e_day for 6300 is still about 1.2×10¹⁰ (~150 kR, unphysical; 630 dayglow should be a few kR), and for 5577 it is unconstrained. This error alone sets the SZA limit.
   - Use a template day with a much higher sun (May–July). The dayglow becomes a much smaller fraction of the template and its error matters less. *Check what data exist.*
   - Find out why the Kurucz⊗LSF fit still leaves ±3–4% structured residuals after masking. Candidates: the Ring effect (filling-in of solar lines, not modelled), the reference's own resolution, or flat-field/fringe ripple in L1C.
2. **The shift bound in the extraction (±20 pm) is hit at low SZA** in the low-za bins (6300 and 5577) and the top za bins (6300, +20 pm). The template–data offset varies along the slit. Rerun with `--max-shift 0.04` and check χ² and the SNR limit in those bins.
3. **Suspect za bins.** For 6300: za 12.5–13.5° (high χ² down to SZA 95°, artefacts at the red edge), za −11.5° (χ² ≈ 2 even at night) and za < −13° (negative line sums at SZA < 91°). Check the flat field and slit edges; consider excluding them.
4. **The line width changes along the slit.** The normalised peak falls from ~20 to ~12 from low to high za, at night too. Fit downstream Gaussian/Voigt profiles **per za bin**, or with that bin's night line profile.
5. **The line profile differs between days:** 5.7% width and 3.2 pm centre difference at 0.25°, and the width difference was unstable with bin size. Check whether this is instrumental (temperature/focus) or caused by aurora in the night average. Build the night profile from quiet nights only.
6. **Aurora.** Use quiet-night frames for the line profile and for validation, and add a variability flag. Seen so far: a χ² ≈ 10 brightening around 22:00–22:30 UTC on 20251116 (6300), and a single 5577 morning frame at SZA ~102° that is bright with low SNR in every za bin.
7. **Quality bit 4 is too blunt.** It flags every frame in 5577 bins where the alignment failed, even at night where the dayglow error is negligible. Set it only when `dayglow_err` is a large part of the total error.
8. **L1C noise looks ~1.5× too large:** night χ² ≈ 0.45, and the injection scatter/σ was about 0.85. Check the noise propagation and pixel correlation from straightening/resampling in L1C. Every σ inherits this.
9. **Telluric masks need checking for the window edges.** The whole-slit detection masked 630.85–630.94 but not the edge line at ~631.0 that the single-bin run found. Check the detection SZA groups on other template days, and look at `telluric_growth` in each template file.
10. **The 5577 line has a blue shoulder at ~557.68 nm**, even at SZA 95°. Check whether it is in clean night spectra (instrumental) or is leftover solar structure.
11. **No injection test right now.** The old one (in `test_window.py`, now removed) was broken: background levels were taken from a range that included negative a. If one is needed, add a known line to night spectra plus a·template with a from SZA 89–100°, run `fit_background`, and check recovery.
12. **Fit vs window integral at night:** −6.7% at 0.25° bins, about −1% at 1°. Mostly a low-SNR effect; confirm on more days.
13. **Reference spectrum:** `solar_spectra_air.nc` is **Chance & Kurucz (2005)** (`irradthu.dat`), not UVES (the UVES file is the night-sky one). Check its spectral resolution against ours.
14. **Morning and evening differ:** separate brightness branches at SZA 100–108° (6300) and a factor of ~2–3 in 5577 at night. Probably geophysical; confirm.
15. **More days:** run other target days and, if available, a second template day to measure the template systematic directly.
16. **7774:** the window and line mask in `make_aux_oi_single.py` are placeholders and untested. The O₂ A-band is nearby, so tellurics are likely.
17. **Housekeeping:** nothing is committed yet. Decide whether `templates/` is tracked in the l3_converter repo. The older 0.25° test template is at `templates/hmsaov2_template_20260301_6300.nc`; the production ones are in `templates/1deg/`.

## 7. Files

| file | what it does |
|---|---|
| `twilight.py` | library: L1C loading (annoray), za binning, SZA, line profile, reference convolution, fits (`fit_background` for extraction, `fit_bg_plus_line` for template cleaning), telluric detection, template I/O. Functions used only by tests were removed |
| `make_aux_oi_single.py` | builds a template (telluric masks, dayglow cleaning, `e_day_sys`) |
| `extract_twilight.py` | production extraction → `hmsaov2_l3tw_<date>_<win>.nc` |
| `plot_l3tw.py` | quick-look for one za bin (line sum, SNR, error budget, spectra) |
| `plot_l3tw_maps.py` | za × SZA maps, usable-limit per za, spectra across za and SZA |
| `test_zabin.py` | za bin-width comparison |
| `plots/` | all figures referenced above |
