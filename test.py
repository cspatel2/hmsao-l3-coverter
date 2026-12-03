#%%
import annoray as ar
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta, timezone
from numpy.typing import NDArray
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import curve_fit

#%%
FloatArray = NDArray[np.float64]
IntArray = NDArray[np.intp]

def NormalizeData(arr: FloatArray) -> FloatArray:
    """Min-max scale `arr` to [0, 1], ignoring NaNs."""
    vmin = np.nanmin(arr)
    vmax = np.nanmax(arr)
    return (arr - vmin) / (vmax - vmin)

def load_solar_spectra(
    wl_array: FloatArray | None = None, normalize: bool = True
) -> ar.DataArray:
    """Load the reference solar (air) spectrum, optionally interpolated onto `wl_array` (nm) and normalized."""
    # solar = ar.open_dataset(Path("~/locsststor/proc/ref_spectra/solar_spectra_air.nc").expanduser())
    solar = ar.open_dataset(Path("solar_spectra_air.nc").expanduser())
    da = solar["irradiance"]
    if wl_array is not None:
        da = da.interp(wavelength=wl_array)
    if normalize:
        da = da.copy(data=NormalizeData(da.values))
    return da

def load_night_spectra(
    wl_array: FloatArray | None = None, normalize: bool = True
) -> ar.DataArray:
    """Load the reference night-sky (airglow) spectrum, optionally interpolated onto `wl_array` (nm) and normalized."""
    night = ar.open_dataset(Path("~/locsststor/proc/ref_spectra/night_sky_combined_uves.nc").expanduser())
    da = night["irradiance"]
    if wl_array is not None:
        da = da.interp(wavelength=wl_array)
    if normalize:
        da = da.copy(data=NormalizeData(da.values))
    return da

def plt_at_t(tidx):
    plt.figure()
    img = da.countrate.isel(tstamp = tidx)
    img.plot()
    plt.title(f"{tidx} ; {datetime.fromtimestamp(float(img.tstamp.values), tz=timezone.utc)}")
# %%
pdir = Path("~/local_data_final/hmsao-v2/l1a_noshift/202511").expanduser()
# %%
fns = sorted(list(pdir.glob("*6300*.nc")))
# %%
ds = ar.open_mfdataset(fns)

# %%
dt = datetime(2025,11,16,14, tzinfo=timezone.utc)
tstart = dt + timedelta(hours=-.5 )
tend = dt + timedelta(hours = 1)
# %%
da = ds.sel(tstamp=slice(tstart.timestamp(), tend.timestamp()), method='nearest')
da = da.sel(wavelength = slice(629.5,631))
# %%
da.countrate.sum(dim=['za','wavelength']).plot()


# %%

solspec = load_solar_spectra(wl_array=da.wavelength.values)
# %%
plt_at_t(10)
plt_at_t(-1)
# %%
# %%

tda  = da.countrate.isel(tstamp=10, za = 500)
nda = da.countrate.isel(tstamp=-1, za = 500)
# %%
tda = NormalizeData(tda)
nda = NormalizeData(nda)
# %%
night = nda.values
twilight = tda.values
solar = solspec.values
plt.plot(twilight, label='twilight', color = 'blue')
plt.plot(night, label='night', color = 'black')
plt.plot(solar, label='solar', color = 'orange')
plt.legend()
plt.show()  
# %%


def extract_signal_combined(x, night, twilight, solar, fit_range=(20, 290)):
    """
    1. Measures instrument width (sigma) from the nighttime line.
    2. Convolves the high-res solar spectrum to match instrument resolution.
    3. Fits twilight = (continuum envelope * convolved solar) + (scaled night template).
    """
    # --- 1. Build clean empirical emission template & measure width ---
    sideband = ((x >= 10) & (x <= 80)) | ((x >= 155) & (x <= 250))
    bg_coeffs = np.polyfit(x[sideband], night[sideband], deg=1)
    night_clean = night - np.polyval(bg_coeffs, x)
    
    # Keep only the emission core (pixels 85 to 145) and normalize to unit area
    core_mask = (x >= 85) & (x <= 145)
    em_template = np.where(core_mask, np.maximum(night_clean, 0.0), 0.0)
    dx = np.abs(np.mean(np.diff(x)))
    em_template /= (np.sum(em_template) * dx)

    # Measure Gaussian sigma (in pixels) of the nighttime peak
    def gauss(xv, amp, cen, sig):
        return amp * np.exp(-0.5 * ((xv - cen) / sig) ** 2)
    
    popt_g, _ = curve_fit(
        gauss, x[core_mask], em_template[core_mask],
        p0=[np.max(em_template), x[np.argmax(em_template)], 4.0]
    )
    sigma_pixels = abs(popt_g[2])

    # --- 2. Convolve high-res solar spectrum to match instrument resolution ---
    solar_convolved = gaussian_filter1d(solar, sigma=sigma_pixels)

    # --- 3. Fit twilight across pixels 20 to 290 ---
    mask = (x >= fit_range[0]) & (x <= fit_range[1]) & np.isfinite(twilight)
    xw = x[mask]
    yw = twilight[mask]
    sw = solar_convolved[mask]
    ew = em_template[mask]
    x0 = np.mean(xw)

    def model(xv, c0, c1, c2, emission_intensity):
        d = (xv - x0) / 100.0
        continuum_envelope = c0 + c1 * d + c2 * (d ** 2)
        return continuum_envelope * sw + emission_intensity * ew

    p0 = [np.median(yw), 0.0, 0.0, 1.0]
    bounds = ([-np.inf, -np.inf, -np.inf, 0.0], [np.inf, np.inf, np.inf, np.inf])

    popt, pcov = curve_fit(model, xw, yw, p0=p0, bounds=bounds)
    c0, c1, c2, emission_intensity = popt
    emission_err = np.sqrt(np.diag(pcov))[3]

    # Reconstruct full components for plotting
    d_full = (x - x0) / 100.0
    fitted_solar_bg = (c0 + c1 * d_full + c2 * (d_full ** 2)) * solar_convolved
    fitted_emission = emission_intensity * em_template
    total_fit = fitted_solar_bg + fitted_emission

    return emission_intensity, emission_err, fitted_solar_bg, fitted_emission, total_fit

# ==============================================================================
# HOW TO RUN IT WITH YOUR ARRAYS
# ==============================================================================

# 1. Create your pixel index array (matching the 0..330 x-axis in your plot)
x = np.arange(len(twilight))

# 2. Run the fit (pass your 1D arrays: night, twilight, solar)
intensity, err, solar_bg, clean_peak, total_fit = extract_signal_combined(
    x=x,
    night=night,         # your 1D nighttime array
    twilight=twilight,   # your 1D twilight array
    solar=solar,         # your 1D solar reference array (same length as twilight)
    fit_range=(20, 290)
)

print(f"Extracted Integrated Signal: {intensity:.4f} ± {err:.4f}")

# 3. Plot the data, the fit, and the extracted emission peak
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw={'height_ratios': [3, 1]})

# Top panel: Observed vs. Fitted Components
ax1.plot(x, twilight, label="Observed Twilight", color="blue", lw=1.5)
ax1.plot(x, total_fit, label="Total Model Fit", color="red", linestyle="--", lw=1.5)
ax1.plot(x, solar_bg, label="Fitted Solar Background", color="orange", lw=1.2)
ax1.plot(x, clean_peak, label="Extracted 630.0 nm Signal", color="green", lw=1.5)
ax1.axvspan(20, 290, color="gray", alpha=0.08, label="Fit Region")
ax1.legend()
ax1.set_ylabel("Normalized Intensity")
ax1.set_title("Twilight 630.0 nm Extraction")

# Bottom panel: Fit Residuals (Data - Model)
residuals = twilight - total_fit
ax2.plot(x, residuals, color="black", lw=1)
ax2.axhline(0, color="red", linestyle=":")
ax2.set_ylabel("Residual")
ax2.set_xlabel("Pixel Index")

plt.tight_layout()
plt.show()

# %%
