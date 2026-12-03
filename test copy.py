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

def load_and_plot_at_t(tidx, ds):
    plt.figure()
    if isinstance(tidx, datetime):
        img = ds.countrate.sel(tstamp=float(tidx.timestamp()), method='nearest')
    else:
        img = ds.countrate.isel(tstamp = tidx)
    img.plot()
    plt.title(f"{tidx} ; {datetime.fromtimestamp(float(img.tstamp.values), tz=timezone.utc)}")
    return img
# %%
pdir = Path("~/local_data/hmsao-v2/l1c").expanduser()
# %%
fns = sorted(list(pdir.glob("*6300*.nc")))
# %%
ds = ar.open_mfdataset(fns)

# %%
ddt = datetime(2025,11,16,12, tzinfo=timezone.utc)
tdt = datetime(2025,11,16,13,40, tzinfo=timezone.utc)
ndt = datetime(2025,11,16,15, tzinfo=timezone.utc)

# %%
ds = ds.sel(wavelength = slice(629.5,631))

solspec = load_solar_spectra(wl_array=ds.wavelength.values)
# %%
dda = load_and_plot_at_t(ddt, ds)
nda = load_and_plot_at_t(ndt, ds)
tda = load_and_plot_at_t(tdt, ds)
# %%
# %%
dda = dda.isel(za = 500)
tda  = tda.isel(za = 500)
nda = nda.isel(za = 500)
# %%
tda = NormalizeData(tda)
nda = NormalizeData(nda)
dda = NormalizeData(dda)
# %%

night = nda.values
twilight = tda.values
solar = solspec.values
day = dda.values
plt.plot(twilight, label='twilight', color = 'blue')
# plt.plot(night, label='night', color = 'black')
plt.plot(solar, label='solar', color = 'orange')
plt.plot(day, label='day', color = 'red')
plt.legend()
plt.show()  
# %%
import numpy as np
from scipy.optimize import curve_fit


def extract_physical_signal(wl, night, day, twilight, fit_range=(629.55, 629.95)):
    """
    Extracts the 630.0 nm integrated emission intensity directly in physical units.
    
    Parameters
    ----------
    wl : 1D array
        Wavelength axis in nm (e.g., 629.5 to 630.0 nm).
    night : 1D array
        Nighttime spectrum (any units; used only for line shape).
    day : 1D array
        Same-day daytime spectrum (any units; used only for solar background shape).
    twilight : 1D array
        Un-normalized twilight spectrum in physical units (e.g., ADU/s/nm or R/nm).
    fit_range : tuple (wl_min, wl_max)
        Wavelength range in nm to include in the fit (defaults to full clean range).
        
    Returns
    -------
    integrated_intensity : float
        Total integrated line brightness (e.g., ADU/s or Rayleighs).
    intensity_err : float
        1-sigma fit uncertainty in the same integrated units.
    fitted_day_bg : 1D array
        Fitted solar background in the same spectral units as `twilight`.
    fitted_emission : 1D array
        Extracted pure 630.0 nm emission line in the same spectral units as `twilight`.
    total_fit : 1D array
        Combined model fit in the same spectral units as `twilight`.
    """
    # Ensure wavelength is sorted ascending for integration
    sort_idx = np.argsort(wl)
    wl_s = wl[sort_idx]
    night_s = night[sort_idx]
    day_s = day[sort_idx]
    twi_s = twilight[sort_idx]

    # --- 1. Build clean empirical emission template normalized to unit wavelength integral ---
    # Continuum sidebands away from the 630.03 nm peak
    sideband = ((wl_s >= 629.55) & (wl_s <= 629.85)) | ((wl_s >= 630.20) & (wl_s <= 630.70))
    bg_coeffs = np.polyfit(wl_s[sideband], night_s[sideband], deg=1)
    night_clean = night_s - np.polyval(bg_coeffs, wl_s)
    
    # Keep only the emission core around 630.03 nm (629.90 to 630.18 nm)
    core_mask = (wl_s >= 629.90) & (wl_s <= 630.18)
    em_template = np.where(core_mask, np.maximum(night_clean, 0.0), 0.0)
    
    # Normalize so integral(em_template * d_wl) = 1 [units: 1/nm]
    area = np.trapezoid(em_template, wl_s)
    em_template /= area

    # --- 2. Fit raw `twilight` using `day` + `em_template` ---
    mask = (wl_s >= fit_range[0]) & (wl_s <= fit_range[1]) & np.isfinite(twi_s) & np.isfinite(day_s)
    w_fit = wl_s[mask]
    y_fit = twi_s[mask]
    d_fit = day_s[mask]
    e_fit = em_template[mask]
    w0 = np.mean(w_fit)

    # Model: linear color tilt * day + offset + integrated_intensity * em_template
    def model(w, scale, tilt, offset, integrated_intensity):
        dw = w - w0
        solar_bg = (scale + tilt * dw) * d_fit + offset
        return solar_bg + integrated_intensity * e_fit

    # Smart initial guesses scaled to the actual physical amplitude of `twilight`
    scale_guess = np.nanmedian(y_fit) / max(np.nanmedian(d_fit), 1e-12)
    peak_excess = max(np.nanmax(y_fit - scale_guess * d_fit), 0.0)
    int_guess = peak_excess / max(np.max(e_fit), 1e-12)

    p0 = [scale_guess, 0.0, 0.0, int_guess]
    bounds = ([0.0, -np.inf, -np.inf, 0.0], [np.inf, np.inf, np.inf, np.inf])

    popt, pcov = curve_fit(model, w_fit, y_fit, p0=p0, bounds=bounds)
    scale, tilt, offset, integrated_intensity = popt
    intensity_err = np.sqrt(np.diag(pcov))[3]

    # Reconstruct full components in original physical units
    dw_full = wl_s - w0
    fitted_day_bg = (scale + tilt * dw_full) * day_s + offset
    fitted_emission = integrated_intensity * em_template
    total_fit = fitted_day_bg + fitted_emission

    return integrated_intensity, intensity_err, fitted_day_bg, fitted_emission, total_fit




# %%
intensity, intensity_err, fitted_day_bg, fitted_emission, total_fit = extract_physical_signal(
    wl=dda.wavelength.values,
    night=night,
    day=day,
    twilight=twilight
)
# %%
plt.plot(twilight, label='twilight', color='blue')
plt.plot(day, label='day', color='red')
plt.plot(fitted_day_bg, label='fitted day bg', color='green')
plt.plot(fitted_emission, label='fitted emission', color='purple')
plt.plot(total_fit, label='total fit', color='orange')
plt.legend()
plt.show()

# %%
# plt.plot(dda.wavelength.values, twilight, label='twilight', color='blue')
# plt.plot(dda.wavelength.values, day, label='day', color='red')
# plt.plot(dda.wavelength.values, fitted_day_bg, label='fitted day bg', color='green')
plt.plot(dda.wavelength.values, fitted_emission, label='fitted emission', color='purple')
# plt.plot(dda.wavelength.values, total_fit, label='total fit', color='orange')
plt.legend()
plt.show()
# %%
