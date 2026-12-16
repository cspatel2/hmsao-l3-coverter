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
    img = da.intensity.isel(tstamp = tidx)
    img.plot()
    plt.title(f"{tidx} ; {datetime.fromtimestamp(float(img.tstamp.values), tz=timezone.utc)}")
# %%
pdir = Path("~/local_data/hmsao-v2/l1c").expanduser()
# %%
fns = sorted(list(pdir.glob("*6300*.nc")))
print(len(fns))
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
da.intensity.sum(dim=['za','wavelength']).plot()


# %%

solspec = load_solar_spectra(wl_array=da.wavelength.values)

# %%
plt_at_t(10)
plt_at_t(-1)
#%%
plt_at_t()
# %%
# %%

tda  = da.isel(tstamp=10, za = 500)
nda = da.isel(tstamp=-1, za = 500)
# %%
twilight = tda.copy()
# twilight = twilight.assign(intensity=NormalizeData(twilight.intensity.values))
night = nda.copy()
# night = night.assign(intensity=NormalizeData(night.intensity.values))
# %%

solar = solspec.values

plt.plot(twilight.intensity.values, label='twilight', color = 'blue')
plt.plot(night.intensity.values, label='night', color = 'black')
plt.plot(solar, label='solar', color = 'orange')
plt.legend()
plt.show()  

# %%



# %%
