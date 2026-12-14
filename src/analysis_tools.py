"""Reusable xarray analysis and validation tools for Midwestern seasonal temperature trends."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import xarray as xr
from scipy import stats

VALID_SEASONS = ("DJF", "MAM", "JJA", "SON")


def _normalize_longitude(ds: xr.Dataset | xr.DataArray) -> xr.Dataset | xr.DataArray:
    """Convert 0..360 longitude coordinates to -180..180 and sort if needed."""
    if "lon" in ds.coords and float(ds.lon.max()) > 180.0:
        lon_wrapped = ((ds.lon + 180.0) % 360.0) - 180.0
        ds = ds.assign_coords(lon=lon_wrapped).sortby("lon")
    return ds


def validate_temperature_dataset(
    ds: xr.Dataset,
    var_name: str = "tavg",
    lat_bounds: Tuple[float, float] = (36.0, 49.5),
    lon_bounds: Tuple[float, float] = (-104.0, -80.5),
) -> dict:
    """Run automated pre-analysis checks on a gridded temperature dataset.

    Checks performed:
        1. Coordinate presence, monotonic ordering, and overlap with study bounds.
        2. Unit consistency (Celsius metadata and physically plausible range -60 to 60 degC).
        3. Non-empty meteorological seasonal groupings (DJF, MAM, JJA, SON).

    Parameters
    ----------
    ds : xr.Dataset
        Input temperature dataset with coordinates ``time``, ``lat``, ``lon``.
    var_name : str, default "tavg"
        Name of the temperature variable to inspect.
    lat_bounds : tuple of float, default (36.0, 49.5)
        Minimum and maximum latitude (degrees North).
    lon_bounds : tuple of float, default (-104.0, -80.5)
        Minimum and maximum longitude (degrees East).

    Returns
    -------
    dict
        Summary of dataset dimensions, coordinate ranges, missing fraction, and check status.

    Raises
    ------
    ValueError
        If any validation check fails.
    """
    if var_name not in ds.data_vars:
        raise ValueError(f"Variable '{var_name}' not found in dataset.")

    ds = _normalize_longitude(ds)
    da = ds[var_name]

    # Check 1: Required coordinates, monotonic ordering, and domain overlap
    for coord in ("time", "lat", "lon"):
        if coord not in da.coords or da.sizes.get(coord, 0) == 0:
            raise ValueError(f"Missing or empty required coordinate '{coord}'.")

    if not (da.indexes["lat"].is_monotonic_increasing or da.indexes["lat"].is_monotonic_decreasing):
        raise ValueError("Latitude coordinate is not monotonically ordered.")
    if not da.indexes["lon"].is_monotonic_increasing:
        raise ValueError("Longitude coordinate is not monotonically increasing.")

    lat_min, lat_max = float(da.lat.min()), float(da.lat.max())
    lon_min, lon_max = float(da.lon.min()), float(da.lon.max())
    if lat_max < lat_bounds[0] or lat_min > lat_bounds[1]:
        raise ValueError(f"Dataset latitude [{lat_min}, {lat_max}] does not cover {lat_bounds}.")
    if lon_max < lon_bounds[0] or lon_min > lon_bounds[1]:
        raise ValueError(f"Dataset longitude [{lon_min}, {lon_max}] does not cover {lon_bounds}.")

    # Check 2: Unit consistency (Celsius) and physical range
    units = str(da.attrs.get("units", "")).strip().lower()
    valid_c_units = (
        "c",
        "degc",
        "deg_c",
        "degree_c",
        "degrees_c",
        "celsius",
        "degree_celsius",
        "degrees_celsius",
        "degrees celsius",
        "°c",
    )
    if units and units not in valid_c_units:
        raise ValueError(f"Expected temperature units in Celsius, got '{da.attrs.get('units')}'.")

    # Subset to Midwest domain for range/missing inspection to keep memory usage low
    lat_slice = slice(lat_bounds[0], lat_bounds[1]) if da.indexes["lat"].is_monotonic_increasing else slice(lat_bounds[1], lat_bounds[0])
    sample = da.sel(lat=lat_slice, lon=slice(lon_bounds[0], lon_bounds[1]))
    vals = sample.values
    finite_mask = np.isfinite(vals)
    if not np.any(finite_mask):
        raise ValueError("No finite temperature values found in the study domain.")

    min_val = float(np.nanmin(vals))
    max_val = float(np.nanmax(vals))
    if min_val < -60.0 or max_val > 60.0:
        raise ValueError(f"Temperature range [{min_val:.2f}, {max_val:.2f}] °C outside physical bounds [-60, 60].")

    # Check 3: Non-empty meteorological seasonal groupings
    seasons_present = set(np.unique(da["time"].dt.season.values))
    missing_seasons = set(VALID_SEASONS) - seasons_present
    if missing_seasons:
        raise ValueError(f"Missing meteorological seasons in time coordinate: {sorted(missing_seasons)}.")

    return {
        "dims": dict(da.sizes),
        "time_range": (str(da.time.min().values)[:10], str(da.time.max().values)[:10]),
        "lat_range": (lat_min, lat_max),
        "lon_range": (lon_min, lon_max),
        "units": da.attrs.get("units", "degC"),
        "midwest_missing_fraction": float(1.0 - np.mean(finite_mask)),
        "midwest_min_c": min_val,
        "midwest_max_c": max_val,
        "checks_passed": True,
    }


def subset_midwest_season(
    ds: xr.Dataset,
    var_name: str = "tavg",
    season: str = "DJF",
    start_year: int = 1980,
    end_year: int = 2025,
    lat_bounds: Tuple[float, float] = (36.0, 49.5),
    lon_bounds: Tuple[float, float] = (-104.0, -80.5),
) -> xr.DataArray:
    """Subset temperature data to the Midwest domain and compute seasonal means.

    For DJF, December of year ``t`` is grouped with January and February of year ``t + 1``
    so each winter is indexed by its January/February year.

    Parameters
    ----------
    ds : xr.Dataset
        Input gridded temperature dataset.
    var_name : str, default "tavg"
        Temperature variable name.
    season : {"DJF", "MAM", "JJA", "SON"}
        Three-letter meteorological season code.
    start_year : int, default 1980
        First seasonal year to include.
    end_year : int, default 2025
        Last seasonal year to include.
    lat_bounds : tuple of float, default (36.0, 49.5)
        (min_lat, max_lat) in degrees North.
    lon_bounds : tuple of float, default (-104.0, -80.5)
        (min_lon, max_lon) in degrees East.

    Returns
    -------
    xr.DataArray
        Seasonal mean temperature (°C) with dimensions ``(year, lat, lon)``.

    Raises
    ------
    ValueError
        If ``season`` is invalid or coordinate/year bounds are reversed.
    """
    if season not in VALID_SEASONS:
        raise ValueError(f"Invalid season '{season}'. Must be one of {VALID_SEASONS}.")
    if lat_bounds[0] >= lat_bounds[1]:
        raise ValueError(f"Invalid lat_bounds {lat_bounds}: min must be less than max.")
    if lon_bounds[0] >= lon_bounds[1]:
        raise ValueError(f"Invalid lon_bounds {lon_bounds}: min must be less than max.")
    if start_year > end_year:
        raise ValueError(f"Invalid year range: start_year ({start_year}) > end_year ({end_year}).")
    if var_name not in ds.data_vars:
        raise ValueError(f"Variable '{var_name}' not found in dataset.")

    ds_norm = _normalize_longitude(ds)
    da = ds_norm[var_name]

    # Sort lat ascending so slicing and downstream plotting behave consistently
    if da.indexes["lat"].is_monotonic_decreasing:
        da = da.sortby("lat")

    # Subset spatially and include Dec of (start_year - 1) for DJF continuity
    da_sub = da.sel(
        lat=slice(lat_bounds[0], lat_bounds[1]),
        lon=slice(lon_bounds[0], lon_bounds[1]),
        time=slice(f"{start_year - 1}-12-01", f"{end_year}-12-31"),
    )

    if da_sub.sizes.get("lat", 0) == 0 or da_sub.sizes.get("lon", 0) == 0:
        raise ValueError("Spatial subset produced an empty grid.")

    # Assign meteorological season-year (Dec -> year + 1)
    season_year = da_sub["time"].dt.year + (da_sub["time"].dt.month == 12).astype(int)
    da_sub = da_sub.assign_coords(season_year=season_year)

    # Filter to target season and requested year window, then average months per season
    mask_season = (da_sub["time"].dt.season == season) & (
        (da_sub["season_year"] >= start_year) & (da_sub["season_year"] <= end_year)
    )
    da_season = da_sub.where(mask_season, drop=True)
    if da_season.sizes.get("time", 0) == 0:
        raise ValueError(f"No data found for season '{season}' in {start_year}-{end_year}.")

    seasonal_mean = da_season.groupby("season_year").mean(dim="time", skipna=True)
    seasonal_mean = seasonal_mean.rename({"season_year": "year"})
    seasonal_mean.name = var_name
    seasonal_mean.attrs = {
        **da.attrs,
        "season": season,
        "units": "degC",
    }
    return seasonal_mean


def compute_seasonal_anomalies(
    da: xr.DataArray,
    baseline_start: int = 1981,
    baseline_end: int = 2010,
) -> xr.DataArray:
    """Compute seasonal temperature anomalies (°C) relative to a baseline climatology.

    Parameters
    ----------
    da : xr.DataArray
        Seasonal mean temperature array with a ``year`` dimension.
    baseline_start : int, default 1981
        First year of the baseline climatology period.
    baseline_end : int, default 2010
        Last year of the baseline climatology period.

    Returns
    -------
    xr.DataArray
        Temperature anomalies (°C) with the same shape as ``da``.

    Raises
    ------
    ValueError
        If ``year`` dimension is missing or baseline bounds are invalid/empty.
    """
    if "year" not in da.dims:
        raise ValueError("Input DataArray must have a 'year' dimension.")
    if baseline_start > baseline_end:
        raise ValueError(f"Invalid baseline range: {baseline_start} > {baseline_end}.")

    baseline = da.sel(year=slice(baseline_start, baseline_end))
    if baseline.sizes.get("year", 0) == 0:
        raise ValueError(f"No data found in baseline window {baseline_start}-{baseline_end}.")

    climatology = baseline.mean(dim="year", skipna=True)
    anomalies = da - climatology
    anomalies.name = f"{da.name or 'tavg'}_anomaly"
    anomalies.attrs = {
        **da.attrs,
        "units": "degC",
        "baseline": f"{baseline_start}-{baseline_end}",
    }
    return anomalies


def compute_decadal_trend(
    da: xr.DataArray,
    time_dim: str = "year",
    alpha: float = 0.05,
) -> xr.Dataset:
    """Compute vectorized ordinary least squares (OLS) decadal linear trends.

    Estimates slope (°C/decade), intercept, and two-sided p-value for H0: slope = 0
    across all non-time dimensions simultaneously.

    Parameters
    ----------
    da : xr.DataArray
        Input temperature or anomaly array containing ``time_dim``.
    time_dim : str, default "year"
        Name of the time/year coordinate dimension.
    alpha : float, default 0.05
        Significance level for flagging ``significant`` grid cells.

    Returns
    -------
    xr.Dataset
        Dataset with variables ``slope`` (°C/decade), ``intercept`` (°C),
        ``p_value``, and ``significant`` (bool).

    Raises
    ------
    ValueError
        If ``time_dim`` is missing or has fewer than 3 time steps.
    """
    if time_dim not in da.dims:
        raise ValueError(f"Dimension '{time_dim}' not found in DataArray.")
    if da.sizes[time_dim] < 3:
        raise ValueError(f"Need at least 3 points along '{time_dim}' to fit a trend.")

    # Move time_dim to axis 0 for vectorized OLS
    other_dims = [d for d in da.dims if d != time_dim]
    da_ordered = da.transpose(time_dim, *other_dims)

    x = da_ordered[time_dim].values.astype(float)
    y = da_ordered.values.astype(float)
    n_time = x.shape[0]
    spatial_shape = y.shape[1:]
    y_flat = y.reshape(n_time, -1)

    valid = np.isfinite(y_flat)
    n_valid = valid.sum(axis=0)

    # Broadcast x across spatial columns and mask missing entries
    x_mat = np.where(valid, x[:, None], np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        # Avoid RuntimeWarning on all-NaN ocean/outside-CONUS grid cells
        sum_x = np.nansum(x_mat, axis=0)
        sum_y = np.nansum(y_flat, axis=0)
        x_mean = np.where(n_valid > 0, sum_x / n_valid, np.nan)
        y_mean = np.where(n_valid > 0, sum_y / n_valid, np.nan)

        dx = x_mat - x_mean
        dy = y_flat - y_mean
        sxx = np.nansum(dx * dx, axis=0)
        sxy = np.nansum(dx * dy, axis=0)
        syy = np.nansum(dy * dy, axis=0)

    with np.errstate(divide="ignore", invalid="ignore"):
        slope_yr = np.where((n_valid >= 3) & (sxx > 0), sxy / sxx, np.nan)
        intercept = y_mean - slope_yr * x_mean

        sse = np.maximum(syy - slope_yr * sxy, 0.0)
        df = n_valid - 2
        se_slope = np.where((df > 0) & (sxx > 0), np.sqrt((sse / df) / sxx), np.nan)
        t_stat = np.where(
            se_slope > 0,
            slope_yr / se_slope,
            np.where(slope_yr != 0, np.inf, 0.0),
        )
        p_val = np.where(
            (n_valid >= 3) & (sxx > 0),
            np.where(np.isinf(t_stat), 0.0, 2.0 * stats.t.sf(np.abs(t_stat), df=df)),
            np.nan,
        )

    slope_decade = (slope_yr * 10.0).reshape(spatial_shape)
    intercept_out = intercept.reshape(spatial_shape)
    p_val_out = p_val.reshape(spatial_shape)
    sig_out = (p_val_out < alpha) & np.isfinite(p_val_out)

    coords = {d: da_ordered.coords[d] for d in other_dims}
    return xr.Dataset(
        data_vars={
            "slope": (other_dims, slope_decade, {"units": "degC/decade", "long_name": "Decadal linear trend"}),
            "intercept": (other_dims, intercept_out, {"units": "degC", "long_name": "OLS intercept"}),
            "p_value": (other_dims, p_val_out, {"long_name": "Two-sided p-value for H0: slope=0"}),
            "significant": (other_dims, sig_out, {"long_name": f"Statistically significant at alpha={alpha}"}),
        },
        coords=coords,
    )
