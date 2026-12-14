"""Unit tests for src/analysis_tools.py."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from src.analysis_tools import (
    compute_decadal_trend,
    compute_seasonal_anomalies,
    subset_midwest_season,
    validate_temperature_dataset,
)


def _make_synthetic_dataset(
    start: str = "1979-12-01",
    end: str = "2025-11-30",
    lat: np.ndarray | None = None,
    lon: np.ndarray | None = None,
    slope_per_decade: float = 0.3,
) -> xr.Dataset:
    """Create a synthetic monthly (time, lat, lon) temperature Dataset in °C."""
    time = pd.date_range(start, end, freq="MS")
    if lat is None:
        lat = np.array([38.0, 42.0, 46.0])
    if lon is None:
        lon = np.array([-98.0, -90.0, -84.0])

    years = time.year.values + (time.month.values - 1) / 12.0
    seasonal_cycle = -10.0 * np.cos(2.0 * np.pi * (time.month.values - 1) / 12.0)
    base_temp = 12.0 + (slope_per_decade / 10.0) * (years - 1980.0) + seasonal_cycle

    data = np.broadcast_to(base_temp[:, None, None], (len(time), len(lat), len(lon))).copy()
    return xr.Dataset(
        data_vars={"tavg": (("time", "lat", "lon"), data, {"units": "degC"})},
        coords={"time": time, "lat": lat, "lon": lon},
    )


def test_normal_subset_and_anomalies():
    """Normal case: subsetting and anomaly calculation produce expected shape and zero-mean baseline."""
    ds = _make_synthetic_dataset(slope_per_decade=0.0)
    summary = validate_temperature_dataset(ds, var_name="tavg")
    assert summary["checks_passed"] is True

    jja = subset_midwest_season(ds, var_name="tavg", season="JJA", start_year=1980, end_year=2025)
    assert jja.dims == ("year", "lat", "lon")
    assert int(jja.year.min()) == 1980
    assert int(jja.year.max()) == 2025
    assert jja.sizes["year"] == 46

    anom = compute_seasonal_anomalies(jja, baseline_start=1981, baseline_end=2010)
    baseline_mean = float(anom.sel(year=slice(1981, 2010)).mean())
    assert np.isclose(baseline_mean, 0.0, atol=1e-10)


def test_expected_errors_invalid_inputs():
    """Error case: invalid season code or reversed coordinate bounds raise ValueError."""
    ds = _make_synthetic_dataset()

    with pytest.raises(ValueError, match="Invalid season"):
        subset_midwest_season(ds, var_name="tavg", season="XYZ")

    with pytest.raises(ValueError, match="Invalid lat_bounds"):
        subset_midwest_season(ds, var_name="tavg", season="DJF", lat_bounds=(49.5, 36.0))

    with pytest.raises(ValueError, match="Invalid lon_bounds"):
        subset_midwest_season(ds, var_name="tavg", season="DJF", lon_bounds=(-80.5, -104.0))


def test_vectorized_decadal_trend_recovery():
    """Vectorized test: recover distinct known slopes (°C/decade) across a (year, lat, lon) grid."""
    years = np.arange(1980, 2026, dtype=float)
    lat = np.array([38.0, 42.0])
    lon = np.array([-96.0, -88.0])

    # Assign 4 distinct linear warming rates (°C/decade) to the 2x2 grid
    true_slopes = np.array([[0.20, 0.50], [-0.10, 0.80]])
    data = (years[:, None, None] - 1980.0) * (true_slopes[None, :, :] / 10.0) + 10.0

    da = xr.DataArray(
        data,
        dims=("year", "lat", "lon"),
        coords={"year": years.astype(int), "lat": lat, "lon": lon},
        name="tavg",
    )

    trend_ds = compute_decadal_trend(da, time_dim="year")
    assert trend_ds["slope"].dims == ("lat", "lon")
    np.testing.assert_allclose(trend_ds["slope"].values, true_slopes, atol=1e-10)
    assert bool(trend_ds["significant"].all()) is True
