# Data Access Instructions

This project uses the **NOAA NCEI nClimGrid-Monthly** gridded surface air temperature dataset (`nclimgrid_tavg.nc`), which is publicly available without an API key or account.

## Dataset Details
- **Product:** NOAA NCEI nClimGrid-Monthly (v1.0)
- **Variable:** `tavg` — Monthly mean near-surface air temperature (°C)
- **Spatial Coverage:** Contiguous United States (CONUS), ~5 km (0.0417°) grid
- **Temporal Coverage:** 1895–present (analyzed window: 1980–2025)
- **Source Portal:** https://www.ncei.noaa.gov/data/nclimgrid-monthly/access/

## Download Instructions
Run the following command from the repository root to download `nclimgrid_tavg.nc` into `data/`:

```bash
curl -L -o data/nclimgrid_tavg.nc https://www.ncei.noaa.gov/data/nclimgrid-monthly/access/nclimgrid_tavg.nc
```

> **Note:** Raw `.nc` files are excluded from Git via `.gitignore` to keep the repository lightweight.
