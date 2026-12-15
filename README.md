# Spatiotemporal Analysis of Midwestern Seasonal Temperature Trends (1980–2025)

**EAPS 507 Final Project — Reproducible Geoscience Data Analysis**

## Scientific Question
> How have seasonal surface air temperatures changed across the Midwestern United States between 1980 and 2025, and how do warming trends vary across seasons and space?

Understanding seasonal warming across the Midwest (`36°N–49.5°N`, `80.5°W–104°W`) is critical for agriculture, energy demand, infrastructure planning, and hydrological extremes.

## Data Source
- **Dataset:** NOAA NCEI nClimGrid-Monthly (`nclimgrid_tavg.nc`, `tavg` in °C)
- **Access:** Publicly available via NOAA NCEI. See [`data/README.md`](data/README.md) for download instructions (raw `.nc` files are not committed to Git).

## Repository Structure
```text
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── README.md
├── src/
│   └── analysis_tools.py
├── tests/
│   └── test_analysis_tools.py
├── notebooks/
│   └── final_analysis.ipynb
└── figures/
```

## Setup & Execution Order
1. **Create and activate a virtual environment, then install dependencies:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. **Download the dataset** following [`data/README.md`](data/README.md):
   ```bash
   curl -L -o data/nclimgrid_tavg.nc https://www.ncei.noaa.gov/data/nclimgrid-monthly/access/nclimgrid_tavg.nc
   ```
3. **Run unit tests:**
   ```bash
   pytest -v
   ```
4. **Run the analysis notebook** (in order, top to bottom):
   ```bash
   jupyter nbconvert --to notebook --execute --inplace notebooks/final_analysis.ipynb
   ```
   Generated figures are saved to `figures/`.

## Appendix: AI Usage Disclosure
AI coding tools were used to assist with code review, refactoring suggestions, and test/documentation formatting. All scientific framing, data selection, execution, and interpretation were verified by the author.

