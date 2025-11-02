# Data Acquisition and Processing Pipeline

This directory contains Python scripts for acquiring and processing data from multiple sources.

## Overview

The data pipeline integrates four main data sources:
1. **SIPP** (Survey of Income and Program Participation) - Remote work intensity measurements
2. **IPUMS CPS** (Current Population Survey) - Main analysis sample with earnings
3. **IPUMS ATUS** (American Time Use Survey) - Pre-2022 telework validation
4. **O*NET** - Occupation-level teleworkability scores
5. **FRED** - Labor market tightness (θ = vacancies/unemployment)

**Output**: 73GB of processed data ready for estimation

---

## Scripts

### SIPP Processing

**[sipp_acquire.py](sipp_acquire.py)**
- Downloads SIPP microdata from Census Bureau (2018-2024)
- Output: `data/raw/sipp/` (not included in repo)

**[sipp_process.py](sipp_process.py)**
- Main-job picker across up to 7 jobs per person-month
- Computes remote work metrics:
  - `p_remote_day_year`: Remote work intensity (0.0-1.0)
  - Classification: full remote, hybrid, in-person
- Aggregates to person-year with two weighting schemes:
  - **Weight A**: Cross-sectional (WPFINWGT)
  - **Weight B**: Worked-mass (WPFINWGT × days × hours)
- Output: `data/processed/sipp/sipp_py_{A,B}.csv.gz` (131MB)

### IPUMS Processing

**[ipums_acquire.py](ipums_acquire.py)**
- Downloads three IPUMS extracts:
  - **ACS**: Demographics and geography
  - **ATUS**: Time allocation, telework (pre-2022)
  - **CPS**: Main estimation sample
- Requires IPUMS account and extract definitions
- Output: `data/raw/ipums/` (not included in repo)

**[ipums_process.py](ipums_process.py)**
- Harmonizes variables across datasets:
  - Education categories
  - Occupation codes (to SOC)
  - Geography (PUMA to CBSA)
  - Age groups
- Creates consistent panel structure
- Output: `data/processed/{cps,atus,acs}/` (65GB for CPS)

### Auxiliary Data

**[get_fred_q_theta.py](get_fred_q_theta.py)**
- Downloads quarterly labor market tightness from FRED API
- Computes θ = vacancies / unemployment
- Output: `data/aux/fred_q_theta.csv`

### Pre-Estimation Processing

**[preestimation_from_sipp.py](preestimation_from_sipp.py)**
- Prepares estimation-ready datasets
- Merges processed sources
- Creates simulation scaffolding
- Output: `data/processed/empirical/`

**[build_matching_function_estimation_data.py](build_matching_function_estimation_data.py)**
- Constructs data for matching function estimation
- Links job characteristics to worker outcomes

---

## Data Flow

```
Raw Data Sources
├── SIPP (Census)
├── IPUMS (CPS, ATUS, ACS)
├── O*NET (DOL)
└── FRED (Fed)
        ↓
Acquisition Scripts
├── sipp_acquire.py
├── ipums_acquire.py
└── get_fred_q_theta.py
        ↓
Processing Scripts
├── sipp_process.py
├── ipums_process.py
└── preestimation_from_sipp.py
        ↓
Processed Data (73GB)
├── data/processed/sipp/
├── data/processed/cps/
├── data/processed/atus/
├── data/processed/empirical/
└── data/aux/
        ↓
Statistical Matching
(see ../empirical/stat_matching/)
        ↓
Estimation-Ready Data
└── simulation_scaffolding_all_years.feather
```

---

## Key Outputs

| File | Size | Description |
|------|------|-------------|
| `data/processed/sipp/sipp_py_B.csv.gz` | 131MB | SIPP person-year with remote work intensity |
| `data/processed/cps/cps_processed.csv` | 65GB | CPS with imputed ALPHA values |
| `data/processed/empirical/simulation_scaffolding_all_years.feather` | 5.3GB | Estimation-ready simulation data |
| `data/aux/fred_q_theta.csv` | <1MB | Quarterly labor market tightness |

---

## Running the Pipeline

### Prerequisites

```bash
pip install -r ../../requirements/python_requirements.txt
```

Key packages:
- `polars` - Fast data processing
- `pandas` - Data manipulation
- `pyarrow` - Arrow/Feather format
- `requests` - API calls

### Full Pipeline (from scratch)

⚠️ **Not necessary** - Processed data is already included!

```bash
# 1. Acquire data (requires accounts/API keys)
python sipp_acquire.py
python ipums_acquire.py

# 2. Process data
python sipp_process.py
python ipums_process.py

# 3. Get auxiliary data
python get_fred_q_theta.py

# 4. Prepare for estimation
python preestimation_from_sipp.py
```

### Using Existing Processed Data

Just load the files directly:

```python
import polars as pl

# Load SIPP person-year
sipp = pl.read_csv("../../data/processed/sipp/sipp_py_B.csv.gz")

# Load CPS (large file)
cps = pl.scan_csv("../../data/processed/cps/cps_processed.csv")
```

---

## Data Harmonization

### Education Categories

```python
# Harmonized to 4 categories:
# 1. Less than high school
# 2. High school
# 3. Some college
# 4. College or more
```

### Occupation Codes

```python
# All converted to SOC 2018:
# CPS OCC2010 → SOC via crosswalk
# SIPP → SOC via native codes
# O*NET → SOC (native)
```

### Geography

```python
# CPS PUMA → CBSA mapping
# Links workers to metro areas
# Uses ACS PUMA-to-CBSA crosswalk
```

---

## Data Quality Checks

Each script includes validation:
1. **Completeness**: Check for missing values in key variables
2. **Consistency**: Verify variable ranges and distributions
3. **Longitudinal**: Check panel structure (for SIPP)
4. **Crosswalks**: Validate occupation/geography mappings

---

## Troubleshooting

**Issue**: Out of memory when processing CPS
**Solution**: Use `polars.scan_csv()` for lazy loading

**Issue**: Missing IPUMS data
**Solution**: Processed data is included - no need to re-download

**Issue**: FRED API key error
**Solution**: Set environment variable `FRED_API_KEY`

---

**For more details**: See [../../docs/technical/EMPIRICAL_PIPELINE.md](../../docs/technical/EMPIRICAL_PIPELINE.md)
