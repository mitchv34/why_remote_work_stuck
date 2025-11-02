# Empirical Pipeline Documentation

## Overview

This document describes the complete empirical data processing pipeline for the "Searching for Flexibility" project. **All steps have already been executed and results are included in this repository.**

## Pipeline Stages

### Stage 1: Data Acquisition

#### SIPP (Survey of Income and Program Participation)
**Script:** `src/data/sipp_acquire.py`

Downloads SIPP microdata from Census Bureau covering 2018-2024.

**Output:** `data/raw/sipp/` (not included - only processed files included)

#### IPUMS Data (ACS, ATUS, CPS)
**Script:** `src/data/ipums_acquire.py`

Downloads three IPUMS data extracts:
- ACS (American Community Survey): Demographics and geography
- ATUS (American Time Use Survey): Time allocation, pre-2022 telework
- CPS (Current Population Survey): Main estimation sample

**Output:** `data/raw/ipums/` (not included - only processed files included)

#### FRED Data
**Script:** `src/data/get_fred_q_theta.py`

Downloads quarterly labor market tightness (θ = vacancies/unemployment).

**Output:** `data/aux/fred_q_theta.csv` ✓ Included

---

### Stage 2: Data Processing

#### SIPP Processing
**Script:** `src/data/sipp_process.py`

**Key Operations:**
1. Main-job picker across up to 7 jobs per person-month
2. Compute remote work metrics:
   - `p_remote_day_year`: Remote work intensity (0.0-1.0)
   - Classification flags: full remote, hybrid, in-person
3. Aggregate to person-year with two weight schemes:
   - **A**: Cross-sectional (WPFINWGT)
   - **B**: Worked-mass (WPFINWGT × days × hours)

**Outputs:**
- `data/processed/sipp/sipp_pm.csv.gz` - Person-month level (81MB) ✓
- `data/processed/sipp/sipp_py_A.csv.gz` - Person-year, cross-sectional (6.6MB) ✓
- `data/processed/sipp/sipp_py_B.csv.gz` - Person-year, worked-mass (6.9MB) ✓
- `data/processed/sipp/sipp_education_harmonized.csv` - With harmonized education (37MB) ✓

#### IPUMS Processing
**Script:** `src/data/ipums_process.py`

**Unified processor for ACS, ATUS, CPS using config-driven crosswalks.**

**ATUS Processing:**
- Aggregate microdata to CPSIDP+YEAR
- Calculate time spent on remote work
- Create linkage file for pre-2022 CPS

**ACS Processing:**
- Industry cleanup and standardization
- SOC occupation groupings
- Teleworkability score assignment (from O*NET)
- PUMA → CBSA geographic mapping
- State and census division assignment

**CPS Processing:**
- Keep all rows for all years (2013-2025)
- Left-join ATUS linkage for pre-2022 telework imputation
- Industry mapping and harmonization
- Occupation (OCC) → SOC mapping
- Teleworkability assignment
- Post-2022: Observed telework directly from CPS supplement

**Configuration:** `src/data/config.yml`

**Outputs:**
- `data/processed/cps/cps_processed.csv` - Full processed CPS (65GB) ✓
- `data/processed/atus_link.csv` - ATUS linkage file (2.8MB) ✓
- Multiple CPS variants with different samples ✓

---

### Stage 3: Statistical Matching & Imputation

#### SIPP-CPS Alpha Imputation
**Script:** `src/empirical/stat_matching/impute_remote_work_match.py`

**Methodology: Conservative Yearly Averaging**

1. Load SIPP employed sample with `p_remote_day_year`
2. Conservative classification (0.0/1.0 thresholds)
3. Calculate yearly mean remote work fraction
4. Assign uniform ALPHA to all CPS workers in each year

**Key Feature:** Uniform within-year ALPHA assignment ensures consistency.

**Alternative Methods (also included):**
- `impute_alpha_lightgbm.py` - Machine learning approach
- `impute_alpha_lightgbm_enhanced.py` - Enhanced ML with more features

#### Variable Harmonization
**Scripts in:** `src/empirical/stat_matching/`

- `harmonize_variables.py` - Main harmonization
- `harmonize_age_sex.py` - Age and sex variables
- `harmonize_education.py` - Education coding

**Purpose:** Ensure consistent definitions between SIPP and CPS for matching.

**Outputs:**
- `data/processed/cps/cps_complete_with_imputed_alpha.csv` ✓
- `data/processed/harmonized/` - Harmonized datasets (2.9GB) ✓

---

### Stage 4: Moments Estimation

#### Stata Implementation
**Primary Script:** `src/empirical/moments_estimation_final.do`

**Pipeline Steps:**
1. Load CPS with observed telework (post-2022)
2. Load CPS with ATUS-imputed telework (pre-2022)
3. Load SIPP cell measures
4. Compute moments by year:
   - Employment rates
   - Wage distributions
   - Remote work shares
   - Occupation distributions
   - Demographic compositions

**Outputs:**
- `data/processed/empirical/moments_post2022_observed_by_year.csv` ✓
- `data/processed/empirical/moments_post2022_imputed_by_year.csv` ✓
- `data/processed/empirical/moments_pre2022_by_year.csv` ✓
- `data/processed/empirical/moments_combined_pre_post.csv` ✓

**Input Files:**
- `data/processed/empirical/cps_mi_ready.dta` ✓
- `data/processed/empirical/atus_cell_measures.dta` ✓
- `data/processed/empirical/sipp_cell_measures.dta` ✓
- `data/processed/empirical/bridge_lambda.dta` ✓

#### Julia Implementation
**Script:** `src/empirical/data_moments_lean.jl`

Faster implementation for iterative work. Uses Arrow format for efficient I/O.

**Variants:**
- `data_moments_core.jl` - Core functions
- `data_moments_clean.jl` - Clean implementation
- `data_moments_plots.jl` - Visualization
- `data_moments_tables.jl` - Table generation

---

### Stage 5: Empirical Analysis

#### WFH Wage Facts
**Location:** `src/empirical/wfh_wage_facts_cps/`

**Main Analysis:**
- `03_reg_wage_wfh_binary.do` - Binary WFH wage premium
- `04_reg_wage_wfh_telework.do` - Telework intensity regressions
- `05_robustness_checks.do` - Robustness analysis

**Key Findings:**
- Wage-WFH relationship
- Heterogeneity by skill, occupation, industry
- Role of teleworkability

---

### Stage 6: Estimation Inputs

#### Simulation Scaffolding
**Files:** `data/processed/simulation_scaffolding_YYYY.feather`

Pre-computed scaffolding for structural model estimation:
- Worker characteristics
- Firm types
- Match probabilities
- Wage offers

**Years:** 2018-2024 (plus combined file)

**Format:** Feather (fast Julia/Python I/O)

#### PSI Distributions
**Files:** `data/processed/psi_distribution_YYYY.csv`

Distribution of preference parameters by year.

---

## Key Variables

### ALPHA
**Definition:** Remote work intensity (0.0 = fully in-person, 1.0 = fully remote)

**Source:** 
- Post-2022: Directly observed in CPS
- Pre-2022: Imputed from ATUS or SIPP
- SIPP: Computed from `p_remote_day_year`

**Usage:** Central to structural model matching

### Teleworkability
**Definition:** Occupation-based remote work feasibility (O*NET)

**Source:** `data/onet_data/`

**Mapping:** OCC → SOC → Teleworkability score

### Moments
**Definition:** Target statistics for structural estimation

**Categories:**
- Employment rates
- Wage distributions (by remote work, occupation, skill)
- Remote work adoption rates
- Job-finding rates
- Match quality distributions

---

## Data Quality Checks

All processing scripts include extensive validation:

1. **Sample sizes:** Check for sufficient observations
2. **Missing values:** Document and handle missingness
3. **Weight consistency:** Verify survey weights sum correctly
4. **Temporal coverage:** Ensure all years present
5. **Variable ranges:** Check for outliers and implausible values
6. **Cross-dataset consistency:** Verify harmonization worked

---

## Reproducibility

**Current State:** All outputs are already generated and included.

**To Regenerate (if needed):**

```bash
# Stage 1: Acquisition (requires API keys)
python src/data/ipums_acquire.py
python src/data/sipp_acquire.py
python src/data/get_fred_q_theta.py

# Stage 2: Processing
python src/data/sipp_process.py
python src/data/ipums_process.py

# Stage 3: Statistical Matching
python src/empirical/stat_matching/impute_remote_work_match.py

# Stage 4: Moments
stata -b do src/empirical/moments_estimation_final.do

# Stage 5: WFH Analysis
cd src/empirical/wfh_wage_facts_cps
stata -b do 01_run_cps.do
```

**Note:** Total processing time ~4-6 hours on HPC cluster.

---

## File Naming Conventions

- `*_processed.csv` - Cleaned data, ready for analysis
- `*_mi_ready.dta` - Stata format, ready for moment imputation
- `*_by_year.csv` - Time series of statistics
- `*_combined_*.csv` - Merged across time periods
- `*.feather` - Arrow format for fast Julia/Python I/O
- `*.csv.gz` - Compressed CSV for large files

---

## Contact

Questions about the empirical pipeline: Mitchell Valdes-Bobes

**Last Updated:** 2025-02-12
