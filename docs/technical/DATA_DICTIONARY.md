# Data Dictionary

## Core Datasets

### CPS (Current Population Survey)

**File:** `data/processed/cps/cps_processed.csv` (65GB)
**Coverage:** 2013-2025, monthly
**Sample:** ~60,000 households/month

#### Key Variables

| Variable | Type | Description | Source |
|----------|------|-------------|--------|
| `CPSIDP` | int | Person ID | IPUMS |
| `year` | int | Calendar year | IPUMS |
| `month` | int | Month (1-12) | IPUMS |
| `WTFINL` | float | Final person weight | IPUMS |
| `AGE` | int | Age in years | IPUMS |
| `SEX` | int | Sex (1=Male, 2=Female) | IPUMS |
| `RACE` | int | Race code | IPUMS |
| `EDUC` | int | Education code | IPUMS |
| `EMPSTAT` | int | Employment status | IPUMS |
| `OCC` | int | Occupation (Census code) | IPUMS |
| `IND` | int | Industry (Census code) | IPUMS |
| `UHRSWORKT` | int | Hours worked last week | IPUMS |
| `EARNWEEK` | float | Weekly earnings | IPUMS |
| `ALPHA` | float | Remote work intensity (0-1) | Imputed |
| `telework` | int | Telework flag (post-2022 only) | CPS Supplement |
| `soc_major` | str | SOC major group | Derived |
| `teleworkability` | float | O*NET telework score | Linked |

### SIPP (Survey of Income and Program Participation)

**File:** `data/processed/sipp/sipp_py_B.csv.gz` (6.9MB, person-year)
**Coverage:** 2018-2024
**Sample:** ~30,000 households, person-month panel

#### Key Variables

| Variable | Type | Description | Derivation |
|----------|------|-------------|------------|
| `SSUID` | int | Sample unit ID | SIPP |
| `PNUM` | int | Person number | SIPP |
| `year` | int | Calendar year | SIPP |
| `p_remote_day_year` | float | Remote work days/year | Main job picker |
| `s_full_remote_year` | bool | Fully remote worker | p_remote >= 0.8 |
| `s_hybrid_year` | bool | Hybrid worker | 0.2 < p_remote < 0.8 |
| `s_inperson_year` | bool | In-person worker | p_remote <= 0.2 |
| `total_days_year` | int | Total work days | Sum over months |
| `total_hours_year` | int | Total hours worked | Sum over months |
| `avg_hourly_wage` | float | Average hourly wage | Weighted average |
| `weight_py` | float | Person-year weight | Depends on scheme |

**Weight Schemes:**
- **A (sipp_py_A.csv.gz):** Cross-sectional (WPFINWGT)
- **B (sipp_py_B.csv.gz):** Worked-mass (WPFINWGT × days × hours)

### ATUS (American Time Use Survey)

**File:** `data/processed/atus_link.csv` (2.8MB)
**Coverage:** 2013-2021
**Use:** Pre-2022 telework imputation to CPS

#### Key Variables

| Variable | Type | Description |
|----------|------|-------------|
| `CPSIDP` | int | CPS person ID (linkage key) |
| `year` | int | Survey year |
| `time_wfh` | float | Minutes working from home |
| `time_work` | float | Total work minutes |
| `wfh_share` | float | Share of work from home |

### Moments (Estimation Targets)

**File:** `data/processed/empirical/moments_combined_pre_post.csv`
**Coverage:** 2013-2024

#### Moment Categories

| Category | Variables | Description |
|----------|-----------|-------------|
| Employment | `emp_rate`, `unemp_rate` | Labor force status |
| Wages | `mean_wage`, `p10_wage`, `p50_wage`, `p90_wage` | Wage distribution |
| Remote Work | `alpha_mean`, `share_remote`, `share_hybrid` | WFH adoption |
| Occupations | `share_occ_*` | Occupation distribution |
| Demographics | `share_college`, `share_female`, `mean_age` | Composition |
| Match Quality | `job_finding_rate`, `separation_rate` | Labor market flows |

## Auxiliary Data

### O*NET Teleworkability

**File:** `data/onet_data/TASK_STATEMENTS_CLASSIFIED.csv` (2.7MB)
**Source:** O*NET Database

#### Variables

| Variable | Type | Description |
|----------|------|-------------|
| `SOC` | str | Standard Occupational Classification |
| `teleworkability` | float | Remote work feasibility (0-1) |
| `task_id` | int | Task statement ID |
| `task_text` | str | Task description |

### Geographic Crosswalks

**Files:** `data/aux/`

- `puma_to_cbsa.csv` - PUMA to CBSA mapping
- `geocorr2022_*.csv` - Geographic correspondence files
- `state_census_divisions.csv` - State to division mapping

### Occupation/Industry Crosswalks

**Files:** `data/aux/`

- `cps_occ_soc_cw.csv` - CPS occupation to SOC
- `onet_soc_xwalk.csv` - O*NET to SOC crosswalk
- `cw_ind_naics.csv` - Industry to NAICS mapping
- `occ_*_titles.csv` - Occupation title lookups

### Labor Market Data

**File:** `data/aux/fred_q_theta.csv`
**Source:** FRED (Federal Reserve Economic Data)

| Variable | Type | Description |
|----------|------|-------------|
| `date` | date | Quarter |
| `theta` | float | Labor market tightness (V/U) |
| `vacancies` | int | Job vacancies (thousands) |
| `unemployment` | int | Unemployed (thousands) |

## Simulation Inputs

### Simulation Scaffolding

**Files:** `data/processed/simulation_scaffolding_YYYY.feather`
**Format:** Arrow/Feather (fast I/O)
**Coverage:** 2018-2024, plus combined file

#### Variables

| Variable | Type | Description |
|----------|------|-------------|
| `id` | int | Individual ID |
| `year` | int | Year |
| `skill` | float | Skill level |
| `alpha_pref` | float | Preference for remote work |
| `wage_offer` | float | Wage offer |
| `firm_type` | int | Firm type (remote capability) |
| `match_prob` | float | Match probability |
| `teleworkability` | float | Occupation teleworkability |

### PSI Distributions

**Files:** `data/processed/psi_distribution_YYYY.csv`

Distribution of preference parameter ψ (psi) over remote work intensity.

| Variable | Type | Description |
|----------|------|-------------|
| `psi_bin` | float | PSI value |
| `density` | float | Probability density |
| `cumulative` | float | Cumulative probability |

## Variable Coding

### Employment Status (EMPSTAT)

| Code | Description |
|------|-------------|
| 1 | Employed, at work |
| 2 | Employed, absent |
| 3 | Unemployed |
| 4 | Not in labor force |

### Education (EDUC)

| Code | Description | Years |
|------|-------------|-------|
| 73 | Less than high school | <12 |
| 73 | High school graduate | 12 |
| 81 | Some college | 13-15 |
| 111 | Bachelor's degree | 16 |
| 123 | Master's degree | 18 |
| 125 | Doctoral degree | 20+ |

### Sex

| Code | Description |
|------|-------------|
| 1 | Male |
| 2 | Female |

### Telework (Post-2022 CPS)

| Code | Description |
|------|-------------|
| 0 | Did not work from home |
| 1 | Worked from home some days |
| 2 | Worked from home all days |

### ALPHA (Remote Work Intensity)

- **Range:** 0.0 to 1.0
- **0.0:** Fully in-person
- **0.5:** Hybrid (half time)
- **1.0:** Fully remote

**Construction:**
- Post-2022: Mapped from CPS telework supplement
- Pre-2022: Imputed from ATUS or SIPP
- SIPP: `ALPHA = p_remote_day_year`

## Sample Restrictions

### Standard Employment Sample

Applied across most analyses:

1. Age 25-64
2. Employed (EMPSTAT = 1 or 2)
3. Positive earnings
4. Positive hours worked
5. Not in military occupation
6. Valid industry and occupation codes

### Moments Estimation Sample

Additional restrictions:

1. Wage > $5/hour and < $500/hour (outliers)
2. Hours worked 1-80 per week
3. Non-missing education
4. Non-missing telework information

## Weights

### CPS Weights

- **WTFINL:** Final person weight (cross-sectional)
- Use for: Employment rates, demographics, distributions

### SIPP Weights

- **WPFINWGT:** Person-month weight
- **Scheme A:** WPFINWGT (cross-sectional)
- **Scheme B:** WPFINWGT × days × hours (worked-mass)

**Usage:**
- Scheme A: Demographics, participation rates
- Scheme B: Wage distributions, hours-weighted statistics

## Missing Data Handling

### ALPHA Imputation

- **Post-2022:** ~5% missing, imputed using occupation mean
- **Pre-2022:** ~100% imputed from ATUS or SIPP yearly average

### Earnings

- Missing weekly earnings imputed using:
  - Industry × occupation × year cells
  - Regression-based hot-deck imputation

### Teleworkability

- Missing SOC codes assigned teleworkability = 0.1 (conservative)

## File Formats

- **CSV:** Human-readable, moderate size
- **CSV.GZ:** Compressed CSV for large files
- **DTA:** Stata format for regression analysis
- **Feather:** Arrow format for fast Julia/Python I/O

## Quality Flags

Many files include quality indicators:

- `imputed_flag` - Variable was imputed
- `allocated_flag` - Value was allocated by Census
- `weight_trimmed` - Weight was trimmed for extreme values

---

**Last Updated:** 2025-02-12
**Questions:** Contact Mitchell Valdes-Bobes
