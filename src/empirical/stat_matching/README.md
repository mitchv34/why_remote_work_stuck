# Statistical Matching: SIPP-CPS Remote Work Imputation

This folder contains a simplified pipeline for imputing remote work intensity (ALPHA) from SIPP to CPS using yearly averaging.

## Approach: Conservative Yearly Averaging

The imputation uses a simple and robust yearly averaging method:

1. **Load SIPP Data**: Process SIPP employed sample with remote work information (`p_remote_day_year`)
2. **Conservative Classification**: Filter to employed workers using 0.0/1.0 thresholds for clear remote vs in-person distinction
3. **Yearly Aggregation**: Calculate mean remote work fraction by year from SIPP employed sample
4. **Uniform Assignment**: Assign the same yearly average to all CPS workers in each year
5. **Output**: Create CPS dataset with imputed ALPHA column for structural model estimation

## Key Features

- **Simple & Robust**: No complex statistical matching algorithms
- **Conservative**: Uses clear 0.0/1.0 thresholds to avoid ambiguous classifications
- **Uniform Within-Year**: All workers in year Y receive identical ALPHA value
- **Aggregate Trends**: Captures evolution of remote work over time
- **Fast Execution**: Processes large datasets efficiently using Polars

## Files

- `impute_remote_work_match.py`: Main imputation pipeline
- `README.md`: This documentation

## Usage

### Command Line

```bash
# Use default paths
python impute_remote_work_match.py

# Specify custom paths
python impute_remote_work_match.py \
  --cps data/processed/cps/cps_processed.csv \
  --sipp data/processed/sipp/sipp_py_B.csv.gz \
  --out output/cps_with_alpha.csv
```

### Python API

```python
from impute_remote_work_match import run_yearly_imputation
from pathlib import Path

result = run_yearly_imputation(
    cps_path=Path('data/processed/cps/cps_processed.csv'),
    sipp_path=Path('data/processed/sipp/sipp_py_B.csv.gz'),
    output_path=Path('output/cps_with_alpha.csv')
)
```

## Input Requirements

### CPS Data (`cps_processed.csv`)
- Essential columns: `year`, `WTFINL`, `AGE`, `SEX`, `RACE`, `EDUC`
- Additional demographic and occupational variables as available

### SIPP Data (`sipp_py_B.csv.gz`)
- Essential columns: `year`, `p_remote_day_year`
- Classification flags: `s_full_remote_year`, `s_hybrid_year`, `s_inperson_year`

## Output

The output CPS file includes:
- All original CPS columns
- **`ALPHA`**: Imputed remote work intensity (0.0 to 1.0)
- Uniform ALPHA values within each year (perfect within-year consistency)

## Methodology Notes

### Why Yearly Averaging?

1. **Robustness**: Simple approach less prone to overfitting or misspecification
2. **Consistency**: Ensures all workers in same year have same ALPHA (no within-year variation)
3. **Interpretability**: Clear relationship between SIPP trends and CPS imputations
4. **Speed**: Fast execution suitable for iterative model estimation

### Conservative Classification

- Uses 0.0/1.0 thresholds in SIPP to create mutually exclusive categories
- Avoids ambiguous hybrid classifications that could introduce noise
- Focuses on clear remote vs in-person distinction

### Validation

The pipeline provides extensive diagnostics:
- Year-by-year ALPHA values and sample sizes
- Verification of perfect within-year uniformity
- Weighted averages using CPS survey weights
- Coverage statistics across years

## Expected Output Pattern

Based on SIPP data, typical ALPHA values show:
- 2018: ~0.10 (pre-pandemic baseline)
- 2020-2021: ~0.24 (pandemic peak)
- 2022-2024: ~0.20 (post-pandemic stabilization)

This reflects the aggregate evolution of remote work adoption in the US labor market.