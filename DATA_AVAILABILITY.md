# Data Availability Statement

## Overview

This repository includes **code and documentation** for "Why Remote Work Stuck: A Structural Analysis of Remote Work Persistence." Due to size constraints, **large data files (73GB) are NOT included in the GitHub repository** but are available through alternative methods.

---

## What's Included in GitHub Repository

✅ **All source code** (Julia, Python, Stata)
✅ **Documentation** (technical docs, model specification)
✅ **Small auxiliary files** (<10MB total):
  - Crosswalks and mappings (`data/aux/`)
  - Variable lists
  - Bootstrap moments summaries

✅ **Results** (parameter estimates):
  - Best parameter YAML files (`*_best.yaml`)
  - Bootstrap variance matrices

✅ **Final outputs**:
  - Paper PDF (667KB)
  - Presentation PDF (965KB)

---

## What's NOT Included (Due to Size)

❌ **Processed data** (73GB):
  - `data/processed/cps/` - 65GB
  - `data/processed/empirical/` - 5.3GB
  - `data/processed/sipp/` - 131MB
  - `data/processed/harmonized/` - 2.9GB

❌ **Large optimization histories** (47MB each):
  - `results/global_optimization/final/*.json`

❌ **Runtime logs** (212KB):
  - `logs/*.out`, `logs/*.err`

---

## How to Access Full Data

### Option 1: Contact Author (Recommended for Replication)

**For researchers seeking to replicate results:**

Contact: Mitchell Valdes-Bobes
Email: [your email]
Institution: University of Wisconsin-Madison

Processed data can be provided via:
- Institutional file sharing (Box, Dropbox, Google Drive)
- External hard drive (for local researchers)
- Secure FTP

### Option 2: Recreate from Raw Sources (Time-Intensive)

All data can be recreated from public sources using the scripts in `src/data/`:

**Required raw data sources:**

1. **SIPP (Survey of Income and Program Participation)**
   - Source: U.S. Census Bureau
   - URL: https://www.census.gov/programs-surveys/sipp.html
   - Coverage: 2018-2024
   - Size: ~5GB raw

2. **IPUMS CPS (Current Population Survey)**
   - Source: IPUMS USA
   - URL: https://cps.ipums.org/
   - Account required (free)
   - Extract definition: [contact for details]
   - Size: ~20GB raw

3. **IPUMS ATUS (American Time Use Survey)**
   - Source: IPUMS ATUS
   - URL: https://www.atusdata.org/
   - Coverage: 2003-2022
   - Size: ~500MB raw

4. **O*NET Data**
   - Source: U.S. Department of Labor
   - URL: https://www.onetcenter.org/database.html
   - Free download
   - Size: ~100MB

5. **FRED (Federal Reserve Economic Data)**
   - Source: Federal Reserve Bank of St. Louis
   - URL: https://fred.stlouisfed.org/
   - API key required (free)
   - Automated via `src/data/get_fred_q_theta.py`

**Processing pipeline:**
```bash
# 1. Acquire raw data (requires accounts/API keys)
python src/data/sipp_acquire.py
python src/data/ipums_acquire.py
python src/data/get_fred_q_theta.py

# 2. Process data (8-12 hours runtime)
python src/data/sipp_process.py
python src/data/ipums_process.py
python src/data/preestimation_from_sipp.py

# 3. Statistical matching (requires Python ML libraries)
python src/empirical/stat_matching/harmonize_variables.py
python src/empirical/stat_matching/impute_alpha_lightgbm_enhanced.py
python src/empirical/stat_matching/merge_imputed_alpha.py
```

**Requirements**:
- 100GB+ free storage
- 32GB+ RAM
- 12+ hours computation time
- Python, Stata, Julia environments
- IPUMS account approval (may take 1-2 weeks)

**Note**: This approach is time-intensive and requires navigating multiple data access processes. Contact author for processed data if replication is time-sensitive.

### Option 3: Zenodo/Dataverse Deposit (Future)

Processed data will be deposited to a public repository upon paper publication:
- Platform: TBD (Zenodo, Dataverse, or ICPSR)
- DOI: Will be provided upon deposit
- License: Subject to original data source restrictions

---

## Sample Data for Testing

A **small sample dataset** (2019 only, ~500MB) can be made available for:
- Testing code functionality
- Understanding data structure
- Quick model validation

Contact author to request sample data.

---

## Reproducing Results WITHOUT Full Data

You can still explore the model and code without full data:

### 1. View Estimated Parameters
```bash
# Best parameters are included in repo
cat results/global_optimization/final/global_optimization_modified_2019_3144287_best.yaml
```

### 2. Run Model with Example Parameters
```julia
# Model can be run with arbitrary parameters
julia --project=. scripts/diagnostics/test_model_quick.jl
```

### 3. Examine Statistical Code
```python
# Review data processing logic
cat src/data/sipp_process.py
cat src/empirical/stat_matching/impute_alpha_lightgbm_enhanced.py
```

### 4. Understand Estimation Procedure
```julia
# GA optimization code is fully documented
cat scripts/estimation/run_ga_optimization.jl
cat src/structural_model/GeneticAlgorithm.jl
```

---

## Data Use Restrictions

Processed data is derived from multiple sources with different licenses:

| Source | License | Restrictions |
|--------|---------|--------------|
| SIPP | Public domain | None |
| IPUMS CPS | IPUMS Terms of Use | Cite IPUMS; no redistribution of microdata |
| IPUMS ATUS | IPUMS Terms of Use | Cite IPUMS; no redistribution of microdata |
| O*NET | Public domain | None |
| FRED | Public domain | None |

**Important**: IPUMS data cannot be publicly redistributed per their terms of use. Processed data containing IPUMS variables requires direct access through:
1. Contacting author for processed files (with IPUMS citation)
2. Recreating from IPUMS raw data (requires account)

---

## Size Breakdown

| Data Component | Size | Included? | Access Method |
|----------------|------|-----------|---------------|
| Raw data | ~25GB | ❌ No | Recreate from sources |
| Processed CPS | 65GB | ❌ No | Contact author / Git LFS |
| Processed SIPP | 131MB | ❌ No | Contact author / Git LFS |
| Processed empirical | 5.3GB | ❌ No | Contact author / Git LFS |
| Auxiliary crosswalks | 2.7MB | ✅ Yes | In GitHub repo |
| Results (YAML) | <1MB | ✅ Yes | In GitHub repo |
| Results (JSON) | 94MB | ❌ No | Contact author |
| Logs | 212KB | ❌ No | Not essential for replication |
| **Total repo size** | **<50MB** | ✅ GitHub | Clone normally |
| **Total with data** | **73.3GB** | ❌ External | Contact author |

---

## Git LFS Option (For Institutional Repositories)

If hosting on institutional Git server with Git LFS support:

```bash
# Initialize Git LFS
git lfs install

# Track large files
git lfs track "data/processed/**/*.csv"
git lfs track "data/processed/**/*.feather"
git lfs track "data/processed/**/*.dta"
git lfs track "results/**/*.json"

# Commit with LFS
git add .gitattributes
git add data/
git commit -m "Add data via Git LFS"
git push
```

**Note**: GitHub free tier LFS storage limit is 1GB. Institutional accounts may have higher limits.

---

## Questions?

For data access questions:
- **Email**: [your email]
- **GitHub Issues**: Open an issue in this repository
- **Institution**: University of Wisconsin-Madison, Department of Economics

For general code questions:
- **Documentation**: See [docs/](docs/) directory
- **Issues**: GitHub issue tracker

---

## Citation

When using this data, please cite:

```bibtex
@unpublished{valdesbobes2025remote,
  author = {Valdes-Bobes, Mitchell},
  title = {Why Remote Work Stuck: A Structural Analysis of Remote Work Persistence},
  institution = {University of Wisconsin-Madison},
  year = {2025},
  note = {Working Paper}
}
```

And cite original data sources:
- **IPUMS CPS**: Flood et al. (2024)
- **SIPP**: U.S. Census Bureau
- **O*NET**: U.S. Department of Labor
- **FRED**: Federal Reserve Bank of St. Louis

---

**Last Updated**: November 2, 2025
**Repository Version**: 1.0
