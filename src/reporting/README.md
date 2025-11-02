# LaTeX Table Generator - Quick Reference

## Location
```
Script: /project/high_tech_ind/why_remote_work_stuck/src/reporting/generate_estimation_tables.py
Output: /project/high_tech_ind/why_remote_work_stuck/manuscript/tables/
```

## Quick Start

### Basic Usage (GA only)
```bash
cd /project/high_tech_ind/why_remote_work_stuck/src/reporting

python3 generate_estimation_tables.py \
  --ga-2019 /project7/.../global_optimization_modified_2019_3142599_best.yaml \
  --ga-2024 /project7/.../global_optimization_modified_2024_3142600_best.yaml \
  --data-2019 /project/high_tech_ind/.../bootstrap_data_moments_2019.yaml \
  --data-2024 /project/high_tech_ind/.../bootstrap_data_moments_2024.yaml
```

### With Local Refinement
```bash
python3 generate_estimation_tables.py \
  --ga-2019 /path/to/ga_2019_best.yaml \
  --ga-2024 /path/to/ga_2024_best.yaml \
  --local-2019 /path/to/local_2019_multistart.yaml \
  --local-2024 /path/to/local_2024_multistart.yaml \
  --data-2019 /path/to/data_2019.yaml \
  --data-2024 /path/to/data_2024.yaml
```

## Generated Tables

| File | Description |
|------|-------------|
| `parameter_estimates.tex` | Main parameter table (2019 vs 2024) |
| `parameter_changes.tex` | Parameter changes sorted by magnitude |
| `moment_fit_2019_ga.tex` | 2019 moment fit (GA) |
| `moment_fit_2024_ga.tex` | 2024 moment fit (GA) |
| `moment_fit_2019_local.tex` | 2019 moment fit (local) - if provided |
| `moment_fit_2024_local.tex` | 2024 moment fit (local) - if provided |
| `optimization_summary.tex` | Optimization performance summary |

## Features

✅ **Automatic σ_z correction** - Shows positive values (economic scale)  
✅ **Works with/without local refinement** - Flexible input  
✅ **Professional formatting** - Ready for publication  
✅ **Visual indicators** - ✓, ~, ↑, ↓ for quick assessment  
✅ **Smart ordering** - Changes sorted by magnitude  
✅ **Comprehensive notes** - Self-documenting tables  

## Use in Paper

```latex
% In your LaTeX document
\input{tables/parameter_estimates}
\input{tables/parameter_changes}
\input{tables/moment_fit_2019_ga}
\input{tables/moment_fit_2024_ga}
\input{tables/optimization_summary}

% Reference them
See Table~\ref{tab:parameter_estimates} for estimates.
```

## Current Run (Example)

Successfully generated 5 tables from current GA results:
- 2019 objective: 3.0089 (excellent fit!)
- 2024 objective: 13.9004 (good fit, harder problem)
- Key finding: σ_z doubled (0.171 → 0.348)
- ν increased 498% (tech-productivity elasticity)
- ψ₀ increased 60% (base remote productivity)

## Help

```bash
python3 generate_estimation_tables.py --help
```

---
**Status**: ✅ Tested and working  
**Date**: 2024-10-28  
**Version**: 1.0
