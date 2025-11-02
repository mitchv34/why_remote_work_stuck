# Empirical Analysis - Modular Structure

This directory contains a clean, modular empirical analysis pipeline.

## Architecture

```
src/empirical/
├── data_processing/                    # Data preparation (run ONCE)
│   └── prepare_analysis_data.jl       # Clean and save analysis-ready data
├── figures/                            # Figure generation scripts
│   ├── plotting_utils.jl              # Shared plotting utilities
│   ├── figure_psi_distribution.jl     # PSI distribution plots
│   ├── figure_remote_work_trends.jl   # Remote work adoption trends
│   └── figure_wage_flexibility.jl     # Wage-flexibility relationships
├── tables/                             # Table generation scripts
│   └── table_quartile_analysis.jl     # Quartile analysis tables
├── run_all_analysis.jl                 # Master script (runs everything)
├── data_moments_core.jl                # Legacy: Core moment computation
├── data_moments_lean.jl                # Legacy: Lean version for optimization
├── data_moments_testing.jl             # Legacy: Quick validation
└── README.md                           # This file
```

## Workflow

### Option 1: Run Everything (Recommended)

```julia
# From repository root
cd src/empirical
julia run_all_analysis.jl
```

This will:
1. Prepare analysis-ready data (if not already done)
2. Create all figures
3. Create all tables

### Option 2: Step-by-Step

#### 1. Prepare Data (Run Once)

```julia
include("data_processing/prepare_analysis_data.jl")
```

**Input:** `data/processed/cps/cps__imputed_alpha_wage_present_reweighted.csv`
**Output:** `data/processed/empirical/analysis_ready_data.feather`

This cleans data, constructs PSI, classifies workers, and saves to disk.

#### 2. Create Individual Figures

```julia
# PSI distribution plots
include("figures/figure_psi_distribution.jl")

# Remote work trends
include("figures/figure_remote_work_trends.jl")

# Wage-flexibility relationships
include("figures/figure_wage_flexibility.jl")
```

**Input:** `data/processed/empirical/analysis_ready_data.feather`
**Output:** `figures/output/*.png` and `*.pdf`

#### 3. Create Tables

```julia
include("tables/table_quartile_analysis.jl")
```

**Input:** `data/processed/empirical/analysis_ready_data.feather`
**Output:** `tables/output/*.tex`

## Key Design Principles

### 1. **Separation of Concerns**
- **Data processing** is separate from visualization
- Each figure/table is its own script
- Shared utilities in `plotting_utils.jl`

### 2. **Run Once, Use Many**
- Data preparation runs ONCE
- Saved to disk as `.feather` (fast I/O)
- All plots/tables read from saved data

### 3. **Self-Contained Scripts**
- Each figure script can run independently
- No dependencies between figure scripts
- All use same pre-processed data

### 4. **Consistent Styling**
- `plotting_utils.jl` provides standardized functions
- Same colors, fonts, sizes across all plots
- Easy to update styling globally

## Adding New Figures/Tables

### New Figure

1. Create `figures/figure_your_new_plot.jl`
2. Include plotting_utils: `include("plotting_utils.jl")`
3. Load data: `df = DataFrame(Arrow.Table("data/processed/empirical/analysis_ready_data.feather"))`
4. Create your plot using `create_figure()` and `create_axis()`
5. Save with `save_figure(fig, "your_plot_name")`
6. Add to `run_all_analysis.jl`

### New Table

1. Create `tables/table_your_new_table.jl`
2. Load data same as figures
3. Compute statistics
4. Generate LaTeX code
5. Save to `tables/output/`
6. Add to `run_all_analysis.jl`

## Legacy Files

The following files are kept for backward compatibility but are not part of the new modular pipeline:

- **`data_moments_core.jl`**: Core moment computation with SMM weighting matrices
- **`data_moments_lean.jl`**: Lightweight version for optimization loops (includes skill proxy)
- **`data_moments_testing.jl`**: Quick validation script for debugging

These can still be used for:
- Structural model estimation (use `data_moments_lean.jl`)
- SMM weighting matrix computation (use `data_moments_core.jl`)
- Quick data validation (use `data_moments_testing.jl`)

## Output Locations

- **Figures:** `figures/output/` (PNG and PDF)
- **Tables:** `tables/output/` (LaTeX .tex files)
- **Processed Data:** `data/processed/empirical/analysis_ready_data.feather`

## Dependencies

### Core
- DataFrames, CSV, Arrow
- Statistics, StatsBase
- CairoMakie (for plotting)
- GLM (for regressions in some figures)

### Install
```julia
using Pkg
Pkg.add(["DataFrames", "CSV", "Arrow", "Statistics", "StatsBase", "CairoMakie", "GLM", "KernelDensity"])
```

## File Sizes

- `analysis_ready_data.feather`: ~200-500 MB (depends on years included)
- Much smaller than original CSV (~65 GB)
- Fast to load with Arrow

## Customization

### Change Years
Edit `prepare_analysis_data.jl`:
```julia
const YEARS = [2018, 2019, 2020, 2021, 2022, 2023, 2024]  # Modify here
```

### Change Classification Thresholds
Edit `prepare_analysis_data.jl`:
```julia
const ALPHA_TOL = 0.2  # In-person: ≤0.2, Remote: ≥0.8
```

### Change Figure Styling
Edit `figures/plotting_utils.jl`:
```julia
const FONT_SIZE_PRESENTATION = 24  # Change font size
const COLORS = [...]  # Change color scheme
```

## Troubleshooting

**Q: Plots not showing?**
A: Make sure CairoMakie backend is properly installed. Try: `using CairoMakie; CairoMakie.activate!()`

**Q: Data file not found?**
A: Run `prepare_analysis_data.jl` first to create the analysis-ready dataset.

**Q: Out of memory?**
A: The analysis-ready data is much smaller than raw CPS. If still issues, filter to fewer years in `prepare_analysis_data.jl`.

**Q: Want to regenerate data?**
A: Delete `data/processed/empirical/analysis_ready_data.feather` and run `prepare_analysis_data.jl` again.

---

**Last Updated:** 2025-02-12
**Maintainer:** Mitchell Valdes-Bobes
