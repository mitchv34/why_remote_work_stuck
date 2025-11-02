# Presentation Figure Generation Guide

## Overview

This directory now includes tools to generate **presentation-optimized versions** of all figures with:
- **40%+ larger fonts** for visibility on projectors
- **Enhanced tick labels** - easier to read from back of room
- **Plain English labels** instead of Greek letters (e.g., "Remote Work Share" instead of "α")
- **Clearer terminology** (e.g., "Job Remote Efficiency" instead of "Teleworkability (ψ)")

## Quick Start

### Generate All Presentation Figures

```bash
cd src/empirical/figures
julia make_presentation_figures.jl
```

This will create **6 main figures** in `figures/presentation/` directory, each saved in both PNG and PDF formats with `_presentation` suffix.

## Generated Figures

### 1. **PSI Evolution** (`psi_evolution_presentation.{png,pdf}`)
- **Title:** "Evolution of Job Remote Efficiency"
- **Shows:** Mean, median, and middle 50% over time
- **Labels:** 
  - X-axis: "Year"
  - Y-axis: "Job Remote Efficiency"
  - Legend: "Mean", "Median", "Middle 50%"

### 2. **Remote Work Shares** (`remote_work_shares_presentation.{png,pdf}`)
- **Title:** "Remote Work Adoption Over Time"
- **Shows:** Three work arrangement categories
- **Labels:**
  - "Fully In-Office" (instead of "In-person (α ≤ 0.2)")
  - "Hybrid Work" (instead of "Hybrid (0.2 < α < 0.8)")
  - "Fully Remote" (instead of "Remote (α ≥ 0.8)")

### 3. **Mean Alpha Evolution** (`mean_alpha_evolution_presentation.{png,pdf}`)
- **Title:** "Remote Work Share Over Time"
- **Shows:** Mean, median, and middle 50% of remote work intensity
- **Labels:**
  - Y-axis: "Remote Work Share" (instead of "Remote Work Intensity (α)")
  - Reference lines at 0.2 and 0.8

### 4. **Remote Work by Education** (`remote_work_by_education_presentation.{png,pdf}`)
- **Title:** "Remote Work by Education Level"
- **Shows:** Five education groups over time
- **Labels:**
  - Clear education categories
  - Y-axis: "Share Working Remotely"

### 5. **Wage by Remote Status** (`wage_by_remote_status_presentation.{png,pdf}`)
- **Title:** "Wages by Work Arrangement"
- **Shows:** Box plots for three work arrangements
- **Labels:**
  - X-axis categories: "Fully\nIn-Office", "Hybrid\nWork", "Fully\nRemote"
  - Y-axis: "Wage (log scale)"

### 6. **Wage-Alpha Relationship** (`wage_alpha_relationship_presentation.{png,pdf}`)
- **Title:** "Wage-Remote Work Relationship"
- **Shows:** Binned scatter with linear fit
- **Labels:**
  - X-axis: "Remote Work Share" (instead of "α")
  - Y-axis: "Average Wage (log scale)"
  - Legend: "Linear Fit"

## Font Size Comparison

### Manuscript Figures (Default)
- Base font size: 14pt
- Tick labels: 11.2pt (14 × 0.8)
- Title: 16.8pt (14 × 1.2)
- Figure size: 800×600

### Presentation Figures
- Base font size: 28pt → scaled to ~42pt
- Tick labels: 30.8pt (28 × 1.1) - **Much larger!**
- Title: 44.8pt (28 × 1.6)
- Figure size: 960×720 (20% larger)

## Label Translation Examples

The system automatically translates technical terms:

| Original (Manuscript) | Translated (Presentation) |
|----------------------|---------------------------|
| ψ | Remote Efficiency |
| α | Remote Work Share |
| ĥ | Worker Skill |
| Teleworkability (ψ) | Job Remote Efficiency |
| Remote Work Intensity (α) | Remote Work Share |
| In-person (α ≤ 0.2) | Fully In-Office |
| Hybrid (0.2 < α < 0.8) | Hybrid Work |
| Remote (α ≥ 0.8) | Fully Remote |
| Density | Frequency |
| IQR (25th-75th) | Middle 50% |

## Advanced Usage

### Using the Enhanced plotting_utils.jl

The updated `plotting_utils.jl` now supports presentation mode natively:

```julia
using CairoMakie
include("plotting_utils.jl")

# Enable presentation mode globally
global PRESENTATION_MODE = true

# Create figure with presentation settings
fig = create_figure(type="wide", presentation=true)

# Create axis with automatic label translation
ax = create_axis(fig[1,1], 
                 "Evolution of Teleworkability (ψ)",  # Will be translated
                 "Year",
                 "Remote Work Intensity (α)",          # Will be translated
                 presentation=true)

# Save to presentation directory
save_figure(fig, "my_figure", presentation=true)
# Creates: figures/presentation/my_figure_presentation.{png,pdf}
```

### Customizing Label Translations

Edit `plotting_utils.jl` to add more translations:

```julia
global LABEL_MAPPINGS = Dict(
    # Add your custom translations
    "Your Technical Term" => "Plain English Version",
    # ... existing mappings ...
)
```

### Manual Label Translation

```julia
include("plotting_utils.jl")

label = "Teleworkability (ψ)"
plain_label = translate_label(label, use_plain=true)
# Returns: "Job Remote Efficiency"
```

## File Structure

```
src/empirical/figures/
├── plotting_utils.jl                    # Enhanced with presentation mode
├── make_presentation_figures.jl         # Main script (standalone)
├── generate_presentation_figures.jl     # Alternative using include()
├── figure_psi_distribution.jl          # Original scripts
├── figure_remote_work_trends.jl
├── figure_wage_flexibility.jl
└── figure_remote_work_education_makie.jl

figures/
├── output/                              # Manuscript figures (default)
│   ├── psi_evolution.png
│   ├── psi_evolution.pdf
│   └── ...
└── presentation/                        # Presentation figures (NEW)
    ├── psi_evolution_presentation.png
    ├── psi_evolution_presentation.pdf
    └── ...
```

## Tips for Presentations

### Font Size
- **Default (42pt effective)** is good for most conference rooms
- For **large auditoriums**, consider editing `FONT_SIZE_PRES = 32` in `make_presentation_figures.jl`
- For **small rooms**, the manuscript version (14pt) might be sufficient

### Format Choice
- **PDF**: Best for embedding in LaTeX Beamer presentations
- **PNG**: Best for PowerPoint/Keynote presentations
- Both formats are generated by default

### Color Considerations
- The color palette is optimized for projection
- Colors remain consistent with manuscript for familiarity
- High contrast against white background

### Legend Placement
- Legends positioned to avoid overlapping data
- Font sizes scaled appropriately
- Consider position: `:lt` (left-top), `:rc` (right-center), etc.

## Troubleshooting

### Issue: Fonts too small/large
**Solution:** Edit `FONT_SIZE_PRES` in `make_presentation_figures.jl`:
```julia
const FONT_SIZE_PRES = 28  # Increase or decrease as needed
```

### Issue: Labels not translating
**Solution:** Check that the exact label text exists in `LABEL_MAPPINGS` in `plotting_utils.jl`

### Issue: Figures too small
**Solution:** Adjust the size multiplier in `create_figure_pres()`:
```julia
size = (960, 720)  # Make larger, e.g., (1200, 900)
```

### Issue: Want both Greek and plain labels
**Solution:** Generate both versions:
```julia
# Manuscript version (with Greek)
global PRESENTATION_MODE = false
include("figure_psi_distribution.jl")

# Presentation version (plain English)
global PRESENTATION_MODE = true
include("figure_psi_distribution.jl")
```

## Future Enhancements

Potential additions:
- [ ] Colorblind-friendly palette option
- [ ] Dark mode for dark-themed presentations
- [ ] Export to PowerPoint directly
- [ ] Animation support for sequential reveal
- [ ] Interactive HTML versions

## Contact

For questions or issues with presentation figures, contact Mitchell Valdes-Bobes.

---

**Last Updated:** 2025-02-12
**Version:** 1.0
