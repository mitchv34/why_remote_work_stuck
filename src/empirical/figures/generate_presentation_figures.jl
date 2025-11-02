# =============================================================================
# generate_presentation_figures.jl
#
# Purpose: Generate all figures optimized for presentations
# Author:  Mitchell Valdes-Bobes
# Date:    2025-02-12
#
# Features:
# - Larger fonts (30%+ increase)
# - Simpler labels (no Greek letters)
# - Optimized for projection/slides
# - Saves to figures/presentation/ directory
# =============================================================================

# Set presentation mode BEFORE including plotting_utils
ENV["JULIA_PRESENTATION_MODE"] = "true"

# Load plotting utilities with presentation mode
include("plotting_utils.jl")

# Override global settings for presentation mode
global PRESENTATION_MODE = true
global FONT_SIZE = FONT_SIZE_PRESENTATION

@info """
╔═══════════════════════════════════════════════════════════════╗
║  PRESENTATION FIGURE GENERATION MODE                          ║
║  - Larger fonts for visibility                                ║
║  - Plain English labels (no Greek letters)                    ║
║  - Output: figures/presentation/                              ║
╚═══════════════════════════════════════════════════════════════╝
"""

# Create output directory
mkpath(PRESENTATION_OUTPUT_DIR)

# Now include and run all figure generation scripts
@info "Generating PSI distribution figures..."
include("figure_psi_distribution.jl")

@info "\nGenerating remote work trends figures..."
include("figure_remote_work_trends.jl")

@info "\nGenerating wage-flexibility figures..."
include("figure_wage_flexibility.jl")

@info "\nGenerating education comparison figures..."
include("figure_remote_work_education_makie.jl")

@info """
╔═══════════════════════════════════════════════════════════════╗
║  ✓ PRESENTATION FIGURES GENERATED SUCCESSFULLY                ║
║                                                                ║
║  Location: $(PRESENTATION_OUTPUT_DIR)                         ║
║  Format: Both PNG and PDF with _presentation suffix           ║
╚═══════════════════════════════════════════════════════════════╝
"""

# Print summary of generated files
presentation_files = readdir(PRESENTATION_OUTPUT_DIR)
@info "\nGenerated files ($(length(presentation_files)) total):"
for file in sort(presentation_files)
    @info "  - $file"
end
