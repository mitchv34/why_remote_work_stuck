# =============================================================================
# generate_presentation_data_moments.jl
#
# Purpose: Generate presentation-optimized versions of data moments figures
# Author:  Mitchell Valdes-Bobes
# Date:    2025-10-29
#
# Usage: julia generate_presentation_data_moments.jl
#
# This script generates presentation versions of all data moments figures with:
# - 40% larger fonts
# - Larger tick labels for visibility
# - Plain English labels instead of Greek letters
# - Output to manuscript/figures/presentation/ directory
# =============================================================================

println("""
╔════════════════════════════════════════════════════════════════╗
║                                                                 ║
║  DATA MOMENTS PRESENTATION FIGURES GENERATOR                    ║
║                                                                 ║
║  Creating presentation-optimized versions:                      ║
║  • Larger fonts (40%+ increase over manuscript)                 ║
║  • Enhanced tick label visibility                               ║
║  • Plain English labels (Remote Work Share vs α)                ║
║  • Output: manuscript/figures/presentation/                     ║
║                                                                 ║
╚════════════════════════════════════════════════════════════════╝
""")

# Set environment to enable presentation mode
ENV["JULIA_PRESENTATION_MODE"] = "true"

# Change to script directory
cd(@__DIR__)

# Create a modified version that sets PRESENTATION_MODE = true
data_moments_code = read("data_moments_plots.jl", String)

# Replace the PRESENTATION_MODE constant
data_moments_presentation = replace(
    data_moments_code,
    "const PRESENTATION_MODE = false" => "const PRESENTATION_MODE = true"
)

# Write to temporary file
temp_file = "data_moments_plots_presentation_temp.jl"
write(temp_file, data_moments_presentation)

println("✓ Created temporary presentation mode script")
println("✓ Presentation mode enabled (PRESENTATION_MODE = true)")
println()

# Include and run the modified script
try
    include(temp_file)
    println("\n✓ Presentation figures generated successfully!")
catch e
    println("\n✗ Error generating figures: $e")
    rethrow(e)
finally
    # Clean up temporary file
    if isfile(temp_file)
        rm(temp_file)
        println("✓ Cleaned up temporary files")
    end
end

println("""

╔════════════════════════════════════════════════════════════════╗
║                                                                 ║
║  ✓ DATA MOMENTS PRESENTATION FIGURES COMPLETE                   ║
║                                                                 ║
║  Location: manuscript/figures/presentation/                     ║
║  Format: Both PNG and PDF with _presentation suffix             ║
║                                                                 ║
║  Figures generated:                                             ║
║    • psi_distribution_by_year_presentation.{png,pdf}            ║
║    • psi_distribution_by_year_box_presentation.{png,pdf}        ║
║    • psi_proportions_by_year_presentation.{png,pdf}             ║
║    • remote_work_by_education_presentation.{png,pdf}            ║
║    • remote_work_by_education_time_series_presentation.{png,pdf}║
║    • psi_by_education_time_series_presentation.{png,pdf}        ║
║    • alpha_vs_psi_binned_scatter_presentation.{png,pdf}         ║
║    • skill_proxy_kde_presentation.{png,pdf}                     ║
║    • + Beta distribution comparison figures                     ║
║                                                                 ║
╚════════════════════════════════════════════════════════════════╝
""")
