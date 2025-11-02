# =============================================================================
# run_all_analysis.jl
#
# Purpose: Master script to run complete empirical analysis pipeline
# Author:  Mitchell Valdes-Bobes
# Date:    2025-02-12
#
# This script:
# 1. Prepares analysis-ready data (ONCE)
# 2. Creates all figures
# 3. Creates all tables
# =============================================================================

using Dates

println("="^70)
println("EMPIRICAL ANALYSIS PIPELINE")
println("="^70)
println("Started at: $(Dates.format(now(), "yyyy-mm-dd HH:MM:SS"))")
println()

# -----------------------------------------------------------------------------
# Step 1: Prepare Data
# -----------------------------------------------------------------------------

println("\n" * "="^70)
println("STEP 1: DATA PREPARATION")
println("="^70)

include("data_processing/prepare_analysis_data.jl")

repo_root = dirname(dirname(@__DIR__))
data_file = joinpath(repo_root, "data/processed/empirical/analysis_ready_data.feather")

if !isfile(data_file)
    @info "Preparing analysis-ready data..."
    prepare_analysis_data()
else
    @info "Analysis-ready data already exists: $data_file"
    @info "Skipping data preparation (delete file to regenerate)"
end

# -----------------------------------------------------------------------------
# Step 2: Create Figures
# -----------------------------------------------------------------------------

println("\n" * "="^70)
println("STEP 2: FIGURE GENERATION")
println("="^70)

@info "Creating PSI distribution plots..."
include("figures/figure_psi_distribution.jl")

@info "Creating remote work trend plots..."
include("figures/figure_remote_work_trends.jl")

@info "Creating wage-flexibility plots..."
include("figures/figure_wage_flexibility.jl")

@info "Creating remote work by education plots..."
include("figures/figure_remote_work_education.jl")

# -----------------------------------------------------------------------------
# Step 3: Create Tables
# -----------------------------------------------------------------------------

println("\n" * "="^70)
println("STEP 3: TABLE GENERATION")
println("="^70)

@info "Creating quartile analysis tables..."
include("tables/table_quartile_analysis.jl")

# -----------------------------------------------------------------------------
# Summary
# -----------------------------------------------------------------------------

println("\n" * "="^70)
println("ANALYSIS COMPLETE!")
println("="^70)
println("Finished at: $(Dates.format(now(), "yyyy-mm-dd HH:MM:SS"))")
println()
println("Outputs:")
println("  - Figures: figures/output/")
println("  - Tables: tables/output/")
println()
println("✅ All analysis complete!")
println("="^70)
