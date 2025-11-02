# =============================================================================
# prepare_analysis_data.jl
#
# Purpose: Prepare and save cleaned analysis-ready dataset
# Author:  Mitchell Valdes-Bobes (Refactored)
# Date:    2025-02-12
#
# This script:
# 1. Loads raw CPS data
# 2. Cleans and harmonizes variables
# 3. Constructs PSI (teleworkability)
# 4. Classifies workers (in-person, hybrid, remote)
# 5. Saves cleaned dataset to disk
#
# Run this ONCE, then use saved data for all plots/tables
# =============================================================================

using DataFrames
using CSV
using Statistics
using StatsBase
using Arrow
using Dates

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

# Determine repository root (2 levels up from this script)
const REPO_ROOT = dirname(dirname(dirname(@__DIR__)))
const INPUT_PATH = joinpath(REPO_ROOT, "data/processed/cps/cps__imputed_alpha_wage_present_reweighted.csv")
const OUTPUT_PATH = joinpath(REPO_ROOT, "data/processed/empirical/analysis_ready_data.feather")
const YEARS = [2018, 2019, 2020, 2021, 2022, 2023, 2024]
const ALPHA_TOL = 0.2  # In-person: ≤0.2, Remote: ≥0.8, Hybrid: between
const MIN_EDUC_YEARS = 6
const LOW_PSI_PCT = 0.25
const HIGH_PSI_PCT = 0.75

# -----------------------------------------------------------------------------
# Helper Functions
# -----------------------------------------------------------------------------

"""Map CPS education codes to years of schooling."""
function educ_years(code::Union{Missing,Real})
    ismissing(code) && return missing
    c = Int(code)
    val = if c == 2; 0; elseif c == 20; 8; elseif c == 30; 9;
    elseif c == 40; 10; elseif c == 50; 11; elseif c in (60, 71, 73); 12;
    elseif c == 81; 13; elseif c in (91, 92, 10); 14; elseif c == 111; 16;
    elseif c == 123; 18; elseif c == 124; 20; elseif c == 125; 21;
    else; missing; end
    return val
end

"""Add demographic and control dummy variables."""
function add_control_dummies!(df::DataFrame)
    # Education groups
    df.educ_less_hs = map(y -> ismissing(y) ? missing : y < 12, df.years_educ)
    df.educ_hs = map(y -> ismissing(y) ? missing : y == 12, df.years_educ)
    df.educ_some_college = map(y -> ismissing(y) ? missing : 12 < y < 16, df.years_educ)
    df.educ_ba = map(y -> ismissing(y) ? missing : y == 16, df.years_educ)
    df.educ_graduate = map(y -> ismissing(y) ? missing : y > 16, df.years_educ)
    
    # Education level categorical for plotting
    df.education = map(df.years_educ) do y
        ismissing(y) && return missing
        if y < 12; return "Less than HS"
        elseif y == 12; return "High School"
        elseif y < 16; return "Some College"
        elseif y == 16; return "Bachelor's"
        else; return "Post-Graduate"
        end
    end
    
    # Remote work share for plotting
    df.remote_share = df.alpha
    
    # Sex
    df.sex_male = map(s -> ismissing(s) ? missing : s == 1, df.sex)
    df.sex_female = map(s -> ismissing(s) ? missing : s == 2, df.sex)
    
    # Race groups
    df.race_white = map(r -> ismissing(r) ? missing : r == 100, df.race)
    df.race_black = map(r -> ismissing(r) ? missing : r == 200, df.race)
    df.race_asian = map(r -> ismissing(r) ? missing : r in (651, 652), df.race)
    df.race_other = map(r -> ismissing(r) ? missing : !(r in (100, 200, 651, 652)), df.race)
    
    return df
end

# -----------------------------------------------------------------------------
# Main Data Preparation
# -----------------------------------------------------------------------------

"""
    prepare_analysis_data(; input_path, output_path, years, kwargs...)

Main function to prepare and save analysis-ready dataset.
"""
function prepare_analysis_data(;
    input_path::String = INPUT_PATH,
    output_path::String = OUTPUT_PATH,
    years::Vector{Int} = YEARS,
    alpha_tol::Float64 = ALPHA_TOL,
    min_valid_educ_years::Int = MIN_EDUC_YEARS,
    low_psi_pct::Float64 = LOW_PSI_PCT,
    high_psi_pct::Float64 = HIGH_PSI_PCT,
    add_high_psi::Bool = true
)
    @info "=========================================="
    @info "PREPARING ANALYSIS-READY DATASET"
    @info "=========================================="
    @info "Input: $input_path"
    @info "Output: $output_path"
    @info "Years: $years"
    
    # Load data
    @info "\n1. Loading data..."
    required_cols = [
        :YEAR, :WTFINL, :AGE, :SEX, :RACE, :EDUC,
        :ind_broad, :OCCSOC_broad,
        :ALPHA, :LOG_WAGE_REAL,
        :TELEWORKABLE_OCSSOC_detailed,
        :TELEWORKABLE_OCSSOC_broad,
        :TELEWORKABLE_OCSSOC_minor
    ]
    
    df = CSV.read(input_path, DataFrame, select=required_cols)
    @info "   Loaded $(nrow(df)) rows"
    
    # Filter years
    @info "\n2. Filtering years..."
    filter!(row -> row.YEAR in years, df)
    @info "   After year filter: $(nrow(df)) rows"
    
    # Create years_educ
    @info "\n3. Creating education variables..."
    df.years_educ = educ_years.(df.EDUC)
    filter!(row -> !ismissing(row.years_educ) && row.years_educ >= min_valid_educ_years, df)
    @info "   After education filter: $(nrow(df)) rows"
    
    # Create experience
    df.experience = df.AGE .- df.years_educ .- 6
    df.experience_sq = df.experience .^ 2
    
    # Rename for consistency
    rename!(df, :YEAR => :year, :WTFINL => :wtfinl, :AGE => :age, :SEX => :sex, 
            :RACE => :race, :EDUC => :educ, :ALPHA => :alpha, :LOG_WAGE_REAL => :logwage)
    
    # Construct PSI
    @info "\n4. Constructing PSI (teleworkability)..."
    rename!(df, 
        :TELEWORKABLE_OCSSOC_detailed => :teleworkable_detailed,
        :TELEWORKABLE_OCSSOC_broad => :teleworkable_broad,
        :TELEWORKABLE_OCSSOC_minor => :teleworkable_minor
    )
    
    # Drop if all teleworkable variables are missing
    filter!(row -> !(ismissing(row.teleworkable_detailed) && 
                     ismissing(row.teleworkable_broad) && 
                     ismissing(row.teleworkable_minor)), df)
    
    # Construct PSI using hierarchy
    df.psi = map(eachrow(df)) do row
        !ismissing(row.teleworkable_detailed) ? row.teleworkable_detailed :
        !ismissing(row.teleworkable_broad) ? row.teleworkable_broad :
        row.teleworkable_minor
    end
    
    @info "   PSI range: $(extrema(skipmissing(df.psi)))"
    @info "   After PSI construction: $(nrow(df)) rows"
    
    # Classify workers
    @info "\n5. Classifying workers by remote work status..."
    df.is_inperson = df.alpha .<= alpha_tol
    df.is_hybrid = (df.alpha .> alpha_tol) .& (df.alpha .< (1.0 - alpha_tol))
    df.is_remote = df.alpha .>= (1.0 - alpha_tol)
    
    inperson_count = sum(df.is_inperson)
    hybrid_count = sum(df.is_hybrid)
    remote_count = sum(df.is_remote)
    @info "   In-person: $inperson_count ($(round(100*inperson_count/nrow(df), digits=1))%)"
    @info "   Hybrid: $hybrid_count ($(round(100*hybrid_count/nrow(df), digits=1))%)"
    @info "   Remote: $remote_count ($(round(100*remote_count/nrow(df), digits=1))%)"
    
    # Add PSI categories
    if add_high_psi
        @info "\n6. Adding PSI percentile flags..."
        psi_clean = filter(!ismissing, df.psi)
        weights_clean = df.wtfinl[.!ismissing.(df.psi)]
        
        p25 = quantile(psi_clean, Weights(weights_clean), low_psi_pct)
        p75 = quantile(psi_clean, Weights(weights_clean), high_psi_pct)
        
        df.is_low_psi = df.psi .<= p25
        df.is_high_psi = df.psi .>= p75
        
        @info "   Low PSI threshold (p$low_psi_pct): $p25"
        @info "   High PSI threshold (p$high_psi_pct): $p75"
        @info "   Low PSI count: $(sum(df.is_low_psi))"
        @info "   High PSI count: $(sum(df.is_high_psi))"
    end
    
    # Add control dummies
    @info "\n7. Adding demographic dummies..."
    add_control_dummies!(df)
    
    # Clean wage variable
    @info "\n8. Cleaning wage variable..."
    filter!(row -> !ismissing(row.logwage) && isfinite(row.logwage), df)
    filter!(row -> !ismissing(row.wtfinl) && row.wtfinl > 0, df)
    @info "   Final sample: $(nrow(df)) rows"
    
    # Save to disk
    @info "\n9. Saving to disk..."
    mkpath(dirname(output_path))
    Arrow.write(output_path, df)
    @info "   Saved to: $output_path"
    @info "   File size: $(round(filesize(output_path)/1024^2, digits=2)) MB"
    
    # Summary statistics
    @info "\n=========================================="
    @info "SUMMARY"
    @info "=========================================="
    @info "Total observations: $(nrow(df))"
    @info "Years covered: $(sort(unique(df.year)))"
    @info "Variables: $(length(names(df)))"
    @info "Mean log wage: $(round(mean(df.logwage), digits=3))"
    @info "Mean alpha: $(round(mean(df.alpha), digits=3))"
    @info "Mean PSI: $(round(mean(skipmissing(df.psi)), digits=3))"
    
    @info "\nBy year:"
    for yr in sort(unique(df.year))
        yr_data = filter(row -> row.year == yr, df)
        @info "  $yr: $(nrow(yr_data)) observations"
    end
    
    @info "\n✅ Data preparation complete!"
    @info "=========================================="
    
    return df
end

# -----------------------------------------------------------------------------
# Run if called directly
# -----------------------------------------------------------------------------

if abspath(PROGRAM_FILE) == @__FILE__
    df = prepare_analysis_data()
end
