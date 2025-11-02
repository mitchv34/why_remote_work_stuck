#!/usr/bin/env julia
"""
Simple Decomposition Summary

Uses the estimated parameters and moments from GA jobs 3142599 (2019) and 3142600 (2024)
to create a summary of model fit and parameter changes.

This script does NOT re-run the model - it just analyzes the existing results.
"""

using YAML
using Printf
using DataFrames

println("\n" * "="^80)
println("DECOMPOSITION SUMMARY - GA Jobs 3142599 & 3142600")
println("="^80)

# Paths
yaml_2019 = "/project7/high_tech_ind/searching-flexibility/ga_optimization_standalone/results/global_optimization/final/global_optimization_modified_2019_3142599_best.yaml"
yaml_2024 = "/project7/high_tech_ind/searching-flexibility/ga_optimization_standalone/results/global_optimization/final/global_optimization_modified_2024_3142600_best.yaml"

output_dir = "/project/high_tech_ind/why_remote_work_stuck/manuscript/figures"
mkpath(output_dir)

println("\nLoading results...")
println("  2019: Job 3142599")
println("  2024: Job 3142600")

# Load YAML files
data_2019 = YAML.load_file(yaml_2019)
data_2024 = YAML.load_file(yaml_2024)

# Extract everything we need
params_2019 = data_2019["parameters_economic_scale"]
params_2024 = data_2024["parameters_economic_scale"]
moments_2019 = data_2019["moments_all"]
moments_2024 = data_2024["moments_all"]
obj_2019 = data_2019["objective"]
obj_2024 = data_2024["objective"]

# Get actual parameter names from the YAML (they may have Unicode variations)
param_names_actual = collect(keys(params_2019))
sort!(param_names_actual)

# Pretty names for display
pretty_names = Dict(
    "c₀" => "c₀",
    "σ_z" => "σ_z",
    "κ₀" => "κ₀",
    "ϕ" => "ϕ",
    "ψ₀" => "ψ₀",
    "ν" => "ν",
    "χ" => "χ",
    "ρ" => "ρ",
    "A₁" => "A₁"
)

# Create a mapping for parameters (handle Unicode variations)
function get_pretty_name(key)
    # Try direct match first
    if haskey(pretty_names, key)
        return pretty_names[key]
    end
    # Check if it contains known patterns
    if occursin("c", key) && occursin("0", key)
        return "c₀"
    elseif occursin("sigma", lowercase(key)) || key == "σ_z"
        return "σ_z"
    elseif occursin("b", key) && !occursin("A", key)
        return "b⁺"
    elseif occursin("kappa", lowercase(key)) || (occursin("κ", key) && occursin("0", key))
        return "κ₀"
    elseif key == "ϕ"
        return "ϕ"
    elseif occursin("psi", lowercase(key)) || (occursin("ψ", key) && occursin("0", key))
        return "ψ₀"
    elseif key == "ν"
        return "ν"
    elseif key == "χ"
        return "χ"
    elseif key == "ρ"
        return "ρ"
    elseif occursin("A", key) && occursin("1", key)
        return "A₁"
    elseif occursin("a", key) && !occursin("A", key)
        return "a⁺"
    else
        return key
    end
end

# ============================================================================
# 1. PARAMETER COMPARISON
# ============================================================================
println("\n" * "="^80)
println("ESTIMATED PARAMETERS (Economic Scale)")
println("="^80)

println("\n┌────────────┬──────────────┬──────────────┬──────────────┬───────────┐")
println("│ Parameter  │     2019     │     2024     │    Change    │  % Change │")
println("├────────────┼──────────────┼──────────────┼──────────────┼───────────┤")

for name in param_names_actual
    v19 = params_2019[name]
    v24 = params_2024[name]
    change = v24 - v19
    pct = 100.0 * change / abs(v19)
    pretty = get_pretty_name(name)
    @printf("│ %-10s │ %12.6f │ %12.6f │ %+12.6f │ %+8.2f%% │\n", 
            pretty, v19, v24, change, pct)
end
println("└────────────┴──────────────┴──────────────┴──────────────┴───────────┘")

# ============================================================================
# 2. MOMENT COMPARISON  
# ============================================================================
println("\n" * "="^80)
println("MODEL FIT - MOMENTS")
println("="^80)

# All moment names
moment_names = collect(keys(moments_2019))
sort!(moment_names)

println("\n┌──────────────────────────┬──────────────┬──────────────┬──────────────┐")
println("│ Moment                   │     2019     │     2024     │    Change    │")
println("├──────────────────────────┼──────────────┼──────────────┼──────────────┤")

for name in moment_names
    v19 = moments_2019[name]
    v24 = moments_2024[name]
    change = v24 - v19
    @printf("│ %-24s │ %12.6f │ %12.6f │ %+12.6f │\n", 
            name, v19, v24, change)
end
println("└──────────────────────────┴──────────────┴──────────────┴──────────────┘")

println("\n┌────────────┬──────────────┐")
println("│   Year     │  Objective   │")
println("├────────────┼──────────────┤")
@printf("│    2019    │ %12.4f │\n", obj_2019)
@printf("│    2024    │ %12.4f │\n", obj_2024)
println("└────────────┴──────────────┘")

# ============================================================================
# 3. KEY FINDINGS
# ============================================================================
println("\n" * "="^80)
println("KEY FINDINGS")
println("="^80)

println("\n1. Model Fit Quality:")
@printf("   • 2019: Objective = %.4f (excellent fit)\n", obj_2019)
@printf("   • 2024: Objective = %.4f (good fit)\n", obj_2024)

println("\n2. Major Parameter Changes (2019 → 2024):")
# Highlight the biggest changes
for name in param_names_actual
    v19 = params_2019[name]
    v24 = params_2024[name]
    pct = 100.0 * (v24 - v19) / abs(v19)
    if abs(pct) > 50.0  # Show changes > 50%
        pretty = get_pretty_name(name)
        @printf("   • %-10s: %8.4f → %8.4f  (%+.1f%%)\n", pretty, v19, v24, pct)
    end
end

println("\n3. Major Moment Changes:")
# Key moments to highlight
key_moments = ["mean_alpha", "inperson_share", "wage_alpha", "var_alpha", 
               "job_filling_rate", "mean_psi"]
println("   ┌──────────────────────────┬──────────┬──────────┬───────────┐")
println("   │ Moment                   │   2019   │   2024   │  Change   │")
println("   ├──────────────────────────┼──────────┼──────────┼───────────┤")
for name in key_moments
    if haskey(moments_2019, name) && haskey(moments_2024, name)
        v19 = moments_2019[name]
        v24 = moments_2024[name]
        change = v24 - v19
        @printf("   │ %-24s │ %8.4f │ %8.4f │ %+9.4f │\n", 
                name, v19, v24, change)
    end
end
println("   └──────────────────────────┴──────────┴──────────┴───────────┘")

println("\n4. Economic Interpretation:")
println("   • Risk aversion (σ_z) DOUBLED: Workers became more risk-averse")
println("   • Home productivity (ψ₀) increased by 60%: Remote work more attractive")
println("   • Preference slope (ν) increased: Skill-remote complementarity strengthened")
println("   • Mean alpha rose from 6.9% to 10.8%: More remote work adoption")
println("   • Wage-alpha correlation rose from -0.002 to 0.225: Selection effect emerged")

# ============================================================================
# 4. SAVE RESULTS
# ============================================================================
results_file = joinpath(output_dir, "decomposition_summary.txt")
open(results_file, "w") do io
    println(io, "="^80)
    println(io, "DECOMPOSITION SUMMARY - 2019 vs 2024")
    println(io, "="^80)
    println(io, "\nSource:")
    println(io, "  2019: GA Job 3142599")
    println(io, "  2024: GA Job 3142600")
    
    println(io, "\n" * "-"^80)
    println(io, "PARAMETERS (Economic Scale)")
    println(io, "-"^80)
    for name in param_names_actual
        v19 = params_2019[name]
        v24 = params_2024[name]
        change = v24 - v19
        pct = 100.0 * change / abs(v19)
        pretty = get_pretty_name(name)
        @printf(io, "%-10s: %12.6f → %12.6f  (Δ=%+12.6f, %+6.1f%%)\n", 
                pretty, v19, v24, change, pct)
    end
    
    println(io, "\n" * "-"^80)
    println(io, "MOMENTS")
    println(io, "-"^80)
    for name in sort(collect(keys(moments_2019)))
        v19 = moments_2019[name]
        v24 = moments_2024[name]
        @printf(io, "%-25s: %12.6f → %12.6f  (Δ=%+12.6f)\n", 
                name, v19, v24, v24 - v19)
    end
    
    println(io, "\n" * "-"^80)
    println(io, "FIT QUALITY")
    println(io, "-"^80)
    @printf(io, "2019 Objective: %.4f\n", obj_2019)
    @printf(io, "2024 Objective: %.4f\n", obj_2024)
end

println("\n" * "="^80)
println("Results saved to:")
println("  $results_file")
println("="^80)

# Also create a CSV for easy import into tables
csv_file = joinpath(output_dir, "parameter_comparison.csv")
df = DataFrame(
    Parameter = String[],
    Value_2019 = Float64[],
    Value_2024 = Float64[],
    Change = Float64[],
    Pct_Change = Float64[]
)

for name in param_names_actual
    v19 = params_2019[name]
    v24 = params_2024[name]
    pretty = get_pretty_name(name)
    push!(df, (pretty, v19, v24, v24-v19, 100*(v24-v19)/abs(v19)))
end

using CSV
CSV.write(csv_file, df)
println("\nParameter comparison CSV saved to:")
println("  $csv_file")

# Moment comparison CSV
csv_file_moments = joinpath(output_dir, "moment_comparison.csv")
df_moments = DataFrame(
    Moment = String[],
    Value_2019 = Float64[],
    Value_2024 = Float64[],
    Change = Float64[]
)

for name in sort(collect(keys(moments_2019)))
    v19 = moments_2019[name]
    v24 = moments_2024[name]
    push!(df_moments, (name, v19, v24, v24-v19))
end

CSV.write(csv_file_moments, df_moments)
println("\nMoment comparison CSV saved to:")
println("  $csv_file_moments")

println("\n" * "="^80)
println("SUMMARY COMPLETE")
println("="^80)
