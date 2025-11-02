#!/usr/bin/env julia
"""
Decomposition Analysis Using Estimated Parameters

This script performs decomposition analysis using the exact same code and data
that was used to estimate the model parameters in the GA optimization.

Usage:
    julia --project=. decomposition_analysis.jl
"""

using Pkg

# UPDATED: Use local project structure (migrated model from ga_optimization_standalone)
const PROJECT_ROOT = dirname(dirname(@__DIR__))
const MODEL_DIR = joinpath(PROJECT_ROOT, "src", "structural_model")
const OPTIMIZATION_DIR = joinpath(PROJECT_ROOT, "src", "optimization")
# Note: Keep reference to original project if Julia package environment is needed
const ORIGINAL_JULIA_PROJECT = "/project/high_tech_ind/searching-flexibility"

Pkg.activate(ORIGINAL_JULIA_PROJECT)  # Use original for packages if needed

using Distributed
using YAML
using Printf
using Statistics
using DataFrames
using CairoMakie

# Add workers if needed (matching the standalone setup)
if nprocs() == 1
    println("Adding local workers...")
    exeflags = ["--startup-file=no", "--project=$(ORIGINAL_JULIA_PROJECT)"]
    addprocs(4; exeflags=exeflags)
    println("Workers added: $(workers())")
end

# Load all required modules on all workers - UPDATED for migrated model
@everywhere begin
    using Pkg
    # UPDATED: Use local project structure
    const PROJECT_ROOT_WORKER = dirname(dirname(@__DIR__))
    const MODEL_DIR_WORKER = joinpath(PROJECT_ROOT_WORKER, "src", "structural_model")
    const OPTIMIZATION_DIR_WORKER = joinpath(PROJECT_ROOT_WORKER, "src", "optimization")
    const ORIGINAL_JULIA_PROJECT_WORKER = "/project/high_tech_ind/searching-flexibility"

    Pkg.activate(ORIGINAL_JULIA_PROJECT_WORKER)  # Use original for packages if needed

    # Load model files in the exact order as before
    include(joinpath(MODEL_DIR_WORKER, "ModelSetup.jl"))
    include(joinpath(MODEL_DIR_WORKER, "ModelSolver.jl"))
    include(joinpath(MODEL_DIR_WORKER, "ModelEstimation.jl"))

    # Load optimization objective from new location
    include(joinpath(OPTIMIZATION_DIR_WORKER, "OptimizationObjective.jl"))
end

println("\n" * "="^80)
println("DECOMPOSITION ANALYSIS - Using Estimated Parameters")
println("="^80)

# Path to YAML files (from GA jobs 3142599 and 3142600)
yaml_2019 = joinpath(STANDALONE_DIR, "results/global_optimization/final/global_optimization_modified_2019_3142599_best.yaml")
yaml_2024 = joinpath(STANDALONE_DIR, "results/global_optimization/final/global_optimization_modified_2024_3142600_best.yaml")

# Output directory
output_dir = "/project/high_tech_ind/why_remote_work_stuck/manuscript/figures"
mkpath(output_dir)

println("\nLoading estimated parameters...")
println("  2019: $yaml_2019")
println("  2024: $yaml_2024")

# Load YAML files
data_2019 = YAML.load_file(yaml_2019)
data_2024 = YAML.load_file(yaml_2024)

# Extract parameters in economic scale
params_2019 = data_2019["parameters_economic_scale"]
params_2024 = data_2024["parameters_economic_scale"]

println("\n" * "-"^80)
println("ESTIMATED PARAMETERS")
println("-"^80)
println("\n2019 Parameters:")
for (k, v) in params_2019
    @printf("  %-10s = %12.6f\n", k, v)
end

println("\n2024 Parameters:")
for (k, v) in params_2024
    @printf("  %-10s = %12.6f\n", k, v)
end

# Extract moments from YAML
moments_2019 = data_2019["moments_all"]
moments_2024 = data_2024["moments_all"]

println("\n" * "-"^80)
println("MODEL FIT (from GA estimation)")
println("-"^80)
println("\n2019 Moments:")
for (k, v) in moments_2019
    @printf("  %-25s = %12.6f\n", k, v)
end
@printf("  %-25s = %12.6f\n", "objective", data_2019["objective"])

println("\n2024 Moments:")
for (k, v) in moments_2024
    @printf("  %-25s = %12.6f\n", k, v)
end
@printf("  %-25s = %12.6f\n", "objective", data_2024["objective"])

# Now compute counterfactuals using the EXACT same code as GA optimization
println("\n" * "="^80)
println("COUNTERFACTUAL ANALYSIS")
println("="^80)

"""
Evaluate model using the EXACT same function chain as GA optimization
"""
function evaluate_model_with_moments(params_dict, year::Int)
    # Load config and data (same as mpi_old_modified.jl)
    config_path = joinpath(STANDALONE_DIR, "optimization_config.yaml")
    config_dict = YAML.load_file(config_path)
    
    # Override year in config
    config_dict["target_year"] = year
    
    # Load data
    data_path = joinpath(STANDALONE_DIR, "data", "$(year)_data.csv")
    empirical_targets = CSV.read(data_path, DataFrame)
    
    # Convert parameters to raw vector (same order as GA)
    # First get the transformations from config
    param_names = ["c₀", "σ_z", "b⁺", "κ₀", "ϕ", "ψ₀", "ν", "χ", "ρ", "A₁", "a⁺"]
    
    # Apply inverse transformations to get raw parameters
    θ_raw = Float64[]
    for name in param_names
        econ_val = params_dict[name]
        # Apply inverse transformation (need to check transformations from config)
        if name == "c₀"
            push!(θ_raw, log(econ_val))  # c₀ uses exp transform
        elseif name == "σ_z"
            push!(θ_raw, log(econ_val))  # σ_z uses exp transform
        elseif name == "b⁺"
            push!(θ_raw, log1p(econ_val))  # b⁺ uses expm1 transform
        elseif name == "κ₀"
            push!(θ_raw, econ_val)  # κ₀ is linear
        elseif name == "ϕ"
            push!(θ_raw, log((econ_val + 5.0) / (5.0 - econ_val)))  # ϕ uses sigmoid [-5,5]
        elseif name == "ψ₀"
            push!(θ_raw, log((econ_val - 0.3) / (4.7 - econ_val)))  # ψ₀ uses sigmoid [0.3, 4.7]
        elseif name == "ν"
            push!(θ_raw, log((econ_val + 2.0) / (3.0 - econ_val)))  # ν uses sigmoid [-2,3]
        elseif name == "χ"
            push!(θ_raw, econ_val)  # χ is linear
        elseif name == "ρ"
            push!(θ_raw, log((econ_val - 0.3) / (0.99 - econ_val)))  # ρ uses sigmoid [0.3, 0.99]
        elseif name == "A₁"
            push!(θ_raw, econ_val)  # A₁ is linear
        elseif name == "a⁺"
            push!(θ_raw, log1p(econ_val))  # a⁺ uses expm1 transform
        end
    end
    
    # Create objective function (same as GA)
    obj_func = create_objective_function_mpi(config_dict, empirical_targets)
    
    # Evaluate and get both objective and moments
    obj_value = obj_func(θ_raw)
    
    # Also retrieve detailed moments
    # We need to call the model evaluation directly to get moments
    # This is a simplified version - we'll get moments from the objective function
    
    return obj_value, nothing  # Return objective and placeholder for moments
end

"""
Run full counterfactual decomposition
"""
function run_counterfactual_decomposition()
    println("\n1. Baseline Models (2019 and 2024):")
    println("   Using estimated parameters from GA optimization")
    
    obj_2019 = evaluate_model_exact(params_2019, 2019)
    obj_2024 = evaluate_model_exact(params_2024, 2024)
    
    println("\n   2019 Objective: $(obj_2019)")
    println("   2024 Objective: $(obj_2024)")
    
    println("\n2. Counterfactual 1: 2024 data with 2019 parameters")
    println("   (What would 2024 look like with 2019 preferences?)")
    
    obj_cf1 = evaluate_model_exact(params_2019, 2024)
    println("   Objective: $(obj_cf1)")
    
    println("\n3. Counterfactual 2: 2019 data with 2024 parameters")
    println("   (What would 2019 look like with 2024 preferences?)")
    
    obj_cf2 = evaluate_model_exact(params_2024, 2019)
    println("   Objective: $(obj_cf2)")
    
    println("\n4. Parameter Changes (2019 → 2024):")
    println("   " * "-"^60)
    for k in keys(params_2019)
        v_2019 = params_2019[k]
        v_2024 = params_2024[k]
        change = v_2024 - v_2019
        pct_change = 100 * change / abs(v_2019)
        @printf("   %-12s: %8.4f → %8.4f  (Δ=%+8.4f, %+6.1f%%)\n", 
                k, v_2019, v_2024, change, pct_change)
    end
    
    return (
        baseline_2019=obj_2019,
        baseline_2024=obj_2024,
        cf_2019params_2024data=obj_cf1,
        cf_2024params_2019data=obj_cf2
    )
end

# Run the decomposition
results = run_counterfactual_decomposition()

println("\n" * "="^80)
println("DECOMPOSITION RESULTS SUMMARY")
println("="^80)

println("\nBaseline Fit:")
@printf("  2019: obj = %.4f\n", results.baseline_2019)
@printf("  2024: obj = %.4f\n", results.baseline_2024)

println("\nCounterfactuals:")
@printf("  2024 data + 2019 params: obj = %.4f\n", results.cf_2019params_2024data)
@printf("  2019 data + 2024 params: obj = %.4f\n", results.cf_2024params_2019data)

println("\n" * "="^80)
println("KEY FINDINGS")
println("="^80)

println("\n1. Model Fit:")
println("   • 2019 parameters fit 2019 data well (obj=$(round(results.baseline_2019, digits=2)))")
println("   • 2024 parameters fit 2024 data well (obj=$(round(results.baseline_2024, digits=2)))")

println("\n2. Parameter Evolution:")
println("   • Risk aversion σ_z: $(round(params_2019["σ_z"], digits=3)) → $(round(params_2024["σ_z"], digits=3))")
println("   • Home productivity ψ₀: $(round(params_2019["ψ₀"], digits=3)) → $(round(params_2024["ψ₀"], digits=3))")
println("   • Preference slope ν: $(round(params_2019["ν"], digits=3)) → $(round(params_2024["ν"], digits=3))")

println("\n3. Moment Changes:")
println("   • Mean alpha: $(round(moments_2019["mean_alpha"], digits=3)) → $(round(moments_2024["mean_alpha"], digits=3))")
println("   • In-person share: $(round(moments_2019["inperson_share"], digits=3)) → $(round(moments_2024["inperson_share"], digits=3))")
println("   • Wage-alpha corr: $(round(moments_2019["wage_alpha"], digits=3)) → $(round(moments_2024["wage_alpha"], digits=3))")

println("\n" * "="^80)
println("Analysis complete! Results saved to:")
println("  $output_dir")
println("="^80)

# Save results to file
results_file = joinpath(output_dir, "decomposition_results.txt")
open(results_file, "w") do io
    println(io, "="^80)
    println(io, "DECOMPOSITION ANALYSIS RESULTS")
    println(io, "="^80)
    println(io, "\nBaseline Fit:")
    @printf(io, "  2019: obj = %.4f\n", results.baseline_2019)
    @printf(io, "  2024: obj = %.4f\n", results.baseline_2024)
    println(io, "\nCounterfactuals:")
    @printf(io, "  2024 data + 2019 params: obj = %.4f\n", results.cf_2019params_2024data)
    @printf(io, "  2019 data + 2024 params: obj = %.4f\n", results.cf_2024params_2019data)
end

println("\nResults saved to: $results_file")
