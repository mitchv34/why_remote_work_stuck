#!/usr/bin/env julia

"""
estimate_selection_parameters.jl
=================================

Estimate selection premium parameters (β₁, β₂, β_hα, etc.) by minimizing 
the distance between model moments and data moments.

This script takes the structural model output and finds the optimal selection
adjustment parameters that best match the empirical wage-remote profile.

USAGE:
    cd ga_optimization_standalone
    julia --project=. estimate_selection_parameters.jl --year 2019 --job-id 3142599
    julia --project=. estimate_selection_parameters.jl --year 2024 --job-id 3142600
    
    # Or with custom parameter file
    julia --project=. estimate_selection_parameters.jl --params results/.../best_params.yaml

Environment variables:
    YEAR        Year (2019 or 2024)
    JOB_ID      GA job ID for best parameters
    
Output:
    results/selection_parameters_estimated_<year>.yaml
"""

using Pkg
Pkg.activate(".")

using YAML, JSON3, DataFrames, CSV
using Optimization, OptimizationOptimJL
using Statistics, LinearAlgebra
using Printf, Dates

# Parse arguments
function parse_args()
    year = get(ENV, "YEAR", nothing)
    job_id = get(ENV, "JOB_ID", nothing)
    params_file = nothing
    
    i = 1
    while i <= length(ARGS)
        if ARGS[i] in ["--year", "-y"]
            year = ARGS[i+1]
            i += 2
        elseif ARGS[i] in ["--job-id", "-j"]
            job_id = ARGS[i+1]
            i += 2
        elseif ARGS[i] in ["--params", "-p"]
            params_file = ARGS[i+1]
            i += 2
        else
            i += 1
        end
    end
    
    return year, job_id, params_file
end

YEAR, JOB_ID, PARAMS_FILE = parse_args()

if YEAR === nothing
    error("YEAR required (--year 2019 or --year 2024, or YEAR env var)")
end
YEAR_INT = parse(Int, YEAR)

println("\n" * "="^80)
println("SELECTION PARAMETER ESTIMATION")
println("="^80)
println("Year: $YEAR_INT")
println("Job ID: $(JOB_ID === nothing ? "from params file" : JOB_ID)")
println()

# Include model files
const SCRIPT_DIR = @__DIR__
const PROJECT_PATH = dirname(dirname(SCRIPT_DIR))  # Go up to project root
const MODEL_DIR = joinpath(PROJECT_PATH, "src", "structural_model")

println("Loading model...")
include(joinpath(MODEL_DIR, "ModelSetup.jl"))
include(joinpath(MODEL_DIR, "ModelSolver.jl"))
include(joinpath(MODEL_DIR, "ModelEstimation.jl"))
println("✓ Model loaded")
println()

# Load configuration
config_path = joinpath(PROJECT_PATH, "optimization_config.yaml")
config = YAML.load_file(config_path)

# Update target year in config
config["target_year"] = YEAR_INT

# Replace {target_year} placeholders in paths
function replace_year_placeholders!(d::Dict, year::Int)
    for (k, v) in d
        if v isa String
            d[k] = replace(v, "{target_year}" => string(year))
        elseif v isa Dict
            replace_year_placeholders!(v, year)
        end
    end
end
replace_year_placeholders!(config, YEAR_INT)

# Load data moments
data_moments_file = replace(config["TargetMoments"]["data_file"], "{target_year}" => string(YEAR_INT))
println("Loading data moments from: $data_moments_file")
data_moments = load_moments_from_yaml(data_moments_file)
println("✓ Data moments loaded")
println()

# Load best parameters from GA
if PARAMS_FILE !== nothing
    println("Loading parameters from: $PARAMS_FILE")
    best_params_yaml = YAML.load_file(PARAMS_FILE)
else
    results_dir = joinpath(PROJECT_PATH, "results", "global_optimization", "final")
    best_file = "global_optimization_modified_$(YEAR_INT)_$(JOB_ID)_best.yaml"
    best_path = joinpath(results_dir, best_file)
    println("Loading parameters from: $best_path")
    best_params_yaml = YAML.load_file(best_path)
end

# Extract economic-scale parameters
best_params = best_params_yaml["parameters_economic_scale"]

# Fix σ_z if it's negative (stored in log scale)
if haskey(best_params, "σ_z") && best_params["σ_z"] < 0
    best_params["σ_z"] = exp(best_params["σ_z"])
    println("  Note: Converted σ_z from log scale: $(round(best_params["σ_z"], digits=4))")
end

println("✓ Best parameters loaded")
println()

# Initialize model with best parameters
println("Initializing model with best parameters...")
prim_base, res_base = Main.initializeModel(config)

# Update with best parameters
param_dict = Dict(Symbol(k) => v for (k, v) in best_params)
prim, res = Main.update_primitives_results(prim_base, res_base, param_dict)

# Solve model (modifies res in-place, returns status symbol)
println("Solving model...")
status = Main.solve_model(prim, res; verbose=false)
if status != :converged
    error("Model did not converge! Status: $status")
end
println("✓ Model solved (θ = $(round(res.θ, digits=4)))")
println()

# Load simulation data
sim_data_file = replace(config["TargetMoments"]["simulated_data"], "{target_year}" => string(YEAR_INT))
println("Loading simulation data from: $sim_data_file")
sim_df_base = Main.simulate_model_data(prim, res, sim_data_file)
println("✓ Simulated $(nrow(sim_df_base)) observations")
println()

# Get structural moments (without adjustment)
println("Computing structural moments...")
moments_structural = Main.compute_model_moments_from_simulation(
    prim, res, sim_df_base;
    apply_wage_adjustment=false
)
println("✓ Structural moments computed")
println()

println("Structural vs Data:")
println("-" ^ 80)
for key in [:wage_alpha, :wage_alpha_curvature, :mean_alpha, :var_alpha]
    if haskey(data_moments, key) && haskey(moments_structural, key)
        @printf("  %-25s  Data: %8.4f  Structural: %8.4f  Δ: %8.4f\n", 
                key, data_moments[key], moments_structural[key], 
                data_moments[key] - moments_structural[key])
    end
end
println()

# ============================================================================
# ESTIMATION OBJECTIVE: Find parameters that minimize moment distance
# ============================================================================

"""
Objective function for selection parameter estimation.

Parameters being estimated depend on specification:
- :simple      → [β₁]
- :quadratic   → [β₁, β₂]
- :skill_dependent → [β_α, β_hα]
- :full        → [β₁, β₂, β_hα, β_hα²]
"""
function selection_objective(params_vec, p)
    spec = p[:specification]
    sim_df = p[:sim_df]
    prim = p[:prim]
    res = p[:res]
    year = p[:year]
    target_moments = p[:target_moments]
    moment_keys = p[:moment_keys]
    
    # Unpack parameters based on specification
    if spec == :simple
        β₁ = params_vec[1]
        # Create temporary adjustment function
        adj_fn = (w, α, h) -> w + β₁ * α
        
    elseif spec == :quadratic
        β₁, β₂ = params_vec
        adj_fn = (w, α, h) -> w + β₁*α + β₂*α^2
        
    elseif spec == :skill_dependent
        β_α, β_hα = params_vec
        adj_fn = (w, α, h) -> w + β_α*α + β_hα*h*α
        
    elseif spec == :full
        β₁, β₂, β_hα, β_hα² = params_vec
        adj_fn = (w, α, h) -> w + β₁*α + β₂*α^2 + β_hα*h*α + β_hα²*h*α^2
    else
        error("Unknown specification: $spec")
    end
    
    # Apply manual adjustment (can't use built-in because we're estimating)
    sim_df_adj = copy(sim_df)
    sim_df_adj.wage = adj_fn.(sim_df.wage, sim_df.alpha, sim_df.h_values)
    sim_df_adj.logwage = log.(max.(sim_df_adj.wage, eps(Float64)))
    
    # Compute moments with adjusted wages
    try
        model_moments = Main.compute_model_moments_from_simulation(
            prim, res, sim_df_adj;
            apply_wage_adjustment=false  # Already adjusted manually
        )
        
        # Calculate distance for relevant moments
        distance = 0.0
        for key in moment_keys
            if haskey(model_moments, key) && haskey(target_moments, key)
                diff = model_moments[key] - target_moments[key]
                distance += diff^2
            end
        end
        
        return sqrt(distance)
    catch e
        println("Error in objective: $e")
        return 1e10
    end
end

# ============================================================================
# ESTIMATE FOR DIFFERENT SPECIFICATIONS
# ============================================================================

results = Dict()

println("="^80)
println("ESTIMATING SELECTION PARAMETERS")
println("="^80)
println()

# Specification 1: Simple (just β₁)
println("━"^80)
println("Specification 1: SIMPLE (Linear)")
println("  Model: w_adj = w_struct + β₁·α")
println("  Parameters: [β₁]")
println("  Target: wage_alpha")
println("━"^80)

p_simple = (
    specification = :simple,
    sim_df = sim_df_base,
    prim = prim,
    res = res,
    year = YEAR_INT,
    target_moments = data_moments,
    moment_keys = [:wage_alpha]
)

x0_simple = [0.15]  # Initial guess
prob_simple = OptimizationProblem(selection_objective, x0_simple, p_simple)
sol_simple = solve(prob_simple, NelderMead(); maxiters=500)

β₁_est = sol_simple.u[1]
println("\nEstimated parameters:")
println("  β₁ = $(round(β₁_est, digits=4))")
println("  Final distance: $(round(sol_simple.objective, digits=6))")

results[:simple] = Dict(
    :β₁ => β₁_est,
    :objective => sol_simple.objective,
    :moments_matched => [:wage_alpha]
)
println()

# Specification 2: Quadratic (β₁, β₂)
println("━"^80)
println("Specification 2: QUADRATIC (Full Profile)")
println("  Model: w_adj = w_struct + β₁·α + β₂·α²")
println("  Parameters: [β₁, β₂]")
println("  Target: wage_alpha, wage_alpha_curvature")
println("━"^80)

p_quad = (
    specification = :quadratic,
    sim_df = sim_df_base,
    prim = prim,
    res = res,
    year = YEAR_INT,
    target_moments = data_moments,
    moment_keys = [:wage_alpha, :wage_alpha_curvature]
)

x0_quad = [0.15, -0.18]  # Initial guess
prob_quad = OptimizationProblem(selection_objective, x0_quad, p_quad)
sol_quad = solve(prob_quad, NelderMead(); maxiters=1000)

β₁_est, β₂_est = sol_quad.u
println("\nEstimated parameters:")
println("  β₁ = $(round(β₁_est, digits=4))")
println("  β₂ = $(round(β₂_est, digits=4))")
println("  Final distance: $(round(sol_quad.objective, digits=6))")

results[:quadratic] = Dict(
    :β₁ => β₁_est,
    :β₂ => β₂_est,
    :objective => sol_quad.objective,
    :moments_matched => [:wage_alpha, :wage_alpha_curvature]
)
println()

# Specification 3: Skill-dependent (β_α, β_hα)
println("━"^80)
println("Specification 3: SKILL-DEPENDENT")
println("  Model: w_adj = w_struct + β_α·α + β_hα·h·α")
println("  Parameters: [β_α, β_hα]")
println("  Target: wage_alpha, skill-remote patterns")
println("━"^80)

p_skill = (
    specification = :skill_dependent,
    sim_df = sim_df_base,
    prim = prim,
    res = res,
    year = YEAR_INT,
    target_moments = data_moments,
    moment_keys = [:wage_alpha]  # Could add more moments if available
)

x0_skill = [0.15, 0.20]  # Initial guess
prob_skill = OptimizationProblem(selection_objective, x0_skill, p_skill)
sol_skill = solve(prob_skill, NelderMead(); maxiters=1000)

β_α_est, β_hα_est = sol_skill.u
println("\nEstimated parameters:")
println("  β_α  = $(round(β_α_est, digits=4))")
println("  β_hα = $(round(β_hα_est, digits=4))")
println("  Final distance: $(round(sol_skill.objective, digits=6))")

results[:skill_dependent] = Dict(
    :β_α => β_α_est,
    :β_hα => β_hα_est,
    :objective => sol_skill.objective,
    :moments_matched => [:wage_alpha]
)
println()

# Specification 4: Full (β₁, β₂, β_hα, β_hα²)
println("━"^80)
println("Specification 4: FULL")
println("  Model: w_adj = w_struct + β₁·α + β₂·α² + β_hα·h·α + β_hα²·h·α²")
println("  Parameters: [β₁, β₂, β_hα, β_hα²]")
println("  Target: wage_alpha, wage_alpha_curvature, interactions")
println("━"^80)

p_full = (
    specification = :full,
    sim_df = sim_df_base,
    prim = prim,
    res = res,
    year = YEAR_INT,
    target_moments = data_moments,
    moment_keys = [:wage_alpha, :wage_alpha_curvature]
)

x0_full = [0.15, -0.18, 0.15, -0.05]  # Initial guess
prob_full = OptimizationProblem(selection_objective, x0_full, p_full)
sol_full = solve(prob_full, NelderMead(); maxiters=1500)

β₁_est, β₂_est, β_hα_est, β_hα²_est = sol_full.u
println("\nEstimated parameters:")
println("  β₁   = $(round(β₁_est, digits=4))")
println("  β₂   = $(round(β₂_est, digits=4))")
println("  β_hα  = $(round(β_hα_est, digits=4))")
println("  β_hα² = $(round(β_hα²_est, digits=4))")
println("  Final distance: $(round(sol_full.objective, digits=6))")

results[:full] = Dict(
    :β₁ => β₁_est,
    :β₂ => β₂_est,
    :β_hα => β_hα_est,
    :β_hα² => β_hα²_est,
    :objective => sol_full.objective,
    :moments_matched => [:wage_alpha, :wage_alpha_curvature]
)
println()

# ============================================================================
# VALIDATION: Check fit with estimated parameters
# ============================================================================

println("="^80)
println("VALIDATION: Moment Fit with Estimated Parameters")
println("="^80)
println()

println(@sprintf("%-30s %12s %12s %12s %12s", 
        "Moment", "Data", "Structural", "Adjusted", "Improvement"))
println("-"^80)

# Use quadratic specification for validation (best balance)
β₁_opt = results[:quadratic][:β₁]
β₂_opt = results[:quadratic][:β₂]

sim_df_opt = copy(sim_df_base)
sim_df_opt.wage = sim_df_base.wage .+ β₁_opt .* sim_df_base.alpha .+ β₂_opt .* (sim_df_base.alpha.^2)
sim_df_opt.logwage = log.(max.(sim_df_opt.wage, eps(Float64)))

moments_opt = Main.compute_model_moments_from_simulation(
    prim, res, sim_df_opt;
    apply_wage_adjustment=false
)

for key in [:wage_alpha, :wage_alpha_curvature, :mean_alpha, :var_alpha, :var_logwage]
    if haskey(data_moments, key) && haskey(moments_structural, key) && haskey(moments_opt, key)
        data_val = data_moments[key]
        struct_val = moments_structural[key]
        opt_val = moments_opt[key]
        
        struct_error = abs(struct_val - data_val)
        opt_error = abs(opt_val - data_val)
        improvement = struct_error - opt_error
        
        @printf("%-30s %12.4f %12.4f %12.4f %12.4f %s\n", 
                string(key), data_val, struct_val, opt_val, improvement,
                improvement > 0 ? "✓" : "")
    end
end
println()

# ============================================================================
# SAVE RESULTS
# ============================================================================

output_file = joinpath(PROJECT_PATH, "results", "selection_parameters_estimated_$(YEAR_INT).yaml")
mkpath(dirname(output_file))

output = Dict(
    "year" => YEAR_INT,
    "timestamp" => string(now()),
    "job_id" => JOB_ID,
    "data_moments" => Dict(
        "wage_alpha" => data_moments[:wage_alpha],
        "wage_alpha_curvature" => get(data_moments, :wage_alpha_curvature, NaN)
    ),
    "structural_moments" => Dict(
        "wage_alpha" => moments_structural[:wage_alpha],
        "wage_alpha_curvature" => get(moments_structural, :wage_alpha_curvature, NaN)
    ),
    "estimated_parameters" => Dict(
        "simple" => results[:simple],
        "quadratic" => results[:quadratic],
        "skill_dependent" => results[:skill_dependent],
        "full" => results[:full]
    ),
    "recommended" => "quadratic",
    "notes" => "Parameters estimated by minimizing distance to empirical wage-remote profile"
)

YAML.write_file(output_file, output)

println("="^80)
println("RESULTS SAVED")
println("="^80)
println("Output file: $output_file")
println()
println("✓ Estimation complete!")
println()

# Print summary
println("="^80)
println("SUMMARY: Recommended Parameters (Quadratic Specification)")
println("="^80)
println()
println("Estimated for year $YEAR_INT:")
println("  β₁ (linear):     $(round(results[:quadratic][:β₁], digits=4))")
println("  β₂ (quadratic):  $(round(results[:quadratic][:β₂], digits=4))")
println()
println("To use these in your analysis:")
println("```julia")
println("moments = compute_model_moments_from_simulation(")
println("    prim, res, sim_df;")
println("    apply_wage_adjustment=true,")
println("    wage_adjustment_type=:quadratic")
println(")")
println("```")
println()
println("Note: Update the hardcoded values in ModelEstimation.jl with:")
println("  2019: β₁ = $(round(results[:quadratic][:β₁], digits=4)), β₂ = $(round(results[:quadratic][:β₂], digits=4))")
println()
