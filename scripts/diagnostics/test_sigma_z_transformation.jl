#!/usr/bin/env julia
"""
test_sigma_z_transformation.jl
===============================

Test whether σ_z transformation bug affects:
1. Only saving (cosmetic issue)
2. Also objective evaluation (critical issue)

We'll evaluate the same parameter vector that the GA found and check:
- Does OptimizationObjective.jl correctly transform σ_z?
- Does the model receive positive σ_z?
- Can we reproduce the same objective value?
"""

using Pkg
Pkg.activate("/project/high_tech_ind/searching-flexibility")

using YAML, Printf, DataFrames, CSV

println("="^80)
println("TESTING σ_z TRANSFORMATION DURING OBJECTIVE EVALUATION")
println("="^80)
println()

# Load model
const PROJECT_PATH = "/project/high_tech_ind/why_remote_work_stuck"
const MODEL_DIR = joinpath(PROJECT_PATH, "src", "structural_model")

println("Loading model modules...")
include(joinpath(MODEL_DIR, "ModelSetup.jl"))
include(joinpath(MODEL_DIR, "ModelSolver.jl"))
include(joinpath(MODEL_DIR, "ModelEstimation.jl"))
include(joinpath(PROJECT_PATH, "src", "OptimizationObjective.jl"))
println("✓ Model loaded")
println()

# Load configuration
config_path = joinpath(PROJECT_PATH, "optimization_config.yaml")
config = YAML.load_file(config_path)
config["target_year"] = 2019

function replace_year_placeholders!(d::Dict, year::Int)
    for (k, v) in d
        if v isa String
            d[k] = replace(v, "{target_year}" => string(year))
        elseif v isa Dict
            replace_year_placeholders!(v, year)
        end
    end
end
replace_year_placeholders!(config, 2019)

# Load best parameters from GA
best_file = joinpath(PROJECT_PATH, "results/global_optimization/final/global_optimization_modified_2019_3144281_best.yaml")
best_yaml = YAML.load_file(best_file)

# Get RAW parameters (what GA stored)
raw_params = best_yaml["parameters_raw"]
println("Raw parameters from GA (untransformed):")
for (k, v) in sort(collect(raw_params), by=x->x[1])
    println(@sprintf("  %-6s = %10.6f", k, v))
end
println()

# Get "economic scale" parameters (what GA THINKS it saved)
econ_params_saved = best_yaml["parameters_economic_scale"]
println("Economic scale parameters (as saved by GA):")
for (k, v) in sort(collect(econ_params_saved), by=x->x[1])
    println(@sprintf("  %-6s = %10.6f", k, v))
end
println()
println(@sprintf("⚠️  Note: σ_z = %.6f (NEGATIVE!)", econ_params_saved["σ_z"]))
println()

# Load target moments
data_moments_file = joinpath(PROJECT_PATH, "results/bootstrap_moments/bootstrap_data_moments_2019.yaml")
data_yaml = YAML.load_file(data_moments_file)
target_moments = Dict(Symbol(k) => Float64(v) for (k,v) in data_yaml["DataMoments"])

# Load simulation data
sim_data_path = joinpath(PROJECT_PATH, "data/processed/simulation_scaffolding_2019.feather")

# Initialize model
println("Initializing model...")
prim_base, res_base = Main.initializeModel(config)

# Get moment order and weighting
tm_cfg = config["TargetMoments"]
moments_to_use = Symbol.(tm_cfg["moments_to_use"])
weighting_matrix_path = joinpath(PROJECT_PATH, "results/bootstrap_moments/bootstrap_smm_weighting_matrix_2019.csv")
weighting_matrix = Matrix{Float64}(DataFrame(CSV.File(weighting_matrix_path)))
moment_order = Symbol.(names(DataFrame(CSV.File(weighting_matrix_path))))

# Create context for objective function
p_context = (
    param_names = collect(keys(raw_params)),
    model_config = (prim_base, res_base),
    solver_config = nothing,
    target_moments = target_moments,
    sim_df_scaffold = nothing,
    sim_data_path = sim_data_path,
    weighting_matrix = weighting_matrix,
    moment_order = moment_order,
)

# Prepare parameter vector (in the order that GA uses)
param_names_ordered = ["aₕ", "bₕ", "κ₀", "A₁", "μ_z", "σ_z", "χ", "ν", "ψ₀", "ϕ", "ρ"]
param_vector = Float64[raw_params[p] for p in param_names_ordered]

println("="^80)
println("TEST 1: Evaluate objective with RAW parameters")
println("="^80)
println()

println("Parameter vector (raw scale):")
for (i, name) in enumerate(param_names_ordered)
    println(@sprintf("  %2d. %-6s = %10.6f", i, name, param_vector[i]))
end
println()

# Turn on verbose mode to see transformation
ENV["VERBOSE_EVAL"] = "0"
ENV["DETAILED_VERBOSE_EVAL"] = "0"
ENV["SILENCE_OPT_ERRORS"] = "0"

println("Calling optimization_objective...")
println("(This should internally transform σ_z from raw to economic scale)")
println()

try
    # Call objective function - this should transform parameters internally
    objective_value, moments = optimization_objective(
        param_vector,
        (param_names=param_names_ordered, model_config=(prim_base, res_base),
         target_moments=target_moments, sim_data_path=sim_data_path,
         solver_config=nothing, weighting_matrix=weighting_matrix,
         moment_order=moment_order);
        return_moments=true
    )

    println("✅ Objective evaluation SUCCEEDED!")
    println()
    println(@sprintf("Objective value: %.6f", objective_value))
    println(@sprintf("(GA reported:    %.6f)", best_yaml["objective"]))
    println()

    # Check if moments match
    println("Moment comparison:")
    println(@sprintf("  %-20s %12s %12s %12s", "Moment", "Now", "GA Run", "Difference"))
    println("-"^80)

    ga_moments = best_yaml["moments_selected"]
    for key in [:mean_alpha, :var_alpha, :inperson_share, :mean_psi]
        if haskey(moments, key)
            now_val = moments[key]
            ga_val = ga_moments[string(key)]
            diff = now_val - ga_val
            println(@sprintf("  %-20s %12.6f %12.6f %12.6f",
                string(key), now_val, ga_val, diff))
        end
    end
    println()

    if abs(objective_value - best_yaml["objective"]) < 0.01
        println("✅ CONCLUSION: Objective values match!")
        println()
        println("This means:")
        println("  1. OptimizationObjective.jl CORRECTLY transforms σ_z during evaluation")
        println("  2. The model received POSITIVE σ_z = exp(%.4f) = %.4f", raw_params["σ_z"], exp(raw_params["σ_z"]))
        println("  3. The bug is ONLY in the saving logic (line 1417-1427 of run_ga_optimization.jl)")
        println("  4. The GA optimization itself was WORKING CORRECTLY")
        println()
        println("🔧 FIX NEEDED:")
        println("  - Update run_ga_optimization.jl line 1417 to include σ_z transformation")
        println("  - This is a COSMETIC bug (wrong labeling) not a FUNCTIONAL bug")
        println("  - The optimization results are valid!")
    else
        println("❌ CONCLUSION: Objective values DON'T match")
        println("   This suggests something else is different between runs")
    end

catch e
    println("❌ Objective evaluation FAILED!")
    println()
    println("Error: $e")
    println()

    if occursin("σ_z", string(e)) || occursin("sigma_z", string(e))
        println("The error mentions σ_z, which means:")
        println("  1. OptimizationObjective.jl might NOT be transforming σ_z correctly")
        println("  2. OR the transformation is being skipped in some cases")
        println("  3. This would be a CRITICAL bug affecting the entire optimization")
    end
end

println()
println("="^80)
println("TEST 2: Check what transformation OptimizationObjective.jl applies")
println("="^80)
println()

# Read the source code
obj_file = joinpath(PROJECT_PATH, "src", "OptimizationObjective.jl")
println("Checking transformation logic in OptimizationObjective.jl...")
println()

# Extract σ_z transformation code
lines = readlines(obj_file)
in_transform_block = false
transform_lines = String[]

for (i, line) in enumerate(lines)
    if occursin("σ_z", line) || occursin("sigma_z", line)
        # Show context around σ_z mentions
        start_idx = max(1, i-2)
        end_idx = min(length(lines), i+2)
        println("Line $i (±2 context):")
        for j in start_idx:end_idx
            marker = j == i ? ">>> " : "    "
            println("$marker$(lines[j])")
        end
        println()
    end
end

println()
println("="^80)
println("SUMMARY")
println("="^80)
println()
println("The test will show:")
println("  ✅ If objective evaluates successfully → Bug is only in SAVING")
println("  ❌ If objective fails → Bug is in EVALUATION (critical!)")
println()
