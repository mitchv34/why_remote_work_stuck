#!/usr/bin/env julia

"""
test_model_quick.jl
===================

Quick test to verify model works with default parameters.

Usage:
    julia --project=/project/high_tech_ind/searching-flexibility test_model_quick.jl
    YEAR=2024 julia --project=/project/high_tech_ind/searching-flexibility test_model_quick.jl

This script:
1. Loads model with default parameters
2. Solves equilibrium
3. Computes moments
4. Compares to data
"""

using Pkg
Pkg.activate("/project/high_tech_ind/searching-flexibility")

using YAML, DataFrames, CSV, Printf
using Statistics

# Get year from environment or default to 2019
YEAR = parse(Int, get(ENV, "YEAR", "2019"))

println("="^80)
println("QUICK MODEL TEST - YEAR $(YEAR)")
println("="^80)
println()

# Project paths
const SCRIPT_DIR = @__DIR__
const PROJECT_PATH = SCRIPT_DIR
const MODEL_DIR = joinpath(PROJECT_PATH, "src", "structural_model")

# Load model modules
println("Loading model modules...")
include(joinpath(MODEL_DIR, "ModelSetup.jl"))
include(joinpath(MODEL_DIR, "ModelSolver.jl"))
include(joinpath(MODEL_DIR, "ModelEstimation.jl"))
println("✓ Model modules loaded")
println()

# Load configuration
config_path = joinpath(PROJECT_PATH, "optimization_config.yaml")
config = YAML.load_file(config_path)

# Update target year
config["target_year"] = YEAR

# Replace {target_year} placeholders in all paths
function replace_year_placeholders!(d::Dict, year::Int)
    for (k, v) in d
        if v isa String
            d[k] = replace(v, "{target_year}" => string(year))
        elseif v isa Dict
            replace_year_placeholders!(v, year)
        end
    end
end
replace_year_placeholders!(config, YEAR)

println("Configuration loaded for year $(YEAR)")
println()

# Load data moments
data_moments_file = config["TargetMoments"]["data_file"]
data_moments_path = joinpath(PROJECT_PATH, data_moments_file)

println("Loading data moments from:")
println("  $(data_moments_path)")

if !isfile(data_moments_path)
    error("Data moments file not found: $(data_moments_path)")
end

data_moments_yaml = YAML.load_file(data_moments_path)
data_moments_raw = get(data_moments_yaml, "DataMoments", data_moments_yaml)

# Convert to symbol-keyed dict
data_moments = Dict{Symbol, Float64}()
for (k, v) in data_moments_raw
    data_moments[Symbol(k)] = Float64(v)
end

println("✓ Loaded $(length(data_moments)) data moments")
println()

# Initialize model with default parameters
println("Initializing model with default parameters...")
prim, res = Main.initializeModel(config)
println("✓ Model initialized")
println()

# Print key parameters being used
println("Key parameter values (from config):")
println(@sprintf("  aₕ  = %.4f", prim.aₕ))
println(@sprintf("  bₕ  = %.4f", prim.bₕ))
println(@sprintf("  κ₀  = %.4f", prim.κ₀))
println(@sprintf("  A₁  = %.4f", prim.A₁))
println(@sprintf("  μ_z = %.4f", prim.μ_z))
println(@sprintf("  σ_z = %.4f", prim.σ_z))
println(@sprintf("  χ   = %.4f", prim.χ))
println(@sprintf("  ν   = %.4f", prim.ν))
println(@sprintf("  ψ₀  = %.4f", prim.ψ₀))
println(@sprintf("  ϕ   = %.4f", prim.ϕ))
println(@sprintf("  ρ   = %.4f", prim.ρ))
println()

# Solve model
println("Solving model equilibrium...")
println("  This may take 30-60 seconds...")
status = Main.solve_model(prim, res; verbose=false)

if status != :converged
    println("❌ Model did NOT converge!")
    println("   Status: $(status)")
    println()
    println("This is expected with default parameters.")
    println("The model may need parameter tuning to converge properly.")
    exit(1)
else
    println("✓ Model converged successfully!")
    println(@sprintf("  Market tightness θ = %.4f", res.θ))
    println()
end

# Load simulation scaffolding data
sim_data_path_rel = config["TargetMoments"]["simulated_data"]
sim_data_path = joinpath(PROJECT_PATH, sim_data_path_rel)

println("Loading simulation scaffolding data:")
println("  $(sim_data_path)")

if !isfile(sim_data_path)
    error("Simulation data file not found: $(sim_data_path)")
end

sim_df = Main.simulate_model_data(prim, res, sim_data_path)
println("✓ Simulated $(nrow(sim_df)) observations")
println()

# Compute model moments
println("Computing model moments...")
model_moments = Main.compute_model_moments_from_simulation(
    prim, res, sim_df;
    apply_wage_adjustment=false  # Use structural wages only for now
)
println("✓ Computed $(length(model_moments)) model moments")
println()

# Get target moments to compare
moments_to_use = Symbol.(config["TargetMoments"]["moments_to_use"])

# Print comparison table
println("="^80)
println("MOMENT COMPARISON: DATA vs MODEL")
println("="^80)
println()

println(@sprintf("%-30s %12s %12s %12s %10s",
    "Moment", "Data", "Model", "Difference", "% Error"))
println("-"^80)

global total_squared_error = 0.0
global n_compared = 0

for moment_name in moments_to_use
    if haskey(data_moments, moment_name) && haskey(model_moments, moment_name)
        data_val = data_moments[moment_name]
        model_val = model_moments[moment_name]
        diff = model_val - data_val
        pct_error = abs(diff) / (abs(data_val) + 1e-10) * 100

        global total_squared_error += diff^2
        global n_compared += 1

        println(@sprintf("%-30s %12.4f %12.4f %12.4f %9.1f%%",
            string(moment_name), data_val, model_val, diff, pct_error))
    end
end

println("-"^80)
rmse = sqrt(total_squared_error / max(n_compared, 1))
println(@sprintf("Root Mean Squared Error: %.4f (across %d moments)", rmse, n_compared))
println()

# Summary assessment
println("="^80)
println("ASSESSMENT")
println("="^80)
println()

if status == :converged
    println("✅ Model solution: SUCCESS")
else
    println("❌ Model solution: FAILED TO CONVERGE")
end

if n_compared > 0
    global avg_pct_error = 0.0
    for moment_name in moments_to_use
        if haskey(data_moments, moment_name) && haskey(model_moments, moment_name)
            data_val = data_moments[moment_name]
            model_val = model_moments[moment_name]
            pct_error = abs(model_val - data_val) / (abs(data_val) + 1e-10) * 100
            global avg_pct_error += pct_error
        end
    end
    global avg_pct_error /= n_compared

    println(@sprintf("Average absolute percentage error: %.1f%%", avg_pct_error))
    println()

    if avg_pct_error < 20
        println("✅ Moment fit: EXCELLENT (default params are close!)")
    elseif avg_pct_error < 50
        println("⚠️  Moment fit: GOOD (some tuning needed)")
    elseif avg_pct_error < 100
        println("⚠️  Moment fit: MODERATE (parameter estimation recommended)")
    else
        println("❌ Moment fit: POOR (full estimation required)")
    end
else
    println("❌ No moments could be compared")
end

println()
println("="^80)
println("NEXT STEPS")
println("="^80)
println()

if status == :converged && avg_pct_error < 100
    println("The model works! You can now:")
    println("  1. Run full parameter estimation to improve fit")
    println("  2. Test sensitivity to specific parameters")
    println("  3. Run counterfactual simulations")
else
    println("To improve results:")
    println("  1. Run global search estimation (genetic algorithm)")
    println("  2. Check parameter bounds in optimization_config.yaml")
    println("  3. Verify data moments are correct")
end

println()
println("="^80)

# Save results to file
output_file = joinpath(PROJECT_PATH, "test_results_$(YEAR).txt")
open(output_file, "w") do io
    println(io, "="^80)
    println(io, "QUICK MODEL TEST RESULTS - YEAR $(YEAR)")
    println(io, "="^80)
    println(io)
    println(io, "Model Status: $(status)")
    if status == :converged
        println(io, "Market Tightness θ: $(round(res.θ, digits=4))")
    end
    println(io)
    println(io, "="^80)
    println(io, "MOMENT COMPARISON")
    println(io, "="^80)
    println(io)
    println(io, @sprintf("%-30s %12s %12s %12s %10s",
        "Moment", "Data", "Model", "Difference", "% Error"))
    println(io, "-"^80)

    for moment_name in moments_to_use
        if haskey(data_moments, moment_name) && haskey(model_moments, moment_name)
            data_val = data_moments[moment_name]
            model_val = model_moments[moment_name]
            diff = model_val - data_val
            pct_error = abs(diff) / (abs(data_val) + 1e-10) * 100

            println(io, @sprintf("%-30s %12.4f %12.4f %12.4f %9.1f%%",
                string(moment_name), data_val, model_val, diff, pct_error))
        end
    end

    println(io, "-"^80)
    println(io, @sprintf("Root Mean Squared Error: %.4f", rmse))
    println(io, @sprintf("Average absolute %% error: %.1f%%", avg_pct_error))
end

println("Results saved to: $(output_file)")
println()
