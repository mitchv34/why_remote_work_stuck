#!/usr/bin/env julia
"""
analyze_alpha_fit.jl
====================

Detailed analysis of why mean_alpha is not matching data.

This script:
1. Loads best parameters
2. Solves model
3. Simulates individual-level data
4. Analyzes alpha distribution in detail
5. Diagnoses mismatch
"""

using Pkg
Pkg.activate("/project/high_tech_ind/searching-flexibility")

using YAML, DataFrames, CSV, Statistics, Printf
using StatsBase

println("="^80)
println("ALPHA MOMENT MISMATCH DIAGNOSIS")
println("="^80)
println()

# Paths
const PROJECT_PATH = "/project/high_tech_ind/why_remote_work_stuck"
const MODEL_DIR = joinpath(PROJECT_PATH, "src", "structural_model")

# Load model
println("Loading model modules...")
include(joinpath(MODEL_DIR, "ModelSetup.jl"))
include(joinpath(MODEL_DIR, "ModelSolver.jl"))
include(joinpath(MODEL_DIR, "ModelEstimation.jl"))
println("✓ Model loaded")
println()

# Load configuration
config_path = joinpath(PROJECT_PATH, "optimization_config.yaml")
config = YAML.load_file(config_path)
config["target_year"] = 2019

# Replace year placeholders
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

# Load data moments
data_moments_file = joinpath(PROJECT_PATH, "results/bootstrap_moments/bootstrap_data_moments_2019.yaml")
data_yaml = YAML.load_file(data_moments_file)
data_moments = Dict(Symbol(k) => Float64(v) for (k,v) in data_yaml["DataMoments"])

println("Data moments:")
println(@sprintf("  mean_alpha: %.6f", data_moments[:mean_alpha]))
println(@sprintf("  var_alpha:  %.6f", data_moments[:var_alpha]))
println(@sprintf("  inperson_share: %.6f", data_moments[:inperson_share]))
println()

# Load best parameters
best_file = joinpath(PROJECT_PATH, "results/global_optimization/final/global_optimization_modified_2019_3144281_best.yaml")
best_yaml = YAML.load_file(best_file)
best_params = best_yaml["parameters_economic_scale"]

println("Best estimated parameters:")
for (k, v) in sort(collect(best_params), by=x->x[1])
    println(@sprintf("  %-6s = %10.4f", k, v))
end
println()
println(@sprintf("Best objective: %.4f", best_yaml["objective"]))
println()

# Model moments from estimation
model_moments_est = best_yaml["moments_selected"]
println("Model moments (from estimation):")
println(@sprintf("  mean_alpha: %.6f (data: %.6f, diff: %+.6f)",
    model_moments_est["mean_alpha"], data_moments[:mean_alpha],
    model_moments_est["mean_alpha"] - data_moments[:mean_alpha]))
println(@sprintf("  var_alpha:  %.6f (data: %.6f, diff: %+.6f)",
    model_moments_est["var_alpha"], data_moments[:var_alpha],
    model_moments_est["var_alpha"] - data_moments[:var_alpha]))
println(@sprintf("  inperson_share: %.6f (data: %.6f, diff: %+.6f)",
    model_moments_est["inperson_share"], data_moments[:inperson_share],
    model_moments_est["inperson_share"] - data_moments[:inperson_share]))
println()

# Initialize and solve model with best parameters
println("Solving model with best parameters...")
prim, res = Main.initializeModel(config)

# Update with best parameters
param_dict = Dict(Symbol(k) => v for (k,v) in best_params)
prim, res = Main.update_primitives_results(prim, res, param_dict)

# Solve
status = Main.solve_model(prim, res; verbose=false)
println(@sprintf("✓ Model solved (status: %s, θ = %.4f)", status, res.θ))
println()

# Load simulation scaffolding
sim_data_path = joinpath(PROJECT_PATH, "data/processed/simulation_scaffolding_2019.feather")
println("Loading simulation data...")
sim_df = Main.simulate_model_data(prim, res, sim_data_path)
println(@sprintf("✓ Simulated %d observations", nrow(sim_df)))
println()

# Analyze alpha distribution in detail
println("="^80)
println("DETAILED ALPHA DISTRIBUTION ANALYSIS")
println("="^80)
println()

# Basic statistics
alpha_values = sim_df.alpha
weights = sim_df.weights

println("Unweighted statistics:")
println(@sprintf("  mean(alpha):   %.6f", mean(alpha_values)))
println(@sprintf("  median(alpha): %.6f", median(alpha_values)))
println(@sprintf("  std(alpha):    %.6f", std(alpha_values)))
println(@sprintf("  min(alpha):    %.6f", minimum(alpha_values)))
println(@sprintf("  max(alpha):    %.6f", maximum(alpha_values)))
println()

# Weighted statistics
weighted_mean = sum(alpha_values .* weights) / sum(weights)
println("Weighted statistics:")
println(@sprintf("  mean(alpha):   %.6f", weighted_mean))
println(@sprintf("  var(alpha):    %.6f", sum((alpha_values .- weighted_mean).^2 .* weights) / sum(weights)))
println()

# Share with alpha = 0 (in-person only)
inperson_share_unweighted = mean(alpha_values .== 0.0)
inperson_share_weighted = sum(weights[alpha_values .== 0.0]) / sum(weights)
println("In-person share (alpha = 0):")
println(@sprintf("  Unweighted: %.6f", inperson_share_unweighted))
println(@sprintf("  Weighted:   %.6f", inperson_share_weighted))
println()

# Quantiles
println("Alpha quantiles:")
for q in [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
    println(@sprintf("  p%.0f: %.6f", q*100, quantile(alpha_values, q)))
end
println()

# Distribution by bins
println("Alpha distribution by bins:")
bins = [0.0, 0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
for i in 1:(length(bins)-1)
    mask = (alpha_values .>= bins[i]) .& (alpha_values .< bins[i+1])
    count = sum(mask)
    share = mean(mask)
    println(@sprintf("  [%.2f, %.2f): %6d obs (%.2f%%)", bins[i], bins[i+1], count, share*100))
end
println()

# By h-skill quintile
println("Mean alpha by skill (h) quintile:")
h_values = sim_df.h_values
h_quintiles = quantile(h_values, [0.2, 0.4, 0.6, 0.8])
for (q, label) in enumerate(["Q1 (lowest)", "Q2", "Q3", "Q4", "Q5 (highest)"])
    if q == 1
        mask = h_values .<= h_quintiles[1]
    elseif q == 5
        mask = h_values .> h_quintiles[4]
    else
        mask = (h_values .> h_quintiles[q-1]) .& (h_values .<= h_quintiles[q])
    end
    println(@sprintf("  %-12s: mean(α) = %.6f, n = %6d", label, mean(alpha_values[mask]), sum(mask)))
end
println()

# By psi-teleworkability quintile
println("Mean alpha by teleworkability (ψ) quintile:")
psi_values = sim_df.psi_values
psi_quintiles = quantile(psi_values[psi_values .> 0], [0.2, 0.4, 0.6, 0.8])
for (q, label) in enumerate(["ψ=0", "Q1 (low)", "Q2", "Q3", "Q4", "Q5 (high)"])
    if q == 1
        mask = psi_values .== 0
    elseif q == 2
        mask = (psi_values .> 0) .& (psi_values .<= psi_quintiles[1])
    elseif q == 6
        mask = psi_values .> psi_quintiles[4]
    else
        mask = (psi_values .> psi_quintiles[q-2]) .& (psi_values .<= psi_quintiles[q-1])
    end
    if sum(mask) > 0
        println(@sprintf("  %-12s: mean(α) = %.6f, n = %6d", label, mean(alpha_values[mask]), sum(mask)))
    end
end
println()

# Compute moments using model function
println("="^80)
println("MOMENTS COMPUTED VIA MODEL FUNCTION")
println("="^80)
println()

model_moments = Main.compute_model_moments_from_simulation(
    prim, res, sim_df;
    apply_wage_adjustment=false
)

println("Comparison:")
println(@sprintf("  %-20s %12s %12s %12s", "Moment", "Data", "Model", "Difference"))
println("-"^80)
for key in [:mean_alpha, :var_alpha, :inperson_share, :mean_psi, :alpha_psi_slope]
    if haskey(data_moments, key) && haskey(model_moments, key)
        println(@sprintf("  %-20s %12.6f %12.6f %12.6f",
            string(key), data_moments[key], model_moments[key],
            model_moments[key] - data_moments[key]))
    end
end
println()

# DIAGNOSIS
println("="^80)
println("DIAGNOSIS: Why mean_alpha doesn't match")
println("="^80)
println()

target_mean_alpha = data_moments[:mean_alpha]
actual_mean_alpha = model_moments[:mean_alpha]
gap = actual_mean_alpha - target_mean_alpha

println(@sprintf("Target (data):  %.6f", target_mean_alpha))
println(@sprintf("Actual (model): %.6f", actual_mean_alpha))
println(@sprintf("Gap:            %.6f (%.1f%% of target)", gap, gap/target_mean_alpha*100))
println()

println("Potential causes:")
println()

println("1. Parameter bounds:")
println("   Check if key parameters are at bounds:")
println(@sprintf("   - μ_z = %.4f (bounds: [-5.0, 5.0])", best_params["μ_z"]))
println(@sprintf("   - σ_z = %.4f (bounds: exp(-2) to exp(1) ≈ [0.14, 2.72])", best_params["σ_z"]))
println(@sprintf("   - ψ₀  = %.4f (bounds: exp(-2.3) to exp(1) ≈ [0.10, 2.72])", best_params["ψ₀"]))
println()
if best_params["μ_z"] < -4.5
    println("   ⚠️  μ_z is near lower bound - may need expansion")
end
if best_params["σ_z"] < 0.0
    println("   ⚠️  σ_z is NEGATIVE - this seems wrong! Should be positive (log scale issue?)")
end

println()
println("2. Model structure issues:")
println(@sprintf("   - In-person share: %.4f (data: %.4f)", model_moments[:inperson_share], data_moments[:inperson_share]))
if model_moments[:inperson_share] > data_moments[:inperson_share] + 0.05
    println("   ⚠️  Model has too many in-person workers")
    println("      → This mechanically lowers mean_alpha")
    println("      → May need stronger preferences for remote work (higher μ_z)")
    println("      → Or lower cost of remote work")
end

println()
println("3. Selection/sorting mechanism:")
println(@sprintf("   - alpha_psi_slope: %.4f (data: %.4f)", model_moments[:alpha_psi_slope], data_moments[:alpha_psi_slope]))
if model_moments[:alpha_psi_slope] < data_moments[:alpha_psi_slope] - 0.03
    println("   ⚠️  Positive sorting (α↔ψ) is weaker than data")
    println("      → High-ψ jobs should have higher α")
    println("      → Check production function complementarity")
end

println()
println("4. Objective function weighting:")
weighted_gap_alpha = gap / (abs(target_mean_alpha) + 1e-10)
println(@sprintf("   - Normalized gap in mean_alpha: %.4f", weighted_gap_alpha))
println("   - If this moment isn't weighted heavily, optimizer may ignore it")
println("   - Check bootstrap_smm_weighting_matrix_2019.csv")

println()
println("="^80)
println("RECOMMENDED FIXES")
println("="^80)
println()

println("SHORT TERM (quickest):")
println("  1. Check if σ_z transformation is correct (should be positive!)")
println("  2. Expand μ_z lower bound to -10 or more")
println("  3. Check if mean_alpha has sufficient weight in objective")
println()

println("MEDIUM TERM:")
println("  4. Adjust ψ₀ bounds to allow more remote work")
println("  5. Check production function parameters for proper complementarity")
println("  6. Run longer optimization (300+ generations)")
println()

println("LONG TERM:")
println("  7. Add mean_alpha as a hard constraint")
println("  8. Consider two-stage estimation (match mean first, then variance)")
println("  9. Check if wage adjustment is needed for selection")
println()

println("="^80)
