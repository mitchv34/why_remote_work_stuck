#!/usr/bin/env julia

# ============================================================================
# decompose_outcome_changes_v2.jl
#
# Purpose:
#   Decomposes changes in key model outcomes (e.g., mean_alpha, inperson_share)
#   between two estimated solutions (2019 vs. 2024) into contributions from
#   different groups of parameters.
#
# This version uses optimization_objective (like local_search_standalone.jl)
# for consistent evaluation with the optimization framework.
#
# Features:
#   - Performs TWO types of decomposition:
#     1. Simultaneous: Each group changed independently (vs 2019 baseline)
#     2. Cumulative: Groups changed sequentially (2019 → 2024 path)
#   
#   - Saves comprehensive simulated micro-data for ALL parameter combinations:
#     #! baseline_2019.feather, baseline_2024.feather
#     #! simultaneous_GROUP.feather (6 datasets: tfp, demographics, technology, 
#       preferences, market, psi_dist)
#     #! cumulative_after_GROUP.feather (6 datasets showing sequential accumulation)
#     #! Total: 14 complete micro-datasets
#   
#   - All datasets saved to: results/reporting/simulated_data/
#   - Each dataset contains individual-level wages, alphas, matches, etc.
#   - Perfect for counterfactual analysis and distributional studies
#   - Designed for interactive REPL use with immediate data availability
#
# Dataset Naming Convention:
#   - baseline_YEAR: Estimated parameters for that year
#   - simultaneous_GROUP: Only GROUP params changed to 2024 (vs 2019 base)
#   - cumulative_after_GROUP: All params up to GROUP changed to 2024
# ============================================================================

using YAML, Arrow, DataFrames, Statistics, Printf, Dates, PrettyTables, LinearAlgebra, CSV
using CairoMakie, LaTeXStrings

# --- Project Setup ---
const SCRIPT_DIR = @__DIR__
const PROJECT_ROOT = joinpath(SCRIPT_DIR, "..", "..")
# UPDATED: Use local structural model (migrated from ga_optimization_standalone)
const MODEL_DIR = joinpath(PROJECT_ROOT, "src", "structural_model")
const OPTIMIZATION_DIR = joinpath(PROJECT_ROOT, "src", "optimization")

# Include required model files
include(joinpath(MODEL_DIR, "ModelSetup.jl"))
include(joinpath(MODEL_DIR, "ModelSolver.jl"))
include(joinpath(MODEL_DIR, "ModelEstimation.jl"))
include(joinpath(OPTIMIZATION_DIR, "OptimizationObjective.jl"))

# Suppressor for quiet execution
const _HAVE_SUPPRESSOR = let ok = false; try; @eval using Suppressor; ok = true; catch; end; ok; end
_quiet(f::Function; enabled::Bool=true) = (enabled && _HAVE_SUPPRESSOR) ? Suppressor.@suppress(f()) : f()

println("="^80)
println("Running Outcome Decomposition Analysis (2019 vs. 2024)")
println("="^80)

# ============================================================================
# PARAMETER OVERRIDE CONFIGURATION
# ============================================================================
# Set to true to use hardcoded parameters instead of loading from YAML files
const USE_MANUAL_PARAMS = false  # Set to false to use GA results

# Manual parameter values (economic scale)
# Edit these to test different parameter combinations
MANUAL_PARAMS_2019 = Dict{String,Float64}(
    # TFP
    "A₁" => 14.196514517747925,
    
    # Demographics  
    "aₕ" => 4.911567091226502,
    "bₕ" => 4.118185388781068,
    
    # Technology
    "ψ₀" => 0.3924100607723828,
    "ϕ" => 0.3,         # Not provided - using default
    "ν" => 0.0317357238324833,
    "ρ" => 0.9991103511998998,
    
    # Preferences
    "χ" => 0.6344676414489654,
    "c₀" => 0.008750779382860898,
    "σ" => 1.2539403441367,
    
    # Market
    "κ₀" => 1674.6705505302357,
    "κ₁" => 1.0,        # From ModelParameters in config
    "γ₀" => 1.0,        # From ModelParameters in config
    "γ₁" => 0.7668,     # From ModelParameters in config
    "β" => 0.996,       # From ModelParameters in config
    "δ" => 0.011,       # From ModelParameters in config
    "ξ" => 0.2,         # From ModelParameters in config
    "b" => 0.4,         # From ModelParameters in config
    "A₀" => 0.0,        # From ModelParameters in config
)

MANUAL_PARAMS_2024 = Dict{String,Float64}(
    # TFP
    "A₁" => 16.448478214723785,
    
    # Demographics
    "aₕ" => 4.209031866891276,
    "bₕ" => 4.964022908152634,
    
    # Technology
    "ψ₀" => 0.5711643696128443,
    "ϕ" => 1.5,         # From ModelParameters in config
    "ν" => 0.038533239284894924,
    "ρ" => 0.9988913348391208,
    
    # Preferences
    "χ" => 0.4094569417188252,
    "c₀" => 0.009826281321788664,
    "σ" => 1.6286335331577646,
    
    # Market
    "κ₀" => 1638.3345575749654,
    "κ₁" => 1.0,        # From ModelParameters in config
    "γ₀" => 1.0,        # From ModelParameters in config
    "γ₁" => 0.7668,     # From ModelParameters in config
    "β" => 0.996,       # From ModelParameters in config
    "δ" => 0.011,       # From ModelParameters in config
    "ξ" => 0.2,         # From ModelParameters in config
    "b" => 0.4,         # From ModelParameters in config
    "A₀" => 0.0,        # From ModelParameters in config
)

# ============================================================================
# End of parameter override section
# ============================================================================

# --- Configuration ---
outcomes_to_analyze = [:mean_alpha, :inperson_share]

# Define parameter groups for decomposition
param_groups = Dict{Symbol,Vector{Symbol}}(
    :preferences => [:χ, :μ_z, :σ_z],
    :tfp => [:A₁],
    :psi_dist => [:ψ_pdf], # Handled by year-specific config
    :technology => [:ψ₀, :ϕ, :ν, :ρ],
    :market => [:κ₀, :κ₁, :γ₀, :γ₁, :β, :δ, :ξ, :b],
    :demographics => [:aₕ, :bₕ]
)

# --- File Paths ---
results_path_2019 = joinpath(GA_RESULTS_DIR, "results", "global_optimization", "final", "global_optimization_modified_2019_3143203_best.yaml")
results_path_2024 = joinpath(GA_RESULTS_DIR, "results", "global_optimization", "final", "global_optimization_modified_2024_3143204_best.yaml")
config_path = joinpath(GA_RESULTS_DIR, "optimization_config.yaml")

if USE_MANUAL_PARAMS
    println("\n⚠️  USING MANUAL PARAMETER OVERRIDE")
    println("    Edit MANUAL_PARAMS_2019 and MANUAL_PARAMS_2024 in script to change values")
else
    println("\nUsing result files:")
    println("  2019: $(results_path_2019)")
    println("  2024: $(results_path_2024)")
end

# --- Load Base Config ---
println("\nLoading configuration...")
base_config = YAML.load_file(config_path)
fixed_params_config = get(base_config, "ModelParameters", Dict())

# --- Load Parameters (Economic Scale) ---
if USE_MANUAL_PARAMS
    println("\n⚠️  Loading MANUAL parameters from script...")
    
    # Use manual parameters
    p19_econ = copy(MANUAL_PARAMS_2019)
    p24_econ = copy(MANUAL_PARAMS_2024)
    
    # Add any fixed parameters not specified in manual params
    for (k, v) in fixed_params_config
        k_str = String(k)
        if !haskey(p19_econ, k_str)
            try; p19_econ[k_str] = Float64(v); catch; end
        end
        if !haskey(p24_econ, k_str)
            try; p24_econ[k_str] = Float64(v); catch; end
        end
    end
    
    println("  Manual 2019 parameters: $(length(p19_econ)) values")
    println("  Manual 2024 parameters: $(length(p24_econ)) values")
    
else
    println("Loading parameters from YAML files...")
    
    # Load 2019 parameters
    y19 = YAML.load_file(results_path_2019)
    blk19 = get(y19, "parameters", get(y19, "parameters_economic_scale", get(y19, "best_params_econ", y19)))
    p19_econ = Dict{String,Float64}()
    for (k, v) in fixed_params_config
        try; p19_econ[String(k)] = Float64(v); catch; end
    end
    for (k, v) in blk19
        try; p19_econ[String(k)] = Float64(v); catch; end
    end

    # Load 2024 parameters  
    y24 = YAML.load_file(results_path_2024)
    blk24 = get(y24, "parameters", get(y24, "parameters_economic_scale", get(y24, "best_params_econ", y24)))
    p24_econ = Dict{String,Float64}()
    for (k, v) in fixed_params_config
        try; p24_econ[String(k)] = Float64(v); catch; end
    end
    for (k, v) in blk24
        try; p24_econ[String(k)] = Float64(v); catch; end
    end

    println("  Loaded $(length(p19_econ)) parameters for 2019")
    println("  Loaded $(length(p24_econ)) parameters for 2024")
end

# --- Helper: Convert Economic to Raw Scale ---
function econ_to_raw(pname::String, econ_val::Float64, econ_dict::Dict{String,Float64})
    pname_sym = Symbol(pname)
    if pname_sym == :aₕ
        return log(econ_val)
    elseif pname_sym == :bₕ
        aₕ_econ = haskey(econ_dict, "aₕ") ? econ_dict["aₕ"] : 1.0
        raw_aₕ = log(aₕ_econ)
        return log(econ_val) - raw_aₕ
    elseif pname_sym in (:c₀, :ψ₀, :ϕ, :ν, :σ)
        return log(econ_val)
    elseif pname_sym == :μ
        return log(econ_val - 1.0)
    elseif pname_sym == :ρ
        return log(1.0 - econ_val)
    elseif pname_sym in (:χ, :κ₀, :A₁, :A₀, :κ₁, :γ₀, :γ₁, :β, :δ, :ξ, :b)
        return econ_val
    else
        @warn "Unknown parameter transformation for $(pname) - assuming no transformation"
        return econ_val
    end
end

# Get parameter list from LocalSearchConfig
local_search_params = try
    local_cfg_params = get(base_config, "LocalSearchConfig", Dict())
    param_cfg = get(local_cfg_params, "parameters", Dict())
    String.(get(param_cfg, "names", String[]))
catch e
    println("[WARN] Could not read LocalSearchConfig.parameters.names: $e")
    collect(String, keys(p24_econ))
end

param_names = local_search_params
println("  Using $(length(param_names)) parameters: $(param_names)")

# --- Define SolverConfig if Needed ---
if !(@isdefined SolverConfig)
    mutable struct SolverConfig{T}
        tol::T
        max_iter::Int
        verbose::Bool
        print_freq::Int
        λ_S_init::T
        λ_u_init::T
        initial_S::Any
    end
end

# --- Helper: Build Evaluation Context for a Year ---
function build_context_for_year(year::Int, base_cfg::Dict)
    # Expand placeholders
    function _expand_placeholders!(node, year_str::String)
        if isa(node, Dict)
            for (k,v) in collect(node)
                if isa(v, AbstractString) && occursin("{target_year}", v)
                    node[k] = replace(v, "{target_year}" => year_str)
                elseif isa(v, Dict) || isa(v, Vector)
                    _expand_placeholders!(v, year_str)
                end
            end
        elseif isa(node, Vector)
            for i in eachindex(node)
                v = node[i]
                if isa(v, AbstractString) && occursin("{target_year}", v)
                    node[i] = replace(v, "{target_year}" => year_str)
                elseif isa(v, Dict) || isa(v, Vector)
                    _expand_placeholders!(v, year_str)
                end
            end
        end
        return node
    end
    
    cfg = deepcopy(base_cfg)
    _expand_placeholders!(cfg, string(year))
    cfg["target_year"] = year
    
    # Helper for path expansion
    _expand(path) = path === nothing ? nothing : begin
        p2 = replace(path, "{target_year}" => string(year))
        isabspath(p2) ? p2 : joinpath(GA_RESULTS_DIR, p2)
    end
    
    # Load target moments
    tm_cfg = cfg["TargetMoments"]
    data_file = _expand(get(tm_cfg, "data_file", nothing))
    raw_yaml = YAML.load_file(data_file)
    raw_moments = haskey(raw_yaml, "DataMoments") ? raw_yaml["DataMoments"] : (haskey(raw_yaml, "moments") ? raw_yaml["moments"] : raw_yaml)
    
    moments_to_use = get(tm_cfg, "moments_to_use", String[])
    TARGET_MOMENTS = Dict{Symbol,Float64}()
    for m in moments_to_use
        if haskey(raw_moments, m)
            v = try Float64(raw_moments[m]) catch; NaN end
            isfinite(v) && (TARGET_MOMENTS[Symbol(m)] = v)
        end
    end
    
    # Load weighting matrix (UPDATED: use local bootstrap moments)
    bootstrap_diagonal_path = joinpath(PROJECT_ROOT, "results", "bootstrap_moments", "bootstrap_moment_std_inv_$(year).csv")
    wm_path = isfile(bootstrap_diagonal_path) ? bootstrap_diagonal_path : _expand(get(tm_cfg, "weighting_matrix", nothing))
    
    if wm_path !== nothing && isfile(wm_path)
        dfW = DataFrame(CSV.File(wm_path))
        if "moment" in names(dfW) && "std_inv" in names(dfW)
            available_moments = Symbol.(dfW.moment)
            target_moment_keys = collect(keys(TARGET_MOMENTS))
            valid_idx = Int[]
            valid_moments = Symbol[]
            for (i, m) in enumerate(available_moments)
                if m in target_moment_keys
                    push!(valid_idx, i)
                    push!(valid_moments, m)
                end
            end
            weights = dfW.std_inv[valid_idx]
            WEIGHTING_MATRIX = Diagonal(weights)
            MOMENT_ORDER = valid_moments
        else
            error("Unexpected weighting matrix format")
        end
    else
        MOMENT_ORDER = collect(keys(TARGET_MOMENTS))
        WEIGHTING_MATRIX = Matrix{Float64}(I(length(MOMENT_ORDER)))
    end
    
    # Load simulation scaffold
    SIM_DATA_PATH = _expand(get(tm_cfg, "simulated_data", nothing))
    sim_df_scaffold = try
        Arrow.Table(SIM_DATA_PATH) |> DataFrame
    catch e
        nothing
    end
    
    # Initialize model
    println("    Initializing model for year $(year)...")
    prim_base, res_base = _quiet() do
        initializeModel(cfg)
    end
    
    # Solver config
    solver_opts = get(cfg, "ModelSolverOptions", Dict())
    solver_config = SolverConfig{Float64}(
        get(solver_opts, "tol", 1e-6),
        get(solver_opts, "max_iter", 250_000),
        get(solver_opts, "verbose", false),
        get(solver_opts, "print_freq", 100),
        get(solver_opts, "lambda_S_init", 0.01),
        get(solver_opts, "lambda_u_init", 0.01),
        get(solver_opts, "initial_S", nothing)
    )
    
    println("    ✓ Context for $(year) ready")
    
    return (
        param_names      = param_names,
        model_config     = (prim_base, res_base),
        solver_config    = solver_config,
        target_moments   = TARGET_MOMENTS,
        sim_df_scaffold  = sim_df_scaffold,
        sim_data_path    = SIM_DATA_PATH,
        weighting_matrix = WEIGHTING_MATRIX,
        moment_order     = MOMENT_ORDER,
    )
end

# --- Build Contexts for Both Years ---
println("\nBuilding evaluation contexts...")
println("Building context for 2019...")
context_2019 = build_context_for_year(2019, base_config);

println("\nBuilding context for 2024...")
context_2024 = build_context_for_year(2024, base_config);

println("\n✓ Both contexts ready\n")

# --- Helper: Evaluate Parameters ---
function evaluate_params(econ_params::Dict{String,Float64}, context, year::Int; outcomes::Vector{Symbol}, return_simdata::Bool=true)
    # Convert economic to raw
    raw_vec = Float64[]
    for pname in param_names
        if haskey(econ_params, pname)
            push!(raw_vec, econ_to_raw(pname, econ_params[pname], econ_params))
        else
            # Use default from fixed params
            pname_sym = Symbol(pname)
            econ_val = if haskey(fixed_params_config, pname)
                Float64(fixed_params_config[pname])
            elseif haskey(fixed_params_config, pname_sym)
                Float64(fixed_params_config[pname_sym])
            else
                error("Parameter '$(pname)' not found")
            end
            push!(raw_vec, econ_to_raw(pname, econ_val, econ_params))
        end
    end
    
    # Evaluate via optimization_objective - always get simulated data
    obj, moments, sim_df = _quiet() do
        optimization_objective(raw_vec, context; return_moments=true, return_simulated_data=true)
    end
    
    # Extract requested outcomes
    result = Dict{Symbol,Float64}()
    for outcome in outcomes
        if haskey(moments, outcome)
            result[outcome] = moments[outcome]
        else
            result[outcome] = NaN
        end
    end
    
    # Always return tuple
    return result, (return_simdata ? sim_df : nothing)
end

# --- Calculate Baselines ---
println("\nCalculating baseline outcomes...")
base_2019_outcomes, base_2019_sim_data = evaluate_params(p19_econ, context_2019, 2019; outcomes=outcomes_to_analyze);
base_2024_outcomes, base_2024_sim_data = evaluate_params(p24_econ, context_2024, 2024; outcomes=outcomes_to_analyze);

# Dictionary to store all simulated datasets
simulated_data_dict = Dict{String, DataFrame}();
simulated_data_dict["baseline_2019"] = base_2019_sim_data;
simulated_data_dict["baseline_2024"] = base_2024_sim_data;

println("\n--- Baseline Results ---")
baseline_data = []
for o in outcomes_to_analyze
    push!(baseline_data, [
        string(o),
        @sprintf("%.6f", base_2019_outcomes[o]),
        @sprintf("%.6f", base_2024_outcomes[o])
    ])
end

baseline_matrix = permutedims(reduce(hcat, baseline_data))
pretty_table(baseline_matrix, header=["Outcome", "2019 Baseline", "2024 Baseline"], alignment=:l)

# --- Simultaneous Decomposition ---
println("\n--- Simultaneous Decomposition (vs. 2019 Base) ---")
simultaneous_contrib = Dict(o => Dict{Symbol,Float64}() for o in outcomes_to_analyze)

for (group, keys) in param_groups
    println("  Processing group: $(group)")
    
    # Start with 2019 parameters
    mix = copy(p19_econ)
    
    # Swap parameters for the current group to 2024 values
    for k in keys
        k_str = String(k)
        if haskey(p24_econ, k_str)
            mix[k_str] = p24_econ[k_str]
        end
    end
    
    # For psi_dist, use 2024 context; otherwise use 2019 context
    current_context = (group == :psi_dist) ? context_2024 : context_2019
    current_year = (group == :psi_dist) ? 2024 : 2019
    
    new_vals, new_sim_data = evaluate_params(mix, current_context, current_year; outcomes=outcomes_to_analyze, return_simdata=true)
    
    # Save simulated data for this group
    simulated_data_dict["simultaneous_$(group)"] = new_sim_data
    
    for o in outcomes_to_analyze
        simultaneous_contrib[o][group] = new_vals[o] - base_2019_outcomes[o]
    end
end

# --- Cumulative Decomposition ---
println("\n--- Cumulative Decomposition (2019 -> 2024) ---")
cumulative_contrib = Dict(o => Dict{Symbol,Float64}() for o in outcomes_to_analyze)
group_order = [:tfp, :demographics, :technology, :preferences, :market, :psi_dist]

cumulative_params = copy(p19_econ)
global last_outcomes = base_2019_outcomes

for group in group_order
    global last_outcomes
    println("  Adding group: $(group)")
    
    # Update parameters for the current group
    for k in param_groups[group]
        k_str = String(k)
        if haskey(p24_econ, k_str)
            cumulative_params[k_str] = p24_econ[k_str]
        end
    end
    
    # Always use 2024 context for cumulative path
    new_outcomes, new_sim_data = evaluate_params(cumulative_params, context_2024, 2024; outcomes=outcomes_to_analyze, return_simdata=true)
    
    # Save simulated data for this cumulative step
    simulated_data_dict["cumulative_after_$(group)"] = new_sim_data
    
    for o in outcomes_to_analyze
        cumulative_contrib[o][group] = new_outcomes[o] - last_outcomes[o]
    end
    last_outcomes = new_outcomes
end

# --- Save Results to YAML ---
output_data = Dict(
    "metadata" => Dict(
        "script" => "decompose_outcome_changes_v2.jl",
        "timestamp" => string(now()),
        "outcomes_analyzed" => string.(outcomes_to_analyze)
    ),
    "baselines" => Dict(
        "2019" => base_2019_outcomes,
        "2024" => base_2024_outcomes
    ),
    "simultaneous_decomposition" => simultaneous_contrib,
    "cumulative_decomposition" => cumulative_contrib,
    "group_order" => string.(group_order)
)

output_dir = joinpath(PROJECT_ROOT, "manuscript", "figures", "decomposition")
mkpath(output_dir)
output_path = joinpath(output_dir, "decomposition_results.yaml")
YAML.write_file(output_path, output_data)

println("\nDecomposition results saved to: $(output_path)")

# --- Create Publication-Ready Table ---
println("\n" * "="^80)
println("PUBLICATION-READY DECOMPOSITION TABLE")
println("="^80 * "\n")

# Calculate values
α_2019 = base_2019_outcomes[:mean_alpha]
ip_2019 = base_2019_outcomes[:inperson_share]
α_2024 = base_2024_outcomes[:mean_alpha]
ip_2024 = base_2024_outcomes[:inperson_share]

total_α_change = α_2024 - α_2019
total_ip_change = ip_2024 - ip_2019

# Define groups in desired order with labels
group_labels = [
    (:tfp, raw"1. TFP & Skill Returns ($A_1$)"),
    (:demographics, raw"2. Demographics ($a_h$, $b_h$)"),
    (:technology, raw"3. Technology ($\psi_0$, $\nu$, $\rho$)"),
    (:preferences, raw"4. Preferences ($\chi$, $c_0$, $\sigma$)"),
    (:market, raw"5. Market Frictions ($\kappa$, $\delta$, etc.)"),
]

# Build table data
table_data = []

# 2019 Baseline
push!(table_data, ["2019 Estimated Baseline", @sprintf("%.3f", α_2019), "", @sprintf("%.3f", ip_2019), ""])

# Empty row
push!(table_data, ["", "", "", "", ""])

# Section header
push!(table_data, ["Contribution of Parameter Groups:", "", "", "", ""])
push!(table_data, ["", "", "", "", ""])

# Contributions
for (group_sym, label) in group_labels
    α_contrib = cumulative_contrib[:mean_alpha][group_sym]
    ip_contrib = cumulative_contrib[:inperson_share][group_sym]
    
    α_pct = abs(total_α_change) > 1e-10 ? @sprintf("%+.1f%%", 100 * α_contrib / total_α_change) : "+0.0%"
    ip_pct = abs(total_ip_change) > 1e-10 ? @sprintf("%+.1f%%", 100 * ip_contrib / total_ip_change) : "+0.0%"
    
    push!(table_data, [
        label,
        @sprintf("%+.3f", α_contrib),
        α_pct,
        @sprintf("%+.3f", ip_contrib),
        ip_pct
    ])
end

# Empty row
push!(table_data, ["", "", "", "", ""])

# Total Change
α_sum = sum(cumulative_contrib[:mean_alpha][g] for g in [:tfp, :demographics, :technology, :preferences, :market])
ip_sum = sum(cumulative_contrib[:inperson_share][g] for g in [:tfp, :demographics, :technology, :preferences, :market])
push!(table_data, [
    "Total Change (Sum of Contributions)",
    @sprintf("%+.3f", α_sum),
    "100.0%",
    @sprintf("%+.3f", ip_sum),
    "100.0%"
])

# Empty row
push!(table_data, ["", "", "", "", ""])

# 2024 Baseline
push!(table_data, ["2024 Estimated Baseline", @sprintf("%.3f", α_2024), "", @sprintf("%.3f", ip_2024), ""])

# Convert to matrix
table_matrix = permutedims(reduce(hcat, table_data))

# Display with PrettyTables using multi-column header
pretty_table(
    table_matrix,
    header = (
        ["", "Level", "Share", "Level", "Share"],
        ["", "Mean Alpha", "", "In-Person Share", ""]
    ),
    alignment = [:l, :r, :r, :r, :r],
    header_crayon = crayon"bold",
    formatters = ft_nomissing,
    body_hlines = [1, 2, 3, 8, 9, 10]
)

# Save table to file (text format)
table_path = joinpath(output_dir, "decomposition_table.txt")
open(table_path, "w") do io
    pretty_table(
        io,
        table_matrix,
        header = (
            ["", "Level", "Share", "Level", "Share"],
            ["", "Mean Alpha", "", "In-Person Share", ""]
        ),
        alignment = [:l, :r, :r, :r, :r],
        formatters = ft_nomissing,
        body_hlines = [1, 2, 3, 8, 9, 10]
    )
end

println("\nFormatted table saved to: $(table_path)")

# Also save as LaTeX table
# latex_path = joinpath(output_dir, "decomposition_table.tex")
# open(latex_path, "w") do io
#     pretty_table(
#         io,
#         table_matrix,
#         backend = Val(:latex),
#         header = (
#             ["", "Level", "Share", "Level", "Share"],
#             ["", raw"Mean $\alpha$", "", "In-Person Share", ""]
#         ),
#         alignment = [:l, :r, :r, :r, :r],
#         formatters = ft_nomissing,
#         hlines = [0, 1, 2, 3, 8, 9, 10, size(table_matrix, 1)],
#         vlines = :all,
#         table_type = :longtable,
#         label = "tab:decomposition",
#         wrap_table = true
#     )
# end

# println("LaTeX table saved to: $(latex_path)")

# Also save as CSV for easy import to Excel/LaTeX
csv_path = joinpath(output_dir, "decomposition_table.csv")
df_table = DataFrame(
    Parameter_Group = table_matrix[:, 1],
    Mean_Alpha = table_matrix[:, 2],
    Alpha_Share = table_matrix[:, 3],
    InPerson_Share = table_matrix[:, 4],
    InPerson_Pct = table_matrix[:, 5]
)
CSV.write(csv_path, df_table)
println("CSV version saved to: $(csv_path)")

# --- Create Bar Chart ---
println("\nGenerating decomposition bar charts...")

# Set up CairoMakie theme with Computer Modern font
set_theme!(Theme(
    fontsize = 22,
    font = "CMU Serif",
    Axis = (
        titlefont = "CMU Serif",
        titlesize = 14,
        xlabelfont = "CMU Serif",
        ylabelfont = "CMU Serif",
        xticklabelfont = "CMU Serif",
        yticklabelfont = "CMU Serif",
        xticklabelsize = 10,
        yticklabelsize = 10
    )
))

# Define colors globally
color_red = RGBf(0.8, 0.0, 0.0)      # Red for baselines
color_lightblue = RGBf(0.4, 0.4, 1.0) # Light blue for additions
color_darkblue = RGBf(0.0, 0.0, 0.6)  # Dark blue for cumulative

# Helper function to create bar plot
function create_decomposition_plot(values, bar_labels, bar_colors, title_text, ylims_range)
    fig = Figure(size = (700, 450))
    ax = Axis(fig[1, 1],
        title = title_text,
        titlesize = 18,
        xticks = (1:5, bar_labels),
        xticklabelrotation = 0,
        xticklabelsize = 14,
        ylabel = "",
        yticklabelsvisible = false,
        yticksvisible = false,
        limits = (0.5, 5.5, ylims_range[1], ylims_range[2])
    )
    
    # Plot bars with specified colors and black borders
    barplot!(ax, 1:5, values, 
        color = bar_colors,
        strokecolor = :black,
        strokewidth = 1.5,
        gap = 0.2
    )
    
    # Add text labels on bars
    for i in 1:5
        if !isnan(values[i])
            text!(ax, i, values[i] - 0.03, 
                text = @sprintf("%.1f%%", 100 * values[i]),
                color = :white,
                fontsize = 18,
                align = (:center, :center)
            )
        end
    end
    
    # Remove all spines and grid
    hidespines!(ax)
    ax.xticklabelsvisible = true
    ax.xgridvisible = false
    ax.ygridvisible = false
    
    return fig
end

# Main function to generate all decomposition plots for a given outcome
function generate_decomposition_plots(outcome_sym::Symbol, 
                                     base_2019_val::Float64, 
                                     base_2024_val::Float64,
                                     contrib_dict::Dict{Symbol,Float64},
                                     title_latex::LaTeXString,
                                     output_prefix::String)
    
    # Get individual contributions
    contrib_tfp = contrib_dict[:tfp]
    contrib_demographics = contrib_dict[:demographics]
    contrib_technology = contrib_dict[:technology]
    contrib_preferences = contrib_dict[:preferences]
    contrib_market = contrib_dict[:market]
    
    # Build cumulative values
    cumulative_values = [
        base_2019_val,                                           # Bar 1: 2019 baseline
        base_2019_val + contrib_tfp + contrib_demographics,       # Bar 2: Returns to Skill 
        base_2019_val + contrib_tfp + contrib_demographics + contrib_technology,  # Bar 3: + Technology
        base_2019_val + contrib_tfp + contrib_demographics + contrib_technology + contrib_preferences,  # Bar 4: + Preferences
        base_2024_val                                            # Bar 5: 2024 baseline
    ]
    
    # Labels for x-axis
    labels = [
        "2019\nBaseline",
        "+ Returns\nto Skill",
        "+ Technology",
        "+ Preferences",
        "2024\nBaseline"
    ]
    
    # Determine y-axis limits
    y_min = minimum([0; cumulative_values]) * 0.9
    y_max = maximum([0; cumulative_values]) * 1.1
    
    # Create plot configurations for each step
    plot_configs = [
        # Step 1: Only baselines
        (
            values = [cumulative_values[1], NaN, NaN, NaN, cumulative_values[5]],
            colors = [color_red, :white, :white, :white, color_red],
            labels = ["2019\nBaseline", "", "", "", "2024\nBaseline"]
        ),
        # Step 2: Add first contribution (Returns to Skill)
        (
            values = [cumulative_values[1], cumulative_values[2], NaN, NaN, cumulative_values[5]],
            colors = [color_red, color_darkblue, :white, :white, color_red],
            labels = [labels[1], labels[2], "", "", "2024\nBaseline"]
        ),
        # Step 3: Add Technology
        (
            values = [cumulative_values[1], cumulative_values[2], cumulative_values[3], NaN, cumulative_values[5]],
            colors = [color_red, color_lightblue, color_darkblue, :white, color_red],
            labels = [labels[1], labels[2], labels[3], "", "2024\nBaseline"]
        ),
        # Step 4: All contributions
        (
            values = cumulative_values,
            colors = [color_red, color_lightblue, color_lightblue, color_darkblue, color_red],
            labels = labels
        )
    ]
    
    # Generate all plots
    plots = []
    for (i, config) in enumerate(plot_configs)
        p = create_decomposition_plot(
            config.values, 
            config.labels, 
            config.colors, 
            title_latex, 
            (y_min, y_max)
        )
        push!(plots, p)
    end
    
    # Save figures
    figures_dir = joinpath(output_dir, "figures")
    mkpath(figures_dir)
    
    for (i, p) in enumerate(plots)
        filename = "$(output_prefix)_step$(i).png"
        save(joinpath(figures_dir, filename), p)
        println("  Saved: $(filename)")
    end
    
    println("✓ Decomposition plots for $(outcome_sym) saved to: $(figures_dir)")
    
    return plots
end

# Generate plots for mean_alpha
println("\nGenerating plots for mean_alpha...")
plots_alpha = generate_decomposition_plots(
    :mean_alpha,
    base_2019_outcomes[:mean_alpha],
    base_2024_outcomes[:mean_alpha],
    cumulative_contrib[:mean_alpha],
    L"Decomposition $\overline{\alpha}$: $2019 \to 2024$",
    "decomposition_alpha"
)

display(plots_alpha[1])  # Display final plot
display(plots_alpha[2])  # Display final plot
display(plots_alpha[3])  # Display final plot
display(plots_alpha[4])  # Display final plot

# Generate plots for inperson_share
println("\nGenerating plots for inperson_share...")
plots_inperson = generate_decomposition_plots(
    :inperson_share,
    base_2019_outcomes[:inperson_share],
    base_2024_outcomes[:inperson_share],
    cumulative_contrib[:inperson_share],
    L"Decomposition In-Person Share: $2019 \to 2024$",
    "decomposition_inperson"
)

display(plots_inperson[4])  # Display final plot

# --- Save All Simulated Data ---
println("\n" * "="^80)
println("SAVING SIMULATED DATA")
println("="^80)

simdata_dir = joinpath(output_dir, "simulated_data")
mkpath(simdata_dir)

println("\nSaving $(length(simulated_data_dict)) simulated datasets...")
println("\nDataset structure:")
println("  • 2 baseline datasets (baseline_2019, baseline_2024)")
println("  • $(length(param_groups)) simultaneous decomposition datasets (simultaneous_*)")
println("  • $(length(group_order)) cumulative decomposition datasets (cumulative_after_*)")
println("  • Total: $(length(simulated_data_dict)) datasets")

# Sort only the keys, then iterate
for key in sort(collect(keys(simulated_data_dict)))
    df = simulated_data_dict[key]
    filename = "$(key).feather"
    filepath = joinpath(simdata_dir, filename)
    Arrow.write(filepath, df)
    println("  ✓ Saved: $filename ($(nrow(df)) rows × $(ncol(df)) cols)")
end

println("\n✓ All simulated data saved to: $(simdata_dir)")
println("\nDataset naming convention:")
println("  • baseline_YEAR              - Estimated parameters for that year")
println("  • simultaneous_GROUP         - Only GROUP params changed to 2024 (vs 2019 base)")
println("  • cumulative_after_GROUP     - All params up to GROUP changed to 2024")

println("\nColumn structure (each dataset):")
if !isempty(simulated_data_dict)
    sample_df = first(values(simulated_data_dict))
    println("  Total columns: $(ncol(sample_df))")
    println("  Column names: $(names(sample_df))")
end

println("\n" * "="^80)
println("DECOMPOSITION COMPLETE")
println("="^80)
println("\nAll results saved to: $(output_dir)")
println("  • Figures: $(joinpath(output_dir, "figures"))")
println("  • Data: $(simdata_dir)")
println("  • Tables: $(output_dir)")



# ============================================================================
# LOAD EMPIRICAL PSI DISTRIBUTIONS
# ============================================================================
println("\n" * "="^80)
println("LOADING EMPIRICAL ψ DISTRIBUTIONS")
println("="^80)

# Load 2019 ψ distribution
psi_2019_path = joinpath("/project7/high_tech_ind/searching-flexibility/data/processed", "psi_distribution_2019.csv")
psi_2019 = DataFrame(CSV.File(psi_2019_path))
println("\n2019 ψ Distribution:")
println("  File: $(psi_2019_path)")
println("  Rows: $(nrow(psi_2019))")
println("  Columns: $(names(psi_2019))")
if nrow(psi_2019) > 0
    println("\n  Summary statistics:")
    if "psi" in names(psi_2019)
        @printf("    Mean ψ   = %.4f\n", mean(psi_2019.psi))
        @printf("    Median ψ = %.4f\n", median(psi_2019.psi))
        @printf("    Std ψ    = %.4f\n", std(psi_2019.psi))
        @printf("    Min ψ    = %.4f\n", minimum(psi_2019.psi))
        @printf("    Max ψ    = %.4f\n", maximum(psi_2019.psi))
    end
    println("\n  First few rows:")
    println(first(psi_2019, 5))
end

# Load 2024 ψ distribution
psi_2024_path = joinpath("/project7/high_tech_ind/searching-flexibility/data/processed", "psi_distribution_2024.csv")
psi_2024 = DataFrame(CSV.File(psi_2024_path))
println("\n2024 ψ Distribution:")
println("  File: $(psi_2024_path)")
println("  Rows: $(nrow(psi_2024))")
println("  Columns: $(names(psi_2024))")
if nrow(psi_2024) > 0
    println("\n  Summary statistics:")
    if "psi" in names(psi_2024)
        @printf("    Mean ψ   = %.4f\n", mean(psi_2024.psi))
        @printf("    Median ψ = %.4f\n", median(psi_2024.psi))
        @printf("    Std ψ    = %.4f\n", std(psi_2024.psi))
        @printf("    Min ψ    = %.4f\n", minimum(psi_2024.psi))
        @printf("    Max ψ    = %.4f\n", maximum(psi_2024.psi))
    end
    println("\n  First few rows:")
    println(first(psi_2024, 5))
end

# Compare distributions
if nrow(psi_2019) > 0 && nrow(psi_2024) > 0 && "psi" in names(psi_2019) && "psi" in names(psi_2024)
    println("\n" * "="^80)
    println("COMPARISON: 2019 vs 2024 ψ DISTRIBUTIONS")
    println("="^80)
    
    Δ_mean = mean(psi_2024.psi) - mean(psi_2019.psi)
    Δ_median = median(psi_2024.psi) - median(psi_2019.psi)
    Δ_std = std(psi_2024.psi) - std(psi_2019.psi)
    
    @printf("\nChanges (2024 - 2019):\n")
    @printf("  Δ Mean   = %+.4f (%.1f%%)\n", Δ_mean, 100 * Δ_mean / mean(psi_2019.psi))
    @printf("  Δ Median = %+.4f (%.1f%%)\n", Δ_median, 100 * Δ_median / median(psi_2019.psi))
    @printf("  Δ Std    = %+.4f (%.1f%%)\n", Δ_std, 100 * Δ_std / std(psi_2019.psi))
end

println("\n✓ Empirical ψ distributions loaded")
println("  Variables: psi_2019, psi_2024")

# ============================================================================
# CREATE HISTOGRAM COMPARING EMPIRICAL PSI WITH SIMULATED BASELINES
# ============================================================================
println("\n" * "="^80)
println("CREATING ψ DISTRIBUTION COMPARISON HISTOGRAMS")
println("="^80)

# Extract ψ values from simulated baseline data
psi_sim_2019 = base_2019_sim_data.ψ_values
psi_sim_2024 = base_2024_sim_data.ψ_values

println("\nSimulated ψ statistics:")
println("  2019 simulated: Mean=$(round(mean(psi_sim_2019), digits=4)), Std=$(round(std(psi_sim_2019), digits=4))")
println("  2024 simulated: Mean=$(round(mean(psi_sim_2024), digits=4)), Std=$(round(std(psi_sim_2024), digits=4))")

# Create 2019 comparison histogram
println("\nCreating 2019 histogram...")
fig_2019 = Figure(size=(1000, 600), fontsize=20, font="CMU Serif")

ax_2019 = Axis(
    fig_2019[1,1],
    title="",
    xlabel=L"\psi",
    ylabel="Density",
    titlesize=24,
    xlabelsize=22,
    ylabelsize=22,
    xticklabelsize=18,
    yticklabelsize=18,
    xgridvisible=false,
    ygridvisible=false,
    topspinevisible=false,
    rightspinevisible=false
)

# Plot empirical distribution
hist!(ax_2019, psi_2019.psi, 
      bins=20, 
      normalization=:pdf,
      color=(RGBf(0.2, 0.4, 0.8), 0.6),
      strokewidth=0,
      label="Empirical (Data)")

# Plot simulated distribution
hist!(ax_2019, psi_sim_2019,
      bins=20,
      normalization=:pdf,
      color=(RGBf(0.8, 0.2, 0.2), 0.6),
      strokewidth=0,
      label="Simulated (Model)")

# Place legend at top left to avoid overlap
axislegend(ax_2019, position=:rt, framevisible=true, labelsize=18, 
          padding=(10, 10, 10, 10), margin=(10, 10, 10, 10))

# Add note at bottom
fig_2019[2, 1] = Label(fig_2019,
    @sprintf("Empirical: μ=%.3f, σ=%.3f  |  Simulated: μ=%.3f, σ=%.3f",
             mean(psi_2019.psi), std(psi_2019.psi),
             mean(psi_sim_2019), std(psi_sim_2019)),
    fontsize=16,
    tellwidth=false,
    tellheight=true,
    halign=:center,
    padding=(5, 5, 5, 5)
)

# Save 2019 figure
psi_fig_path_2019 = joinpath(output_dir, "figures", "psi_distribution_comparison_2019.png")
save(psi_fig_path_2019, fig_2019)
println("  ✓ Saved: $(psi_fig_path_2019)")

# Create 2024 comparison histogram
println("\nCreating 2024 histogram...")
fig_2024 = Figure(size=(1000, 600), fontsize=20, font="CMU Serif")

ax_2024 = Axis(
    fig_2024[1,1],
    title="",
    xlabel=L"\psi",
    ylabel="Density",
    titlesize=24,
    xlabelsize=22,
    ylabelsize=22,
    xticklabelsize=18,
    yticklabelsize=18,
    xgridvisible=false,
    ygridvisible=false,
    topspinevisible=false,
    rightspinevisible=false
)

# Plot empirical distribution
hist!(ax_2024, psi_2024.psi,
      bins=20,
      normalization=:pdf,
      color=(RGBf(0.2, 0.4, 0.8), 0.6),
      strokewidth=0,
      label="Empirical (Data)")

# Plot simulated distribution
hist!(ax_2024, psi_sim_2024,
      bins=20,
      normalization=:pdf,
      color=(RGBf(0.8, 0.2, 0.2), 0.6),
      strokewidth=0,
      label="Simulated (Model)")

# Place legend at top left to avoid overlap
axislegend(ax_2024, position=:rt, framevisible=true, labelsize=18,
          padding=(10, 10, 10, 10), margin=(10, 10, 10, 10))

# Add note at bottom
fig_2024[2, 1] = Label(fig_2024,
    @sprintf("Empirical: μ=%.3f, σ=%.3f  |  Simulated: μ=%.3f, σ=%.3f",
             mean(psi_2024.psi), std(psi_2024.psi),
             mean(psi_sim_2024), std(psi_sim_2024)),
    fontsize=16,
    tellwidth=false,
    tellheight=true,
    halign=:center,
    padding=(5, 5, 5, 5)
)

# Save 2024 figure
psi_fig_path_2024 = joinpath(output_dir, "figures", "psi_distribution_comparison_2024.png")
save(psi_fig_path_2024, fig_2024)
println("  ✓ Saved: $(psi_fig_path_2024)")

display(fig_2019)
display(fig_2024)

println("\n✓ ψ distribution comparison histograms created")
println("  Files: psi_distribution_comparison_2019.png, psi_distribution_comparison_2024.png")

# ============================================================================
# CREATE ALPHA DISTRIBUTION BAR CHARTS (BINNED)
# ============================================================================
println("\n" * "="^80)

println("CREATING ALPHA DISTRIBUTION BAR CHARTS")
println("="^80)

# Define alpha bins: In-Person (<0.2), Hybrid (0.2-0.8), Remote (>0.8)
alpha_bins = [0.0, 0.2, 0.8, 1.0]
bin_labels = ["In-Person\n(α < 0.2)", "Hybrid\n(0.2 ≤ α ≤ 0.8)", "Remote\n(α > 0.8)"]
n_bins = length(bin_labels)

# Function to calculate distribution across bins
function get_alpha_distribution(alpha_values::Vector{Float64})
    counts = zeros(Int, n_bins)
    for α in alpha_values
        if α < 0.2
            counts[1] += 1
        elseif α <= 0.8
            counts[2] += 1
        else
            counts[3] += 1
        end
    end
    # Convert to proportions
    return counts ./ sum(counts)
end

# Calculate distributions for all datasets
println("\nCalculating alpha distributions across work modes...")

# Baseline distributions
dist_2019 = get_alpha_distribution(base_2019_sim_data.alpha)
dist_2024 = get_alpha_distribution(base_2024_sim_data.alpha)

println("  2019 Baseline: In-Person=$(round(dist_2019[1]*100, digits=1))%, Hybrid=$(round(dist_2019[2]*100, digits=1))%, Remote=$(round(dist_2019[3]*100, digits=1))%")
println("  2024 Baseline: In-Person=$(round(dist_2024[1]*100, digits=1))%, Hybrid=$(round(dist_2024[2]*100, digits=1))%, Remote=$(round(dist_2024[3]*100, digits=1))%")

# Cumulative distributions
dist_cumulative = Dict{Symbol, Vector{Float64}}()
for group in group_order
    dataset_key = "cumulative_after_$(group)"
    if haskey(simulated_data_dict, dataset_key)
        dist_cumulative[group] = get_alpha_distribution(simulated_data_dict[dataset_key].alpha)
        println("  After $(group): In-Person=$(round(dist_cumulative[group][1]*100, digits=1))%, Hybrid=$(round(dist_cumulative[group][2]*100, digits=1))%, Remote=$(round(dist_cumulative[group][3]*100, digits=1))%")
    end 
end

# Create bar charts
println("\nCreating work mode distribution charts...")

# Determine consistent y-axis limits across all distributions
all_dists = [dist_2019, dist_2024]
for group in group_order
    dataset_key = "cumulative_after_$(group)"
    if haskey(simulated_data_dict, dataset_key) && haskey(dist_cumulative, group)
        push!(all_dists, dist_cumulative[group])
    end
end
max_val = maximum(vcat(all_dists...))
ylims_fixed = (0.0, max_val * 1.1)  # Add 10% headroom

println("  Using fixed y-axis limits: $(ylims_fixed)")

# Define consistent colors for each stage (used across both charts)
color_2019 = RGBf(0.3, 0.3, 0.3)      # Dark gray for 2019
color_tfp = RGBf(0.85, 0.85, 0.9)     # Very light blue
color_skill = RGBf(0.65, 0.65, 0.85)  # Light blue
color_tech = RGBf(0.45, 0.5, 0.8)     # Medium blue
color_pref = RGBf(0.25, 0.4, 0.75)    # Dark blue
color_2024 = RGBf(0.8, 0.3, 0.3)      # Red for 2024

# Consistent title for transition slides
common_title = "Decomposition of Work Arrangement Changes"

# Function to create grouped bar chart
function create_alpha_distribution_chart(distributions, labels, colors, title_text, output_name, ylims; show_percentages=false)
    fig = Figure(size=(1000, 700), fontsize=20, font="CMU Serif")
    
    ax = Axis(
        fig[1,1],
        title=title_text,
        xlabel="Work Mode",
        ylabel="Share of Workers",
        titlesize=24,
        xlabelsize=22,
        ylabelsize=22,
        xticklabelsize=18,
        yticklabelsize=18,
        xticks=(1:n_bins, bin_labels),
        xgridvisible=false,
        ygridvisible=false,
        topspinevisible=false,
        rightspinevisible=false,
        leftspinevisible=false,
        yticksvisible=false,
        yticklabelsvisible=false,
        limits=(nothing, ylims)
    )
    
    # Number of distributions to plot
    n_dists = length(distributions)
    
    # Width and spacing
    bar_width = 0.7 / n_dists
    
    # Plot each distribution
    for (i, (dist, label, color)) in enumerate(zip(distributions, labels, colors))
        offset = (i - 1) * bar_width - 0.35 + bar_width/2
        positions = (1:n_bins) .+ offset
        
        barplot!(ax, positions, dist,
                width=bar_width,
                color=color,
                strokewidth=0,
                label=label)
        
        # Add percentage labels if requested
        if show_percentages
            for (j, (pos, val)) in enumerate(zip(positions, dist))
                text!(ax, pos, val + 0.01,  # Slightly above bar
                     text=@sprintf("%.1f%%", val * 100),
                     align=(:center, :bottom),
                     fontsize=16,
                     color=:black)
            end
        end
    end
    
    # Add legend
    axislegend(ax, position=:rt, framevisible=true, labelsize=18,
              padding=(10, 10, 10, 10))
    
    # Save figure
    output_path = joinpath(output_dir, "figures", "$(output_name).png")
    save(output_path, fig)
    println("  ✓ Saved: $(output_name).png")
    
    return fig
end

# Chart 1: Just baselines comparison (with percentages)
println("\n  Creating baseline comparison...")
fig_alpha_baselines = create_alpha_distribution_chart(
    [dist_2019, dist_2024],
    ["2019", "2024"],
    [color_2019, color_2024],
    common_title,
    "work_mode_distribution_baselines",
    ylims_fixed,
    show_percentages=true
)
display(fig_alpha_baselines)

# Chart 2: Full decomposition evolution (no percentages)
println("\n  Creating full decomposition evolution chart...")
fig_alpha_full = create_alpha_distribution_chart(
    [dist_2019, dist_cumulative[:tfp], dist_cumulative[:demographics], 
     dist_cumulative[:technology], dist_cumulative[:preferences], dist_2024],
    ["2019", "+ TFP", "+ Skill", "+ Tech", "+ Pref", "2024"],
    [color_2019, color_tfp, color_skill, color_tech, color_pref, color_2024],
    common_title,
    "work_mode_distribution_evolution",
    ylims_fixed,
    show_percentages=false
)
display(fig_alpha_full)

println("\n✓ Work mode distribution bar charts created")
println("  Chart 1: Baseline comparison (2019 vs 2024)")
println("  Chart 2: Full decomposition showing cumulative effect of each parameter group")

# ============================================================================
# CREATE ALPHA DISTRIBUTION BAR CHARTS FOR TOP 10% PSI WORKERS
# ============================================================================
println("\n" * "="^80)
println("CREATING WORK MODE CHARTS FOR TOP 10% ψ WORKERS")
println("="^80)

# Function to get alpha distribution for top 10% psi workers
function get_alpha_distribution_top_psi(alpha_values::Vector{Float64}, psi_values::Vector{Float64}, percentile::Float64=0.9)
    # Calculate psi threshold for top percentile
    psi_threshold = quantile(psi_values, percentile)
    
    # Filter to top percentile
    top_mask = psi_values .>= psi_threshold
    alpha_top = alpha_values[top_mask]
    
    # Calculate distribution
    counts = zeros(Int, n_bins)
    for α in alpha_top
        if α < 0.2
            counts[1] += 1
        elseif α <= 0.8
            counts[2] += 1
        else
            counts[3] += 1
        end
    end
    
    # Convert to proportions
    return counts ./ sum(counts)
end

println("\nCalculating alpha distributions for top 10% ψ workers...")

# Baseline distributions for top 10% psi
dist_2019_top = get_alpha_distribution_top_psi(base_2019_sim_data.alpha, base_2019_sim_data.ψ_values)
dist_2024_top = get_alpha_distribution_top_psi(base_2024_sim_data.alpha, base_2024_sim_data.ψ_values)

println("  2019 Top 10% ψ: In-Person=$(round(dist_2019_top[1]*100, digits=1))%, Hybrid=$(round(dist_2019_top[2]*100, digits=1))%, Remote=$(round(dist_2019_top[3]*100, digits=1))%")
println("  2024 Top 10% ψ: In-Person=$(round(dist_2024_top[1]*100, digits=1))%, Hybrid=$(round(dist_2024_top[2]*100, digits=1))%, Remote=$(round(dist_2024_top[3]*100, digits=1))%")

# Cumulative distributions for top 10% psi
dist_cumulative_top = Dict{Symbol, Vector{Float64}}()
for group in group_order
    dataset_key = "cumulative_after_$(group)"
    if haskey(simulated_data_dict, dataset_key)
        df = simulated_data_dict[dataset_key]
        dist_cumulative_top[group] = get_alpha_distribution_top_psi(df.alpha, df.ψ_values)
        println("  After $(group) (top 10% ψ): In-Person=$(round(dist_cumulative_top[group][1]*100, digits=1))%, Hybrid=$(round(dist_cumulative_top[group][2]*100, digits=1))%, Remote=$(round(dist_cumulative_top[group][3]*100, digits=1))%")
    end
end

# Determine y-axis limits for top psi charts
all_dists_top = [dist_2019_top, dist_2024_top]
for group in group_order
    if haskey(dist_cumulative_top, group)
        push!(all_dists_top, dist_cumulative_top[group])
    end
end
max_val_top = maximum(vcat(all_dists_top...))
ylims_top = (0.0, max_val_top * 1.1)

println("  Using fixed y-axis limits for top 10% charts: $(ylims_top)")

# Title for top 10% psi charts
common_title_top = "Work Mode Distribution: Top 10% Remote Work Preference (High ψ)"

# Chart 1: Top 10% psi baselines comparison
println("\n  Creating top 10% ψ baseline comparison...")
fig_alpha_baselines_top = create_alpha_distribution_chart(
    [dist_2019_top, dist_2024_top],
    ["2019", "2024"],
    [color_2019, color_2024],
    common_title_top,
    "work_mode_distribution_baselines_top10psi",
    ylims_top,
    show_percentages=true
)
display(fig_alpha_baselines_top)

# Chart 2: Top 10% psi full decomposition
println("\n  Creating top 10% ψ full decomposition evolution chart...")
fig_alpha_full_top = create_alpha_distribution_chart(
    [dist_2019_top, dist_cumulative_top[:tfp], dist_cumulative_top[:demographics], 
     dist_cumulative_top[:technology], dist_cumulative_top[:preferences], dist_2024_top],
    ["2019", "+ TFP", "+ Skill", "+ Tech", "+ Pref", "2024"],
    [color_2019, color_tfp, color_skill, color_tech, color_pref, color_2024],
    common_title_top,
    "work_mode_distribution_evolution_top10psi",
    ylims_top,
    show_percentages=false
)
display(fig_alpha_full_top)

println("\n✓ Work mode distribution charts for top 10% ψ workers created")
println("  Chart 1: Top 10% ψ baseline comparison (2019 vs 2024)")
println("  Chart 2: Top 10% ψ full decomposition showing cumulative effect of each parameter group")

# ============================================================================
# CREATE DENSITY PLOT COMPARING PREFERENCE (χ) DISTRIBUTIONS ACROSS YEARS
# ============================================================================
println("\n" * "="^80)
println("CREATING PREFERENCE (χ) DISTRIBUTION DENSITY PLOT")
println("="^80)

# Extract preference (z) values from simulated baseline data
z_2019 = base_2019_sim_data.z_values
z_2024 = base_2024_sim_data.z_values

println("\nPreference (χ) statistics:")
println("  2019: Mean=$(round(mean(z_2019), digits=4)), Std=$(round(std(z_2019), digits=4))")
println("  2024: Mean=$(round(mean(z_2024), digits=4)), Std=$(round(std(z_2024), digits=4))")


# Create density plot
println("\nCreating preference density comparison...")
fig_z = Figure(size=(1000, 600), fontsize=20, font="CMU Serif")

ax_z = Axis(
    fig_z[1,1],
    title=L"\text{Distribution of Remote Work Preference } (z) \text{: 2019 vs 2024}",
    xlabel=L"z \text{ (Remote Work Preference)}",
    ylabel="Density",
    titlesize=24,
    xlabelsize=22,
    ylabelsize=22,
    xticklabelsize=18,
    yticklabelsize=18,
    xgridvisible=false,
    ygridvisible=false,
    topspinevisible=false,
    rightspinevisible=false
)

# Plot 2019 density
CairoMakie.density!(ax_z, z_2019,
        color=(RGBf(0.2, 0.4, 0.8), 0.5),
        strokecolor=RGBf(0.2, 0.4, 0.8),
        strokewidth=2,
        label="2019")

# Plot 2024 density
CairoMakie.density!(ax_z, z_2024,
        color=(RGBf(0.8, 0.2, 0.2), 0.5),
        strokecolor=RGBf(0.8, 0.2, 0.2),
        strokewidth=2,
        label="2024")

# Add legend
axislegend(ax_chi, position=:rt, framevisible=true, labelsize=18,
          padding=(10, 10, 10, 10), margin=(10, 10, 10, 10))

# Add statistics note
fig_z[2, 1] = Label(fig_z,
    @sprintf("2019: μ=%.3f, σ=%.3f  |  2024: μ=%.3f, σ=%.3f",
             mean(z_2019), std(z_2019),
             mean(z_2024), std(z_2024)),
    fontsize=16,
    tellwidth=false,
    tellheight=true,
    halign=:center,
    padding=(5, 5, 5, 5)
)

# Save figure
z_fig_path = joinpath(output_dir, "figures", "preference_distribution_comparison.png")
save(z_fig_path, fig_z)
println("  ✓ Saved: $(z_fig_path)")

display(fig_z)

println("\n✓ Preference (z) distribution density plot created")

# ============================================================================
# CREATE LOG-NORMAL DISTRIBUTION PLOT FOR c₀ PARAMETER (2019 vs 2024)
# ============================================================================
println("\n" * "="^80)
println("CREATING LOG-NORMAL DISTRIBUTION FOR c₀ PARAMETER")
println("="^80)

# Extract c₀ and σ parameters from economic parameter dictionaries
c0_2019 = p19_econ["c₀"]
sigma_2019 = p19_econ["σ"]
c0_2024 = p24_econ["c₀"]
sigma_2024 = p24_econ["σ"]

println("\nParameter values:")
println("  2019: c₀=$(round(c0_2019, digits=6)), σ=$(round(sigma_2019, digits=4))")
println("  2024: c₀=$(round(c0_2024, digits=6)), σ=$(round(sigma_2024, digits=4))")

# Create x-axis range for plotting (in log space for log-normal)
x_range = range(0.001, stop=0.05, length=1000)

# Calculate log-normal PDF for both years
# For log-normal distribution with mean μ and std σ:
# PDF(x) = (1/(x*σ*√(2π))) * exp(-(ln(x) - μ)²/(2σ²))
function lognormal_pdf(x, mu, sigma)
    return (1 ./ (x .* sigma .* sqrt(2π))) .* exp.(-(log.(x) .- mu).^2 ./ (2 * sigma^2))
end

pdf_2019 = lognormal_pdf(x_range, c0_2019, sigma_2019)
pdf_2024 = lognormal_pdf(x_range, c0_2024, sigma_2024)

println("\nCreating log-normal distribution plot...")
fig_c0 = Figure(size=(1000, 600), fontsize=20, font="CMU Serif")

ax_c0 = Axis(
    fig_c0[1,1],
    title=L"\text{Log-Normal Distribution of Remote Work Cost } (c_0) \text{: 2019 vs 2024}",
    xlabel=L"c_0 \text{ (Remote Work Cost)}",
    ylabel="Density",
    titlesize=24,
    xlabelsize=22,
    ylabelsize=22,
    xticklabelsize=18,
    yticklabelsize=18,
    xgridvisible=false,
    ygridvisible=false,
    topspinevisible=false,
    rightspinevisible=false
)

# Plot 2019 distribution
lines!(ax_c0, x_range, pdf_2019,
       color=RGBf(0.2, 0.4, 0.8),
       linewidth=3,
       label="2019")

# Plot 2024 distribution
lines!(ax_c0, x_range, pdf_2024,
       color=RGBf(0.8, 0.2, 0.2),
       linewidth=3,
       label="2024")

# Add vertical lines at means
vlines!(ax_c0, [c0_2019],
        color=RGBf(0.2, 0.4, 0.8),
        linestyle=:dash,
        linewidth=2)
vlines!(ax_c0, [c0_2024],
        color=RGBf(0.8, 0.2, 0.2),
        linestyle=:dash,
        linewidth=2)

# Add legend
axislegend(ax_c0, position=:rt, framevisible=true, labelsize=18,
          padding=(10, 10, 10, 10), margin=(10, 10, 10, 10))

# Add statistics note
fig_c0[2, 1] = Label(fig_c0,
    @sprintf("2019: μ_c₀=%.6f, σ=%.3f  |  2024: μ_c₀=%.6f, σ=%.3f",
             c0_2019, sigma_2019, c0_2024, sigma_2024),
    fontsize=16,
    tellwidth=false,
    tellheight=true,
    halign=:center,
    padding=(5, 5, 5, 5)
)

# Save figure
c0_fig_path = joinpath(output_dir, "figures", "c0_lognormal_distribution_comparison.png")
save(c0_fig_path, fig_c0)
println("  ✓ Saved: $(c0_fig_path)")

display(fig_c0)

println("\n✓ Log-normal distribution plot for c₀ parameter created")
println("  The plot shows the log-normal distribution with c₀ as the location parameter")
println("  and σ as the scale parameter for both 2019 and 2024")