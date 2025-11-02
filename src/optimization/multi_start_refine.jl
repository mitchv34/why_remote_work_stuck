#!/usr/bin/env julia

"""
multi_start_refine.jl
======================

Consumes the YAML produced by `multi_start_selection.jl` and performs
independent local (BOBYQA) refinements for each starting vector.

Environment Variables:
  GLOBAL_JOB_ID        (required)  Must match selection YAML
  YEAR                 (optional)  Overrides year in selection YAML
  SELECTION_FILE       (optional)  Path to selection YAML (auto-detected if omitted)
  MAX_ITERS_LOCAL      (optional)  Max iterations per trajectory (default 2000 / config)
  EXPORT_ITER_CSV=1    (optional)  Export combined iteration CSV
  N_REFINE             (optional)  Limit number of trajectories from selection
  START_OFFSET         (optional)  Skip first k selected (e.g. resume partial)

Output:
  local_optimization_multistart_{year}_{jobid}.yaml
  local_optimization_multistart_iterations_{year}_{jobid}.csv (optional)

Differences vs integrated version:
  * Selection and refinement decoupled (supports caching & reuse)
  * Can subset or resume using START_OFFSET / N_REFINE
  * Leaves original selection YAML untouched
"""

using YAML, JSON3, DataFrames, CSV, Dates, Printf
using Optimization, OptimizationNLopt
using SciMLBase: ReturnCode

const SCRIPT_DIR = @__DIR__
const PROJECT_PATH = SCRIPT_DIR
const RESULTS_FINAL_DIR = joinpath(PROJECT_PATH, "results", "global_optimization", "final")
const CONFIG_PATH = joinpath(PROJECT_PATH, "optimization_config.yaml")
const MODEL_DIR = joinpath(PROJECT_PATH, "src", "structural_model_heterogenous_preferences")

GLOBAL_JOB_ID = get(ENV, "GLOBAL_JOB_ID", nothing)
YEAR = get(ENV, "YEAR", nothing)
SELECTION_FILE = get(ENV, "SELECTION_FILE", nothing)
MAX_ITERS_ENV = get(ENV, "MAX_ITERS_LOCAL", nothing)
EXPORT_CSV = get(ENV, "EXPORT_ITER_CSV", "0") == "1"
N_REFINE_ENV = get(ENV, "N_REFINE", nothing)
START_OFFSET = parse(Int, get(ENV, "START_OFFSET", "0"))

GLOBAL_JOB_ID === nothing && error("GLOBAL_JOB_ID required")

function autodetect_selection(jobid::AbstractString)
    pattern = "multi_start_selection_"
    candidates = filter(f -> startswith(f, pattern) && occursin("_" * jobid * ".yaml", f), readdir(RESULTS_FINAL_DIR))
    isempty(candidates) && error("No selection YAML found for job $(jobid) in $(RESULTS_FINAL_DIR)")
    # prefer latest modified
    full = [joinpath(RESULTS_FINAL_DIR, c) for c in candidates]
    sort(full, by = f -> stat(f).mtime, rev=true)[1]
end

if SELECTION_FILE === nothing
    SELECTION_FILE = autodetect_selection(string(GLOBAL_JOB_ID))
else
    SELECTION_FILE = isabspath(SELECTION_FILE) ? SELECTION_FILE : joinpath(pwd(), SELECTION_FILE)
end
@assert isfile(SELECTION_FILE) "Selection YAML not found: $(SELECTION_FILE)"
println("[refine] Using selection YAML: $(SELECTION_FILE)")

sel_yaml = YAML.load_file(SELECTION_FILE)
YEAR = YEAR === nothing ? string(sel_yaml["job_info"]["year"]) : YEAR
YEAR_INT = parse(Int, YEAR)
println("[refine] YEAR=$(YEAR_INT)")

param_names = Vector{String}(sel_yaml["param_names"])
selected = sel_yaml["selected"]
N_TOTAL = length(selected)

if START_OFFSET > 0
    selected = selected[START_OFFSET+1:end]
    println("[refine] Skipped first $(START_OFFSET) starts => remaining $(length(selected))")
end
if N_REFINE_ENV !== nothing
    nref = min(parse(Int, N_REFINE_ENV), length(selected))
    selected = selected[1:nref]
    println("[refine] Limiting to first $(nref) selected trajectories")
end

println(@sprintf("[refine] Trajectories to run: %d", length(selected)))
@assert !isempty(selected) "No trajectories to refine after filtering"

# Load GA JSON for embedded config (path from selection YAML)
JSON_PATH = sel_yaml["input_files"]["global_search_json"]
data = JSON3.read(read(JSON_PATH, String))
embedded_config = get(data, :config)

# Include model & objective
include(joinpath(MODEL_DIR, "ModelSetup.jl"))
include(joinpath(MODEL_DIR, "ModelSolver.jl"))
include(joinpath(MODEL_DIR, "ModelEstimation.jl"))
include(joinpath(PROJECT_PATH, "src", "OptimizationObjective.jl"))

required_functions = [:initializeModel, :solve_model, :simulate_model_data, :compute_model_moments_from_simulation, :update_primitives_results]
missing = [f for f in required_functions if !isdefined(Main, f)]
!isempty(missing) && error("Missing model functions: $(missing)")

prim_base, res_base = Main.initializeModel(embedded_config)
solver_opts = get(embedded_config, "ModelSolverOptions", Dict())
if !(@isdefined SolverConfig)
    mutable struct SolverConfig{T}
        tol::T; max_iter::Int; verbose::Bool; print_freq::Int; λ_S_init::T; λ_u_init::T; initial_S::Any
    end
end
solver_config = SolverConfig{Float64}(
    get(solver_opts, "tol", 1e-6),
    get(solver_opts, "max_iter", 250_000),
    get(solver_opts, "verbose", false),
    get(solver_opts, "print_freq", 100),
    get(solver_opts, "lambda_S_init", 0.01),
    get(solver_opts, "lambda_u_init", 0.01),
    get(solver_opts, "initial_S", nothing)
)

# Target moments + weighting matrix (reuse rules from integrated script)
config = YAML.load_file(CONFIG_PATH)
tm_cfg = config["TargetMoments"]
_expand(path) = path === nothing ? nothing : begin
    p2 = replace(path, "{target_year}" => string(YEAR_INT))
    isabspath(p2) ? p2 : joinpath(PROJECT_PATH, p2)
end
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
bootstrap_wm_path = joinpath(PROJECT_PATH, "results", "bootstrap_moments", "bootstrap_smm_weighting_matrix_$(YEAR_INT).csv")
WEIGHTING_MATRIX = nothing; MOMENT_ORDER = Symbol[]
if isfile(bootstrap_wm_path)
    dfW = DataFrame(CSV.File(bootstrap_wm_path)); WEIGHTING_MATRIX = Matrix{Float64}(dfW); MOMENT_ORDER = Symbol.(names(dfW))
else
    wm_path = _expand(get(tm_cfg, "weighting_matrix", nothing))
    if wm_path !== nothing && isfile(wm_path)
        dfW = DataFrame(CSV.File(wm_path)); WEIGHTING_MATRIX = Matrix{Float64}(dfW[:,2:end]); MOMENT_ORDER = Symbol.(names(dfW)[2:end])
    else
        MOMENT_ORDER = Symbol.(collect(keys(TARGET_MOMENTS)))
    end
end

p_context = (
    param_names = param_names,
    model_config = (prim_base, res_base),
    solver_config = solver_config,
    target_moments = TARGET_MOMENTS,
    sim_df_scaffold = nothing,
    sim_data_path = _expand(get(tm_cfg, "simulated_data", nothing)),
    weighting_matrix = WEIGHTING_MATRIX,
    moment_order = MOMENT_ORDER,
)

param_bounds_cfg = embedded_config["OptimizationParameters"]["bounds"]
lower_bounds = [param_bounds_cfg[Symbol(n)][1] for n in param_names]
upper_bounds = [param_bounds_cfg[Symbol(n)][2] for n in param_names]
scale_vec = upper_bounds .- lower_bounds

function _unitbox_objective(z, p; return_moments::Bool=false)
    raw = p.lower .+ z .* p.scale
    return optimization_objective(raw, p.inner; return_moments=return_moments)
end
unit_context = (inner=p_context, lower=lower_bounds, upper=upper_bounds, scale=scale_vec, names=param_names)

function econ_transform(raw::Dict{Symbol,Float64})
    out = Dict{String,Float64}()
    if haskey(raw, :aₕ); out["aₕ"]=exp(raw[:aₕ]); if haskey(raw,:bₕ); out["bₕ"] = exp(raw[:bₕ]+raw[:aₕ]); end elseif haskey(raw,:bₕ); out["bₕ"]=exp(raw[:bₕ]); end
    for k in (:ψ₀,:ϕ,:ν,:c₀,:σ_z); haskey(raw,k) && (out[String(k)] = exp(raw[k])); end  # Added :σ_z
    haskey(raw,:μ) && (out["μ"] = 1 + exp(raw[:μ]))
    haskey(raw,:ρ) && (out["ρ"] = 1 - exp(raw[:ρ]))
    for k in (:χ,:A₁,:κ₀); haskey(raw,k) && (out[String(k)] = raw[k]); end
    out
end

bobyqa_cfg = get(get(config, "LocalSearchConfig", Dict()), "BOBYQA", Dict())
default_max_iters = get(bobyqa_cfg, "max_iterations", 2000)
max_iterations = MAX_ITERS_ENV === nothing ? default_max_iters : parse(Int, MAX_ITERS_ENV)
rhobeg = get(bobyqa_cfg, "rhobeg", 0.2)
rhoend = get(bobyqa_cfg, "rhoend", 1e-8)
report_freq = get(get(config, "LocalSearchConfig", Dict()), "progress_report_frequency", 1)
detail_freq = get(get(config, "LocalSearchConfig", Dict()), "detail_report_frequency", 50)

mutable struct TrajectoryResult
    index::Int
    start_raw::Vector{Float64}
    start_obj::Float64
    final_raw::Vector{Float64}
    final_unit::Vector{Float64}
    final_obj::Float64
    best_obj::Float64
    retcode::Any
    fevals::Int
    iters::Int
    iteration_history::DataFrame
    final_moments::Union{Nothing,Dict{Symbol,Float64}}
end

trajectory_results = TrajectoryResult[]

function run_traj(idx::Int, raw_start::Vector{Float64})
    println(@sprintf("[refine][traj %d] start", idx))
    z0 = clamp.((raw_start .- lower_bounds) ./ scale_vec, 0, 1)
    base_obj = _unitbox_objective(z0, unit_context)
    last_val = Ref(Inf); best_obj = Ref(base_obj); best_z = Ref(copy(z0))
    hist = DataFrame(trajectory=Int[], iteration=Int[], objective=Float64[], improvement=Float64[], best_objective=Float64[], elapsed=Float64[])
    t0 = time(); it = Ref(0)
    function cb(state, loss)
        it[] += 1
        imp = abs(last_val[] - loss)
        if loss < best_obj[] - 1e-12; best_obj[] = loss; best_z[] = copy(state.u); end
        push!(hist, (idx, it[], loss, imp, best_obj[], time()-t0))
        if it[] % report_freq == 0
            println(@sprintf("[refine][traj %d][it=%d] obj=%.6f best=%.6f Δ=%.3g", idx, it[], loss, best_obj[], imp))
        end
        last_val[] = loss
        return false
    end
    prob = OptimizationProblem(_unitbox_objective, z0, unit_context; lb=zeros(length(z0)), ub=ones(length(z0)))
    sol = solve(prob, NLopt.LN_BOBYQA(); maxiters=max_iterations, callback=cb)
    final_raw_vec = lower_bounds .+ sol.u .* scale_vec
    final_obj_chk, final_mom = try _unitbox_objective(sol.u, unit_context; return_moments=true) catch e; (sol.objective, nothing) end
    TrajectoryResult(idx, raw_start, base_obj, final_raw_vec, sol.u, sol.objective, best_obj[], sol.retcode, sol.stats.fevals, nrow(hist), hist, final_mom)
end

for (i, rec) in enumerate(selected)
    raw = Vector{Float64}(rec["raw"])
    push!(trajectory_results, run_traj(i + START_OFFSET, raw))
end

best_idx = argmin([tr.best_obj for tr in trajectory_results])
best_tr = trajectory_results[best_idx]
best_raw_dict = Dict(Symbol(n)=>best_tr.final_raw[i] for (i,n) in enumerate(param_names))
economic_params = econ_transform(best_raw_dict)

moment_errors = Dict{String,Any}()
if best_tr.final_moments !== nothing
    for (mk, targ) in TARGET_MOMENTS
        if haskey(best_tr.final_moments, mk)
            mv = best_tr.final_moments[mk]
            moment_errors[string(mk)] = Dict(
                "target" => targ,
                "model" => mv,
                "abs_err" => mv - targ,
                "abs_err_mag" => abs(mv - targ),
                "rel_err_pct" => abs(mv - targ) / max(abs(targ), eps()) * 100,
            )
        end
    end
end

combined_hist = vcat([tr.iteration_history for tr in trajectory_results]...)
JOB_ID = get(ENV, "SLURM_JOB_ID", "local_run_" * Dates.format(now(), "yyyymmdd_HHMMSS"))
output_yaml = joinpath(RESULTS_FINAL_DIR, "local_optimization_multistart_$(YEAR_INT)_$(GLOBAL_JOB_ID).yaml")

traj_summary = [Dict(
    "index" => tr.index,
    "start_objective" => tr.start_obj,
    "final_objective" => tr.final_obj,
    "best_objective" => tr.best_obj,
    "improvement" => tr.start_obj - tr.final_obj,
    "improvement_pct" => (tr.start_obj - tr.final_obj)/max(abs(tr.start_obj), eps())*100,
    "iterations" => tr.iters,
    "fevals" => tr.fevals,
    "retcode" => string(tr.retcode),
    "start_raw" => tr.start_raw,
    "final_raw" => tr.final_raw,
    "final_unit" => tr.final_unit,
) for tr in trajectory_results]

results_dict = Dict(
    "job_info" => Dict(
        "slurm_job_id" => JOB_ID,
        "global_job_id" => GLOBAL_JOB_ID,
        "year" => YEAR_INT,
        "timestamp" => string(now()),
        "selection_yaml" => SELECTION_FILE,
    ),
    "optimizer" => "BOBYQA",
    "optimizer_settings" => Dict(
        "max_iterations" => max_iterations,
        "rhobeg" => rhobeg,
        "rhoend" => rhoend,
        "n_trajectories" => length(trajectory_results),
    ),
    "trajectories" => traj_summary,
    "best" => Dict(
        "index" => best_tr.index,
        "objective" => best_tr.best_obj,
        "raw_parameters" => best_tr.final_raw,
        "unit_parameters" => best_tr.final_unit,
        "economic_parameters" => economic_params,
        "moments" => best_tr.final_moments === nothing ? nothing : Dict(string(k)=>v for (k,v) in best_tr.final_moments),
    ),
    "parameters" => Dict(
        "names" => param_names,
        "bounds" => Dict("lower" => lower_bounds, "upper" => upper_bounds),
    ),
    "moments" => Dict(
        "target" => Dict(string(k)=>v for (k,v) in TARGET_MOMENTS),
        "best_model" => best_tr.final_moments === nothing ? nothing : Dict(string(k)=>v for (k,v) in best_tr.final_moments),
        "errors" => moment_errors,
    ),
    "iteration_history" => Dict(
        "trajectory_index" => combined_hist.trajectory,
        "iteration" => combined_hist.iteration,
        "objective" => combined_hist.objective,
        "best_objective" => combined_hist.best_objective,
        "elapsed" => combined_hist.elapsed,
    ),
)

YAML.write_file(output_yaml, results_dict)
println("[refine] ✓ YAML saved => $(output_yaml)")

if EXPORT_CSV
    csv_path = joinpath(RESULTS_FINAL_DIR, "local_optimization_multistart_iterations_$(YEAR_INT)_$(GLOBAL_JOB_ID).csv")
    CSV.write(csv_path, combined_hist)
    println("[refine] ✓ Iteration CSV => $(csv_path)")
end

println(repeat("=", 60))
println("MULTI-START REFINEMENT COMPLETE")
println(@sprintf("Best trajectory %d objective %.6f", best_tr.index, best_tr.best_obj))
println(repeat("=", 60))
