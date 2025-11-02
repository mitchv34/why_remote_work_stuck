#!/usr/bin/env julia

"""
multi_start_local_search.jl
=================================

Multi-start local refinement pipeline operating on a completed GA global search
result JSON. Extends the single-start `local_search_standalone.jl` with:

  * Candidate cleaning & filtering
  * Diversity-aware down-selection (distance + optional k-means)
  * **PARALLEL** BOBYQA refinement across multiple starts using Julia threads
  * Aggregated reporting + best trajectory selection
  * Rich per-trajectory iteration history (optionally exported to CSV)
  * Economic-scale parameter reporting for best solution

USAGE (from ga_optimization_standalone/ directory):

  # With automatic threading (uses all available cores)
  julia --threads=auto --project=.. multi_start_local_search.jl
  
  # With specific number of threads
  GLOBAL_JOB_ID=3117770 julia --threads=8 --project=.. multi_start_local_search.jl
  
  # Legacy usage (sequential, single thread)
  GLOBAL_JOB_ID=3117770 julia --project=.. multi_start_local_search.jl

Environment Variables:
  GLOBAL_JOB_ID          (required)  GA job id whose global JSON to refine
  YEAR                    (optional) Year; inferred from filename if omitted
  N_TRAJ                  (optional) Override number of trajectories (default from JSON config or 5)
  MAX_ITERS_LOCAL         (optional) Override per-trajectory max iterations (default 2000)
  EXPORT_ITER_CSV         (optional) If "1" exports combined iteration history CSV
  VERBOSE_EVAL            (optional) Forwarded to objective for verbose evaluations
  DETAILED_VERBOSE_EVAL   (optional) Forwarded to objective for very verbose evaluations

Key Output:
  results/global_optimization/final/local_optimization_multistart_{year}_{jobid}.yaml
  (optional) results/global_optimization/final/local_optimization_multistart_iterations_{year}_{jobid}.csv

YAML Structure (high level):
  job_info, input_files, optimizer, settings, selection_pipeline,
  trajectories: [ {start_raw, start_objective, final_objective, improvement, retcode, iterations, fevals} ... ],
  best: { index, objective, raw_parameters, unit_parameters, economic_parameters, moments },
  parameters: { names, bounds },
  moments: { target, best_model, per_moment_errors },
  iteration_history: { trajectory_index: [...], iteration: [...], objective: [...], best_so_far: [...] }

NOTE: This script intentionally repeats some logic from `local_search_standalone.jl`
for self-containment. Future refactor could extract shared utilities.
"""

using JSON3, YAML, DataFrames, CSV, Dates, Random, StatsBase
using Optimization, OptimizationNLopt
using SciMLBase: ReturnCode
using Suppressor
using Printf

# Thread-safe printing
const PRINT_LOCK = ReentrantLock()

# ------------------------------------------------------------------
# 1. Environment & paths
# ------------------------------------------------------------------
const SCRIPT_DIR = @__DIR__
const PROJECT_PATH = SCRIPT_DIR
const RESULTS_FINAL_DIR = joinpath(PROJECT_PATH, "results", "global_optimization", "final")
const CONFIG_PATH = joinpath(PROJECT_PATH, "optimization_config.yaml")
const MODEL_DIR = joinpath(PROJECT_PATH, "src", "structural_model_heterogenous_preferences")

GLOBAL_JOB_ID = get(ENV, "GLOBAL_JOB_ID", nothing)
YEAR          = get(ENV, "YEAR", nothing)
N_TRAJ_ENV    = get(ENV, "N_TRAJ", nothing)
MAX_ITERS_ENV = get(ENV, "MAX_ITERS_LOCAL", nothing)
DO_EXPORT_CSV = get(ENV, "EXPORT_ITER_CSV", "0") == "1"

if GLOBAL_JOB_ID === nothing && !isempty(ARGS)
    GLOBAL_JOB_ID = ARGS[1]
end
GLOBAL_JOB_ID === nothing && error("GLOBAL_JOB_ID required (env or first argument)")

println("[multi-start] Starting multi-start refinement for job $(GLOBAL_JOB_ID)")

# ------------------------------------------------------------------
# 2. Locate GA JSON (reuse simplified approach from single script)
# ------------------------------------------------------------------
@assert isdir(RESULTS_FINAL_DIR) "Results directory missing: $(RESULTS_FINAL_DIR)"
matches = filter(f -> occursin("_$(GLOBAL_JOB_ID)", f) && endswith(f, ".json"), readdir(RESULTS_FINAL_DIR))
isempty(matches) && error("No global optimization result JSON matches job id $(GLOBAL_JOB_ID)")

base_file = nothing
restart_files = Vector{Tuple{String,DateTime}}()
for f in matches
    if occursin("_restart_", f)
        parts = split(f, "_restart_")
        ts_part = replace(parts[end], ".json" => "")
        dt = try DateTime(ts_part, dateformat"yyyymmdd_HHMMSS") catch; DateTime(0001) end
        push!(restart_files, (f, dt))
    else
        if endswith(f, "_" * string(GLOBAL_JOB_ID) * ".json")
            global base_file = f
        end
    end
end
selected_file = if !isempty(restart_files)
    sort!(restart_files, by = x->x[2], rev=true)
    println("[multi-start] Using latest restart file: ", restart_files[1][1])
    restart_files[1][1]
elseif base_file !== nothing
    println("[multi-start] Using base file: ", base_file)
    base_file
else
    last(sort(matches))
end

if YEAR === nothing
    if (m = match(r"(20\d{2})", selected_file)) !== nothing
        YEAR = m.captures[1]
    else
        error("Could not infer YEAR from filename; provide YEAR env")
    end
end
YEAR_INT = parse(Int, YEAR)
println("[multi-start] YEAR=$(YEAR_INT)")

JSON_PATH = joinpath(RESULTS_FINAL_DIR, selected_file)

# ------------------------------------------------------------------
# 3. Load JSON + candidate history DataFrame
# ------------------------------------------------------------------
data = JSON3.read(read(JSON_PATH, String))
param_names = collect(get(data, :param_names))
all_params = collect(get(data, :all_params))
all_objectives = collect(get(data, :all_objectives))
@assert length(all_params) == length(all_objectives)

hist_dict = Dict(p => Float64[] for p in param_names)
hist_dict["objective"] = Float64[]
for (vec, obj) in zip(all_params, all_objectives)
    for (p,v) in zip(param_names, vec)
        push!(hist_dict[p], v)
    end
    push!(hist_dict["objective"], obj)
end
hist_df = unique(DataFrame(hist_dict))
println(@sprintf("[multi-start] Loaded %d unique evaluation rows", nrow(hist_df)))

# ------------------------------------------------------------------
# 4. Config loading & target moments (same mechanism as single script)
# ------------------------------------------------------------------
config = YAML.load_file(CONFIG_PATH)
embedded_config = get(data, :config)

_expand(path) = path === nothing ? nothing : begin
    p2 = replace(path, "{target_year}" => string(YEAR_INT))
    isabspath(p2) ? p2 : joinpath(PROJECT_PATH, p2)
end

tm_cfg = config["TargetMoments"]
data_file = _expand(get(tm_cfg, "data_file", nothing))
@assert data_file !== nothing && isfile(data_file)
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
@assert !isempty(TARGET_MOMENTS)

# Build weighting matrix (following mpi_old_modified.jl approach)
# MOMENT_ORDER is always derived from TARGET_MOMENTS keys
n_moments = length(TARGET_MOMENTS)
MOMENT_ORDER = collect(keys(TARGET_MOMENTS))

function _build_identity_wm(n)
    println("[multi-start] Using IDENTITY weighting matrix ($n × $n)")
    return Matrix{Float64}(I, n, n)
end

raw_wm_spec = get(tm_cfg, "weighting_matrix", nothing)
if raw_wm_spec === nothing
    println("[multi-start] No weighting_matrix specified, using identity")
    WEIGHTING_MATRIX = _build_identity_wm(n_moments)
else
    wm_token = String(raw_wm_spec)
    lower_token = lowercase(wm_token)
    if lower_token == "identity" || lower_token == "i"
        WEIGHTING_MATRIX = _build_identity_wm(n_moments)
    elseif occursin("bootstrap_moment_std_inv", lower_token)
        # Diagonal weighting from std_inv file
        path = replace(wm_token, "{target_year}" => string(YEAR_INT))
        full_path = _expand(path)
        println("[multi-start] Loading diagonal weights from: $full_path")
        if !isfile(full_path)
            println("[multi-start] Warning: weights file $full_path not found; falling back to identity")
            WEIGHTING_MATRIX = _build_identity_wm(n_moments)
        else
            dfW = DataFrame(CSV.File(full_path))
            # Detect columns: first is moment name, second is weight value
            col_moment = (:moment in names(dfW)) ? :moment : names(dfW)[1]
            col_value = length(names(dfW)) >= 2 ? names(dfW)[2] : names(dfW)[1]
            weight_dict = Dict(Symbol(row[col_moment]) => Float64(row[col_value]) for row in eachrow(dfW))
            WEIGHTING_MATRIX = zeros(Float64, n_moments, n_moments)
            for (i, moment) in enumerate(MOMENT_ORDER)
                w = get(weight_dict, moment, 1.0)  # Default to 1.0 if moment not in file
                WEIGHTING_MATRIX[i,i] = w
            end
            println("[multi-start] Using diagonal weighting matrix: $(size(WEIGHTING_MATRIX))")
        end
    elseif occursin("bootstrap_smm_weighting_matrix", lower_token)
        # Full weighting matrix
        path = replace(wm_token, "{target_year}" => string(YEAR_INT))
        full_path = _expand(path)
        println("[multi-start] Loading full weighting matrix from: $full_path")
        if !isfile(full_path)
            println("[multi-start] Warning: full weighting matrix $full_path not found; using identity")
            WEIGHTING_MATRIX = _build_identity_wm(n_moments)
        else
            dfW = DataFrame(CSV.File(full_path))
            mat = Matrix{Float64}(dfW)
            # If matrix includes a first column of moment names (non-numeric), drop it
            if eltype(mat) != Float64 || size(mat,1) != size(mat,2)
                if eltype(dfW[!,1]) <: AbstractString
                    mat = Matrix{Float64}(dfW[:,2:end])
                end
            end
            if size(mat,1) != size(mat,2) || size(mat,1) != n_moments
                println("[multi-start] Warning: loaded matrix size $(size(mat)) does not match number of target moments $n_moments; using identity")
                WEIGHTING_MATRIX = _build_identity_wm(n_moments)
            else
                WEIGHTING_MATRIX = mat
                println("[multi-start] Using full weighting matrix: $(size(WEIGHTING_MATRIX))")
            end
        end
    else
        println("[multi-start] Unrecognized weighting_matrix token '$wm_token'; using identity")
        WEIGHTING_MATRIX = _build_identity_wm(n_moments)
    end
end

println("[multi-start] MOMENT ORDER ($(length(MOMENT_ORDER)) moments):")
for (i, moment) in enumerate(MOMENT_ORDER)
    println("  $i. $moment")
end

SIM_DATA_PATH = _expand(get(tm_cfg, "simulated_data", nothing))
@assert SIM_DATA_PATH !== nothing && isfile(SIM_DATA_PATH)

# ------------------------------------------------------------------
# 5. Include model + objective
# ------------------------------------------------------------------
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

p_context = (
    param_names      = param_names,
    model_config     = (prim_base, res_base),
    solver_config    = solver_config,
    target_moments   = TARGET_MOMENTS,
    sim_df_scaffold  = nothing, # optionally could preload
    sim_data_path    = SIM_DATA_PATH,
    weighting_matrix = WEIGHTING_MATRIX,
    moment_order     = MOMENT_ORDER,
)

# ------------------------------------------------------------------
# 6. Bounds & scaling util
# ------------------------------------------------------------------
param_bounds_cfg = embedded_config["OptimizationParameters"]["bounds"]
lower_bounds = [param_bounds_cfg[Symbol(n)][1] for n in param_names]
upper_bounds = [param_bounds_cfg[Symbol(n)][2] for n in param_names]
scale_vec = upper_bounds .- lower_bounds
@assert all(scale_vec .> 0)

function _unitbox_objective(z, p; return_moments::Bool=false)
    raw = p.lower .+ z .* p.scale
    return optimization_objective(raw, p.inner; return_moments=return_moments)
end

unit_context_base = (inner=p_context, lower=lower_bounds, upper=upper_bounds, scale=scale_vec, names=param_names)

# Economic transform shared
function econ_transform(raw::Dict{Symbol,Float64})
    out = Dict{String,Float64}()
    if haskey(raw, :aₕ)
        ah = exp(raw[:aₕ]); out["aₕ"]=ah; if haskey(raw,:bₕ); out["bₕ"]=exp(raw[:bₕ]+raw[:aₕ]); end
    elseif haskey(raw, :bₕ); out["bₕ"]=exp(raw[:bₕ]); end
    for k in (:ψ₀, :ϕ, :ν, :c₀, :σ_z); haskey(raw,k) && (out[String(k)] = exp(raw[k])); end  # Added :σ_z
    haskey(raw,:μ) && (out["μ"] = 1 + exp(raw[:μ]))
    haskey(raw,:ρ) && (out["ρ"] = 1 - exp(raw[:ρ]))
    for k in (:χ,:A₁,:κ₀); haskey(raw,k) && (out[String(k)] = raw[k]); end
    out
end

# ------------------------------------------------------------------
# 7. Candidate selection pipeline
# ------------------------------------------------------------------
local_cfg = get(get(data, :config, Dict()), "LocalSearchConfig", Dict())
ensemble_cfg = get(local_cfg, "ensemble", Dict())
default_n_traj = get(ensemble_cfg, "n_trajectories", 5)
N_TRAJ = N_TRAJ_ENV === nothing ? default_n_traj : parse(Int, N_TRAJ_ENV)

selection_cfg = get(get(local_cfg, "multi_start", Dict()), "selection", Dict())
top_share = get(selection_cfg, "top_share", 0.05)
max_candidates = get(selection_cfg, "max_candidates", 500)
distance_metric = get(selection_cfg, "distance_metric", "normalized_l2")
use_kmeans = get(selection_cfg, "kmeans", false)
nk = get(selection_cfg, "kmeans_k", max(2, min(N_TRAJ, 8)))

# Cleaning: remove non-finite, sort by objective
filter_mask = trues(nrow(hist_df))
for c in param_names
    filter_mask .&= isfinite.(hist_df[!, c])
end
filter_mask .&= isfinite.(hist_df.objective)
clean_df = hist_df[filter_mask, :]
ord = sortperm(clean_df.objective)
clean_df = clean_df[ord, :]

n_top = max(1, Int(ceil(nrow(clean_df)*top_share)))
top_df = clean_df[1:n_top, :]
if nrow(top_df) > max_candidates
    top_df = top_df[1:max_candidates, :]
end
println(@sprintf("[multi-start] Candidate pool after top %.2f%% filter: %d", top_share*100, nrow(top_df)))

param_matrix = Matrix(top_df[:, param_names])

function normalized_distance(a, b)
    if distance_metric == "normalized_l2"
        return sqrt(sum(((a .- b) ./ (abs.(b) .+ eps())).^2))
    else
        return sqrt(sum((a .- b).^2))
    end
end

selected_indices = Int[]
push!(selected_indices, 1) # best first
while length(selected_indices) < min(N_TRAJ, size(param_matrix,1))
    best_idx = 0; best_min_dist = -Inf
    for i in 1:size(param_matrix,1)
        i in selected_indices && continue
        cand = view(param_matrix, i, :)
        dmin = Inf
        for j in selected_indices
            d = normalized_distance(cand, view(param_matrix, j, :))
            dmin = min(dmin, d)
        end
        if dmin > best_min_dist
            best_min_dist = dmin; best_idx = i
        end
    end
    best_idx == 0 && break
    push!(selected_indices, best_idx)
    println(@sprintf("[multi-start] Diversified pick #%d => pool_idx=%d min_dist=%.4f", length(selected_indices), best_idx, best_min_dist))
end

if use_kmeans && length(selected_indices) < N_TRAJ && size(param_matrix,1) >= nk
    try
        using Clustering
        kres = Clustering.kmeans(param_matrix', nk; maxiter=100)
        # pick best in each cluster not already selected
        for cl in 1:nk
            members = findall(kres.assignments .== cl)
            isempty(members) && continue
            # choose lowest objective among members not yet chosen
            cand_cluster = sort(members, by=i->top_df.objective[i])
            for idx in cand_cluster
                if !(idx in selected_indices)
                    push!(selected_indices, idx)
                    println(@sprintf("[multi-start] KMeans supplement pick cluster=%d idx=%d", cl, idx))
                    break
                end
            end
            length(selected_indices) >= N_TRAJ && break
        end
    catch e
        @warn "KMeans diversity failed: $e"
    end
end

starts = [Vector(param_matrix[i, :]) for i in selected_indices]
println(@sprintf("[multi-start] Final start set size: %d (requested %d)", length(starts), N_TRAJ))

# ------------------------------------------------------------------
# 8. Per-trajectory optimization
# ------------------------------------------------------------------
bobyqa_cfg = get(get(config, "LocalSearchConfig", Dict()), "BOBYQA", Dict())
default_max_iters = get(bobyqa_cfg, "max_iterations", 2000)
max_iterations = MAX_ITERS_ENV === nothing ? default_max_iters : parse(Int, MAX_ITERS_ENV)
rhobeg = get(bobyqa_cfg, "rhobeg", 0.2)
rhoend = get(bobyqa_cfg, "rhoend", 1e-8)
report_freq = get(get(config, "LocalSearchConfig", Dict()), "progress_report_frequency", 50)
detail_freq = get(get(config, "LocalSearchConfig", Dict()), "detail_report_frequency", 50)

mutable struct TrajectoryResult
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

# Check threading availability and determine parallelism strategy
n_threads = Threads.nthreads()
println("[multi-start] Julia threads available: $n_threads")

# Determine parallelism strategy to avoid thread oversubscription
# The model solver uses threading internally (Threads.@threads), so running multiple
# trajectories in parallel creates massive thread oversubscription (N_TRAJ × n_threads).
# 
# Default strategy: SEQUENTIAL execution (safest)
# Override with: PARALLEL_TRAJECTORIES=1 to enable limited parallel execution
#
# When parallel is enabled, we limit to max(1, n_threads÷8) concurrent trajectories
# to reserve ~8 threads per trajectory for the model solver.

const FORCE_PARALLEL = get(ENV, "PARALLEL_TRAJECTORIES", "0") == "1"
const MAX_PARALLEL_TRAJECTORIES = FORCE_PARALLEL ? min(N_TRAJ, max(1, n_threads ÷ 8)) : 1
const USE_PARALLEL_TRAJECTORIES = (FORCE_PARALLEL && n_threads >= 16 && N_TRAJ > 1)

if USE_PARALLEL_TRAJECTORIES
    println("[multi-start] ⚠ PARALLEL MODE: Running up to $MAX_PARALLEL_TRAJECTORIES trajectories in parallel")
    println("[multi-start] Note: This may cause thread oversubscription. Monitor system resources.")
else
    println("[multi-start] Running trajectories SEQUENTIALLY (default, safest)")
    println("[multi-start] Each trajectory will use all $n_threads threads internally")
    if FORCE_PARALLEL && n_threads < 16
        @warn "Parallel mode requires ≥16 threads. Falling back to sequential."
    end
end

trajectory_results = Vector{TrajectoryResult}(undef, length(starts))

function run_trajectory(idx::Int, start_raw::Vector{Float64})
    lock(PRINT_LOCK) do
        println("[multi-start][traj $(idx)] starting raw: ", round.(start_raw, digits=4))
    end
    z0 = clamp.((start_raw .- lower_bounds) ./ scale_vec, 0.0, 1.0)
    base_obj = try _unitbox_objective(z0, unit_context_base) catch e; error("Trajectory $(idx) initial eval failed: $(e)") end
    lock(PRINT_LOCK) do
        println(@sprintf("[multi-start][traj %d] initial objective=%.6f", idx, base_obj))
    end
    last_val = Ref(Inf)
    best_obj = Ref(base_obj)
    best_z = Ref(copy(z0))
    iteration_history = DataFrame(trajectory=Int[], iteration=Int[], objective=Float64[], improvement=Float64[], best_objective=Float64[], elapsed=Float64[])
    start_time = time(); iter_ref = Ref(0)
    function cb(state, loss)
        iter_ref[] += 1
        it = iter_ref[]
        imp = abs(last_val[] - loss)
        if loss < best_obj[] - 1e-12
            best_obj[] = loss; best_z[] = copy(state.u)
        end
        push!(iteration_history, (idx, it, loss, imp, best_obj[], time()-start_time))
        if it % report_freq == 0
            # Get current parameter values in raw space
            current_raw = lower_bounds .+ state.u .* scale_vec
            # Try to get current moments
            current_moments = nothing
            try
                _, current_moments = _unitbox_objective(state.u, unit_context_base; return_moments=true)
            catch
                # If evaluation fails, skip moment reporting
            end
            
            lock(PRINT_LOCK) do
                println(@sprintf("[multi-start][traj %d][iter=%d] obj=%.6f best=%.6f Δ=%.3g", idx, it, loss, best_obj[], imp))
                println("  Parameters:")
                for (j, pname) in enumerate(param_names)
                    println(@sprintf("    %s = %.6f", pname, current_raw[j]))
                end
                if current_moments !== nothing
                    println("  Moment fit (top 10 largest absolute errors):")
                    moment_errors = [(k, abs(get(TARGET_MOMENTS, k, 0.0) - v)) for (k, v) in current_moments]
                    sort!(moment_errors, by=x->x[2], rev=true)
                    for i in 1:min(10, length(moment_errors))
                        k, err = moment_errors[i]
                        target = get(TARGET_MOMENTS, k, 0.0)
                        model_val = current_moments[k]
                        println(@sprintf("    %s: target=%.6f model=%.6f error=%.6f", k, target, model_val, err))
                    end
                end
            end
        end
        if it % detail_freq == 0
            lock(PRINT_LOCK) do
                println(@sprintf("[multi-start][traj %d][detail] iter=%d obj=%.6f best=%.6f", idx, it, loss, best_obj[]))
            end
        end
        last_val[] = loss
        return false
    end
    prob = OptimizationProblem(_unitbox_objective, z0, unit_context_base; lb=zeros(length(z0)), ub=ones(length(z0)))
    sol = solve(prob, NLopt.LN_BOBYQA(); maxiters=max_iterations, callback=cb)
    final_raw_vec = lower_bounds .+ sol.u .* scale_vec
    final_obj_chk, final_mom = try _unitbox_objective(sol.u, unit_context_base; return_moments=true) catch e; (sol.objective, nothing) end
    TrajectoryResult(start_raw, base_obj, final_raw_vec, sol.u, sol.objective, best_obj[], sol.retcode, sol.stats.fevals, nrow(iteration_history), iteration_history, final_mom)
end

println("[multi-start] Running $(length(starts)) trajectories...")
flush(stdout)

# Run trajectories with controlled parallelism to avoid thread oversubscription
if USE_PARALLEL_TRAJECTORIES && MAX_PARALLEL_TRAJECTORIES > 1
    # Run trajectories in batches to control concurrency
    println("[multi-start] Using batched parallel execution: $MAX_PARALLEL_TRAJECTORIES trajectories at a time")
    batch_size = MAX_PARALLEL_TRAJECTORIES
    for batch_start in 1:batch_size:length(starts)
        batch_end = min(batch_start + batch_size - 1, length(starts))
        batch_indices = batch_start:batch_end
        println("[multi-start] Processing batch: trajectories $(batch_start) to $(batch_end)")
        
        Threads.@threads for i in batch_indices
            trajectory_results[i] = run_trajectory(i, starts[i])
        end
    end
else
    # Run trajectories sequentially (safest approach with nested threading)
    for i in 1:length(starts)
        trajectory_results[i] = run_trajectory(i, starts[i])
    end
end

println("[multi-start] All trajectories completed")
flush(stdout)

# ------------------------------------------------------------------
# 9. Aggregate + choose best
# ------------------------------------------------------------------
best_idx = argmin([tr.best_obj for tr in trajectory_results])
best_tr = trajectory_results[best_idx]

final_raw_dict = Dict(Symbol(n)=>best_tr.final_raw[i] for (i,n) in enumerate(param_names))
economic_params = econ_transform(final_raw_dict)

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

# Build combined iteration history
combined_hist = vcat([tr.iteration_history for tr in trajectory_results]...)

JOB_ID = get(ENV, "SLURM_JOB_ID", "local_run_" * Dates.format(now(), "yyyymmdd_HHMMSS"))
output_yaml = joinpath(RESULTS_FINAL_DIR, "local_optimization_multistart_$(YEAR_INT)_$(GLOBAL_JOB_ID).yaml")

trajectories_summary = [Dict(
    "index" => i,
    "start_objective" => tr.start_obj,
    "final_objective" => tr.final_obj,
    "best_objective" => tr.best_obj,
    "improvement" => tr.start_obj - tr.final_obj,
    "improvement_pct" => (tr.start_obj - tr.final_obj) / max(abs(tr.start_obj), eps()) * 100,
    "iterations" => tr.iters,
    "fevals" => tr.fevals,
    "retcode" => string(tr.retcode),
    "start_raw" => tr.start_raw,
    "final_raw" => tr.final_raw,
    "final_unit" => tr.final_unit,
) for (i,tr) in enumerate(trajectory_results)]

results_dict = Dict(
    "job_info" => Dict(
        "slurm_job_id" => JOB_ID,
        "global_job_id" => GLOBAL_JOB_ID,
        "year" => YEAR_INT,
        "timestamp" => string(now()),
    ),
    "input_files" => Dict(
        "global_search_json" => JSON_PATH,
        "config_file" => CONFIG_PATH,
    ),
    "optimizer" => "BOBYQA",
    "optimizer_settings" => Dict(
        "max_iterations" => max_iterations,
        "rhobeg" => rhobeg,
        "rhoend" => rhoend,
        "n_trajectories" => length(trajectory_results),
    ),
    "selection_pipeline" => Dict(
        "top_share" => top_share,
        "max_candidates" => max_candidates,
        "distance_metric" => distance_metric,
        "kmeans" => use_kmeans,
        "kmeans_k" => nk,
    ),
    "trajectories" => trajectories_summary,
    "best" => Dict(
        "index" => best_idx,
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
println("[multi-start] ✓ YAML saved => $(output_yaml)")

if DO_EXPORT_CSV
    csv_path = joinpath(RESULTS_FINAL_DIR, "local_optimization_multistart_iterations_$(YEAR_INT)_$(GLOBAL_JOB_ID).csv")
    CSV.write(csv_path, combined_hist)
    println("[multi-start] ✓ Iteration history CSV => $(csv_path)")
end

println("\n" * repeat("=", 70))
println("MULTI-START LOCAL REFINEMENT COMPLETE")
println(repeat("=", 70))
println(@sprintf("Best trajectory: %d | Best objective: %.6f", best_idx, best_tr.best_obj))
println("Output YAML: $(basename(output_yaml))")
println(repeat("=", 70))
