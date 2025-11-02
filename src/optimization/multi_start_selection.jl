#!/usr/bin/env julia

"""
multi_start_selection.jl
=========================

Purpose: Isolate the multi-start candidate selection layer from local refinement.

Reads a completed GA global optimization JSON and produces a YAML file containing
the diversified starting raw parameter vectors (and metadata) for downstream
local refinement. This script DOES NOT run the model or compute moments—it only
works with the historical parameter vectors and objectives recorded in the GA run.

Environment Variables:
  GLOBAL_JOB_ID          (required)  GA job id to target
  YEAR                   (optional)  Year (inferred from filename if omitted)
  TOP_SHARE              (optional)  Fraction (0,1] of top objective rows to consider (default 0.05)
  MAX_CANDIDATES         (optional)  Cap on rows after top filter (default 500)
    TOP_SHARE_EXPANDED     (optional)  Alternate broader share for clustering pre-pass (default = TOP_SHARE)
    MAX_CANDIDATES_EXPANDED(optional)  Alternate broader cap for clustering pre-pass (default = 2000)
  N_TRAJ                 (optional)  Desired number of diversified starts (default 5 or config if present)
  DISTANCE_METRIC        (optional)  'normalized_l2' (default) or 'l2'
  USE_KMEANS             (optional)  '1' enables k-means supplement step (default off)
  KMEANS_K               (optional)  Number of clusters for k-means (default min(N_TRAJ,8))
    OBJECTIVE_THRESHOLD    (optional)  If set, include ALL rows with objective <= threshold instead of TOP_SHARE filtering
    MAX_THRESHOLD_CANDIDATES (optional) Cap when threshold produces many rows (default 20000)

Output YAML (written to results/global_optimization/final/):
  multi_start_selection_{year}_{jobid}.yaml

YAML Keys:
  job_info               – job id, year, timestamp
  input_files            – path to source global JSON
  selection_settings     – all parameters controlling selection
  pool_summary           – counts pre/post filtering
  param_names            – ordered parameter names
  selected               – array of dictionaries (objective, raw, pool_index, distance_to_previous)

Downstream usage:
  GLOBAL_JOB_ID=... YEAR=... SELECTION_FILE=results/.../multi_start_selection_YYYY_JOB.yaml julia multi_start_refine.jl

"""

using JSON3, YAML, DataFrames, Dates, Printf, Statistics
using CSV

const SCRIPT_DIR = @__DIR__
const PROJECT_PATH = SCRIPT_DIR
const RESULTS_FINAL_DIR = joinpath(PROJECT_PATH, "results", "global_optimization", "final")
const CONFIG_PATH = joinpath(PROJECT_PATH, "optimization_config.yaml")
const MODEL_DIR = joinpath(PROJECT_PATH, "src", "structural_model_heterogenous_preferences")

GLOBAL_JOB_ID = get(ENV, "GLOBAL_JOB_ID", nothing)
YEAR          = get(ENV, "YEAR", nothing)
TOP_SHARE     = parse(Float64, get(ENV, "TOP_SHARE", "0.05"))
MAX_CANDIDATES = parse(Int, get(ENV, "MAX_CANDIDATES", "500"))
TOP_SHARE_EXPANDED = parse(Float64, get(ENV, "TOP_SHARE_EXPANDED", string(TOP_SHARE)))
MAX_CANDIDATES_EXPANDED = parse(Int, get(ENV, "MAX_CANDIDATES_EXPANDED", "2000"))
N_TRAJ_ENV    = get(ENV, "N_TRAJ", nothing)
DISTANCE_METRIC = get(ENV, "DISTANCE_METRIC", "normalized_l2")
USE_KMEANS    = get(ENV, "USE_KMEANS", "0") == "1"
KMEANS_K_ENV  = get(ENV, "KMEANS_K", nothing)
MOMENT_DIVERSITY = get(ENV, "MOMENT_DIVERSITY", "0") == "1"
MOMENT_DIVERSITY_DETAILED = get(ENV, "MOMENT_DIVERSITY_DETAILED", "0") == "1"
OBJECTIVE_THRESHOLD = get(ENV, "OBJECTIVE_THRESHOLD", nothing)
MAX_THRESHOLD_CANDIDATES = parse(Int, get(ENV, "MAX_THRESHOLD_CANDIDATES", "20000"))

GLOBAL_JOB_ID === nothing && error("GLOBAL_JOB_ID required")
println("[selection] Multi-start selection for job $(GLOBAL_JOB_ID)")

@assert isdir(RESULTS_FINAL_DIR) "Missing results dir: $(RESULTS_FINAL_DIR)"
matches = filter(f -> occursin("_$(GLOBAL_JOB_ID)", f) && endswith(f, ".json"), readdir(RESULTS_FINAL_DIR))
isempty(matches) && error("No matching GA JSON for job $(GLOBAL_JOB_ID)")

base_file = nothing
restart_files = Tuple{String,DateTime}[]
for f in matches
    if occursin("_restart_", f)
        parts = split(f, "_restart_")
        ts = replace(parts[end], ".json" => "")
        dt = try DateTime(ts, dateformat"yyyymmdd_HHMMSS") catch; DateTime(0001) end
        push!(restart_files, (f, dt))
    else
        if endswith(f, "_" * string(GLOBAL_JOB_ID) * ".json")
            global base_file = f
        end
    end
end

selected_file = if !isempty(restart_files)
    sort!(restart_files, by=x->x[2], rev=true)
    println("[selection] Using latest restart file: ", restart_files[1][1])
    restart_files[1][1]
elseif base_file !== nothing
    println("[selection] Using base file: ", base_file)
    base_file
else
    last(sort(matches))
end

if YEAR === nothing
    if (m = match(r"(20\d{2})", selected_file)) !== nothing
        YEAR = m.captures[1]
    else
        error("Could not infer YEAR; provide YEAR env var")
    end
end
YEAR_INT = parse(Int, YEAR)
println("[selection] YEAR=$(YEAR_INT)")

JSON_PATH = joinpath(RESULTS_FINAL_DIR, selected_file)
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
df = unique(DataFrame(hist_dict))
println(@sprintf("[selection] Unique rows: %d", nrow(df)))

ord = sortperm(df.objective)
df = df[ord, :]

# Candidate slice construction (two modes: threshold vs top-share)
threshold_mode = OBJECTIVE_THRESHOLD !== nothing
top_df_primary = DataFrame()
top_df_expanded = DataFrame()
if threshold_mode
    thr = parse(Float64, OBJECTIVE_THRESHOLD)
    # Lower objective is better; include all rows with objective <= threshold
    mask = df.objective .<= thr
    top_df_primary = df[mask, :]
    println(@sprintf("[selection] Threshold mode: objective <= %.5f produced %d rows", thr, nrow(top_df_primary)))
    if nrow(top_df_primary) == 0
        error("No rows satisfy objective threshold $(thr)")
    end
    if nrow(top_df_primary) > MAX_THRESHOLD_CANDIDATES
        println(@sprintf("[selection] Cropping threshold set to first %d rows (sorted by objective)", MAX_THRESHOLD_CANDIDATES))
        top_df_primary = top_df_primary[1:MAX_THRESHOLD_CANDIDATES, :]
    end
    # In threshold mode expanded set = primary (can later allow even broader inclusion)
    top_df_expanded = top_df_primary
else
    n_top_primary = max(1, Int(ceil(nrow(df)*TOP_SHARE)))
    top_df_primary = df[1:n_top_primary, :]
    if nrow(top_df_primary) > MAX_CANDIDATES
        top_df_primary = top_df_primary[1:MAX_CANDIDATES, :]
    end
    println(@sprintf("[selection] Primary elite slice: top %.2f%% => %d rows (cap %d)", TOP_SHARE*100, nrow(top_df_primary), MAX_CANDIDATES))
    top_df_expanded = top_df_primary
    if USE_KMEANS && (TOP_SHARE_EXPANDED > TOP_SHARE || MAX_CANDIDATES_EXPANDED > MAX_CANDIDATES)
        n_top_expanded = max(1, Int(ceil(nrow(df)*TOP_SHARE_EXPANDED)))
        top_df_expanded = df[1:n_top_expanded, :]
        if nrow(top_df_expanded) > MAX_CANDIDATES_EXPANDED
            top_df_expanded = top_df_expanded[1:MAX_CANDIDATES_EXPANDED, :]
        end
        println(@sprintf("[selection] Expanded slice for clustering: top %.2f%% => %d rows (cap %d)", TOP_SHARE_EXPANDED*100, nrow(top_df_expanded), MAX_CANDIDATES_EXPANDED))
    end
end

# We'll perform clustering on expanded set (if enabled) then run diversity on cluster representatives + primary remainder.
top_df = top_df_primary

N_TRAJ = N_TRAJ_ENV === nothing ? begin
    local_cfg = get(get(data, :config, Dict()), "LocalSearchConfig", Dict())
    ensemble_cfg = get(local_cfg, "ensemble", Dict())
    get(ensemble_cfg, "n_trajectories", 5)
end : parse(Int, N_TRAJ_ENV)

KMEANS_K = KMEANS_K_ENV === nothing ? max(2, min(N_TRAJ, 8)) : parse(Int, KMEANS_K_ENV)

param_matrix = Matrix(top_df[:, param_names])

# If KMeans enabled, run clustering on expanded slice to get cluster representatives first.
cluster_representatives = Int[]  # indices into top_df (primary slice) corresponding to chosen cluster centers
clustering_summary = nothing
if USE_KMEANS
    try
        using Clustering
        exp_matrix = Matrix(top_df_expanded[:, param_names])
        k_target = min(KMEANS_K, size(exp_matrix,1))
        println(@sprintf("[selection] Running KMeans on expanded slice (k=%d, rows=%d)", k_target, size(exp_matrix,1)))
        kres = Clustering.kmeans(exp_matrix', k_target; maxiter=200, init=:kmpp)
        # For each cluster, choose best (lowest objective) member; map back to primary slice if possible
        assignments = kres.assignments
        temp_reps = Int[]
        cluster_sizes = Dict{Int,Int}()
        for cl in 1:k_target
            members = findall(assignments .== cl)
            isempty(members) && continue
            cluster_sizes[cl] = length(members)
            best_local = argmin(top_df_expanded.objective[members])
            chosen_row_expanded = members[best_local]
            target_vec = exp_matrix[chosen_row_expanded, :]
            found_idx = 0
            # search in primary slice only
            for i in 1:size(param_matrix,1)
                if all(param_matrix[i,j] == target_vec[j] for j in 1:size(param_matrix,2))
                    found_idx = i; break
                end
            end
            found_idx > 0 && push!(temp_reps, found_idx)
        end
        temp_reps = unique(temp_reps)
        if !isempty(temp_reps)
            temp_reps = sort(temp_reps, by=i->top_df.objective[i])
            length(temp_reps) > N_TRAJ && (temp_reps = temp_reps[1:N_TRAJ])
            append!(cluster_representatives, temp_reps)
            unique!(cluster_representatives)
            println("[selection] Injecting $(length(cluster_representatives)) cluster representatives as seeds (post-trim)")
            # Explicit global assignment to avoid soft-scope warning when running as a script
            global clustering_summary = Dict(
                "k" => k_target,
                "cluster_sizes" => cluster_sizes,
                "num_representatives" => length(cluster_representatives),
                "expanded_rows" => size(exp_matrix,1),
                "threshold_mode" => threshold_mode,
            )
        else
            println("[selection] No cluster representatives mapped into primary slice; fallback to greedy only")
        end
    catch e
        @warn "KMeans clustering pre-pass failed; proceeding without cluster seeds" e
    end
end

function dist_vec(a, b)
    if DISTANCE_METRIC == "normalized_l2"
        return sqrt(sum(((a .- b) ./ (abs.(b) .+ eps())).^2))
    else
        return sqrt(sum((a .- b).^2))
    end
end

selected = Int[]
distances_to_prev = Float64[]
origin_tags = String[]  # parallel to selected

# Seeding strategy:
push!(selected, 1); push!(distances_to_prev, NaN); push!(origin_tags, "best")
for ci in cluster_representatives
    ci == 1 && continue
    ci in selected && continue
    push!(selected, ci)
    push!(distances_to_prev, NaN)
    push!(origin_tags, "kmeans_seed")
end
length(selected) >= N_TRAJ || nothing
while length(selected) < min(N_TRAJ, size(param_matrix,1))
    best_idx = 0; best_min = -Inf
    for i in 1:size(param_matrix,1)
        i in selected && continue
        cand = view(param_matrix, i, :)
        dmin = Inf
        for j in selected
            d = dist_vec(cand, view(param_matrix, j, :))
            dmin = min(dmin, d)
        end
        if dmin > best_min
            best_min = dmin; best_idx = i
        end
    end
    best_idx == 0 && break
    push!(selected, best_idx)
    push!(distances_to_prev, best_min)
    push!(origin_tags, "greedy")
    println(@sprintf("[selection] Diversified pick #%d => pool_idx=%d dist=%.4f", length(selected), best_idx, best_min))
end

if USE_KMEANS && length(selected) < N_TRAJ && size(param_matrix,1) >= KMEANS_K
    try
        using Clustering
        kres = Clustering.kmeans(param_matrix', KMEANS_K; maxiter=100)
        for cl in 1:KMEANS_K
            members = findall(kres.assignments .== cl)
            isempty(members) && continue
            cand_cluster = sort(members, by=i->top_df.objective[i])
            for idx in cand_cluster
                if !(idx in selected)
                    push!(selected, idx)
                    push!(distances_to_prev, NaN)
                    println(@sprintf("[selection] KMeans supplement cluster=%d idx=%d", cl, idx))
                    break
                end
            end
            length(selected) >= N_TRAJ && break
        end
    catch e
        @warn "KMeans step failed: $e"
    end
end

selected_rows = [Dict(
    "pool_index" => i,
    "objective" => top_df.objective[i],
    "raw" => Vector(param_matrix[i, :]),
    "distance_to_previous" => distances_to_prev[pos],
    "origin" => origin_tags[pos],
) for (pos,i) in enumerate(selected)]

output_yaml = joinpath(RESULTS_FINAL_DIR, "multi_start_selection_$(YEAR_INT)_$(GLOBAL_JOB_ID).yaml")
results = Dict(
    "job_info" => Dict(
        "global_job_id" => GLOBAL_JOB_ID,
        "year" => YEAR_INT,
        "timestamp" => string(now()),
    ),
    "input_files" => Dict("global_search_json" => JSON_PATH),
    "selection_settings" => Dict(
        "top_share" => TOP_SHARE,
        "max_candidates" => MAX_CANDIDATES,
        "n_trajectories" => N_TRAJ,
        "distance_metric" => DISTANCE_METRIC,
        "use_kmeans" => USE_KMEANS,
        "kmeans_k" => KMEANS_K,
        "objective_threshold" => (threshold_mode ? parse(Float64, OBJECTIVE_THRESHOLD) : nothing),
        "threshold_mode" => threshold_mode,
    ),
    "pool_summary" => Dict(
        "total_unique" => nrow(df),
        "top_rows" => nrow(top_df),
        "selected" => length(selected_rows),
    ),
    "param_names" => param_names,
    "selected" => selected_rows,
)

if clustering_summary !== nothing
    results["clustering"] = clustering_summary
end

# ------------------------------------------------------------------
# Parameter-space diversity summary (independent of moment diversity)
# ------------------------------------------------------------------
begin
    selM = zeros(length(selected_rows), length(param_names))
    for (r,(pos, rec)) in enumerate(enumerate(selected_rows))
        selM[r, :] = rec["raw"]
    end
    # Raw L2 distances
    raw_dists = Float64[]
    norm_dists = Float64[]
    ns = size(selM,1)
    for i in 1:ns-1
        ai = view(selM, i, :)
        for j in i+1:ns
            bj = view(selM, j, :)
            push!(raw_dists, sqrt(sum((ai .- bj).^2)))
            # normalized distance consistent with dist_vec definition
            push!(norm_dists, sqrt(sum(((ai .- bj) ./ (abs.(bj) .+ eps())).^2)))
        end
    end
    function summarize(vec)
        isempty(vec) && return Dict(
            "mean"=>0.0, "max"=>0.0, "min"=>0.0, "median"=>0.0)
        Dict(
            "mean" => mean(vec),
            "max" => maximum(vec),
            "min" => minimum(vec),
            "median" => median(vec),
        )
    end
    # Nearest-neighbor (excluding self) distances using raw L2
    nn_raw = Float64[]
    nn_norm = Float64[]
    for i in 1:ns
        ai = view(selM, i, :)
        best_raw = Inf; best_norm = Inf
        for j in 1:ns
            i==j && continue
            bj = view(selM, j, :)
            dr = sqrt(sum((ai .- bj).^2))
            dn = sqrt(sum(((ai .- bj) ./ (abs.(bj) .+ eps())).^2))
            dr < best_raw && (best_raw = dr)
            dn < best_norm && (best_norm = dn)
        end
        push!(nn_raw, best_raw)
        push!(nn_norm, best_norm)
    end
    dist_to_best_raw = [sqrt(sum((selM[i,:] .- selM[1,:]).^2)) for i in 1:ns]
    dist_to_best_norm = [sqrt(sum(((selM[i,:] .- selM[1,:]) ./ (abs.(selM[1,:]) .+ eps())).^2)) for i in 1:ns]
    results["parameter_diversity"] = Dict(
        "num_selected" => ns,
        "raw_l2_pairwise" => summarize(raw_dists),
        "normalized_pairwise" => summarize(norm_dists),
        "nearest_neighbor_raw_mean" => isempty(nn_raw) ? 0.0 : mean(nn_raw),
        "nearest_neighbor_norm_mean" => isempty(nn_norm) ? 0.0 : mean(nn_norm),
        "distance_to_best_raw" => dist_to_best_raw,
        "distance_to_best_normalized" => dist_to_best_norm,
        "distances_chain" => [r["distance_to_previous"] for r in selected_rows],
    )
end

# Optional moment diversity computation
if MOMENT_DIVERSITY
    println("[selection] Computing moment diversity metrics (MOMENT_DIVERSITY=1)...")
    # Load config & target moments similar to refine script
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
    # Weighting matrix (bootstrap or config) if needed later
    bootstrap_wm_path = joinpath(PROJECT_PATH, "results", "bootstrap_moments", "bootstrap_smm_weighting_matrix_$(YEAR_INT).csv")
    WEIGHTING_MATRIX = nothing; MOMENT_ORDER = Symbol[]
    if isfile(bootstrap_wm_path)
        dfW = DataFrame(CSV.File(bootstrap_wm_path))
        WEIGHTING_MATRIX = Matrix{Float64}(dfW)
        MOMENT_ORDER = Symbol.(names(dfW))
    else
        wm_path = _expand(get(tm_cfg, "weighting_matrix", nothing))
        if wm_path !== nothing && isfile(wm_path)
            dfW = DataFrame(CSV.File(wm_path))
            WEIGHTING_MATRIX = Matrix{Float64}(dfW[:,2:end])
            MOMENT_ORDER = Symbol.(names(dfW)[2:end])
        else
            MOMENT_ORDER = Symbol.(collect(keys(TARGET_MOMENTS)))
        end
    end
    # Include model + objective
    include(joinpath(MODEL_DIR, "ModelSetup.jl"))
    include(joinpath(MODEL_DIR, "ModelSolver.jl"))
    include(joinpath(MODEL_DIR, "ModelEstimation.jl"))
    include(joinpath(PROJECT_PATH, "src", "OptimizationObjective.jl"))
    required_functions = [:initializeModel, :solve_model, :simulate_model_data, :compute_model_moments_from_simulation, :update_primitives_results]
    missing = [f for f in required_functions if !isdefined(Main, f)]
    !isempty(missing) && error("Missing model functions for moment diversity: $(missing)")
    embedded_config = get(data, :config)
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
    sim_data_path = _expand(get(tm_cfg, "simulated_data", nothing))
    p_context = (
        param_names = param_names,
        model_config = (prim_base, res_base),
        solver_config = solver_config,
        target_moments = TARGET_MOMENTS,
        sim_df_scaffold = nothing,
        sim_data_path = sim_data_path,
        weighting_matrix = WEIGHTING_MATRIX,
        moment_order = MOMENT_ORDER,
    )
    # Evaluate moments for each selected candidate
    moment_matrix = Float64[]
    moment_records = Vector{Dict{Symbol,Float64}}()
    ordered_targets = [get(TARGET_MOMENTS, m, NaN) for m in MOMENT_ORDER]
    for (idx, rec) in enumerate(selected_rows)
        raw_vec = Vector{Float64}(rec["raw"])
        obj_val, mom = try
            optimization_objective(raw_vec, p_context; return_moments=true)
        catch e
            @warn "Moment evaluation failed for candidate $(idx): $e"; (NaN, Dict{Symbol,Float64}())
        end
        push!(moment_records, mom)
    end
    # Build standardized residual matrix (rows: candidates, cols: moments)
    R = Matrix{Float64}(undef, length(selected_rows), length(MOMENT_ORDER))
    for i in 1:length(selected_rows)
        mom = moment_records[i]
        for (j, m) in enumerate(MOMENT_ORDER)
            mv = haskey(mom, m) ? mom[m] : NaN
            tv = ordered_targets[j]
            R[i,j] = isfinite(mv) && isfinite(tv) ? (mv - tv) / (abs(tv) + eps()) : NaN
        end
    end
    # Replace any remaining NaN rows/cols with zeros (conservative) for covariance
    R_clean = copy(R)
    for i in eachindex(R_clean)
        isfinite(R_clean[i]) || (R_clean[i] = 0.0)
    end
    # Per-moment stats
    per_moment = Dict{String,Any}()
    for (j, m) in enumerate(MOMENT_ORDER)
        col = R[:,j]
        col_clean = filter(isfinite, col)
        if isempty(col_clean)
            per_moment[String(m)] = Dict("std"=>NaN, "range"=>NaN, "min"=>NaN, "max"=>NaN)
        else
            per_moment[String(m)] = Dict(
                "std" => std(col_clean),
                "range" => maximum(col_clean) - minimum(col_clean),
                "min" => minimum(col_clean),
                "max" => maximum(col_clean),
            )
        end
    end
    # Pairwise distances in standardized residual space
    function pairwise_stats(M)
        n = size(M,1)
        dists = Float64[]
        for i in 1:n-1
            for j in i+1:n
                push!(dists, sqrt(sum((M[i,:] .- M[j,:]).^2)))
            end
        end
        isempty(dists) && return Dict(
            "mean_pairwise"=>0.0, "max_pairwise"=>0.0, "min_pairwise"=>0.0, "median_pairwise"=>0.0)
        Dict(
            "mean_pairwise" => mean(dists),
            "max_pairwise" => maximum(dists),
            "min_pairwise" => minimum(dists),
            "median_pairwise" => median(dists),
        )
    end
    pw = pairwise_stats(R_clean)
    # Covariance / effective rank
    C = cov(R_clean)
    evals = try eigvals(Symmetric(C)) catch; Float64[] end
    eff_rank = isempty(evals) ? 0 : count(>(maximum(evals)*1e-6), evals)
    diversity_summary = Dict(
        "num_candidates" => length(selected_rows),
        "num_moments" => length(MOMENT_ORDER),
        "pairwise" => pw,
        "cov_trace" => isempty(evals) ? NaN : sum(evals),
        "effective_rank" => eff_rank,
        "total_std_norm" => sqrt(sum(diag(C))),
    )
    results["moment_diversity"] = Dict(
        "targets" => Dict(String(m)=>get(TARGET_MOMENTS,m,NaN) for m in MOMENT_ORDER),
        "residual_stats" => per_moment,
        "summary" => diversity_summary,
    )
    # Actual model moment value statistics (not standardized residuals)
    value_stats = Dict{String,Any}()
    for (j,m) in enumerate(MOMENT_ORDER)
        vals = Float64[]
        for rec in moment_records
            if haskey(rec, m)
                v = rec[m]
                isfinite(v) && push!(vals, v)
            end
        end
        if isempty(vals)
            value_stats[String(m)] = Dict(
                "mean_model"=>NaN, "std_model"=>NaN, "min_model"=>NaN, "max_model"=>NaN,
                "target"=>get(TARGET_MOMENTS,m,NaN),
                "mean_abs_resid"=>NaN,
                "mean_abs_std_resid"=>NaN,
            )
        else
            target = get(TARGET_MOMENTS,m,NaN)
            # residuals (raw and standardized)
            raw_resid = isfinite(target) ? [v - target for v in vals] : [NaN for _ in vals]
            std_resid = isfinite(target) ? [ (v - target)/(abs(target)+eps()) for v in vals ] : [NaN for _ in vals]
            clean_raw = filter(isfinite, raw_resid); clean_std = filter(isfinite, std_resid)
            value_stats[String(m)] = Dict(
                "mean_model"=>mean(vals),
                "std_model"=> (length(vals)>1 ? std(vals) : 0.0),
                "min_model"=>minimum(vals),
                "max_model"=>maximum(vals),
                "range_model"=>maximum(vals)-minimum(vals),
                "target"=>target,
                "mean_abs_resid"=> isempty(clean_raw) ? NaN : mean(abs.(clean_raw)),
                "mean_abs_std_resid"=> isempty(clean_std) ? NaN : mean(abs.(clean_std)),
            )
        end
    end
    results["moment_diversity"]["value_stats"] = value_stats
    if MOMENT_DIVERSITY_DETAILED
        # Optional: store raw residual matrix (could be large; here small) 
        results["moment_diversity"]["residual_matrix_rows"] = [Dict(String(MOMENT_ORDER[j])=>R[i,j] for j in 1:length(MOMENT_ORDER)) for i in 1:size(R,1)]
        # Also store raw model moment matrices
        results["moment_diversity"]["model_moments_rows"] = [Dict(String(k)=>get(moment_records[i],k,NaN) for k in MOMENT_ORDER) for i in 1:length(moment_records)]
    end
end

YAML.write_file(output_yaml, results)
println("[selection] ✓ Selection YAML => $(output_yaml)")
println(@sprintf("[selection] Produced %d starting vectors", length(selected_rows)))
