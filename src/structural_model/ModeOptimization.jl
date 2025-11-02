# ============================================================================
# ModeOptimization.jl  (thread & distributed safe local objective – real version)
# ============================================================================

using YAML, CSV, DataFrames, LinearAlgebra
using Distributed
using Base.Threads
using Optimization, OptimizationOptimJL, SciMLBase
using OptimizationNLopt
using OptimizationEvolutionary, Evolutionary
using DataFrames
using Arrow
using SlurmClusterManager

include(joinpath(@__DIR__, "ModelSetup.jl"))
include(joinpath(@__DIR__, "ModelSolver.jl"))
include(joinpath(@__DIR__, "ModelEstimation.jl"))

const PENALTY_FAIL     = 1e10
const PENALTY_NOT_CONV = 1e9
"""
    _default_worker_exeflags() -> Vector{String}

Construct a conservative exeflags array for spawning workers that inherit the
current project and avoid precompile overhead. If JULIA_SYSIMAGE env is set and
points to a file, add it.
"""
function _default_worker_exeflags()
    proj_path = Base.active_project()
    proj_arg = proj_path === nothing ? "." : dirname(proj_path)
    flags = String["--startup-file=no", "--project=$(proj_arg)"]
    sysimg = get(ENV, "JULIA_SYSIMAGE", "")
    if !isempty(sysimg) && isfile(sysimg)
        push!(flags, "--sysimage=$(sysimg)")
    end
    push!(flags, "-e", "ENV[\"JULIA_PKG_PRECOMPILE_AUTO\"]=\"0\"")
    return flags
end

"""
    ensure_distributed_workers!(requested_mode::Symbol)

If `requested_mode` is :distributed and there are no workers yet, attempt to
add workers using SlurmClusterManager when running under SLURM; otherwise add
local workers on the current node. No-op if workers already exist or mode != :distributed.
"""
function ensure_distributed_workers!(requested_mode::Symbol)
    requested_mode === :distributed || return
    
    # Check if user specified exact worker count
    desired_workers = let v = get(ENV, "GA_DISTRIBUTED_WORKERS", "")
        if !isempty(v)
            try
                parse(Int, v)
            catch
                0
            end
        else
            0
        end
    end
    
    # If we already have sufficient workers, don't add more
    if desired_workers > 0 && nworkers() >= desired_workers
        @info "Sufficient workers already available" current=nworkers() desired=desired_workers
        # Still need to initialize them if not done yet
    elseif nworkers() > 0 && desired_workers == 0
        @info "Workers already exist, not adding more" current=nworkers()
        return
    else
        # Need to add workers
        exeflags = _default_worker_exeflags()
        workers_to_add = desired_workers > 0 ? max(0, desired_workers - nworkers()) : 0
        
        # Prefer SLURM-managed workers if multiple tasks were allocated
        if haskey(ENV, "SLURM_NTASKS")
            ntasks = try parse(Int, ENV["SLURM_NTASKS"]) catch; 1 end
            cpus_per_task = try parse(Int, get(ENV, "SLURM_CPUS_PER_TASK", "1")) catch; 1 end
            if ntasks > 1
                try
                    addprocs(SlurmManager(); exeflags=exeflags)
                    @info "Added SLURM workers" nworkers=nworkers() workers=workers()
                    # Fall through to initialization
                catch e
                    @warn "Failed to launch SlurmManager workers; falling back to local addprocs" exception=e
                    # Fallback: add local workers roughly matching tasks-1
                    local_n = max(ntasks - 1, 1)
                    try
                        addprocs(local_n; exeflags=exeflags)
                        @info "Added local fallback workers" nworkers=nworkers()
                        # Fall through to initialization
                    catch e2
                        @warn "Local addprocs fallback failed" exception=e2
                    end
                end
            end
            # Single task allocation: spawn local processes to utilize cores if desired
            if workers_to_add > 0
                try
                    addprocs(workers_to_add; exeflags=exeflags)
                    @info "Added local workers on single-task SLURM allocation" added=workers_to_add total=nworkers()
                    # Fall through to initialization
                catch e
                    @warn "Local addprocs failed on single-task SLURM allocation" exception=e
                end
            elseif cpus_per_task > 1 && desired_workers == 0
                local_n = max(cpus_per_task - 1, 1)
                try
                    addprocs(local_n; exeflags=exeflags)
                    @info "Added local workers on single-task SLURM allocation" nworkers=nworkers()
                    # Fall through to initialization
                catch e
                    @warn "Local addprocs failed on single-task allocation" exception=e
                end
            end
        else
            # Non-SLURM environment: add specified or default workers
            if workers_to_add > 0
                try
                    addprocs(workers_to_add; exeflags=exeflags)
                    @info "Added local workers (non-SLURM)" added=workers_to_add total=nworkers()
                    # Fall through to initialization
                catch e
                    @warn "Local addprocs failed (non-SLURM)" exception=e
                end
            elseif desired_workers == 0
                try
                    addprocs(max(1, Threads.nthreads() ÷ 2); exeflags=exeflags)
                    @info "Added local workers (non-SLURM)" nworkers=nworkers()
                    # Fall through to initialization
                catch e
                    @warn "Local addprocs failed (non-SLURM)" exception=e
                end
            end
        end
    end
    # Initialize workers with required code and settings if any were added
    if nworkers() > 0
        model_dir = @__DIR__
        @info "Initializing workers with model code" workers_count=nworkers() workers_list=workers()
        
        # Initialize all workers properly with @everywhere
        @everywhere begin
            # Activate project
            using Pkg
            Pkg.activate(".")
            
            # Load essential packages 
            using YAML, CSV, DataFrames, LinearAlgebra, Arrow
            using Distributed, Random, Statistics
            
            # Set BLAS threads to 1 to avoid oversubscription
            LinearAlgebra.BLAS.set_num_threads(1)
        end
        
        # Include model files on all workers
        @everywhere begin
            model_dir = $model_dir
            include(joinpath(model_dir, "ModelSetup.jl"))
            include(joinpath(model_dir, "ModelSolver.jl"))
            include(joinpath(model_dir, "ModelEstimation.jl"))
        end
        
        @info "Worker initialization completed successfully" nworkers=nworkers()
    else
        @info "Proceeding without distributed workers (nworkers()=$(nworkers()))"
    end
    return
end


# Configuration entry point (path constant retained only for convenience)
const OPT_CONFIG_FILE = "config/optimization_config.yaml"

"""
    load_optimization_config(path::AbstractString=OPT_CONFIG_FILE) -> Dict

Load the unified YAML configuration (single source of truth) returning a Dict.
"""
load_optimization_config(path::AbstractString=OPT_CONFIG_FILE) = YAML.load_file(path)

"""
    get_cmaes_settings(config::Dict) -> (λ, σ, maxiters, parallel_sym, top_store, sel_num_starts, sel_top_percent)

Extract CMA-ES / Hall-of-Fame related settings from the unified config.
Falls back to robust defaults if fields are missing.
"""
function get_cmaes_settings(config::Dict)
    gcfg       = get(config, "GlobalSearchConfig", Dict())
    cmaes_opts = get(gcfg, "cmaes_options", Dict())
    hof_opts   = get(gcfg, "hall_of_fame", Dict())
    sel_opts   = get(get(hof_opts, "selection_for_local", Dict()), :dummy, nothing) # just to avoid errors
    λ          = get(cmaes_opts, "lambda", 0)
    σ          = get(cmaes_opts, "sigma", 0.20)
    maxiters   = get(cmaes_opts, "max_generations", 500)
    parallel_m = Symbol(get(cmaes_opts, "parallel_mode", "serial"))
    top_store  = get(hof_opts, "capacity", 300)
    sel_cfg    = get(hof_opts, "selection_for_local", Dict())
    sel_num    = get(sel_cfg, "num_starts", 40)
    sel_top    = get(sel_cfg, "top_percent", 0.05)
    return (Int(λ), Float64(σ), Int(maxiters), parallel_m, Int(top_store), Int(sel_num), Float64(sel_top))
end

"""
    get_de_settings(config::Dict) -> (NP, F, CR, maxiters, parallel_sym, top_store)

Extract Differential Evolution (DE) related settings from the unified config.
Falls back sensibly if fields are missing.
"""
function get_de_settings(config::Dict)
    gcfg      = get(config, "GlobalSearchConfig", Dict())
    de_opts   = get(gcfg, "de_options", Dict())
    cma_opts  = get(gcfg, "cmaes_options", Dict())
    hof_opts  = get(gcfg, "hall_of_fame", Dict())
    # population size (NP) typical rule: ~10 * dim if not provided
    NP        = get(de_opts, "population_size", 0)
    F         = get(de_opts, "F", 0.8)
    CR        = get(de_opts, "Cr", get(de_opts, "CR", 0.9))
    maxiters  = get(de_opts, "max_generations", get(cma_opts, "max_generations", 500))
    parallel_m = Symbol(get(de_opts, "parallel_mode", get(cma_opts, "parallel_mode", "serial")))
    top_store = get(hof_opts, "capacity", 300)
    return (Int(NP), Float64(F), Float64(CR), Int(maxiters), parallel_m, Int(top_store))
end

"""
    get_local_ensemble_settings(config::Dict) -> NamedTuple

Extract local ensemble settings (multi-start refinement) from config.
"""
function get_local_ensemble_settings(config::Dict)
    lcfg     = get(config, "LocalOptimizationConfig", Dict())
    ens_opts = get(lcfg, "ensemble_options", Dict())
    two_opts = get(lcfg, "two_start_refinement", Dict())
    return (
        num_starts          = get(ens_opts, "num_starts", 40),
        max_iterations      = get(ens_opts, "max_iterations", 800),
        algorithm           = String(get(ens_opts, "algorithm", "NelderMead")),
        parallel_mode       = Symbol(get(ens_opts, "parallel_mode", "serial")),
        greedy_top_percent  = get(ens_opts, "greedy_top_percent", 0.10),
    two_start_top_pct   = get(two_opts, "top_percent", 0.01),
        fallback_csv        = get(lcfg, "fallback_csv", "results/global_search_results.csv")
    )
end

"""
    _wrap_with_bounds(f, lb, ub)

Create a penalty-wrapped objective that clamps parameters to bounds.
Used when NelderMead is paired with bounds but we want to avoid Fminbox gradient requirement.
"""
function _wrap_with_bounds(f, lb::Vector{Float64}, ub::Vector{Float64})
    function wrapped_f(x, p)
        # Clamp to bounds
        x_clamped = max.(lb, min.(ub, x))
        # Add penalty if outside bounds (soft constraint)
        penalty = sum(max.(0.0, lb .- x).^2) + sum(max.(0.0, x .- ub).^2)
        base_val = f(x_clamped, p)
        return base_val + 1e6 * penalty
    end
    return wrapped_f
end

"""
    _pick_local_solver(name::Union{String,Symbol})

Choose a local optimizer by name. Supports:
- "NelderMead"
- "BOBYQA" (via OptimizationNLopt)
Falls back to NelderMead and warns if unavailable/unknown.
"""
function _pick_local_solver(name::Union{String,Symbol})
    n = lowercase(strip(String(name)))
    if n in ("neldermead", "nelder-mead")
        return NelderMead()
    elseif n == "bobyqa"
        try
            return OptimizationNLopt.LN_BOBYQA()
        catch
            @warn "NLopt BOBYQA not available; falling back to NelderMead"
            return NelderMead()
        end
    elseif n == "cobyla"
        try
            return OptimizationNLopt.LN_COBYLA()
        catch
            @warn "NLopt COBYLA not available; falling back to NelderMead"
            return NelderMead()
        end
    else
        @warn "Unknown local algorithm '$(name)'; using NelderMead"
        return NelderMead()
    end
end

"""
    _get_param_bounds(config::Dict, param_names::Vector{String}) -> (lb, ub) or nothing

Retrieve parameter bounds from GlobalSearchConfig.parameters.bounds, ordered to `param_names`.
Returns two Float64 vectors or nothing if bounds are unavailable/incomplete.
"""
function _get_param_bounds(config::Dict, param_names::Vector{String})
    gcfg   = get(config, "GlobalSearchConfig", Dict())
    pblock = get(gcfg, "parameters", Dict())
    bdict  = get(pblock, "bounds", nothing)
    if !(bdict isa Dict); return nothing; end
    lb = Float64[]; ub = Float64[]
    try
        for p in param_names
            if !haskey(bdict, p); return nothing; end
            b = bdict[p]
            if !(b isa AbstractVector) || length(b) != 2; return nothing; end
            push!(lb, Float64(b[1])); push!(ub, Float64(b[2]))
        end
        return (lb, ub)
    catch
        return nothing
    end
end

"""
    _wrap_with_bounds(f, lb, ub)

Return a new objective that clamps x to [lb, ub] before delegating to f.
Used as a fallback for algorithms that don't natively handle bounds.
"""
function _wrap_with_bounds(f, lb::AbstractVector, ub::AbstractVector)
    function f_clamped(x, p, ctx)
        xc = similar(x)
        @inbounds for i in eachindex(x)
            xi = x[i]
            lbi = lb[i]
            ubi = ub[i]
            if xi < lbi
                xc[i] = lbi
            elseif xi > ubi
                xc[i] = ubi
            else
                xc[i] = xi
            end
        end
        return f(xc, p, ctx)
    end
    return f_clamped
end

# ============================
# Parameter Scaling Functions
# ============================

"""
    normalize_parameters(x::Vector{Float64}, lb::Vector{Float64}, ub::Vector{Float64}) -> Vector{Float64}

Transform parameters from their original bounds [lb, ub] to normalized space [0, 1].
"""
function normalize_parameters(x::Vector{Float64}, lb::Vector{Float64}, ub::Vector{Float64})
    return (x .- lb) ./ (ub .- lb)
end

"""
    unnormalize_parameters(x_normalized::Vector{Float64}, lb::Vector{Float64}, ub::Vector{Float64}) -> Vector{Float64}

Transform parameters from normalized space [0, 1] back to original bounds [lb, ub].
"""
function unnormalize_parameters(x_normalized::Vector{Float64}, lb::Vector{Float64}, ub::Vector{Float64})
    return lb .+ x_normalized .* (ub .- lb)
end

# ----------------------------
# Data structures
# ----------------------------
struct SharedModeContext
    param_names::Vector{String}
    param_syms::Vector{Symbol}

    # Model baseline
    prim_base::Primitives
    res_base::Results

    # Solver controls
    solver_tol::Float64
    solver_max_iter::Int
    λ_S_init::Float64
    λ_u_init::Float64

    # Moments / weighting
    moment_order::Vector{Symbol}      # final ordered moment list (post reconciliation)
    target_vec::Vector{Float64}       # aligned with moment_order
    weighting_matrix::Matrix{Float64} # aligned with moment_order

    # Parameter bounds for scaling (for global optimization)
    param_bounds::Union{Nothing, Tuple{Vector{Float64}, Vector{Float64}}}

    # For validation / reference
    target_moments::Dict{Symbol,Float64}
    context_bytes::Int

    # Simulation scaffold (immutable use only; simulate_model_data copies internally)
    sim_scaffold_df::Union{Nothing,DataFrame}
end

mutable struct LocalState
    param_values::Vector{Float64}            # current x
    param_dict::Dict{Symbol,Float64}         # symbol->value (reused)
    prim_local::Primitives                   # thread’s base (never mutated directly for safety)
    res_local::Results
    model_vec::Vector{Float64}               # length = n_mom
    err_vec::Vector{Float64}
    tmp_vec::Vector{Float64}                 # W * err
end

struct ThreadSafeContext
    shared::SharedModeContext
    local_states::Vector{LocalState}
end

# ============================
# Greedy farthest-point selection from global results
# ============================

"""
    select_starting_points(csv_path::AbstractString, param_names::Vector{String};
                           top_percent::Float64=0.01, N::Int=10,
                           objective_col::Union{Nothing,String}=nothing)

Read global search results, keep the top `top_percent` fraction (lowest objective),
then iteratively select `N` diverse starting points using greedy max-min Euclidean distance.

Returns (starts::Vector{Vector{Float64}}, df_candidates::DataFrame, used_indices::Vector{Int}).
"""
function select_starting_points(csv_path::AbstractString, param_names::Vector{String};
                                top_percent::Float64=0.01, N::Int=10,
                                objective_col::Union{Nothing,String}=nothing)
    @assert 0 < top_percent <= 1 "top_percent must be in (0,1]"
    @assert N >= 1 "N must be >=1"
    isfile(csv_path) || error("Global results CSV not found: $csv_path")
    df = CSV.read(csv_path, DataFrame)
    names_lc = lowercase.(String.(names(df)))
    obj_col = objective_col
    if obj_col === nothing
        # heuristics
        patterns = ["objective", "obj", "loss", "value"]
        for ptn in patterns
            idx = findfirst(==(ptn), names_lc)
            if idx !== nothing; obj_col = String(names(df)[idx]); break; end
            # substring search
            idx2 = findfirst(i -> occursin(ptn, names_lc[i]), eachindex(names_lc))
            if idx2 !== nothing; obj_col = String(names(df)[idx2]); break; end
        end
    end
    obj_col === nothing && error("Could not infer objective column; pass objective_col explicitly.")
    hasproperty(df, Symbol(obj_col)) || error("Objective column $(obj_col) not found in CSV.")

    # Ensure parameter columns exist
    for p in param_names
        hasproperty(df, Symbol(p)) || error("Parameter column '$p' missing in global results.")
    end

    # Sort ascending by objective
    sort!(df, Symbol(obj_col))
    k = max(1, Int(ceil(top_percent * nrow(df))))
    k = min(k, nrow(df))
    cand = view(df, 1:k, :)
    d = length(param_names)
    param_matrix = Matrix{Float64}(undef, k, d)
    for (j,p) in enumerate(param_names)
        param_matrix[:, j] = Float64.(cand[:, Symbol(p)])
    end

    # Greedy selection
    selected_idxs = Int[1]  # start with best (lowest objective)
    if N > k
        @warn "Requested N=$N but only $k candidates in top set; will return $k starts"
    end
    want = min(N, k)
    # Precompute pairwise distances on the fly: store temporary min distances
    # Initialize with distance to first selected
    dist_min = fill(Inf, k)
    first_vec = param_matrix[1, :]
    for i in 2:k
        dist_min[i] = sqrt(sum((param_matrix[i, :] .- first_vec).^2))
    end
    while length(selected_idxs) < want
        # pick index with maximum current min distance, excluding already selected
        best_i = 0; best_d = -Inf
        for i in 1:k
            if !(i in selected_idxs)
                dval = dist_min[i]
                if dval > best_d
                    best_d = dval; best_i = i
                end
            end
        end
        best_i == 0 && break
        push!(selected_idxs, best_i)
        # update dist_min relative to new selected point
        new_vec = param_matrix[best_i, :]
        for i in 1:k
            if !(i in selected_idxs)
                dval = sqrt(sum((param_matrix[i, :] .- new_vec).^2))
                if dval < dist_min[i]
                    dist_min[i] = dval
                end
            end
        end
    end

    starts = [vec(param_matrix[i, :]) for i in selected_idxs]
    return starts, DataFrame(cand), selected_idxs
end

"""
    select_starting_points_from_df(df::DataFrame, param_names; top_percent=0.01, N=10, objective_col=nothing)

Same logic as `select_starting_points` but operates on an in-memory DataFrame that
already contains parameter columns plus an objective column. Returns (starts, df_top, selected_indices).
"""
function select_starting_points_from_df(df::DataFrame, param_names::Vector{String};
                                        top_percent::Float64=0.01, N::Int=10,
                                        objective_col::Union{Nothing,String}=nothing)
    @assert 0 < top_percent <= 1 "top_percent must be in (0,1]"
    @assert N >= 1 "N must be >=1"
    names_lc = lowercase.(String.(names(df)))
    obj_col = objective_col
    if obj_col === nothing
        patterns = ["objective", "obj", "loss", "value"]
        for ptn in patterns
            idx = findfirst(==(ptn), names_lc)
            if idx !== nothing; obj_col = String(names(df)[idx]); break; end
            idx2 = findfirst(i -> occursin(ptn, names_lc[i]), eachindex(names_lc))
            if idx2 !== nothing; obj_col = String(names(df)[idx2]); break; end
        end
    end
    obj_col === nothing && error("Could not infer objective column; pass objective_col explicitly.")
    hasproperty(df, Symbol(obj_col)) || error("Objective column $(obj_col) not found in DataFrame.")
    for p in param_names
        hasproperty(df, Symbol(p)) || error("Parameter column '$p' missing in DataFrame.")
    end
    sort!(df, Symbol(obj_col))
    k = max(1, Int(ceil(top_percent * nrow(df))))
    k = min(k, nrow(df))
    cand = view(df, 1:k, :)
    d = length(param_names)
    param_matrix = Matrix{Float64}(undef, k, d)
    for (j,p) in enumerate(param_names)
        param_matrix[:, j] = Float64.(cand[:, Symbol(p)])
    end
    selected_idxs = Int[1]
    if N > k
        @warn "Requested N=$N but only $k candidates in top set; will return $k starts"
    end
    want = min(N, k)
    dist_min = fill(Inf, k)
    first_vec = param_matrix[1, :]
    for i in 2:k
        dist_min[i] = sqrt(sum((param_matrix[i, :] .- first_vec).^2))
    end
    while length(selected_idxs) < want
        best_i = 0; best_d = -Inf
        for i in 1:k
            if !(i in selected_idxs)
                dval = dist_min[i]
                if dval > best_d
                    best_d = dval; best_i = i
                end
            end
        end
        best_i == 0 && break
        push!(selected_idxs, best_i)
        new_vec = param_matrix[best_i, :]
        for i in 1:k
            if !(i in selected_idxs)
                dval = sqrt(sum((param_matrix[i, :] .- new_vec).^2))
                if dval < dist_min[i]
                    dist_min[i] = dval
                end
            end
        end
    end
    starts = [vec(param_matrix[i, :]) for i in selected_idxs]
    return starts, DataFrame(cand), selected_idxs
end

# ============================
# Ensemble construction
# ============================

"""
    clone_context(ctx::ThreadSafeContext, xstart::Vector{Float64}) -> ThreadSafeContext

Create a trajectory-specific deep clone of the thread-safe context and load starting vector.
SharedModeContext is reused (immutable). LocalState internals are deep-copied.
"""
function clone_context(ctx::ThreadSafeContext, xstart::Vector{Float64})
    sh = ctx.shared
    nT = length(ctx.local_states)
    new_locals = Vector{LocalState}(undef, nT)
    for t in 1:nT
        ls = ctx.local_states[t]
        param_values = copy(xstart)
        param_dict = Dict{Symbol,Float64}(s => xstart[i] for (i,s) in enumerate(sh.param_syms))
        new_locals[t] = LocalState(param_values, param_dict,
                                   deepcopy(ls.prim_local), deepcopy(ls.res_local),
                                   zeros(length(sh.moment_order)), zeros(length(sh.moment_order)), zeros(length(sh.moment_order)))
    end
    return ThreadSafeContext(sh, new_locals)
end

"""
    build_local_ensemble(config_file, global_csv; N=8, top_percent=0.01, mode=:threads, maxiters=50)

Select diverse starting points then build & solve an Optimization ensemble.
mode ∈ (:threads, :distributed, :serial)

Returns (solutions, starts, metadata::Dict)
"""
function build_local_ensemble(
                                config_file::AbstractString,
                                global_csv::AbstractString;
                                N::Int=8,
                                top_percent::Float64=0.01,
                                mode::Symbol=:threads,
                                maxiters::Int=50,
                                algorithm::Symbol=:NelderMead
                            )
    # Build base objective/context once
    f, x0, ctx, param_names = build_model_objective(config_file, :local)
    starts, cand_df, sel_idx = select_starting_points(global_csv, param_names; top_percent=top_percent, N=N)
    # Load config to pull defaults (e.g., algorithm from YAML) and bounds
    cfg = load_optimization_config(config_file)
    loc = get_local_ensemble_settings(cfg)
    chosen_alg_name = (algorithm == :NelderMead) ? loc.algorithm : String(algorithm)
    bounds = _get_param_bounds(cfg, param_names)
    # For NelderMead, ignore bounds to avoid Fminbox gradient requirements
    if lowercase(chosen_alg_name) in ("neldermead", "nelder-mead")
        bounds = nothing  # Ignore constraints for NelderMead
        @info "Using NelderMead without constraints (bounds ignored)"
    end
    # Select solver
    opt = _pick_local_solver(chosen_alg_name)
    @info "Local solver selected" algorithm=chosen_alg_name has_bounds=(bounds !== nothing)
    
    # Create base problem (ignore bounds for NelderMead)
    base_prob = OptimizationProblem(f, x0, ctx)

    # Pre-store starting vectors for reproducibility
    starts_mat = reduce(hcat, starts)

    prob_func = function (prob, i, repeat)
        xstart = starts[i]
        # clone context & build new problem (ignore bounds)
        new_ctx = clone_context(ctx, xstart)
        OptimizationProblem(f, xstart, new_ctx)
    end

    ensemble_prob = EnsembleProblem(base_prob; prob_func=prob_func, safetycopy=false)

    ensemble_alg = mode == :threads ? EnsembleThreads() : mode == :distributed ? EnsembleDistributed() : EnsembleSerial()
    
    # Setup thread-safe progress tracking
    total_trajectories = length(starts)
    completed_count = Base.Threads.Atomic{Int}(0)
    best_objective = Base.Threads.Atomic{Float64}(Inf)
    start_time = time()
    
    @info "Starting local ensemble optimization" trajectories=total_trajectories algorithm=chosen_alg_name maxiters=maxiters mode=mode
    
    # Enhanced problem function with progress tracking
    enhanced_prob_func = function (prob, i, repeat)
        xstart = starts[i]
        new_ctx = clone_context(ctx, xstart)
        
        # Create problem with callback for progress tracking
        opt_prob = OptimizationProblem(f, xstart, new_ctx)
        
        # Track when this trajectory starts
        trajectory_start = time()
        @info "Trajectory $i/$total_trajectories started" thread=Threads.threadid()
        
        return opt_prob
    end
    
    # If only one start, avoid EnsembleProblem dispatch issues and run directly
    if length(starts) == 1
        single_prob = OptimizationProblem(f, starts[1], clone_context(ctx, starts[1]))
        @info "Running single trajectory optimization"
        sol = [solve(single_prob, opt; maxiters=maxiters)]
        final_obj = hasproperty(sol[1], :objective) ? sol[1].objective : (hasproperty(sol[1], :minimum) ? sol[1].minimum : NaN)
        @info "Single trajectory completed" objective=final_obj duration=round(time()-start_time, digits=2)
    else
        # Create ensemble with original prob_func for compatibility
        ensemble_prob = EnsembleProblem(base_prob; prob_func=prob_func, safetycopy=false)
        
        # Monitor progress in background thread (only for threaded mode)
        progress_task = if mode == :threads
            @async begin
                while true
                    sleep(30)  # Check every 30 seconds
                    elapsed = time() - start_time
                    # Simple heuristic: estimate progress based on elapsed time
                    # Assume average trajectory takes maxiters evaluations at ~1-10 eval/sec
                    est_progress = min(1.0, elapsed / (maxiters * total_trajectories / 50))  # rough estimate
                    est_completed = round(Int, est_progress * total_trajectories)
                    
                    if est_progress < 0.95  # Still in progress
                        @info "Ensemble progress estimate" completed_est="$est_completed/$total_trajectories" elapsed_min=round(elapsed/60, digits=1) progress_pct=round(100*est_progress, digits=1)
                    else
                        break
                    end
                end
            end
        else
            nothing
        end
        
        @info "Solving ensemble problem" trajectories=total_trajectories
        sol = solve(ensemble_prob, opt, ensemble_alg; trajectories=total_trajectories, maxiters=maxiters)
        
        # Cancel progress monitoring
        if progress_task !== nothing
            try
                schedule(progress_task, InterruptException(), error=true)
            catch
                # Task might already be finished
            end
        end
        
        # Log completion stats
        elapsed = time() - start_time
        completed = length(sol)
        objectives = [hasproperty(s, :objective) ? s.objective : (hasproperty(s, :minimum) ? s.minimum : NaN) for s in sol]
        best_obj = isempty(objectives) ? NaN : minimum(filter(isfinite, objectives))
        
        @info "Ensemble optimization completed" trajectories_completed=completed best_objective=best_obj total_duration_min=round(elapsed/60, digits=2)
    end

    meta = Dict(
        :param_names => param_names,
        :selected_indices => sel_idx,
        :starts_matrix => starts_mat,
        :candidate_count => size(cand_df,1),
        :top_percent => top_percent,
        :mode => mode,
        :maxiters => maxiters
    )
    return sol, starts, meta
end

"""
    run_local_refinement_ensemble(config_file, global_csv; kwargs...)

Thin wrapper that calls build_local_ensemble and returns its tuple.
"""
function run_local_refinement_ensemble(config_file::AbstractString,
                                       global_csv::AbstractString; kwargs...)
    return build_local_ensemble(config_file, global_csv; kwargs...)
end


# ----------------------------
# Helper: ordered extraction of YAML DataMoments preserving key order
# ----------------------------
function _load_target_moments_ordered(path::String)
    raw = YAML.load_file(path)
    haskey(raw, "DataMoments") || error("YAML missing 'DataMoments'")
    dm = raw["DataMoments"]
    # YAML loader returns Dict; order may already reflect file order, but we record explicitly:
    ordered_syms = Symbol.(collect(keys(dm)))  # preserves insertion order
    target_moments = Dict{Symbol,Float64}()
    for k in ordered_syms
        v = dm[String(k)]
        try
            target_moments[k] = Float64(v)
        catch
            @warn "Skipping non-numeric data moment $k"
        end
    end
    return target_moments, ordered_syms
end

# ----------------------------
# Builder
# ----------------------------
"""
    build_model_objective(config_or_path, type::Symbol=:local)

Build and return the objective closure `f`, initial vector `x0`, thread-safe context, and parameter names.
`config_or_path` may be a Dict (already loaded) or a path string.
`type` ∈ (:global, :local) determines weighting matrix handling.
"""
function build_model_objective(config_or_path, type::Symbol=:local)

    # Check if we are building a global or a local problem
    if !(type in (:global, :local))
        error("type must be :global or :local")
    end
    raw_config = config_or_path isa AbstractString ? YAML.load_file(config_or_path) : config_or_path

    # Parameter names (must exist)
    local_cfg  = get(raw_config, "LocalOptimizationConfig", Dict())
    param_block = get(local_cfg, "parameters", Dict())
    global_cfg = get(raw_config, "GlobalSearchConfig", Dict())
    global_param_block = get(global_cfg, "parameters", Dict())
    param_names = get(param_block, "names", get(global_param_block, "names", String[]))
    param_names = param_names isa Vector{String} ? param_names : String.(param_names)
    isempty(param_names) && error("No parameter names found in config")
    param_syms = Symbol.(param_names)

    # Base model parameters
    raw_params = get(raw_config, "ModelParameters", Dict())
    base_params = Dict{Symbol,Float64}()
    for (k,v) in raw_params
        base_params[Symbol(k)] = Float64(v)
    end
    missing_in_base = setdiff(param_syms, collect(keys(base_params)))
    !isempty(missing_in_base) && error("Missing base values for parameters: $(missing_in_base)")

    # Primitives + Results baseline
    prim_cfg = Dict(
        "ModelParameters" => Dict(String(k)=>v for (k,v) in base_params),
        "ModelGrids"      => get(raw_config, "ModelGrids", Dict())
    )
    prim_base = create_primitives_from_yaml(prim_cfg)
    res_base  = Results(prim_base)

    # Solver controls
    solver_opts = get(raw_config, "ModelSolverOptions", Dict())
    solver_tol      = Float64(get(solver_opts, "tol", 1e-6))
    solver_max_iter = Int(get(solver_opts, "max_iter", 100_000))
    λ_S_init        = Float64(get(solver_opts, "λ_S_init", 0.05))
    λ_u_init        = Float64(get(solver_opts, "λ_u_init", 0.05))

    # Target year
    target_year = get(raw_config, "target_year", nothing)
    target_year === nothing && error("target_year missing")

    # Target moments & weighting config
    shared_cfg = get(raw_config, "SharedConfig", Dict())
    tm_cfg     = get(shared_cfg, "target_moments", Dict())
    data_file_tpl = get(tm_cfg, "data_file", "")
    isempty(data_file_tpl) && error("SharedConfig.target_moments.data_file missing")
    data_file = replace(String(data_file_tpl), "{target_year}" => string(target_year))

    target_moments, yaml_order = _load_target_moments_ordered(data_file)

    # Moment selection (respect moment_sets if not custom)
    active_set_name = get(tm_cfg, "active_moment_set", "custom")
    moment_sets     = get(tm_cfg, "moment_sets", Dict())
    raw_moments     = get(tm_cfg, "moments_to_use", [])
    if active_set_name != "custom" && haskey(moment_sets, active_set_name)
        raw_moments = moment_sets[active_set_name]
    end
    # Build provisional desired set
    desired_syms = Symbol.(String.(raw_moments))
    isempty(desired_syms) && error("No moments specified in config")

    # Final moment_order = intersection preserving target data ordering first
    # Ensure weighting alignment uses this ordering
    moment_order = [m for m in yaml_order if m in desired_syms && haskey(target_moments, m)]
    isempty(moment_order) && error("After reconciliation, no valid moments remain")

    # Weighting matrix
    W = if type == :global
        # For global optimization, always use identity matrix
        Matrix{Float64}(I, length(moment_order), length(moment_order))
    else
        # For local optimization, use the configured weighting matrix
        weighting_template = get(tm_cfg, "weighting_matrix", get(tm_cfg, "weighting_matrix_file", ""))
        if isempty(weighting_template)
            Matrix{Float64}(I, length(moment_order), length(moment_order))
        else
            w_path = replace(String(weighting_template), "{target_year}" => string(target_year))
            if isfile(w_path)
                w_df = CSV.read(w_path, DataFrame)
                # Assume first col labels; reorder rows/cols if labels exist
                if names(w_df, 1) != "moment"
                    Matrix{Float64}(w_df[:, 2:end])
                else
                    # If labeled, extract ordering:
                    file_order = Symbol.(w_df.moment)
                    baseW = Matrix{Float64}(w_df[:, 2:end])
                    # Reindex to moment_order
                    perm = map(m -> findfirst(==(m), file_order), moment_order)
                    any(isnothing, perm) && error("Weighting matrix missing some required moments")
                    baseW[collect(perm), collect(perm)]
                end
            else
                @warn "Weighting matrix not found at $w_path; using identity"
                Matrix{Float64}(I, length(moment_order), length(moment_order))
            end
        end
    end

    # Target vector aligned
    target_vec = [target_moments[m] for m in moment_order]

    # Simulation scaffold (optional)
    sim_template = get(tm_cfg, "simulated_data", "")
    sim_path = isempty(sim_template) ? "" : replace(String(sim_template), "{target_year}" => string(target_year))
    sim_scaffold_df = nothing
    if !isempty(sim_path) && isfile(sim_path)
        try
            if endswith(sim_path, ".feather")
                sim_scaffold_df = DataFrame(Arrow.Table(sim_path))
            elseif endswith(sim_path, ".csv")
                sim_scaffold_df = CSV.read(sim_path, DataFrame)
            else
                @warn "Unsupported simulation scaffold extension: $sim_path"
            end
        catch e
            @warn "Failed loading simulation scaffold ($sim_path): $e"
        end
    end

    # Parameter bounds handling for scaling (global optimization only)
    param_bounds = if type == :global
        _get_param_bounds(raw_config, param_names)
    else
        nothing
    end

    # Initial parameter vector (baseline)
    x0 = [base_params[s] for s in param_syms]
    
    # For global optimization, normalize x0 to [0,1] space
    if type == :global && param_bounds !== nothing
        lb, ub = param_bounds
        x0 = normalize_parameters(x0, lb, ub)
        @info "Parameter scaling enabled" original_bounds=extrema.(eachrow(hcat(lb, ub))) normalized_x0_range=(minimum(x0), maximum(x0))
    end

    # Memory footprint
    mem_bytes = Base.summarysize(param_names) +
                Base.summarysize(param_syms) +
                Base.summarysize(target_vec) +
                Base.summarysize(W) +
                Base.summarysize(moment_order)

    shared = SharedModeContext(
        param_names,
        param_syms,
        prim_base,
        res_base,
        solver_tol,
        solver_max_iter,
        λ_S_init,
        λ_u_init,
        moment_order,
        target_vec,
        W,
        param_bounds,
        target_moments,
        mem_bytes,
        sim_scaffold_df
    )

    # Thread-local states
    nT = Threads.nthreads()
    local_states = Vector{LocalState}(undef, nT)
    n_mom = length(moment_order)
    for t in 1:nT
        prim_t = deepcopy(prim_base)
        res_t  = deepcopy(res_base)
        param_dict = Dict{Symbol,Float64}(s => base_params[s] for s in param_syms) # reused each eval if needed later
        local_states[t] = LocalState(copy(x0), param_dict, prim_t, res_t,
                                     zeros(n_mom), zeros(n_mom), zeros(n_mom))
    end
    ts_context = ThreadSafeContext(shared, local_states)

    # Objective (real)
    _OBJ_DEBUG = get(ENV, "OPT_DEBUG", "0") == "1"
    _OBJ_DEBUG_RATE = parse(Int, get(ENV, "OPT_DEBUG_RATE", "50"))  # log every Nth eval per thread
    # Store counters in a closure-captured mutable so they persist across calls
    _OBJ_THREAD_COUNTERS = [Base.Threads.Atomic{Int}(0) for _ in 1:Threads.nthreads()]

    function f(x, p::ThreadSafeContext)
        sh = p.shared
        st = p.local_states[Threads.threadid()]
        if _OBJ_DEBUG
            c = atomic_add!(_OBJ_THREAD_COUNTERS[Threads.threadid()], 1) + 1
            if c % _OBJ_DEBUG_RATE == 1
                @info "[OBJ] start" thr=Threads.threadid() eval=c first_x=x[1] len=length(x)
            end
        end
        t0 = _OBJ_DEBUG ? time() : 0.0

        # 0. Un-normalize parameters if using scaling (global optimization)
        x_unnormalized = if sh.param_bounds !== nothing
            lb, ub = sh.param_bounds
            unnormalize_parameters(x, lb, ub)
        else
            x
        end

        # 1. Update parameter vector (in-place)
        @inbounds copy!(st.param_values, x_unnormalized)
        _OBJ_DEBUG && (c = _OBJ_THREAD_COUNTERS[Threads.threadid()].value; c % _OBJ_DEBUG_RATE == 1) && @info "[OBJ] after copy" thr=Threads.threadid()

        # 2. Map into Dict (required by update_primitives_results)
        @inbounds for (i, sym) in enumerate(sh.param_syms)
            st.param_dict[sym] = st.param_values[i]
        end

        # 3. Build new primitives/results (return new each call)
        new_prim, new_res = try
            update_primitives_results(sh.prim_base, deepcopy(sh.res_base), st.param_dict)
        catch e
            _OBJ_DEBUG && @warn "[OBJ] update_primitives_results failed" thr=Threads.threadid() err=e
            return PENALTY_FAIL
        end
        if _OBJ_DEBUG
            c = _OBJ_THREAD_COUNTERS[Threads.threadid()].value
            if c % _OBJ_DEBUG_RATE == 1
                @info "[OBJ] after update_primitives" thr=Threads.threadid() dt=round(time()-t0, digits=4)
            end
        end

        # 4. Solve model
        status = try
            solve_model(new_prim, new_res;
                        tol=sh.solver_tol,
                        max_iter=sh.solver_max_iter,
                        verbose=false,
                        λ_S_init=sh.λ_S_init,
                        λ_u_init=sh.λ_u_init)
        catch e
            _OBJ_DEBUG && @warn "[OBJ] solve_model exception" thr=Threads.threadid() err=e
            return PENALTY_FAIL
        end
        if _OBJ_DEBUG
            c = _OBJ_THREAD_COUNTERS[Threads.threadid()].value
            if c % _OBJ_DEBUG_RATE == 1
                @info "[OBJ] after solve" thr=Threads.threadid() status=status dt=round(time()-t0, digits=4)
            end
        end
        status == :converged || return PENALTY_NOT_CONV

    # 5. Simulate (use a per-call copy of the shared scaffold to avoid cross-thread mutation)
    sim_df = if sh.sim_scaffold_df === nothing
            _OBJ_DEBUG && @warn "[OBJ] no simulation scaffold" thr=Threads.threadid()
            return PENALTY_FAIL
        else
            try
        simulate_model_data(new_prim, new_res, copy(sh.sim_scaffold_df))
            catch e
                _OBJ_DEBUG && @warn "[OBJ] simulate_model_data failed" thr=Threads.threadid() err=e
                return PENALTY_FAIL
            end
        end
        if _OBJ_DEBUG
            c = _OBJ_THREAD_COUNTERS[Threads.threadid()].value
            if c % _OBJ_DEBUG_RATE == 1
                @info "[OBJ] after simulate" thr=Threads.threadid() dt=round(time()-t0, digits=4)
            end
        end

    # 6. Compute model moments (Dict) using the freshly simulated data
    local model_moments
    try
            model_moments = compute_model_moments_from_simulation(
                                                                    new_prim,
                                                                    new_res,
                                                                    sim_df,
                                                                    include_moments = sh.moment_order
                                                                )
        catch e
            _OBJ_DEBUG && @warn "[OBJ] compute_model_moments failed" thr=Threads.threadid() err=e
            return PENALTY_FAIL
        end
        if _OBJ_DEBUG
            c = _OBJ_THREAD_COUNTERS[Threads.threadid()].value
            if c % _OBJ_DEBUG_RATE == 1
                @info "[OBJ] after compute moments" thr=Threads.threadid() dt=round(time()-t0, digits=4)
            end
        end

        # 7. Assemble model moment vector (ordered)
        @inbounds for (i, m) in enumerate(sh.moment_order)
            v = get(model_moments, m, NaN)
            if !isfinite(v)
                return PENALTY_FAIL
            end
            st.model_vec[i] = v
        end

        # 8. Error / quadratic form
        @inbounds for i in eachindex(st.err_vec)
            st.err_vec[i] = st.model_vec[i] - sh.target_vec[i]
        end
        mul!(st.tmp_vec, sh.weighting_matrix, st.err_vec)  # tmp = W * err
        obj = dot(st.err_vec, st.tmp_vec)
    if _OBJ_DEBUG
            c = _OBJ_THREAD_COUNTERS[Threads.threadid()].value
            if c % _OBJ_DEBUG_RATE == 1
        @info "[OBJ] done" thr=Threads.threadid() obj=obj total_dt=round(time()-t0, digits=4)
            end
        end
        return isfinite(obj) ? obj : PENALTY_FAIL
    end

    return f, x0, ts_context, param_names
end


# ============================
# Global search phase helpers
# ============================

"""
    run_global_cmaes(config_file; λ=60, σ=0.2, maxiters=400, top_store=200, parallel=:thread, callback=nothing)

Run a global CMA-ES search using Evolutionary.jl via Optimization.jl.
Returns (solution, hof_df::DataFrame, param_names, ctx).

Hall-of-fame (best unique by objective up to top_store) is collected automatically.
"""
function run_global_cmaes(config::Dict; callback=nothing)
    λ, σ, maxiters, parallel_mode, top_store, _, _ = get_cmaes_settings(config)
    # Ensure workers if distributed was requested
    ensure_distributed_workers!(parallel_mode)
    f, x0, ctx, param_names = build_model_objective(config, :global)
    if λ <= 0
        λ_auto = 4 + floor(Int, 3 * log(length(x0)))
        λ = max(λ_auto, min(40, 2 * λ_auto))
    end
    
    # For scaled parameters, use [0,1] bounds; otherwise no bounds
    prob = if ctx.shared.param_bounds !== nothing
        # Global optimization with parameter scaling - use [0,1] bounds
        lb = zeros(length(x0))
        ub = ones(length(x0))
        OptimizationProblem(f, x0, ctx; lb=lb, ub=ub)
    else
        # No scaling (local optimization) - no bounds
        OptimizationProblem(f, x0, ctx)
    end
    
    has_cmaes = @isdefined(Evolutionary) && hasproperty(Evolutionary, :CMAES)
    has_cmaes || error("Evolutionary.CMAES not loaded; ensure OptimizationEvolutionary & Evolutionary in environment.")
    solver = Evolutionary.CMAES(lambda=λ, sigma0=σ)

    # Simple hall-of-fame using a vector of NamedTuples
    hof = Vector{NamedTuple{(:objective,:params),Tuple{Float64,Vector{Float64}}}}()

    # Minimal-footprint checkpointing: one rolling CSV (overwritten)
    # Controls via ENV:
    #   CMAES_CHECKPOINT_EVERY: save checkpoint every N callbacks (default 10; 0 disables)
    #   CMAES_CHECKPOINT_FILE:  explicit path; default: results/global_checkpoint_<JOBID|pid>.csv
    #   CMAES_PROGRESS_EVERY:   print progress every N callbacks (default 5; 0 disables)
    save_every = try parse(Int, get(ENV, "CMAES_CHECKPOINT_EVERY", "10")) catch; 10 end
    log_every  = try parse(Int, get(ENV, "CMAES_PROGRESS_EVERY", "5")) catch; 5 end
    results_dir = "results"
    if save_every > 0 && !isdir(results_dir)
        try mkpath(results_dir) catch; end
    end
    default_id = get(ENV, "SLURM_JOB_ID", string(getpid()))
    chk_path = get(ENV, "CMAES_CHECKPOINT_FILE", joinpath(results_dir, "global_checkpoint_" * default_id * ".csv"))
    cb_count = Ref(0)
    function _save_checkpoint!()
        if isempty(hof); return; end
        obj_vec = [h.objective for h in hof]
        param_mat = hcat([h.params for h in hof]...)'
        df = DataFrame(objective=obj_vec)
        for (i, nm) in enumerate(param_names)
            df[!, nm] = param_mat[:, i]
        end
        try
            CSV.write(chk_path, df)  # overwrite one file only
        catch e
            @warn "Failed to write checkpoint" path=chk_path exception=e
        end
    end
    function hof_cb(state, opt)
        # Extract objective defensively (field names vary across Optimization versions/integrations)
        obj = if hasproperty(state, :value)
            getfield(state, :value)
        elseif hasproperty(state, :f)
            getfield(state, :f)
        elseif hasproperty(state, :objective)
            getfield(state, :objective)
        else
            NaN
        end
        params = if hasproperty(state, :u)
            getfield(state, :u)
        elseif hasproperty(state, :x)
            getfield(state, :x)
        elseif hasproperty(state, :minimizer)
            getfield(state, :minimizer)
        else
            Float64[]
        end
        if obj isa Number && isfinite(obj) && !isempty(params)
            # Un-normalize parameters before storing in hall-of-fame
            params_to_store = if ctx.shared.param_bounds !== nothing
                lb, ub = ctx.shared.param_bounds
                unnormalize_parameters(params, lb, ub)
            else
                params
            end
            push!(hof, (objective=Float64(obj), params=copy(params_to_store)))
            sort!(hof, by=nt->nt.objective)
            if length(hof) > top_store
                resize!(hof, top_store)
            end
        end
        callback !== nothing && callback(state, opt)
        # Progress + periodic checkpoint
        cb_count[] += 1
        if log_every > 0 && cb_count[] % log_every == 0
            best_obj = isempty(hof) ? NaN : hof[1].objective
            @info "CMA-ES progress" callbacks=cb_count[] best_objective=best_obj hof_size=length(hof)
        end
        if save_every > 0 && cb_count[] % save_every == 0
            _save_checkpoint!()
        end
        return false
    end

    # Normalize parallel symbol to what Evolutionary.Options expects (parallelization keyword)
    parallel_sym = parallel_mode === :threads ? :thread : parallel_mode
    if !(parallel_sym in (:serial, :thread, :distributed))
        @warn "Unrecognized parallel symbol $(parallel_mode); defaulting to :serial" requested=parallel_mode
        parallel_sym = :serial
    end
    # Use correct keyword parallelization
    sol = solve(prob, solver; maxiters=maxiters, parallelization=parallel_sym, callback=hof_cb)
    # Build DataFrame
    obj_vec = [h.objective for h in hof]
    param_mat = hcat([h.params for h in hof]...)'
    df = DataFrame(objective=obj_vec)
    for (i, nm) in enumerate(param_names)
        df[!, nm] = param_mat[:, i]
    end
    # Final checkpoint save
    if save_every > 0
        try
            CSV.write(chk_path, df)
        catch e
            @warn "Failed to write final checkpoint" path=chk_path exception=e
        end
    end
    return sol, df, param_names, ctx
end

"""
    run_global_cmaes(config_path::AbstractString; callback=nothing)

Convenience wrapper loading the YAML config from `config_path` and delegating to the
Dict-based `run_global_cmaes(config::Dict)` implementation.
"""
function run_global_cmaes(config_path::AbstractString; callback=nothing)
    cfg = load_optimization_config(config_path)
    return run_global_cmaes(cfg; callback=callback)
end

"""
    run_global_de(config::Dict; callback=nothing)

Run a global Differential Evolution (DE) search using Evolutionary.jl via Optimization.jl.
Returns (solution, hof_df::DataFrame, param_names, ctx).

Reuses the same hall-of-fame + checkpointing conventions as CMA-ES.
"""
function run_global_de(config::Dict; callback=nothing)
    NP, F, CR, maxiters, parallel_mode, top_store = get_de_settings(config)
    # Ensure workers if distributed was requested
    ensure_distributed_workers!(parallel_mode)
    f, x0, ctx, param_names = build_model_objective(config, :global)
    if NP <= 0
        # Heuristic default: 10 * dimension
        NP = max(20, 10 * length(x0))
    end
    
    # For scaled parameters, use [0,1] bounds; otherwise no bounds
    prob = if ctx.shared.param_bounds !== nothing
        # Global optimization with parameter scaling - use [0,1] bounds
        lb = zeros(length(x0))
        ub = ones(length(x0))
        OptimizationProblem(f, x0, ctx; lb=lb, ub=ub)
    else
        # No scaling (local optimization) - no bounds
        OptimizationProblem(f, x0, ctx)
    end

    has_de = @isdefined(Evolutionary) && hasproperty(Evolutionary, :DE)
    has_de || error("Evolutionary.DE not loaded; ensure OptimizationEvolutionary & Evolutionary in environment.")

    # Construct DE solver with robust keyword fallback across versions
    solver = let s = nothing
        try
            s = Evolutionary.DE(NP=NP, F=F, CR=CR)
        catch
            try
                s = Evolutionary.DE(population_size=NP, F=F, CR=CR)
            catch
                try
                    s = Evolutionary.DE(population=NP, F=F, CR=CR)
                catch e
                    error("Could not construct Evolutionary.DE solver; please adjust keywords or update packages: $(e)")
                end
            end
        end
        s
    end

    # Hall-of-fame
    hof = Vector{NamedTuple{(:objective,:params),Tuple{Float64,Vector{Float64}}}}()

    # Checkpointing (reuse CMAES_* env vars for simplicity/compat)
    save_every = try parse(Int, get(ENV, "CMAES_CHECKPOINT_EVERY", "10")) catch; 10 end
    log_every  = try parse(Int, get(ENV, "CMAES_PROGRESS_EVERY", "5")) catch; 5 end
    results_dir = "results"
    if save_every > 0 && !isdir(results_dir)
        try mkpath(results_dir) catch; end
    end
    default_id = get(ENV, "SLURM_JOB_ID", string(getpid()))
    chk_path = get(ENV, "CMAES_CHECKPOINT_FILE", joinpath(results_dir, "global_checkpoint_" * default_id * ".csv"))
    cb_count = Ref(0)
    function _save_checkpoint!()
        if isempty(hof); return; end
        obj_vec = [h.objective for h in hof]
        param_mat = hcat([h.params for h in hof]...)'
        df = DataFrame(objective=obj_vec)
        for (i, nm) in enumerate(param_names)
            df[!, nm] = param_mat[:, i]
        end
        try
            CSV.write(chk_path, df)
        catch e
            @warn "Failed to write checkpoint" path=chk_path exception=e
        end
    end
    function hof_cb(state, opt)
        # Extract objective defensively
        obj = if hasproperty(state, :value)
            getfield(state, :value)
        elseif hasproperty(state, :f)
            getfield(state, :f)
        elseif hasproperty(state, :objective)
            getfield(state, :objective)
        else
            NaN
        end
        params = if hasproperty(state, :u)
            getfield(state, :u)
        elseif hasproperty(state, :x)
            getfield(state, :x)
        elseif hasproperty(state, :minimizer)
            getfield(state, :minimizer)
        else
            Float64[]
        end
        if obj isa Number && isfinite(obj) && !isempty(params)
            # Un-normalize parameters before storing in hall-of-fame
            params_to_store = if ctx.shared.param_bounds !== nothing
                lb, ub = ctx.shared.param_bounds
                unnormalize_parameters(params, lb, ub)
            else
                params
            end
            push!(hof, (objective=Float64(obj), params=copy(params_to_store)))
            sort!(hof, by=nt->nt.objective)
            if length(hof) > top_store
                resize!(hof, top_store)
            end
        end
        callback !== nothing && callback(state, opt)
        cb_count[] += 1
        if log_every > 0 && cb_count[] % log_every == 0
            best_obj = isempty(hof) ? NaN : hof[1].objective
            @info "DE progress" callbacks=cb_count[] best_objective=best_obj hof_size=length(hof)
        end
        if save_every > 0 && cb_count[] % save_every == 0
            _save_checkpoint!()
        end
        return false
    end

    # Normalize parallel symbol to what Evolutionary.Options expects
    parallel_sym = parallel_mode === :threads ? :thread : parallel_mode
    if !(parallel_sym in (:serial, :thread, :distributed))
        @warn "Unrecognized parallel symbol $(parallel_mode); defaulting to :serial" requested=parallel_mode
        parallel_sym = :serial
    end

    sol = solve(prob, solver; maxiters=maxiters, parallelization=parallel_sym, callback=hof_cb)
    # Build DataFrame
    obj_vec = [h.objective for h in hof]
    param_mat = isempty(hof) ? Array{Float64}(undef, 0, length(x0)) : hcat([h.params for h in hof]...)'
    df = DataFrame(objective=obj_vec)
    for (i, nm) in enumerate(param_names)
        df[!, nm] = size(param_mat,1) == 0 ? Float64[] : param_mat[:, i]
    end
    if save_every > 0
        try
            CSV.write(chk_path, df)
        catch e
            @warn "Failed to write final checkpoint" path=chk_path exception=e
        end
    end
    return sol, df, param_names, ctx
end

"""
    run_global_search(config_or_path; callback=nothing)

Dispatch to the configured global search algorithm (CMAES, DE, or GA).
"""
function run_global_search(config_or_path; callback=nothing)
    cfg = config_or_path isa AbstractString ? load_optimization_config(config_or_path) : config_or_path
    gcfg = get(cfg, "GlobalSearchConfig", Dict())
    alg  = String(get(gcfg, "algorithm", "CMAES"))
    alg_l = lowercase(strip(alg))
    if alg_l == "cmaes"
        return run_global_cmaes(cfg; callback=callback)
    elseif alg_l == "de"
        return run_global_de(cfg; callback=callback)
    elseif alg_l == "ga"
        # Load GA module if not already loaded
        if !@isdefined(run_global_ga)
            include(joinpath(@__DIR__, "GeneticAlgorithm.jl"))
        end
        # If GA requests distributed, ensure workers before invoking
        try
            settings = get_ga_settings(cfg)
            ensure_distributed_workers!(settings.parallel_mode)
        catch
            # If GA settings cannot be read, continue without worker setup
        end
        # Avoid world-age issues when including at runtime
        return Base.invokelatest(() -> run_global_ga(cfg; callback=callback))
    else
        @warn "Unknown GlobalSearch algorithm '$(alg)'; defaulting to CMA-ES"
        return run_global_cmaes(cfg; callback=callback)
    end
end

"""
    build_local_ensemble_from_job(config_file, job_id; kwargs...)

Convenience wrapper: resolves `results/global_checkpoint_<job_id>.csv` and
calls `build_local_ensemble(config_file, csv; kwargs...)`.
"""
function build_local_ensemble_from_job(config_file::AbstractString, job_id; kwargs...)
    jid = String(job_id)
    csv = joinpath("results", "global_checkpoint_" * jid * ".csv")
    isfile(csv) || error("Checkpoint CSV not found: " * csv)
    return build_local_ensemble(config_file, csv; kwargs...)
end

"""
    build_local_ensemble(config::Dict, hof_df::DataFrame)

Select diverse starting points from a Hall-of-Fame DataFrame and run a multi-start local ensemble.
"""
function build_local_ensemble(config::Dict, hof_df::DataFrame)
    loc = get_local_ensemble_settings(config)
    f, x0, ctx, param_names = build_model_objective(config, :local)
    starts, _, sel_idx = select_starting_points_from_df(hof_df, param_names; top_percent=loc.greedy_top_percent, N=loc.num_starts)
    # Pick solver and bounds
    opt = _pick_local_solver(loc.algorithm)
    bounds = _get_param_bounds(config, param_names)
    base_prob = bounds === nothing ?
        OptimizationProblem(f, x0, ctx) :
        OptimizationProblem(f, x0, ctx; lb=bounds[1], ub=bounds[2])
    prob_func = (prob, i, repeat) -> begin
        new_ctx = clone_context(ctx, starts[i])
    bounds === nothing ? OptimizationProblem(f, starts[i], new_ctx) : OptimizationProblem(f, starts[i], new_ctx; lb=bounds[1], ub=bounds[2])
    end
    # If only one start, fall back to single optimization to avoid ensemble overhead / method issues
    sol = nothing
    if length(starts) == 1
        single_prob = bounds === nothing ?
            OptimizationProblem(f, starts[1], clone_context(ctx, starts[1])) :
            OptimizationProblem(f, starts[1], clone_context(ctx, starts[1]); lb=bounds[1], ub=bounds[2])
        single_sol = solve(single_prob, opt; maxiters=loc.max_iterations)
        sol = [single_sol]
    else
    ensemble_prob = EnsembleProblem(base_prob; prob_func=prob_func, safetycopy=false)
    ensemble_alg = loc.parallel_mode == :thread ? EnsembleThreads() : loc.parallel_mode == :distributed ? EnsembleDistributed() : EnsembleSerial()
    # Use positional ensemble algorithm argument and support single-start fallback handled above
    sol = solve(ensemble_prob, opt, ensemble_alg; trajectories=length(starts), maxiters=loc.max_iterations)
    end
    meta = Dict(
        :selected_indices => sel_idx,
        :param_names => param_names,
        :top_percent => loc.greedy_top_percent,
        :num_starts => loc.num_starts
    )
    return sol, starts, meta
end

"""
    select_local_starts_from_hof(hof_df, param_names; N=20, top_percent=0.1)

Convenience wrapper over select_starting_points_from_df for hall-of-fame DataFrame.
Returns starts vector.
"""
function select_local_starts_from_hof(hof_df::DataFrame, param_names; N::Int=20, top_percent::Float64=0.1)
    starts, _, _ = select_starting_points_from_df(hof_df, param_names; N=N, top_percent=top_percent)
    return starts
end

#?=========================================================================================
#? Testing (guarded)
#?=========================================================================================

if get(ENV, "RUN_OPT_TESTS", "0") == "1"
    cfg = load_optimization_config()
    @info "Running guarded smoke tests (config-driven)" threads=Threads.nthreads()
    try
        sol, hof_df, pnames, ctx = run_global_cmaes(cfg)
        @info "Global CMA-ES smoke run" best = sol.objective hof_size=size(hof_df,1)
        if size(hof_df,1) > 0
            sol_loc, starts_loc, meta = build_local_ensemble(cfg, hof_df)
            @info "Local ensemble smoke run" trajectories=length(sol_loc)
        end
    catch e
        @error "Smoke test pipeline failed" exception=e
    end
end


"""
    repl_summarize_solutions(sol, param_names)

Convert a collection of OptimizationSolutions to a DataFrame (objective + params).
"""
function repl_summarize_solutions(sol, param_names)
    objs = [s.objective for s in sol]
    mats = hcat([s.u for s in sol]...)'
    df = DataFrame(objective = objs)
    for (i, nm) in enumerate(param_names)
        df[!, nm] = mats[:, i]
    end
    return df
end

