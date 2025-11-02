using YAML, CSV, DataFrames, LinearAlgebra
using Base.Threads
using Optimization, OptimizationOptimJL, SciMLBase
using OptimizationNLopt
using OptimizationEvolutionary, Evolutionary
using DataFrames
using Arrow

include(joinpath(@__DIR__, "ModelSetup.jl"))
include(joinpath(@__DIR__, "ModelSolver.jl"))
include(joinpath(@__DIR__, "ModelEstimation.jl"))
    
const PENALTY_FAIL     = 1e10
const PENALTY_NOT_CONV = 1e9

# Configuration entry point (updated to use in-repo GA standalone config per user request)
# Previously: const OPT_CONFIG_FILE = "config/optimization_config.yaml"
const OPT_CONFIG_FILE = "/project/high_tech_ind/searching-flexibility/ga_optimization_standalone/optimization_config.yaml"
        println(rpad(String(mom), 24), @sprintf(" model=%12.6f  target=%12.6f  diff=%12.6f", mv, tv, mv - tv))
    endrching-flexibility/ga_optimization_standalone/optimization_config.yaml"

"""
    load_optimization_config(path::AbstractString=OPT_CONFIG_FILE) -> Dict

Load the unified YAML configuration (single source of truth) returning a Dict.
"""
load_optimization_config(path::AbstractString=OPT_CONFIG_FILE) = YAML.load_file(path)

optimization_config = load_optimization_config()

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

"""
    _get_param_bounds(config::Dict, param_names::Vector{String}) -> (lb, ub) or nothing

Retrieve parameter bounds from GlobalSearchConfig.parameters.bounds, ordered to `param_names`.
Returns two Float64 vectors or nothing if bounds are unavailable/incomplete.
"""
function _get_param_bounds(config::Dict, param_names::Vector{String})
    # Try legacy location: GlobalSearchConfig.parameters.bounds
    gcfg    = get(config, "GlobalSearchConfig", Dict())
    pblock1 = get(gcfg, "parameters", Dict())
    bdict   = get(pblock1, "bounds", nothing)
    # Fallback: OptimizationParameters.bounds (current config layout)
    if bdict === nothing || !(bdict isa Dict)
        opt_block = get(config, "OptimizationParameters", Dict())
        bdict = get(opt_block, "bounds", nothing)
    end
    # If still nothing, abort
    !(bdict isa Dict) && return nothing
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

raw_config = optimization_config

# Expand {target_year} placeholders recursively in a deep-copied config (for parity with GA preprocessing)
function _expand_placeholders!(obj, year_str::String)
    if obj isa Dict
        for (k,v) in collect(obj)
            if v isa AbstractString && occursin("{target_year}", v)
                obj[k] = replace(v, "{target_year}" => year_str)
            else
                _expand_placeholders!(v, year_str)
            end
        end
    elseif obj isa Vector
        for i in eachindex(obj)
            vi = obj[i]
            if vi isa AbstractString && occursin("{target_year}", vi)
                obj[i] = replace(vi, "{target_year}" => year_str)
            else
                _expand_placeholders!(vi, year_str)
            end
        end
    end
    return obj
end

if haskey(raw_config, "target_year")
    ty_str = string(raw_config["target_year"])
    raw_config = deepcopy(raw_config)  # avoid mutating original reference
    _expand_placeholders!(raw_config, ty_str)
end

# Parameter names (must exist)
local_cfg_alt  = get(raw_config, "LocalOptimizationConfig", Dict())
param_block1   = get(local_cfg_alt, "parameters", Dict())
global_cfg     = get(raw_config, "GlobalSearchConfig", Dict())
global_param_block = get(global_cfg, "parameters", Dict())
opt_params_block  = get(raw_config, "OptimizationParameters", Dict())
local_search_cfg  = get(raw_config, "LocalSearchConfig", Dict())
param_block2      = get(local_search_cfg, "parameters", Dict())

param_names = get(param_block1, "names",
              get(param_block2, "names",
              get(global_param_block, "names",
              get(opt_params_block, "names", String[]))))

param_names = param_names isa Vector{String} ? param_names : String.(param_names)
isempty(param_names) && error("No parameter names found in config (checked LocalOptimizationConfig, LocalSearchConfig, GlobalSearchConfig, OptimizationParameters)")
param_syms = Symbol.(param_names)

# Base model parameters
raw_params = get(raw_config, "ModelParameters", Dict())
base_params = Dict{Symbol,Float64}()
for (k,v) in raw_params
base_params[Symbol(k)] = Float64(v)
end
missing_in_base = setdiff(param_syms, collect(keys(base_params)))
!isempty(missing_in_base) && error("Missing base values for parameters: $(missing_in_base)")

# Primitives + Results baseline (use full model initialization for parity with GA pipeline)
@assert isdefined(Main, :initializeModel) "initializeModel not defined; ensure ModelSetup.jl is included"
prim_base, res_base = initializeModel(raw_config)

# Solver controls (support both λ_* and lambda_* key spellings)
solver_opts = get(raw_config, "ModelSolverOptions", Dict())
solver_tol      = Float64(get(solver_opts, "tol", 1e-6))
solver_max_iter = Int(get(solver_opts, "max_iter", 100_000))
λ_S_init        = Float64(get(solver_opts, "λ_S_init", get(solver_opts, "lambda_S_init", 0.05)))
λ_u_init        = Float64(get(solver_opts, "λ_u_init", get(solver_opts, "lambda_u_init", 0.05)))

# Target year
target_year = get(raw_config, "target_year", nothing)
target_year === nothing && error("target_year missing")

# Target moments & weighting config
shared_cfg = get(raw_config, "SharedConfig", Dict())
tm_cfg     = get(shared_cfg, "target_moments", Dict())
if isempty(tm_cfg)
    # Fallback to top-level TargetMoments if present
    tm_cfg = get(raw_config, "TargetMoments", Dict())
end
data_file_tpl = get(tm_cfg, "data_file", "")
isempty(data_file_tpl) && error("No target moments data_file found (checked SharedConfig.target_moments and TargetMoments)")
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

# Weighting matrix logic (replicated from GA pipeline)
raw_wm_spec = get(tm_cfg, "weighting_matrix", nothing)
use_identity_env = get(ENV, "USE_IDENTITY_WEIGHTING", "0") in ("1", "true", "yes")
n_moments = length(moment_order)

function _build_identity(n)
    println("Using IDENTITY weighting matrix (" * string(n) * "," * string(n) * ")" * (use_identity_env ? " (env override)" : ""))
    return Matrix{Float64}(I, n, n)
end

if use_identity_env
    W = _build_identity(n_moments)
else
    if raw_wm_spec === nothing
        @warn "No weighting_matrix token found; using identity"
        W = _build_identity(n_moments)
    else
        wm_token = String(raw_wm_spec)
        lower_token = lowercase(wm_token)
        if lower_token == "identity" || lower_token == "i"
            W = _build_identity(n_moments)
        elseif occursin("bootstrap_moment_std_inv", lower_token)
            path = replace(wm_token, "{target_year}" => string(target_year))
            if !isfile(path)
                @warn "Weights file $path not found; falling back to identity"
                W = _build_identity(n_moments)
            else
                dfW = DataFrame(CSV.File(path))
                col_moment = (:moment in names(dfW)) ? :moment : names(dfW)[1]
                col_value = length(names(dfW)) >= 2 ? names(dfW)[2] : names(dfW)[1]
                weight_dict = Dict(Symbol(row[col_moment]) => Float64(row[col_value]) for row in eachrow(dfW))
                W = zeros(Float64, n_moments, n_moments)
                for (i, moment) in enumerate(moment_order)
                    w = get(weight_dict, moment, 1.0)
                    W[i,i] = w
                    println("  diag weight $moment = $(w)")
                end
                println("Using diagonal weighting matrix from std_inv file: ", size(W))
            end
        elseif occursin("bootstrap_smm_weighting_matrix", lower_token)
            path = replace(wm_token, "{target_year}" => string(target_year))
            if !isfile(path)
                @warn "Full weighting matrix $path not found; using identity"
                W = _build_identity(n_moments)
            else
                dfW = DataFrame(CSV.File(path))
                mat = Matrix{Float64}(dfW)
                if size(mat,1) != size(mat,2) || size(mat,1) != n_moments
                    @warn "Loaded matrix size $(size(mat)) does not match number of target moments $n_moments; using identity"
                    W = _build_identity(n_moments)
                else
                    W = mat
                    println("Using full weighting matrix: ", size(W))
                end
            end
        else
            @warn "Unrecognized weighting_matrix token '$wm_token'; using identity"
            W = _build_identity(n_moments)
        end
    end
end

# Target vector aligned
target_vec = [target_moments[m] for m in moment_order]

"""
    _load_simulation_scaffold(tm_cfg, target_year) -> Union{DataFrame,Nothing}
Minimal helper to load the simulation scaffold once; returns DataFrame or nothing with warnings.
"""
function _load_simulation_scaffold(tm_cfg::Dict, target_year)
    sim_template = get(tm_cfg, "simulated_data", get(tm_cfg, "simulation_scaffold_file", ""))
    sim_path = isempty(sim_template) ? "" : replace(String(sim_template), "{target_year}" => string(target_year))
    if isempty(sim_path)
        @warn "No simulation scaffold path specified in target moments config"; return nothing
    elseif !isfile(sim_path)
        @warn "Simulation scaffold path not found: $sim_path"; return nothing
    end
    try
        if endswith(lowercase(sim_path), ".feather")
            return DataFrame(Arrow.Table(sim_path))
        elseif endswith(lowercase(sim_path), ".csv")
            return CSV.read(sim_path, DataFrame)
        else
            @warn "Unsupported simulation scaffold extension: $sim_path"; return nothing
        end
    catch e
        @warn "Failed loading simulation scaffold ($sim_path): $e"; return nothing
    end
end

sim_scaffold_df_local = _load_simulation_scaffold(tm_cfg, target_year)

# Initial parameter vector (baseline) - no normalization needed for raw parameters
x0 = [base_params[s] for s in param_syms]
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
    target_moments,
    0,
    sim_scaffold_df_local
);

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
ts_context = ThreadSafeContext(shared, local_states);

# Objective (real)
_OBJ_DEBUG = false  # disabled for hardcoded evaluation run
_OBJ_DEBUG_RATE = 1
# Store counters in a closure-captured mutable so they persist across calls
_OBJ_THREAD_COUNTERS = [Base.Threads.Atomic{Int}(0) for _ in 1:Threads.nthreads()]


function f(x, p::ThreadSafeContext)        
    sh = p.shared;
    st = p.local_states[Threads.threadid()];
    if _OBJ_DEBUG
        c = atomic_add!(_OBJ_THREAD_COUNTERS[Threads.threadid()], 1) + 1
        if c % _OBJ_DEBUG_RATE == 1
            @info "[OBJ] start" thr=Threads.threadid() eval=c first_x=x[1] len=length(x)
        end
    end
    t0 = _OBJ_DEBUG ? time() : 0.0

    # 0. Use parameters directly (hardcoded test bypasses normalization)
    x_unnormalized = x

    # 1. Update parameter vector (in-place)
    @inbounds copy!(st.param_values, x_unnormalized)
    _OBJ_DEBUG && (c = _OBJ_THREAD_COUNTERS[Threads.threadid()].value; c % _OBJ_DEBUG_RATE == 1) && @info "[OBJ] after copy" thr=Threads.threadid()

    # 2. Map into Dict and apply transformations (same as GA OptimizationObjective.jl)
    @inbounds for (i, sym) in enumerate(sh.param_syms)
        st.param_dict[sym] = st.param_values[i]
    end
    
    # Apply GA parameter transformations (from OptimizationObjective.jl lines 82-127)
    raw_keys = Set(sh.param_syms)
    
    # aₕ > 0 via exp, and bₕ > 0 via exp(bₕ + aₕ)
    if :aₕ in raw_keys && haskey(st.param_dict, :aₕ)
        x_ah = st.param_dict[:aₕ]
        ah_transformed = exp(x_ah)
        st.param_dict[:aₕ] = ah_transformed
        
        if :bₕ in raw_keys && haskey(st.param_dict, :bₕ)
            x_bh = st.param_values[findfirst(==(Symbol("bₕ")), sh.param_syms)]  # Raw bₕ
            st.param_dict[:bₕ] = exp(x_bh + x_ah)  # exp(bₕ + aₕ) using raw aₕ
        end
    elseif :bₕ in raw_keys && haskey(st.param_dict, :bₕ)
        x_bh = st.param_dict[:bₕ]
        st.param_dict[:bₕ] = exp(x_bh)
    end

    # Other transformations
    :ψ₀ in raw_keys && haskey(st.param_dict, :ψ₀) && (st.param_dict[:ψ₀] = exp(st.param_dict[:ψ₀]))
    :ϕ in raw_keys && haskey(st.param_dict, :ϕ) && (st.param_dict[:ϕ] = exp(st.param_dict[:ϕ]))
    :ν in raw_keys && haskey(st.param_dict, :ν) && (st.param_dict[:ν] = exp(st.param_dict[:ν]))
    :c₀ in raw_keys && haskey(st.param_dict, :c₀) && (st.param_dict[:c₀] = exp(st.param_dict[:c₀]))
    :μ in raw_keys && haskey(st.param_dict, :μ) && (st.param_dict[:μ] = 1 + exp(st.param_dict[:μ]))
    :ρ in raw_keys && haskey(st.param_dict, :ρ) && (st.param_dict[:ρ] = 1 - exp(st.param_dict[:ρ]))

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

    # 5. Simulate once using scaffold
    if sh.sim_scaffold_df === nothing
        _OBJ_DEBUG && @warn "[OBJ] no simulation scaffold" thr=Threads.threadid()
        return PENALTY_FAIL
    end
    simulated_data = try
        simulate_model_data(new_prim, new_res, sh.sim_scaffold_df)
    catch e
        # This is where the DomainError in quadgk integration happens
        println("SIMULATION ERROR (thread $(Threads.threadid())): $e")
        println("  This is expected for some parameter combinations - GA handles this with penalties")
        return PENALTY_FAIL  # 1e10 penalty just like GA
    end
    if _OBJ_DEBUG
        c = _OBJ_THREAD_COUNTERS[Threads.threadid()].value
        if c % _OBJ_DEBUG_RATE == 1
            @info "[OBJ] after simulate" thr=Threads.threadid() dt=round(time()-t0, digits=4)
        end
    end

    # 6. Compute model moments (Dict)
    model_moments = try
        compute_model_moments_from_simulation(
            new_prim,
            new_res,
            simulated_data,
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

##############################
# Hardcoded parameter evaluation (user request)
##############################
println("Hardcoded parameter evaluation (2019 config)")

const HARDCODED_PARAMS = Dict{Symbol,Float64}(
    :μ  => -2.11172864850162,
    :c₀ => -8.186898866198092,
    :bₕ => 0.6495504633154391,
    :κ₀ => 4314.404913328193,
    :ϕ  => -5.822192155473569,
    :ψ₀ => -7.264895564527938,
    :ν  => -8.517848077943958,
    :χ  => 0.3313400870355685,
    :ρ  => -6.7114218964347305,
    :A₁ => 9436.882562893406,
    :aₕ => 0.9110712765137887,
)

# Order vector according to param_names from config
test_params = Float64[]
for pname in param_names
    sym = Symbol(pname)
    haskey(HARDCODED_PARAMS, sym) || error("Hardcoded params missing value for $(pname)")
    push!(test_params, HARDCODED_PARAMS[sym])
end
println("Raw parameter vector (ordered): ", test_params)

# DON'T normalize - hardcoded params are already raw values, not normalized
test_params_normalized = test_params
println("Using raw parameter vector directly (no normalization): ", test_params_normalized)

println("\nEvaluating objective for hardcoded parameters...")
obj_value = f(test_params_normalized, ts_context)
println("Objective value (quadratic form): ", obj_value)

# After objective evaluation, compute & display model moments vs targets explicitly (reuse logic below but without altering targets)
println("\nComputing model moments for reporting...")
begin
    # Unnormalize to feed model building (f already did this internally, but we re-run for clarity)
    # Reuse local state 1
    # Build param dict and apply GA transformations
    pdict = Dict{Symbol,Float64}(sh => test_params[i] for (i, sh) in enumerate(param_syms))
    
    # Apply same transformations as GA (OptimizationObjective.jl)
    raw_keys = Set(param_syms)
    if :aₕ in raw_keys && haskey(pdict, :aₕ)
        x_ah = pdict[:aₕ]
        pdict[:aₕ] = exp(x_ah)
        if :bₕ in raw_keys && haskey(pdict, :bₕ)
            x_bh = test_params[findfirst(==(Symbol("bₕ")), param_syms)]
            pdict[:bₕ] = exp(x_bh + x_ah)
        end
    elseif :bₕ in raw_keys && haskey(pdict, :bₕ)
        pdict[:bₕ] = exp(pdict[:bₕ])
    end
    :ψ₀ in raw_keys && haskey(pdict, :ψ₀) && (pdict[:ψ₀] = exp(pdict[:ψ₀]))
    :ϕ in raw_keys && haskey(pdict, :ϕ) && (pdict[:ϕ] = exp(pdict[:ϕ]))
    :ν in raw_keys && haskey(pdict, :ν) && (pdict[:ν] = exp(pdict[:ν]))
    :c₀ in raw_keys && haskey(pdict, :c₀) && (pdict[:c₀] = exp(pdict[:c₀]))
    :μ in raw_keys && haskey(pdict, :μ) && (pdict[:μ] = 1 + exp(pdict[:μ]))
    :ρ in raw_keys && haskey(pdict, :ρ) && (pdict[:ρ] = 1 - exp(pdict[:ρ]))
    prim_tmp, res_tmp = update_primitives_results(prim_base, deepcopy(res_base), pdict)
    solve_status = solve_model(prim_tmp, res_tmp; tol=solver_tol, max_iter=solver_max_iter, verbose=false, λ_S_init=λ_S_init, λ_u_init=λ_u_init)
    println("Solve status: ", solve_status)
    if ts_context.shared.sim_scaffold_df === nothing
        error("Simulation scaffold not loaded (ts_context.shared.sim_scaffold_df is nothing)")
    end
    try
        sim_data2 = simulate_model_data(prim_tmp, res_tmp, ts_context.shared.sim_scaffold_df)
        model_moments2 = compute_model_moments_from_simulation(prim_tmp, res_tmp, sim_data2, include_moments = moment_order)
    catch e
        println("ERROR in moment computation: $e")
        println("This shows why the parameters get penalty objective in the evaluation function")
        println("The parameters cause numerical issues in the policy array calculation")
        return
    end
    println("\nMoment comparison (model vs target vs diff):")
    for (i, mom) in enumerate(moment_order)
        mv = model_moments2[mom]; tv = target_vec[i]
        println(rpad(String(mom), 24), @sprintf(" model=%12.6f  target=%12.6f  diff=%12.6f", mv, tv, mv - tv))
    end
end

# Test: Verify objective should be zero when target moments equal model moments
println("\n" * "="^60)
println("VERIFICATION TEST: Setting target moments = model moments")
println("="^60)

# Get the best parameters from checkpoint (unnormalized)
best_params_unnorm = test_params
println("Using best parameters (unnormalized): ", best_params_unnorm)

# Update parameter dictionary
test_param_dict = Dict{Symbol,Float64}()
for (i, sym) in enumerate(param_syms)
    test_param_dict[sym] = best_params_unnorm[i]
end

# Create new primitives and results with best parameters
println("Creating primitives and results...")
test_prim, test_res = update_primitives_results(prim_base, deepcopy(res_base), test_param_dict)

# Solve the model
println("Solving model...")
solve_status = solve_model(test_prim, test_res;
                          tol=solver_tol,
                          max_iter=solver_max_iter,
                          verbose=false,
                          λ_S_init=λ_S_init,
                          λ_u_init=λ_u_init)
println("Solve status: ", solve_status)


# Simulate the model
println("Simulating model...")
sim_data = simulate_model_data(test_prim, test_res, sim_scaffold_df)
    
# Compute model moments
println("Computing model moments...")
computed_moments = compute_model_moments_from_simulation(
    test_prim, 
    test_res,
    sim_data,
    include_moments = moment_order
)
    
println("\nComputed model moments:")
for (i, mom) in enumerate(moment_order)
    model_val = computed_moments[mom]
    target_val = target_vec[i]
    println("  $mom: model = $model_val, target = $target_val, diff = $(model_val - target_val)")
end

# Now override the target moments with computed model moments
println("\nOverriding target moments with computed model moments...")
    
# Update the shared context target vector
new_target_vec = [computed_moments[m] for m in moment_order]

# Create a new shared context with updated target moments
new_shared = SharedModeContext(
    shared.param_names,
    shared.param_syms,
    shared.prim_base,
    shared.res_base,
    shared.solver_tol,
    shared.solver_max_iter,
    shared.λ_S_init,
    shared.λ_u_init,
    shared.moment_order,
    new_target_vec,  # Updated target vector
    shared.weighting_matrix,
    shared.param_bounds,
    computed_moments,  # Updated target moments dict
    shared.context_bytes,
    shared.sim_scaffold_df
)

# Create new thread-safe context
new_ts_context = ThreadSafeContext(new_shared, local_states)
    
# Test objective function with updated targets (should be zero)
println("\nTesting objective function with updated target moments...")
# Use raw parameters directly for verification test
final_obj = f(best_params_unnorm, new_ts_context)

println("Final objective value: ", final_obj)
println("Expected: ~0.0")
    