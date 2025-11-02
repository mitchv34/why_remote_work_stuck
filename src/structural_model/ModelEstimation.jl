# ModelEstimation.jl depends on types and functions defined in ModelSetup.jl and
# ModelSolver.jl (e.g. `Primitives`, `Results`, `update_params_and_resolve`).
# To avoid re-defining docstrings and symbols when files are included multiple
# times in the same session, do NOT include the core files here. The top-level
# runner should include `ModelSetup.jl` and `ModelSolver.jl` once before
# including `ModelEstimation.jl`.

using Random, Statistics, Distributions, LinearAlgebra, ForwardDiff
using Interpolations  # Needed for linear_interpolation in simulate_model_data
using Printf, YAML
using CategoricalArrays  # Needed for categorical variables in regression

# Optional dependencies
try
    using Arrow
catch e
    @warn "Arrow package not available. Some features may be limited."
end

# --- Moment / Regression Constants (added) ---
# Minimum sample sizes for reliable regression-based moments
const MIN_RH_ABS = 50              # Remote + Hybrid combined observations
const MIN_INPERSON_ABS = 25        # In-person observations (lowered from 50 to reduce false degeneracy flags)
const MIN_PSI_GROUP = 30           # Each ψ quantile group size
const MIN_CLUSTER_LEVELS = 5       # Minimum distinct levels for industry / occupation

# Sentinel value used when a regression-based moment cannot be computed due to degeneracy
const SENTINEL_MOMENT = 9999.0
using CSV, DataFrames
using JSON3, YAML
using QuadGK # For numerical integration in Gumbel model
using FixedEffectModels # For regression-based moment computation
# using Suppressor # For suppressing FixedEffectModels output

"""
    load_moments_from_yaml(filepath::String)

Load data moments from a specified YAML file. The YAML file is expected to have
a top-level key `DataMoments` containing a dictionary of moment names to values.
"""
function load_moments_from_yaml(filepath::String)
    if !isfile(filepath)
        error("YAML file not found at path: \$filepath")
    end
    
    yaml_data = YAML.load_file(filepath)
    
    if !haskey(yaml_data, "DataMoments")
        error("YAML file must contain a 'DataMoments' key.")
    end
    
    # Convert keys to symbols for consistency
    return Dict{Symbol, Any}(Symbol(k) => v for (k, v) in yaml_data["DataMoments"])
end

# Global cache for simulation scaffolding datasets (path => DataFrame) to avoid repeated disk I/O
const _SIM_SCAFFOLD_CACHE = Dict{String, DataFrame}()

# ---------------------------------------------------------------------------
# Degeneracy warning throttle refs (defensive global initialization)
# These are defined at top-level so they're always present on every worker
# as soon as this file is included. We avoid conditional creation inside
# performance-sensitive inner loops to eliminate UndefVarError races.
# Environment variable DEGEN_WARN_LIMIT can cap warnings (default 10).
const _DEGEN_WARN_COUNT_REF = Ref(0)
const _DEGEN_WARN_LIMIT_REF = Ref(try parse(Int, get(ENV, "DEGEN_WARN_LIMIT", "10")) catch; 10 end)

"""
    _reset_degeneracy_warning_counters!()

Reset (on demand / in tests) the degeneracy warning throttle counters.
Safe to call on any worker.
"""
function _reset_degeneracy_warning_counters!()
    _DEGEN_WARN_COUNT_REF[] = 0
end

"""
    _next_degeneracy_warning_allowed() -> Bool

Increment counter if still below limit and return whether a warning should
be emitted. This encapsulates the throttle logic; callers just check the
returned Bool before @warn.
"""
@inline function _next_degeneracy_warning_allowed()
    c = _DEGEN_WARN_COUNT_REF[]
    lim = _DEGEN_WARN_LIMIT_REF[]
    if c < lim
        _DEGEN_WARN_COUNT_REF[] = c + 1
        return true
    end
    return false
end

"""
    _weighted_quantile(values, weights, q)

Calculates the q-th quantile for a set of values with corresponding weights.
This is necessary for calculating quantiles from gridded model output.
"""
function _weighted_quantile(values::AbstractVector{T}, weights::AbstractVector{T}, q::Real) where {T<:Real}
    if !(0 <= q <= 1); throw(ArgumentError("Quantile q must be in [0,1]")); end
    n = length(values)
    if n == 0; return NaN; end
    if length(weights) != n; throw(ArgumentError("values and weights must have same length")); end
    # Normalize weights
    w = copy(weights)
    s = sum(w)
    if s <= 0; throw(ArgumentError("Weights must sum to positive value")); end
    w ./= s
    # Sort by values
    idx = sortperm(values)
    vs = values[idx]
    ws = w[idx]
    cdf = cumsum(ws)
    # Find first index where cdf >= q
    for (i, c) in enumerate(cdf)
        if c >= q
            return vs[i]
        end
    end
    return last(vs)
end

function update_primitives_results(
                                    prim::Primitives,
                                    res::Results,
                                    params_to_update::Dict=Dict();
                                    kwargs...,
                                )
    
    # --- Stage 1: Read current values or overrides (type-stable locals) ---
    # Scalars
    A₀   = get(params_to_update, :A₀, prim.A₀)
    A₁   = get(params_to_update, :A₁, prim.A₁)
    ψ₀   = get(params_to_update, :ψ₀, prim.ψ₀)
    ϕ    = get(params_to_update, :ϕ,  prim.ϕ)
    ν    = get(params_to_update, :ν,  prim.ν)
    μ_z  = get(params_to_update, :μ_z, prim.μ_z)  # LogNormal location
    σ_z  = get(params_to_update, :σ_z, prim.σ_z)
    χ    = get(params_to_update, :χ,  prim.χ)
    γ₀   = get(params_to_update, :γ₀, prim.γ₀)
    γ₁   = get(params_to_update, :γ₁, prim.γ₁)
    ρ    = get(params_to_update, :ρ,  prim.ρ)

    κ₀   = get(params_to_update, :κ₀, prim.κ₀)
    κ₁   = get(params_to_update, :κ₁, prim.κ₁)
    βv   = get(params_to_update, :β,  prim.β)
    δv   = get(params_to_update, :δ,  prim.δ)
    b    = get(params_to_update, :b,  prim.b)
    ξ    = get(params_to_update, :ξ,  prim.ξ)

    # Grids and bounds
    n_ψ   = prim.n_ψ
    ψ_min = get(params_to_update, :ψ_min, prim.ψ_min)
    ψ_max = get(params_to_update, :ψ_max, prim.ψ_max)
    ψ_grid = get(params_to_update, :ψ_grid, prim.ψ_grid)
    ψ_pdf  = get(params_to_update, :ψ_pdf,  prim.ψ_pdf)
    ψ_cdf  = get(params_to_update, :ψ_cdf,  prim.ψ_cdf)

    aₕ   = get(params_to_update, :aₕ, prim.aₕ)
    bₕ   = get(params_to_update, :bₕ, prim.bₕ)
    n_h  = prim.n_h
    h_min = get(params_to_update, :h_min, prim.h_min)
    h_max = get(params_to_update, :h_max, prim.h_max)
    h_grid = get(params_to_update, :h_grid, prim.h_grid)
    h_pdf  = get(params_to_update, :h_pdf,  prim.h_pdf)
    h_cdf  = get(params_to_update, :h_cdf,  prim.h_cdf)

    # (Beta shape parameter lower bounds enforced externally via search config.)

    # --- Stage 2: Promote numeric type if needed ---
    T_old = eltype(prim.h_grid)
    T_new = promote_type(typeof.(values(params_to_update))..., T_old)
    if T_new != T_old
        # Promote scalars
        A₀ = T_new(A₀); A₁ = T_new(A₁); ψ₀ = T_new(ψ₀); ϕ = T_new(ϕ); ν = T_new(ν)
        μ_z = T_new(μ_z); σ_z = T_new(σ_z); χ = T_new(χ); γ₀ = T_new(γ₀); γ₁ = T_new(γ₁)
        κ₀ = T_new(κ₀); κ₁ = T_new(κ₁); βv = T_new(βv); δv = T_new(δv)
        b  = T_new(b);   ξ  = T_new(ξ)

        ψ_min = T_new(ψ_min); ψ_max = T_new(ψ_max)
        aₕ = T_new(aₕ); bₕ = T_new(bₕ)
        h_min = T_new(h_min); h_max = T_new(h_max)

        # Promote vectors
        ψ_grid = T_new.(ψ_grid); ψ_pdf = T_new.(ψ_pdf); ψ_cdf = T_new.(ψ_cdf)
        h_grid = T_new.(h_grid); h_pdf = T_new.(h_pdf); h_cdf = T_new.(h_cdf)
    end

    # --- Stage 3: Recompute h distribution only if relevant params changed ---
    recompute_h = any(k -> k in (:aₕ, :bₕ, :h_grid, :h_min, :h_max), keys(params_to_update))
    if recompute_h
        # Robustly (re)construct h distribution
        eps = T_new(1e-6)
        
        denom = h_max - h_min
        if !(isfinite(denom)) || denom <= 0
            throw(ArgumentError("Invalid h bounds: h_min=$h_min, h_max=$h_max"))
        end
        
        h_scaled = (h_grid .- h_min) ./ denom
        # Avoid evaluating Beta at exactly 0 or 1 (can be Inf when α<1 or β<1)
        # Only nudge true endpoints; preserve interior points
        if !isempty(h_scaled)
            if h_scaled[1] <= 0
                h_scaled[1] = eps
            end
            if h_scaled[end] >= 1
                h_scaled[end] = T_new(1) - eps
            end
        end

        if !(isfinite(aₕ) && isfinite(bₕ) && aₕ > 0 && bₕ > 0)
            throw(ArgumentError("Invalid Beta parameters: aₕ=$aₕ, bₕ=$bₕ"))
        end
        
        beta_dist = Distributions.Beta(aₕ, bₕ)
        h_pdf_raw = pdf.(beta_dist, h_scaled)
        
        # Check for NaN/Inf in first element and fix
        if !isfinite(h_pdf_raw[1])
            h_pdf_raw[1] = T_new(0)
        end
        
        denom_pdf = sum(h_pdf_raw)
        if !(isfinite(denom_pdf) && denom_pdf > 0)
            throw(ArgumentError("Beta pdf normalization failed: sum=$denom_pdf"))
        end
        
        h_pdf = h_pdf_raw ./ denom_pdf
        h_cdf = cumsum(h_pdf)
        
        # Fix first element of CDF if it's problematic
        if !isfinite(h_cdf[1])
            h_cdf[1] = T_new(1) - sum(h_cdf[2:end])
        end
        
        if h_cdf[end] > 0 && isfinite(h_cdf[end])
            h_cdf ./= h_cdf[end]
        else
            throw(ArgumentError("CDF normalization failed"))
        end
    end

    # --- Stage 4: Build validated Primitives and fresh Results ---
    new_prim = validated_Primitives(
        A₀=A₀, A₁=A₁, ψ₀=ψ₀, ϕ=ϕ, ν=ν, μ_z=μ_z, σ_z=σ_z, χ=χ, γ₀=γ₀, γ₁=γ₁, ρ=ρ,
        κ₀=κ₀, κ₁=κ₁, β=βv, δ=δv, b=b, ξ=ξ,
        n_ψ=n_ψ, ψ_min=ψ_min, ψ_max=ψ_max, ψ_grid=ψ_grid, ψ_pdf=ψ_pdf, ψ_cdf=ψ_cdf,
        aₕ=aₕ, bₕ=bₕ, n_h=n_h, h_min=h_min, h_max=h_max, h_grid=h_grid, h_pdf=h_pdf, h_cdf=h_cdf,
    )

    new_res = Results(new_prim)
    return new_prim, new_res
end

function _zero_moments(θ::T; keys::Union{Nothing, Vector{Symbol}}=nothing) where {T<:Real}
    default_keys = [
        :mean_logwage, :var_logwage, :mean_alpha, :var_alpha,
        :inperson_share, :hybrid_share, :remote_share,
        :agg_productivity, :diff_alpha_high_lowpsi,
        :market_tightness, :job_finding_rate
    ]
    use_keys = isnothing(keys) ? default_keys : keys
    out = Dict{Symbol, T}()
    for k in use_keys
        out[k] = k == :market_tightness ? θ : zero(T)
    end
    return out
end

function _find_quantile_index(cdf::Vector{T}, quantile::T, n::Int)::Int where {T<:Real}
    idx = findfirst(>=(ForwardDiff.value(quantile)), ForwardDiff.value.(cdf))
    return idx === nothing ? n : idx
end

function _calculate_policy_arrays(prim::Primitives)
    # CORRECTED: LogNormal taste distribution implementation
    @unpack n_h, n_ψ, h_grid, ψ_grid, μ_z, σ_z = prim
    
    # Create LogNormal distribution for taste shocks
    # z ~ LogNormal(μ_z, σ_z)
    z_dist = LogNormal(μ_z, σ_z)
    
    # Pre-compute Z*(α) grids for all (h,ψ) pairs
    # This is done once for efficiency
    Z_star_grids = Matrix{Vector{Float64}}(undef, n_h, n_ψ)
    α_grids = Matrix{Vector{Float64}}(undef, n_h, n_ψ)
    Z_0_array = Matrix{Float64}(undef, n_h, n_ψ)
    Z_1_array = Matrix{Float64}(undef, n_h, n_ψ)
    
    Threads.@threads for j in 1:n_ψ
        for i in 1:n_h
            h = h_grid[i]
            ψ = ψ_grid[j]
            
            # Pre-compute Z*(α) grid for this (h,ψ) pair
            α_grid, Z_grid, Z_0, Z_1 = precompute_Z_star_grid(h, ψ, prim)
            
            α_grids[i, j] = α_grid
            Z_star_grids[i, j] = Z_grid
            Z_0_array[i, j] = Z_0
            Z_1_array[i, j] = Z_1
        end
    end
    
    # Return probability density function p(α|h,ψ)
    # Uses Jacobian transformation: p(α) = f_z(Z*(α)) · |dZ*/dα|
    function p_alpha_func(α, h_idx, ψ_idx)
        α_grid = α_grids[h_idx, ψ_idx]
        Z_grid = Z_star_grids[h_idx, ψ_idx]
        Z_0 = Z_0_array[h_idx, ψ_idx]
        Z_1 = Z_1_array[h_idx, ψ_idx]
        
        # Handle corner solutions
        if α <= α_grid[1]
            # Full in-person: discrete mass at α=0
            # Return high density for visualization (actual mass handled separately)
            return cdf(z_dist, Z_0) * 1e6  # Spike at α=0
        elseif α >= α_grid[end]
            # Full remote: discrete mass at α=1
            return (1 - cdf(z_dist, Z_1)) * 1e6  # Spike at α=1
        end
        
        # Interior solution: use Jacobian transformation
        # Find Z*(α) by interpolation
        idx = searchsortedfirst(α_grid, α)
        if idx <= 1
            Z_star = Z_grid[1]
            dZ_dα = (Z_grid[2] - Z_grid[1]) / (α_grid[2] - α_grid[1])
        elseif idx > length(α_grid)
            Z_star = Z_grid[end]
            dZ_dα = (Z_grid[end] - Z_grid[end-1]) / (α_grid[end] - α_grid[end-1])
        else
            # Linear interpolation
            α_low, α_high = α_grid[idx-1], α_grid[idx]
            Z_low, Z_high = Z_grid[idx-1], Z_grid[idx]
            weight = (α - α_low) / (α_high - α_low)
            Z_star = Z_low + weight * (Z_high - Z_low)
            dZ_dα = (Z_high - Z_low) / (α_high - α_low)
        end
        
        # Jacobian: p(α) = f_z(Z*(α)) · |dZ*/dα|
        if Z_star <= 0 || !isfinite(Z_star)
            return 0.0
        end
        
        f_z = pdf(z_dist, Z_star)
        jacobian = abs(dZ_dα)
        
        return f_z * jacobian
    end
    
    return p_alpha_func
end

function calculate_average_policies(
                                    prim::Primitives{T}, 
                                    res::Results{T};
                                    αtol_inperson::T = T(0.1),
                                    αtol_remote::T = T(0.9)
                                ) where {T<:Real}
    
    @unpack n_h, n_ψ, β, δ, ξ = prim
    p_alpha_func = _calculate_policy_arrays(prim)
    
    avg_alpha = Matrix{T}(undef, n_h, n_ψ)
    avg_alpha_sq = Matrix{T}(undef, n_h, n_ψ)
    avg_wage = Matrix{T}(undef, n_h, n_ψ)
    prob_inperson = Matrix{T}(undef, n_h, n_ψ)
    prob_remote = Matrix{T}(undef, n_h, n_ψ)
    
    # --- Matrices for the partial expectations of log wages ---
    exp_logw_inperson = Matrix{T}(undef, n_h, n_ψ)
    exp_logw_remote = Matrix{T}(undef, n_h, n_ψ)
    
    # --- Add matrices for the RH subsample ---
    prob_RH = Matrix{T}(undef, n_h, n_ψ)
    exp_logw_RH = Matrix{T}(undef, n_h, n_ψ)
    
    base_wage_component = (1 - prim.β) .* res.U .+ prim.ξ .* res.S .* (1 - prim.β * (1 - prim.δ))

    Threads.@threads for j in 1:n_ψ
        for i in 1:n_h
            # --- E[α] and E[α²] ---
            avg_alpha[i, j], _ = quadgk(α -> α * p_alpha_func(α, i, j), 0.0, 1.0, rtol=1e-6)
            avg_alpha_sq[i, j], _ = quadgk(α -> α^2 * p_alpha_func(α, i, j), 0.0, 1.0, rtol=1e-6)
            
            # --- Probabilities ---
            prob_inperson[i, j], _ = quadgk(α -> p_alpha_func(α, i, j), 0.0, αtol_inperson, rtol=1e-6)
            prob_remote[i, j], _ = quadgk(α -> p_alpha_func(α, i, j), αtol_remote, 1.0, rtol=1e-6)
            prob_RH[i, j], _ = quadgk(α -> p_alpha_func(α, i, j), αtol_inperson, 1.0, rtol=1e-6)
            
            # --- CORRECTED: Define the wage function consistent with new amenity model ---
            # wage = base_wage - amenity_value (not base_wage + cost)
            h = prim.h_grid[i]  # Get the actual h value for this grid point
            ψ = prim.ψ_grid[j]  # Get the actual ψ value for this grid point
            wage_func(α) = base_wage_component[i, j] - amenity_function(α, h, ψ, prim)
            log_wage_func(α) = log(max(eps(T), wage_func(α)))

            # --- Partial expectations for log wages ---
            exp_logw_inperson[i, j], _ = quadgk(α -> log_wage_func(α) * p_alpha_func(α, i, j), 0.0, αtol_inperson, rtol=1e-6)
            exp_logw_remote[i, j], _ = quadgk(α -> log_wage_func(α) * p_alpha_func(α, i, j), αtol_remote, 1.0, rtol=1e-6)
            exp_logw_RH[i, j], _ = quadgk(α -> log_wage_func(α) * p_alpha_func(α, i, j), αtol_inperson, 1.0, rtol=1e-6)
            
            # --- CORRECTED: Calculate average wage as E[w(α)] using numerical integration ---
            avg_wage[i, j], _ = quadgk(α -> wage_func(α) * p_alpha_func(α, i, j), 0.0, 1.0, rtol=1e-6)
        end
    end
    
    # Return all computed matrices
    return avg_alpha, avg_alpha_sq, avg_wage, 
           prob_inperson, prob_remote, 
           exp_logw_inperson, exp_logw_remote,
           prob_RH, exp_logw_RH
end

"""
    simulate_model_data(prim, res, path_to_data)

Simulate model data using the equilibrium distribution from solved model.
Loads simulation scaffolding data and generates (h, ψ, α) matches with wages.

# Arguments
- `prim::Primitives`: Solved model primitives
- `res::Results`: Solved model results
- `path_to_data::String`: Path to simulation scaffolding data (.csv or .feather)

# Returns
- `DataFrame`: Simulated dataset with columns for h_values, ψ_values, alpha, wage, logwage, etc.
"""
function simulate_model_data(prim::Primitives, res::Results, path_or_df)
    """
    Flexible simulation data driver.

    Accepts either:
      * String path to a .feather or .csv file (loaded + cached)
      * DataFrame already in memory (used directly, not cached)

    Returns a new DataFrame with simulation draws appended (does not mutate input cache/DataFrame).
    """
    if isa(path_or_df, String)
        return _simulate_model_data_from_path(prim, res, path_or_df)
    elseif path_or_df isa DataFrame
        return _simulate_model_data_from_df(prim, res, path_or_df)
    else
        error("Unsupported simulation data source: $(typeof(path_or_df)). Provide a path String or DataFrame.")
    end
end

# Internal: load (or fetch) base scaffold from path then delegate
function _simulate_model_data_from_path(prim::Primitives, res::Results, p::String)
    base_df = if haskey(_SIM_SCAFFOLD_CACHE, p)
        _SIM_SCAFFOLD_CACHE[p]
    else
        if endswith(p, ".feather")
            _SIM_SCAFFOLD_CACHE[p] = DataFrame(Arrow.Table(p))
        elseif endswith(p, ".csv")
            _SIM_SCAFFOLD_CACHE[p] = CSV.read(p, DataFrame)
        else
            error("Unsupported file format: $(basename(p)) (expected .feather or .csv)")
        end
        _SIM_SCAFFOLD_CACHE[p]
    end
    return _simulate_model_data_from_df(prim, res, base_df)
end

# Core body refactored out (was previously inline) operating on a DataFrame
function _simulate_model_data_from_df(prim::Primitives, res::Results, base_df::DataFrame)
    
    sim_scaffold = copy(base_df)  # avoid mutating caller/cache
    n_sim = nrow(sim_scaffold)

    # --- Distribution samplers ---
    n_h_dist = vec(sum(res.n, dims=2))
    n_h_cdf = cumsum(n_h_dist) ./ sum(n_h_dist)
    n_psi_given_h_dist = res.n ./ sum(res.n, dims=2)
    n_psi_given_h_cdf = cumsum(n_psi_given_h_dist, dims=2)

    # --- Draw (h, ψ) types ---
    u_h_draws = sim_scaffold.u_h
    u_psi_draws = sim_scaffold.u_psi
    h_idx_draws = searchsortedfirst.(Ref(n_h_cdf), u_h_draws)
    sim_scaffold.h_values = prim.h_grid[h_idx_draws]
    sim_scaffold.h_idx = h_idx_draws

    ψ_idx_draws = zeros(Int, n_sim)
    @inbounds for i in 1:n_sim
        h_idx = h_idx_draws[i]
        conditional_cdf = @view n_psi_given_h_cdf[h_idx, :]
        ψ_idx_draws[i] = searchsortedfirst(conditional_cdf, u_psi_draws[i])
    end
    sim_scaffold.ψ_values = prim.ψ_grid[ψ_idx_draws]
    sim_scaffold.ψ_idx = ψ_idx_draws

    # --- Alpha draws ---
    p_alpha_func = _calculate_policy_arrays(prim)
    base_wage_component = (1 - prim.β) .* res.U .+ prim.ξ .* res.S .* (1 - prim.β * (1 - prim.δ))
    alpha_draws = zeros(n_sim)
    grouped_sims = groupby(sim_scaffold, [:h_idx, :ψ_idx])
    alpha_fine_grid = 0.0:0.05:1.0

    for group in grouped_sims
        h_idx = group.h_idx[1]; ψ_idx = group.ψ_idx[1]
        u_alpha_group = group.u_alpha
        pdf_values = [p_alpha_func(α, h_idx, ψ_idx) for α in alpha_fine_grid]
        @inbounds for k in eachindex(pdf_values)
            v = pdf_values[k]
            if !isfinite(v) || v < 0
                pdf_values[k] = 0.0
            end
        end
        if sum(pdf_values) < 1e-12
            continue
        end
        cdf_values = cumsum(pdf_values)
        total_mass = cdf_values[end]
        if !(isfinite(total_mass)) || total_mass <= 0
            continue
        end
        cdf_values ./= total_mass
        keep_indices = [true; cdf_values[2:end] .!= cdf_values[1:end-1]]
        knots = cdf_values[keep_indices]
        vals = alpha_fine_grid[keep_indices]
        if any(!isfinite, knots) || any(!isfinite, vals)
            continue
        end
        
        # NEW: Check if we have enough points for interpolation
        if length(knots) < 2
            # Handle degenerate case: assign a single alpha value to all draws in this group
            if length(vals) == 1
                # Use the single available alpha value
                group_indices = parentindices(group)[1]
                alpha_draws[group_indices] .= vals[1]
            else
                # Fallback: use midpoint of alpha range
                group_indices = parentindices(group)[1]
                alpha_draws[group_indices] .= 0.5
            end
            continue
        end
        
        # Ensure knots are strictly monotonic for interpolation
        if !issorted(knots) || any(knots[2:end] .- knots[1:end-1] .<= eps())
            # Fix non-monotonic or duplicate knots
            unique_pairs = [(k, v) for (k, v) in zip(knots, vals)]
            sort!(unique_pairs, by=first)
            
            # Remove duplicates
            filtered_pairs = [unique_pairs[1]]
            for i in 2:length(unique_pairs)
                if unique_pairs[i][1] > filtered_pairs[end][1] + eps()
                    push!(filtered_pairs, unique_pairs[i])
                end
            end
            
            if length(filtered_pairs) < 2
                # Still degenerate after filtering
                group_indices = parentindices(group)[1]
                alpha_draws[group_indices] .= length(filtered_pairs) > 0 ? filtered_pairs[1][2] : 0.5
                continue
            end
            
            knots = [p[1] for p in filtered_pairs]
            vals = [p[2] for p in filtered_pairs]
        end
        
        alpha_sampler = linear_interpolation(knots, vals, extrapolation_bc=Interpolations.Flat())
        group_indices = parentindices(group)[1]
        alpha_draws[group_indices] = alpha_sampler.(u_alpha_group)
    end

    sim_scaffold.alpha = alpha_draws

    # Create wfh_binary variable to match empirical specification
    sim_scaffold.wfh_binary = sim_scaffold.alpha .>= 0.2
    
    # Ensure categorical variables for fixed effects (if they exist and aren't already categorical)
    for col in [:sex, :race, :education_harmonized, :statefip, :ind, :occsoc_minor, :year]
        if col in propertynames(sim_scaffold) && !(sim_scaffold[!, col] isa CategoricalArray)
            sim_scaffold[!, col] = categorical(sim_scaffold[!, col])
        end
    end

    base_wage = zeros(n_sim)
    @inbounds for i ∈ 1:n_sim
        base_wage[i] = base_wage_component[sim_scaffold.h_idx[i], sim_scaffold.ψ_idx[i]]
    end
    sim_scaffold.wage = base_wage .- amenity_function.(sim_scaffold.alpha, sim_scaffold.h_values, sim_scaffold.ψ_values, Ref(prim))
    sim_scaffold.logwage = log.(max.(sim_scaffold.wage, eps(eltype(sim_scaffold.wage))))
    sim_scaffold.amenity_value = amenity_function.(sim_scaffold.alpha, sim_scaffold.h_values, sim_scaffold.ψ_values, Ref(prim))
    return sim_scaffold
end

"""
    apply_wage_selection_adjustment(w_structural, α, h, year; adjustment_type=:simple)

Apply selection premium adjustment to structural wages to capture empirical wage-remote patterns.

# Arguments
- `w_structural`: Structural wage from equilibrium model
- `α`: Remote work intensity (0 to 1)
- `h`: Human capital/skill level
- `year`: Year for year-specific calibration

# Keyword Arguments
- `adjustment_type`: Type of adjustment
  - `:none` - No adjustment (structural only)
  - `:simple` - Linear adjustment: δ_α * α
  - `:quadratic` - Full profile: β₁*α + β₂*α²
  - `:skill_dependent` - Skill interaction: β_h*h + β_α*α + β_hα*h*α
  - `:full` - Complete: linear + quadratic + skill interactions

# Calibration Notes
The parameters are calibrated to match empirical wage-remote regression moments:
- wage_alpha (β₁): Linear coefficient from regressing log(wage) on α
- wage_alpha_curvature (β₂): Quadratic coefficient from regressing log(wage) on α²

# Returns
- Adjusted wage that includes both structural component and selection premium
"""
function apply_wage_selection_adjustment(w_structural::Real, α::Real, h::Real, year::Int;
                                         adjustment_type::Symbol=:simple)
    if adjustment_type == :none
        return w_structural
        
    elseif adjustment_type == :simple
        # Simple linear premium: β₁ * α
        # Calibrated to match wage_alpha moment
        β₁ = (year == 2019) ? 0.15 : 0.50
        return w_structural + β₁ * α
        
    elseif adjustment_type == :quadratic
        # Full wage-remote profile: β₁*α + β₂*α²
        # Calibrated to match both wage_alpha and wage_alpha_curvature
        # Target moments from data:
        #   2019: wage_alpha = 0.135, wage_alpha_curvature = -0.18
        #   2024: wage_alpha = 0.461, wage_alpha_curvature = -0.25
        
        if year == 2019
            β₁ = 0.15    # Linear term (matches wage_alpha)
            β₂ = -0.18   # Quadratic term (matches wage_alpha_curvature)
        else  # 2024
            β₁ = 0.51    # Linear term (matches wage_alpha)
            β₂ = -0.25   # Quadratic term (matches wage_alpha_curvature)
        end
        
        return w_structural + β₁ * α + β₂ * α^2
        
    elseif adjustment_type == :skill_dependent
        # Skill-dependent premium: β_h*h + β_α*α + β_hα*h*α
        # Captures skill-remote complementarity
        # β_hα > 0 implies high-skill workers benefit more from remote
        
        if year == 2019
            β_h = 0.0     # Direct skill premium (absorbed in structural)
            β_α = 0.15    # Remote premium
            β_hα = 0.20   # Skill-remote interaction (calibrated)
        else  # 2024
            β_h = 0.0     # Direct skill premium (absorbed in structural)
            β_α = 0.51    # Remote premium (much larger post-pandemic!)
            β_hα = 0.35   # Skill-remote interaction (stronger post-pandemic)
        end
        
        return w_structural + β_h * h + β_α * α + β_hα * h * α
        
    elseif adjustment_type == :full
        # Complete specification: linear + quadratic + skill interactions
        # Most flexible, matches all wage profile moments
        
        if year == 2019
            β₁ = 0.15     # Linear remote effect
            β₂ = -0.18    # Quadratic (concavity)
            β_h = 0.0     # Direct skill effect
            β_hα = 0.15   # Skill-remote interaction
            β_hα² = -0.05 # Skill-remote-quadratic interaction
        else  # 2024
            β₁ = 0.51     # Linear remote effect (3.4× larger!)
            β₂ = -0.25    # Quadratic (more concave)
            β_h = 0.0     # Direct skill effect
            β_hα = 0.30   # Skill-remote interaction (2× larger)
            β_hα² = -0.08 # Skill-remote-quadratic interaction
        end
        
        return w_structural + β₁*α + β₂*α^2 + β_h*h + β_hα*h*α + β_hα²*h*α^2
        
    else
        error("Unknown adjustment_type: $adjustment_type. Use :none, :simple, :quadratic, :skill_dependent, or :full")
    end
end

# Vectorized version for efficiency
function apply_wage_selection_adjustment(w_structural::AbstractVector, α::AbstractVector, 
                                         h::AbstractVector, year::Int;
                                         adjustment_type::Symbol=:simple)
    if adjustment_type == :none
        return w_structural
        
    elseif adjustment_type == :simple
        β₁ = (year == 2019) ? 0.15 : 0.50
        return w_structural .+ β₁ .* α
        
    elseif adjustment_type == :quadratic
        if year == 2019
            β₁ = 0.15
            β₂ = -0.18
        else
            β₁ = 0.51
            β₂ = -0.25
        end
        return w_structural .+ β₁ .* α .+ β₂ .* (α.^2)
        
    elseif adjustment_type == :skill_dependent
        if year == 2019
            β_h = 0.0
            β_α = 0.15
            β_hα = 0.20
        else
            β_h = 0.0
            β_α = 0.51
            β_hα = 0.35
        end
        return w_structural .+ β_h .* h .+ β_α .* α .+ β_hα .* h .* α
        
    elseif adjustment_type == :full
        if year == 2019
            β₁ = 0.15
            β₂ = -0.18
            β_h = 0.0
            β_hα = 0.15
            β_hα² = -0.05
        else
            β₁ = 0.51
            β₂ = -0.25
            β_h = 0.0
            β_hα = 0.30
            β_hα² = -0.08
        end
        return w_structural .+ β₁.*α .+ β₂.*(α.^2) .+ β_h.*h .+ β_hα.*h.*α .+ β_hα².*h.*(α.^2)
        
    else
        error("Unknown adjustment_type: $adjustment_type. Use :none, :simple, :quadratic, :skill_dependent, or :full")
    end
end

"""
    compute_model_moments_from_simulation(prim, res, simulated_data; kwargs...)

Compute model moments from pre-simulated data. This is the optimized version
that works with DataFrame input containing simulation results.
"""
function compute_model_moments_from_simulation(
            prim::Primitives,
            res::Results,
            simulated_data::DataFrame;
            q_low_cut::Float64=0.25,   # LOW ψ = ψ <= 25th percentile (aligned with Stata do-file)
            q_high_cut::Float64=0.75,  # HIGH ψ = ψ >= 75th percentile (aligned with Stata do-file)
            #? We assume that less thatn 20% of time working remote is full in person (less than one day of 5) and similar fro full remote.
            αtol::Float64=0.2,
            include_moments::Union{Nothing, Vector{Symbol}}=nothing,
            apply_wage_adjustment::Bool=false,
            wage_adjustment_type::Symbol=:simple
        )

    df = copy(simulated_data)  # Make a copy to avoid mutating the input
    
    # Apply wage selection adjustment if requested
    if apply_wage_adjustment
        # Store structural wage for analysis
        df.wage_structural = copy(df.wage)
        
        # Get year from data (assuming it exists in the dataframe)
        year = haskey(df, :year) ? Int(first(df.year)) : 2019  # Default to 2019 if no year column
        
        # Apply adjustment based on selected type
        df.wage = apply_wage_selection_adjustment(
            df.wage_structural, 
            df.alpha, 
            df.h_values, 
            year; 
            adjustment_type=wage_adjustment_type
        )
        
        # Recompute log wage with adjusted wages
        df.logwage = log.(max.(df.wage, eps(eltype(df.wage))))
        
        # Store adjustment type for reference
        df.adjustment_type = fill(string(wage_adjustment_type), nrow(df))
    end

    # Determine which moments to compute
    default_keys = [
        :mean_logwage, :var_logwage, :p90_p10_logwage,
        :mean_alpha, :var_alpha,
        :mean_psi, :var_psi,
        :inperson_share, :hybrid_share, :remote_share,
        :agg_productivity,
        :diff_alpha_high_lowpsi,
        :market_tightness, :job_finding_rate,
        :diff_logwage_inperson_remote,
        :wage_premium_high_psi,
        :wage_slope_psi,
        # Added to ensure availability for estimation & alignment with data_moments YAML
        :wage_alpha, :wage_alpha_curvature,
        :alpha_psi_slope, :alpha_psi_curvature
    ]
    
    include_keys = include_moments === nothing ? default_keys : include_moments
    
    # --- 1. Pre-computation and Column Creation (Vectorized) ---
    
    # Unconditional moments that are easy to calculate upfront
    mean_logwage_uncond = mean(df.logwage)
    var_logwage_uncond = var(df.logwage)
    mean_alpha_uncond = mean(df.alpha)
    var_alpha_uncond = var(df.alpha)
    mean_psi_uncond = mean(df.ψ_values)
    var_psi_uncond = var(df.ψ_values)
    p90_p10_logwage = quantile(df.logwage, 0.9) - quantile(df.logwage, 0.1)

    # Create all necessary grouping and classification columns at once
    df.is_inperson = df.alpha .<= αtol
    df.is_remote   = df.alpha .>= (1.0 - αtol)
    df.is_hybrid   = .!df.is_inperson .& .!df.is_remote
    
    psi_q_high = quantile(df.ψ_values, q_high_cut)
    psi_q_low  = quantile(df.ψ_values, q_low_cut)
    df.is_high_psi = df.ψ_values .>= psi_q_high
    df.is_low_psi  = df.ψ_values .<= psi_q_low
    
    # --- 2. High-Performance Grouped Calculations ---
    
    # Calculate shares
    shares = combine(df, 
        :wfh_binary => (x -> mean(1 .- x)) => :inperson_share,  # Matches empirical: 1 - wfh_binary
        :is_hybrid   => mean => :hybrid_share,
        :is_remote   => mean => :remote_share
    )

    # Calculate conditional alpha means
    alpha_by_psi = combine(groupby(df, :is_high_psi), 
        :alpha => mean => :mean_alpha
    )
    # Ensure we have both groups, even if one is empty
    if nrow(alpha_by_psi) < 2
        mean_alpha_highpsi = mean_alpha_lowpsi = mean_alpha_uncond
    else
        mean_alpha_highpsi = alpha_by_psi[alpha_by_psi.is_high_psi .== true, :mean_alpha][1]
        mean_alpha_lowpsi  = alpha_by_psi[alpha_by_psi.is_high_psi .== false, :mean_alpha][1]
    end
    diff_alpha_high_lowpsi = mean_alpha_highpsi - mean_alpha_lowpsi


    n_total = nrow(df)
    n_remote = sum(df.is_remote)
    n_hybrid = sum(df.is_hybrid)
    n_inperson = sum(df.is_inperson)
    n_rh = n_remote + n_hybrid
    n_highψ = sum(df.is_high_psi)
    n_lowψ  = sum(.!df.is_high_psi)

    # Create wfh_binary variable to match empirical specification exactly
    df.wfh_binary = df.alpha .> 0.2
    
    # Create psi_sq variable for alpha regression
    df.psi_sq = df.ψ_values .^ 2
    
    # EXACT regression specification to match data_moments_lean.jl
    # @formula(log_wage_real ~ wfh_binary + alpha + alpha^2 + age + age^2 + experience + experience^2 + sex + race + education_harmonized + fe(year) + fe(statefip) + fe(ind) + fe(occsoc_minor))
    full_empirical_formula = @formula(logwage ~ wfh_binary + alpha + alpha^2 + age + age^2 + experience + experience^2 + sex + race + education_harmonized + fe(year) + fe(statefip) + fe(ind) + fe(occsoc_minor))
    
    # --- 3. Preference Parameter (c₀) ---
    # Moment for c₀: Compensating Wage Differential
    # We use FixedEffectModels.jl for performance, mirroring Stata's reghdfe.
    # The controls (X) are assumed to be in the DataFrame from the scaffolding.
    # We absorb industry and occupation as high-dimensional fixed effects.

    formula_c₀ = @formula(logwage ~ is_hybrid + is_inperson + experience + experience^2 + age + age^2 + sex + race + education_harmonized + fe(year) + fe(statefip) + fe(ind) + fe(occsoc_minor))
    reg_c₀ = reg(df, formula_c₀)
    diff_logwage_inperson_remote = coef(reg_c₀)[2]
    
    # Run the exact empirical regression for wage_alpha and wage_alpha_curvature 
    reg_χ = reg(df, full_empirical_formula)
    # Get coefficient names to find alpha and alpha^2 terms (matches plotting file logic)
    coef_names = coefnames(reg_χ)
    alpha_idx = findfirst(x -> x == "alpha", coef_names)
    alpha2_idx = findfirst(x -> x == "alpha ^ 2", coef_names)  # FixedEffectModels uses " ^ " format
    
    wage_alpha = alpha_idx !== nothing ? coef(reg_χ)[alpha_idx] : 0.0
    wage_alpha_curvature = alpha2_idx !== nothing ? coef(reg_χ)[alpha2_idx] : 0.0

    # --- 4. Technology Parameters (ψ₀, ν, ϕ) ---
    # First, create the necessary subsamples and grouping variables
    ψ_q_high = quantile(df.ψ_values, q_high_cut)
    ψ_q_low  = quantile(df.ψ_values, q_low_cut)
    df.high_ψ = df.ψ_values .>= ψ_q_high

    mincer_formula_ν = @formula(logwage ~ ψ_values + age + age^2 + experience + experience^2 + sex + race + education_harmonized + fe(year) + fe(statefip) + fe(ind) + fe(occsoc_minor))
    reg_ν = reg(df, mincer_formula_ν)
    wage_slope_psi = coef(reg_ν)[1]
    
    # Alpha regression for alpha_psi_slope and alpha_psi_curvature (matching data_moments_lean.jl)
    alpha_formula = @formula(alpha ~ ψ_values + ψ_values^2 + age + age^2 + experience + experience^2 + sex + race + education_harmonized + fe(statefip) + fe(year))
    reg_alpha_psi = reg(df, alpha_formula)
    
    # Get coefficient names to find psi and psi^2 terms
    alpha_coef_names = coefnames(reg_alpha_psi)
    alpha_psi_idx = findfirst(x -> x == "ψ_values", alpha_coef_names)
    alpha_psi2_idx = findfirst(x -> x == "ψ_values ^ 2", alpha_coef_names)  # FixedEffectModels uses " ^ " format
    
    alpha_psi_slope = alpha_psi_idx !== nothing ? coef(reg_alpha_psi)[alpha_psi_idx] : 0.0
    alpha_psi_curvature = alpha_psi2_idx !== nothing ? coef(reg_alpha_psi)[alpha_psi2_idx] : 0.0
    
    # Moment for ϕ: Difference in Average Remote Share
    mean_alpha_high_ψ = mean(df.alpha[df.high_ψ])
    mean_alpha_low_ψ  = mean(df.alpha[.! df.high_ψ])
    diff_alpha_high_lowpsi = (mean_alpha_high_ψ - mean_alpha_low_ψ)

    

    # Use the polynomial specification for wage-psi relationship (matching data_moments_lean.jl)
    formula_ψ₀ = @formula(logwage ~ ψ_values + ψ_values^2 + age + age^2 + experience + experience^2 + sex + race + education_harmonized + fe(year) + fe(statefip) + fe(ind) + fe(occsoc_minor))
    reg_ψ₀ = reg(df, formula_ψ₀)
    
    # Extract coefficients for wage_psi_slope and wage_psi_curvature
    wage_coef_names = coefnames(reg_ψ₀)
    wage_psi_idx = findfirst(x -> x == "ψ_values", wage_coef_names)
    wage_psi2_idx = findfirst(x -> x == "ψ_values ^ 2", wage_coef_names)
    
    wage_psi_slope = wage_psi_idx !== nothing ? coef(reg_ψ₀)[wage_psi_idx] : 0.0
    wage_psi_curvature = wage_psi2_idx !== nothing ? coef(reg_ψ₀)[wage_psi2_idx] : 0.0
    wage_premium_high_psi = wage_psi_slope  # Keep for backwards compatibility if needed

    # --- 4. Aggregate & Search Moments ---
    agg_productivity = hasproperty(df, :production) ? mean(df.production) : 0.0
    market_tightness = res.θ
    job_finding_rate = res.p
    job_filling_rate = res.q

    # --- 5. Assemble the Final Dictionary ---
    full = Dict{Symbol, Float64}(
        :mean_logwage => mean_logwage_uncond,
        :var_logwage => var_logwage_uncond,
        :mean_psi => mean_psi_uncond,
        :var_psi => var_psi_uncond,
        :p90_p10_logwage => p90_p10_logwage,
        :mean_alpha => mean_alpha_uncond,
        :var_alpha => var_alpha_uncond,
        :inperson_share => shares.inperson_share[1],
        :hybrid_share => shares.hybrid_share[1],
        :remote_share => shares.remote_share[1],
        :diff_logwage_inperson_remote => diff_logwage_inperson_remote,
        :wage_premium_high_psi => wage_premium_high_psi,
        :wage_slope_psi => wage_slope_psi,
        :wage_psi_slope => wage_psi_slope,
        :wage_psi_curvature => wage_psi_curvature,
        :diff_alpha_high_lowpsi => diff_alpha_high_lowpsi,
        :agg_productivity => agg_productivity,
        :market_tightness => market_tightness,
        :job_finding_rate => job_finding_rate,
        :job_filling_rate => job_filling_rate,
        :wage_alpha => wage_alpha,
        :wage_alpha_curvature => wage_alpha_curvature,
        :alpha_psi_slope => alpha_psi_slope,
        :alpha_psi_curvature => alpha_psi_curvature,
    )
    
    # Filter to only requested moments
    result = Dict{Symbol, Float64}()
    for k in include_keys
        if haskey(full, k)
            result[k] = full[k]
        else
            @warn "Requested moment $k not available, skipping"
        end
    end
    
    return result
end
# -- Multiple dispatch wrapper so callers can just use `compute_model_moments` --
"""
    compute_model_moments(prim, res, simulated_data::DataFrame; include=nothing, kwargs...)

Dispatch wrapper that forwards to `compute_model_moments_from_simulation` so the caller
can use a unified interface whether moments are analytic or simulation-based.
Pass `include` (Vector{Symbol}) to select a subset of moments.
"""
function compute_model_moments(
    prim::Primitives,
    res::Results,
    simulated_data::DataFrame; include=nothing, kwargs...
)
    include_moments = include === nothing ? nothing : Vector{Symbol}(include)
    return compute_model_moments_from_simulation(prim, res, simulated_data; include_moments=include_moments, kwargs...)
end

function compute_distance(model_moments::Vector{T}, data_moments::Vector{T}, weighting_matrix::Union{AbstractMatrix, Nothing}=nothing) where {T<:Real}
    
    @assert size(model_moments) == size(data_moments) "Model and data moments size mismatch"
    g = model_moments .- data_moments

    # If no weighting matrix provided, use identity
    if weighting_matrix === nothing
        return dot(g, g)  # Equivalent to g' * I * g
    end
    
    @assert size(weighting_matrix, 1) == size(weighting_matrix, 2) "W must be square"
    @assert size(weighting_matrix, 1) == length(present) "W size $(size(weighting_matrix)) ≠ length(order) $(length(present))"
    
    return g' * weighting_matrix * g
end

function objective_function(params, p)
    params_to_update = Dict(p.param_names .=> params)
    
    # Optional warm-start S if available
    initial_S = haskey(p, :last_res) ? p.last_res[].S : nothing
    
    # Solve with updated params (deepcopy res_base to avoid mutation across calls)
    prim_new, res_new = update_primitives_results(
                                                    p.prim_base, 
                                                    deepcopy(p.res_base),
                                                    params_to_update
                                                    );
    
    # --- REVISED: Use the non-adaptive solver and check status ---
    status = solve_model(
        prim_new, res_new;
        initial_S = initial_S,
        tol      = get(p, :tol, 1e-8),
        max_iter = get(p, :max_iter, 100_000),
        verbose  = false,
        λ_S_init = get(p, :λ_S_init, 0.05),
        λ_u_init = get(p, :λ_u_init, 0.05)
    )

    # --- NEW: Penalize non-convergence ---
    if status != :converged
        return 1e10 # Return a massive penalty
    end

    # Update warm-start cache
    if haskey(p, :last_res)
        p.last_res[] = res_new
    end
    
    # --- REVISED: Support both simulation-based and analytical moment computation ---
    if haskey(p, :simulation_data_path)
        # Use simulation-based moment computation
        model_moments = compute_model_moments(
            prim_new, res_new, p.simulation_data_path;
            include_moments=collect(keys(p.target_moments))
        )
    else
        # Use analytical moment computation (original method)
        model_moments = compute_model_moments(
            prim_new, res_new; 
            include=collect(keys(p.target_moments))
        )
    end

    return compute_distance(
        model_moments,
        p.target_moments,
        get(p, :weighting_matrix, nothing),
        get(p, :matrix_moment_order, nothing)
    )
end


"""
    setup_estimation_problem(prim_base, res_base, target_moments, params_to_estimate;
                                    initial_param_guess,
                                    use_warm_start::Bool=true,
                                    ad_backend=AutoForwardDiff(),
                                    lower_bound=nothing,
                                    upper_bound=nothing,
                                    tol::Real=1e-7,
                                    max_iter::Integer=25_000,
                                    λ_S_init::Real=0.01,
                                    λ_u_init::Real=0.01,
                                    weighting_matrix=nothing,
                                    matrix_moment_order=nothing,
                                    simulation_data_path=nothing,
                                    burnin_kwargs=NamedTuple())

Build an OptimizationProblem for estimation. Choose warm vs cold start via `use_warm_start`.

- If `use_warm_start == true`, perform a burn-in solve at `initial_param_guess` to seed `last_res`.
- Otherwise, use `res_base` as the initial state (cold start).
- If `simulation_data_path` is provided, uses simulation-based moment computation.
"""
function setup_estimation_problem(
    prim_base, res_base, target_moments, params_to_estimate;
    initial_param_guess,
    use_warm_start::Bool=true,
    ad_backend=AutoForwardDiff(),
    lower_bound=nothing,
    upper_bound=nothing,
    tol::Real=1e-7,
    max_iter::Integer=25_000,
    λ_S_init::Real=0.01,
    λ_u_init::Real=0.01,
    weighting_matrix=nothing,
    matrix_moment_order=nothing,
    simulation_data_path=nothing,
    burnin_kwargs=NamedTuple()
)
    # --- Stage 1: optional burn-in to create a warm starting Results ---
    res_for_cache = res_base
    if use_warm_start
        try
            @info "setup_estimation_problem: warm start burn-in..."
            params_dict = Dict(params_to_estimate .=> initial_param_guess)
            prim_burn, res_burn = update_primitives_results(prim_base, deepcopy(res_base), params_dict)

            # Merge user burn-in kwargs with defaults
            burn_defaults = (verbose=false, tol=tol, max_iter=max_iter, λ_S_init=λ_S_init, λ_u_init=λ_u_init)
            burn_opts = merge(burn_defaults, burnin_kwargs)
            solve_model(prim_burn, res_burn;
                        verbose=burn_opts.verbose, tol=burn_opts.tol, max_iter=burn_opts.max_iter,
                        λ_S_init=burn_opts.λ_S_INIT, λ_u_init=burn_opts.λ_u_init)
            res_for_cache = res_burn
        catch e
            @warn "Burn-in failed, falling back to cold start: $e"
            res_for_cache = res_base
        end
    else
        @info "setup_estimation_problem: cold start (no burn-in)"
    end

    # --- Stage 2: build problem context ---
    last_res_ref = Ref(res_for_cache)

    p = (
        prim_base = prim_base,
        res_base = res_base,
        target_moments = target_moments,
        param_names = params_to_estimate,
        last_res = last_res_ref,         # enables warm starts in objective_function
        weighting_matrix = weighting_matrix,
        matrix_moment_order = matrix_moment_order,
        # --- REVISED: Pass robust solver controls ---
        tol = 1e-8,
        max_iter = 100_000,
        λ_S_init = 0.05,
        λ_u_init = 0.05,
        # --- NEW: Optional simulation data path ---
        simulation_data_path = simulation_data_path
    )

    # Create OptimizationProblem (SciML) with chosen AD
    opt_func = OptimizationFunction(objective_function, ad_backend)
    prob = OptimizationProblem(
        opt_func,
        collect(initial_param_guess),
        p;
        lb = lower_bound,
        ub = upper_bound
    )

    @info "setup_estimation_problem: created (warm=$(use_warm_start)) with $(length(params_to_estimate)) parameter(s)"
    return prob
end
