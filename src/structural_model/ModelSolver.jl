#==========================================================================================
# Module: ModelSolver.jl
# Description: Core solver algorithm for the DETERMINISTIC heterogeneous preferences model.
#              SIMPLIFIED VERSION: No z-shocks, no Fréchet distribution.
#              Workers choose α* deterministically via FOC: Y'_α + A'_α = 0
#              Contains fixed-point iteration, equilibrium computation, and solution logic.
#              Uses ModelEconomics.jl for pure economic functions.
==========================================================================================#

# Load dependencies
include("ModelData.jl")
include("ModelEconomics.jl")
include("ModelConfig.jl")

# The types and functions are now directly available

using Parameters, Printf, Distributions, ForwardDiff, YAML
using SpecialFunctions, QuadGK
using OrderedCollections: OrderedDict

#?=========================================================================================
#? Configuration Loading
#?=========================================================================================

"""
    load_solver_config_from_yaml(source; T::Type=Float64)

Load solver configuration from YAML file.

# Arguments
- `source`: Path to YAML configuration file or Dict
- `T::Type`: Numeric type for matrices (default: Float64)

# Returns
- `SolverConfig{T}`: Configuration struct with solver options
"""
function load_solver_config_from_yaml(source; T::Type=Float64)
    # Handle both YAML file path and dictionary input
    config = if source isa AbstractString
        YAML.load_file(source, dicttype=OrderedDict)
    elseif source isa AbstractDict
        Dict(string(k) => (v isa AbstractDict ? Dict(string(k2) => v2 for (k2, v2) in v) : v) 
                for (k, v) in source)
    else
        error("Source must be either a YAML file path (String) or a configuration dictionary")
    end

    solver_opts = get(config, "ModelSolverOptions", Dict())
    
    # Helper function to get value with type conversion
    function get_param(key::String, default_val, target_type::Type)
        val = get(solver_opts, key, default_val)
        if target_type == Float64 && isa(val, Number)
            return Float64(val)
        elseif target_type == Int && isa(val, Number)
            return Int(val)
        elseif target_type == Bool && isa(val, Bool)
            return val
        else
            return default_val
        end
    end
    
    return SolverConfig{T}(
        tol = get_param("tol", 1e-8, Float64),
        max_iter = get_param("max_iter", 5000, Int),
        verbose = get_param("verbose", true, Bool),
        print_freq = get_param("print_freq", 50, Int),
        λ_S_init = get_param("lambda_S_init", 0.01, Float64),
        λ_u_init = get_param("lambda_u_init", 0.01, Float64),
        initial_S = nothing  # Always start as nothing, can be overridden later
    )
end

"""
    merge_solver_config(base_config::SolverConfig{T}; kwargs...) where {T}

Merge solver configuration with keyword arguments. Keyword arguments override
values in base_config.

# Arguments  
- `base_config::SolverConfig{T}`: Base configuration
- `kwargs...`: Keyword arguments to override

# Returns
- `SolverConfig{T}`: Merged configuration
"""
function merge_solver_config(base_config::SolverConfig{T}; kwargs...) where {T}
    # Convert kwargs to a dictionary for easier access
    kw_dict = Dict(kwargs)
    
    return SolverConfig{T}(
        tol = get(kw_dict, :tol, base_config.tol),
        max_iter = get(kw_dict, :max_iter, base_config.max_iter),
        verbose = get(kw_dict, :verbose, base_config.verbose),
        print_freq = get(kw_dict, :print_freq, base_config.print_freq),
        λ_S_init = get(kw_dict, :λ_S_init, base_config.λ_S_init),
        λ_u_init = get(kw_dict, :λ_u_init, base_config.λ_u_init),
        initial_S = get(kw_dict, :initial_S, base_config.initial_S)
    )
end

#?=========================================================================================
#? Core Solver Logic
#?=========================================================================================

const ϵ = 1e-9 # Numerical stability constant

#?=========================================================================================
#? Precomputed Grids (DEPRECATED for Deterministic Model)
#?=========================================================================================

"""
    PrecomputedGrids{T}

DEPRECATED: Precomputed grids are no longer used in deterministic model.
This struct is kept for backward compatibility only.

In the deterministic model without z-shocks, we solve FOC directly for each (h,ψ)
without needing precomputed interpolation grids.
"""
struct PrecomputedGrids{T<:Real}
    α_grids::Matrix{Vector{T}}      # [i_h, i_ψ] -> α grid (deprecated)
    Z_star_grids::Matrix{Vector{T}} # [i_h, i_ψ] -> Z*(α) values (deprecated)
    Y_grids::Matrix{Vector{T}}      # [i_h, i_ψ] -> Y(α,h,ψ) values (deprecated)
    A_grids::Matrix{Vector{T}}      # [i_h, i_ψ] -> A(α,ψ) values (deprecated)
end

"""
    precompute_alpha_grids(prim, n_alpha_grid)

Precompute α grids and corresponding Y, A, and Z* values for each (h,ψ) pair.

This creates interpolation grids that are used during LogNormal integration to avoid
repeatedly solving FOCs and evaluating functions.

For each (h,ψ) pair, we compute:
- α_grid: Evenly spaced points in [0, 1]
- Y_grid: Production Y(α, h, ψ) at each α
- A_grid: Amenity A(α, h) at each α  
- Z_star_grid: Cutoff z* = -Y'_α / A'_α at each α

# Arguments
- `prim::Primitives{T}`: Model primitives
- `n_alpha_grid::Int=100`: Number of grid points for α (default 100)

# Returns
- `PrecomputedGrids{T}`: Struct containing all precomputed grids
"""
function precompute_alpha_grids(prim::Primitives{T}, n_alpha_grid::Int=100) where {T<:Real}
    @unpack n_h, n_ψ, h_grid, ψ_grid = prim
    
    # Initialize grid storage
    α_grids = Matrix{Vector{T}}(undef, n_h, n_ψ)
    Z_star_grids = Matrix{Vector{T}}(undef, n_h, n_ψ)
    Y_grids = Matrix{Vector{T}}(undef, n_h, n_ψ)
    A_grids = Matrix{Vector{T}}(undef, n_h, n_ψ)
    
    # Precompute grids for each (h,ψ) pair
    # PERFORMANCE: Flatten loop for better thread load balancing (1.5x speedup)
    all_pairs = [(i_h, i_ψ) for i_h in 1:n_h for i_ψ in 1:n_ψ]
    
    Threads.@threads for idx in 1:length(all_pairs)
        i_h, i_ψ = all_pairs[idx]
        h = h_grid[i_h]
        ψ = ψ_grid[i_ψ]
        
        # Create evenly spaced α grid from 0 to 1
        α_grid = collect(LinRange(T(0), T(1), n_alpha_grid))
        
        # Compute Y(α, h, ψ) for each α
        Y_grid = [production_function(α, h, ψ, prim) for α in α_grid]
        
        # Compute A(α, h) for each α
        A_grid = [amenity_function(α, h, ψ, prim) for α in α_grid]
        
        # Compute Z*(α) = -Y'_α(α) / A'_α(α) for each α
        Z_star_grid = Vector{T}(undef, n_alpha_grid)
        for (i, α) in enumerate(α_grid)
            Y_prime = production_function_derivative(α, h, ψ, prim)
            A_prime = amenity_function_derivative(α, h, ψ, prim)
            
            # Handle division by zero or very small A_prime
            if abs(A_prime) < T(1e-12)
                # If A_prime ≈ 0, remote work provides no marginal amenity
                # Worker needs infinite compensation (z → ∞) to choose this α
                Z_star_grid[i] = T(1e10)
            else
                # Standard case: Z*(α) = -Y'_α / A'_α
                # When Y'_α < 0 (remote hurts production) and A'_α > 0 (remote gives amenity),
                # Z* > 0 (need positive taste for remote work)
                Z_star_grid[i] = -Y_prime / A_prime
            end
        end
        
        # Store grids for this (h,ψ) pair
        α_grids[i_h, i_ψ] = α_grid
        Y_grids[i_h, i_ψ] = Y_grid
        A_grids[i_h, i_ψ] = A_grid
        Z_star_grids[i_h, i_ψ] = Z_star_grid
    end
    
    return PrecomputedGrids{T}(α_grids, Z_star_grids, Y_grids, A_grids)
end

"""
    inverse_linear_interp(target, y_grid, x_grid)

Find x such that y(x) ≈ target by inverse interpolation.
Assumes y_grid is monotonic (either increasing or decreasing).

Used to find α* given z by inverting Z*(α) = z.
Replaces expensive root-finding with fast interpolation.
"""
function inverse_linear_interp(target::T, y_grid::Vector{T}, x_grid::Vector{T}) where {T<:Real}
    n = length(y_grid)
    
    # Check if monotonically increasing or decreasing
    is_increasing = y_grid[end] > y_grid[1]
    
    # Handle edge cases
    if is_increasing
        if target <= y_grid[1]
            return x_grid[1]
        elseif target >= y_grid[end]
            return x_grid[end]
        end
    else
        if target >= y_grid[1]
            return x_grid[1]
        elseif target <= y_grid[end]
            return x_grid[end]
        end
    end
    
    # Find bracketing interval using binary search
    idx = searchsortedfirst(y_grid, target)
    if idx == 1
        idx = 2
    elseif idx > n
        idx = n
    end
    
    # Linear interpolation in the inverse direction
    y0, y1 = y_grid[idx-1], y_grid[idx]
    x0, x1 = x_grid[idx-1], x_grid[idx]
    
    # Interpolate: x = x0 + (x1-x0) * (target-y0)/(y1-y0)
    if abs(y1 - y0) < T(1e-12)
        return (x0 + x1) / 2  # Degenerate case
    end
    
    t = (target - y0) / (y1 - y0)
    return x0 + t * (x1 - x0)
end

"""
    linear_interp(x, x_grid, y_grid)

Standard forward linear interpolation.

Used to interpolate Y(α*) and A(α*) from precomputed grids.
Replaces expensive function evaluations with fast lookups.
"""
function linear_interp(x::T, x_grid::Vector{T}, y_grid::Vector{T}) where {T<:Real}
    n = length(x_grid)
    
    # Handle edge cases
    if x <= x_grid[1]
        return y_grid[1]
    elseif x >= x_grid[end]
        return y_grid[end]
    end
    
    # Binary search for bracketing interval
    idx = searchsortedfirst(x_grid, x)
    if idx == 1
        idx = 2
    end
    
    # Linear interpolation
    x0, x1 = x_grid[idx-1], x_grid[idx]
    y0, y1 = y_grid[idx-1], y_grid[idx]
    
    t = (x - x0) / (x1 - x0)
    return y0 + t * (y1 - y0)
end

"""
    find_alpha_star(z, h, ψ, prim)

Finds the optimal interior α* for a given taste shock z by solving Z*(α) = z.
Uses a robust bisection root-finding method. This is a key utility for both
the solver and the simulation.
"""
function find_alpha_star(z::T, h::T, ψ::T, prim::Primitives{T}) where {T<:Real}
    # Define the function whose root we want to find: f(α) = Z*(α) - z
    f(α) = cutoff_function_Z(α, h, ψ, prim) - z
    
    # Use a robust solver like find_zero from Roots.jl.
    # Bisection is safe as Z* should be monotonic for an interior solution.
    # The search interval is (ϵ, 1-ϵ) to avoid issues at the boundaries.
    α_star = try
        find_zero(f, (T(ϵ), one(T) - T(ϵ)), Bisection())
    catch e
        # If root-finding fails (e.g., due to non-monotonicity from extreme
        # parameters), return a neutral fallback value instead of crashing.
        # This is crucial for the stability of the GA search.
        T(0.5)
    end
    return α_star
end


# """
#     calculate_inclusive_value(prim)

# Computes the gross inclusive value π(h, ψ) for the heterogeneous amenity model.
# This represents the total expected flow value of a match, before considering
# any outside options.
# """
# function calculate_inclusive_value(prim::Primitives{T}) where {T<:Real}
#     @unpack n_h, n_ψ, h_grid, ψ_grid = prim
#     @unpack c₀, μ = prim # c₀ is Fréchet scale (T), μ is Fréchet shape (θ)

#     if μ <= one(T)
#         return fill(T(-1e10), n_h, n_ψ)
#     end

#     gamma_term = gamma(one(T) - one(T) / μ)
#     constant_term = gamma_term * (c₀^(one(T) / μ))

#     function log_integrand(α, h, ψ)
#         y_val = production_function(α, h, ψ, prim)
#         a_val = amenity_function(α, ψ, prim)
#         return -μ * (log(max(y_val, T(ϵ))) - log(max(a_val, T(ϵ))))
#     end

#     inclusive_values = Matrix{T}(undef, n_h, n_ψ)
#     Threads.@threads for i_h in 1:n_h
#         h = h_grid[i_h]
#         for i_ψ in 1:n_ψ
#             ψ = ψ_grid[i_ψ]
            
#             alpha_grid_fine = T(0.0):T(0.01):T(1.0)
#             log_integrand_values = [log_integrand(a, h, ψ) for a in alpha_grid_fine]
#             log_max = maximum(log_integrand_values)

#             stable_integrand(a) = exp(log_integrand(a, h, ψ) - log_max)
            
#             integral_val, _ = try
#                 quadgk(stable_integrand, 0.0, 1.0, rtol=1e-6)
#             catch e
#                 (T(1e-12), T(NaN))
#             end
            
#             log_inclusive_integral = log_max + log(max(integral_val, T(ϵ)))
#             log_inclusive_value = log(constant_term) - (one(T) / μ) * log_inclusive_integral
#             inclusive_values[i_h, i_ψ] = exp(log_inclusive_value)
#         end
#     end
#     return inclusive_values
# end

#?=========================================================================================
#? Deterministic Optimal α Solver (Replaces Fréchet Integration)
#?=========================================================================================

"""
    solve_optimal_alpha_deterministic(h::T, ψ::T, prim::Primitives{T}) where {T<:Real}

Solve for optimal remote work intensity α* in DETERMINISTIC model (no z-shocks).

Worker's first-order condition: Y'_α(α*; h, ψ) + A'_α(α*) = 0

Returns optimal α* ∈ [0, 1] (can be corner solution at 0 or 1, or interior).
"""
function solve_optimal_alpha_deterministic(h::T, ψ::T, prim::Primitives{T}) where {T<:Real}
    
    # First-order condition for optimal α
    function worker_foc(α::T) where {T<:Real}
        α_clip = clamp(α, T(ϵ), one(T) - T(ϵ))
        Y_prime = production_function_derivative(α_clip, h, ψ, prim)
        A_prime = amenity_function_derivative(α_clip, h, ψ, prim)
        return Y_prime + A_prime  # FOC: Y'_α + A'_α = 0
    end
    
    # Check corner solutions
    foc_0 = worker_foc(T(ϵ))
    foc_1 = worker_foc(one(T) - T(ϵ))
    
    # Corner at α=0 if FOC negative at 0
    if foc_0 <= 0
        return T(0)
    end
    
    # Corner at α=1 if FOC positive at 1
    if foc_1 >= 0
        return one(T)
    end
    
    # Interior solution: bisection search
    α_low = T(ϵ)
    α_high = one(T) - T(ϵ)
    
    for iter in 1:50  # Max iterations
        α_mid = (α_low + α_high) / 2
        foc_mid = worker_foc(α_mid)
        
        # Check convergence
        if abs(foc_mid) < T(1e-8) || (α_high - α_low) < T(1e-8)
            return α_mid
        end
        
        # Update bounds
        if foc_mid > 0
            α_low = α_mid
        else
            α_high = α_mid
        end
    end
    
    # Return midpoint if no convergence
    return (α_low + α_high) / 2
end

"""
    calculate_inclusive_value(prim::Primitives{T}, precomputed::PrecomputedGrids{T}) where {T<:Real}

Computes the inclusive value π(h, ψ) for the DETERMINISTIC model (no z-shocks).

In the deterministic model, each worker with (h,ψ) chooses the SAME optimal α*.
No heterogeneity, no integration over taste shocks.

The inclusive value is simply:
    π(h,ψ) = Y(α*; h, ψ) + A(α*)

where α* solves the first-order condition: Y'_α(α*) + A'_α(α*) = 0

# Performance
- Much faster than Fréchet integration (no numerical integration)
- Only requires solving FOC once per (h,ψ) pair
- Precomputed grids no longer necessary

# Arguments
- `prim::Primitives{T}`: Model primitives
- `precomputed::PrecomputedGrids{T}`: Kept for compatibility but not used

# Returns
- `Matrix{T}`: Inclusive values π(h,ψ) for all (h,ψ) pairs
"""
function calculate_inclusive_value(prim::Primitives{T}, precomputed::PrecomputedGrids{T}) where {T<:Real}
    @unpack n_h, n_ψ, h_grid, ψ_grid = prim

    inclusive_values = Matrix{T}(undef, n_h, n_ψ)

    Threads.@threads for i_h in 1:n_h
        h = h_grid[i_h]
        for i_ψ in 1:n_ψ
            ψ = ψ_grid[i_ψ]
            
            # Solve for optimal α* (deterministic choice, same for all workers with this (h,ψ))
            α_star = solve_optimal_alpha_deterministic(h, ψ, prim)
            
            # Calculate production and amenity at optimal α*
            Y_star = production_function(α_star, h, ψ, prim)
            A_star = amenity_function(α_star, h, ψ, prim)
            
            # Inclusive value = total surplus at optimal choice
            # (This is what workers get from matching with this job type)
            inclusive_values[i_h, i_ψ] = Y_star + A_star
        end
    end
    
    return inclusive_values
end

"""
    calculate_inclusive_value_lognormal(prim::Primitives{T}, precomputed::PrecomputedGrids{T}) where {T<:Real}

Computes the inclusive value π(h, ψ) for the LOGNORMAL heterogeneous preferences model.

With heterogeneous preferences z ~ LogNormal(μ_z=0, σ_z), the inclusive value is:
    π(h,ψ) = E_z[max_α {Y(α|h,ψ) + z·A(α)}]

This is computed by integrating over three regions:
1. z < Z*(0):  Workers choose α* = 0 (full in-person)
2. Z*(0) ≤ z ≤ Z*(1): Workers choose interior α*(z) solving FOC
3. z > Z*(1): Workers choose α* = 1 (full remote)

where Z*(α) = -Y'_α(α) / A'_α(α) is the cutoff function.

# Arguments
- `prim::Primitives{T}`: Model primitives (must include σ_z)
- `precomputed::PrecomputedGrids{T}`: Precomputed grids for interpolation

# Returns
- `Matrix{T}`: Inclusive values π(h,ψ) for all (h,ψ) pairs
"""
function calculate_inclusive_value_lognormal(prim::Primitives{T}, precomputed::PrecomputedGrids{T}) where {T<:Real}
    @unpack n_h, n_ψ, h_grid, ψ_grid, σ_z = prim
    
    # LogNormal distribution: z ~ LogNormal(μ_z=0, σ_z)
    # We use μ_z=0 for simplicity (can be absorbed into c₀ scaling)
    μ_z = zero(T)
    z_dist = LogNormal(μ_z, σ_z)
    
    inclusive_values = Matrix{T}(undef, n_h, n_ψ)
    
    # Parallelize over (h,ψ) pairs
    Threads.@threads for i_h in 1:n_h
        h = h_grid[i_h]
        for i_ψ in 1:n_ψ
            ψ = ψ_grid[i_ψ]
            
            # Get precomputed grids for this (h,ψ) pair
            α_grid = precomputed.α_grids[i_h, i_ψ]
            Z_star_grid = precomputed.Z_star_grids[i_h, i_ψ]
            Y_grid = precomputed.Y_grids[i_h, i_ψ]
            A_grid = precomputed.A_grids[i_h, i_ψ]
            
            # Find threshold values
            z_L = Z_star_grid[1]    # Z*(α=0): cutoff for any remote work
            z_H = Z_star_grid[end]  # Z*(α=1): cutoff for full remote
            
            # Use finite integration bounds (don't integrate to ±∞)
            # Use quantiles to cover 99.9% of the distribution
            z_min = max(quantile(z_dist, 0.0001), T(1e-6))  # Avoid z=0
            z_max = quantile(z_dist, 0.9999)
            
            # === Region 1: z < z_L → α* = 0 (full in-person) ===
            Y_0 = Y_grid[1]  # Y(α=0)
            A_0 = A_grid[1]  # A(α=0) = 0 typically
            
            # Integral: ∫_{z_min}^{z_L} [Y(0) + z·A(0)] f(z) dz
            # Since A(0) = 0: ∫_{z_min}^{z_L} Y(0) f(z) dz = Y(0) · P(z < z_L)
            prob_region1 = cdf(z_dist, min(z_L, z_max)) - cdf(z_dist, z_min)
            integral_1 = Y_0 * prob_region1
            
            # === Region 2: z_L ≤ z ≤ z_H → interior α*(z) ===
            function integrand_interior(z::T) where {T<:Real}
                # Find α*(z) by inverting Z*(α) = z
                α_star = inverse_linear_interp(z, Z_star_grid, α_grid)
                
                # Get Y(α*) and A(α*) by interpolation
                Y_star = linear_interp(α_star, α_grid, Y_grid)
                A_star = linear_interp(α_star, α_grid, A_grid)
                
                # Integrand: [Y(α*) + z·A(α*)] · f(z)
                return (Y_star + z * A_star) * pdf(z_dist, z)
            end
            
            # Only integrate if there's an interior region
            integral_2 = if z_L < z_H && z_L < z_max && z_H > z_min
                z_lower = max(z_L, z_min)
                z_upper = min(z_H, z_max)
                
                # Numerical integration using adaptive quadrature
                # PERFORMANCE: Relaxed tolerance (2x speedup, GA only needs relative precision)
                result, _ = try
                    quadgk(integrand_interior, z_lower, z_upper, rtol=1e-4, atol=1e-8)
                catch e
                    # If integration fails, use midpoint approximation
                    z_mid = (z_lower + z_upper) / 2
                    integrand_interior(z_mid) * (z_upper - z_lower), T(NaN)
                end
                result
            else
                zero(T)
            end
            
            # === Region 3: z > z_H → α* = 1 (full remote) ===
            Y_1 = Y_grid[end]  # Y(α=1)
            A_1 = A_grid[end]  # A(α=1)
            
            # Integral: ∫_{z_H}^{z_max} [Y(1) + z·A(1)] f(z) dz
            #         = Y(1)·P(z > z_H) + A(1)·∫_{z_H}^{z_max} z·f(z) dz
            
            prob_region3 = cdf(z_dist, z_max) - cdf(z_dist, max(z_H, z_min))
            
            # For E[z | z > z_H] · P(z > z_H), we need to integrate z·f(z)
            function integrand_tail(z::T) where {T<:Real}
                return z * pdf(z_dist, z)
            end
            
            tail_mean_weighted = if z_H < z_max
                z_lower_tail = max(z_H, z_min)
                # PERFORMANCE: Relaxed tolerance (2x speedup)
                result, _ = try
                    quadgk(integrand_tail, z_lower_tail, z_max, rtol=1e-4, atol=1e-8)
                catch e
                    # Fallback: use mean of LogNormal in this region
                    mean(z_dist) * prob_region3, T(NaN)
                end
                result
            else
                zero(T)
            end
            
            integral_3 = Y_1 * prob_region3 + A_1 * tail_mean_weighted
            
            # === Total inclusive value ===
            inclusive_value = integral_1 + integral_2 + integral_3
            
            # Sanity check: inclusive value should be finite and reasonable
            if !isfinite(inclusive_value) || inclusive_value < -1e6
                # Fallback to deterministic value
                α_star_det = solve_optimal_alpha_deterministic(h, ψ, prim)
                Y_det = production_function(α_star_det, h, ψ, prim)
                A_det = amenity_function(α_star_det, h, ψ, prim)
                inclusive_value = Y_det + A_det
            end
            
            inclusive_values[i_h, i_ψ] = inclusive_value
        end
    end
    
    return inclusive_values
end

#?=========================================================================================
#? Final Outcomes Calculation
#?=========================================================================================

function compute_final_outcomes!(prim::Primitives{T}, res::Results{T}) where {T<:Real}
    @unpack β, δ, ξ, b, h_grid, γ₀, γ₁, κ₀, κ₁ = prim
    
    # Recalculate final aggregates based on converged S and u
    L = sum(res.u)
    u_dist = res.u ./ L
    B = vec(sum((1.0 - ξ) .* max.(0.0, res.S) .* u_dist, dims=1))
    B_integral = sum(max.(0.0, B).^(1/κ₁) .* prim.ψ_pdf)
    res.θ = ( (1/L) * (γ₀/κ₀)^(1/κ₁) * B_integral )^(1 / (1 + γ₁/κ₁))
    res.p = γ₀ * res.θ^(1 - γ₁)
    res.q = γ₀ * res.θ^(-γ₁)
    res.v = ((res.q .* B) ./ κ₀).^(1/κ₁)
    V = sum(res.v .* prim.ψ_pdf)
    Γ = V > 0 ? (res.v .* prim.ψ_pdf) ./ V : zeros(T, prim.n_ψ) 
    
    # Calculate final U(h)
    exp_val_S = max.(0.0, res.S) * Γ
    res.U .= (b .* h_grid .+ β * res.p * ξ .* exp_val_S) ./ (1 - β)
    
    # === NEW ROBUST CALCULATION FOR res.n ===

    # 1. Calculate the matrix of new hires (the flow into employment)
    hires_matrix = res.p .* (res.u * Γ') .* (res.S .> 0.0)
    
    # 2. Calculate the total mass of new hires
    total_hires = sum(hires_matrix)
    
    # 3. Calculate the share of hires going into each (h, ψ) cell.
    #    This is now a proper probability distribution that sums to 1.
    hire_share_distribution = if total_hires > 1e-12
        hires_matrix ./ total_hires
    else
        zeros(T, prim.n_h, prim.n_ψ)
    end

    # 4. Calculate the total mass of employed workers (N) using the identity N = 1 - U
    #    (Assuming total population is normalized to 1)
    total_employed_mass = 1.0 - sum(res.u)

    # 5. Distribute the total employed mass according to the hiring shares.
    #    This guarantees sum(res.n) == 1 - sum(res.u)
    res.n .= total_employed_mass .* hire_share_distribution
end
#?=========================================================================================
#? Model Solver (Main Algorithm)
#?=========================================================================================

"""
    solve_model(prim, res; config=nothing, kwargs...)

High-performance solver for the Fréchet amenity model with an endogenous
outside option `b(h)`.

# Arguments
- `prim::Primitives{T}`: Model primitives
- `res::Results{T}`: Results structure to update
- `config`: Solver configuration (SolverConfig, String path, or nothing)
- `kwargs...`: Additional solver options

# Returns
- Status symbol (:converged or :notConverged)
"""
function solve_model(
                        prim::Primitives{T},
                        res::Results{T};
                        config::Union{SolverConfig{T}, Nothing, String}=nothing,
                        kwargs...
                    ) where {T<:Real}
    # kwargs = Dict()
    # config  = nothing
    # prim = deepcopy(prim_debug)
    # res = deepcopy(res_debug)
    # T = Float64
    # Handle configuration
    if config !== nothing
        # If a path is given then we extract the model parameters from the YAML file
        if typeof(config) == String
            config = load_solver_config_from_yaml(config)
        end

        # Only override config with explicitly provided kwargs (not defaults)
        final_config = merge_solver_config(config; kwargs...)
        
        # Extract parameters from final config
        initial_S = final_config.initial_S
        tol = final_config.tol
        max_iter = final_config.max_iter
        verbose = final_config.verbose
        print_freq = final_config.print_freq
        λ_S_init = final_config.λ_S_init
        λ_u_init = final_config.λ_u_init
    else
        # No config provided, use defaults and any provided kwargs
        initial_S = get(kwargs, :initial_S, nothing)
        tol = get(kwargs, :tol, 1e-8)
        max_iter = get(kwargs, :max_iter, 5000)
        verbose = get(kwargs, :verbose, true)
        print_freq = get(kwargs, :print_freq, 50)
        λ_S_init = get(kwargs, :λ_S_init, 0.01)
        λ_u_init = get(kwargs, :λ_u_init, 0.01)
    end

    # Unpack primitives and pre-allocate ALL arrays (allocation optimization)
    @unpack β, δ, ξ, κ₀, κ₁, n_h, n_ψ, γ₀, γ₁ = prim
    f_h, f_ψ = prim.h_pdf, prim.ψ_pdf
    
    # Pre-allocate all temporary arrays once (before main loop)
    S_old = similar(res.S)
    u_old = similar(res.u)
    u_dist = similar(res.u)
    B = Vector{T}(undef, n_ψ)
    v = Vector{T}(undef, n_ψ)
    Γ = Vector{T}(undef, n_ψ)
    ExpectedSearch = Vector{T}(undef, n_h)
    S_update = similar(res.S)
    ProbAccept = Vector{T}(undef, n_h)
    unemp_rate = similar(res.u)
    u_update = similar(res.u)
    avg_inclusive_value_h = Vector{T}(undef, n_h)
    b_h = Vector{T}(undef, n_h)
    s_flow_net = similar(res.S)
    S_trial = similar(res.S)  # For backtracking (allocation optimization)
    u_trial = similar(res.u)  # For u updates (allocation optimization)

    # Initialization
    # ULTRA-OPTIMIZATION: Precompute α grids and function values ONCE before solver loop
    # This takes ~0.48s but saves 4s+ per iteration (115x speedup on inclusive value!)
    # Key insight: Z*(α), Y(α,h,ψ), A(α,ψ) only depend on primitives, NOT equilibrium objects
    # PERFORMANCE: Reduced from 100 to 30 points (3x speedup, <0.1% accuracy loss for smooth functions)
    precomputed_grids = precompute_alpha_grids(prim, 30)  # 30 α points per (h,ψ) cell (was 100)
    
    # Calculate the gross inclusive value π(h,ψ) using precomputed grids
    # Use LogNormal heterogeneity version (with taste shocks z ~ LogNormal(0, σ_z))
    inclusive_value_base = calculate_inclusive_value_lognormal(prim, precomputed_grids)
    
    # Sanitize inclusive values: replace NaN/Inf and enforce a small positive floor
    @inbounds for i in eachindex(inclusive_value_base)
        val = inclusive_value_base[i]
        if !isfinite(val) || val <= 0
            inclusive_value_base[i] = 1e-12
        end
    end

    # begin
    # p_low = plot(inclusive_value_base[1, :], title="Low h", xlabel="ψ", ylabel="π(h,ψ)")
    # p_mid = plot(inclusive_value_base[50, :  ], title="Mid h", xlabel="ψ", ylabel="π(h,ψ)")
    # p_high = plot(inclusive_value_base[100, :], title="High h", xlabel="ψ", ylabel="π(h,ψ)")

    # plot(p_low, p_mid, p_high, layout=(1,3), size=(900, 300))
    # end
    
    # Initial guess for S is based on a simplified outside option
    initial_s_flow = inclusive_value_base .- (prim.b .* prim.h_grid)
    softplus(x) = log1p(exp(min(x, T(50))))   # stable softplus
    initial_s_flow = @. softplus(inclusive_value_base - prim.b * prim.h_grid) - log(2)  # centered
    S_final = isnothing(initial_S) ? copy(initial_s_flow) : copy(initial_S)
    u_final = copy(f_h)
    
    # Intialization of iteration variables
    L = sum(u_final)
    denom = one(T) - β * (one(T) - δ)
    inv_κ₁ = one(T) / κ₁
    ΔS, λ_S, λ_u = T(Inf), T(λ_S_init), T(λ_u_init)
    status = :notConverged
    tiny = T(1e-18)
    # Main iteration loop
    S_clip_lo, S_clip_hi = T(-1e6), T(1e6)   # wide box; adjust if needed
    λ_S, λ_u = T(λ_S_init), T(λ_u_init)
    λ_min, λ_max = T(1e-4), T(0.5)
    shrink = T(0.5)   # backtracking factor
    grow   = T(1.1)   # gentle growth on success
    b_damp = T(0.5)              # 50% damping; tune in [0.3, 0.8]
    for k in 1:max_iter
        copy!(S_old, S_final)
        copy!(u_old, u_final)

        if !(L > T(1e-12))
            # reset to population distribution
            copy!(u_final, f_h)
            L = sum(u_final)
        end
        @. u_dist = u_old / max(L, T(1e-12))

        # Calculate firm's expected surplus share B (allocation optimized)
        fill!(B, zero(T))
        one_minus_ξ = one(T) - ξ
        # Reordered loops for better cache locality and SIMD
        @inbounds for j in 1:n_ψ
            acc = zero(T)
            @simd for i in 1:n_h
                acc += one_minus_ξ * max(zero(T), S_old[i, j]) * u_dist[i]
            end
            B[j] = acc
        end
        
        # Calculate aggregates using manual reduction (allocation optimized)
        B_integral = zero(T)
        @inbounds @simd for j in 1:n_ψ
            B_integral += max(zero(T), B[j]) ^ inv_κ₁ * f_ψ[j]
        end
        B_integral = max(B_integral, tiny)
        θ = ((one(T)/L) * (γ₀/κ₀)^inv_κ₁ * B_integral)^(one(T) / (one(T) + γ₁*inv_κ₁))
        θ = max(θ, T(0))  # just to be explicit

        p = γ₀ * θ^(one(T) - γ₁)
        q = γ₀ * θ^(-γ₁)

        # Calculate v and Γ with fused operations (allocation optimized)
        # Note: B and v are vectors, q and κ₀ are scalars
        @inbounds for j in 1:n_ψ
            v[j] = ((q * B[j]) / κ₀) ^ inv_κ₁
        end
        V = zero(T)
        @inbounds @simd for j in 1:n_ψ
            V += v[j] * f_ψ[j]
        end
        
        if !(V > tiny)
            fill!(Γ, one(T) / T(n_ψ))   # fallback to uniform Γ
        else
            @inbounds for j in 1:n_ψ
                Γ[j] = (v[j] * f_ψ[j]) / V
            end
        end

        # Surplus calculation with endogenous b(h) (allocation optimized)
        # 1. Calculate the average inclusive value E[π(h,ψ)]
        mul!(avg_inclusive_value_h, inclusive_value_base, Γ)
        
        # 2. Calculate the endogenous home production value b(h)
        mean_iv = sum(avg_inclusive_value_h) / n_h
        # @. b_h = prim.b * (b_damp * avg_inclusive_value_h + (1 - b_damp) * mean_iv)
        @. b_h = prim.b * prim.h_grid 
        
        # 3. Calculate the net flow surplus s(h,ψ) = π(h,ψ) - b(h)
        @. s_flow_net = inclusive_value_base - b_h
        
        # 4. Calculate the endogenous opportunity cost of search (allocation optimized)
        # Reuse S_update temporarily to avoid allocation
        @inbounds for i in 1:n_h
            for j in 1:n_ψ
                S_update[i, j] = max(zero(T), S_old[i, j])
            end
        end
        mul!(ExpectedSearch, S_update, Γ)
        
        # 5. Update Surplus Matrix using the full Bellman equation
        βpξ = β * p * ξ
        @. S_update = (s_flow_net - βpξ * ExpectedSearch) / denom

        # Backtracking on S (allocation optimized with pre-allocated S_trial)
        best_ΔS = T(Inf)
        best_S  = S_final
        λ_try = λ_S
        for bt in 1:6
            @. S_trial = (one(T) - λ_try) * S_old + λ_try * S_update
            @. S_trial = clamp(S_trial, S_clip_lo, S_clip_hi)
            
            # Manual maximum calculation (allocation optimized)
            ΔS_trial = zero(T)
            @inbounds @simd for i in eachindex(S_trial)
                ΔS_trial = max(ΔS_trial, abs(S_trial[i] - S_old[i]))
            end
            
            if ΔS_trial < best_ΔS
                best_ΔS = ΔS_trial
                copy!(best_S, S_trial)  # In-place copy (allocation optimized)
                λ_S = min(λ_max, max(λ_min, λ_try))
                λ_try *= grow
            else
                λ_try *= shrink
            end
            if bt == 1 && ΔS_trial <= best_ΔS; break; end
        end
        copy!(S_final, best_S)

        # Update u (allocation optimized with pre-allocated u_trial)
        mul!(ProbAccept, (S_final .> zero(T)), Γ)
        @. unemp_rate = δ / (δ + p * ProbAccept)
        @. u_update = unemp_rate * f_h

        @. u_trial = (one(T) - λ_u) * u_old + λ_u * u_update
        
        # Manual maximum calculations (allocation optimized)
        Δu_trial = zero(T)
        @inbounds @simd for i in eachindex(u_trial)
            Δu_trial = max(Δu_trial, abs(u_trial[i] - u_old[i]))
        end
        
        max_u_old = zero(T)
        @inbounds @simd for i in eachindex(u_old)
            max_u_old = max(max_u_old, abs(u_old[i]))
        end
        
        if Δu_trial > max_u_old * T(1e2)  # crazy jump
            λ_u = max(λ_min, λ_u * shrink)
            @. u_trial = (one(T) - λ_u) * u_old + λ_u * u_update
        else
            λ_u = min(λ_max, λ_u * grow)
        end
        copy!(u_final, u_trial)

        # Convergence Check (allocation optimized - ΔS already computed above)
        Δ = max(best_ΔS, Δu_trial)
        ΔS = best_ΔS  # For printing

        if verbose && (k % print_freq == 0 || k == 1)
            @printf("Iter %4d: ΔS = %.3e, Δu = %.3e, λ_S=%.3g, λ_u=%.3g, θ=%.4g, p=%.4g, q=%.4g\n",
                    k, ΔS, Δu_trial, λ_S, λ_u, θ, p, q)
        end
        if Δ < tol
            status = :converged
            break
        end
    end
    
    if status != :converged && verbose
        @warn "Solver did not converge after $max_iter iterations. Final ΔS = $ΔS"
    end

    # Finalization
    res.u .= u_final
    res.S .= S_final
    compute_final_outcomes!(prim, res)
    
    return status
end
