#==========================================================================================
# Module: ModelEconomics.jl
# Description: Pure economic functions for the heterogeneous preferences model.
#              SIMPLIFIED VERSION: No zero-amenity rule, no taste shocks (z).
#              Amenity function: A(α) = c₀ * log(1 + χ * α)
==========================================================================================#

using Parameters
using SpecialFunctions

const ϵ = 1e-9 # Numerical stability constant

#?=========================================================================================
#? Production and Amenity Functions
#?=========================================================================================

"""
    remote_productivity_g(h::T, ψ::T, prim::Primitives{T}) where {T<:Real}

Calculates the relative productivity of remote work, g(h,ψ), using the simpler
Cobb-Douglas specification for better identification.
"""
@inline function remote_productivity_g(h::T, ψ::T, prim::Primitives{T}) where {T<:Real}
    @unpack ψ₀, ϕ, ν = prim
    
    h_safe = max(h, T(ϵ))
    ψ_safe = clamp(ψ, zero(T), one(T))

    if ψ_safe <= ϵ
        return zero(T)
    else
        # g_h = ψ₀ * h_safe^ϕ * ψ_safe^ν
        g_h = ψ₀  * exp(log(h_safe)*ϕ + log(ψ_safe)*ν )
    end
    return max(g_h, T(ϵ)) # Ensure g_h is positive
end


@inline function production_function(α::T, h::T, ψ::T, prim::Primitives{T}) where {T<:Real}
    @unpack A₀, A₁, ρ = prim
    
    h_safe = max(h, T(ϵ))
    α_safe = clamp(α, T(ϵ), one(T) - T(ϵ))

    # --- 1. Calculate remote productivity, g(h,ψ) ---
    # When ψ=0, g_h will be 0, and the CES aggregator correctly simplifies.
    g_h = remote_productivity_g(h, ψ, prim)

    # --- 2. Aggregate in-person and remote work using CES ---
    local ces_aggregator::T
    if abs(ρ) < 1e-6
        # Numerically stable Cobb-Douglas limit
        k = 1 / (1 + g_h)
        ces_aggregator = ( (1-α_safe)^k ) * ( α_safe^(1-k) )
    else
        # Standard CES form
        ces_aggregator = ( (1-α_safe)^ρ + g_h * (α_safe^ρ) )^(one(T) / ρ)
    end

    # --- 3. Calculate final output with baseline TFP ---
    baseline_prod = A₀ + A₁ * h_safe
    
    return baseline_prod * ces_aggregator
end


"""
    amenity_function(α::T, h::T, ψ::T, prim::Primitives{T}) where {T<:Real}

Amenity function that depends on α (remote work intensity) and h (human capital).
The parameter χ controls curvature (skill-dependent preference for remote work).

NOTE: c₀ parameter removed - now absorbed into μ_z (LogNormal location parameter).
In the LogNormal model: utility = z · A(α) where z ~ LogNormal(μ_z, σ_z)

A(α, h) = α^(1 + χ·h) / (1 + χ·h)
"""
@inline function amenity_function(α::T, h::T, ψ::T, prim::Primitives{T}) where {T<:Real}
    @unpack χ = prim
    α_safe = max(α, T(ϵ))
    h_safe = max(h, T(ϵ))
    
    exponent = one(T) + χ * h_safe
    
    # Handle division by zero when χ·h ≈ -1
    if abs(exponent) < T(1e-6)
        # Limit case: A(α) → log(α) as (1+χh) → 0
        return log(α_safe)
    end
    
    return (α_safe^exponent) / exponent
end

"""
    amenity_function_derivative(α::T, h::T, ψ::T, prim::Primitives{T}) where {T<:Real}

Derivative of the amenity function w.r.t. α.

A'(α, h) = α^(χ·h)

This is used in the cutoff function: Z*(α) = -Y'(α) / A'(α)
"""
@inline function amenity_function_derivative(α::T, h::T, ψ::T, prim::Primitives{T}) where {T<:Real}
    @unpack χ = prim
    α_safe = max(α, T(ϵ))
    h_safe = max(h, T(ϵ))
    
    exponent = χ * h_safe
    
    # A'(α) = α^(χh)
    return α_safe^exponent
end

#?=========================================================================================
#? Derivatives and Cutoff Functions
#?=========================================================================================

"""
    production_function_derivative(α::T, h::T, ψ::T, prim::Primitives{T}) where {T<:Real}

Calculates the derivative of the production function w.r.t. α, Y_α.
"""
@inline function production_function_derivative(α::T, h::T, ψ::T, prim::Primitives{T}) where {T<:Real}
    @unpack A₀, A₁, ρ = prim

    h_safe = max(h, T(ϵ))
    α_safe = clamp(α, T(ϵ), one(T) - T(ϵ))

    tfp = A₀ + A₁ * h_safe
    g_h = remote_productivity_g(h, ψ, prim)

    if abs(ρ) < 1e-6
        ρ_eff = T(1e-6)
    else
        ρ_eff = ρ
    end

    G_alpha = (1 - α_safe)^ρ_eff + g_h * α_safe^ρ_eff
    
    # Handle case where G_alpha might be zero or negative
    if G_alpha <= 0
        return zero(T)
    end
    
    G_prime_alpha = -ρ_eff * (1 - α_safe)^(ρ_eff - 1) + g_h * ρ_eff * α_safe^(ρ_eff - 1)
    
    # Combine using the chain rule
    Y_alpha = tfp * (one(T)/ρ_eff) * (G_alpha^(one(T)/ρ_eff - one(T))) * G_prime_alpha
    
    return Y_alpha
end

"""
    cutoff_function_Z(α::T, h::T, ψ::T, prim::Primitives{T}) where {T<:Real}

Calculates the cutoff mapping Z*(α; h, ψ) = -Y'(α) / A'(α).

This gives the minimum taste shock z required for a worker to choose remote work share α.
From the FOC: Y'(α) + z·A'(α) = 0  =>  z = -Y'(α)/A'(α) = Z*(α)

Properties:
- Z*(0) = cutoff for choosing any remote work (α > 0)
- Z*(1) = cutoff for full remote work
- If z < Z*(0): worker chooses α = 0 (full in-person)
- If Z*(0) ≤ z ≤ Z*(1): worker chooses interior α*(z) 
- If z > Z*(1): worker chooses α = 1 (full remote)
"""
@inline function cutoff_function_Z(α::T, h::T, ψ::T, prim::Primitives{T}) where {T<:Real}
    y_alpha = production_function_derivative(α, h, ψ, prim)
    a_prime_alpha = amenity_function_derivative(α, h, ψ, prim)
    
    # Handle edge cases
    if a_prime_alpha <= ϵ
        # If marginal amenity is zero, no finite z can justify this α
        return T(1e12)
    end
    
    if !isfinite(y_alpha) || !isfinite(a_prime_alpha)
        return T(1e12)
    end
    
    z_star = -y_alpha / a_prime_alpha
    
    # Ensure non-negative (taste shocks should be positive)
    return max(z_star, T(ϵ))
end

@inline function calculate_thresholds_z(h::T, ψ::T, prim::Primitives{T}) where {T<:Real}
    # Note: In simplified model without taste shocks, these thresholds
    # may not be actively used but kept for compatibility
    z_L = cutoff_function_Z(zero(T), h, ψ, prim)
    z_H = cutoff_function_Z(one(T), h, ψ, prim)
    
    return z_L, z_H
end

#?=========================================================================================
#? Market Functions
#?=========================================================================================

@inline function home_production_value(h::T, prim::Primitives{T}) where {T<:Real}
    @unpack b = prim
    return b
end

@inline function matching_function(θ::T, prim::Primitives{T}) where {T<:Real}
    @unpack γ₀, γ₁ = prim
    p = γ₀ * θ^(one(T) - γ₁)
    q = γ₀ * θ^(-γ₁)
    return p, q
end

@inline function vacancy_cost(v::T, prim::Primitives{T}) where {T<:Real}
    @unpack κ₀, κ₁ = prim
    v_safe = max(v, T(ϵ))
    return κ₀ * (v_safe^(one(T) + κ₁)) / (one(T) + κ₁)
end

@inline function flow_utility(y::T, a::T, μ::T) where {T<:Real}
    y_safe = max(y, T(ϵ))
    a_safe = max(a, T(ϵ))
    return -μ * (log(y_safe) - log(a_safe))
end

@inline function surplus_split_condition(S::T, ξ::T) where {T<:Real}
    S_safe = max(S, T(ϵ))
    worker_surplus = ξ * S_safe
    firm_surplus = (one(T) - ξ) * S_safe
    return worker_surplus, firm_surplus
end

@inline function bellman_equation_worker(w::T, U::T, β::T, δ::T) where {T<:Real}
    return w + β * ((one(T) - δ) * w + δ * U) / (one(T) - β * (one(T) - δ))
end

@inline function bellman_equation_firm(y::T, w::T, β::T, δ::T) where {T<:Real}
    return (y - w) / (one(T) - β * (one(T) - δ))
end

#?=========================================================================================
#? LogNormal Model: Inversion and Grid Functions
#?=========================================================================================

"""
    precompute_Z_star_grid(h::T, ψ::T, prim::Primitives{T}; n_grid::Int=200) where {T<:Real}

Pre-compute Z*(α) on a fine grid for a given (h,ψ) pair.

Returns:
- α_grid: Grid points for α ∈ [0, 1]
- Z_grid: Corresponding Z*(α) values
- Z_0: Z*(0) = cutoff for any remote work
- Z_1: Z*(1) = cutoff for full remote work

This grid is used for fast interpolation during simulation and integration.
"""
function precompute_Z_star_grid(h::T, ψ::T, prim::Primitives{T}; n_grid::Int=200) where {T<:Real}
    α_grid = range(T(ϵ), one(T) - T(ϵ), length=n_grid)
    Z_grid = [cutoff_function_Z(α, h, ψ, prim) for α in α_grid]
    
    # Boundary values
    Z_0 = cutoff_function_Z(T(ϵ), h, ψ, prim)
    Z_1 = cutoff_function_Z(one(T) - T(ϵ), h, ψ, prim)
    
    return collect(α_grid), Z_grid, Z_0, Z_1
end

"""
    invert_Z_star_to_alpha(z::T, α_grid::Vector{T}, Z_grid::Vector{T}) where {T<:Real}

Given taste shock z, find optimal α* by inverting Z*(α) = z.

Uses linear interpolation on pre-computed grid for speed.
"""
function invert_Z_star_to_alpha(z::T, α_grid::Vector{T}, Z_grid::Vector{T}) where {T<:Real}
    # Find where z falls in Z_grid
    # Z_grid should be monotonic (check this during precomputation)
    
    n = length(Z_grid)
    
    # Handle boundary cases
    if z <= Z_grid[1]
        return α_grid[1]  # Minimum α
    elseif z >= Z_grid[end]
        return α_grid[end]  # Maximum α
    end
    
    # Binary search for bracket
    i_low = 1
    i_high = n
    
    while i_high - i_low > 1
        i_mid = div(i_low + i_high, 2)
        if Z_grid[i_mid] < z
            i_low = i_mid
        else
            i_high = i_mid
        end
    end
    
    # Linear interpolation
    z_low = Z_grid[i_low]
    z_high = Z_grid[i_high]
    α_low = α_grid[i_low]
    α_high = α_grid[i_high]
    
    # Interpolate
    weight = (z - z_low) / (z_high - z_low)
    α_star = α_low + weight * (α_high - α_low)
    
    return clamp(α_star, T(ϵ), one(T) - T(ϵ))
end
