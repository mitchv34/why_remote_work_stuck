#==========================================================================================
# Module: ModelData.jl
# Description: Core data structures (Primitives, Results) and validation logic.
#              Clean separation of data definitions from processing logic.
==========================================================================================#

using Parameters, ForwardDiff

#?=========================================================================================
#? Core Data Structures
#?=========================================================================================

"""
    Primitives{T<:Real}

Core model parameters and grids for the heterogeneous preferences model.

Functional Form Parameters:
- A₀, A₁: Baseline productivity parameters
- ψ₀: Remote productivity scaling parameter  
- ϕ: Skill elasticity in remote productivity
- ν: Remote amenity elasticity
- c₀: Amenity scale parameter
- σ_z: LogNormal taste dispersion parameter (NEW)
- χ: Amenity curvature parameter (h-dependence)
- γ₀, γ₁: Matching function parameters
- ρ: CES substitution parameter

Market Parameters:
- κ₀, κ₁: Vacancy cost parameters
- β: Discount factor
- δ: Separation rate
- b: Home production value
- ξ: Worker bargaining power

Grids:
- ψ_grid, ψ_pdf, ψ_cdf: Remote productivity distribution
- h_grid, h_pdf, h_cdf: Skill distribution
"""
@with_kw struct Primitives{T<:Real}
    # Functional form parameters
    A₀::T; A₁::T
    ψ₀::T; ϕ::T; ν::T
    
    # LogNormal taste distribution parameters
    # z ~ LogNormal(μ_z, σ_z) where z scales amenity value
    μ_z::T  # Location parameter (controls mean taste for remote work)
    σ_z::T  # Scale parameter (controls dispersion in tastes)
    χ::T    # Amenity curvature (skill-dependent preference)
    
    γ₀::T; γ₁::T
    
    # CES production function parameter
    ρ::T
    
    # Market parameters
    κ₀::T; κ₁::T
    β::T; δ::T; b::T; ξ::T

    # ψ_grid (remote productivity)
    n_ψ::Int; ψ_min::T; ψ_max::T
    ψ_grid::Vector{T}; ψ_pdf::Vector{T}; ψ_cdf::Vector{T}

    # h_grid (skill)
    aₕ::T; bₕ::T
    n_h::Int; h_min::T; h_max::T
    h_grid::Vector{T}; h_pdf::Vector{T}; h_cdf::Vector{T}
end

"""
    Results{T<:Real}

Mutable container for model solution state.
Holds core equilibrium objects from fixed-point iteration.
Expected policies (alpha, wage) computed after solution.

Core Value Functions & Distributions:
- S: Total match surplus S(h, ψ) 
- U: Unemployed worker value U(h)
- u: Mass of unemployed workers u(h)
- n: Mass of employed workers n(h, ψ)
- v: Vacancies v(ψ)

Aggregate Market Outcomes:
- θ: Market tightness
- p: Job finding rate
- q: Vacancy filling rate
"""
mutable struct Results{T<:Real}
    # Core Value Functions & Distributions
    S::Matrix{T} # Total match surplus S(h, ψ)
    U::Vector{T} # Unemployed worker value U(h)
    u::Vector{T} # Mass of unemployed workers u(h)
    n::Matrix{T} # Mass of employed workers n(h, ψ)
    v::Vector{T} # Vacancies v(ψ)

    # Aggregate Market Outcomes
    θ::T; p::T; q::T

    function Results(prim::Primitives{T}) where {T<:Real}
        n_h, n_ψ = prim.n_h, prim.n_ψ
        new{T}(
            zeros(T, n_h, n_ψ), # S
            zeros(T, n_h),      # U
            copy(prim.h_pdf),   # u (initialized to total population)
            zeros(T, n_h, n_ψ), # n
            zeros(T, n_ψ),      # v
            one(T), zero(T), zero(T) # θ, p, q
        )
    end
end

#?=========================================================================================
#? Validation Functions
#?=========================================================================================

# Helper for dual number compatibility
_unwrap(x) = try
    ForwardDiff.value(x)
catch
    x
end

"""
    validate!(p::Primitives)

Validate model primitives for economic consistency.
Checks parameter bounds and relationships.

Throws ArgumentError for invalid parameters.
"""
function validate!(p::Primitives)
    βv, δv = _unwrap(p.β), _unwrap(p.δ)
    κ0v, κ1v = _unwrap(p.κ₀), _unwrap(p.κ₁)
    σ_zv = _unwrap(p.σ_z)  # Changed from μv to σ_zv
    ξv = _unwrap(p.ξ)

    # Economic parameter bounds
    0 ≤ βv ≤ 1 || throw(ArgumentError("β must be in [0,1], got $(βv)"))
    0 ≤ δv ≤ 1 || throw(ArgumentError("δ must be in [0,1], got $(δv)"))
    0 ≤ ξv ≤ 1 || throw(ArgumentError("ξ must be in [0,1], got $(ξv)"))
    
    # Cost parameters should be positive
    κ0v > 0 || throw(ArgumentError("κ₀ must be positive, got $(κ0v)"))
    κ1v > 0 || throw(ArgumentError("κ₁ must be positive, got $(κ1v)"))
    
    # LogNormal dispersion must be positive
    σ_zv > 0 || throw(ArgumentError("σ_z must be positive, got $(σ_zv)"))
    
    # Grid consistency
    p.n_h > 0 || throw(ArgumentError("n_h must be positive"))
    p.n_ψ > 0 || throw(ArgumentError("n_ψ must be positive"))
    p.h_min < p.h_max || throw(ArgumentError("h_min must be less than h_max"))
    p.ψ_min < p.ψ_max || throw(ArgumentError("ψ_min must be less than ψ_max"))
    
    # PDF normalization (approximately)
    h_sum = sum(p.h_pdf)
    ψ_sum = sum(p.ψ_pdf)
    abs(h_sum - 1.0) < 1e-6 || throw(ArgumentError("h_pdf must sum to 1, got $(h_sum)"))
    abs(ψ_sum - 1.0) < 1e-6 || throw(ArgumentError("ψ_pdf must sum to 1, got $(ψ_sum)"))
    
    return p
end

"""
    validated_Primitives(; kwargs...)

Convenience constructor that validates parameters after construction.
"""
validated_Primitives(; kwargs...) = begin
    p = Primitives(; kwargs...)
    validate!(p)
end

"""
    validate_results!(res::Results, prim::Primitives)

Validate results structure for consistency with primitives.
Checks dimensions and basic economic properties.
"""
function validate_results!(res::Results, prim::Primitives)
    n_h, n_ψ = prim.n_h, prim.n_ψ
    
    # Dimension checks
    size(res.S) == (n_h, n_ψ) || throw(ArgumentError("S must be $(n_h)×$(n_ψ)"))
    length(res.U) == n_h || throw(ArgumentError("U must have length $(n_h)"))
    length(res.u) == n_h || throw(ArgumentError("u must have length $(n_h)"))
    size(res.n) == (n_h, n_ψ) || throw(ArgumentError("n must be $(n_h)×$(n_ψ)"))
    length(res.v) == n_ψ || throw(ArgumentError("v must have length $(n_ψ)"))
    
    # Economic consistency (basic checks)
    all(res.u .≥ 0) || throw(ArgumentError("Unemployment masses must be non-negative"))
    all(res.n .≥ 0) || throw(ArgumentError("Employment masses must be non-negative"))
    all(res.v .≥ 0) || throw(ArgumentError("Vacancies must be non-negative"))
    res.θ ≥ 0 || throw(ArgumentError("Market tightness must be non-negative"))
    
    return res
end

#?=========================================================================================
#? Utility Functions
#?=========================================================================================

"""
    copy_results(res::Results{T}) where {T<:Real}

Create a deep copy of Results structure.
"""
function copy_results(res::Results{T}) where {T<:Real}
    return Results{T}(
        copy(res.S), copy(res.U), copy(res.u), 
        copy(res.n), copy(res.v),
        res.θ, res.p, res.q
    )
end

"""
    zero_results!(res::Results)

Reset all results to zero/initial state.
"""
function zero_results!(res::Results)
    fill!(res.S, 0)
    fill!(res.U, 0)
    fill!(res.u, 0) 
    fill!(res.n, 0)
    fill!(res.v, 0)
    res.θ = 1.0
    res.p = 0.0
    res.q = 0.0
    return res
end

"""
    results_summary(res::Results, prim::Primitives)

Generate summary statistics of model results.
"""
function results_summary(res::Results, prim::Primitives)
    total_unemployed = sum(res.u)
    total_employed = sum(res.n)
    unemployment_rate = total_unemployed / (total_unemployed + total_employed)
    
    return (
        unemployment_rate = unemployment_rate,
        market_tightness = res.θ,
        job_finding_rate = res.p,
        vacancy_filling_rate = res.q,
        total_vacancies = sum(res.v .* prim.ψ_pdf),
        avg_surplus = sum(res.S .* prim.h_pdf .* prim.ψ_pdf') / sum(prim.h_pdf .* prim.ψ_pdf')
    )
end
