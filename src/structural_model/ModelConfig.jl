#==========================================================================================
# Module: ModelConfig.jl  
# Description: Configuration management for YAML loading, parameter parsing,
#              and solver configuration. Centralizes all config-related logic.
==========================================================================================#

using Parameters, YAML, CSV, DataFrames, Distributions
using OrderedCollections: OrderedDict
using Distributions,  StatsBase

#?=========================================================================================
#? Solver Configuration
#?=========================================================================================

"""
    SolverConfig{T<:Real}

Configuration parameters for the model solver.

Parameters:
- tol: Convergence tolerance
- max_iter: Maximum iterations
- verbose: Print progress messages
- print_freq: Frequency of progress messages  
- λ_S_init, λ_u_init: Initial step sizes for fixed point
- initial_S: Optional warm start for surplus
"""
@with_kw struct SolverConfig{T<:Real}
    tol::Float64 = 1e-8
    max_iter::Int = 5000
    verbose::Bool = true
    print_freq::Int = 50
    λ_S_init::Float64 = 0.01
    λ_u_init::Float64 = 0.01
    initial_S::Union{Matrix{T}, Nothing} = nothing
end

"""
    load_solver_config_from_yaml(yaml_file::String; T::Type=Float64)

Load solver configuration from YAML file.
Reads from ModelSolverOptions section.
"""
function load_solver_config_from_yaml(yaml_file::String; T::Type=Float64)
    config = YAML.load_file(yaml_file, dicttype=OrderedDict)
    solver_opts = get(config, "ModelSolverOptions", Dict())
    
    return SolverConfig{T}(
        tol = get(solver_opts, "tolerance", 1e-8),
        max_iter = get(solver_opts, "max_iterations", 5000),
        verbose = get(solver_opts, "verbose", true),
        print_freq = get(solver_opts, "print_frequency", 50),
        λ_S_init = get(solver_opts, "lambda_S_initial", 0.01),
        λ_u_init = get(solver_opts, "lambda_u_initial", 0.01)
    )
end

#?=========================================================================================
#? Parameter Loading and Parsing  
#?=========================================================================================

"""
    create_primitives_from_yaml(source)

Create model primitives from YAML file or dictionary.
Handles both file paths and pre-loaded dictionaries.
Supports Unicode and ASCII parameter names.

Arguments:
- source: Either YAML file path (String) or configuration Dict
"""
function create_primitives_from_yaml(source)
    # Handle both YAML file path and dictionary input
    config = if source isa AbstractString
        # Load from YAML file
        YAML.load_file(source, dicttype=OrderedDict)
    elseif source isa AbstractDict
        # Use dictionary directly, converting keys to strings for compatibility
        Dict(string(k) => (v isa AbstractDict ? Dict(string(k2) => v2 for (k2, v2) in v) : v) 
             for (k, v) in source)
    else
        error("Source must be either a YAML file path (String) or a configuration dictionary")
    end
    
    mp = get(config, "ModelParameters", Dict())
    mg = get(config, "ModelGrids", Dict())

    # Helper functions to extract parameters with defaults
    getp(k, default) = haskey(mp, k) ? mp[k] : default
    getg(k, default) = haskey(mg, k) ? mg[k] : default

    # Parse scalar parameters (handle Unicode/ASCII consistently)
    A₀ = parse(Float64, string(getp("A0", getp("A₀", 0.0))))
    A₁ = parse(Float64, string(getp("A1", getp("A₁", 1.0))))
    ψ₀ = parse(Float64, string(getp("psi_0", getp("ψ₀", 1.0))))
    ϕ = parse(Float64, string(getp("phi", getp("ϕ", 0.3))))
    ν = parse(Float64, string(getp("nu", getp("ν", 1.0))))
    
    # LogNormal taste distribution parameters (CORRECTED MODEL)
    μ_z = parse(Float64, string(getp("mu_z", getp("μ_z", 0.0))))  # Location (controls mean taste)
    σ_z = parse(Float64, string(getp("sigma_z", getp("σ_z", 0.3))))  # Scale (controls variance)
    
    χ = parse(Float64, string(getp("chi", getp("χ", 2.0))))
    γ₀ = parse(Float64, string(getp("gamma0", getp("γ₀", 1.0))))
    γ₁ = parse(Float64, string(getp("gamma1", getp("γ₁", 0.5))))
    ρ = parse(Float64, string(getp("rho", getp("ρ", 0.5))))
    # Note: Old μ (Fréchet shape) parameter removed - using LogNormal with (μ_z, σ_z) instead

    κ₀ = parse(Float64, string(getp("kappa0", getp("κ₀", 1.0))))
    κ₁ = parse(Float64, string(getp("kappa1", getp("κ₁", 1.0))))
    β = parse(Float64, string(getp("beta", getp("β", 0.996))))
    δ = parse(Float64, string(getp("delta", getp("δ", 0.011))))
    b = parse(Float64, string(getp("b", 0.7)))
    ξ = parse(Float64, string(getp("xi", getp("ξ", 0.5))))

    # ψ-grid parameters (handle Unicode/ASCII)
    n_ψ = Int(getg("n_psi", getg("n_ψ", 100)))
    ψ_min = Float64(getg("psi_min", getg("ψ_min", 0.0)))
    ψ_max = Float64(getg("psi_max", getg("ψ_max", 1.0)))
    ψ_data = getg("psi_data", getg("ψ_data", ""))
    ψ_column = getg("psi_column", getg("ψ_column", "psi"))
    ψ_weight = getg("psi_weight", getg("ψ_weight", nothing))

    # Build ψ grid via weighted histogram
    ψ_grid, ψ_pdf, ψ_cdf = fit_psi_distribution(
        ψ_data, ψ_column,
        weights_col=ψ_weight,
        num_grid_points=n_ψ,
        boundary=(ψ_min, ψ_max)
    )

    # h-grid parameters (Beta distribution on [h_min, h_max])
    aₕ = Float64(getp("a_h", getp("aₕ", 2.0)))
    bₕ = Float64(getp("b_h", getp("bₕ", 5.0)))
    n_h = Int(getg("n_h", 101))
    h_min = Float64(getg("h_min", 0.05))
    h_max = Float64(getg("h_max", 1.0))
    
    # Construct h grid and distribution (edge-handling without uniform fallback)
    h_grid = collect(range(h_min, h_max; length=n_h))
    eps = 1e-6
    denom = h_max - h_min
    h_pdf = similar(h_grid)
    h_cdf = similar(h_grid)
    if isfinite(denom) && denom > 0 && n_h > 0 && isfinite(aₕ) && isfinite(bₕ) && aₕ > 0 && bₕ > 0
        h_scaled = (h_grid .- h_min) ./ denom
        # Avoid evaluating exactly at endpoints which can produce Inf
        if !isempty(h_scaled)
            if h_scaled[1] <= 0.0
                h_scaled[1] = eps
            end
            if h_scaled[end] >= 1.0
                h_scaled[end] = 1.0 - eps
            end
        end
        beta_dist = Beta(aₕ, bₕ)
        h_pdf_raw = pdf.(beta_dist, h_scaled)
        s = sum(h_pdf_raw)
        if isfinite(s) && s > 0
            h_pdf .= h_pdf_raw ./ s
            h_cdf .= cumsum(h_pdf)
            if h_cdf[end] > 0 && isfinite(h_cdf[end])
                h_cdf ./= h_cdf[end]
            end
        end
    end
    # If the first element is problematic, enforce user's rule
    if !isempty(h_cdf)
        if !isfinite(h_cdf[1]) || isnan(h_cdf[1])
            # ensure rest of cdf is finite; if not, set them to zero before computing the first
            for i in 2:length(h_cdf)
                if !isfinite(h_cdf[i]) || isnan(h_cdf[i])
                    h_cdf[i] = 0.0
                end
            end
            h_cdf[1] = 1.0 - sum(h_cdf[2:end])
        end
        if !isfinite(h_pdf[1]) || isnan(h_pdf[1])
            h_pdf[1] = 0.0
        end
    end

    # Create and validate primitives (CORRECTED: μ_z replaces c₀)
    prim = validated_Primitives(
        A₀=A₀, A₁=A₁, ψ₀=ψ₀, ϕ=ϕ, ν=ν, 
        μ_z=μ_z, σ_z=σ_z, χ=χ,  # LogNormal taste parameters
        γ₀=γ₀, γ₁=γ₁, ρ=ρ,
        κ₀=κ₀, κ₁=κ₁, β=β, δ=δ, b=b, ξ=ξ,
        n_ψ=n_ψ, ψ_min=ψ_min, ψ_max=ψ_max, ψ_grid=ψ_grid, ψ_pdf=ψ_pdf, ψ_cdf=ψ_cdf,
        aₕ=aₕ, bₕ=bₕ, n_h=n_h, h_min=h_min, h_max=h_max, h_grid=h_grid, h_pdf=h_pdf, h_cdf=h_cdf
    )

    return prim
end

"""
    initializeModel(source)

Initialize complete model (primitives + results) from configuration source.

Arguments:
- source: YAML file path or configuration dictionary

Returns:
- (prim, res): Tuple of initialized primitives and results
"""
function initializeModel(source)
    prim = create_primitives_from_yaml(source)
    res = Results(prim)
    return prim, res
end

#?=========================================================================================
#? Data Processing Utilities
#?=========================================================================================

"""
    fit_histogram_psi(data_path, data_col; weights_col=nothing, num_grid_points=100, boundary=(0.0, 1.0))

Construct histogram-based discretized distribution for ψ from data.
More robust than KDE for sparse or irregular data.

Arguments:
- data_path: Path to CSV file or DataFrame
- data_col: Column name/index for ψ values
- weights_col: Optional column for weights
- num_grid_points: Number of grid points
- boundary: (min, max) bounds for grid

Returns:
- (grid, pdf, cdf): Discretized distribution
"""
function fit_histogram_psi(data_path, data_col; weights_col=nothing, num_grid_points=100, boundary=(0.0, 1.0))
    # Load data
    if data_path isa AbstractString
        if isempty(data_path)
            # Default uniform distribution if no data
            grid = collect(range(boundary[1], boundary[2], length=num_grid_points))
            pdf = fill(1.0/num_grid_points, num_grid_points)
            cdf = cumsum(pdf)
            return grid, pdf, cdf
        end
        data = CSV.read(data_path, DataFrame)
    elseif data_path isa DataFrame
        data = data_path
    else
        error("data_path must be String (file path) or DataFrame")
    end
    
    # Extract ψ values
    ψ_values = if data_col isa String
        data[!, data_col]
    else
        data[!, data_col]
    end
    
    # Extract weights if provided
    weights = if weights_col !== nothing
        if weights_col isa String
            data[!, weights_col]
        else
            data[!, weights_col]
        end
    else
        ones(length(ψ_values))
    end
    
    # Filter valid values
    valid_idx = .!ismissing.(ψ_values) .& .!isnan.(ψ_values) .& (boundary[1] .<= ψ_values .<= boundary[2])
    ψ_clean = ψ_values[valid_idx]
    w_clean = weights[valid_idx]
    
    if length(ψ_clean) == 0
        # Fallback to uniform
        @warn "No valid ψ data found, using uniform distribution"
        grid = collect(range(boundary[1], boundary[2], length=num_grid_points))
        pdf = fill(1.0/num_grid_points, num_grid_points)
        cdf = cumsum(pdf)
        return grid, pdf, cdf
    end
    
    # Create histogram
    grid = collect(range(boundary[1], boundary[2], length=num_grid_points))
    bin_edges = range(boundary[1], boundary[2], length=num_grid_points+1)
    
    # Compute weighted histogram
    hist_counts = zeros(num_grid_points)
    for (ψ, w) in zip(ψ_clean, w_clean)
        bin_idx = min(searchsortedlast(bin_edges, ψ), num_grid_points)
        if bin_idx > 0
            hist_counts[bin_idx] += w
        end
    end
    
    # Normalize to PDF
    total_weight = sum(hist_counts)
    pdf = total_weight > 0 ? hist_counts ./ total_weight : fill(1.0/num_grid_points, num_grid_points)
    
    # Compute CDF
    cdf = cumsum(pdf)
    cdf /= cdf[end]  # Ensure exact 1.0
    
    return grid, pdf, cdf
end

#?=========================================================================================
#? Configuration Utilities
#?=========================================================================================

"""
    update_config_dict!(config::Dict, updates::Dict)

Update configuration dictionary with new values.
Handles nested dictionaries properly.
"""
function update_config_dict!(config::Dict, updates::Dict)
    for (key, value) in updates
        if haskey(config, key) && config[key] isa Dict && value isa Dict
            update_config_dict!(config[key], value)
        else
            config[key] = value
        end
    end
    return config
end

"""
    save_config_to_yaml(config::Dict, filepath::String)

Save configuration dictionary to YAML file.
"""
function save_config_to_yaml(config::Dict, filepath::String)
    YAML.write_file(filepath, config)
end

"""
    validate_config(config::Dict)

Validate configuration dictionary structure.
Checks for required sections and basic parameter consistency.
"""
function validate_config(config::Dict)
    required_sections = ["ModelParameters", "ModelGrids"]
    
    for section in required_sections
        haskey(config, section) || throw(ArgumentError("Config missing required section: $section"))
    end
    
    # Basic parameter checks
    mp = config["ModelParameters"]
    mg = config["ModelGrids"]
    
    # Check for essential parameters
    essential_params = ["beta", "β", "delta", "δ", "b", "xi", "ξ"]
    param_found = any(haskey(mp, p) for p in essential_params)
    param_found || @warn "No essential economic parameters found in ModelParameters"
    
    # Check grid parameters
    grid_params = ["n_h", "n_psi", "n_ψ"]
    grid_found = any(haskey(mg, p) for p in grid_params)
    grid_found || @warn "No grid parameters found in ModelGrids"
    
    return true
end

"""
    fit_psi_distribution(data_path, data_col; 
                         weights_col=nothing, 
                         num_grid_points=100, 
                         boundary=(0.0, 1.0),
                         zero_threshold=1e-6)

Constructs a discretized two-part ("hurdle") distribution for ψ from data.
This model explicitly handles the large mass of observations at ψ=0.

The model consists of:
1. A point mass p₀ = P(ψ = 0).
2. A continuous Beta distribution for the non-zero part (ψ > 0).

Arguments:
- data_path: Path to CSV/DataFrame with empirical ψ data.
- data_col: Column name for ψ values.
- weights_col: Optional column for survey weights.
- num_grid_points: The number of points for the discretized output grid.
- boundary: The (min, max) bounds for the ψ variable.
- zero_threshold: Values of ψ below this are considered to be zero.

Returns:
- (grid, pdf, cdf): Discretized distribution ready for the model.
"""
function fit_psi_distribution(
                                data_path, data_col; 
                                weights_col=nothing, 
                                num_grid_points=100, 
                                boundary=(0.0, 1.0),
                                zero_threshold=1e-6
                            )

    # --- Step 1: Load and clean data ---
    if data_path isa AbstractString
        data = isempty(data_path) ? DataFrame() : CSV.read(data_path, DataFrame)
    elseif data_path isa DataFrame
        data = data_path
    else
        error("data_path must be String or DataFrame")
    end
    if nrow(data) == 0 || !(data_col in names(data))
        @warn "No valid ψ data found, using uniform distribution"
        grid = collect(range(boundary[1], boundary[2], length=num_grid_points))
        pdf = fill(1.0/num_grid_points, num_grid_points)
        return grid, pdf, cumsum(pdf)
    end
    
    ψ_values = data[!, data_col]
    weights = weights_col !== nothing ? data[!, weights_col] : ones(length(ψ_values))
    
    valid_idx = .!ismissing.(ψ_values) .& isfinite.(ψ_values)
    ψ_clean = ψ_values[valid_idx]
    w_clean = weights[valid_idx]

    if isempty(ψ_clean)
        @warn "No valid ψ data after cleaning, using uniform distribution"
        grid = collect(range(boundary[1], boundary[2], length=num_grid_points))
        pdf = fill(1.0/num_grid_points, num_grid_points)
        return grid, pdf, cumsum(pdf)
    end

    # --- Step 2: Calibrate the Two-Part Model ---
    
    # Part 1: Calculate the probability mass at zero, p₀
    is_zero = ψ_clean .<= zero_threshold
    total_weight = sum(w_clean)
    zero_weight = sum(w_clean[is_zero])
    p₀ = total_weight > 0 ? zero_weight / total_weight : 0.0
    
    println("INFO: Fitting a two-part hurdle model for ψ distribution.")
    println("  > Mass at ψ=0 (p₀): $(round(p₀ * 100, digits=2))%")

    # Part 2: Calibrate the Beta distribution on the NON-ZERO part
    non_zero_idx = .!is_zero
    ψ_positive = ψ_clean[non_zero_idx]
    w_positive = w_clean[non_zero_idx]

    local α_beta, β_beta # Parameters for the conditional Beta distribution
    if isempty(ψ_positive)
        @warn "No positive ψ values found. Conditional distribution is uniform."
        α_beta, β_beta = 1.0, 1.0
    else
        # Scale the positive data to the [0,1] interval for Beta fitting
        # Note: We assume the original boundary is [0, B]. We scale by B.
        ψ_scaled = ψ_positive ./ boundary[2]
        
        # Calculate weighted mean and variance using ProbabilityWeights
        w = pweights(w_positive)
        μ = mean(ψ_scaled, w)
        σ² = var(ψ_scaled, w, corrected=true)
        
        # Method of moments estimation for Beta(α, β)
        if σ² >= μ * (1 - μ) || μ <= 0 || μ >= 1
            @warn "Sample variance ($(round(σ², digits = 4))) is too large for mean ($(round(μ, digits = 4))) to be a valid Beta distribution. Falling back to uniform Beta(1,1)."
            α_beta, β_beta = 1.0, 1.0
        else
            # This formula is more stable than the one with ν
            common_term = (μ * (1 - μ) / σ²) - 1
            α_beta = μ * common_term
            β_beta = (1 - μ) * common_term
        end
    end
    println("  > Conditional Beta params (for ψ>0): α = $(round(α_beta, digits = 4)), β = $(round(β_beta,digits = 4))")

    # --- Step 3: Construct the Final Discretized PDF ---

    grid = collect(range(boundary[1], boundary[2], length=num_grid_points))
    pdf = zeros(num_grid_points)
    
    # Create the continuous distribution object for the non-zero part
    # This Beta is on [0,1], we need to scale its PDF to the [0, B] range
    dist_beta_scaled = Beta(α_beta, β_beta)

    # Evaluate the conditional PDF on the grid points > 0
    for i in 2:num_grid_points
        # Scale the grid point to [0,1] to evaluate the Beta PDF
        x_scaled = grid[i] / boundary[2]
        # The PDF value needs to be scaled back by the boundary
        pdf[i] = Distributions.pdf(dist_beta_scaled, x_scaled) / boundary[2]
    end

    # Combine the two parts of the model
    # The first grid point represents the mass at zero
    pdf[1] = p₀
    
    # The rest of the grid gets the remaining probability mass, (1 - p₀),
    # distributed according to the shape of the conditional Beta PDF.
    sum_conditional_pdf = sum(pdf[2:end])
    if sum_conditional_pdf > 0
        pdf[2:end] .*= (1 - p₀) / sum_conditional_pdf
    end

    # --- Step 4: Final Normalization and CDF ---
    total_mass = sum(pdf)
    if total_mass > 0
        pdf ./= total_mass # Final normalization to ensure it sums exactly to 1
    else
        @warn "Total mass of final PDF is zero, falling back to uniform."
        pdf = fill(1.0 / num_grid_points, num_grid_points)
    end
    
    cdf = cumsum(pdf)
    cdf ./= cdf[end] # Ensure CDF ends exactly at 1.0
    
    return grid, pdf, cdf
end