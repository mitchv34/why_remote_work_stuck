#==========================================================================================
# Model Utilities
# Description: Common utility functions, helpers, and tools used across the modular
#              structural estimation system. Provides consistent implementations for
#              frequent operations and reduces code duplication.
==========================================================================================#

include("ModelInterface.jl")

using Statistics, LinearAlgebra, Random, Dates, Printf
using YAML, CSV, DataFrames, JSON
using QuasiMonteCarlo
using Distributed, SharedArrays

# --- 1. Mathematical Utilities ---

"""
    safe_log(x::Real; min_value::Real = 1e-16)

Compute log with protection against zero/negative values.
"""
function safe_log(x::Real; min_value::Real = 1e-16)
    return log(max(x, min_value))
end

"""
    safe_exp(x::Real; max_value::Real = 700.0)

Compute exp with protection against overflow.
"""
function safe_exp(x::Real; max_value::Real = 700.0)
    return exp(min(x, max_value))
end

"""
    safe_divide(numerator::Real, denominator::Real; min_denominator::Real = 1e-16)

Safe division with protection against division by zero.
"""
function safe_divide(numerator::Real, denominator::Real; min_denominator::Real = 1e-16)
    return numerator / max(abs(denominator), min_denominator) * sign(denominator)
end

"""
    logit(p::Real)

Logit transformation with bounds checking.
"""
function logit(p::Real)
    p_bounded = clamp(p, 1e-16, 1 - 1e-16)
    return log(p_bounded / (1 - p_bounded))
end

"""
    inverse_logit(x::Real)

Inverse logit transformation.
"""
function inverse_logit(x::Real)
    return 1 / (1 + safe_exp(-x))
end

"""
    softmax(x::AbstractVector)

Numerically stable softmax computation.
"""
function softmax(x::AbstractVector)
    x_shifted = x .- maximum(x)
    exp_x = safe_exp.(x_shifted)
    return exp_x ./ sum(exp_x)
end

"""
    log_sum_exp(x::AbstractVector)

Numerically stable log-sum-exp computation.
"""
function log_sum_exp(x::AbstractVector)
    x_max = maximum(x)
    return x_max + log(sum(safe_exp.(x .- x_max)))
end

"""
    normalize_weights(weights::AbstractVector; tolerance::Real = 1e-12)

Normalize weights to sum to 1 with numerical stability.
"""
function normalize_weights(weights::AbstractVector; tolerance::Real = 1e-12)
    weights_positive = max.(weights, 0)
    weight_sum = sum(weights_positive)
    
    if weight_sum < tolerance
        return fill(1/length(weights), length(weights))
    end
    
    return weights_positive ./ weight_sum
end

"""
    compute_gini_coefficient(values::AbstractVector)

Compute Gini coefficient for inequality measurement.
"""
function compute_gini_coefficient(values::AbstractVector)
    n = length(values)
    if n <= 1
        return 0.0
    end
    
    sorted_values = sort(values)
    cumsum_values = cumsum(sorted_values)
    
    return (2 * sum((1:n) .* sorted_values) - (n + 1) * cumsum_values[end]) / (n * cumsum_values[end])
end

# --- 2. Numerical Integration and Differentiation ---

"""
    trapezoid_integration(f::Function, a::Real, b::Real; n::Int = 1000)

Numerical integration using trapezoidal rule.
"""
function trapezoid_integration(f::Function, a::Real, b::Real; n::Int = 1000)
    h = (b - a) / n
    x = range(a, b, length = n + 1)
    y = f.(x)
    
    return h * (sum(y) - 0.5 * (y[1] + y[end]))
end

"""
    simpson_integration(f::Function, a::Real, b::Real; n::Int = 1000)

Numerical integration using Simpson's rule.
"""
function simpson_integration(f::Function, a::Real, b::Real; n::Int = 1000)
    if n % 2 != 0
        n += 1  # Ensure even number of intervals
    end
    
    h = (b - a) / n
    x = range(a, b, length = n + 1)
    y = f.(x)
    
    # Simpson's rule: h/3 * [y0 + 4*y1 + 2*y2 + 4*y3 + ... + 4*yn-1 + yn]
    weights = vcat([1], cycle([4, 2], n÷2 - 1), [4, 1])
    
    return h / 3 * sum(weights .* y)
end

"""
    finite_difference_gradient(f::Function, x::AbstractVector; h::Real = 1e-8)

Compute gradient using finite differences.
"""
function finite_difference_gradient(f::Function, x::AbstractVector; h::Real = 1e-8)
    n = length(x)
    grad = zeros(n)
    
    for i in 1:n
        x_plus = copy(x)
        x_minus = copy(x)
        x_plus[i] += h
        x_minus[i] -= h
        
        grad[i] = (f(x_plus) - f(x_minus)) / (2 * h)
    end
    
    return grad
end

"""
    finite_difference_hessian(f::Function, x::AbstractVector; h::Real = 1e-5)

Compute Hessian using finite differences.
"""
function finite_difference_hessian(f::Function, x::AbstractVector; h::Real = 1e-5)
    n = length(x)
    hess = zeros(n, n)
    
    # Diagonal elements
    for i in 1:n
        x_plus = copy(x)
        x_minus = copy(x)
        x_plus[i] += h
        x_minus[i] -= h
        
        hess[i, i] = (f(x_plus) - 2*f(x) + f(x_minus)) / h^2
    end
    
    # Off-diagonal elements
    for i in 1:n
        for j in (i+1):n
            x_pp = copy(x)
            x_pm = copy(x)
            x_mp = copy(x)
            x_mm = copy(x)
            
            x_pp[i] += h; x_pp[j] += h
            x_pm[i] += h; x_pm[j] -= h
            x_mp[i] -= h; x_mp[j] += h
            x_mm[i] -= h; x_mm[j] -= h
            
            hess[i, j] = (f(x_pp) - f(x_pm) - f(x_mp) + f(x_mm)) / (4 * h^2)
            hess[j, i] = hess[i, j]  # Symmetry
        end
    end
    
    return hess
end

# --- 3. Random Number Generation and Sampling ---

"""
    set_global_seed!(seed::Int)

Set random seed for reproducibility across all random number generators.
"""
function set_global_seed!(seed::Int)
    Random.seed!(seed)
    
    # Set seed for distributed workers if available
    if nworkers() > 1
        @everywhere Random.seed!($seed + myid())
    end
    
    @info "Global random seed set to $seed"
end

"""
    sample_uniform_hypercube(n_samples::Int, dimensions::Int)

Sample points uniformly from unit hypercube.
"""
function sample_uniform_hypercube(n_samples::Int, dimensions::Int)
    return rand(n_samples, dimensions)
end

"""
    sample_latin_hypercube(n_samples::Int, dimensions::Int)

Sample points using Latin Hypercube Sampling for better space coverage.
"""
function sample_latin_hypercube(n_samples::Int, dimensions::Int)
    # Create Latin hypercube design
    lhs = zeros(n_samples, dimensions)
    
    for j in 1:dimensions
        perm = randperm(n_samples)
        for i in 1:n_samples
            lhs[i, j] = (perm[i] - rand()) / n_samples
        end
    end
    
    return lhs
end

"""
    sample_sobol_sequence(n_samples::Int, dimensions::Int)

Sample points using Sobol sequence (requires external package for full implementation).
Returns an n_samples × dimensions matrix with values in [0,1].
"""
function sample_sobol_sequence(n_samples::Int, dimensions::Int; skip::Int=0, scramble::Bool=true)
    # QuasiMonteCarlo.sample returns a dimensions × n_samples matrix; transpose to n_samples × dimensions
    pts = QuasiMonteCarlo.sample(dimensions, n_samples; sampler=QuasiMonteCarlo.SobolSample(), skip=skip, scramble=scramble)
    return permutedims(pts)  # n_samples × dimensions
end

"""
    bootstrap_sample(data::AbstractVector, n_bootstrap::Int = 1000)

Generate bootstrap samples from data.
"""
function bootstrap_sample(data::AbstractVector, n_bootstrap::Int = 1000)
    n = length(data)
    bootstrap_samples = Matrix{eltype(data)}(undef, n, n_bootstrap)
    
    for i in 1:n_bootstrap
        indices = rand(1:n, n)
        bootstrap_samples[:, i] = data[indices]
    end
    
    return bootstrap_samples
end

# --- 4. Data Validation and Cleaning ---

"""
    is_finite_and_real(x)

Check if value is finite and real (not NaN, Inf, or complex).
"""
function is_finite_and_real(x)
    return isfinite(x) && isreal(x)
end

"""
    clean_numeric_vector(x::AbstractVector; replace_inf::Bool = true, replace_nan::Bool = true, 
                        inf_replacement::Real = 0.0, nan_replacement::Real = 0.0)

Clean numeric vector by replacing invalid values.
"""
function clean_numeric_vector(x::AbstractVector; 
                             replace_inf::Bool = true, 
                             replace_nan::Bool = true,
                             inf_replacement::Real = 0.0, 
                             nan_replacement::Real = 0.0)
    cleaned = copy(x)
    
    if replace_nan
        cleaned[isnan.(cleaned)] .= nan_replacement
    end
    
    if replace_inf
        cleaned[isinf.(cleaned)] .= inf_replacement
    end
    
    return cleaned
end

"""
    detect_outliers(x::AbstractVector; method::Symbol = :iqr, threshold::Real = 1.5)

Detect outliers using various methods.
"""
function detect_outliers(x::AbstractVector; method::Symbol = :iqr, threshold::Real = 1.5)
    if method == :iqr
        q1, q3 = quantile(x, [0.25, 0.75])
        iqr = q3 - q1
        lower_bound = q1 - threshold * iqr
        upper_bound = q3 + threshold * iqr
        return (x .< lower_bound) .| (x .> upper_bound)
        
    elseif method == :zscore
        μ = mean(x)
        σ = std(x)
        z_scores = abs.(x .- μ) ./ σ
        return z_scores .> threshold
        
    elseif method == :modified_zscore
        median_x = median(x)
        mad_x = median(abs.(x .- median_x))
        modified_z_scores = 0.6745 * (x .- median_x) ./ mad_x
        return abs.(modified_z_scores) .> threshold
        
    else
        error("Unknown outlier detection method: $method")
    end
end

"""
    winsorize(x::AbstractVector; lower_percentile::Real = 0.05, upper_percentile::Real = 0.95)

Winsorize vector by capping extreme values at specified percentiles.
"""
function winsorize(x::AbstractVector; lower_percentile::Real = 0.05, upper_percentile::Real = 0.95)
    lower_bound, upper_bound = quantile(x, [lower_percentile, upper_percentile])
    return clamp.(x, lower_bound, upper_bound)
end

# --- 5. File I/O and Serialization ---

"""
    safe_save_csv(df::DataFrame, filepath::String; backup::Bool = true)

Safely save DataFrame to CSV with optional backup.
"""
function safe_save_csv(df::DataFrame, filepath::String; backup::Bool = true)
    # Create backup if file exists
    if backup && isfile(filepath)
        backup_path = filepath * ".backup." * Dates.format(now(), "yyyymmdd_HHMMSS")
        cp(filepath, backup_path)
        @info "Created backup: $backup_path"
    end
    
    # Ensure directory exists
    mkpath(dirname(filepath))
    
    # Save with error handling
    try
        CSV.write(filepath, df)
        @info "Successfully saved CSV: $filepath"
        return true
    catch e
        @error "Failed to save CSV: $e"
        return false
    end
end

"""
    safe_load_csv(filepath::String; required_columns::Vector{String} = String[])

Safely load CSV with validation.
"""
function safe_load_csv(filepath::String; required_columns::Vector{String} = String[])
    if !isfile(filepath)
        error("File not found: $filepath")
    end
    
    try
        df = CSV.read(filepath, DataFrame)
        
        # Check required columns
        missing_columns = setdiff(required_columns, names(df))
        if !isempty(missing_columns)
            error("Missing required columns: $missing_columns")
        end
        
        @info "Successfully loaded CSV: $filepath ($(nrow(df)) rows, $(ncol(df)) columns)"
        return df
        
    catch e
        error("Failed to load CSV: $e")
    end
end

"""
    save_yaml_with_validation(data::Dict, filepath::String; validate_keys::Vector{String} = String[])

Save YAML file with key validation.
"""
function save_yaml_with_validation(data::Dict, filepath::String; validate_keys::Vector{String} = String[])
    # Validate required keys
    missing_keys = setdiff(validate_keys, keys(data))
    if !isempty(missing_keys)
        error("Missing required keys in data: $missing_keys")
    end
    
    # Ensure directory exists
    mkpath(dirname(filepath))
    
    try
        YAML.write_file(filepath, data)
        @info "Successfully saved YAML: $filepath"
        return true
    catch e
        @error "Failed to save YAML: $e"
        return false
    end
end

"""
    load_yaml_with_defaults(filepath::String, defaults::Dict)

Load YAML file with default values for missing keys.
"""
function load_yaml_with_defaults(filepath::String, defaults::Dict)
    if !isfile(filepath)
        @warn "File not found: $filepath, using defaults"
        return copy(defaults)
    end
    
    try
        data = YAML.load_file(filepath)
        
        # Merge with defaults
        result = copy(defaults)
        for (key, value) in data
            result[key] = value
        end
        
        @info "Successfully loaded YAML: $filepath"
        return result
        
    catch e
        @warn "Failed to load YAML: $e, using defaults"
        return copy(defaults)
    end
end

# --- 6. Performance Monitoring ---

"""
    @timed_execution expr

Macro to time execution and log results.
"""
macro timed_execution(expr)
    quote
        start_time = time()
        result = $(esc(expr))
        elapsed = time() - start_time
        @info "Execution completed in $(round(elapsed, digits=3)) seconds"
        result
    end
end

"""
    MemoryMonitor

Simple memory usage monitor.
"""
mutable struct MemoryMonitor
    initial_memory::Int
    peak_memory::Int
    current_memory::Int
    
    function MemoryMonitor()
        initial = Sys.total_memory() - Sys.free_memory()
        new(initial, initial, initial)
    end
end

"""
    update_memory_monitor!(monitor::MemoryMonitor)

Update memory monitor with current usage.
"""
function update_memory_monitor!(monitor::MemoryMonitor)
    current = Sys.total_memory() - Sys.free_memory()
    monitor.current_memory = current
    monitor.peak_memory = max(monitor.peak_memory, current)
    return monitor
end

"""
    get_memory_usage(monitor::MemoryMonitor)

Get memory usage statistics in MB.
"""
function get_memory_usage(monitor::MemoryMonitor)
    return Dict(
        "initial_mb" => monitor.initial_memory / 1_000_000,
        "current_mb" => monitor.current_memory / 1_000_000,
        "peak_mb" => monitor.peak_memory / 1_000_000,
        "delta_mb" => (monitor.current_memory - monitor.initial_memory) / 1_000_000
    )
end

# --- 7. Parallel Computing Utilities ---

"""
    distribute_work(work_items::AbstractVector, n_workers::Int = nworkers())

Distribute work items across available workers.
"""
function distribute_work(work_items::AbstractVector, n_workers::Int = nworkers())
    n_items = length(work_items)
    work_per_worker = div(n_items, n_workers)
    remainder = n_items % n_workers
    
    distributions = Vector{Vector{Int}}()
    start_idx = 1
    
    for i in 1:n_workers
        # Give extra work to first 'remainder' workers
        work_size = work_per_worker + (i <= remainder ? 1 : 0)
        end_idx = start_idx + work_size - 1
        
        if start_idx <= n_items
            push!(distributions, collect(start_idx:min(end_idx, n_items)))
            start_idx = end_idx + 1
        else
            push!(distributions, Int[])
        end
    end
    
    return distributions
end

"""
    parallel_map_with_progress(f::Function, items::AbstractVector; progress_freq::Int = 10)

Parallel map with progress reporting.
"""
function parallel_map_with_progress(f::Function, items::AbstractVector; progress_freq::Int = 10)
    n_items = length(items)
    results = Vector{Any}(undef, n_items)
    
    if nworkers() == 1
        # Serial execution with progress
        for (i, item) in enumerate(items)
            results[i] = f(item)
            if i % progress_freq == 0
                @info "Progress: $i/$n_items ($(round(100*i/n_items, digits=1))%)"
            end
        end
    else
        # Parallel execution
        @info "Starting parallel execution with $(nworkers()) workers"
        results = pmap(f, items)
        @info "Parallel execution completed"
    end
    
    return results
end

# --- 8. Configuration Utilities ---

"""
    merge_configurations(base_config::Dict, override_config::Dict)

Recursively merge configuration dictionaries.
"""
function merge_configurations(base_config::Dict, override_config::Dict)
    result = copy(base_config)
    
    for (key, value) in override_config
        if haskey(result, key) && isa(result[key], Dict) && isa(value, Dict)
            result[key] = merge_configurations(result[key], value)
        else
            result[key] = value
        end
    end
    
    return result
end

"""
    validate_parameter_bounds(params::Dict, bounds::Dict{String, Tuple{Real, Real}})

Validate that parameters are within specified bounds.
"""
function validate_parameter_bounds(params::Dict, bounds::Dict{String, Tuple{Real, Real}})
    violations = String[]
    
    for (param, value) in params
        if haskey(bounds, param)
            min_val, max_val = bounds[param]
            if value < min_val || value > max_val
                push!(violations, "$param = $value (bounds: [$min_val, $max_val])")
            end
        end
    end
    
    return violations
end

"""
    clip_parameters_to_bounds(params::Dict, bounds::Dict{String, Tuple{Real, Real}})

Clip parameters to specified bounds.
"""
function clip_parameters_to_bounds(params::Dict, bounds::Dict{String, Tuple{Real, Real}})
    clipped_params = copy(params)
    
    for (param, value) in params
        if haskey(bounds, param)
            min_val, max_val = bounds[param]
            clipped_params[param] = clamp(value, min_val, max_val)
        end
    end
    
    return clipped_params
end

# --- 9. String and Format Utilities ---

"""
    format_duration(seconds::Real)

Format duration in human-readable format.
"""
function format_duration(seconds::Real)
    if seconds < 60
        return @sprintf("%.1f seconds", seconds)
    elseif seconds < 3600
        minutes = div(seconds, 60)
        secs = seconds % 60
        return @sprintf("%d minutes, %.1f seconds", minutes, secs)
    else
        hours = div(seconds, 3600)
        minutes = div(seconds % 3600, 60)
        secs = seconds % 60
        return @sprintf("%d hours, %d minutes, %.1f seconds", hours, minutes, secs)
    end
end

"""
    format_number(x::Real; significant_digits::Int = 3)

Format number with specified significant digits.
"""
function format_number(x::Real; significant_digits::Int = 3)
    if x == 0
        return "0.0"
    end
    
    magnitude = floor(log10(abs(x)))
    scaled = x / 10^magnitude
    
    if magnitude >= -2 && magnitude <= 4
        # Use fixed-point notation
        decimal_places = max(0, significant_digits - Int(magnitude) - 1)
        return @sprintf("%.*f", decimal_places, x)
    else
        # Use scientific notation
        return @sprintf("%.*e", significant_digits - 1, x)
    end
end

"""
    create_summary_table(data::Dict; title::String = "Summary")

Create formatted summary table from dictionary.
"""
function create_summary_table(data::Dict; title::String = "Summary")
    println("\n" * "="^50)
    println(title)
    println("="^50)
    
    max_key_length = maximum(length.(string.(keys(data))))
    
    for (key, value) in sort(collect(data))
        key_str = rpad(string(key), max_key_length)
        if isa(value, Real)
            value_str = format_number(value)
        else
            value_str = string(value)
        end
        println("$key_str : $value_str")
    end
    
    println("="^50)
end

# --- 10. Error Recovery Utilities ---

"""
    with_retry(f::Function, max_attempts::Int = 3; delay::Real = 1.0, backoff_factor::Real = 2.0)

Execute function with retry logic and exponential backoff.
"""
function with_retry(f::Function, max_attempts::Int = 3; delay::Real = 1.0, backoff_factor::Real = 2.0)
    for attempt in 1:max_attempts
        try
            return f()
        catch e
            if attempt == max_attempts
                @error "Function failed after $max_attempts attempts: $e"
                rethrow(e)
            else
                @warn "Attempt $attempt failed: $e. Retrying in $(delay) seconds..."
                sleep(delay)
                delay *= backoff_factor
            end
        end
    end
end

"""
    safe_execute(f::Function, default_value; error_message::String = "Execution failed")

Execute function with error handling and default return value.
"""
function safe_execute(f::Function, default_value; error_message::String = "Execution failed")
    try
        return f()
    catch e
        @warn "$error_message: $e"
        return default_value
    end
end

# --- 11. Testing and Validation Utilities ---

"""
    create_test_parameters(bounds::Dict{String, Tuple{Real, Real}}; n_sets::Int = 10)

Create test parameter sets for validation.
"""
function create_test_parameters(bounds::Dict{String, Tuple{Real, Real}}; n_sets::Int = 10)
    param_names = collect(keys(bounds))
    n_params = length(param_names)
    
    test_sets = Vector{Dict{String, Float64}}()
    
    # Include boundary cases
    for param in param_names
        min_val, max_val = bounds[param]
        
        # Minimum value case
        test_params = Dict{String, Float64}()
        for p in param_names
            if p == param
                test_params[p] = min_val
            else
                p_min, p_max = bounds[p]
                test_params[p] = (p_min + p_max) / 2
            end
        end
        push!(test_sets, test_params)
        
        # Maximum value case
        test_params = Dict{String, Float64}()
        for p in param_names
            if p == param
                test_params[p] = max_val
            else
                p_min, p_max = bounds[p]
                test_params[p] = (p_min + p_max) / 2
            end
        end
        push!(test_sets, test_params)
    end
    
    # Random cases
    for _ in 1:(n_sets - 2*length(param_names))
        test_params = Dict{String, Float64}()
        for param in param_names
            min_val, max_val = bounds[param]
            test_params[param] = min_val + rand() * (max_val - min_val)
        end
        push!(test_sets, test_params)
    end
    
    return test_sets[1:min(n_sets, length(test_sets))]
end

"""
    run_component_tests(component::AbstractModelComponent; verbose::Bool = true)

Run standard tests on a model component.
"""
function run_component_tests(component::AbstractModelComponent; verbose::Bool = true)
    test_results = Dict{String, Bool}()
    
    if verbose
        println("🧪 Testing component: $(typeof(component))")
    end
    
    # Test initialization
    try
        # This would need appropriate configuration for each component type
        # test_results["initialization"] = true
        if verbose
            println("  ✅ Initialization test (placeholder)")
        end
    catch e
        test_results["initialization"] = false
        if verbose
            println("  ❌ Initialization test failed: $e")
        end
    end
    
    # Test validation
    try
        validation_result = validate(component)
        test_results["validation"] = validation_result.is_valid
        if verbose
            status = validation_result.is_valid ? "✅" : "❌"
            println("  $status Validation test")
        end
    catch e
        test_results["validation"] = false
        if verbose
            println("  ❌ Validation test failed: $e")
        end
    end
    
    # Test status reporting
    try
        status_info = status(component)
        test_results["status"] = true
        if verbose
            println("  ✅ Status reporting test")
        end
    catch e
        test_results["status"] = false
        if verbose
            println("  ❌ Status reporting test failed: $e")
        end
    end
    
    if verbose
        success_rate = mean(values(test_results))
        println("  📊 Test success rate: $(round(100*success_rate, digits=1))%")
    end
    
    return test_results
end
