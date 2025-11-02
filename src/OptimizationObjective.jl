# module OptimizationObjective

"""
Optimization.jl-compatible objective that mirrors the logic of
`evaluate_objective_function(params::Dict{String,Float64})` from `mpi_old.jl`,
but conforms to the `f(u, p) -> scalar` interface required by Optimization.jl.

This optimized version accepts pre-computed model configurations and simulation
scaffolding dataframe to avoid repeated I/O and initialization overhead.

Usage:
    using Optimization, OptimizationOptimJL
    using .OptimizationObjective: optimization_objective

    # Pre-compute configurations and simulation scaffolding
    prim_base, res_base = Main.initializeModel(config_path)
    sim_df_scaffold = try 
        using Arrow; Arrow.Table(SIM_DATA_PATH) |> DataFrame 
    catch; nothing end
    
    param_names = ["alpha", "beta", "gamma"]
    p = (
        param_names      = param_names,
        model_config     = (prim_base, res_base),    # Pre-computed model config
        solver_config    = config_path,              # Solver configuration path
        target_moments   = TARGET_MOMENTS,           # Target moments dict
        sim_df_scaffold  = sim_df_scaffold,          # Pre-loaded simulation dataframe
        sim_data_path    = SIM_DATA_PATH,            # Fallback path if scaffold fails
        weighting_matrix = WEIGHTING_MATRIX,         # Optional weighting matrix
        moment_order     = MOMENT_ORDER              # Optional moment ordering
    )
    x0 = [0.2, 0.5, 1.0]
    prob = OptimizationProblem(optimization_objective, x0, p)
    sol = solve(prob, NelderMead(); maxiters=200)
"""

using Dates
using Distributed
using Suppressor
using DataFrames

export optimization_objective

# Helper function for consistent penalty returns
function _penalty_return(penalty, target_moments, return_moments, return_simulated_data)
    if return_simulated_data && return_moments
        nan_moments = Dict(k => NaN for k in keys(target_moments))
        empty_df = DataFrame()
        return penalty, nan_moments, empty_df
    elseif return_simulated_data && return_moments
                nan_moments = Dict(k => NaN for k in keys(target_moments))
                empty_df = DataFrame()
                return penalty, nan_moments, empty_df
            elseif return_moments
        nan_moments = Dict(k => NaN for k in keys(target_moments))
        return penalty, nan_moments
    else
        return penalty
    end
end

# ============================================================================
# EXPERIMENTAL: Key Moment Range Constraint
# Uncomment the block below (search for "EXPERIMENTAL BLOCK") to enforce
# that mean_psi, mean_alpha, and inperson_share must be within a percentage
# tolerance of their target values. If violated, a large penalty is returned.
# ============================================================================
const KEY_MOMENT_TOLERANCE = 0.10  # 10% tolerance (0.10 = 10%)
const KEY_MOMENT_PENALTY = 12.0e12  # Large penalty for out-of-range key moments
# ============================================================================

function optimization_objective(u::AbstractVector, p; return_moments::Bool = false, return_simulated_data::Bool = false)
    # Build parameter dict expected by the original function
    @assert haskey(p, :param_names) "p.param_names missing"
    @assert haskey(p, :model_config) "p.model_config missing"
    @assert haskey(p, :target_moments) "p.target_moments missing"
    @assert haskey(p, :sim_df_scaffold) || haskey(p, :sim_data_path) "Neither p.sim_df_scaffold nor p.sim_data_path provided"
    
    params = Dict{String, Float64}(zip(string.(p.param_names), Float64.(u)))
    
    # Extract pre-computed components from context
    prim_base, res_base = p.model_config
    target_moments = p.target_moments
    sim_df_scaffold = get(p, :sim_df_scaffold, nothing)
    sim_data_path = get(p, :sim_data_path, nothing)
    solver_config = get(p, :solver_config, nothing)
    weighting_matrix = get(p, :weighting_matrix, nothing)
    moment_order = get(p, :moment_order, Symbol[])
    # Optional: fixed economic-scale parameters to merge into evaluation
    fixed_params = get(p, :fixed_params, Dict{Symbol,Float64}())

    verbose = get(ENV, "VERBOSE_EVAL", "0") == "1"
    detailed = get(ENV, "DETAILED_VERBOSE_EVAL", "0") == "1"
    silent_errors = get(ENV, "SILENCE_OPT_ERRORS", "0") == "1"  # default: show noisy error prints
        
    if verbose
        wid = try myid() catch; 1 end
        @info "Starting evaluation with params: $params | worker $(wid) pid $(getpid())"
    end

    # Convert string keys to symbols for model compatibility
    symbol_params = Dict(Symbol(k) => v for (k, v) in params)
    # Only re-parameterize the variables that are actually in the optimization vector
    # Fixed (economic-scale) params provided via p.fixed_params should not be transformed
    raw_keys = Set(Symbol.(get(p, :param_names, String[])))

    # Apply explicit transforms conditionally for optimizable params only.
    # Only touch parameters that are actually being estimated (in raw_keys).

    # aₕ > 0 via exp, and bₕ > 0 via exp(bₕ + aₕ)
    # Note: These must be done together since bₕ depends on transformed aₕ
    if :aₕ in raw_keys && haskey(symbol_params, :aₕ)
        x_ah = symbol_params[:aₕ]
        ah_transformed = exp(x_ah)
        symbol_params[:aₕ] = ah_transformed
        
        # If bₕ is also being optimized, apply the coupled transformation
        if :bₕ in raw_keys && haskey(symbol_params, :bₕ)
            x_bh = symbol_params[:bₕ]
            symbol_params[:bₕ] = exp(x_bh + x_ah)  # exp(bₕ + aₕ) using raw aₕ
        end
    elseif :bₕ in raw_keys && haskey(symbol_params, :bₕ)
        # If only bₕ is being optimized (aₕ is fixed), just apply exp
        x_bh = symbol_params[:bₕ]
        symbol_params[:bₕ] = exp(x_bh)
    end

    # ψ₀ > 0 via exp
    if :ψ₀ in raw_keys && haskey(symbol_params, :ψ₀)
        x = symbol_params[:ψ₀]
        symbol_params[:ψ₀] = exp(x)
    end

    # ϕ > 0 via exp
    if :ϕ in raw_keys && haskey(symbol_params, :ϕ)
        x = symbol_params[:ϕ]
        symbol_params[:ϕ] = exp(x)
    end

    # ν > 0 via exp
    if :ν in raw_keys && haskey(symbol_params, :ν)
        x = symbol_params[:ν]
        symbol_params[:ν] = exp(x)
    end

    # c₀ handling (DEPRECATED - replaced with μ_z in LogNormal model)
    # Old Gumbel model used c₀ as amenity scale
    # New LogNormal model: taste shocks z ~ LogNormal(μ_z, σ_z) scale amenity directly
    if :c₀ in raw_keys && haskey(symbol_params, :c₀)
        @warn "c₀ parameter deprecated in LogNormal model. Mapping to μ_z"
        # Map c₀ to μ_z: if c₀ was a scale, μ_z = log(c₀) preserves order of magnitude
        symbol_params[:μ_z] = log(max(exp(symbol_params[:c₀]), 1e-6))
        delete!(symbol_params, :c₀)
    end
    
    # μ_z: LogNormal location parameter (no transformation needed)
    # Controls the mean of taste distribution → controls mean_alpha
    # Can be any real number, typical range [-5, 5]
    if :μ_z in raw_keys && haskey(symbol_params, :μ_z)
        # No transformation - μ_z is already in economic scale
    end

    # σ_z > 0 via exp (NEW: LogNormal dispersion parameter)
    if :σ_z in raw_keys && haskey(symbol_params, :σ_z)
        x = symbol_params[:σ_z]
        symbol_params[:σ_z] = exp(x)
    end

    # μ > 1 via 1 + exp
    if :μ in raw_keys && haskey(symbol_params, :μ)
        x = symbol_params[:μ]
        symbol_params[:μ] = 1 + exp(x)
    end

    # ρ < 1 via 1 - exp (can be negative depending on raw bounds)
    if :ρ in raw_keys && haskey(symbol_params, :ρ)
        x = symbol_params[:ρ]
        symbol_params[:ρ] = 1 - exp(x)
    end

    # χ left in raw space unless specified otherwise in bounds/config

    # Merge in fixed economic-scale parameters (these are NOT transformed here)
    if !isempty(fixed_params)
        for (k, v) in fixed_params
            symbol_params[k] = v
        end
    end

    # Validate parameters before using them in the model
    # Check for NaN, Inf, or other problematic values
    for (param, value) in symbol_params
        if !isfinite(value)
            verbose && @warn "Parameter $param has non-finite value: $value"
            penalty = 9e10  # Large penalty for invalid parameters
            if return_simulated_data && return_moments
                nan_moments = Dict(k => NaN for k in keys(target_moments))
                empty_df = DataFrame()
                return penalty, nan_moments, empty_df
            elseif return_moments
                nan_moments = Dict(k => NaN for k in keys(target_moments))
                return penalty, nan_moments
            else
                return penalty
            end
        end
    end
        
    # Additional parameter-specific validation
    # These checks prevent the model from getting into invalid states
    
    # Validate σ_z for LogNormal distribution
    if haskey(symbol_params, :σ_z) && symbol_params[:σ_z] <= 0.0
        verbose && @warn "σ_z parameter must be > 0.0 for LogNormal distribution, got $(symbol_params[:σ_z])"
        penalty = 9.5e10
        if return_simulated_data && return_moments
                nan_moments = Dict(k => NaN for k in keys(target_moments))
                empty_df = DataFrame()
                return penalty, nan_moments, empty_df
            elseif return_moments
            nan_moments = Dict(k => NaN for k in keys(target_moments))
            return penalty, nan_moments
        else
            return penalty
        end
    end
    
    if haskey(symbol_params, :μ) && symbol_params[:μ] <= 1.0
        verbose && @warn "μ parameter must be > 1.0 for Fréchet distribution, got $(symbol_params[:μ])"
        penalty = 9.5e10
        if return_simulated_data && return_moments
                nan_moments = Dict(k => NaN for k in keys(target_moments))
                empty_df = DataFrame()
                return penalty, nan_moments, empty_df
            elseif return_moments
            nan_moments = Dict(k => NaN for k in keys(target_moments))
            return penalty, nan_moments
        else
            return penalty
        end
    end


    if haskey(symbol_params, :aₕ) && symbol_params[:aₕ] <= 0.0
        # verbose && @warn "aₕ parameter must be > 0.0 for Beta distribution, got $(symbol_params[:aₕ])"
        if !silent_errors
            println("aₕ parameter must be > 0.0 for Beta distribution, got $(symbol_params[:aₕ])")
        end
        penalty = 9.5e10
        if return_simulated_data && return_moments
                nan_moments = Dict(k => NaN for k in keys(target_moments))
                empty_df = DataFrame()
                return penalty, nan_moments, empty_df
            elseif return_moments
            nan_moments = Dict(k => NaN for k in keys(target_moments))
            return penalty, nan_moments
        else
            return penalty
        end
    end
        
    if haskey(symbol_params, :bₕ) && symbol_params[:bₕ] <= 0.0
        # verbose && @warn "bₕ parameter must be > 0.0 for Beta distribution, got $(symbol_params[:bₕ])"
        if !silent_errors
            println("bₕ parameter must be > 0.0 for Beta distribution, got $(symbol_params[:bₕ])")
        end
        penalty = 9.5e10
        if return_simulated_data && return_moments
                nan_moments = Dict(k => NaN for k in keys(target_moments))
                empty_df = DataFrame()
                return penalty, nan_moments, empty_df
            elseif return_moments
            nan_moments = Dict(k => NaN for k in keys(target_moments))
            return penalty, nan_moments
        else
            return penalty
        end
    end
    
    # Validate μ_z (no constraints, can be any real number)
    # μ_z controls location of LogNormal taste distribution
    
    if haskey(symbol_params, :c₀)
        # This shouldn't happen if migration worked, but check anyway
        if !silent_errors
            @warn "c₀ still in parameters after transformation. Using LogNormal model with μ_z instead."
        end
    end

    # Update primitives with new parameters (no file I/O needed)
    # Wrap in try-catch to handle validation errors gracefully
    prim_new, res_new = try
        Main.update_primitives_results(prim_base, res_base, symbol_params)
    catch e
        if !silent_errors
            println("UPDATE_PRIMITIVES ERROR on worker $(try myid() catch; 1 end): $e")
            flush(stdout)
        end
        penalty = 9e10  # Large penalty for parameter update failures
        if return_simulated_data && return_moments
                nan_moments = Dict(k => NaN for k in keys(target_moments))
                empty_df = DataFrame()
                return penalty, nan_moments, empty_df
            elseif return_moments
            nan_moments = Dict(k => NaN for k in keys(target_moments))
            return penalty, nan_moments
        else
            return penalty
        end
    end

    # Solve model with suppressed output (with fallback for I/O redirection failures)
    convergence_status = if Base.find_package("Suppressor") !== nothing
        try
            @suppress Main.solve_model(prim_new, res_new; config=solver_config)
        catch e
            if isa(e, SystemError) && (e.errnum == 9 || e.errnum == 24)  # EBADF or EMFILE
                # Fallback to unsuppressed output if I/O redirection fails
                verbose && @warn "I/O suppression failed ($(e.errnum)), using unsuppressed output"
                Main.solve_model(prim_new, res_new; config=solver_config)
            else
                rethrow(e)
            end
        end
    else
        Main.solve_model(prim_new, res_new; config=solver_config)
    end

    if convergence_status != :converged
        penalty = 8e10  # Penalty: Model solver non-convergence
        if return_simulated_data && return_moments
                nan_moments = Dict(k => NaN for k in keys(target_moments))
                empty_df = DataFrame()
                return penalty, nan_moments, empty_df
            elseif return_moments
            nan_moments = Dict(k => NaN for k in keys(target_moments))
            return penalty, nan_moments
        else
            return penalty
        end
    end

    # Compute simulation moments using pre-loaded scaffold dataframe or path fallback
    moment_keys = Vector{Symbol}(collect(keys(target_moments)))
    local model_moments
    local sim_df  # Track simulated data for optional return
    try
        if verbose
            if sim_df_scaffold !== nothing
                @info "[simulation-only] Using pre-loaded simulation scaffold dataframe"
            else
                @info "[simulation-only] Using path-based simulation loading (fallback)"
            end
        end
        
        # Use pre-loaded dataframe if available, otherwise fallback to path-based loading
        sim_data_input = sim_df_scaffold !== nothing ? sim_df_scaffold : sim_data_path
        
        if sim_data_input === nothing
            @warn "No simulation data available (neither scaffold nor path)"
            penalty = 6e9
            if return_simulated_data && return_moments
                nan_moments = Dict(k => NaN for k in keys(target_moments))
                empty_df = DataFrame()
                return penalty, nan_moments, empty_df
            elseif return_moments
                nan_moments = Dict(k => NaN for k in keys(target_moments))
                return penalty, nan_moments
            else
                return penalty
            end
        end
        
        if Base.find_package("Suppressor") !== nothing
            try
                @suppress begin
                    sim_df = Main.simulate_model_data(prim_new, res_new, sim_data_input)
                    model_moments = Main.compute_model_moments_from_simulation(prim_new, res_new, sim_df; include_moments=moment_keys)
                end
            catch suppress_error
                if isa(suppress_error, SystemError) && (suppress_error.errnum == 9 || suppress_error.errnum == 24)  # EBADF or EMFILE
                    # Fallback to unsuppressed output if I/O redirection fails
                    verbose && @warn "I/O suppression failed during simulation ($(suppress_error.errnum)), using unsuppressed output"
                    sim_df = Main.simulate_model_data(prim_new, res_new, sim_data_input)
                    model_moments = Main.compute_model_moments_from_simulation(prim_new, res_new, sim_df; include_moments=moment_keys)
                else
                    # Always show simulation errors for debugging
                    println("SIMULATION ERROR on worker $(try myid() catch; 1 end): $suppress_error")
                    if isa(suppress_error, CompositeException)
                        for (i, exc) in enumerate(suppress_error.exceptions)
                            println("  Exception $i: ", exc)
                            if hasproperty(exc, :task)
                                t = exc.task
                                println("    Task state: ", t.state)
                                if hasproperty(t, :result)
                                    println("    Task result: ", t.result)
                                end
                            end
                        end
                    end
                    flush(stdout)
                    penalty = 5e9
                    if return_simulated_data && return_moments
                nan_moments = Dict(k => NaN for k in keys(target_moments))
                empty_df = DataFrame()
                return penalty, nan_moments, empty_df
            elseif return_moments
                        nan_moments = Dict(k => NaN for k in keys(target_moments))
                        return penalty, nan_moments
                    else
                        return penalty
                    end
                end
            end
        else
            sim_df = Main.simulate_model_data(prim_new, res_new, sim_data_input)
            model_moments = Main.compute_model_moments_from_simulation(prim_new, res_new, sim_df; include_moments=moment_keys)
        end

        # Early degeneracy penalty check
        degenerate = false
        if isdefined(Main, :SENTINEL_MOMENT)
            sentinel_val = Main.SENTINEL_MOMENT
            for k in (:diff_logwage_inperson_remote, :wage_alpha, :wage_alpha_curvature)
                if haskey(model_moments, k)
                    v = model_moments[k]
                    if !isfinite(v) || (v == sentinel_val)
                        degenerate = true
                        break
                    end
                end
            end
        else
            # Fallback: treat NaN in any moment as degeneracy
            degenerate = any(x -> !isfinite(x[2]), collect(model_moments))
        end
        
        # Additional degeneracy checks for specific moments
        if haskey(model_moments, :inperson_share)
            inperson_val = model_moments[:inperson_share]
            if isfinite(inperson_val) && (isapprox(inperson_val, 0.0, atol=1e-6) || isapprox(inperson_val, 1.0, atol=1e-6))
                degenerate = true
                verbose && detailed && @warn "Degeneracy detected: inperson_share ≈ $(inperson_val)"
            end
        end

        if haskey(model_moments, :mean_alpha)
            mean_alpha_val = model_moments[:mean_alpha]
            if isfinite(mean_alpha_val) && (isapprox(mean_alpha_val, 0.0, atol=1e-6) || isapprox(mean_alpha_val, 1.0, atol=1e-6))
                degenerate = true
                verbose && detailed && @warn "Degeneracy detected: mean_alpha ≈ $(mean_alpha_val)"
            end
        end

        if degenerate
            # Concise single-line degeneracy notification (parameters & key problematic moments summarized)
            wid = try myid() catch; 1 end
            bad_moms = String[]
            for (k, v) in model_moments
                if !isfinite(v) || (k == :inperson_share && (isapprox(v, 0.0, atol=1e-6) || isapprox(v, 1.0, atol=1e-6))) ||
                   (k == :mean_alpha && (isapprox(v, 0.0, atol=1e-6) || isapprox(v, 1.0, atol=1e-6)))
                    push!(bad_moms, "$k=$(v)")
                end
            end
            if get(ENV, "SHOW_DEGENERACY_LINE", "0") in ("1", "true", "yes")
                println("⚠️  Degenerate evaluation (worker=$wid) penalty=7.5e9 bad_moments=[" * join(bad_moms, ", ") * "]")
            end
            penalty = 7.5e9
            if return_simulated_data && return_moments
                nan_moments = Dict(k => NaN for k in keys(target_moments))
                empty_df = DataFrame()
                return penalty, nan_moments, empty_df
            elseif return_moments
                nan_moments = Dict(k => NaN for k in keys(target_moments))
                return penalty, nan_moments
            else
                return penalty
            end
        end
        
        # Use moment_order to get an ordered vector of data_moments and model_moments
        dm = Vector(
            [target_moments[k] for k in moment_order ]
        )

        mm = Vector(
            [model_moments[k] for k in moment_order ]
        )
                
        # All moments present, proceed with normal calculation
        @assert size(mm) == size(dm) "Model and data moments size mismatch"
        g = mm .- dm

        # If no weighting matrix provided, use identity
        if weighting_matrix === nothing
             objective = dot(g, g)  # Equivalent to g' * I * g
        else
            @assert size(weighting_matrix, 1) == size(weighting_matrix, 2) "W must be square"
            @assert size(weighting_matrix, 1) == length(moment_order) "W size $(size(weighting_matrix)) ≠ length(order) $(length(moment_order))"

            objective = g' * weighting_matrix * g
        end
        
        if !(objective isa Number) || !isfinite(objective)
            verbose && detailed && @warn "Non-finite objective=$(objective); returning penalty"
            penalty = 3e9
            if return_simulated_data && return_moments
                nan_moments = Dict(k => NaN for k in keys(target_moments))
                empty_df = DataFrame()
                return penalty, nan_moments, empty_df
            elseif return_moments
                nan_moments = Dict(k => NaN for k in keys(target_moments))
                return penalty, nan_moments
            else
                return penalty
            end
        end

        


        verbose && detailed && @info "Eval worker $(try myid() catch; 1 end) obj=$(objective)"
        
        # Return based on requested output format
        if return_simulated_data && return_moments
            return objective, model_moments, sim_df
        elseif return_simulated_data && return_moments
                nan_moments = Dict(k => NaN for k in keys(target_moments))
                empty_df = DataFrame()
                return penalty, nan_moments, empty_df
            elseif return_moments
            return objective, model_moments
        else
            return objective
        end

    catch e
        # Print errors only if not silenced
        if !silent_errors
            println("ERROR in optimization_objective (Optimization.jl version):")
            println("\tWorker ID: $(try myid() catch; 1 end), PID: $(getpid())")
            println("\tException type: $(typeof(e))")
            println("\tException message: $e")
            # Print stack trace for debugging
            for (i, frame) in enumerate(stacktrace(catch_backtrace()))
                println("    $i: $frame")
                if i > 15; break; end  # Show more frames for debugging
            end
        end
        penalty = 9e10  # Penalty: Runtime error during evaluation
        if return_simulated_data && return_moments
            nan_moments = Dict(k => NaN for k in keys(target_moments))
            empty_df = DataFrame()  # Return empty dataframe on error
            return penalty, nan_moments, empty_df
        elseif return_simulated_data && return_moments
                nan_moments = Dict(k => NaN for k in keys(target_moments))
                empty_df = DataFrame()
                return penalty, nan_moments, empty_df
            elseif return_moments
            nan_moments = Dict(k => NaN for k in keys(target_moments))
            return penalty, nan_moments
        else
            return penalty
        end
    end
end

# end # module
