# ============================================================================
# GeneticAlgorithm.jl - Genetic Algorithm for Global Optimization
# ============================================================================

using Random, Statistics, LinearAlgebra
using Distributed
using QuasiMonteCarlo
using DataFrames, CSV
using YAML
using Dates

"""
    get_ga_settings(config::Dict) -> NamedTuple

Extract Genetic Algorithm settings from the unified config.
Falls back to robust defaults if fields are missing.
"""
function get_ga_settings(config::Dict)
    gcfg = get(config, "GlobalSearchConfig", Dict())
    ga_opts = get(gcfg, "ga_options", Dict())
    hof_opts = get(gcfg, "hall_of_fame", Dict())
    
    return (
        # Core GA parameters
        population_size = Int(get(ga_opts, "population_size", 200)),
        n_generations = Int(get(ga_opts, "n_generations", 200)),
        mutation_rate = Float64(get(ga_opts, "mutation_rate", 0.2)),
        crossover_rate = Float64(get(ga_opts, "crossover_rate", 0.8)),
        elite_fraction = Float64(get(ga_opts, "elite_fraction", 0.1)),
        mutation_scale = Float64(get(ga_opts, "mutation_scale", 0.1)),
        tournament_size = Int(get(ga_opts, "tournament_size", 3)),
        
        # Early stopping
        early_stopping_enabled = Bool(get(get(ga_opts, "early_stopping", Dict()), "enabled", false)),
        es_patience = Int(get(get(ga_opts, "early_stopping", Dict()), "patience", 30)),
        es_min_improve = Float64(get(get(ga_opts, "early_stopping", Dict()), "min_improvement", 1e-4)),
        es_mode = String(get(get(ga_opts, "early_stopping", Dict()), "mode", "absolute")),
        es_warmup = Int(get(get(ga_opts, "early_stopping", Dict()), "warmup_generations", 10)),
        
        # Auto bound expansion
        auto_bound_enabled = Bool(get(get(ga_opts, "auto_bound_expansion", Dict()), "enabled", false)),
        abe_edge_fraction = Float64(get(get(ga_opts, "auto_bound_expansion", Dict()), "edge_fraction", 0.02)),
        abe_min_generations = Int(get(get(ga_opts, "auto_bound_expansion", Dict()), "min_generations", 5)),
        abe_population_edge_share = Float64(get(get(ga_opts, "auto_bound_expansion", Dict()), "population_edge_share", 0.15)),
        abe_expansion_factor = Float64(get(get(ga_opts, "auto_bound_expansion", Dict()), "expansion_factor", 1.5)),
        abe_max_expansions = Int(get(get(ga_opts, "auto_bound_expansion", Dict()), "max_expansions_per_param", 2)),
        
        # Global caps (parsed from config)
        abe_global_upper_caps = _parse_caps(get(get(ga_opts, "auto_bound_expansion", Dict()), "global_upper_caps", Dict())),
        abe_global_lower_caps = _parse_caps(get(get(ga_opts, "auto_bound_expansion", Dict()), "global_lower_caps", Dict())),
        
        # Hall of fame
        top_store = Int(get(hof_opts, "capacity", 300)),
        
        # Parallel mode
        parallel_mode = Symbol(get(ga_opts, "parallel_mode", "serial")),
        
        # Progress tracking
        save_frequency = Int(get(ga_opts, "save_frequency", 5)),
        log_frequency = Int(get(ga_opts, "log_frequency", 1))
    )
end

function _parse_caps(caps_dict)
    result = Dict{String, Float64}()
    # Handle missing or null YAML values gracefully
    if caps_dict === nothing
        return result
    end
    if caps_dict isa Dict
        for (k, v) in caps_dict
            try
                result[string(k)] = Float64(v)
            catch
                @warn "Could not parse cap value for parameter $k: $v"
            end
        end
        return result
    else
        # Unexpected type; return empty
        @warn "Global cap specification is not a Dict; ignoring" value=caps_dict
        return result
    end
end

"""
    GAState

Mutable structure to hold the state of the genetic algorithm.
"""
mutable struct GAState
    # Population and fitness
    population::Vector{Vector{Float64}}
    objectives::Vector{Float64}
    generation::Int
    
    # Best tracking
    best_individual::Vector{Float64}
    best_objective::Float64
    best_moments::Dict
    
    # Parameter bounds (can be modified by auto-expansion)
    lower_bounds::Vector{Float64}
    upper_bounds::Vector{Float64}
    ranges::Vector{Float64}
    
    # Auto bound expansion tracking
    expansion_counts::Vector{Int}
    upper_edge_streak::Vector{Int}
    lower_edge_streak::Vector{Int}
    expansions_history::Vector{Dict}
    
    # Early stopping
    last_improvement_gen::Int
    generations_without_improvement::Int
    prev_best_for_rel::Union{Nothing, Float64}
    
    # Archive for hall of fame (now includes generation info)
    all_evaluations::Vector{NamedTuple{(:objective, :params, :moments, :generation), Tuple{Float64, Vector{Float64}, Dict, Int}}}
end

"""
    initialize_ga_state(population_size::Int, param_names::Vector{String}, bounds::Tuple{Vector{Float64}, Vector{Float64}})

Initialize the GA state with random or Sobol population.
"""
function initialize_ga_state(population_size::Int, param_names::Vector{String}, bounds::Tuple{Vector{Float64}, Vector{Float64}})
    lower_bounds, upper_bounds = bounds
    n_params = length(param_names)
    ranges = upper_bounds .- lower_bounds
    
    # Generate initial population using Sobol sequence for better coverage
    population = try
        sobol_mat = QuasiMonteCarlo.sample(population_size, n_params, SobolSample())
        [[lower_bounds[i] + (upper_bounds[i] - lower_bounds[i]) * sobol_mat[i, j] for i in 1:n_params] for j in 1:population_size]
    catch
        # Fallback to random if QuasiMonteCarlo fails
        [[lower_bounds[i] + rand() * ranges[i] for i in 1:n_params] for _ in 1:population_size]
    end
    
    GAState(
        population,
        fill(Inf, population_size),
        0,
        copy(population[1]),  # Will be updated after first evaluation
        Inf,
        Dict(),
        copy(lower_bounds),
        copy(upper_bounds),
        copy(ranges),
        zeros(Int, n_params),
        zeros(Int, n_params),
        zeros(Int, n_params),
        Vector{Dict}(),
        0,
        0,
        nothing,
        Vector{NamedTuple{(:objective, :params, :moments, :generation), Tuple{Float64, Vector{Float64}, Dict, Int}}}()
    )
end

"""
    evaluate_population!(ga_state::GAState, f, ctx, param_names::Vector{String}, parallel_mode::Symbol=:serial)

Evaluate the current population and update the GA state.
Returns the number of evaluations performed.
Supports both serial and threaded evaluation.
"""
function evaluate_population!(ga_state::GAState, f, ctx, param_names::Vector{String}, parallel_mode::Symbol=:serial)
    n_evals = 0
    pop_size = length(ga_state.population)
    
    force_serial = get(ENV, "GA_FORCE_SERIAL", "0") == "1"
    if parallel_mode == :threads && Threads.nthreads() > 1 && !force_serial
        # Threaded evaluation
        @info "Using threaded evaluation with $(Threads.nthreads()) threads"
        
        # Pre-allocate results arrays
        objectives = Vector{Float64}(undef, pop_size)
        moments_list = Vector{Dict}(undef, pop_size)
        
        # Parallel evaluation
        Threads.@threads for i in 1:pop_size
            individual = ga_state.population[i]
            try
                result = f(individual, ctx)
                if result isa Tuple && length(result) == 2
                    obj, moments = result
                else
                    obj = result
                    moments = Dict()
                end
                objectives[i] = obj
                moments_list[i] = moments
            catch e
                bt = catch_backtrace()
                @warn "Threaded evaluation failed for individual $i" exception=e thread=Threads.threadid()
                try
                    Base.showerror(stderr, e, bt)
                    println(stderr, "\n--- end error ---")
                catch
                end
                objectives[i] = 1e10
                moments_list[i] = Dict()
            end
        end
        
        # Update GA state (sequential to avoid race conditions)
        for i in 1:pop_size
            ga_state.objectives[i] = objectives[i]
            push!(ga_state.all_evaluations, (objective=objectives[i], params=copy(ga_state.population[i]), moments=moments_list[i], generation=ga_state.generation))
            
            # Update best (thread-safe since this is sequential)
            if objectives[i] < ga_state.best_objective
                ga_state.best_objective = objectives[i]
                ga_state.best_individual = copy(ga_state.population[i])
                ga_state.best_moments = copy(moments_list[i])
                ga_state.last_improvement_gen = ga_state.generation
            end
        end
        
        n_evals = pop_size
        
    elseif parallel_mode == :distributed && !force_serial
        # Distributed evaluation using pmap across available workers
        if nworkers() == 0
            @warn "parallel_mode=:distributed but no workers() detected; falling back to serial"
            return evaluate_population!(ga_state, f, ctx, param_names, :serial)
        else
            @info "Using distributed evaluation with $(nworkers()) workers"
            results = pmap(ga_state.population) do individual
                try
                    result = f(individual, ctx)
                    if result isa Tuple && length(result) == 2
                        obj, moments = result
                        return (obj, moments)
                    else
                        obj = result
                        return (obj, Dict())
                    end
                catch
                    return (1e10, Dict())
                end
            end

            for i in 1:pop_size
                obj, moments = results[i]
                ga_state.objectives[i] = obj
                push!(ga_state.all_evaluations, (objective=obj, params=copy(ga_state.population[i]), moments=moments, generation=ga_state.generation))
                if obj < ga_state.best_objective
                    ga_state.best_objective = obj
                    ga_state.best_individual = copy(ga_state.population[i])
                    ga_state.best_moments = copy(moments)
                    ga_state.last_improvement_gen = ga_state.generation
                end
            end
            n_evals = pop_size
            return n_evals
        end
    else
        # Serial evaluation (original implementation)
        for i in eachindex(ga_state.population)
            individual = ga_state.population[i]
            
            try
                result = f(individual, ctx)
                if result isa Tuple && length(result) == 2
                    obj, moments = result
                else
                    obj = result
                    moments = Dict()
                end
                
                ga_state.objectives[i] = obj
                n_evals += 1
                
                # Store in archive
                push!(ga_state.all_evaluations, (objective=obj, params=copy(individual), moments=moments, generation=ga_state.generation))
                
                # Update best
                if obj < ga_state.best_objective
                    ga_state.best_objective = obj
                    ga_state.best_individual = copy(individual)
                    ga_state.best_moments = copy(moments)
                    ga_state.last_improvement_gen = ga_state.generation
                end
                
            catch e
                @warn "Evaluation failed for individual $i" exception=e
                ga_state.objectives[i] = 1e10
                n_evals += 1
            end
        end
    end
    
    return n_evals
end

"""
    tournament_selection(objectives::Vector{Float64}, tournament_size::Int=3)

Perform tournament selection and return the index of the selected individual.
"""
function tournament_selection(objectives::Vector{Float64}, tournament_size::Int=3)
    n = length(objectives)
    tournament_indices = rand(1:n, min(tournament_size, n))
    
    best_idx = tournament_indices[1]
    best_obj = objectives[best_idx]
    
    for idx in tournament_indices[2:end]
        if objectives[idx] < best_obj
            best_obj = objectives[idx]
            best_idx = idx
        end
    end
    
    return best_idx
end

"""
    blend_crossover(parent1::Vector{Float64}, parent2::Vector{Float64}, 
                   lower_bounds::Vector{Float64}, upper_bounds::Vector{Float64})

Perform blend crossover between two parents and return two children.
"""
function blend_crossover(parent1::Vector{Float64}, parent2::Vector{Float64}, 
                        lower_bounds::Vector{Float64}, upper_bounds::Vector{Float64})
    α = rand()  # Blend parameter
    n = length(parent1)
    
    child1 = Vector{Float64}(undef, n)
    child2 = Vector{Float64}(undef, n)
    
    for i in 1:n
        # Blend the genes
        c1_val = α * parent1[i] + (1 - α) * parent2[i]
        c2_val = (1 - α) * parent1[i] + α * parent2[i]
        
        # Apply bounds
        child1[i] = clamp(c1_val, lower_bounds[i], upper_bounds[i])
        child2[i] = clamp(c2_val, lower_bounds[i], upper_bounds[i])
    end
    
    return child1, child2
end

"""
    gaussian_mutation!(individual::Vector{Float64}, mutation_rate::Float64, mutation_scale::Float64,
                      ranges::Vector{Float64}, lower_bounds::Vector{Float64}, upper_bounds::Vector{Float64})

Apply Gaussian mutation to an individual in-place.
"""
function gaussian_mutation!(individual::Vector{Float64}, mutation_rate::Float64, mutation_scale::Float64,
                           ranges::Vector{Float64}, lower_bounds::Vector{Float64}, upper_bounds::Vector{Float64})
    for i in eachindex(individual)
        if rand() < mutation_rate
            # Gaussian mutation scaled by parameter range
            individual[i] += mutation_scale * ranges[i] * randn()
            individual[i] = clamp(individual[i], lower_bounds[i], upper_bounds[i])
        end
    end
    return individual
end

"""
    create_next_generation!(ga_state::GAState, settings)

Create the next generation using selection, crossover, and mutation.
"""
function create_next_generation!(ga_state::GAState, settings)
    pop_size = length(ga_state.population)
    elite_count = max(1, round(Int, settings.elite_fraction * pop_size))
    
    # Sort population by fitness
    sorted_indices = sortperm(ga_state.objectives)
    
    # New population starts with elites
    new_population = Vector{Vector{Float64}}()
    for i in 1:elite_count
        push!(new_population, copy(ga_state.population[sorted_indices[i]]))
    end
    
    # Fill rest with offspring
    while length(new_population) < pop_size
        # Tournament selection for parents
        parent1_idx = tournament_selection(ga_state.objectives, settings.tournament_size)
        parent2_idx = tournament_selection(ga_state.objectives, settings.tournament_size)
        
        parent1 = ga_state.population[parent1_idx]
        parent2 = ga_state.population[parent2_idx]
        
        # Create children
        if rand() < settings.crossover_rate
            child1, child2 = blend_crossover(parent1, parent2, ga_state.lower_bounds, ga_state.upper_bounds)
        else
            child1, child2 = copy(parent1), copy(parent2)
        end
        
        # Mutation
        gaussian_mutation!(child1, settings.mutation_rate, settings.mutation_scale, 
                         ga_state.ranges, ga_state.lower_bounds, ga_state.upper_bounds)
        gaussian_mutation!(child2, settings.mutation_rate, settings.mutation_scale, 
                         ga_state.ranges, ga_state.lower_bounds, ga_state.upper_bounds)
        
        push!(new_population, child1)
        if length(new_population) < pop_size
            push!(new_population, child2)
        end
    end
    
    ga_state.population = new_population
    fill!(ga_state.objectives, Inf)  # Reset objectives for next evaluation
end

"""
    check_auto_bound_expansion!(ga_state::GAState, param_names::Vector{String}, settings)

Check if bounds should be expanded and update them if necessary.
"""
function check_auto_bound_expansion!(ga_state::GAState, param_names::Vector{String}, settings)
    if !settings.auto_bound_enabled || ga_state.generation < settings.abe_min_generations
        return
    end
    
    pop_size = length(ga_state.population)
    n_params = length(param_names)
    
    for i in 1:n_params
        if ga_state.expansion_counts[i] >= settings.abe_max_expansions
            continue
        end
        
        range_i = ga_state.ranges[i]
        lb = ga_state.lower_bounds[i]
        ub = ga_state.upper_bounds[i]
        edge_band = settings.abe_edge_fraction * range_i
        
        # Count individuals near edges
        near_lower = count(ind -> (ind[i] - lb) <= edge_band, ga_state.population) / pop_size
        near_upper = count(ind -> (ub - ind[i]) <= edge_band, ga_state.population) / pop_size
        
        # Check if best individual is near edge
        best_val = ga_state.best_individual[i]
        best_near_lower = (best_val - lb) <= edge_band
        best_near_upper = (ub - best_val) <= edge_band
        
        # Update edge streaks
        if best_near_lower && near_lower >= settings.abe_population_edge_share
            ga_state.lower_edge_streak[i] += 1
        else
            ga_state.lower_edge_streak[i] = 0
        end
        
        if best_near_upper && near_upper >= settings.abe_population_edge_share
            ga_state.upper_edge_streak[i] += 1
        else
            ga_state.upper_edge_streak[i] = 0
        end
        
        # Decide on expansion
        expanded = false
        param_name = param_names[i]
        
        # Upper bound expansion
        if ga_state.upper_edge_streak[i] >= settings.abe_min_generations && best_near_upper
            increment = range_i * (settings.abe_expansion_factor - 1)
            new_ub = ub + increment
            
            # Apply global upper cap if specified
            if haskey(settings.abe_global_upper_caps, param_name)
                new_ub = min(new_ub, settings.abe_global_upper_caps[param_name])
            end
            
            if new_ub > ub + 1e-12
                ga_state.upper_bounds[i] = new_ub
                expanded = true
                @info "Expanded upper bound for $param_name" old_bound=ub new_bound=new_ub generation=ga_state.generation
            end
        end
        
        # Lower bound expansion
        if !expanded && ga_state.lower_edge_streak[i] >= settings.abe_min_generations && best_near_lower
            decrement = range_i * (settings.abe_expansion_factor - 1)
            new_lb = lb - decrement
            
            # Apply global lower cap if specified
            if haskey(settings.abe_global_lower_caps, param_name)
                new_lb = max(new_lb, settings.abe_global_lower_caps[param_name])
            end
            
            if new_lb < lb - 1e-12 && new_lb < ga_state.upper_bounds[i]
                ga_state.lower_bounds[i] = new_lb
                expanded = true
                @info "Expanded lower bound for $param_name" old_bound=lb new_bound=new_lb generation=ga_state.generation
            end
        end
        
        if expanded
            ga_state.expansion_counts[i] += 1
            ga_state.ranges[i] = ga_state.upper_bounds[i] - ga_state.lower_bounds[i]
            
            # Record expansion history
            push!(ga_state.expansions_history, Dict(
                "generation" => ga_state.generation,
                "parameter" => param_name,
                "new_lower" => ga_state.lower_bounds[i],
                "new_upper" => ga_state.upper_bounds[i],
                "expansion_index" => ga_state.expansion_counts[i]
            ))
            
            # Reset streaks for this parameter
            ga_state.upper_edge_streak[i] = 0
            ga_state.lower_edge_streak[i] = 0
        end
    end
end

"""
    check_early_stopping(ga_state::GAState, settings) -> (should_stop::Bool, reason::String)

Check if early stopping criteria are met.
"""
function check_early_stopping(ga_state::GAState, settings)
    if !settings.early_stopping_enabled || ga_state.generation < settings.es_warmup
        return false, ""
    end
    
    # Check if we have improvement
    if ga_state.prev_best_for_rel === nothing
        ga_state.prev_best_for_rel = ga_state.best_objective
        return false, ""
    end
    
    improvement = ga_state.prev_best_for_rel - ga_state.best_objective
    
    if settings.es_mode == "relative"
        rel_improvement = ga_state.prev_best_for_rel == 0 ? Inf : improvement / abs(ga_state.prev_best_for_rel)
        sufficient = rel_improvement >= settings.es_min_improve
    else
        sufficient = improvement >= settings.es_min_improve
    end
    
    if sufficient
        ga_state.prev_best_for_rel = ga_state.best_objective
        ga_state.generations_without_improvement = 0
    else
        ga_state.generations_without_improvement += 1
    end
    
    if ga_state.generations_without_improvement >= settings.es_patience
        reason = "No improvement ≥ $(settings.es_min_improve) (mode=$(settings.es_mode)) for $(ga_state.generations_without_improvement) generations (patience=$(settings.es_patience))"
        return true, reason
    end
    
    return false, ""
end

"""
    get_hall_of_fame_df(ga_state::GAState, param_names::Vector{String}, top_store::Int=300)

Extract the hall of fame as a DataFrame, sorted by objective.
Includes generation column as first column.
"""
function get_hall_of_fame_df(ga_state::GAState, param_names::Vector{String}, top_store::Int=300)
    if isempty(ga_state.all_evaluations)
        return DataFrame()
    end
    
    # Sort by objective
    sorted_evals = sort(ga_state.all_evaluations, by=x -> x.objective)
    
    # Take top entries
    n_keep = min(top_store, length(sorted_evals))
    top_evals = sorted_evals[1:n_keep]
    
    # Create DataFrame with generation as first column
    objectives = [eval.objective for eval in top_evals]
    generations = [eval.generation for eval in top_evals]
    param_matrix = hcat([eval.params for eval in top_evals]...)'
    
    # Generation column from actual evaluation data
    df = DataFrame(generation=generations, objective=objectives)
    for (i, name) in enumerate(param_names)
        df[!, name] = param_matrix[:, i]
    end
    
    return df
end

"""
    save_ga_checkpoint(ga_state::GAState, param_names::Vector{String}, 
                      job_id::String="unknown", results_dir::String="results")

Save GA checkpoint to CSV file.
"""
function save_ga_checkpoint(ga_state::GAState, param_names::Vector{String}, 
                           job_id::String="unknown", results_dir::String="results")
    try
        mkpath(results_dir)
        
        # Save hall of fame
        hof_df = get_hall_of_fame_df(ga_state, param_names)
        if !isempty(hof_df)
            hof_path = joinpath(results_dir, "global_checkpoint_$(job_id).csv")
            CSV.write(hof_path, hof_df)
        end
        
        # Save generation history (append mode)
        history_path = joinpath(results_dir, "ga_history_$(job_id).csv")
        history_data = DataFrame(
            generation = [ga_state.generation],
            best_objective = [ga_state.best_objective],
            timestamp = [string(Dates.now())]
        )
        
        # Add best parameters
        for (i, name) in enumerate(param_names)
            history_data[!, name] = [ga_state.best_individual[i]]
        end
        
        if isfile(history_path)
            # De-duplicate: if last recorded generation equals current, skip append
            try
                existing = CSV.read(history_path, DataFrame)
                if nrow(existing) > 0
                    last_gen = existing.generation[end]
                    last_obj = existing.best_objective[end]
                    if last_gen == ga_state.generation && last_obj == ga_state.best_objective
                        return
                    end
                end
            catch
                # If read fails, fall back to appending
            end
            CSV.write(history_path, history_data, append=true)
        else
            CSV.write(history_path, history_data)
        end
        
    catch e
        @warn "Failed to save GA checkpoint" exception=e
    end
end

"""
    run_global_ga(config::Dict; callback=nothing)

Main function to run genetic algorithm optimization.
Returns (solution, hof_df::DataFrame, param_names, ctx) to match the interface of other global optimizers.
"""
function run_global_ga(config::Dict; callback=nothing)
    # Import required functions from ModeOptimization context
    if !@isdefined(build_model_objective)
        error("build_model_objective not available. Ensure ModeOptimization.jl is loaded.")
    end
    
    # Get settings
    settings = get_ga_settings(config)
    
    # Build objective function and context
    f, x0, ctx, param_names = build_model_objective(config, :global)
    
    # Get parameter bounds
    if !@isdefined(_get_param_bounds)
        error("_get_param_bounds not available. Ensure ModeOptimization.jl is loaded.")
    end
    bounds = _get_param_bounds(config, param_names)
    if bounds === nothing
        error("GA requires parameter bounds. Please specify bounds in GlobalSearchConfig.parameters.bounds")
    end
    
    @info "Starting Genetic Algorithm" population_size=settings.population_size n_generations=settings.n_generations parameters=param_names
    
    # Initialize GA state
    ga_state = initialize_ga_state(settings.population_size, param_names, bounds)
    
    # Setup job ID for checkpointing
    job_id = get(ENV, "SLURM_JOB_ID", string(getpid()))
    results_dir = "results"
    
    # Main GA loop
    start_time = time()
    total_evaluations = 0
    early_stopped = false
    early_stopping_reason = ""
    
    try
        for gen in 0:settings.n_generations
            ga_state.generation = gen
            
            # Evaluate population with parallel mode
            n_evals = evaluate_population!(ga_state, f, ctx, param_names, settings.parallel_mode)
            total_evaluations += n_evals
            
            # Log progress
            if gen % settings.log_frequency == 0 || gen == settings.n_generations
                elapsed = time() - start_time
                valid_objs = [x for x in ga_state.objectives if isfinite(x)]
                median_obj = isempty(valid_objs) ? NaN : median(valid_objs)
                @info "GA Generation $gen" best_objective=ga_state.best_objective median_objective=median_obj total_evaluations=total_evaluations elapsed_min=round(elapsed/60, digits=2)
            end
            
            # Save checkpoint
            if gen % settings.save_frequency == 0 || gen == settings.n_generations
                save_ga_checkpoint(ga_state, param_names, job_id, results_dir)
            end
            
            # Check early stopping
            should_stop, reason = check_early_stopping(ga_state, settings)
            if should_stop
                early_stopped = true
                early_stopping_reason = reason
                @info "Early stopping triggered" reason=reason generation=gen
                break
            end
            
            # Don't create next generation after the last one
            if gen < settings.n_generations
                # Check for bound expansion
                check_auto_bound_expansion!(ga_state, param_names, settings)
                
                # Create next generation
                create_next_generation!(ga_state, settings)
            end
            
            # Call user callback if provided
            if callback !== nothing
                # Lightweight state for callback compatibility
                state = (generation=gen, best_objective=ga_state.best_objective, best_params=ga_state.best_individual)
                callback(state, nothing)
            end
        end
        
    catch e
        @error "GA optimization failed" exception=e
        rethrow()
    end
    
    elapsed_time = time() - start_time
    
    @info "GA optimization completed" generations=ga_state.generation total_evaluations=total_evaluations elapsed_time_min=round(elapsed_time/60, digits=2) early_stopped=early_stopped reason=early_stopping_reason
    
    # Create solution object (mimicking Optimization.jl format)
    solution = (
        objective = ga_state.best_objective,
        u = ga_state.best_individual,
        minimizer = ga_state.best_individual
    )
    
    # Get hall of fame DataFrame
    hof_df = get_hall_of_fame_df(ga_state, param_names, settings.top_store)
    
    # Final checkpoint save
    save_ga_checkpoint(ga_state, param_names, job_id, results_dir)
    
    return solution, hof_df, param_names, ctx
end

"""
    run_global_ga(config_path::AbstractString; callback=nothing)

Convenience wrapper that loads config from file.
"""
function run_global_ga(config_path::AbstractString; callback=nothing)
    if !@isdefined(load_optimization_config)
        error("load_optimization_config not available. Ensure ModeOptimization.jl is loaded.")
    end
    config = load_optimization_config(config_path)
    return run_global_ga(config; callback=callback)
end

# Export main functions
export run_global_ga, get_ga_settings, GAState, initialize_ga_state
