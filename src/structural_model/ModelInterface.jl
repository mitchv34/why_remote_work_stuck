#==========================================================================================
# Model Interface Definitions
# Description: Abstract types, interfaces, and contracts that define the architecture
#              for the modular structural estimation system. Provides consistency
#              and extensibility across all components.
==========================================================================================#

using Parameters
using Dates  # Needed for DateTime used in ComponentStatus

# --- 1. Core Abstract Types ---

"""
    AbstractModelComponent

Base abstract type for all model components. All major components of the system
should inherit from this type to ensure consistent interface.
"""
abstract type AbstractModelComponent end

"""
    AbstractSolver

Abstract type for model solvers. Defines the interface that all solvers must implement.
"""
abstract type AbstractSolver <: AbstractModelComponent end

"""
    AbstractObjectiveFunction

Abstract type for objective functions used in estimation.
"""
abstract type AbstractObjectiveFunction <: AbstractModelComponent end

"""
    AbstractOptimizer

Abstract type for optimization algorithms.
"""
abstract type AbstractOptimizer <: AbstractModelComponent end

"""
    AbstractSearchStrategy

Abstract type for parameter search strategies (GA, grid search, etc.).
"""
abstract type AbstractSearchStrategy <: AbstractModelComponent end

"""
    AbstractDataProvider

Abstract type for data sources and data management components.
"""
abstract type AbstractDataProvider <: AbstractModelComponent end

# --- 2. Result Type Hierarchy ---

"""
    AbstractResult

Base abstract type for all result objects.
"""
abstract type AbstractResult end

"""
    AbstractSolverResult <: AbstractResult

Abstract type for model solver results.
"""
abstract type AbstractSolverResult <: AbstractResult end

"""
    AbstractOptimizationResult <: AbstractResult

Abstract type for optimization results.
"""
abstract type AbstractOptimizationResult <: AbstractResult end

"""
    AbstractSearchResult <: AbstractResult

Abstract type for parameter search results.
"""
abstract type AbstractSearchResult <: AbstractResult end

# --- 3. Configuration Interfaces ---

"""
    AbstractConfiguration

Base abstract type for all configuration objects.
"""
abstract type AbstractConfiguration end

"""
    SolverConfiguration <: AbstractConfiguration

Configuration for model solvers.
"""
@with_kw struct SolverConfiguration <: AbstractConfiguration
    max_iterations::Int = 1000
    tolerance::Float64 = 1e-6
    verbose::Bool = false
    parallel::Bool = true
    convergence_check_frequency::Int = 10
    save_intermediate::Bool = false
end

"""
    OptimizationConfiguration <: AbstractConfiguration

Configuration for optimization algorithms.
"""
@with_kw struct OptimizationConfiguration <: AbstractConfiguration
    algorithm::String = "BFGS"
    max_iterations::Int = 1000
    tolerance::Float64 = 1e-6
    step_tolerance::Float64 = 1e-8
    gradient_tolerance::Float64 = 1e-6
    line_search::String = "backtracking"
    verbose::Bool = false
end

"""
    SearchConfiguration <: AbstractConfiguration

Configuration for parameter search strategies.
"""
@with_kw struct SearchConfiguration <: AbstractConfiguration
    strategy::String = "genetic_algorithm"
    population_size::Int = 100
    max_generations::Int = 50
    convergence_tolerance::Float64 = 1e-6
    parallel::Bool = true
    verbose::Bool = true
end

# --- 4. Standard Result Types ---

"""
    ConvergenceInfo

Standard structure for convergence information across all components.
"""
@with_kw struct ConvergenceInfo
    converged::Bool = false
    iterations::Int = 0
    final_residual::Float64 = Inf
    convergence_reason::String = "not_converged"
    wall_time::Float64 = 0.0
    function_evaluations::Int = 0
    gradient_evaluations::Int = 0
end

"""
    ValidationResult

Standard structure for validation results.
"""
@with_kw struct ValidationResult
    is_valid::Bool = false
    error_messages::Vector{String} = String[]
    warning_messages::Vector{String} = String[]
    metadata::Dict{String, Any} = Dict{String, Any}()
end

"""
    ComponentStatus

Standard structure for component status information.
"""
@with_kw struct ComponentStatus
    component_name::String
    is_initialized::Bool = false
    is_configured::Bool = false
    is_ready::Bool = false
    last_update::Union{Nothing, DateTime} = nothing
    error_state::Bool = false
    error_message::String = ""
    metadata::Dict{String, Any} = Dict{String, Any}()
end

# --- 5. Interface Contracts ---

"""
    initialize!(component::AbstractModelComponent, config::AbstractConfiguration)

Initialize a model component with the given configuration.
Must be implemented by all concrete model components.
"""
function initialize!(component::AbstractModelComponent, config::AbstractConfiguration)
    error("initialize! must be implemented for $(typeof(component))")
end

"""
    validate(component::AbstractModelComponent)::ValidationResult

Validate that a component is properly configured and ready to use.
Must be implemented by all concrete model components.
"""
function validate(component::AbstractModelComponent)::ValidationResult
    error("validate must be implemented for $(typeof(component))")
end

"""
    reset!(component::AbstractModelComponent)

Reset a component to its initial state.
Optional interface - provides default implementation.
"""
function reset!(component::AbstractModelComponent)
    @warn "reset! not implemented for $(typeof(component)) - no action taken"
    return nothing
end

"""
    status(component::AbstractModelComponent)::ComponentStatus

Get the current status of a component.
Optional interface - provides default implementation.
"""
function status(component::AbstractModelComponent)::ComponentStatus
    return ComponentStatus(
        component_name = string(typeof(component)),
        is_initialized = true,
        is_configured = true,
        is_ready = true
    )
end

# --- 6. Solver Interface ---

"""
    solve!(solver::AbstractSolver, primitives, results)::AbstractSolverResult

Solve the model using the given solver, primitives, and results containers.
Must be implemented by all concrete solvers.
"""
function solve!(solver::AbstractSolver, primitives, results)::AbstractSolverResult
    error("solve! must be implemented for $(typeof(solver))")
end

"""
    is_converged(solver::AbstractSolver, iteration::Int, residual::Float64)::Bool

Check if the solver has converged at the given iteration and residual.
Optional interface - provides default implementation.
"""
function is_converged(solver::AbstractSolver, iteration::Int, residual::Float64)::Bool
    config = get_configuration(solver)
    return residual < config.tolerance || iteration >= config.max_iterations
end

"""
    get_configuration(component::AbstractModelComponent)::AbstractConfiguration

Get the configuration object for a component.
Must be implemented by components that use configuration.
"""
function get_configuration(component::AbstractModelComponent)::AbstractConfiguration
    error("get_configuration must be implemented for $(typeof(component))")
end

# --- 7. Objective Function Interface ---

"""
    evaluate(obj_func::AbstractObjectiveFunction, parameters::Dict)::Float64

Evaluate the objective function at the given parameters.
Must be implemented by all concrete objective functions.
"""
function evaluate(obj_func::AbstractObjectiveFunction, parameters::Dict)::Float64
    error("evaluate must be implemented for $(typeof(obj_func))")
end

"""
    gradient!(obj_func::AbstractObjectiveFunction, grad::Vector, parameters::Dict)

Compute the gradient of the objective function at the given parameters.
Optional interface - can use automatic differentiation if not implemented.
"""
function gradient!(obj_func::AbstractObjectiveFunction, grad::Vector, parameters::Dict)
    error("gradient! not implemented for $(typeof(obj_func)) - consider using automatic differentiation")
end

"""
    hessian!(obj_func::AbstractObjectiveFunction, hess::Matrix, parameters::Dict)

Compute the Hessian of the objective function at the given parameters.
Optional interface - can use automatic differentiation if not implemented.
"""
function hessian!(obj_func::AbstractObjectiveFunction, hess::Matrix, parameters::Dict)
    error("hessian! not implemented for $(typeof(obj_func)) - consider using automatic differentiation")
end

# --- 8. Search Strategy Interface ---

"""
    search!(strategy::AbstractSearchStrategy, obj_func::AbstractObjectiveFunction, 
           bounds::Dict)::AbstractSearchResult

Execute parameter search using the given strategy, objective function, and bounds.
Must be implemented by all concrete search strategies.
"""
function search!(strategy::AbstractSearchStrategy, obj_func::AbstractObjectiveFunction, 
                bounds::Dict)::AbstractSearchResult
    error("search! must be implemented for $(typeof(strategy))")
end

"""
    get_best_parameters(result::AbstractSearchResult)::Dict

Extract the best parameters found during search.
Must be implemented by all concrete search results.
"""
function get_best_parameters(result::AbstractSearchResult)::Dict
    error("get_best_parameters must be implemented for $(typeof(result))")
end

"""
    get_search_history(result::AbstractSearchResult)::Vector

Get the search history from a search result.
Optional interface - returns empty vector if not implemented.
"""
function get_search_history(result::AbstractSearchResult)::Vector
    @warn "get_search_history not implemented for $(typeof(result))"
    return []
end

# --- 9. Data Provider Interface ---

"""
    load_data(provider::AbstractDataProvider, config::Dict)::Any

Load data using the given provider and configuration.
Must be implemented by all concrete data providers.
"""
function load_data(provider::AbstractDataProvider, config::Dict)::Any
    error("load_data must be implemented for $(typeof(provider))")
end

"""
    save_data(provider::AbstractDataProvider, data::Any, config::Dict)

Save data using the given provider and configuration.
Optional interface - not all providers need to support saving.
"""
function save_data(provider::AbstractDataProvider, data::Any, config::Dict)
    error("save_data not implemented for $(typeof(provider))")
end

"""
    validate_data(provider::AbstractDataProvider, data::Any)::ValidationResult

Validate data format and content.
Optional interface - provides default implementation.
"""
function validate_data(provider::AbstractDataProvider, data::Any)::ValidationResult
    return ValidationResult(is_valid = true)
end

# --- 10. Plugin System Interface ---

"""
    AbstractPlugin

Base abstract type for plugins that extend the system functionality.
"""
abstract type AbstractPlugin <: AbstractModelComponent end

"""
    PluginManager

Manages registration and lifecycle of plugins.
"""
mutable struct PluginManager
    plugins::Dict{String, AbstractPlugin}
    active_plugins::Set{String}
    
    PluginManager() = new(Dict{String, AbstractPlugin}(), Set{String}())
end

"""
    register_plugin!(manager::PluginManager, name::String, plugin::AbstractPlugin)

Register a plugin with the plugin manager.
"""
function register_plugin!(manager::PluginManager, name::String, plugin::AbstractPlugin)
    if haskey(manager.plugins, name)
        @warn "Plugin $name already registered - overwriting"
    end
    
    manager.plugins[name] = plugin
    @info "Plugin $name registered successfully"
    
    return manager
end

"""
    activate_plugin!(manager::PluginManager, name::String)

Activate a registered plugin.
"""
function activate_plugin!(manager::PluginManager, name::String)
    if !haskey(manager.plugins, name)
        error("Plugin $name is not registered")
    end
    
    push!(manager.active_plugins, name)
    @info "Plugin $name activated"
    
    return manager
end

"""
    deactivate_plugin!(manager::PluginManager, name::String)

Deactivate an active plugin.
"""
function deactivate_plugin!(manager::PluginManager, name::String)
    delete!(manager.active_plugins, name)
    @info "Plugin $name deactivated"
    
    return manager
end

"""
    get_active_plugins(manager::PluginManager)::Vector{AbstractPlugin}

Get all currently active plugins.
"""
function get_active_plugins(manager::PluginManager)::Vector{AbstractPlugin}
    return [manager.plugins[name] for name in manager.active_plugins if haskey(manager.plugins, name)]
end

# --- 11. Error Handling Interface ---

"""
    ModelException

Base exception type for all model-related errors.
"""
abstract type ModelException <: Exception end

"""
    SolverException <: ModelException

Exception for solver-related errors.
"""
struct SolverException <: ModelException
    message::String
    solver_type::String
    iteration::Int
    residual::Float64
end

"""
    OptimizationException <: ModelException

Exception for optimization-related errors.
"""
struct OptimizationException <: ModelException
    message::String
    algorithm::String
    parameters::Dict{String, Any}
end

"""
    ConfigurationException <: ModelException

Exception for configuration-related errors.
"""
struct ConfigurationException <: ModelException
    message::String
    config_section::String
    invalid_fields::Vector{String}
end

"""
    DataException <: ModelException

Exception for data-related errors.
"""
struct DataException <: ModelException
    message::String
    data_source::String
    validation_errors::Vector{String}
end

# --- 12. Logging Interface ---

"""
    LogLevel

Enumeration for log levels.
"""
@enum LogLevel DEBUG=1 INFO=2 WARN=3 ERROR=4 CRITICAL=5

"""
    AbstractLogger

Abstract type for logging implementations.
"""
abstract type AbstractLogger <: AbstractModelComponent end

"""
    log_message!(logger::AbstractLogger, level::LogLevel, message::String, metadata::Dict = Dict())

Log a message with the given level and optional metadata.
Must be implemented by concrete logger implementations.
"""
function log_message!(logger::AbstractLogger, level::LogLevel, message::String, metadata::Dict = Dict())
    error("log_message! must be implemented for $(typeof(logger))")
end

# --- 13. Performance Monitoring Interface ---

"""
    PerformanceMetrics

Structure for tracking performance metrics.
"""
@with_kw mutable struct PerformanceMetrics
    wall_time::Float64 = 0.0
    cpu_time::Float64 = 0.0
    memory_usage::Float64 = 0.0
    function_evaluations::Int = 0
    gradient_evaluations::Int = 0
    iterations::Int = 0
    convergence_time::Float64 = 0.0
    custom_metrics::Dict{String, Any} = Dict{String, Any}()
end

"""
    AbstractProfiler

Abstract type for performance profiling implementations.
"""
abstract type AbstractProfiler <: AbstractModelComponent end

"""
    start_profiling!(profiler::AbstractProfiler, operation_name::String)

Start profiling an operation.
Must be implemented by concrete profiler implementations.
"""
function start_profiling!(profiler::AbstractProfiler, operation_name::String)
    error("start_profiling! must be implemented for $(typeof(profiler))")
end

"""
    stop_profiling!(profiler::AbstractProfiler, operation_name::String)::PerformanceMetrics

Stop profiling an operation and return metrics.
Must be implemented by concrete profiler implementations.
"""
function stop_profiling!(profiler::AbstractProfiler, operation_name::String)::PerformanceMetrics
    error("stop_profiling! must be implemented for $(typeof(profiler))")
end

# --- 14. Global Plugin Manager Instance ---

"""
Global plugin manager instance for system-wide plugin management.
"""
const GLOBAL_PLUGIN_MANAGER = PluginManager()

# --- 15. Utility Functions ---

"""
    check_interface_compliance(component::AbstractModelComponent, interface_type::Type)::Bool

Check if a component implements the required interface methods.
"""
function check_interface_compliance(component::AbstractModelComponent, interface_type::Type)::Bool
    required_methods = get_required_methods(interface_type)
    
    for method_name in required_methods
        if !hasmethod(getfield(Base, method_name), (typeof(component),))
            @warn "Component $(typeof(component)) missing required method: $method_name"
            return false
        end
    end
    
    return true
end

"""
    get_required_methods(interface_type::Type)::Vector{Symbol}

Get the list of required methods for an interface type.
"""
function get_required_methods(interface_type::Type)::Vector{Symbol}
    if interface_type == AbstractSolver
        return [:solve!, :initialize!, :validate]
    elseif interface_type == AbstractObjectiveFunction
        return [:evaluate, :initialize!, :validate]
    elseif interface_type == AbstractSearchStrategy
        return [:search!, :initialize!, :validate]
    elseif interface_type == AbstractDataProvider
        return [:load_data, :initialize!, :validate]
    else
        return [:initialize!, :validate]
    end
end

"""
    create_component_registry()::Dict{String, Type}

Create a registry of available component types.
"""
function create_component_registry()::Dict{String, Type}
    return Dict{String, Type}(
        "AbstractSolver" => AbstractSolver,
        "AbstractObjectiveFunction" => AbstractObjectiveFunction,
        "AbstractSearchStrategy" => AbstractSearchStrategy,
        "AbstractDataProvider" => AbstractDataProvider,
        "AbstractOptimizer" => AbstractOptimizer
    )
end
