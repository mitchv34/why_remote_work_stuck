# Distributed MPI Parameter Search for Structural Model - STANDALONE VERSION
# This script runs from a self-contained directory with all data and configs,
# but uses the original project environment for Julia packages.

# --- 1. Preamble and Setup ---
using Pkg
# STANDALONE MODIFICATION: Use current directory as project path, original for Julia env
const STANDALONE_DIR = get(ENV, "SEARCH_PROJECT_PATH", pwd())
const ORIGINAL_JULIA_PROJECT = get(ENV, "JULIA_PROJECT", "/project/high_tech_ind/searching-flexibility")

# Only activate if no project already set (fallback for interactive use)
if Base.active_project() === nothing
    @info "No active project detected, activating Julia project at $(ORIGINAL_JULIA_PROJECT)"
    Pkg.activate(ORIGINAL_JULIA_PROJECT; io=devnull)
end

# Use standalone directory for all data/config paths
const PROJECT_PATH = STANDALONE_DIR

"""
Simplified configuration selection (2025-09 refactor):
  * Always use the standalone directory's `optimization_config.yaml`.
  * Year is determined ONLY by the environment variable TARGET_YEAR (or ARGS fallback / default 2024).
  * Any `target_year` key inside the YAML is ignored/overwritten to avoid silent mismatch.
  * Previous logic that auto-switched to `optimization_config_<year>_all_free.yaml` has been removed
    to reduce ambiguity.
"""
const VALID_YEARS = Set(["2019", "2024"])  # keep for validation

function parse_arguments()
    # Priority: ENV[TARGET_YEAR] > first positional argument > DEFAULT_TARGET_YEAR env > hardcoded 2024
    year_candidate = let env_year = get(ENV, "TARGET_YEAR", nothing)
        if env_year !== nothing && !isempty(strip(env_year))
            strip(env_year)
        elseif length(ARGS) >= 1
            ARGS[1]
        else
            get(ENV, "DEFAULT_TARGET_YEAR", "2024")
        end
    end
    if !(year_candidate in VALID_YEARS)
        println("Error: TARGET_YEAR (resolved value=$(year_candidate)) must be one of $(collect(VALID_YEARS))")
        exit(1)
    end
    yr_int = parse(Int, year_candidate)
    source = haskey(ENV, "TARGET_YEAR") ? "environment variable TARGET_YEAR" : (length(ARGS) >= 1 ? "command line argument" : "default value")
    # Always point to single config file
    cfg_path = joinpath(PROJECT_PATH, "optimization_config.yaml")
    return yr_int, cfg_path, source
end

TARGET_YEAR_ARG, CONFIG_PATH, TARGET_YEAR_SOURCE = parse_arguments()

# Allow explicit override only if non-empty; empty means use computed one.
if haskey(ENV, "CONFIG_PATH") && !isempty(strip(ENV["CONFIG_PATH"]))
    CONFIG_PATH = ENV["CONFIG_PATH"]
end

# Load required packages
using Distributed
using SlurmClusterManager
using YAML, Printf, Random
using Statistics, LinearAlgebra
using InteractiveUtils # for @which in debugging logs
using Dates
using JSON3
using DataFrames, CSV  # Needed on master for closed-circuit parameter CSV loading
using QuasiMonteCarlo

using Logging; global_logger(SimpleLogger(stderr, Logging.Error)) # suppress overly verbose logs from workers

# Include legacy GA utilities for compatibility if needed by downstream calls
try
    include("legacy/SearchUtilities.jl")
    include("legacy/DistributedSearch.jl")
catch e
    @warn "Legacy GA utilities not loaded: $e"
end

# Get job ID from SLURM environment
JOB_ID = get(ENV, "SLURM_JOB_ID", "unknown")

println("Starting Distributed Global Optimization Routine - MODIFIED VERSION")
println("=" ^ 50)
println("Julia version: $(VERSION)")
println("Job ID: $JOB_ID")
println("Number of available cores from SLURM: ", get(ENV, "SLURM_NTASKS", "Unknown"))
println("Start time: $(Dates.now())")

# --- 2. MPI Cluster Setup ---
# Add all workers allocated by SLURM
const SYSIMAGE_PATH = get(ENV, "SYSIMG_PATH", joinpath(ORIGINAL_JULIA_PROJECT, "sysimage/SearchingFlexibility_sysimage.so"))
if haskey(ENV, "SLURM_NTASKS")
    requested_tasks = parse(Int, ENV["SLURM_NTASKS"])  # total tasks allocated
    cpus_per_task = try parse(Int, get(ENV, "SLURM_CPUS_PER_TASK", "1")) catch; 1 end
    if get(ENV, "FORCE_SINGLE_PROCESS", "0") == "1"
        println("FORCE_SINGLE_PROCESS=1: Skipping worker launch; running single process.")
    elseif requested_tasks == 1 && cpus_per_task > 1
        # Single Slurm task but many CPUs -> spawn local workers to use cores
        println("Single-task allocation detected with $cpus_per_task CPUs; launching local workers.")
        desired_workers = max(cpus_per_task - 1, 1)  # leave 1 for master
        
        # Construct exeflags properly - use original Julia project for packages
        local exeflags = ["--startup-file=no", "--project=$(ORIGINAL_JULIA_PROJECT)"]
        if isfile(SYSIMAGE_PATH) && get(ENV, "DISABLE_CUSTOM_SYSIMAGE", "0") != "1"
            push!(exeflags, "--sysimage=$(SYSIMAGE_PATH)")
        else
            println("⚠️  Sysimage disabled or missing -> JIT compile.")
        end
        push!(exeflags, "-e", "ENV[\"JULIA_PKG_PRECOMPILE_AUTO\"]=\"0\"")
        println("[DEBUG] Worker exeflags: \n  $(join(exeflags, " "))")
        
        incremental = get(ENV, "INCREMENTAL_WORKERS", "1") == "1"
        if incremental
            println("[DEBUG] Incremental worker spawn enabled (desired=$desired_workers)")
            local failures = 0
            for k in 1:desired_workers
                try
                    addprocs(1; exeflags=exeflags)
                    wid = workers()[end]
                    proj_info = remotecall_fetch(() -> (Base.active_project(), get(ENV, "JULIA_PROJECT", "<none>")), wid)
                    has_df = remotecall_fetch(() -> isdefined(Main, :DataFrames), wid)
                    println("  ✓ Added worker #$k (id=$wid) active_project=$(proj_info[1]) JULIA_PROJECT=$(proj_info[2]) DataFrames_loaded=$(has_df)")
                catch e
                    failures += 1
                    println("  ❌ Failed adding worker #$k: $e")
                    showerror(stdout, e, catch_backtrace()); println() ; flush(stdout)
                    # Stop early if first few fail to avoid long composite exceptions
                    if failures >= 2
                        println("[ABORT] Multiple worker launch failures; stopping incremental addition at k=$k.")
                        break
                    end
                end
            end
            println("[RESULT] nworkers()=$(nworkers()) (target=$desired_workers)")
        else
            println("[DEBUG] Incremental worker spawn disabled; attempting bulk add of $desired_workers workers")
            try
                addprocs(desired_workers; exeflags=exeflags)
                println("✓ Added $(desired_workers) local workers (IDs: $(workers()))")
            catch e
                println("❌ Local worker launch failed: $e")
                showerror(stdout, e, catch_backtrace()); println()
            end
        end
    else
        println("Attempting to launch SlurmManager with SLURM_NTASKS=$requested_tasks ...")
        try
            local exeflags = ["--startup-file=no", "--project=$(ORIGINAL_JULIA_PROJECT)"]
            if isfile(SYSIMAGE_PATH) && get(ENV, "DISABLE_CUSTOM_SYSIMAGE", "0") != "1"
                push!(exeflags, "--sysimage=$(SYSIMAGE_PATH)")
            else
                println("⚠️  Sysimage disabled or missing -> JIT compile.")
            end
            push!(exeflags, "-e", "ENV[\"JULIA_PKG_PRECOMPILE_AUTO\"]=\"0\"")
            addprocs(SlurmManager(); exeflags=exeflags)
            sleep(2)
            println("✓ Workers added: $(nworkers()) (IDs: $(workers()))")
            if nworkers() == 0
                println("⚠️  SlurmManager added 0 workers unexpectedly.")
                node_list = get(ENV, "SLURM_JOB_NODELIST", "<unknown>")
                println("SLURM context: NTASKS=$(requested_tasks) CPUS_PER_TASK=$(cpus_per_task) NODELIST=$(node_list)")
                println("ABORT: Not falling back to local addprocs for a multi-task job.")
                println("Hint: Verify srun works on nodes and versions match the sysimage (set DISABLE_CUSTOM_SYSIMAGE=1 to test without it).")
                exit(2)
            end
        catch e
            println("❌ SlurmManager launch failed: $e")
            showerror(stdout, e, catch_backtrace()); println(); flush(stdout)
            # Avoid unsafe fallback to huge number of local workers when a multi-task SLURM job fails
            if requested_tasks > 1
                println("ABORT: Multi-task allocation detected (SLURM_NTASKS=$(requested_tasks)). Not falling back to local workers.")
                println("Hint: Ensure all workers use the same Julia version as the sysimage and that SlurmClusterManagers is available on nodes.")
                exit(2)
            end
            # For single-task allocations, add a modest number of local workers based on CPUs per task
            local_workers = max(min(cpus_per_task - 1, 8), 1)
            try
                local exeflags = ["--startup-file=no", "--project=$(ORIGINAL_JULIA_PROJECT)"]
                if isfile(SYSIMAGE_PATH) && get(ENV, "DISABLE_CUSTOM_SYSIMAGE", "0") != "1"
                    push!(exeflags, "--sysimage=$(SYSIMAGE_PATH)")
                end
                push!(exeflags, "-e", "ENV[\"JULIA_PKG_PRECOMPILE_AUTO\"]=\"0\"")
                addprocs(local_workers; exeflags=exeflags)
                println("✓ Fallback local workers added: $(nworkers())")
            catch e2
                println("❌ Fallback local addprocs also failed: $e2")
            end
        end
    end
else
    println("⚠️  SLURM_NTASKS not found, running on single process")
end

# --- 3. Load model on all workers ---
# Define PROJECT_PATH on all workers first - STANDALONE MODIFICATION: Use current directory
@everywhere const PROJECT_PATH = get(ENV, "SEARCH_PROJECT_PATH", pwd())

@everywhere begin
    # Workers inherit project from --project exeflags; fallback only if missing
    if get(ENV, "JULIA_PROJECT", nothing) === nothing
        using Pkg
        try
            Pkg.activate(PROJECT_PATH; io=devnull)
        catch
        end
    end

    # Set paths - STANDALONE MODIFICATION: Use current standalone directory
    const ROOT = get(ENV, "SEARCH_PROJECT_PATH", pwd())
    const MODEL_DIR = joinpath(ROOT, "src", "structural_model")
    
    # Load required packages on workers
    using YAML, Printf, Random
    using Statistics, LinearAlgebra, Dates
    using DataFrames, CSV, Arrow
    using FixedEffectModels
    
    # Try to disable progress bars from FixedEffectModels
    try
        if hasproperty(FixedEffectModels, :setprogress!)
            FixedEffectModels.setprogress!(false)
        end
    catch
    end
    
    # Load Suppressor to silence stdout/stderr from noisy inner libraries
    try
        using Suppressor
    catch
    end
    try
        using Vcov
    catch
        # optional
    end
    
    # Include model files directly (same as local_search.jl approach)
    include(joinpath(MODEL_DIR, "ModelSetup.jl"))
    include(joinpath(MODEL_DIR, "ModelSolver.jl"))  
    include(joinpath(MODEL_DIR, "ModelEstimation.jl"))
    
    # Include the optimization objective function on all workers
    include(joinpath(PROJECT_PATH, "src", "OptimizationObjective.jl"))
    flush(stdout)
    
    # Context variables for optimization (to be distributed by main process)
    global OPTIMIZATION_CONTEXT = nothing
end

println("✓ Model loaded on all workers")

println("Using configuration file: $CONFIG_PATH")

# Load search configuration
if !isfile(CONFIG_PATH)
    println("Configuration file not found: $CONFIG_PATH")
    exit(1)
else
    global const CONFIG_DICT = YAML.load_file(CONFIG_PATH)
    config = CONFIG_DICT
end

config_year = get(config, "target_year", nothing)
if TARGET_YEAR_SOURCE == "configuration default"
    if config_year === nothing
        YEAR = TARGET_YEAR_ARG
        config["target_year"] = YEAR
    else
        YEAR = config_year
        TARGET_YEAR_SOURCE = "configuration file"
    end
else
    YEAR = TARGET_YEAR_ARG
    if config_year !== nothing && config_year != YEAR
        println("⚠️  Overriding config target_year=$(config_year) with $YEAR from $TARGET_YEAR_SOURCE")
    end
    config["target_year"] = YEAR
end
println("Target year set to: $YEAR (from $TARGET_YEAR_SOURCE)")

# --- 4. Setup optimization context (following local_search.jl approach) ---
println("🔧 Setting up optimization context...")

# Expand placeholders
function _expand(path)
    path === nothing && return nothing
    if occursin("{target_year}", path)
        path = replace(path, "{target_year}" => string(YEAR))
    end
    return isabspath(path) ? path : joinpath(PROJECT_PATH, path)
end

# Modify config grid to use the appropriate target year for psi data
ψ_data = get(get(config, "ModelGrids", Dict()), "ψ_data", nothing)
if ψ_data !== nothing
    ψ_data_expanded = _expand(ψ_data)
    if isfile(ψ_data_expanded)
        println("Using ψ distribution data from: $(ψ_data_expanded)")
        config["ModelGrids"]["ψ_data"] = ψ_data_expanded
    else
        println("Warning: Specified ψ_data file not found at $(ψ_data_expanded); check configuration.")
    end
end

# Load target moments
tm_cfg = config["TargetMoments"]
data_file = _expand(get(tm_cfg, "data_file", nothing))
moments_to_use = get(tm_cfg, "moments_to_use", String[])
@assert data_file !== nothing && isfile(data_file) "Missing target moments at $data_file"

data_yaml = YAML.load_file(data_file)
# Handle multiple possible YAML structures for compatibility
if haskey(data_yaml, "DataMoments")
    data_moments = data_yaml["DataMoments"]
elseif haskey(data_yaml, "moments")
    data_moments = data_yaml["moments"]
else
    data_moments = data_yaml  # fallback for flat structure
end

TARGET_MOMENTS = Dict{Symbol,Float64}()
for m in moments_to_use
    if haskey(data_moments, m)
        v = try Float64(data_moments[m]) catch; NaN end
        isfinite(v) && (TARGET_MOMENTS[Symbol(m)] = v)
    end
end
@assert !isempty(TARGET_MOMENTS) "No valid target moments found"

# Debug: Print target moments information
println("\n📊 TARGET MOMENTS DEBUG INFO:")
println("Number of target moments loaded: $(length(TARGET_MOMENTS))")
println("Target moments list:")
for (i, (moment, value)) in enumerate(TARGET_MOMENTS)
    println("  $i. $moment = $value")
end
println()

# Weighting matrix handling
# ---------------------------------------------------------------------------
# Weighting matrix handling (simplified, comment/uncomment driven)
# ---------------------------------------------------------------------------
# We look only at the TargetMoments.weighting_matrix string (or env override):
#   1. If env USE_IDENTITY_WEIGHTING=1 OR token == "identity" -> Identity
#   2. If token contains "bootstrap_moment_std_inv" -> CSV with two columns:
#        moment, std_inv (or diagonal entry)  => build diagonal W[i,i] = value
#   3. If token contains "bootstrap_smm_weighting_matrix" -> load full square CSV matrix
#        (assumed header row gives moment ordering; if first column is moment names we drop it)
#   4. Otherwise fallback to identity with a warning.
# Notes:
#   - No weighting_mode key used anymore; switching is by commenting/uncommenting in YAML.
#   - We always align columns/rows to the TARGET_MOMENTS order; any missing moment gets weight 1.0.

n_moments = length(TARGET_MOMENTS)
MOMENT_ORDER = collect(keys(TARGET_MOMENTS))

tm_cfg_spec = get(config, "TargetMoments", Dict())
raw_wm_spec = get(tm_cfg_spec, "weighting_matrix", nothing)
use_identity_env = get(ENV, "USE_IDENTITY_WEIGHTING", "0") in ("1", "true", "yes")

function _build_identity(n)
    println("✓ Using IDENTITY weighting matrix ($n, $n)" * (use_identity_env ? " (env override)" : ""))
    return Matrix{Float64}(I, n, n)
end

if use_identity_env
    WEIGHTING_MATRIX = _build_identity(n_moments)
else
    if raw_wm_spec === nothing
        @warn "No weighting_matrix token found; using identity"
        WEIGHTING_MATRIX = _build_identity(n_moments)
    else
        wm_token = String(raw_wm_spec)
        lower_token = lowercase(wm_token)
        if lower_token == "identity" || lower_token == "i"
            WEIGHTING_MATRIX = _build_identity(n_moments)
        elseif occursin("bootstrap_moment_std_inv", lower_token)
            # Expect a CSV with columns: moment, std_inv (or similar naming)
            path = replace(wm_token, "{target_year}" => string(YEAR))
            full_path = _expand(path)
            println("📊 Loading diagonal inverse std weights from: $full_path")
            if !isfile(full_path)
                @warn "Weights file $full_path not found; falling back to identity"
                WEIGHTING_MATRIX = _build_identity(n_moments)
            else
                dfW = DataFrame(CSV.File(full_path))
                # Try to detect columns
                # DataFrames do not support haskey(df, ::Symbol); check membership in names instead
                col_moment = (:moment in names(dfW)) ? :moment : names(dfW)[1]
                # second column assumed value
                col_value = length(names(dfW)) >= 2 ? names(dfW)[2] : names(dfW)[1]
                weight_dict = Dict(Symbol(row[col_moment]) => Float64(row[col_value]) for row in eachrow(dfW))
                WEIGHTING_MATRIX = zeros(Float64, n_moments, n_moments)
                for (i, moment) in enumerate(MOMENT_ORDER)
                    w = get(weight_dict, moment, 1.0)
                    WEIGHTING_MATRIX[i,i] = w
                    println("  ✓ $moment: weight=$(w)")
                end
                println("✓ Using diagonal weighting matrix from std_inv file: ", size(WEIGHTING_MATRIX))
            end
        elseif occursin("bootstrap_smm_weighting_matrix", lower_token)
            path = replace(wm_token, "{target_year}" => string(YEAR))
            full_path = _expand(path)
            println("📊 Loading full SMM weighting matrix from: $full_path")
            if !isfile(full_path)
                @warn "Full weighting matrix $full_path not found; using identity"
                WEIGHTING_MATRIX = _build_identity(n_moments)
            else
                dfW = DataFrame(CSV.File(full_path))
                mat = Matrix{Float64}(dfW)
                # If matrix includes a first column of moment names (non-numeric), attempt to drop
                if eltype(mat) != Float64 || size(mat,1) != size(mat,2)
                    # Try alternative: remove first column if DataFrame has one string column
                    if eltype(dfW[!,1]) <: AbstractString
                        mat = Matrix{Float64}(dfW[:,2:end])
                    end
                end
                if size(mat,1) != size(mat,2) || size(mat,1) != n_moments
                    @warn "Loaded matrix size $(size(mat)) does not match number of target moments $n_moments; using identity"
                    WEIGHTING_MATRIX = _build_identity(n_moments)
                else
                    WEIGHTING_MATRIX = mat
                    println("✓ Using full weighting matrix: ", size(WEIGHTING_MATRIX))
                end
            end
        else
            @warn "Unrecognized weighting_matrix token '$wm_token'; using identity"
            WEIGHTING_MATRIX = _build_identity(n_moments)
        end
    end
end

println("📋 MOMENT ORDER:")
for (i, moment) in enumerate(MOMENT_ORDER)
    println("  $i. $moment")
end
println()

# Set simulation data path
SIM_DATA_PATH = _expand(get(tm_cfg, "simulated_data", nothing))
@assert SIM_DATA_PATH !== nothing && isfile(SIM_DATA_PATH) "Missing simulated data at $SIM_DATA_PATH"

# Get parameter names from config
if haskey(config, "OptimizationParameters")
    opt_params = config["OptimizationParameters"]
    param_names = opt_params["names"]
else
    error("OptimizationParameters section not found in config")
end

# Pre-compute model configurations and simulation scaffolding for optimization
println("🔧 Pre-computing model configurations and simulation scaffolding...")

# Validate required functions are available
required_functions = [
    :initializeModel, 
    :solve_model,
    :simulate_model_data, 
    :compute_model_moments_from_simulation, 
    :update_primitives_results, 
    :compute_distance
]
missing_functions = [f for f in required_functions if !isdefined(Main, f)]
if !isempty(missing_functions)
    error("Missing required functions: $(missing_functions). Make sure all model code is loaded.")
end
println("✓ All required functions available: $(required_functions)")

# Initialize base model configuration once
prim_base, res_base = Main.initializeModel(config)
println("✓ Base model configuration initialized")

# Load simulation scaffolding dataframe once  
sim_df_scaffold = try
    # Try to use a dedicated scaffold loading function if available
    if isdefined(Main, :load_simulation_scaffold)
        Main.load_simulation_scaffold(SIM_DATA_PATH)
    else
        # Fallback: load full simulation data as scaffold
        using Arrow
        Arrow.Table(SIM_DATA_PATH) |> DataFrame
    end
catch e
    @warn "Failed to load simulation scaffold, will use path-based approach: $e"
    nothing
end

if sim_df_scaffold !== nothing
    println("✓ Simulation scaffolding dataframe loaded: $(nrow(sim_df_scaffold)) rows")
else
    println("⚠ Using path-based simulation loading (less efficient)")
end

# Create SolverConfig from the ModelSolverOptions in the config dictionary
solver_opts = get(config, "ModelSolverOptions", Dict())
solver_config = SolverConfig{Float64}(
    tol = get(solver_opts, "tol", 1e-6),
    max_iter = get(solver_opts, "max_iter", 250000),
    verbose = get(solver_opts, "verbose", false),
    print_freq = get(solver_opts, "print_freq", 100),
    λ_S_init = get(solver_opts, "lambda_S_init", 0.01),
    λ_u_init = get(solver_opts, "lambda_u_init", 0.01),
    initial_S = get(solver_opts, "initial_S", nothing)
)

# Build optimized Optimization.jl parameter pack
optimization_context = (
    param_names      = param_names,              # Name of the parameters to be estimated 
    model_config     = (prim_base, res_base),    # Pre-computed base model
    solver_config    = solver_config,            # SolverConfig struct with solver configuration
    target_moments   = TARGET_MOMENTS,           # Target moments dict
    sim_df_scaffold  = sim_df_scaffold,          # Pre-loaded simulation dataframe (or nothing)
    sim_data_path    = SIM_DATA_PATH,            # Fallback path for simulation data
    weighting_matrix = WEIGHTING_MATRIX,         # Weighting matrix
    moment_order     = MOMENT_ORDER,             # Moment ordering
)

println("✓ Optimization context ready:")
println("  - Parameters: ", param_names)
println("  - Target moments: ", length(TARGET_MOMENTS))
println("  - Base model config: Pre-computed ($(typeof(prim_base)), $(typeof(res_base)))")
println("  - Simulation scaffold: ", sim_df_scaffold === nothing ? "Path-based fallback" : "$(nrow(sim_df_scaffold)) rows pre-loaded")
println("  - Weighting matrix: ", size(WEIGHTING_MATRIX))

# --- 5. Distribute optimization context to all workers ---
@everywhere function set_optimization_context(context)
    global OPTIMIZATION_CONTEXT = context
end

# Send the optimization context to all workers
if nworkers() > 0
    @sync @distributed for w in workers()
        remotecall_wait(set_optimization_context, w, optimization_context)
    end
    println("✓ Optimization context distributed to all $(nworkers()) workers")
else
    @everywhere global OPTIMIZATION_CONTEXT = $(optimization_context)
    println("✓ Optimization context loaded on main process")
end

# --- 6. Define objective function on all workers using OptimizationObjective.jl ---
@everywhere function evaluate_parameter_vector(params::Vector{Float64}, param_names; return_moments::Bool = false)
    """
    Evaluate a parameter vector using OptimizationObjective.jl interface.
    This replaces the embedded objective function with the standardized approach.
    
    Returns: 
    - if return_moments=false: objective_value
    - if return_moments=true: (objective_value, moments_dict)
    """
    try
        # Check that context is available
        if OPTIMIZATION_CONTEXT === nothing
            if return_moments
                # Create empty NaN structure - we don't have target_moments structure here
                return 7e9, Dict{Symbol, Float64}()
            else
                return 7e9
            end
        end
        
        # Use OptimizationObjective.jl for evaluation
        if return_moments
            objective_value, moments = optimization_objective(params, OPTIMIZATION_CONTEXT; return_moments=true)
            # Return finite objective or penalty
            if isfinite(objective_value)
                return objective_value, moments
            else
                # Create consistent NaN moment structure
                nan_moments = Dict(k => NaN for k in keys(OPTIMIZATION_CONTEXT.target_moments))
                return 7e9, nan_moments
            end
        else
            objective_value = optimization_objective(params, OPTIMIZATION_CONTEXT; return_moments=false)
            # Return finite objective or penalty
            return isfinite(objective_value) ? objective_value : 7e9
        end
        
    catch e
        # Return large penalty on error (silently unless VERBOSE_EVAL=1)
        verbose = get(ENV, "VERBOSE_EVAL", "0") == "1"
        if verbose
            println("ERROR in evaluate_parameter_vector on worker $(myid()): $e")
        end
        if return_moments
            # Try to create consistent NaN structure if context is available
            if OPTIMIZATION_CONTEXT !== nothing
                nan_moments = Dict(k => NaN for k in keys(OPTIMIZATION_CONTEXT.target_moments))
                return 7e9, nan_moments
            else
                return 7e9, Dict{Symbol, Float64}()
            end
        else
            return 7e9
        end
    end
end

# Helper function to sanitize NaN values for JSON serialization
function sanitize_nan_values(data)
    """
    Recursively replace NaN and Inf values with JSON-safe alternatives
    """
    if isa(data, Dict)
        return Dict(k => sanitize_nan_values(v) for (k, v) in data)
    elseif isa(data, Array)
        return [sanitize_nan_values(x) for x in data]
    elseif isa(data, Number)
        if isnan(data)
            return nothing  # JSON null
        elseif isinf(data)
            return data > 0 ? 1e10 : -1e10  # Large finite numbers
        else
            return data
        end
    else
        return data
    end
end

# --- 7. Test objective function ---
# Use midpoints of bounds from optimization_config.yaml for initial test
const DEFAULT_TEST_PARAM_MAP = Dict(
    "aₕ" => 0.75,      # mid of [-0.5, 2.0]
    "bₕ" => 1.25,      # mid of [-0.5, 3.0]
    "c₀" => -4.5,      # mid of [-6.5, -2.5]
    "μ" => -5.0,       # mid of [-7.0, -3.0]
    "χ" => 6.0,        # kept as is (parameter not in bounds)
    "ν" => -0.75,      # mid of [-2.5, 1.0]
    "ψ₀" => -3.25,     # mid of [-5.0, -1.5]
    "ϕ" => -0.75,      # mid of [-2.5, 1.0]
    "κ₀" => 5.05,      # mid of [0.1, 10.0]
    "A₁" => 5.05,      # mid of [0.1, 10.0]
    "ρ" => -0.5,       # mid of [-2.5, 1.5]
)

# --- 8. Auto-Bound Expansion Helper Function ---
"""
Checks if elite individuals are clustered at the parameter boundaries and expands
the bounds if necessary. This function modifies bounds and counts in place.
"""
function check_and_expand_bounds!(
    lower_bounds::Vector{Float64}, 
    upper_bounds::Vector{Float64},
    expansion_counts::Dict{String, Int},
    population::Vector{Vector{Float64}},
    sorted_indices::Vector{Int},
    param_names::Vector{String},
    config::Dict,
    current_gen::Int
)
    # 1. Check if the feature is enabled and past the warmup period
    is_enabled = get(config, "enabled", false)
    min_generations = get(config, "min_generations", 10)
    if !is_enabled || current_gen <= min_generations
        return
    end

    # 2. Get configuration settings
    edge_share_threshold = get(config, "population_edge_share", 0.15)
    edge_fraction = get(config, "edge_fraction", 0.02)
    expansion_factor = get(config, "expansion_factor", 1.5)
    max_expansions = get(config, "max_expansions_per_param", 5)
    global_lower_caps = get(config, "global_lower_caps", Dict())
    global_upper_caps = get(config, "global_upper_caps", Dict())

    # 3. Identify the elite population
    elite_population = [population[i] for i in sorted_indices[1:max(1, Int(floor(0.1 * length(population))))]] # Check top 10%
    n_elite_check = length(elite_population)

    # Track expansions for summary logging
    expansions_this_gen = String[]

    # 4. Loop through each parameter to check its bounds
    for i in 1:length(param_names)
        param_name = param_names[i]
        current_range = upper_bounds[i] - lower_bounds[i]
        
        # Define the "edge zone"
        lower_edge_zone = lower_bounds[i] + edge_fraction * current_range
        upper_edge_zone = upper_bounds[i] - edge_fraction * current_range

        # Count elites at each edge
        at_lower_edge = count(ind -> ind[i] <= lower_edge_zone, elite_population)
        at_upper_edge = count(ind -> ind[i] >= upper_edge_zone, elite_population)

        old_lower = lower_bounds[i]
        old_upper = upper_bounds[i]
        expanded = false

        # --- Check and expand LOWER bound ---
        if at_lower_edge / n_elite_check >= edge_share_threshold
            if expansion_counts[param_name] < max_expansions
                new_bound = old_lower - (expansion_factor - 1.0) * current_range
                
                # Enforce global cap
                cap = get(global_lower_caps, param_name, -Inf)
                new_bound = max(new_bound, cap)

                if new_bound < old_lower
                    lower_bounds[i] = new_bound
                    expansion_counts[param_name] += 1
                    expanded = true
                end
            end
        end

        # --- Check and expand UPPER bound ---
        if at_upper_edge / n_elite_check >= edge_share_threshold
            if expansion_counts[param_name] < max_expansions
                new_bound = old_upper + (expansion_factor - 1.0) * current_range

                # Enforce global cap
                cap = get(global_upper_caps, param_name, Inf)
                new_bound = min(new_bound, cap)

                if new_bound > old_upper
                    upper_bounds[i] = new_bound
                    expansion_counts[param_name] += 1
                    expanded = true
                end
            end
        end

        # Track this expansion for summary
        if expanded
            push!(expansions_this_gen, " - $(param_name): [$(round(old_lower, digits=3)), $(round(old_upper, digits=3))] -> [$(round(lower_bounds[i], digits=3)), $(round(upper_bounds[i], digits=3))]")
        end
    end

    # Print summary if any expansions occurred
    if !isempty(expansions_this_gen)
        println("📈 Bound Expansion Triggered (Gen $current_gen):")
        for expansion_msg in expansions_this_gen
            println(expansion_msg)
        end
    end
end

# --- 9. Genetic Algorithm Implementation ---
"""
Run a Genetic Algorithm search using the context-based optimization approach.
Returns a final_results Dict matching the structure from the original implementation.

GA features:
  * Real-valued chromosomes (continuous parameters)
  * Elitism: top elite_fraction carried unchanged
  * Tournament selection (size=3) for robustness
  * Blend crossover (uniform convex combination) with crossover_rate
  * Gaussian mutation (per gene) scaled by parameter range * mutation_scale
  * Bounds enforcement via clamping
  * Uses OptimizationObjective.jl for evaluation
  * Automatic bound expansion when elites cluster at edges
"""
function run_ga_search(config::Dict)
    
    # Use GlobalSearchConfig first, then fall back to MPISearchConfig for compatibility
    search_config = get(config, "GlobalSearchConfig", get(config, "MPISearchConfig", Dict()))
    ga_config = search_config["search_options"]

    # Load auto-bound expansion configuration with safe defaults
    auto_bound_config = get(ga_config, "auto_bound_expansion", Dict())
    expansion_enabled = get(auto_bound_config, "enabled", false)
    if expansion_enabled
        println("✅ Auto-bound expansion is ENABLED.")
    else
        println("ℹ️ Auto-bound expansion is DISABLED.")
    end

    population_size = ga_config["population_size"]
    generations = ga_config["n_generations"]
    mutation_rate = ga_config["mutation_rate"]
    mutation_scale = ga_config["mutation_scale"]
    elite_size = ga_config["elite_fraction"]
    crossover_rate = ga_config["crossover_rate"]

    println("\n" * "="^50)
    println("🧬 Starting Genetic Algorithm Search - MODIFIED VERSION")
    println("Generations: $generations, Population: $population_size")
    println("Mutation Rate: $mutation_rate, Mutation Scale: $mutation_scale")
    println("Crossover Rate: $crossover_rate, Elite Size: $elite_size")
    println("="^50 * "\n")

    start_time = Dates.now()

    # --- 1. Initialize Population ---
    # Get parameter bounds from unified config structure
    if haskey(config, "OptimizationParameters")
        opt_params = config["OptimizationParameters"]
        param_names = opt_params["names"]
        bounds_dict = opt_params["bounds"]
    else
        # Fall back to legacy structure
        bounds_dict = search_config["parameters"]["bounds"]
        param_names = collect(keys(bounds_dict))
    end

    # Extract bounds vectors
    lower_bounds = Float64[]
    upper_bounds = Float64[]
    for param_name in param_names
        bounds = bounds_dict[param_name]
        push!(lower_bounds, bounds[1])
        push!(upper_bounds, bounds[2])
    end
    
    n_params = length(param_names)
    param_ranges = upper_bounds - lower_bounds

    # Initialize a dictionary to track expansion counts for each parameter
    expansion_counts = Dict(p => 0 for p in param_names)

    # Generate initial population using Sobol sequence for better coverage
    println("Generating initial population of size $population_size using Sobol sequence...")
    population = try
        sobol_mat = QuasiMonteCarlo.sample(population_size, n_params, SobolSample())
        [sobol_mat[:, i] for i in 1:population_size]
    catch e
        @warn "Sobol sequence generation failed: $e, using random generation"
        [rand(n_params) for _ in 1:population_size]
    end

    # Scale to bounds
    for i in 1:length(population)
        population[i] = lower_bounds + population[i] .* param_ranges
    end
    
    # DIAGNOSTIC: Print first few individuals to verify parameter ranges
    println("\n🔍 DIAGNOSTIC: First 3 individuals in initial population (RAW parameter space):")
    for (idx, ind) in enumerate(population[1:min(3, length(population))])
        println("  Individual $idx:")
        for (param_idx, param_name) in enumerate(param_names)
            raw_val = ind[param_idx]
            # Show what this would transform to in economic space
            econ_val = if param_name == "aₕ"
                exp(raw_val)
            elseif param_name == "bₕ"
                aₕ_raw = ind[findfirst(==("aₕ"), param_names)]
                exp(raw_val + aₕ_raw)
            elseif param_name in ["ψ₀", "ϕ", "ν", "c₀"]
                exp(raw_val)
            elseif param_name == "μ"
                1 + exp(raw_val)
            elseif param_name == "ρ"
                1 - exp(raw_val)
            else
                raw_val
            end
            println("    ", rpad(param_name, 6), ": raw=", rpad(round(raw_val, digits=4), 10), " => econ=", round(econ_val, digits=4))
        end
    end
    println()

    # Track all evaluations for final results
    all_params = Vector{Float64}[]
    all_objectives = Float64[]
    all_moments = Vector{Dict{Symbol, Float64}}()

    # Evolution loop
    best_overall_obj = Inf
    for gen in 1:generations
        try
            gen_start = time()
            
            # Evaluate population using distributed workers
            println("🧬 Generation $gen/$generations: Starting evaluation of $population_size individuals...")
            flush(stdout)  # Ensure output is visible immediately
            
            if nworkers() > 0
                # Distributed evaluation
                println("   Using $(nworkers()) workers for distributed evaluation...")
                results = @distributed (vcat) for individual in population
                    obj, moments = evaluate_parameter_vector(individual, param_names; return_moments=true)
                    [(obj, moments)]
                end
                objectives = [r[1] for r in results]
                moments_list = [r[2] for r in results]
            else
                # Single process evaluation
                println("   Using single process evaluation...")
                results = [evaluate_parameter_vector(individual, param_names; return_moments=true) for individual in population]
                objectives = [r[1] for r in results]
                moments_list = [r[2] for r in results]
            end
            
            # Track all evaluations
            append!(all_params, population)
            append!(all_objectives, objectives)
            append!(all_moments, moments_list)
            
            # Find best in this generation
            best_idx_gen = argmin(objectives)
            best_obj_gen = objectives[best_idx_gen]
            best_overall_obj = min(best_overall_obj, best_obj_gen)
            
            # Calculate statistics
            finite_objectives = filter(isfinite, objectives)
            median_obj = isempty(finite_objectives) ? NaN : median(finite_objectives)
            
            gen_duration = time() - gen_start
            # Compute additional distribution statistics
            q25 = isempty(finite_objectives) ? NaN : quantile(finite_objectives, 0.25)
            q75 = isempty(finite_objectives) ? NaN : quantile(finite_objectives, 0.75)
            iqr_obj = (isfinite(q25) && isfinite(q75)) ? (q75 - q25) : NaN

            # Convergence / solver status proxy: treat objective < penalty_threshold as converged
            # Penalty levels used above: 9e10, 8e10, 7.5e9, 7e9, 6e9, 5e9, 3e9 etc.
            # We pick a conservative threshold just below 7e9 (largest routine penalty before fatal):
            penalty_threshold = 6.9e9
            converged_flags = [isfinite(o) && o < penalty_threshold for o in objectives]
            n_converged = count(identity, converged_flags)
            share_converged = population_size == 0 ? 0.0 : n_converged / population_size

            # Aggregate job_filling_rate and selected moments over converged runs only
            target_moment_syms = [:mean_psi, :mean_alpha, :inperson_share]
            guardrail_moment_syms = [:wage_alpha, :wage_alpha_curvature, :var_logwage]
            # Fallback alternative naming for var(logwage)
            alt_var_logwage_keys = [:var_logwage, :var_logwage_model, :variance_logwage]

            function safe_mean(vals)
                finite_vals = filter(isfinite, vals)
                return isempty(finite_vals) ? NaN : mean(finite_vals)
            end

            job_filling_vals = Float64[]
            moment_accumulator = Dict{Symbol, Vector{Float64}}()
            for k in vcat(target_moment_syms, guardrail_moment_syms)
                moment_accumulator[k] = Float64[]
            end

            for (idx, (flag, mom)) in enumerate(zip(converged_flags, moments_list))
                flag || continue
                if mom isa Dict
                    # job_filling_rate
                    if haskey(mom, :job_filling_rate)
                        v = try Float64(mom[:job_filling_rate]) catch; NaN end
                        push!(job_filling_vals, v)
                    end
                    # target & guardrail moments
                    for k in target_moment_syms
                        if haskey(mom, k)
                            push!(moment_accumulator[k], try Float64(mom[k]) catch; NaN end)
                        end
                    end
                    for k in guardrail_moment_syms
                        if k == :var_logwage
                            # Handle alternative key names
                            found = false
                            for altk in alt_var_logwage_keys
                                if haskey(mom, altk)
                                    push!(moment_accumulator[:var_logwage], try Float64(mom[altk]) catch; NaN end)
                                    found = true; break
                                end
                            end
                            if !found && haskey(mom, k)
                                push!(moment_accumulator[k], try Float64(mom[k]) catch; NaN end)
                            end
                        elseif haskey(mom, k)
                            push!(moment_accumulator[k], try Float64(mom[k]) catch; NaN end)
                        end
                    end
                end
            end

            job_filling_rate_mean = safe_mean(job_filling_vals)

            moment_means = Dict{Symbol, Float64}()
            for (k, vec) in moment_accumulator
                moment_means[k] = safe_mean(vec)
            end

            println("✅ Generation $gen/$generations: best=$(round(best_obj_gen, digits=6)), overall_best=$(round(best_overall_obj, digits=6)), median=$(round(median_obj, digits=6)), IQR=$(round(iqr_obj, digits=6)), converged=$(n_converged)/$(population_size) (share=$(round(share_converged, digits=3))) ($(round(gen_duration, digits=1))s)")
            println("   ↪ job_filling_rate_mean(converged)=$(round(job_filling_rate_mean, digits=6))")
            # Compact line for target moments
            target_line_parts = String[]
            for k in target_moment_syms
                v = get(moment_means, k, NaN)
                push!(target_line_parts, string(k, "=", isnan(v) ? "NaN" : string(round(v, digits=6))))
            end
            println("   ↪ target_moments_mean(converged): " * join(target_line_parts, ", "))
            # Guardrail moments
            guard_line_parts = String[]
            for k in guardrail_moment_syms
                v = get(moment_means, k, NaN)
                push!(guard_line_parts, string(k, "=", isnan(v) ? "NaN" : string(round(v, digits=6))))
            end
            println("   ↪ guardrail_moments_mean(converged): " * join(guard_line_parts, ", "))
            
            # Count failed evaluations for diagnostic
            failed_count = count(x -> !isfinite(x) || x > 7e9, objectives)
            if failed_count > 0
                println("   ⚠️  $failed_count/$population_size evaluations failed")
            end
            
            flush(stdout)  # Ensure all output is visible
            
            # Early termination if last generation
            if gen == generations
                println("🏁 Reached final generation $gen, terminating...")
                break
            end
            
            # --- Selection and Reproduction ---
            println("🧬 Generation $gen: Starting selection and reproduction...")
            
            # Sort by fitness
            sorted_indices = sortperm(objectives)
            
            # Call the bound expansion logic HERE, after sorting and before creating the new population
            if expansion_enabled
                check_and_expand_bounds!(
                    lower_bounds, 
                    upper_bounds, 
                    expansion_counts, 
                    population, 
                    sorted_indices, 
                    param_names, 
                    auto_bound_config, 
                    gen
                )
                # Recalculate ranges in case they changed
                param_ranges = upper_bounds - lower_bounds
            end
            
            # Elite selection
            n_elite = max(1, Int(floor(elite_size * population_size)))
            new_population = [copy(population[sorted_indices[i]]) for i in 1:n_elite]
            println("   Selected $n_elite elite individuals")
            
            # Fill rest with selection, crossover, and mutation
            reproduction_count = 0
            while length(new_population) < population_size
                # Tournament selection (size 3)
                parent1 = tournament_selection(population, objectives, 3)
                
                if rand() < crossover_rate && length(new_population) < population_size - 1
                    parent2 = tournament_selection(population, objectives, 3)
                    child1, child2 = blend_crossover(parent1, parent2)
                    push!(new_population, child1)
                    if length(new_population) < population_size
                        push!(new_population, child2)
                    end
                    reproduction_count += 2
                else
                    push!(new_population, copy(parent1))
                    reproduction_count += 1
                end
            end
            println("   Generated $reproduction_count new individuals")
            
            # Mutation
            mutation_count = 0
            for i in (n_elite + 1):min(length(new_population), population_size)
                if rand() < mutation_rate
                    gaussian_mutate!(new_population[i], param_ranges, mutation_scale)
                    mutation_count += 1
                end
            end
            println("   Applied mutation to $mutation_count individuals")
            
            # Enforce bounds
            for individual in new_population
                for i in 1:length(individual)
                    individual[i] = clamp(individual[i], lower_bounds[i], upper_bounds[i])
                end
            end

            # --- Diversity Maintenance (injected) ---
            # 1. Remove exact duplicates (beyond elites keep the first occurrence)
            seen = Set{Vector{Float64}}()
            dedup_population = Vector{Vector{Float64}}()
            duplicate_count = 0
            for (idx, ind) in enumerate(new_population)
                push_copy = true
                for existing in seen
                    # exact element-wise equality
                    if length(existing) == length(ind) && all(existing .== ind)
                        duplicate_count += 1
                        push_copy = false
                        break
                    end
                end
                if push_copy
                    push!(seen, copy(ind))
                    push!(dedup_population, ind)
                end
            end
            if duplicate_count > 0
                println("   ♻️  Removed $duplicate_count exact duplicates (kept $(length(dedup_population)) unique)")
            end

            # 2. If uniqueness ratio low, inject random samples
            uniqueness_ratio = length(dedup_population) / population_size
            injected = 0
            if uniqueness_ratio < 0.90
                deficit = population_size - length(dedup_population)
                # generate deficit individuals uniformly in bounds
                for _ in 1:deficit
                    rand_vec = [lower_bounds[i] + rand() * (upper_bounds[i] - lower_bounds[i]) for i in 1:n_params]
                    push!(dedup_population, rand_vec)
                end
                injected = deficit
                println("   🌱 Injected $injected fresh individuals (uniqueness_ratio was $(round(uniqueness_ratio,digits=3)))")
            end

            # 3. Effective rank based injection (approx) every 5 generations (skip very early gens)
            if gen % 5 == 0 && gen > 5
                mat_vals = hcat(dedup_population...)
                # shape: n_params x pop
                mat_centered = mat_vals .- mean(mat_vals; dims=2)
                S = svd(mat_centered).S
                S_norm = S ./ sum(S)
                eff_rank = exp(-sum(S_norm .* log.(S_norm .+ 1e-12)))
                println("   🔎 Effective rank ≈ $(round(eff_rank,digits=2)) / $n_params")
                if eff_rank < max(3.0, 0.35 * n_params)
                    extra = Int(ceil(0.25 * population_size))
                    println("   🚀 Low rank detected (< threshold); injecting $extra exploratory individuals")
                    for _ in 1:extra
                        rand_vec = [lower_bounds[i] + rand() * (upper_bounds[i] - lower_bounds[i]) for i in 1:n_params]
                        # light Gaussian noise around random midpoint to increase spread
                        for j in 1:n_params
                            span = (upper_bounds[j] - lower_bounds[j])
                            rand_vec[j] = clamp(rand_vec[j] + 0.05 * span * randn(), lower_bounds[j], upper_bounds[j])
                        end
                        push!(dedup_population, rand_vec)
                    end
                end
                # Re-trim if we overfilled
                if length(dedup_population) > population_size
                    dedup_population = dedup_population[1:population_size]
                end
            end

            new_population = dedup_population

            # Final safety: if after all injections we still have fewer than population_size, top up
            if length(new_population) < population_size
                needed = population_size - length(new_population)
                println("   ⚠️  Diversity pipeline left only $(length(new_population)) individuals; topping up with $needed random draws")
                for _ in 1:needed
                    rand_vec = [lower_bounds[i] + rand() * (upper_bounds[i] - lower_bounds[i]) for i in 1:n_params]
                    push!(new_population, rand_vec)
                end
            end

            # If somehow fewer than 1 (pathological), regenerate full random population
            if isempty(new_population)
                println("   ❗ Empty population encountered; regenerating full random population")
                new_population = [[lower_bounds[i] + rand() * (upper_bounds[i] - lower_bounds[i]) for i in 1:n_params] for _ in 1:population_size]
            end

            # If too large (shouldn't happen except after injections) trim
            if length(new_population) > population_size
                new_population = new_population[1:population_size]
            end

            population = new_population  # already exactly population_size
            println("   ✅ New population ready: $(length(population)) individuals")
            
            # Periodic progress save
            if gen % 10 == 0
                save_final_results_as_monitoring(all_params, all_objectives, all_moments, param_names, gen * population_size, start_time)
            end
            
        catch e
            println("💥 CRITICAL ERROR in Generation $gen:")
            println("Error: $e")
            println("Stack trace:")
            for (exc, bt) in Base.catch_stack()
                showerror(stdout, exc, bt)
                println()
            end
            flush(stdout)
            
            # Try to save partial results before failing
            try
                save_final_results_as_monitoring(all_params, all_objectives, all_moments, param_names, gen * population_size, start_time)
                println("💾 Partial results saved before failure")
            catch save_error
                println("❌ Failed to save partial results: $save_error")
            end
            
            # Re-throw the error to stop execution
            rethrow(e)
        end
    end

    # Final results
    total_evaluations = length(all_objectives)
    duration = Dates.now() - start_time
    
    println("\n" * "="^50)
    println("🏁 GA Search Complete")
    println("Total evaluations: $total_evaluations")
    println("Best objective: $best_overall_obj")
    println("Duration: $duration")
    println("="^50)
    
    # Determine best index and associated params/moments for final results
    valid_indices = findall(x -> isfinite(x) && x < 7e9, all_objectives)
    if isempty(valid_indices)
        best_idx = 1
    else
        local_best_idx = argmin(all_objectives[valid_indices])
        best_idx = valid_indices[local_best_idx]
    end
    best_params_vector = all_params[best_idx]
    best_params_dict = Dict(zip(param_names, best_params_vector))
    best_moments = (1 <= best_idx <= length(all_moments)) ? all_moments[best_idx] : Dict{Symbol,Float64}()

    # Return results in expected format
    return Dict(
        "param_names" => param_names,
        "all_params" => all_params,
        "all_objectives" => all_objectives,
        "all_moments" => all_moments,
        "total_evaluations" => total_evaluations,
        "best_objective" => best_overall_obj,
        "best_params" => best_params_dict,
        "best_moments" => best_moments,
        "start_time" => start_time,
        "end_time" => Dates.now(),
        "duration" => duration
    )
end

# --- GA Helper Functions ---
function tournament_selection(population, objectives, tournament_size)
    """Select individual via tournament selection"""
    tournament_indices = rand(1:length(population), tournament_size)
    best_idx = tournament_indices[argmin(objectives[tournament_indices])]
    return population[best_idx]
end

function blend_crossover(parent1, parent2)
    """Blend crossover (uniform convex combination)"""
    α = rand()
    child1 = α * parent1 + (1 - α) * parent2
    child2 = α * parent2 + (1 - α) * parent1
    return child1, child2
end

function gaussian_mutate!(individual, param_ranges, mutation_scale)
    """Apply Gaussian mutation to individual"""
    for i in 1:length(individual)
        if rand() < (1.0 / length(individual))  # Per-gene mutation probability
            individual[i] += randn() * param_ranges[i] * mutation_scale
        end
    end
    return individual
end

# --- Monitoring and Logging Functions ---
function save_final_results_as_monitoring(all_params, all_objectives, all_moments, param_names, n_eval, start_time)
    """
    Save current state as final results format for monitoring purposes.
    This overwrites the same final file each time, so we always have the latest progress.
    """
    try
        # Filter out NaN values before finding best
        valid_indices = findall(x -> isfinite(x) && x < 7e9, all_objectives)
        
        if isempty(valid_indices)
            # Use first evaluation as fallback, sanitizing NaN values
            best_idx = 1
            best_params_vector = all_params[1]
            best_objective = isnan(all_objectives[1]) ? 1e10 : all_objectives[1]
        else
            valid_objectives = all_objectives[valid_indices]
            local_best_idx = argmin(valid_objectives)
            best_idx = valid_indices[local_best_idx]
            best_params_vector = all_params[best_idx]
            best_objective = all_objectives[best_idx]
        end
        # Moments associated with the current best solution (if available)
        best_moments = (1 <= best_idx <= length(all_moments)) ? all_moments[best_idx] : Dict{Symbol,Float64}()
        
        best_params_dict = Dict(zip(param_names, best_params_vector))
        
        # Create final results structure (same as end-of-run format)
        final_results = Dict(
            "config" => CONFIG_DICT,
            "param_names" => param_names,
            "all_params" => sanitize_nan_values(all_params),
            "all_objectives" => sanitize_nan_values(all_objectives),
            "all_moments" => sanitize_nan_values(all_moments),
            "best_params" => best_params_dict,
            "best_objective" => best_objective,
            "best_moments" => sanitize_nan_values(best_moments),
            "start_time" => start_time,
            "end_time" => Dates.now(),
            "total_evaluations" => n_eval,
            "status" => "running",
            "job_id" => JOB_ID,
            "search_type" => "genetic_algorithm_modified"
        )
        
        # Save to final results location with restart-aware naming
        results_dir = joinpath(PROJECT_PATH, "results", "global_optimization", "final")
        mkpath(results_dir)
        
        # Standard filename (restart detection removed)
        base_filename = "global_optimization_modified_$(YEAR)_$(JOB_ID)"
        output_file = joinpath(results_dir, "$(base_filename).json")
        # Optional note if file already exists
        if isfile(output_file)
            println("⚠️ Overwriting existing GA result file: $(basename(output_file)) (restart suffix disabled)")
        end
        
        # Apply sanitization to the entire results dict before saving
        sanitized_results = sanitize_nan_values(final_results)
        
        open(output_file, "w") do f
            JSON3.pretty(f, sanitized_results)
        end
        
        println("💾 Final results saved: $(basename(output_file)) ($(n_eval) evaluations)")

        # Also update best-candidate YAML (economic scale parameters + selected moments)
        try
            save_best_candidate_yaml(best_params_dict, best_moments, best_objective, param_names, n_eval, output_file)
        catch e_yaml
            println("⚠️  Failed to save best-candidate YAML (monitoring phase): $e_yaml")
        end
        
    catch e
        println("⚠️  Failed to save final results: $e")
        println("Stack trace:")
        for (exc, bt) in Base.catch_stack()
            showerror(stdout, exc, bt)
            println()
        end
    end
end

function save_monitoring_results_as_snapshot(all_params, all_objectives, param_names, n_eval, start_time)
    """Save intermediate results for monitoring"""
    try
        results_dir = joinpath(PROJECT_PATH, "results", "global_optimization", "monitoring")
        mkpath(results_dir)
        
        # Create monitoring filename
        timestamp = Dates.format(Dates.now(), "yyyy-mm-dd_HH-MM-SS")
        monitoring_file = joinpath(results_dir, "ga_monitoring_$(JOB_ID)_$(timestamp).json")
        
        # Prepare monitoring data
        monitoring_data = Dict(
            "param_names" => param_names,
            "all_params" => sanitize_nan_values(all_params),
            "all_objectives" => sanitize_nan_values(all_objectives),
            "total_evaluations" => n_eval,
            "best_objective" => minimum(filter(isfinite, all_objectives)),
            "start_time" => start_time,
            "current_time" => Dates.now(),
            "job_id" => JOB_ID,
            "search_type" => "genetic_algorithm_modified"
        )
        
        # Write monitoring file
        open(monitoring_file, "w") do f
            JSON3.pretty(f, monitoring_data)
        end
        
        println("📊 Monitoring snapshot saved: $(basename(monitoring_file))")
        
    catch e
        println("⚠️  Failed to save monitoring snapshot: $e")
        println("Stack trace:")
        for (exc, bt) in Base.catch_stack()
            showerror(stdout, exc, bt)
            println()
        end
    end
end

# --- Best Candidate YAML Helper ---
"""
    save_best_candidate_yaml(best_params_raw, best_moments, best_objective, param_names, total_evals, json_output_file)

Writes / updates a lightweight YAML file containing ONLY the current best candidate
in economic-scale parameterization plus selected diagnostic & target moments.

The YAML is intentionally compact and overwrite-on-update for easy tail -f usage.
"""
function save_best_candidate_yaml(
    best_params_raw::Dict{String,Float64},
    best_moments::Dict{Symbol,Float64},
    best_objective::Float64,
    param_names::Vector{String},
    total_evals::Int,
    json_output_file::AbstractString
)
    # Derive directory & base name from JSON output location
    results_dir = dirname(json_output_file)
    base = splitext(basename(json_output_file))[1]  # remove .json
    yaml_path = joinpath(results_dir, base * "_best.yaml")

    # Transform raw parameters to economic-scale representation (mirrors objective transformations)
    econ_params = Dict{String,Float64}()
    # Copy raw first (so we can reference original aₕ for coupled bₕ transform)
    raw_a = get(best_params_raw, "aₕ", nothing)
    raw_b = get(best_params_raw, "bₕ", nothing)
    if raw_a !== nothing
        econ_params["aₕ"] = exp(raw_a)
    end
    if raw_b !== nothing
        if raw_a !== nothing
            econ_params["bₕ"] = exp(raw_b + raw_a)
        else
            econ_params["bₕ"] = exp(raw_b)
        end
    end
    for (k, v) in best_params_raw
        if k in ("aₕ", "bₕ")
            continue  # already added transformed
        elseif k == "ψ₀" || k == "ϕ" || k == "ν" || k == "c₀" || k == "σ_z"
            econ_params[k] = exp(v)
        elseif k == "μ"
            econ_params[k] = 1 + exp(v)
        elseif k == "ρ"
            econ_params[k] = 1 - exp(v)
        else
            # unchanged parameter
            econ_params[k] = v
        end
    end

    # Include model moments and data moments for easy comparison
    model_moments = Dict{String,Any}()
    for (k,v) in best_moments
        model_moments[string(k)] = v
    end

    # Add data moments (target) for comparison
    data_moments = Dict{String,Any}()
    for (k,v) in TARGET_MOMENTS
        data_moments[string(k)] = v
    end

    # Calculate moment differences
    moment_differences = Dict{String,Any}()
    for (k,v) in model_moments
        k_sym = Symbol(k)
        if haskey(TARGET_MOMENTS, k_sym)
            target_val = TARGET_MOMENTS[k_sym]
            diff = v - target_val
            pct_error = abs(diff) / (abs(target_val) + 1e-10) * 100
            moment_differences[k] = Dict(
                "difference" => diff,
                "pct_error" => pct_error
            )
        end
    end

    # Create YAML structure with clearer organization
    yaml_struct = Dict(
        "timestamp" => string(Dates.now()),
        "job_id" => JOB_ID,
        "target_year" => YEAR,
        "total_evaluations" => total_evals,
        "objective" => best_objective,
        "parameters_economic_scale" => econ_params,
        "parameters_raw" => best_params_raw,
        "model_moments" => model_moments,
        "data_moments" => data_moments,
        "moment_fit" => moment_differences,
    )

    # Write (overwrite) YAML
    open(yaml_path, "w") do io
        YAML.write(io, yaml_struct)
    end
    println("📝 Best-candidate YAML updated: $(basename(yaml_path)) (objective=$(round(best_objective,digits=6)))")
    return yaml_path
end

# --- 9. Run the search ---
println("\n🚀 Starting GA search...")
flush(stdout)

# Initialize final_results variable in the right scope
final_results = nothing

try
    println("🔧 Pre-flight checks...")
    println("   Workers available: $(nworkers())")
    println("   PROJECT_PATH: $PROJECT_PATH")
    println("   Target year: $YEAR")
    println("   Job ID: $JOB_ID")
    flush(stdout)
    
    # Test that OptimizationObjective.jl works
    println("🧪 Testing objective function...")
    param_names = config["OptimizationParameters"]["names"]
    bounds_dict = config["OptimizationParameters"]["bounds"]

    test_params = Float64[]
    display_parts = String[]
    for param_name in param_names
        bounds = bounds_dict[param_name]
        candidate = get(DEFAULT_TEST_PARAM_MAP, param_name, (bounds[1] + bounds[2]) / 2)
        clamped = min(max(candidate, bounds[1]), bounds[2])
        if clamped != candidate
            println("   ⚠️  Adjusted test parameter $(param_name) from $(candidate) to stay within bounds: $(clamped)")
        end
        push!(test_params, clamped)
        push!(display_parts, string(param_name, "=", round(clamped; digits=3)))
    end

    println("   Test parameters: $(join(display_parts, ", "))")
    test_result = evaluate_parameter_vector(test_params, param_names)
    println("   Test evaluation result: $test_result")
    
    if !isfinite(test_result)
        error("Objective function test failed - returned non-finite value: $test_result")
    end
    
    if test_result > 7e9
        error("Objective function test failed - returned penalty value: $test_result")
    end
    
    println("   ✅ Objective function test passed")
    flush(stdout)
    
    # Run the GA search
    println("\n🧬 Starting genetic algorithm evolution...")
    final_results = run_ga_search(config)
    
    println("\n✅ GA search completed successfully!")
    
catch ga_error
    println("\n💥 FATAL ERROR during GA search:")
    println("Error: $ga_error")
    println("\nFull stack trace:")
    for (exc, bt) in Base.catch_stack()
        showerror(stdout, exc, bt)
        println()
    end
    flush(stdout)
    
    # Try to save any partial results that might exist
    println("\n🩹 Attempting to save partial results...")
    try
        # Create minimal results structure
        partial_results = Dict(
            "error" => string(ga_error),
            "job_id" => JOB_ID,
            "target_year" => YEAR,
            "timestamp" => Dates.now(),
            "status" => "failed",
            "search_type" => "genetic_algorithm_modified_failed"
        )
        
        results_dir = joinpath(PROJECT_PATH, "results", "global_optimization", "failed")
        mkpath(results_dir)
        timestamp = Dates.format(Dates.now(), "yyyy-mm-dd_HH-MM-SS")
        error_file = joinpath(results_dir, "ga_failed_$(YEAR)_$(JOB_ID)_$(timestamp).json")
        
        open(error_file, "w") do f
            JSON3.pretty(f, partial_results)
        end
        
        println("💾 Error report saved: $error_file")
    catch save_error
        println("❌ Failed to save error report: $save_error")
    end
    
    # Re-throw to ensure the job fails
    rethrow(ga_error)
end

# Save final results
println("\n💾 Saving final results...")
try
    # Check if final_results was successfully created
    if final_results === nothing
        println("⚠️  No final_results available - creating minimal results structure")
        final_results = Dict(
            "error" => "GA search failed to complete",
            "job_id" => JOB_ID,
            "target_year" => YEAR,
            "status" => "incomplete"
        )
    end
    
    results_dir = joinpath(PROJECT_PATH, "results", "global_optimization", "final")
    mkpath(results_dir)
    
    # Standard filename for final results (restart suffix removed)
    base_filename = "global_optimization_modified_$(YEAR)_$(JOB_ID)"
    final_file = joinpath(results_dir, "$(base_filename).json")
    if isfile(final_file)
        println("⚠️ Overwriting existing final GA result file: $(basename(final_file)) (restart suffix disabled)")
    end
    
    # Add metadata to final results
    final_results["config"] = CONFIG_DICT
    final_results["config_file"] = CONFIG_PATH
    final_results["job_id"] = JOB_ID
    final_results["target_year"] = YEAR
    final_results["search_type"] = "genetic_algorithm_modified"
    final_results["julia_version"] = string(VERSION)
    final_results["n_workers"] = nworkers()
    final_results["status"] = "completed"
    
    # Sanitize before saving
    sanitized_results = sanitize_nan_values(final_results)
    
    open(final_file, "w") do f
        JSON3.pretty(f, sanitized_results)
    end
    
    println("✅ Final results saved successfully: $(basename(final_file))")
    println("   File size: $(round(stat(final_file).size / 1024^2, digits=2)) MB")
    println("   Total evaluations: $(get(final_results, "total_evaluations", "unknown"))")
    println("   Best objective: $(get(final_results, "best_objective", "unknown"))")

    # Also (re)write best-candidate YAML using final results
    try
        if haskey(final_results, "best_params") && haskey(final_results, "best_moments") && haskey(final_results, "best_objective")
            save_best_candidate_yaml(
                Dict(string(k)=>v for (k,v) in final_results["best_params"]),
                Dict(Symbol(k)=>v for (k,v) in final_results["best_moments"]),
                Float64(final_results["best_objective"]),
                final_results["param_names"],
                get(final_results, "total_evaluations", 0),
                final_file
            )
        end
    catch e_yaml_final
        println("⚠️  Failed to write final best-candidate YAML: $e_yaml_final")
    end
    
catch save_error
    println("💥 CRITICAL: Failed to save final results!")
    println("Error: $save_error")
    println("Stack trace:")
    for (exc, bt) in Base.catch_stack()
        showerror(stdout, exc, bt)
        println()
    end
    
    # Try alternative save location
    try
        backup_file = joinpath(PROJECT_PATH, "ga_backup_results_$(JOB_ID).json")
        open(backup_file, "w") do f
            JSON3.pretty(f, sanitize_nan_values(final_results))
        end
        println("💾 Backup results saved: $backup_file")
    catch backup_error
        println("❌ Backup save also failed: $backup_error")
    end
end

println("\n🎉 GA SEARCH PIPELINE COMPLETED!")
println("Job ID: $JOB_ID")
println("Target Year: $YEAR") 
println("Completion Time: $(Dates.now())")
println("=" ^ 60)
flush(stdout)
