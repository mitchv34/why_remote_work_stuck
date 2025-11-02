# Structural Model Implementation

This directory contains the Julia implementation of the search-and-matching model with worker and job heterogeneity.

## Overview

The model features:
- **Workers** with heterogeneous remote work preferences (z ~ LogNormal)
- **Jobs** with heterogeneous teleworkability (ψ)
- **Optimal choice** of remote work intensity (α ∈ [0,1])
- **Equilibrium** with sorting and wage determination

---

## Module Structure

### Core Model Modules

**[ModelSetup.jl](ModelSetup.jl)**
- Parameter initialization and default values
- Bounds specification for estimation
- Parameter validation
- Type definitions

```julia
include("ModelSetup.jl")
params = initialize_parameters()
```

**[ModelSolver.jl](ModelSolver.jl)**
- Equilibrium computation
- Optimal α choice for each (z, ψ) pair
- Fixed-point iteration
- Convergence checks

```julia
include("ModelSolver.jl")
solution = solve_model(params)
```

**[ModelEconomics.jl](ModelEconomics.jl)**
- Production function: y = f(h, ψ, α)
- Wage determination via Nash bargaining
- Match surplus calculation
- Utility functions

```julia
include("ModelEconomics.jl")
output = production_function(h, ψ, α, params)
wage = determine_wage(output, params)
```

**[ModelEstimation.jl](ModelEstimation.jl)**
- SMM objective function
- Moment computation from model simulation
- Parameter transformation (raw ↔ economic scale)
- Weighting matrix handling

```julia
include("ModelEstimation.jl")
objective = compute_smm_objective(params, data_moments, weights)
```

### Utility Modules

**[ModelUtilities.jl](ModelUtilities.jl)**
- Helper functions
- Data loading/saving
- Moment calculation utilities
- Diagnostic tools

**[ModelInterface.jl](ModelInterface.jl)**
- High-level API
- Load/save parameter estimates
- Model validation
- Quick access functions

```julia
include("ModelInterface.jl")
best_params = load_best_parameters("job_3144287")
```

**[ModelPlotting.jl](ModelPlotting.jl)**
- Visualization functions
- Policy function plots (α vs z, ψ)
- Moment comparison charts
- Diagnostic plots

**[ModelData.jl](ModelData.jl)**
- Data structures
- Empirical moments loading
- Simulation data preparation

**[ModelConfig.jl](ModelConfig.jl)**
- Configuration management
- YAML parsing
- Parameter bounds from config file

### Optimization Modules

**[GeneticAlgorithm.jl](GeneticAlgorithm.jl)**
- Custom GA implementation
- Population initialization
- Crossover (simulated binary)
- Mutation (adaptive)
- Selection (tournament with elitism)
- Parallel fitness evaluation

```julia
include("GeneticAlgorithm.jl")
result = run_genetic_algorithm(
    objective_function,
    bounds,
    population_size=512,
    generations=100
)
```

**[ModeOptimization.jl](ModeOptimization.jl)**
- Multi-start local search
- Mode finding (multiple local optima)
- Refinement of GA results

---

## Key Data Structures

### Parameters

```julia
struct ModelParameters
    # Preference parameters
    μ_z::Float64        # Mean taste for remote work
    σ_z::Float64        # Preference dispersion (LogNormal)

    # Technology parameters
    ψ₀::Float64         # Baseline teleworkability
    A₁::Float64         # Skill productivity
    χ::Float64          # Curvature parameter
    ϕ::Float64          # Complementarity
    ν::Float64          # Efficiency
    c₀::Float64         # Cost parameter

    # Matching parameters
    ρ::Float64          # h-ψ complementarity

    # ... additional parameters
end
```

### Solution

```julia
struct ModelSolution
    α_grid::Matrix      # Optimal α for each (z, ψ)
    wage_grid::Matrix   # Wages for each (z, ψ)
    converged::Bool     # Convergence flag
    iterations::Int     # Number of iterations
end
```

---

## Usage Examples

### 1. Quick Model Test

```julia
# Load all modules
include("ModelInterface.jl")

# Initialize with defaults
params = initialize_parameters()

# Solve model
solution = solve_model(params)

# Check key outputs
println("Average alpha: ", mean(solution.α_grid))
println("Converged: ", solution.converged)
```

### 2. Load Estimated Parameters

```julia
include("ModelInterface.jl")

# Load best parameters from optimization
best_params = load_best_parameters("3144287")

# Solve with estimated parameters
solution = solve_model(best_params)

# Compute model moments
model_moments = compute_model_moments(solution, best_params)
```

### 3. Parameter Sensitivity

```julia
include("ModelSetup.jl")
include("ModelSolver.jl")

# Base parameters
params_base = load_best_parameters("3144287")

# Increase teleworkability
params_high_ψ = deepcopy(params_base)
params_high_ψ.ψ₀ *= 1.2

# Compare solutions
sol_base = solve_model(params_base)
sol_high = solve_model(params_high_ψ)

println("Remote work change: ",
    mean(sol_high.α_grid) - mean(sol_base.α_grid))
```

### 4. Moment Comparison

```julia
include("ModelEstimation.jl")

# Load data moments
data_moments = load_empirical_moments(2019)

# Compute model moments
model_moments = compute_model_moments(solution, params)

# Compare
for (name, data_val) in data_moments
    model_val = model_moments[name]
    error = (model_val - data_val) / data_val * 100
    println("$name: data=$data_val, model=$model_val, error=$(error)%")
end
```

---

## Parameter Transformation

Some parameters are estimated on log scale to ensure positivity:

```julia
# Transformed parameters (raw → economic)
σ_z_econ = exp(σ_z_raw)
ψ₀_econ = exp(ψ₀_raw)
ϕ_econ = exp(ϕ_raw)
ν_econ = exp(ν_raw)
c₀_econ = exp(c₀_raw)

# Un-transformed parameters
μ_z_econ = μ_z_raw
A₁_econ = A₁_raw
χ_econ = χ_raw
```

**Handling in code**:
- Optimization works in raw scale
- Model evaluation uses economic scale
- `ModelEstimation.jl` handles transformation automatically

---

## Model Solution Algorithm

### Fixed-Point Iteration

1. **Initialize**: Start with guess for wage function w(h, ψ, α)
2. **Worker optimization**: For each (z, ψ), solve for α* that maximizes U(w(α), α; z)
3. **Wage update**: Given α choices, compute new wages from Nash bargaining
4. **Check convergence**: ||w_new - w_old|| < tolerance
5. **Iterate**: Repeat steps 2-4 until convergence

### Numerical Details

- **Grid size**: Adaptive based on parameter values
- **Tolerance**: 1e-6 for convergence
- **Max iterations**: 1000
- **Damping**: 0.5 weight on new vs old wages (for stability)

---

## Estimation Workflow

Full estimation is run via [../../run_ga_optimization.jl](../../run_ga_optimization.jl):

```bash
# On HPC cluster
sbatch ../../submit_ga_100gen.sbatch

# Local testing
julia --project=../.. ../../test_model_quick.jl
```

**Configuration**: [../../optimization_config.yaml](../../optimization_config.yaml)

**Outputs**: `/results/global_optimization/final/`

---

## Performance Optimization

### Parallelization

```julia
using Distributed

# Add workers
addprocs(128)

# Load modules on all workers
@everywhere include("ModelSetup.jl")
@everywhere include("ModelSolver.jl")

# Parallel evaluation in GA
fitness = pmap(evaluate_fitness, population)
```

### Memory Management

- Use pre-allocated arrays for grids
- Avoid copying large structures
- Clear unused intermediate results

### Profiling

```julia
using Profile

@profile solve_model(params)
Profile.print()
```

---

## Testing

### Unit Tests

```julia
# Test parameter validation
@test validate_parameters(good_params) == true
@test_throws ArgumentError validate_parameters(bad_params)

# Test convergence
solution = solve_model(params)
@test solution.converged == true

# Test moments
moments = compute_model_moments(solution, params)
@test 0.0 <= moments["mean_alpha"] <= 1.0
```

### Integration Tests

Run [../../test_model_quick.jl](../../test_model_quick.jl):
- Loads estimated parameters
- Solves model
- Computes moments
- Compares to data
- Reports fit quality

---

## Common Issues

**Issue**: Model doesn't converge
**Solution**:
- Check parameter values are in reasonable range
- Increase max iterations
- Adjust damping factor

**Issue**: Negative wages
**Solution**:
- Check A₁ is positive and large enough
- Verify production function parameters

**Issue**: All workers choose α=0 or α=1
**Solution**:
- Check μ_z and σ_z - need heterogeneity
- Verify utility function curvature
- Check ψ distribution has variation

**Issue**: Moment computation crashes
**Solution**:
- Check for NaN or Inf in solution grids
- Verify weight matrix is positive definite
- Check sample size is sufficient

---

## Dependencies

```julia
using LinearAlgebra
using Statistics
using Distributions
using Optim
using DataFrames
using Arrow
using YAML
```

See [../../Project.toml](../../Project.toml) for full dependencies.

---

## References

For model specification and theoretical details:
- [../../docs/technical/STRUCTURAL_MODEL.md](../../docs/technical/STRUCTURAL_MODEL.md)
- Paper: [../../manuscript/final_document/main.pdf](../../manuscript/final_document/main.pdf)

---

**For questions or issues**: See main [README](../../README.md)
