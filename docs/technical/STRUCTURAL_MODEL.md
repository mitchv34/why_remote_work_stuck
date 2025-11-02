# Structural Model Specification and Estimation

## Model Overview

The structural model is a search-and-matching framework with heterogeneous workers and jobs. Workers differ in their preferences for remote work (z), and jobs differ in their teleworkability (ψ). Workers choose their optimal remote work intensity (α ∈ [0,1]) to maximize utility given job characteristics and market conditions.

---

## Model Components

### 1. Worker Heterogeneity

**Remote work preferences**: z ~ LogNormal(μ_z, σ_z)
- **z**: Taste for remote work (higher z → stronger preference for working remotely)
- **μ_z**: Mean of log(z) distribution
- **σ_z**: Standard deviation of log(z) distribution

**Skill**: h ~ Distribution(params)
- **h**: Worker skill/productivity
- Independent of z in baseline specification

### 2. Job Heterogeneity

**Teleworkability**: ψ ~ Distribution(params)
- **ψ**: Job-specific capacity for remote work
- Higher ψ → job tasks are more amenable to remote performance
- Measured using O*NET teleworkability index

**Production function**: y = f(h, ψ, α; params)
- Output depends on worker skill (h), job teleworkability (ψ), and remote work intensity (α)
- Key parameter: **A₁** controls how much skill affects productivity

### 3. Worker Choice Problem

Workers choose remote work intensity α ∈ [0,1] to maximize utility:

**Utility**: U(w, α; z) = u(w) + v(α; z)
- **u(w)**: Utility from wages
- **v(α; z)**: Direct utility/disutility from remote work, depends on taste z

**Optimal choice**: α* = argmax U(w(α), α; z, ψ)
- Subject to job teleworkability constraints
- Wages w adjust with α through production function

### 4. Equilibrium

**Matching**: Workers and jobs match based on (h, z) and ψ
- Sorting pattern: Correlation between worker types and job types
- Measured moment: alpha_psi_slope (how remote work varies with teleworkability)

**Wages**: Determined by Nash bargaining over match surplus
- Split of output between worker and firm
- Wage equation incorporates skill premium (A₁ · h term)

---

## Key Parameters

### Preference Parameters

| Parameter | Description | Domain | 2019 Estimate |
|-----------|-------------|--------|---------------|
| μ_z | Mean taste for remote work | ℝ | -1.926 |
| σ_z | Preference dispersion | ℝ+ | 0.744 |

**Interpretation**:
- Negative μ_z: Workers dislike remote work on average
- Large σ_z: Substantial heterogeneity in preferences

### Technology Parameters

| Parameter | Description | Domain | 2019 Estimate |
|-----------|-------------|--------|---------------|
| ψ₀ | Baseline teleworkability | ℝ+ | 0.772 |
| A₁ | Skill productivity | ℝ+ | 24.60 |
| χ | Curvature parameter | ℝ | -0.013 |
| ϕ | Complementarity parameter | ℝ+ | - |
| ν | Efficiency parameter | ℝ+ | - |
| c₀ | Cost parameter | ℝ+ | - |

**Key insights**:
- High ψ₀: Jobs are fairly teleworkable on average
- High A₁: Wages strongly depend on skill, weakly on remote work choice

### Matching Parameters

| Parameter | Description | Domain |
|-----------|-------------|--------|
| ρ | h-ψ complementarity | [0,1] |

---

## Estimation Strategy

### Method: Simulated Method of Moments (SMM)

**Objective function**:
```
θ̂ = argmin (m_data - m_model(θ))' W (m_data - m_model(θ))
```

Where:
- **m_data**: Vector of empirical moments
- **m_model(θ)**: Simulated moments from model with parameters θ
- **W**: Weighting matrix (inverse bootstrap variance)

### Optimization: Genetic Algorithm

**Algorithm**: Custom GA implementation
- **Population size**: 512
- **Generations**: 100
- **Crossover**: Simulated binary crossover
- **Mutation**: Adaptive mutation rate
- **Selection**: Tournament selection with elitism

**Parallelization**: 128 cores (SLURM cluster)
**Runtime**: ~30 minutes per estimation

**Implementation**: [src/structural_model/GeneticAlgorithm.jl](../../src/structural_model/GeneticAlgorithm.jl)

### Moments Matched (11 moments)

#### Remote Work Moments

1. **mean_alpha**: Average remote work intensity
   - Data: 0.0675 (6.75% avg remote work)
   - Model: 0.0697 (3% error) ✅

2. **var_alpha**: Variance of remote work intensity
   - Captures spread in remote work adoption

3. **inperson_share**: Share of fully in-person workers (α = 0)
   - Data: 0.8867 (88.67%)
   - Model: 0.9187 (3.2pp difference)

4. **alpha_psi_slope**: Correlation between α and ψ
   - Measures sorting: Do high-teleworkability jobs have more remote work?

#### Wage Moments

5. **mean_logwage**: Average log wages
   - Pins down wage level

6. **var_logwage**: Variance of log wages
   - Captures wage inequality

7. **p90_p10_wage**: 90th/10th percentile wage ratio
   - Measures wage dispersion

8. **wage_alpha**: Coefficient from regression log(w) ~ α
   - **Data: 0.1350** (remote workers earn more)
   - **Model: -0.0767** (wrong sign) ❌
   - Issue: Structural model doesn't create α-wage link

9. **wage_alpha_curvature**: Coefficient from regression log(w) ~ α + α²
   - Captures non-linearity in wage-remote relationship

#### Sorting/Matching Moments

10. **wage_psi**: Correlation between wages and teleworkability
    - Do high-ψ jobs pay more?

11. **Additional moments**: Model-specific sorting patterns

### Weighting Matrix

**Bootstrap variance weighting**:
- Compute each moment 1000 times via bootstrap
- Use inverse variance as weights: W = diag(1/var(m))
- Gives more weight to precisely estimated moments

**Files**:
- Bootstrap moments: `/results/bootstrap_moments/`
- Weighting matrix: Generated during estimation

---

## Implementation Details

### Code Structure

Main model files in [src/structural_model/](../../src/structural_model/):

1. **[ModelSetup.jl](../../src/structural_model/ModelSetup.jl)**
   - Parameter initialization
   - Bounds specification
   - Default values

2. **[ModelSolver.jl](../../src/structural_model/ModelSolver.jl)**
   - Equilibrium computation
   - Optimal α choice for each (z, ψ) pair
   - Convergence checks

3. **[ModelEconomics.jl](../../src/structural_model/ModelEconomics.jl)**
   - Production function
   - Wage determination
   - Match surplus calculation

4. **[ModelEstimation.jl](../../src/structural_model/ModelEstimation.jl)**
   - SMM objective function
   - Moment computation
   - Parameter transformation (raw ↔ economic scale)

5. **[GeneticAlgorithm.jl](../../src/structural_model/GeneticAlgorithm.jl)**
   - Custom GA implementation
   - Parallel fitness evaluation
   - Elite preservation

6. **[ModelInterface.jl](../../src/structural_model/ModelInterface.jl)**
   - High-level API
   - Loading/saving parameters
   - Model validation

### Optimization Setup

Main script: [run_ga_optimization.jl](../../run_ga_optimization.jl)
Config file: [optimization_config.yaml](../../optimization_config.yaml)

**Parameter bounds** (raw scale, transformed during evaluation):

```yaml
μ_z:  [-2.0, 5.0]        # No transformation
σ_z:  [-2.0, 1.5]        # Transformed: exp(raw)
ψ₀:   [-2.3, 1.5]        # Transformed: exp(raw)
A₁:   [0.1, 50.0]        # No transformation
χ:    [-2.0, 2.0]        # No transformation
```

**Transformations**:
- Log-transformed parameters (σ_z, ψ₀, ϕ, ν, c₀): Ensures positivity
- Raw scale parameters (μ_z, A₁, χ): Can be positive or negative

### Running Estimation

**Quick test** (single evaluation):
```julia
julia --project=. test_model_quick.jl
```

**Full estimation** (via SLURM):
```bash
sbatch submit_ga_100gen.sbatch
```

**Monitor progress**:
```bash
./monitor_ga.sh <job_id>
tail -f logs/ga_100gen_<job_id>.out
```

---

## Results Files

### Parameter Estimates

Location: `/results/global_optimization/final/`

**Best parameters** (YAML):
```
global_optimization_modified_2019_3144287_best.yaml
```

Contains:
- Economic-scale parameters
- Model moments vs data moments
- Objective function value
- Metadata (job ID, timestamp, convergence)

**Full history** (JSON):
```
global_optimization_modified_2019_3144287.json
```

Contains:
- All 100 generations
- Population of 512 individuals per generation
- Fitness evolution
- Parameter trajectories

### Diagnostics

**Convergence**: Check objective value across generations
**Fit quality**: Compare model_moments vs data_moments in YAML
**Parameter stability**: Verify parameters within reasonable economic bounds

---

## Model Limitations and Extensions

### Current Limitations

1. **wage_alpha misfit**: Model predicts wrong sign for wage-remote correlation
   - Structural issue: α determined by taste (z), independent of skill (h)
   - Wages driven by skill (A₁ · h term dominates)
   - No mechanical α → wage link

2. **Selection adjustment needed**: Use reduced-form correction
   - Post-estimation: `estimate_selection_parameters.jl`
   - Adds: wage_adjusted = wage_structural + β₁·α + β₂·α²

3. **Static model**: No dynamics or forward-looking behavior
   - Workers choose α given current match
   - No job search dynamics

### Planned Extensions

1. **Dynamic extension**: Add job-to-job transitions
2. **Firm heterogeneity**: Differentiate firms within ψ groups
3. **Learning**: Workers update beliefs about remote work preferences
4. **Pandemic shock**: Explicit COVID-19 technology/preference shock

---

## Model Validation

### Internal Consistency Checks

1. **Optimal choice**: Verify FOC satisfied for all (z, ψ) pairs
2. **Monotonicity**: α increasing in z (preference), weakly in ψ (teleworkability)
3. **Boundary solutions**: Some workers choose α=0 (fully in-person) or α=1 (fully remote)

### External Validation

1. **Out-of-sample years**: Estimate on 2019, validate on 2020-2024
2. **Counterfactual plausibility**: Decomposition adds up to 100%
3. **Elasticities**: Reasonable response to parameter changes

---

## References

### Theoretical Foundation

- Mortensen-Pissarides search and matching framework
- Roy model of self-selection
- Compensating differentials literature

### Computational Methods

- Genetic algorithms for global optimization (Goldberg 1989)
- Simulated Method of Moments (McFadden 1989)
- Bootstrap variance estimation (Efron 1979)

### Related Papers

- Mas & Pallais (2017): Valuing Alternative Work Arrangements
- Bloom et al. (2015): Does Working from Home Work?
- Barrero, Bloom & Davis (2021): Why Working from Home Will Stick

---

**Version**: 1.0
**Last Updated**: November 2, 2025
**For questions**: See [main README](../../README.md)
