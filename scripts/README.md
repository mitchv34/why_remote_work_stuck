# Estimation and Diagnostic Scripts

This directory contains main scripts for running the structural estimation and diagnostics.

## Estimation Scripts (`estimation/`)

### Main Estimation

**[run_ga_optimization.jl](estimation/run_ga_optimization.jl)** (69KB)
- Main genetic algorithm optimization script
- Runs full parameter estimation via SMM
- Parallelized across 128 cores
- Usage:
  ```bash
  # Via SLURM (recommended)
  sbatch estimation/submit_ga_100gen.sbatch

  # Direct execution
  julia --project=. estimation/run_ga_optimization.jl
  ```

**[optimization_config.yaml](estimation/optimization_config.yaml)**
- Configuration file for GA optimization
- Parameter bounds (raw scale)
- Moments to match
- Weighting scheme
- Population size, generations, etc.

### Job Management

**[submit_ga_100gen.sbatch](estimation/submit_ga_100gen.sbatch)**
- SLURM job submission script
- Requests 128 cores, 4GB memory per core
- ~30-60 minute runtime
- Output logs to `logs/ga_100gen_<job_id>.{out,err}`

**[monitor_ga.sh](estimation/monitor_ga.sh)**
- Real-time monitoring of running GA jobs
- Usage: `./estimation/monitor_ga.sh <job_id>`
- Shows:
  - Job status
  - Current generation
  - Best objective value
  - Recent output

---

## Diagnostic Scripts (`diagnostics/`)

### Model Testing

**[test_model_quick.jl](diagnostics/test_model_quick.jl)**
- Quick model validation
- Loads estimated parameters
- Solves model
- Computes moments
- Compares to data
- Runtime: ~2-3 minutes

Usage:
```julia
julia --project=. diagnostics/test_model_quick.jl
```

### Parameter Analysis

**[analyze_alpha_fit.jl](diagnostics/analyze_alpha_fit.jl)**
- Analyzes mean_alpha moment fit
- Diagnoses why model may not match data
- Checks parameter bounds
- Suggests adjustments

**[test_sigma_z_transformation.jl](diagnostics/test_sigma_z_transformation.jl)**
- Verifies σ_z parameter transformation
- Tests raw → economic scale conversion
- Confirms optimization is working correctly

---

## Typical Workflow

### 1. Configure Estimation
```bash
# Edit parameter bounds and settings
vim estimation/optimization_config.yaml
```

### 2. Submit Job
```bash
# Submit to SLURM
sbatch estimation/submit_ga_100gen.sbatch

# Note the job ID (e.g., 3144287)
```

### 3. Monitor Progress
```bash
# Watch job in real-time
./estimation/monitor_ga.sh 3144287

# Or check logs
tail -f logs/ga_100gen_3144287.out
```

### 4. Validate Results
```bash
# Quick check when done
julia --project=. diagnostics/test_model_quick.jl

# Detailed analysis
julia --project=. diagnostics/analyze_alpha_fit.jl
```

### 5. Access Results
```bash
# View best parameters
cat results/global_optimization/final/global_optimization_modified_2019_3144287_best.yaml

# Full optimization history
ls -lh results/global_optimization/final/*.json
```

---

## Configuration Tips

### Adjusting Parameter Bounds

Edit `estimation/optimization_config.yaml`:

```yaml
# Example: Allow more remote work preference heterogeneity
σ_z:  # exp(raw)
  - -2.0    # Lower bound (raw scale)
  - 1.5     # Upper bound (raw scale)
  # Economic scale: [exp(-2), exp(1.5)] = [0.135, 4.48]
```

### Increasing Population/Generations

```yaml
population_size: 512    # Larger = more exploration
num_generations: 100    # More = better convergence
```

### Targeting Specific Moments

```yaml
moments_to_use:
  - mean_alpha         # Target this moment
  - var_alpha
  - wage_alpha
  # ... add/remove moments as needed
```

---

## Troubleshooting

**Issue**: Job fails immediately
**Check**:
```bash
cat logs/ga_100gen_<job_id>.err
# Look for module loading errors
```

**Issue**: Model doesn't converge
**Solution**: Increase max iterations in model solver (ModelSolver.jl)

**Issue**: Objective value not improving
**Solution**:
- Widen parameter bounds
- Increase population size
- Run for more generations

**Issue**: Out of memory
**Solution**: Reduce population size or request more memory in SBATCH file

---

## Related Documentation

- Model specification: [../docs/technical/STRUCTURAL_MODEL.md](../docs/technical/STRUCTURAL_MODEL.md)
- Development logs: [../docs/development_logs/](../docs/development_logs/)
- Source code: [../src/structural_model/](../src/structural_model/)

---

**For questions**: See main [README](../README.md)
