#!/usr/bin/env bash
#SBATCH --job-name=ga_100gen
#SBATCH --partition=econ-grad
#SBATCH --ntasks=128
#SBATCH --cpus-per-task=1
#SBATCH --mem=128G
#SBATCH --time=2:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

# ============================================================================
# GA OPTIMIZATION - 100 GENERATION TEST RUN
# ============================================================================
# Purpose: Quick test of genetic algorithm with current parameter bounds
# Expected runtime: ~1-2 hours for 100 generations

# Year to optimize (passed as argument, default 2019)
if [[ $# -ge 1 ]]; then
  export TARGET_YEAR="$1"
else
  export TARGET_YEAR="2019"
fi

# Paths
WORK_DIR="/project/high_tech_ind/why_remote_work_stuck"
JULIA_PROJECT="/project/high_tech_ind/searching-flexibility"

echo "============================================================================"
echo "GA OPTIMIZATION - 100 GENERATION TEST"
echo "============================================================================"
echo "Working directory: $WORK_DIR"
echo "Julia project: $JULIA_PROJECT"
echo "Target year: $TARGET_YEAR"
echo "Job ID: ${SLURM_JOB_ID:-unknown}"
echo "Tasks: ${SLURM_NTASKS:-unknown}"
echo "Start time: $(date)"
echo "============================================================================"

# Load Julia module
module load julia/1.11.1 2>/dev/null || true

# Environment setup
export JULIA_NUM_THREADS=${JULIA_NUM_THREADS:-1}
export JULIA_PKG_PRECOMPILE_AUTO=0
export JULIA_PROJECT="$JULIA_PROJECT"
export SEARCH_PROJECT_PATH="$WORK_DIR"
export CONFIG_PATH="$WORK_DIR/optimization_config.yaml"

# Verbosity settings (quiet for faster run)
export VERBOSE_EVAL="0"
export DETAILED_VERBOSE_EVAL="0"
export SILENCE_OPT_ERRORS="1"

echo ""
echo "Configuration:"
echo "  - Julia project: $JULIA_PROJECT"
echo "  - Work directory: $WORK_DIR"
echo "  - Config: $CONFIG_PATH"
echo "  - Target year: $TARGET_YEAR"
echo "  - Output: $WORK_DIR/results/"
echo ""

# Check for sysimage (optional speedup)
SYSIMAGE_PATH="$JULIA_PROJECT/sysimage/SearchingFlexibility_sysimage.so"
SYSIMAGE_ARGS=""
if [[ -f "$SYSIMAGE_PATH" ]]; then
  SYSIMAGE_ARGS="--sysimage=$SYSIMAGE_PATH"
  echo "  - Using sysimage: $SYSIMAGE_PATH"
else
  echo "  - No sysimage found, using JIT compilation"
fi

# Verify config is set to 100 generations
echo ""
echo "Verifying configuration..."
NGEN=$(grep "n_generations:" $CONFIG_PATH | grep -v "min_generations" | head -1 | awk '{print $2}')
echo "  - n_generations in config: $NGEN"

if [ "$NGEN" != "100" ]; then
    echo "  ⚠️  Warning: Expected 100 generations, found $NGEN"
    echo "  - This run will use $NGEN generations as configured"
fi

echo ""
echo "Launching GA optimization..."
echo "============================================================================"
echo ""

# Change to working directory
cd "$WORK_DIR"

# Launch Julia GA optimization
julia --startup-file=no \
      --project="$JULIA_PROJECT" \
      $SYSIMAGE_ARGS \
      run_ga_optimization.jl

exit_code=$?

echo ""
echo "============================================================================"
echo "GA optimization completed at $(date)"
echo "Exit code: $exit_code"
echo "============================================================================"
echo ""

if [ $exit_code -eq 0 ]; then
    echo "✅ SUCCESS"
    echo ""
    echo "Results location:"
    echo "  - Final results: $WORK_DIR/results/global_optimization/final/"
    echo "  - Snapshots: $WORK_DIR/results/global_optimization/snapshots/"
    echo ""
    echo "Next steps:"
    echo "  1. Check results: ls -lh results/global_optimization/final/"
    echo "  2. Analyze best parameters"
    echo "  3. Run local refinement if needed"
else
    echo "❌ FAILED with exit code $exit_code"
    echo ""
    echo "Check logs:"
    echo "  - Output: logs/ga_100gen_${SLURM_JOB_ID}.out"
    echo "  - Error: logs/ga_100gen_${SLURM_JOB_ID}.err"
fi

echo ""

exit $exit_code
