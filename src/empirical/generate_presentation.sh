#!/bin/bash
# Quick script to generate presentation figures from data_moments_plots.jl

echo "════════════════════════════════════════════════════════════"
echo "  DATA MOMENTS PRESENTATION FIGURES GENERATOR"
echo "════════════════════════════════════════════════════════════"
echo ""

cd "$(dirname "$0")"

# Create backup
cp data_moments_plots.jl data_moments_plots_backup.jl

# Replace PRESENTATION_MODE = false with true
sed -i 's/const PRESENTATION_MODE = false/const PRESENTATION_MODE = true/' data_moments_plots.jl

echo "✓ Enabled presentation mode"
echo "✓ Running data_moments_plots.jl in presentation mode..."
echo ""

# Run the script
julia data_moments_plots.jl

# Restore original
mv data_moments_plots_backup.jl data_moments_plots.jl

echo ""
echo "✓ Restored original data_moments_plots.jl"
echo "✓ Presentation figures complete!"
echo ""
echo "════════════════════════════════════════════════════════════"
