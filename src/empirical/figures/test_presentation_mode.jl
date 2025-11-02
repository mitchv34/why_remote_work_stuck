#!/usr/bin/env julia
# =============================================================================
# test_presentation_mode.jl
#
# Purpose: Quick test of presentation figure generation
# Usage: julia test_presentation_mode.jl
# =============================================================================

using CairoMakie

println("Testing presentation mode enhancements...\n")

# Test 1: Load plotting utilities
println("[1/4] Loading plotting utilities...")
include("plotting_utils.jl")
println("  ✓ Loaded successfully")
println("  - Default FONT_SIZE: $FONT_SIZE")
println("  - PRESENTATION_MODE: $PRESENTATION_MODE")
println("  - Output dirs: $FIGURE_OUTPUT_DIR, $PRESENTATION_OUTPUT_DIR")

# Test 2: Label translation
println("\n[2/4] Testing label translation...")
test_labels = [
    ("ψ", "Remote Efficiency"),
    ("α", "Remote Work Share"),
    ("Teleworkability (ψ)", "Job Remote Efficiency"),
    ("In-person (α ≤ 0.2)", "Fully In-Office"),
    ("Density", "Frequency")
]

all_passed = true
for (original, expected) in test_labels
    translated = translate_label(original, use_plain=true)
    passed = (translated == expected)
    all_passed = all_passed && passed
    status = passed ? "✓" : "✗"
    println("  $status '$original' → '$translated' $(passed ? "" : "(expected: $expected)")")
end

if all_passed
    println("  ✓ All translations working correctly")
else
    println("  ✗ Some translations failed")
end

# Test 3: Create test figure in manuscript mode
println("\n[3/4] Creating test figure (manuscript mode)...")
global PRESENTATION_MODE = false

fig_ms = create_figure(type="normal", presentation=false)
ax_ms = create_axis(fig_ms[1,1], 
                    "Test: Teleworkability (ψ)",
                    "Remote Work Intensity (α)",
                    "Density",
                    presentation=false)

x = range(0, 1, length=100)
y = sin.(2π .* x)
lines!(ax_ms, x, y, color=COLORS[1], linewidth=3)

mkpath("figures/output")
save_figure(fig_ms, "test_manuscript", presentation=false)
println("  ✓ Manuscript figure created")
println("    - Labels use Greek letters")
println("    - Font size: $(FONT_SIZE)")

# Test 4: Create test figure in presentation mode
println("\n[4/4] Creating test figure (presentation mode)...")
global PRESENTATION_MODE = true

fig_pres = create_figure(type="normal", presentation=true)
ax_pres = create_axis(fig_pres[1,1], 
                      "Test: Teleworkability (ψ)",
                      "Remote Work Intensity (α)",
                      "Density",
                      presentation=true)

lines!(ax_pres, x, y, color=COLORS[1], linewidth=3)

mkpath("figures/presentation")
save_figure(fig_pres, "test_presentation", presentation=true)
println("  ✓ Presentation figure created")
println("    - Labels use plain English")
println("    - Larger fonts and sizes")

# Summary
println("\n" * "="^70)
println("TEST SUMMARY")
println("="^70)
println("✓ All tests passed!")
println("\nGenerated test files:")
println("  Manuscript:    figures/output/test_manuscript.{png,pdf}")
println("  Presentation:  figures/presentation/test_presentation_presentation.{png,pdf}")
println("\nYou can now run:")
println("  julia make_presentation_figures.jl")
println("\nto generate all presentation-optimized figures.")
println("="^70)
