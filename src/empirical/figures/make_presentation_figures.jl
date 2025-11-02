# =============================================================================
# make_presentation_figures.jl
#
# Purpose: Easy-to-use script to generate presentation-optimized figures
# Author:  Mitchell Valdes-Bobes
# Date:    2025-02-12
#
# Usage:
#   julia make_presentation_figures.jl
#
# This will create presentation versions of all figures with:
# - 40% larger fonts
# - Larger tick labels for visibility
# - Plain English labels instead of Greek letters
# - Output to figures/presentation/ directory
# =============================================================================

using DataFrames
using Arrow
using Statistics
using StatsBase
using KernelDensity
using CairoMakie
using Printf
using CategoricalArrays

# Change to script directory
cd(dirname(@__FILE__))

println("""
╔════════════════════════════════════════════════════════════════╗
║                                                                ║
║  PRESENTATION FIGURE GENERATOR                                 ║
║                                                                ║
║  Creating figures optimized for presentations:                 ║
║  • Larger fonts (40%+ increase over manuscript)                ║
║  • Enhanced tick label visibility                              ║
║  • Plain English labels (Remote Work Share vs α)               ║
║  • Output: figures/presentation/                               ║
║                                                                ║
╚════════════════════════════════════════════════════════════════╝
""")

# Define presentation-specific constants
const COLORS_PRES = [
    "#0072B2",  # blue
    "#D55E00",  # orange
    "#009E73",  # green
    "#F0E442",  # yellow
    "#CC79A7",  # red/purple
    "#56B4E9",  # sky blue
    "#000000",  # black
    "#999999",  # gray
    "#E69F00",  # gold/orange
]

const FONT_SIZE_PRES = 28  # Larger base font
const BACKGROUND_COLOR_PRES = :white
const FONT_CHOICE_PRES = "CMU Serif"

# Create output directory
const OUTPUT_DIR = "figures/presentation"
mkpath(OUTPUT_DIR)

# Helper functions for presentation figures
get_color_pres(i::Int) = COLORS_PRES[mod1(i, length(COLORS_PRES))]

function create_figure_pres(; type="normal")
    size = if type == "wide"
        (1440, 960)  # 20% larger than normal wide
    elseif type == "tall"
        (960, 1440)
    elseif type == "ultrawide"
        (1680, 720)
    else
        (960, 720)  # 20% larger than normal
    end
    
    return Figure(
        size = size,
        fontsize = FONT_SIZE_PRES * 1.5,  # Extra scaling for presentations
        backgroundcolor = BACKGROUND_COLOR_PRES,
        fonts = (; regular=FONT_CHOICE_PRES, italic=FONT_CHOICE_PRES, bold=FONT_CHOICE_PRES)
    )
end

function create_axis_pres(position, title, xlabel, ylabel)
    return Axis(
        position,
        title = title,
        xlabel = xlabel,
        ylabel = ylabel,
        titlesize = FONT_SIZE_PRES * 1.6,      # Very large title
        xlabelsize = FONT_SIZE_PRES * 1.4,     # Large axis labels
        ylabelsize = FONT_SIZE_PRES * 1.4,
        xticklabelsize = FONT_SIZE_PRES * 1.1, # Much larger tick labels
        yticklabelsize = FONT_SIZE_PRES * 1.1,
        titlecolor = :black,
        xlabelcolor = :black,
        ylabelcolor = :black,
        xticklabelcolor = :black,
        yticklabelcolor = :black,
        backgroundcolor = BACKGROUND_COLOR_PRES,
        xgridcolor = (:gray, 0.2),
        ygridcolor = (:gray, 0.2),
        xgridwidth = 1.0,
        ygridwidth = 1.0,
    )
end

function save_figure_pres(fig, filename)
    for fmt in ["png", "pdf"]
        filepath = joinpath(OUTPUT_DIR, "$(filename)_presentation.$fmt")
        save(filepath, fig)
        println("  ✓ Saved: $(filename)_presentation.$fmt")
    end
end

format_percent_pres(x; digits=1) = @sprintf("%.*f%%", digits, 100*x)

# =============================================================================
# FIGURE 1: PSI Distribution Over Time
# =============================================================================

println("\n[1/6] Creating PSI distribution figures...")

# Load data
repo_root = dirname(dirname(dirname(@__DIR__)))
data_path = joinpath(repo_root, "data/processed/empirical/analysis_ready_data.feather")
df = DataFrame(Arrow.Table(data_path))

years = sort(unique(df.year))

# Figure 1a: PSI Evolution
stats = DataFrame(
    year = Int[],
    mean = Float64[],
    p25 = Float64[],
    p50 = Float64[],
    p75 = Float64[]
)

for year in years
    df_year = filter(r -> r.year == year, df)
    psi_vals = collect(skipmissing(df_year.psi))
    weights = df_year.wtfinl[.!ismissing.(df_year.psi)]
    
    if length(psi_vals) > 0
        push!(stats, (
            year = year,
            mean = mean(psi_vals, Weights(weights)),
            p25 = quantile(psi_vals, Weights(weights), 0.25),
            p50 = quantile(psi_vals, Weights(weights), 0.50),
            p75 = quantile(psi_vals, Weights(weights), 0.75)
        ))
    end
end

fig1 = create_figure_pres(type="normal")
ax1 = create_axis_pres(fig1[1,1], 
                     "Evolution of Job Remote Efficiency",
                     "Year",
                     "Job Remote Efficiency")

lines!(ax1, stats.year, stats.mean, color=get_color_pres(1), linewidth=4, label="Mean")
lines!(ax1, stats.year, stats.p50, color=get_color_pres(2), linewidth=4, label="Median")
band!(ax1, stats.year, stats.p25, stats.p75, 
      color=(get_color_pres(3), 0.3), label="Middle 50%")

axislegend(ax1, position=:lt, labelsize=FONT_SIZE_PRES)

save_figure_pres(fig1, "psi_evolution")

# =============================================================================
# FIGURE 2: Remote Work Shares Over Time
# =============================================================================

println("[2/6] Creating remote work shares figure...")

shares = DataFrame(
    year = Int[],
    inperson = Float64[],
    hybrid = Float64[],
    remote = Float64[]
)

for year in years
    df_year = filter(r -> r.year == year, df)
    total_weight = sum(df_year.wtfinl)
    
    push!(shares, (
        year = year,
        inperson = sum(df_year.wtfinl[df_year.is_inperson]) / total_weight,
        hybrid = sum(df_year.wtfinl[df_year.is_hybrid]) / total_weight,
        remote = sum(df_year.wtfinl[df_year.is_remote]) / total_weight
    ))
end

fig2 = create_figure_pres(type="normal")
ax2 = create_axis_pres(fig2[1,1],
                 "Remote Work Adoption Over Time",
                 "Year",
                 "Share of Workers")

lines!(ax2, shares.year, shares.inperson, 
       color=get_color_pres(1), linewidth=4, label="Fully In-Office")
lines!(ax2, shares.year, shares.hybrid,
       color=get_color_pres(2), linewidth=4, label="Hybrid Work")
lines!(ax2, shares.year, shares.remote,
       color=get_color_pres(3), linewidth=4, label="Fully Remote")

axislegend(ax2, position=:rc, labelsize=FONT_SIZE_PRES)

ax2.ytickformat = vals -> [format_percent_pres(v, digits=0) for v in vals]

save_figure_pres(fig2, "remote_work_shares")

# =============================================================================
# FIGURE 3: Mean Alpha Evolution
# =============================================================================

println("[3/6] Creating remote work intensity figure...")

alpha_stats = DataFrame(
    year = Int[],
    mean = Float64[],
    p25 = Float64[],
    p50 = Float64[],
    p75 = Float64[]
)

for year in years
    df_year = filter(r -> r.year == year, df)
    # Filter out missing values and convert to Float64
    valid_mask = .!ismissing.(df_year.alpha)
    alpha_vals = Float64.(df_year.alpha[valid_mask])
    weights = Float64.(df_year.wtfinl[valid_mask])
    
    push!(alpha_stats, (
        year = year,
        mean = mean(alpha_vals, Weights(weights)),
        p25 = quantile(alpha_vals, Weights(weights), 0.25),
        p50 = quantile(alpha_vals, Weights(weights), 0.50),
        p75 = quantile(alpha_vals, Weights(weights), 0.75)
    ))
end

fig3 = create_figure_pres(type="normal")
ax3 = create_axis_pres(fig3[1,1],
                 "Remote Work Share Over Time",
                 "Year",
                 "Remote Work Share")

lines!(ax3, alpha_stats.year, alpha_stats.mean,
       color=get_color_pres(1), linewidth=4, label="Mean")
lines!(ax3, alpha_stats.year, alpha_stats.p50,
       color=get_color_pres(2), linewidth=3, linestyle=:dash, label="Median")
band!(ax3, alpha_stats.year, alpha_stats.p25, alpha_stats.p75,
      color=(get_color_pres(3), 0.3), label="Middle 50%")

hlines!(ax3, [0.2], color=:gray, linestyle=:dot, linewidth=2)
hlines!(ax3, [0.8], color=:gray, linestyle=:dot, linewidth=2)

axislegend(ax3, position=:lt, labelsize=FONT_SIZE_PRES)

save_figure_pres(fig3, "mean_alpha_evolution")

# =============================================================================
# FIGURE 4: Remote Work by Education
# =============================================================================

println("[4/6] Creating remote work by education figure...")

educ_groups = [
    ("Less than HS", :educ_less_hs),
    ("High School", :educ_hs),
    ("Some College", :educ_some_college),
    ("Bachelor's", :educ_ba),
    ("Graduate", :educ_graduate)
]

fig4 = create_figure_pres(type="normal")
ax4 = create_axis_pres(fig4[1,1],
                 "Remote Work by Education Level",
                 "Year",
                 "Share Working Remotely")

for (idx, (label, col)) in enumerate(educ_groups)
    remote_shares = Float64[]
    
    for year in years
        df_year = filter(r -> r.year == year && r[col] == true, df)
        
        if nrow(df_year) == 0
            push!(remote_shares, NaN)
        else
            total_weight = sum(df_year.wtfinl)
            remote_weight = sum(df_year.wtfinl[df_year.is_remote])
            push!(remote_shares, remote_weight / total_weight)
        end
    end
    
    lines!(ax4, years, remote_shares,
           color=get_color_pres(idx), linewidth=4, label=label)
end

ax4.ytickformat = vals -> [format_percent_pres(v, digits=0) for v in vals]
axislegend(ax4, position=:lt, labelsize=FONT_SIZE_PRES * 0.9)

save_figure_pres(fig4, "remote_work_by_education")

# =============================================================================
# FIGURE 5: Wages by Remote Status
# =============================================================================

println("[5/6] Creating wage by remote status figure...")

fig5 = create_figure_pres(type="normal")
ax5 = create_axis_pres(fig5[1,1],
                 "Wages by Work Arrangement",
                 "Work Arrangement",
                 "Wage (log scale)")

categories = ["Fully\nIn-Office", "Hybrid\nWork", "Fully\nRemote"]
positions = [1, 2, 3]

for (idx, (cat, is_col)) in enumerate([
    ("In-Office", :is_inperson),
    ("Hybrid", :is_hybrid),
    ("Remote", :is_remote)
])
    df_subset = filter(r -> r[is_col] == true, df)
    wages = df_subset.logwage
    weights = df_subset.wtfinl
    
    p10 = quantile(wages, Weights(weights), 0.10)
    p25 = quantile(wages, Weights(weights), 0.25)
    p50 = quantile(wages, Weights(weights), 0.50)
    p75 = quantile(wages, Weights(weights), 0.75)
    p90 = quantile(wages, Weights(weights), 0.90)
    mean_wage = mean(wages, Weights(weights))
    
    rangebars!(ax5, [idx], [p10], [p90], color=get_color_pres(idx), linewidth=3)
    boxplot!(ax5, fill(idx, length(wages)), wages,
            color=(get_color_pres(idx), 0.5),
            width=0.6,
            show_outliers=false,
            whiskerwidth=1.0)
    
    scatter!(ax5, [idx], [mean_wage], color=:black, marker=:diamond, markersize=20)
end

ax5.xticks = (positions, categories)
ax5.xticklabelrotation = 0

save_figure_pres(fig5, "wage_by_remote_status")

# =============================================================================
# FIGURE 6: Wage-Alpha Relationship
# =============================================================================

println("[6/6] Creating wage-remote work relationship figure...")

n_bins = 20
df_clean = filter(r -> !ismissing(r.alpha) && !ismissing(r.logwage) && r.wtfinl > 0, df)

# Create bins manually
alpha_bins = range(0, 1, length=n_bins+1)
df_clean.alpha_bin = [findfirst(x -> df_clean.alpha[i] < x, alpha_bins[2:end]) for i in 1:nrow(df_clean)]

binned_stats = combine(groupby(df_clean, :alpha_bin)) do group
    (
        alpha_mean = mean(group.alpha, Weights(group.wtfinl)),
        wage_mean = mean(group.logwage, Weights(group.wtfinl)),
        n = nrow(group)
    )
end

fig6 = create_figure_pres(type="normal")
ax6 = create_axis_pres(fig6[1,1],
                 "Wage-Remote Work Relationship",
                 "Remote Work Share",
                 "Average Wage (log scale)")

scatter!(ax6, binned_stats.alpha_mean, binned_stats.wage_mean,
        color=get_color_pres(1), markersize=16)

X = hcat(ones(nrow(binned_stats)), binned_stats.alpha_mean)
y = binned_stats.wage_mean
β = X \ y

alpha_range = range(0, 1, length=100)
y_pred = β[1] .+ β[2] .* alpha_range

lines!(ax6, alpha_range, y_pred,
      color=get_color_pres(3), linewidth=3, linestyle=:dash,
      label="Linear Fit")

vlines!(ax6, [0.2, 0.8], color=:gray, linestyle=:dot, linewidth=2)

axislegend(ax6, position=:lt, labelsize=FONT_SIZE_PRES)

save_figure_pres(fig6, "wage_alpha_relationship")

# =============================================================================
# Summary
# =============================================================================

println("""

╔════════════════════════════════════════════════════════════════╗
║                                                                ║
║  ✓ PRESENTATION FIGURES GENERATED SUCCESSFULLY                 ║
║                                                                ║
║  Location: $(OUTPUT_DIR)/                                      ║
║  Format: Both PNG and PDF                                      ║
║                                                                ║
║  Files created:                                                ║
║    • psi_evolution_presentation.{png,pdf}                      ║
║    • remote_work_shares_presentation.{png,pdf}                 ║
║    • mean_alpha_evolution_presentation.{png,pdf}               ║
║    • remote_work_by_education_presentation.{png,pdf}           ║
║    • wage_by_remote_status_presentation.{png,pdf}              ║
║    • wage_alpha_relationship_presentation.{png,pdf}            ║
║                                                                ║
╚════════════════════════════════════════════════════════════════╝
""")

presentation_files = readdir(OUTPUT_DIR)
println("Total files generated: $(length(presentation_files))")
