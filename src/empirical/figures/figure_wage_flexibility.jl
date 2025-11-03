# =============================================================================
# figure_wage_flexibility.jl
#
# Purpose: Create wage-flexibility relationship plots
# Author:  Mitchell Valdes-Bobes
# Date:    2025-02-12
#
# Input: data/processed/empirical/analysis_ready_data.feather
# Output: figures/output/wage_flexibility_*.png/pdf
# =============================================================================

using DataFrames
using Arrow
using Statistics
using StatsBase
using CairoMakie
using LaTeXStrings

include("plotting_utils.jl")

"""
    bin_values(x, bins)

Assign each value in x to a bin based on the bin edges.
Returns bin indices (1 to length(bins)-1).
"""
function bin_values(x::AbstractVector, bins::AbstractVector)
    return [findfirst(i -> bins[i] <= val < bins[i+1], 1:length(bins)-1) for val in x]
end

"""
    simple_linear_fit(x, y)

Simple linear regression without GLM dependency.
Returns coefficients [intercept, slope].
"""
function simple_linear_fit(x::AbstractVector, y::AbstractVector)
    n = length(x)
    X = hcat(ones(n), x)
    β = X \ y
    return β
end

"""
    create_wage_by_remote_status_plot(df; save_plots=true)

Create box plot comparing wages by remote work status.
"""
function create_wage_by_remote_status_plot(df::DataFrame; save_plots::Bool=true)
    @info "Creating wage by remote status plot..."
    
    fig = create_figure(type="normal")
    ax = create_axis(fig[1,1],
                     "Wages by Remote Work Status",
                     "Work Arrangement",
                     "Log Real Wage")
    
    # Prepare data
    categories = [L"In-person ($\alpha \leq 0.2$)", L"Hybrid ($0.2 < \alpha < 0.8$)", L"Remote ($\alpha \geq 0.8$)"]
    positions = [1, 2, 3]
    
    for (idx, (cat, is_col)) in enumerate([
        ("In-person", :is_inperson),
        ("Hybrid", :is_hybrid),
        ("Remote", :is_remote)
    ])
        df_subset = filter(r -> r[is_col] == true, df)
        wages = df_subset.logwage
        weights = df_subset.wtfinl
        
        # Compute weighted quantiles
        p10 = quantile(wages, Weights(weights), 0.10)
        p25 = quantile(wages, Weights(weights), 0.25)
        p50 = quantile(wages, Weights(weights), 0.50)
        p75 = quantile(wages, Weights(weights), 0.75)
        p90 = quantile(wages, Weights(weights), 0.90)
        mean_wage = mean(wages, Weights(weights))
        
        # Draw box
        rangebars!(ax, [idx], [p10], [p90], color=get_color(idx), linewidth=2)
        boxplot!(ax, fill(idx, length(wages)), wages,
                color=(get_color(idx), 0.5),
                width=0.6,
                show_outliers=false,
                whiskerwidth=0.8)
        
        # Add mean marker
        scatter!(ax, [idx], [mean_wage], color=:black, marker=:diamond, markersize=15)
    end
    
    # Customize x-axis
    ax.xticks = (positions, categories)
    ax.xticklabelrotation = 0
    hidespines!(ax, :t, :r)
    if save_plots
        save_figure(fig, "wage_by_remote_status")
    end
    
    @info "✅ Wage by remote status plot created"
    return fig
end

"""
    create_wage_alpha_binscatter(df; save_plots=true)
    # Create alpha bins
    alpha_bins = range(0, 1, length=n_bins+1)
    df_clean.alpha_bin = bin_values(df_clean.alpha, collect(alpha_bins))
"""
function create_wage_alpha_binscatter(df::DataFrame; save_plots::Bool=true)
    @info "Creating wage-alpha binscatter..."
    
    # Create bins
    n_bins = 20
    df_clean = filter(r -> !ismissing(r.alpha) && !ismissing(r.logwage) && r.wtfinl > 0, df)
    
    # Create alpha bins
    alpha_bins = range(0, 1, length=n_bins+1)
    df_clean.alpha_bin = bin_values(df_clean.alpha, collect(alpha_bins))
    
    # Compute mean by bin
    binned_stats = combine(groupby(df_clean, :alpha_bin)) do group
        (
            alpha_mean = mean(group.alpha, Weights(group.wtfinl)),
            wage_mean = mean(group.logwage, Weights(group.wtfinl)),
            n = nrow(group)
        )
    end
    
    fig = create_figure(type="normal")
    ax = create_axis(
                        fig[1,1],
                        latexstring("\\text{Wage-Flexibility Relationship}"),
                        latexstring("Remote Work Intensity (\$\\alpha\$)"),
                        latexstring("\\text{Mean Log Real Wage}")
                    )
    
    # Scatter plot
    scatter!(
            ax,
            binned_stats.alpha_mean,
            binned_stats.wage_mean,
            color=get_color(1),
            markersize=12
            )
    
    # Add regression line
    # Simple linear regression
    X = hcat(ones(nrow(binned_stats)), binned_stats.alpha_mean)
    y = binned_stats.wage_mean
    β = X \ y
    
    alpha_range = range(0, 1, length=100)
    y_pred = β[1] .+ β[2] .* alpha_range
    
    lines!(ax, alpha_range, y_pred,
            color=get_color(3), linewidth=2, linestyle=:dash,
            label=L"Linear fit ($\beta$ = %$(format_number(β[2])))"
        )
    
    # Add reference lines
    vlines!(ax, [0.2, 0.8], color=:gray, linestyle=:dot, linewidth=1)
    
    # Legend
    axislegend(ax, position=:lt)
    
    if save_plots
        save_figure(fig, "wage_alpha_binscatter")
    end
    
    @info "✅ Wage-alpha binscatter created"
    return fig
end


function create_wage_psi_plot(df::DataFrame; save_plots::Bool=true)
    @info "Creating wage-PSI plot..."
    
    # Create bins
    n_bins = 20
    df_clean = filter(r -> !ismissing(r.psi) && !ismissing(r.logwage) && r.wtfinl > 0, df)
    
    psi_range = extrema(df_clean.psi)
    psi_bins = range(psi_range[1], psi_range[2], length=n_bins+1)
    df_clean.psi_bin = bin_values(df_clean.psi, collect(psi_bins))
    
    # Compute means by bin
    binned_stats = combine(groupby(df_clean, :psi_bin)) do group
        (
            psi_mean = mean(group.psi, Weights(group.wtfinl)),
            wage_mean = mean(group.logwage, Weights(group.wtfinl)),
            n = nrow(group)
        )
    end
    
    fig = create_figure(type="normal")
    ax = create_axis(fig[1,1],
                    L"Wage-Teleworkability Relationship",
                    L"Teleworkability ($\psi$)",
                    "Mean Log Real Wage"
                )
    
    # Scatter
    scatter!(ax, binned_stats.psi_mean, binned_stats.wage_mean,
            color=get_color(2), markersize=12)
    
    # Add regression line
    X = hcat(ones(nrow(binned_stats)), binned_stats.psi_mean)
    y = binned_stats.wage_mean
    β = X \ y
    
    psi_range_fit = range(minimum(binned_stats.psi_mean), 
                          maximum(binned_stats.psi_mean), length=100)
    y_pred = β[1] .+ β[2] .* psi_range_fit
    
    lines!(ax, psi_range_fit, y_pred,
          color=get_color(4), linewidth=2, linestyle=:dash,
          label=L"Linear fit ($\beta$ = %$(format_number(β[2])))")
    
    # Legend
    axislegend(ax, position=:lt)
    
    if save_plots
        save_figure(fig, "wage_psi_relationship")
    end
    
    @info "✅ Wage-PSI plot created"
    return fig
end

# -----------------------------------------------------------------------------
# Main execution
# -----------------------------------------------------------------------------


# Load data
@info "Loading analysis-ready data..."
repo_root = dirname(dirname(dirname(@__DIR__)))
data_path = joinpath(repo_root, "data/processed/empirical/analysis_ready_data.feather")
df = DataFrame(Arrow.Table(data_path))

@info "Creating wage-flexibility plots..."

# Create all plots
create_wage_by_remote_status_plot(df)
create_wage_alpha_binscatter(df)
create_wage_psi_plot(df)

@info "All wage-flexibility plots created successfully!"
