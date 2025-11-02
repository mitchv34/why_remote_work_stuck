# =============================================================================
# figure_psi_distribution.jl
#
# Purpose: Create PSI (teleworkability) distribution plots by year
# Author:  Mitchell Valdes-Bobes
# Date:    2025-02-12
#
# Input: data/processed/empirical/analysis_ready_data.feather
# Output: figures/output/psi_distribution_*.png/pdf
# =============================================================================

using DataFrames
using Arrow
using Statistics
using StatsBase
using KernelDensity
using CairoMakie

include("plotting_utils.jl")

"""
    create_psi_distribution_plots(df, years; save_plots=true)

Create density plots of PSI distribution by year.
"""
function create_psi_distribution_plots(df::DataFrame, years::Vector{Int}; save_plots::Bool=true)
    @info "Creating PSI distribution plots..."
    
    fig = create_figure(type="wide")
    
    # Create grid of axes
    n_years = length(years)
    n_cols = 3
    n_rows = ceil(Int, n_years / n_cols)
    
    for (idx, year) in enumerate(years)
        row = div(idx - 1, n_cols) + 1
        col = mod(idx - 1, n_cols) + 1
        
        # Filter data for this year
        df_year = filter(r -> r.year == year, df)
        
        if nrow(df_year) == 0
            @warn "No data for year $year"
            continue
        end
        
        # Get PSI values and weights
        psi_vals = collect(skipmissing(df_year.psi))
        weights = df_year.wtfinl[.!ismissing.(df_year.psi)]
        
        # Compute kernel density
        kde_result = kde(psi_vals, weights=weights, npoints=200)
        
        # Create axis
        ax = create_axis(
            fig[row, col],
            "Year $year",
            "Teleworkability (ψ)",
            "Density"
        )
        
        # Plot density
        lines!(ax, kde_result.x, kde_result.density, 
               color=get_color(idx), linewidth=3, label="Year $year")
        
        # Add vertical lines for quartiles
        p25 = quantile(psi_vals, Weights(weights), 0.25)
        p50 = quantile(psi_vals, Weights(weights), 0.50)
        p75 = quantile(psi_vals, Weights(weights), 0.75)
        
        vlines!(ax, [p25], color=:gray, linestyle=:dash, linewidth=1.5)
        vlines!(ax, [p50], color=:black, linestyle=:solid, linewidth=2)
        vlines!(ax, [p75], color=:gray, linestyle=:dash, linewidth=1.5)
        
        # Add statistics text
        mean_psi = mean(psi_vals, Weights(weights))
        text!(ax, 0.05, 0.95, text="Mean: $(format_number(mean_psi))",
              align=(:left, :top), space=:relative, fontsize=FONT_SIZE*0.7)
        text!(ax, 0.05, 0.88, text="Median: $(format_number(p50))",
              align=(:left, :top), space=:relative, fontsize=FONT_SIZE*0.7)
    end
    
    if save_plots
        save_figure(fig, "psi_distribution_by_year")
    end
    
    @info "✅ PSI distribution plots created"
    return fig
end

"""
    create_psi_evolution_plot(df; save_plots=true)

Create plot showing evolution of PSI statistics over time.
"""
function create_psi_evolution_plot(df::DataFrame; save_plots::Bool=true)
    @info "Creating PSI evolution plot..."
    
    years = sort(unique(df.year))
    
    # Compute statistics by year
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
        
        push!(stats, (
            year = year,
            mean = mean(psi_vals, Weights(weights)),
            p25 = quantile(psi_vals, Weights(weights), 0.25),
            p50 = quantile(psi_vals, Weights(weights), 0.50),
            p75 = quantile(psi_vals, Weights(weights), 0.75)
        ))
    end
    
    fig = create_figure(type="normal")
    ax = create_axis(fig[1,1], 
                     "Evolution of Teleworkability Distribution",
                     "Year",
                     "Teleworkability (ψ)")
    
    # Plot lines
    lines!(ax, stats.year, stats.mean, color=get_color(1), linewidth=3, label="Mean")
    lines!(ax, stats.year, stats.p50, color=get_color(2), linewidth=3, label="Median")
    
    # Shaded area for IQR
    band!(ax, stats.year, stats.p25, stats.p75, 
          color=(get_color(3), 0.3), label="IQR (25th-75th)")
    
    # Legend
    axislegend(ax, position=:lt)
    
    if save_plots
        save_figure(fig, "psi_evolution")
    end
    
    @info "✅ PSI evolution plot created"
    return fig
end

# -----------------------------------------------------------------------------
# Main execution
# -----------------------------------------------------------------------------

function main()
    # Load data
    @info "Loading analysis-ready data..."
    repo_root = dirname(dirname(dirname(@__DIR__)))
    data_path = joinpath(repo_root, "data/processed/empirical/analysis_ready_data.feather")
    df = DataFrame(Arrow.Table(data_path))
    
    years = sort(unique(df.year))
    @info "Years available: $years"
    
    # Create plots
    create_psi_distribution_plots(df, years)
    create_psi_evolution_plot(df)
    
    @info "All PSI plots created successfully!"
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
