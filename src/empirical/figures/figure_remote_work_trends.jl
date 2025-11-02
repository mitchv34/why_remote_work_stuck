# =============================================================================
# figure_remote_work_trends.jl
#
# Purpose: Create remote work adoption trend plots
# Author:  Mitchell Valdes-Bobes
# Date:    2025-02-12
#
# Input: data/processed/empirical/analysis_ready_data.feather
# Output: figures/output/remote_work_trends_*.png/pdf
# =============================================================================

using DataFrames
using Arrow
using Statistics
using StatsBase
using CairoMakie

include("plotting_utils.jl")

"""
    create_remote_work_shares_plot(df; save_plots=true)

Create plot showing shares of in-person, hybrid, and remote workers over time.
"""
function create_remote_work_shares_plot(df::DataFrame; save_plots::Bool=true)
    @info "Creating remote work shares plot..."
    
    years = sort(unique(df.year))
    
    # Compute shares by year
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
    
    fig = create_figure(type="normal")
    ax = create_axis(fig[1,1],
                     "Remote Work Adoption Over Time",
                     "Year",
                     "Share of Workers")
    
    # Plot lines
    lines!(ax, shares.year, shares.inperson, 
           color=get_color(1), linewidth=3, label="In-person (α ≤ 0.2)")
    lines!(ax, shares.year, shares.hybrid,
           color=get_color(2), linewidth=3, label="Hybrid (0.2 < α < 0.8)")
    lines!(ax, shares.year, shares.remote,
           color=get_color(3), linewidth=3, label="Remote (α ≥ 0.8)")
    
    # Add legend
    axislegend(ax, position=:rc)
    
    # Format y-axis as percentage
    ax.ytickformat = vals -> [format_percent(v, digits=0) for v in vals]
    
    if save_plots
        save_figure(fig, "remote_work_shares")
    end
    
    @info "✅ Remote work shares plot created"
    return fig
end

"""
    create_mean_alpha_plot(df; save_plots=true)

Create plot showing mean ALPHA over time.
"""
function create_mean_alpha_plot(df::DataFrame; save_plots::Bool=true)
    @info "Creating mean alpha plot..."
    
    years = sort(unique(df.year))
    
    # Compute mean alpha by year
    alpha_stats = DataFrame(
        year = Int[],
        mean = Float64[],
        p25 = Float64[],
        p50 = Float64[],
        p75 = Float64[]
    )
    
    for year in years
        df_year = filter(r -> r.year == year, df)
        weights = df_year.wtfinl
        
        push!(alpha_stats, (
            year = year,
            mean = mean(df_year.alpha, Weights(weights)),
            p25 = quantile(df_year.alpha, Weights(weights), 0.25),
            p50 = quantile(df_year.alpha, Weights(weights), 0.50),
            p75 = quantile(df_year.alpha, Weights(weights), 0.75)
        ))
    end
    
    fig = create_figure(type="normal")
    ax = create_axis(fig[1,1],
                     "Remote Work Intensity Over Time",
                     "Year",
                     "Remote Work Intensity (α)")
    
    # Plot mean
    lines!(ax, alpha_stats.year, alpha_stats.mean,
           color=get_color(1), linewidth=3, label="Mean α")
    
    # Add median
    lines!(ax, alpha_stats.year, alpha_stats.p50,
           color=get_color(2), linewidth=2, linestyle=:dash, label="Median α")
    
    # Shaded IQR
    band!(ax, alpha_stats.year, alpha_stats.p25, alpha_stats.p75,
          color=(get_color(3), 0.3), label="IQR")
    
    # Add reference lines
    hlines!(ax, [0.2], color=:gray, linestyle=:dot, linewidth=1)
    hlines!(ax, [0.8], color=:gray, linestyle=:dot, linewidth=1)
    
    # Legend
    axislegend(ax, position=:lt)
    
    if save_plots
        save_figure(fig, "mean_alpha_evolution")
    end
    
    @info "✅ Mean alpha plot created"
    return fig
end

"""
    create_remote_work_by_education_plot(df; save_plots=true)

Create plot showing remote work adoption by education level.
"""
function create_remote_work_by_education_plot(df::DataFrame; save_plots::Bool=true)
    @info "Creating remote work by education plot..."
    
    years = sort(unique(df.year))
    
    # Education categories
    educ_groups = [
        ("Less than HS", :educ_less_hs),
        ("High School", :educ_hs),
        ("Some College", :educ_some_college),
        ("Bachelor's", :educ_ba),
        ("Graduate", :educ_graduate)
    ]
    
    fig = create_figure(type="normal")
    ax = create_axis(fig[1,1],
                     "Remote Work by Education Level",
                     "Year",
                     "Share Working Remotely (α ≥ 0.8)")
    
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
        
        lines!(ax, years, remote_shares,
               color=get_color(idx), linewidth=3, label=label)
    end
    
    # Format y-axis as percentage
    ax.ytickformat = vals -> [format_percent(v, digits=0) for v in vals]
    
    # Legend
    axislegend(ax, position=:lt)
    
    if save_plots
        save_figure(fig, "remote_work_by_education")
    end
    
    @info "✅ Remote work by education plot created"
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
    
    @info "Creating remote work trend plots..."
    
    # Create all plots
    create_remote_work_shares_plot(df)
    create_mean_alpha_plot(df)
    create_remote_work_by_education_plot(df)
    
    @info "All remote work trend plots created successfully!"
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
