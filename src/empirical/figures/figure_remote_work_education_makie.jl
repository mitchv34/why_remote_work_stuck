using CairoMakie
using DataFrames
using Statistics
using Arrow
using StatsBase
using CategoricalArrays

const REPO_ROOT = dirname(dirname(dirname(@__DIR__)))
const DATA_PATH = joinpath(REPO_ROOT, "data/processed/empirical/analysis_ready_data.feather")

"""
Map education codes to categorical levels
"""
function map_education_level(code::Int)
    if code <= 50  # No high school or high school
        return "High School"
    elseif code <= 81  # Some college or associate's degree
        return "Some College"
    elseif code <= 91  # Bachelor's degree
        return "Bachelor's"
    else  # Graduate degree
        return "Post-Graduate"
    end
end

"""
Create figure showing remote work adoption by education level for pre and post pandemic periods
Compares 2019 (pre-pandemic) with 2024 (post-pandemic) to show the evolution of
remote work adoption across education levels.
"""
function plot_remote_work_education_comparison(df::DataFrame)
    # Add education category column
    df.educ_category = map_education_level.(df.educ)
    
    # Filter for pre and post pandemic years
    df_subset = filter(row -> row.year in [2019, 2024], df)
    
    # Calculate weighted means for both α and ψ by education and year
    gdf = groupby(df_subset, [:educ_category, :year])
    means = combine(gdf, 
        [:alpha, :wtfinl] => ((α, w) -> mean(α, weights(w))) => :mean_alpha,
        [:psi, :wtfinl] => ((ψ, w) -> mean(ψ, weights(w))) => :mean_psi
    )
    
    # Calculate the "implementation gap" (ψ - α)
    means.impl_gap = means.mean_psi .- means.mean_alpha
    
    # Order education levels
    educ_order = ["High School", "Some College", "Bachelor's", "Post-Graduate"]
    means.educ_category = categorical(means.educ_category, levels=educ_order)
    
    # Set up the figure
    fig = Figure(resolution=(800, 700), font="Computer Modern")
    
    # Create layout for panels
    ga = fig[1, 1:2] = GridLayout()
    gb = fig[2, 1:2] = GridLayout()
    
    # Panel A: Remote Work Adoption (α)
    ax1 = Axis(ga[1, 1],
        title="A. Remote Work Adoption (α)",
        ylabel="Share of Remote Work Days",
        xticks=(1:4, educ_order),
        xticklabelrotation=π/8
    )
    
    # Panel B: Teleworkability Potential (ψ)
    ax2 = Axis(ga[1, 2],
        title="B. Teleworkability Potential (ψ)",
        xticks=(1:4, educ_order),
        xticklabelrotation=π/8
    )
    
    # Panel C: Implementation Gap (ψ - α)
    ax3 = Axis(gb[1, 1:2],
        title="C. Implementation Gap (ψ - α)",
        xlabel="Education Level",
        ylabel="Gap (Potential - Actual)",
        xticks=(1:4, educ_order),
        xticklabelrotation=π/8
    )
    
    # Plot data for each panel
    years = [2019, 2024]
    x_positions = 1:4
    bar_width = 0.35
    colors = [:steelblue, :orange]
    
    # Helper function for panel plots
    function add_grouped_bars!(ax, data_col)
        for (i, year) in enumerate(years)
            year_data = filter(row -> row.year == year, means)
            barplot!(ax,
                x_positions .+ (i-1.5)*bar_width,
                getproperty(year_data, data_col),
                color=colors[i],
                label="$year",
                width=bar_width
            )
        end
        axislegend(ax, position=:lt)
    end
    
    # Add bars to each panel
    add_grouped_bars!(ax1, :mean_alpha)
    add_grouped_bars!(ax2, :mean_psi)
    add_grouped_bars!(ax3, :impl_gap)
    
    # Adjust layout
    rowgap!(ga, 10)
    colgap!(ga, 10)
    rowsize!(fig.layout, 2, Relative(0.4))
    
    return fig
end

# Function to save the plot
function save_remote_work_education_figure(fig::Figure)
    save(joinpath(REPO_ROOT, "manuscript", "figures", "remote_work_by_education.pdf"), fig)
    save(joinpath(REPO_ROOT, "manuscript", "figures", "remote_work_by_education.png"), fig)
end

# Main execution
if abspath(PROGRAM_FILE) == @__FILE__
    # Load data
    df = Arrow.Table(DATA_PATH) |> DataFrame
    
    # Create and save figure
    fig = plot_remote_work_education_comparison(df)
    save_remote_work_education_figure(fig)
    
    @info "✓ Remote work by education figure created"
end