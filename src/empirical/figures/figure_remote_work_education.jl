using Plots
using DataFrames
using Statistics
using Arrow
using StatsBase
using CategoricalArrays

# Use GR backend explicitly
ENV["GKS_ENCODING"] = "utf8"
gr()

const REPO_ROOT = dirname(dirname(dirname(@__DIR__)))
const DATA_PATH = joinpath(REPO_ROOT, "data/processed/empirical/analysis_ready_data.feather")

"""
# Create figure showing remote work adoption by education level for pre and post pandemic periods
Compares 2019 (pre-pandemic) with 2024 (post-pandemic) to show the evolution of
remote work adoption across education levels.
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
    
    # Set common plot attributes
    gr()
    default(
        fontfamily="Computer Modern",
        legend=:topleft,
        grid=false,
        tickfontsize=10,
        legendfontsize=10,
        titlefontsize=12,
        framestyle=:box
    )

    # Create subplot layout
    layout = @layout [
        grid(1,2)
        a{0.4h}
    ]
    
    # Panel A: Remote Work Adoption (α)
    p1 = plot(
        title="A. Remote Work Adoption (α)",
        ylabel="Share of Remote Work Days",
        size=(400, 300)
    )
    
    for (i, year) in enumerate([2019, 2024])
        year_data = filter(row -> row.year == year, means)
        bar!(p1,
            1:4,
            year_data.mean_alpha,
            label="$year",
            alpha=0.8,
            group=i
        )
    end
    
    # Panel B: Teleworkability Potential (ψ)
    p2 = plot(
        title="B. Teleworkability Potential (ψ)",
        size=(400, 300)
    )
    
    for (i, year) in enumerate([2019, 2024])
        year_data = filter(row -> row.year == year, means)
        bar!(p2,
            1:4,
            year_data.mean_psi,
            label="$year",
            alpha=0.8,
            group=i
        )
    end
    
    # Panel C: Implementation Gap (ψ - α)
    p3 = plot(
        title="C. Implementation Gap (ψ - α)",
        xlabel="Education Level",
        ylabel="Gap (Potential - Actual)",
        size=(800, 200)
    )
    
    for (i, year) in enumerate([2019, 2024])
        year_data = filter(row -> row.year == year, means)
        bar!(p3,
            1:4,
            year_data.impl_gap,
            label="$year",
            alpha=0.8,
            group=i
        )
    end
    
    # Common settings for all panels
    for p in [p1, p2, p3]
        plot!(p,
            xticks=(1:4, educ_order),
            xrotation=25,
            legend=:topleft
        )
    end
    
    # Combine panels
    plot(p1, p2, p3,
        layout=layout,
        size=(800, 700),
        margin=5Plots.mm
    )
    
    # Create grouped bar plot
    p = plot(
        size=(800, 500),
        margin=5Plots.mm
    )

    # Plot bars for each year
    years = [2019, 2024]
    x_positions = 1:4
    bar_width = 0.35

    for (i, year) in enumerate(years)
        year_data = filter(row -> row.year == year, means)
        bar!(
            p,
            x_positions .+ (i-1.5)*bar_width,
            year_data.mean_alpha,
            label="$year",
            bar_width=bar_width,
            alpha=0.8
        )
    end

    # Customize plot
    plot!(
        p,
        xticks=(x_positions, ["High School", "Some College", "Bachelor's", "Post-Graduate"]),
        xlabel="Education Level",
        ylabel="Share of Remote Work Days",
        title="Remote Work Adoption by Education Level",
        ylims=(0, maximum(means.mean_alpha) * 1.1),
        xrotation=25
    )

    return p
end

# Function to save the plot
function save_remote_work_education_figure(p::Plots.Plot)
    savefig(p, joinpath(REPO_ROOT, "manuscript", "figures", "remote_work_by_education.pdf"))
    savefig(p, joinpath(REPO_ROOT, "manuscript", "figures", "remote_work_by_education.png"))
end

# Main execution
if abspath(PROGRAM_FILE) == @__FILE__
    # Load data
    df = Arrow.Table(DATA_PATH) |> DataFrame
    
    # Create and save figure
    p = plot_remote_work_education_comparison(df)
    save_remote_work_education_figure(p)
    
    @info "✓ Remote work by education figure created"
end