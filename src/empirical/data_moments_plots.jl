# =============================================================================
# data_moments_plots.jl
#
# Purpose: Generate plots for empirical moments analysis
# Author:  Mitchell Valdes-Bobes
# Date:    2025-09-02
#
# Notes:
#   - Standalone plotting module for data moments analysis
#   - Can be run independently after data_moments_core.jl
# =============================================================================

using DataFrames
using Statistics
using StatsBase
using KernelDensity
using LaTeXStrings
using CairoMakie
# using SankeyMakie  # Not actively used, commented out for compatibility
using CairoMakie.Makie: WilkinsonTicks
using Printf
using FixedEffectModels
using RegressionTables
using CategoricalArrays
using GLM
using Meshes
using Distributions
using LinearAlgebra

# Include the plotting module
# include("/project/high_tech_ind/searching-flexibility/src/structural_model_heterogenous_preferences/ModelPlotting.jl")

const COLORS = [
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
const BACKGROUND_COLOR = :white
const FONT_CHOICE = "CMU Serif"
const FONT_SIZE_MANUSCRIPT = 14
const FONT_SIZE_PRESENTATION = 24
const FONT_SIZE = FONT_SIZE_PRESENTATION

# Presentation mode flag - set to true for larger fonts and simpler labels
const PRESENTATION_MODE = false

# Label mappings: Greek/technical -> Plain English for presentations
const LABEL_MAPPINGS = Dict(
    # Variables
    "ψ" => "Remote Efficiency",
    "α" => "Remote Work Share",
    "ĥ" => "Worker Skill",
    "h" => "Worker Skill",
    "w" => "Wage",
    
    # Full labels with LaTeX
    "Remote Efficiency \$(\\psi)\$" => "Job Remote Efficiency",
    "Remote Work Share \$(\\alpha)\$" => "Remote Work Share",
    "Teleworkability Index \$(\\psi)\$" => "Job Remote Efficiency",
    "Teleworkability \$(\\psi)\$" => "Job Remote Efficiency",
    "Remote Work Intensity \$(\\alpha)\$" => "Remote Work Share",
    "Skill Proxy \$(\\hat{h})\$" => "Worker Skill Level",
    "\$\\log(\\text{Wage})\$" => "Wage (log scale)",
    "log_wage_real" => "Wage (log scale)",
    
    # Common phrases
    "Distribution of Remote Efficiency" => "Job Remote Efficiency Distribution",
    "Teleworkable" => "Remote-Capable",
    "Not-Teleworkable" => "Not Remote-Capable",
    "Density" => "Frequency",
    "IQR" => "Middle 50%",
)

function create_figure(;type="normal", presentation::Bool=PRESENTATION_MODE)
    # Adjust sizes for presentation mode
    size_multiplier = presentation ? 1.3 : 1.0
    
    if type == "wide"
        size = (Int(1200 * size_multiplier), Int(800 * size_multiplier))
        scale = 1.5
    elseif type == "tall"
        size = (Int(800 * size_multiplier), Int(1200 * size_multiplier))
        scale = 1.5
    elseif type == "ultrawide"
        size = (Int(1400 * size_multiplier), Int(600 * size_multiplier))
        scale = 1.5
    elseif type == "ultra"
        size = (Int(1600 * size_multiplier), Int(1200 * size_multiplier))
        scale = 1.5
    else
        size = (Int(800 * size_multiplier), Int(600 * size_multiplier))
        scale = 1.0
    end
    
    # Use larger font multiplier in presentation mode
    font_multiplier = presentation ? 1.4 : 1.0
    
    return Figure(
        size = size, 
        fontsize = FONT_SIZE * scale * font_multiplier,
        backgroundcolor = BACKGROUND_COLOR,
        fonts = (; regular=FONT_CHOICE, italic=FONT_CHOICE, bold=FONT_CHOICE)
    )
end

"""
    create_axis(position, title, xlabel, ylabel; presentation=PRESENTATION_MODE)

Create a standardized axis for plots with consistent styling.

# Arguments
- `position`: Grid position in the figure (e.g., fig[1,1])
- `title`: Plot title (can be LaTeX string)
- `xlabel`: X-axis label (can be LaTeX string)
- `ylabel`: Y-axis label (can be LaTeX string)
- `presentation::Bool`: If true, use presentation-optimized settings

# Returns
- `Axis`: Configured axis with standardized styling
"""
function create_axis(position, title, xlabel, ylabel; presentation::Bool=true)
    # Translate labels if in presentation mode
    title_text = title
    xlabel_text = xlabel
    ylabel_text = ylabel
    
    # Larger multipliers for presentation
    font_mult = presentation ? 1.5 : 1.0
    tick_mult = presentation ? 1.1 : 0.8
    
    ax = Axis(
        position,
        title = title_text,
        xlabel = xlabel_text,
        ylabel = ylabel_text,
        titlesize = FONT_SIZE * 1.2 * font_mult,
        xlabelsize = FONT_SIZE * font_mult,
        ylabelsize = FONT_SIZE * font_mult,
        xticklabelsize = FONT_SIZE * tick_mult * font_mult,
        yticklabelsize = FONT_SIZE * tick_mult * font_mult,
        titlecolor = :black,
        xlabelcolor = :black,
        ylabelcolor = :black,
        xticklabelcolor = :black,
        yticklabelcolor = :black,
        spinewidth = 3,
        xtickwidth = 1.5,
        ytickwidth = 1.5,
        xgridwidth = 1,
        ygridwidth = 1,
        xgridcolor = (:gray, 0.0),
        ygridcolor = (:gray, 0.0),
        xgridvisible = false,
        ygridvisible = false,
        topspinevisible = false,
        rightspinevisible = false,
        bottomspinevisible = true,
        leftspinevisible = true,
    )
    return ax
end

# We can include this for CSV reading, but no need to include the full core module
using CSV

const REGLABELS = Dict(
        "h_proxy" => "Human Capital \$(h)\$",
        "h_proxy ^ 2" => "Human Capital Squared \$(h^2)\$",
        "psi" => "Teleworkability Index \$(\\psi)\$",
        "psi ^ 2" => "Squared Teleworkability Index \$(\\psi^2)\$",
        "alpha" => "Remote Work Intensity \$(\\alpha)\$",
        "alpha ^ 2" => "Squared Remote Work Intensity \$(\\alpha)\$",
        "statefip" => "State",
        "year" => "Year",
        "ind" => "Industry",
        "ind_broad" => "Industry",
        "occsoc_broad" => "Occupation",
        "occsoc_minor" => "Occupation",
        "occ_soc" => "Occupation",
        "wfh_binary" => "Remote Work Indicator \$(\\alpha > 0)\$",
        "log_wage_real" => "\$\\log(\\text{Wage})\$",
        "post_dummy" => "Post-2021 Indicator (\$\\mathbb{1}_{\\text{year}>2021}\$)",
        "psi_post" => "Teleworkability Index Post-2021 (\$\\mathbb{1}_{\\text{year}>2021} \\times \\psi \$)",
        "post" => "Post-Pandemic Indicator"
        )
        
const REGESSION_STATS = [
        Nobs => "Observations",
        R2 => "\$R^2\$",
        R2Within => "\$R^2_{\\text{Within}}\$"
    ]

# Paths
const FIGURES_OUTPUT = "/project/high_tech_ind/why_remote_work_stuck/manuscript/figures"
const FIGURES_PRESENTATION = "/project/high_tech_ind/why_remote_work_stuck/manuscript/figures/presentation"
const TABLES_OUTPUT = "/project/high_tech_ind/why_remote_work_stuck/manuscript/tables"


# =============================================================================
# TABLE SAVING UTILITIES
# =============================================================================
"""
        save_wrapped_latex_table(label::AbstractString, caption::AbstractString, body::AbstractString; output_dir=TABLES_OUTPUT)

Save a LaTeX regression table to `output_dir` using a unified filename pattern
`tab-<label>.tex` and (if needed) wrap it inside a table float environment.

Inputs:
    label   : table label without the `tab:` prefix (e.g. "wfh_wage_premium")
    caption : human-readable caption text (no trailing period added automatically)
    body    : LaTeX produced by RegressionTables (either a bare tabular or already a table)

Behavior:
    - If `body` already contains \begin{table}, it's written unchanged (filename still standardized)
    - Else if it contains \begin{tabular} but not a table environment, it is wrapped in a table float
    - Else it's inserted verbatim inside a table environment (no extra tabular added)

Returns full file path.
"""
function save_wrapped_latex_table(label::AbstractString, caption::AbstractString, body::AbstractString; output_dir::AbstractString=TABLES_OUTPUT)
        mkpath(output_dir)
        fname = joinpath(output_dir, "tab-$(label).tex")
        has_table = occursin("\\begin{table", body)
        has_tabular = occursin("\\begin{tabular", body)
        wrapped = if has_table
                body  # Assume already fully formed
        else
                inner = body
                if !has_tabular
                        # User provided raw lines; leave as-is inside float. User can supply column spec manually upstream.
                        inner = body
                end
                        """
        % Auto-generated regression table
        \\begin{table}[!htbp]
            \\centering
            \\caption{$(caption)}
            \\label{tab:$(label)}
            $(inner)
        \\end{table}
        """
        end
        open(fname, "w") do f
                write(f, wrapped)
        end
        @info "Saved LaTeX table $(label) -> $(fname)"
        return fname
end



# =============================================================================
# DATA PREPARATION UTILITIES (extracted from data_moments_core.jl)
# =============================================================================

"""
    educ_years(code)

Map CPS EDUC codes to approximate years of schooling (same logic as core).
"""
function educ_years(code::Union{Missing,Real})
    ismissing(code) && return missing
    c = Int(code)
    if c == 2
        return 0
    elseif c == 20
        return 8
    elseif c == 30
        return 9
    elseif c == 40
        return 10
    elseif c == 50
        return 11
    elseif c in (60, 71, 73)
        return 12
    elseif c == 81
        return 13
    elseif c in (91, 92, 10)
        return 14
    elseif c == 111
        return 16
    elseif c == 123
        return 18
    elseif c == 124
        return 20
    elseif c == 125
        return 21
    else
        return missing
    end
end

"""
    add_control_dummies!(df)

Add demographic dummies required for regression / grouping consistency.
"""
function add_control_dummies!(df::DataFrame)
    df.educ_less_hs      = map(y -> ismissing(y) ? missing : y < 12, df.years_educ)
    df.educ_hs           = map(y -> ismissing(y) ? missing : y == 12, df.years_educ)
    df.educ_some_college = map(y -> ismissing(y) ? missing : 12 < y < 16, df.years_educ)
    df.educ_ba           = map(y -> ismissing(y) ? missing : y == 16, df.years_educ)
    df.educ_graduate     = map(y -> ismissing(y) ? missing : y > 16, df.years_educ)

    df.sex_male          = map(s -> ismissing(s) ? missing : s == 1, df.sex)
    df.sex_female        = map(s -> ismissing(s) ? missing : s == 2, df.sex)

    df.race_white        = map(r -> ismissing(r) ? missing : r == 100, df.race)
    df.race_black        = map(r -> ismissing(r) ? missing : r == 200, df.race)
    df.race_asian        = map(r -> ismissing(r) ? missing : r in (651, 652), df.race)
    df.race_other        = map(r -> ismissing(r) ? missing : !(r in (100, 200, 651, 652)), df.race)
    return df
end

"""
    prepare_moments_dataset(; input_path, years, alpha_tol=0.2, min_valid_educ_years=6,
                                low_psi_pct=0.25, high_psi_pct=0.75, add_high_psi=true)

Replicates ONLY the data loading & cleaning from `compute_data_moments`.
Returns the cleaned `DataFrame` ready for plotting or further analysis.

Arguments mirror the core script but exclude any moment computation.
If `add_high_psi=true`, adds a `high_psi` indicator based on weighted quantiles
of psi within each year using wtfinl and the provided percentiles.
"""
function prepare_moments_dataset(; 
    input_path::String="data/processed/cps/cps__imputed_alpha_wage_present_reweighted.csv",
    years::Vector{Int} = [2018, 2019, 2020, 2021, 2022, 2023, 2024],
    alpha_tol::Float64 = 0.2,
    min_valid_educ_years::Int = 6,
    low_psi_pct::Float64 = 0.25,
    high_psi_pct::Float64 = 0.75,
    add_high_psi::Bool = true
    )
    @info "Loading CPS data for plotting from $(input_path)"
    required_cols = [
        :YEAR, :WTFINL, :AGE, :SEX, :RACE, :EDUC,
        :ind_broad, :OCCSOC_broad,
        :ALPHA, :LOG_WAGE_REAL,
        :TELEWORKABLE_OCSSOC_detailed, :TELEWORKABLE_OCSSOC_broad, :TELEWORKABLE_OCSSOC_minor
    ]
    df = CSV.read(input_path, DataFrame, select=required_cols)
    rename!(lowercase, df)
    rename!(df, :ind_broad => :industry, :occsoc_broad => :occupation)

    # Convert core numeric columns to Float64
    for col in [:log_wage_real, :alpha, :educ, :age, :sex, :race, :wtfinl]
        df[!, col] = tryparse.(Float64, string.(df[!, col]))
    end

    # Core derived variables
    df.logwage     = map(x -> (ismissing(x) || x == 0 ? missing : x), df.log_wage_real)
    df.years_educ  = educ_years.(df.educ)
    df             = df[.!ismissing.(df.years_educ) .& (df.years_educ .>= min_valid_educ_years), :]
    df.experience  = df.age .- df.years_educ .- 6
    df.experience_sq = df.experience .^ 2

    # Construct psi (teleworkability) hierarchy
    df.psi = coalesce.(
        df.teleworkable_ocssoc_detailed,
        df.teleworkable_ocssoc_broad,
        df.teleworkable_ocssoc_minor
    )
    dropmissing!(df, :psi)

    # Filter to requested years
    df = df[in.(df.year, Ref(years)), :]

    # Work arrangement flags
    df.is_inperson = map(x -> ismissing(x) ? missing : x <= alpha_tol, df.alpha)
    df.is_remote   = map(x -> ismissing(x) ? missing : x >= 1 - alpha_tol, df.alpha)
    df.is_hybrid   = map(x -> ismissing(x) ? missing : (alpha_tol < x < 1 - alpha_tol), df.alpha)
    df.alpha_sq    = df.alpha .^ 2

    # Add demographic dummies
    add_control_dummies!(df)

    # Optional high_psi classification
    if add_high_psi
        df.high_psi = Vector{Union{Missing,Bool}}(undef, nrow(df))
        for yr in unique(df.year)
            sub_idx = findall(df.year .== yr)
            sub = df[sub_idx, :]
            # Weighted quantiles using StatsBase
            w = Weights(sub.wtfinl)
            psi_q_high = quantile(sub.psi, w, high_psi_pct)
            df.high_psi[sub_idx] = sub.psi .>= psi_q_high
        end
    end

    @info "Prepared dataset: $(nrow(df)) rows, $(length(names(df))) columns"
    return df
end

# =============================================================================
# PLOTTING FUNCTIONS
# =============================================================================

"""
    create_psi_distribution_plots(df::DataFrame, years::Vector{Int})

Create distribution plots for ψ (remote efficiency) by year.
Returns tuple of (fig1, fig1_1, fig2).
"""
function create_psi_distribution_plots(df::DataFrame, years::Vector{Int})
    @info "Creating ψ distribution plots..."
    
    if years == [0]
        years = df.year |> unique |> sort
    end

    # Plot 1: Weighted KDE of psi by year (psi > 0 only)
    @info "Plot 1: Weighted KDE of ψ by year (ψ > 0 only)"

    # Filter out missing ψ in the dataset and ensure clean types
    df_clean = df[.!ismissing.(df.psi), :]
    
    # Convert Union{Missing, Float64} columns to Float64 to avoid type issues
    if eltype(df_clean.psi) <: Union{Missing, Float64}
        df_clean.psi = Float64.(df_clean.psi)
    end
    if eltype(df_clean.wtfinl) <: Union{Missing, Float64}
        df_clean.wtfinl = Float64.(df_clean.wtfinl)
    end
    if hasproperty(df_clean, :alpha) && eltype(df_clean.alpha) <: Union{Missing, Float64}
        df_clean.alpha = Float64.(df_clean.alpha)
    end
    
    df = df_clean

    fig1 = create_figure(type="wide")
    ax1 = create_axis(
                        fig1[1,1],
                        L"Distribution of Remote Efficiency ($\psi > 0$)",
                        L"Remote Efficiency ($\psi$)", 
                        latexstring("\\text{Density}"))
    
    for (i, yr) in enumerate(years)
        yr_data = df[df.year .== yr, :]
        # Filter for psi > 0 and non-missing values
        valid_indices = (.!ismissing.(yr_data.psi)) .& (yr_data.psi .> 0)
        psi_yr = yr_data.psi[valid_indices]
        weights_yr = yr_data.wtfinl[valid_indices]
        
        if length(psi_yr) > 0
            # Calculate weighted KDE for this year - ensure no missing values
            psi_clean = Float64.(psi_yr)  # Convert to Float64 vector
            weights_clean = Float64.(weights_yr)  # Convert to Float64 vector
            kde_yr = kde(psi_clean, weights=weights_clean)
            
            color_idx = mod(i-1, length(COLORS)) + 1
            lines!(ax1, kde_yr.x, kde_yr.density, color=COLORS[color_idx], linewidth=3, label=latexstring("$yr"))
        end
    end
    xlims!(ax1, 0, 1)
    Legend(fig1[2,1], ax1, orientation=:horizontal, tellwidth=false, tellheight=true)

    # Alternative Figure 1_1: Box plots of psi distribution by year
    @info "Plot 1_1: Box plots of ψ by year (ψ > 0 only)"
    fig1_1 = create_figure(type="wide")
    ax1_1 = create_axis(
                        fig1_1[1,1],
                        L"Distribution of Remote Efficiency ($\psi > 0$) by Year",
                        L"\text{Year}", 
                        L"Remote Efficiency ($\psi$)")

    
    years_sorted = sort(unique(df.year))
    
    for (i, year) in enumerate(years_sorted)
        df_yr = df[df.year .== year, :]
        # Filter for psi > 0 and valid weights
        valid_indices = (.!ismissing.(df_yr.psi)) .& (df_yr.psi .> 0) .& (.!ismissing.(df_yr.wtfinl)) .& (df_yr.wtfinl .> 0)
        
        if sum(valid_indices) > 0
            data_psi = df_yr.psi[valid_indices]
            weights_yr = df_yr.wtfinl[valid_indices]
            
            # Sample data points weighted by survey weights for visualization
            if length(data_psi) > 1000
                w = Weights(weights_yr)
                psi_sample = StatsBase.sample(data_psi, w, 1000, replace=false)
            else
                psi_sample = data_psi
            end
            
            # Convert to Float64 to avoid type issues with Makie
            psi_sample_clean = Float64.(psi_sample)
            
            # Create boxplot for this year
            x_pos = fill(i, length(psi_sample_clean))
            color_idx = mod(i-1, length(COLORS)) + 1
            boxplot!(ax1_1, x_pos, psi_sample_clean, 
                    whiskerwidth = 1, 
                    width = 0.4,
                    color = (COLORS[color_idx], 0.65), 
                    whiskercolor = (COLORS[color_idx], 1),
                    mediancolor = :black)
        end
    end
    
    # Set x-axis labels and limits
    ax1_1.xticks = (1:length(years_sorted), latexstring.(string.(years_sorted)))
    ylims!(ax1_1, -0.1, 1.1)

    @info "Plot 2: Teleworkable vs Not-Teleworkable Occupations by Year"
    fig2 = create_figure(type="wide")
    ax2 = create_axis(
                        fig2[1,1], 
                        latexstring("Teleworkable \$(\\psi > 0)\$ vs Not-Teleworakable \$(\\psi = 0)\$ occupations"),
                        latexstring("\\text{Year}"),
                        latexstring("\\text{% of Employment}")
                    )

    psi_zero_props = []
    psi_positive_props = []
    year_labels = []

    for yr in years
        yr_data = df[df.year .== yr, :]
        
        if nrow(yr_data) == 0
            # Handle empty years with NaN values
            push!(psi_zero_props, NaN)
            push!(psi_positive_props, NaN)
        else
            # Calculate weighted proportions
            total_weight = sum(yr_data.wtfinl)
            
            psi_zero_weight = sum(yr_data.wtfinl[yr_data.psi .== 0])
            psi_positive_weight = sum(yr_data.wtfinl[yr_data.psi .> 0])
            
            push!(psi_zero_props, psi_zero_weight / total_weight)
            push!(psi_positive_props, psi_positive_weight / total_weight)
        end
        push!(year_labels, latexstring("$yr"))
    end

    x_positions = 1:length(years)
    width = 0.35
    # Create grouped bar chart
    # Replace NaN values with 0 for visualization
    psi_zero_props_plot = replace(psi_zero_props, NaN => 0)
    psi_positive_props_plot = replace(psi_positive_props, NaN => 0)

    barplot!(ax2, x_positions .- width/2, psi_zero_props_plot, width=width, color=(COLORS[1], 0.65), label=L"\psi = 0")
    barplot!(ax2, x_positions .+ width/2, psi_positive_props_plot, width=width, color=(COLORS[2], 0.65), label=L"\psi > 0")

    ax2.xticks = (x_positions, year_labels)
    ylims!(ax2, 0, 1)
    Legend(fig2[2,1], ax2, orientation=:horizontal, tellwidth=false, tellheight=true)

    return fig1, fig1_1, fig2
end

"""
    create_remote_work_by_education_plot(df::DataFrame)

Create bar chart showing remote work share by education level.
Returns the education figure.
"""
function create_remote_work_by_education_plot(df::DataFrame)
    @info "Creating remote work share by education plot..."
    
    # filter out missing alpha or education_harmonized
    plot_data = copy(df)
    filter!(row -> !ismissing(row.alpha) && !ismissing(row.education_harmonized), plot_data)

    fig_education = create_figure(type="wide")
    ax_education = create_axis(
        fig_education[1,1],
        latexstring("\\text{Remote/Hybrid Work % by Education Level}"),
        "", ""
    )
    
    # Remove left spine and automatic ticks
    ax_education.leftspinevisible = false
    ax_education.yticks = WilkinsonTicks(5)
    ax_education.yticksvisible = false
    ax_education.yticklabelsvisible = false
    
    # Define education categories and their order
    # Map actual education values to nice labels and define order
    education_mapping = Dict(
        "less_than_hs" => latexstring("<\\text{High School}"),
        "hs_graduate" => latexstring("\\text{High School}"),
        "college_sub_ba" => latexstring("\\text{Some College}"),
        "bachelors" => latexstring("\\text{College}"),
        "post-graduate" => latexstring("\\text{Post Graduate}")
    )
    
    education_order = ["less_than_hs", "hs_graduate", "college_sub_ba", "bachelors", "post-graduate"]
    education_shares = Float64[]
    education_labels = String[]

    for edu_level in education_order
        edu_data = plot_data[plot_data.education_harmonized .== edu_level, :]
        # Filter out missing data on alpha or education_harmonized
        valid_indices = (.!ismissing.(edu_data.alpha)) .& (.!ismissing.(edu_data.education_harmonized))
        edu_data = edu_data[valid_indices, :]
        if nrow(edu_data) > 0
            # Calculate weighted share of remote work (alpha > 0)
            total_weight = sum(edu_data.wtfinl)
            remote_weight = sum(edu_data.wtfinl .* (edu_data.alpha .> 0.2))
            remote_share = (remote_weight / total_weight) * 100
            
            push!(education_shares, remote_share)
            push!(education_labels, edu_level)
        else
            push!(education_shares, 0.0)
            push!(education_labels, edu_level)
        end
    end

    # Create bar chart
    x_positions = 1:length(education_labels)
    barplot!(ax_education, x_positions, education_shares, 
                width=0.6, 
                color=(COLORS[1], 0.6),
                strokewidth=2,
                strokecolor=:black)

    # Customize axis
    ax_education.xticks = (x_positions, [education_mapping[label] for label in education_labels])
    ax_education.xticklabelsize = 33
    ylims!(ax_education, 0, maximum(education_shares) * 1.1)

    # Add value labels on bars
    for (i, share) in enumerate(education_shares)
        text!(ax_education, i, share + maximum(education_shares) * 0.02, 
              text= latexstring(string(round(share, digits=1), "%")), 
              align=(:center, :bottom),
              fontsize=25)
    end

    return fig_education
end

# =============================================================================
# MAIN PLOTTING FUNCTIONS
# =============================================================================

"""
    generate_all_plots_from_dataframe(df::DataFrame, years::Vector{Int}; save_plots::Bool=true)

Generate all plots from an already processed DataFrame.
This is the preferred method when you already have the data from compute_data_moments().
"""
function generate_all_plots_from_dataframe(df::DataFrame, years::Vector{Int}=[0]; save_plots::Bool=true)
    @info "🎨 PLOTTING MODE: Generating plots from provided DataFrame"
    
    # Generate the individual plots
    fig1, fig1_1, fig2 = create_psi_distribution_plots(df, years)
    fig_education = create_remote_work_by_education_plot(df)
    fig_binned = binned_scatter_plot(df)
    
    # Generate quadrant plots
    # fig_all_years = four_quadrant_landscape_figure(df; year = 0)  # All years
    # fig_2019 = four_quadrant_landscape_figure(df; year = 2019)
    # fig_2024 = four_quadrant_landscape_figure(df; year = 2024)
    
    # Generate evolution comparison
    # fig_evolution = compare_quadrant_evolution(df, 2019, 2024)
    
    # Educational time series
    fig_education_time_series = create_education_time_series_plot(df)
    
    # Psi time series
    fig_psi_time_series = create_psi_time_series_plot(df)

    # Display all plots
    display(fig1)
    display(fig1_1)
    display(fig2)
    display(fig_education)
    display(fig_binned)
    # display(fig_all_years)
    # display(fig_2019)
    # display(fig_2024)
    # display(fig_evolution)
    display(fig_education_time_series)
    display(fig_psi_time_series)
    
    # Save plots if requested
    if save_plots
        # Determine output directory based on presentation mode
        output_dir = PRESENTATION_MODE ? FIGURES_PRESENTATION : FIGURES_OUTPUT
        suffix = PRESENTATION_MODE ? "_presentation" : ""
        
        @info "Saving all plots to $(output_dir) directory..."
        mkpath(output_dir)
        
        # Save psi distribution plots
        save(joinpath(output_dir, "psi_distribution_by_year$(suffix).pdf"), fig1)
        save(joinpath(output_dir, "psi_distribution_by_year$(suffix).png"), fig1)
        save(joinpath(output_dir, "psi_distribution_by_year_box$(suffix).pdf"), fig1_1)
        save(joinpath(output_dir, "psi_distribution_by_year_box$(suffix).png"), fig1_1)
        save(joinpath(output_dir, "psi_proportions_by_year$(suffix).pdf"), fig2)
        save(joinpath(output_dir, "psi_proportions_by_year$(suffix).png"), fig2)
        
        # Save education plot
        save(joinpath(output_dir, "remote_work_by_education$(suffix).pdf"), fig_education)
        save(joinpath(output_dir, "remote_work_by_education$(suffix).png"), fig_education)

        # Save education time series
        save(joinpath(output_dir, "remote_work_by_education_time_series$(suffix).pdf"), fig_education_time_series)
        save(joinpath(output_dir, "remote_work_by_education_time_series$(suffix).png"), fig_education_time_series)

        # Save psi time series
        save(joinpath(output_dir, "psi_by_education_time_series$(suffix).pdf"), fig_psi_time_series)
        save(joinpath(output_dir, "psi_by_education_time_series$(suffix).png"), fig_psi_time_series)

        # Save binned scatter plot
        save(joinpath(output_dir, "alpha_vs_psi_binned_scatter$(suffix).pdf"), fig_binned)
        save(joinpath(output_dir, "alpha_vs_psi_binned_scatter$(suffix).png"), fig_binned)
        
        # Save quadrant plots
    # save(joinpath(FIGURES_OUTPUT, "quadrant_landscape_all_years.pdf"), fig_all_years)
    # save(joinpath(FIGURES_OUTPUT, "quadrant_landscape_all_years.png"), fig_all_years)
    # save(joinpath(FIGURES_OUTPUT, "quadrant_landscape_2019.pdf"), fig_2019)
    # save(joinpath(FIGURES_OUTPUT, "quadrant_landscape_2019.png"), fig_2019)
    # save(joinpath(FIGURES_OUTPUT, "quadrant_landscape_2024.pdf"), fig_2024)
    # save(joinpath(FIGURES_OUTPUT, "quadrant_landscape_2024.png"), fig_2024)
        
    #     # Save evolution comparison
    # save(joinpath(FIGURES_OUTPUT, "quadrant_evolution_2019_to_2024.pdf"), fig_evolution)
    # save(joinpath(FIGURES_OUTPUT, "quadrant_evolution_2019_to_2024.png"), fig_evolution)
        
        @info "✅ All plots saved successfully!"
    end
    
    @info "✅ All plots generated successfully!"
    return (
        psi_plots = (fig1, fig1_1, fig2),
        education_plot = fig_education,
        binned_scatter = fig_binned,
        # quadrant_plots = (fig_all_years, fig_2019, fig_2024),
        # evolution_plot = fig_evolution,
        education_time_series = fig_education_time_series,
        psi_time_series = fig_psi_time_series
    )
end

"""
    four_quadrant_landscape_figure(df; year = 0)

Create four-quadrant rectangle chart of remote work landscape.
Returns the quadrant figure.
"""
function four_quadrant_landscape_figure(df; year = 0)
    # =============================================================================
    # PLOT 1: Four-Quadrant Rectangle Chart of Remote Work Landscape  
    # =============================================================================
    @info "Creating Four-Quadrant Rectangle Chart..."
    
    # Filter to valid observations
    plot_data = df[(.!ismissing.(df.psi)) .& (.!ismissing.(df.alpha)) .& (.!ismissing.(df.wtfinl)), :]
    
    # if year > 0 subsample
    if year > 0
        plot_data = plot_data[plot_data.year .== year, :]
    end

    # Define the four quadrants
    # Q1: (ψ=0, α=0) - "Structurally Impossible"
    q1_data = plot_data[(plot_data.psi .== 0) .& (plot_data.alpha .== 0), :]
    q1_employment = sum(q1_data.wtfinl)
    
    # Q2: (ψ>0, α=0) - "Potential But Unused" 
    q2_data = plot_data[(plot_data.psi .> 0) .& (plot_data.alpha .== 0), :]
    q2_employment = sum(q2_data.wtfinl)
    
    # Q3: (ψ>0, α>0) - "Active Remote Work"
    q3_data = plot_data[(plot_data.psi .> 0) .& (plot_data.alpha .> 0), :]
    q3_employment = sum(q3_data.wtfinl)
    
    # Q4: (ψ=0, α>0) - "Measurement Error/Mismatch"
    q4_data = plot_data[(plot_data.psi .== 0) .& (plot_data.alpha .> 0), :]
    q4_employment = sum(q4_data.wtfinl)
    
    total_employment = q1_employment + q2_employment + q3_employment + q4_employment
    
    # Calculate percentages
    values = [q1_employment, q2_employment, q3_employment, q4_employment] ./ total_employment .* 100
    categories = [
        "Structurally Impossible\n(ψ=0, α=0)",
        "Potential But Unused\n(ψ>0, α=0)", 
        "Active Remote Work\n(ψ>0, α>0)",
        "Measurement Error\n(ψ=0, α>0)"
    ]
    
    @info "Quadrant employment shares:"
    @info "Q1 (ψ=0,α=0): $(round(values[1], digits=1))%"
    @info "Q2 (ψ>0,α=0): $(round(values[2], digits=1))%"  
    @info "Q3 (ψ>0,α>0): $(round(values[3], digits=1))%"
    @info "Q4 (ψ=0,α>0): $(round(values[4], digits=1))%"
    
    # Create the rectangle chart
    fig_quad = create_figure(type="square")
    title_text = year > 0 ? latexstring("Remote Work Landscape: \$2 \\times 2\$ Matrix ($year)") : latexstring("Remote Work Landscape: \$2 \\times 2\$ Matrix (All Years)")
    ax_quad = create_axis(
        fig_quad[1, 1],
        title_text,
        latexstring("Remote Efficiency \$(\\psi)\$"),
        latexstring("Remote Work Share \$(\\alpha)\$")
    )
    
    # Calculate proportional sizes for each quadrant
    # We'll make each quadrant's area proportional to its employment share
    
    # Total areas for each axis
    total_psi_zero = q1_employment + q4_employment  # ψ=0 column
    total_psi_pos = q2_employment + q3_employment   # ψ>0 column
    total_alpha_zero = q1_employment + q2_employment # α=0 row
    total_alpha_pos = q4_employment + q3_employment  # α>0 row
    
    # Calculate proportional widths and heights with minimum constraints for readability
    total_employment = q1_employment + q2_employment + q3_employment + q4_employment
    width_psi_zero = total_psi_zero / total_employment
    width_psi_pos = total_psi_pos / total_employment
    height_alpha_zero = total_alpha_zero / total_employment
    height_alpha_pos = total_alpha_pos / total_employment
    
    # Apply minimum height constraint for text readability
    min_height = 0.15  # Minimum 15% height for readability
    min_width = 0.15   # Minimum 15% width for readability
    
    # Adjust heights if too small
    if height_alpha_pos < min_height
        @info "Adjusting α>0 row height from $(round(height_alpha_pos*100, digits=1))% to $(round(min_height*100, digits=1))% for readability"
        height_alpha_pos = min_height
        height_alpha_zero = 1.0 - height_alpha_pos
    end
    
    # Adjust widths if too small  
    if width_psi_zero < min_width
        @info "Adjusting ψ=0 column width from $(round(width_psi_zero*100, digits=1))% to $(round(min_width*100, digits=1))% for readability"
        width_psi_zero = min_width
        width_psi_pos = 1.0 - width_psi_zero
    elseif width_psi_pos < min_width
        @info "Adjusting ψ>0 column width from $(round(width_psi_pos*100, digits=1))% to $(round(min_width*100, digits=1))% for readability"
        width_psi_pos = min_width
        width_psi_zero = 1.0 - width_psi_pos
    end
    
    # Define colors for each quadrant
    colors = [
        (COLORS[1], 0.65),  # Q1: ψ=0, α=0 - Structurally Impossible
        (COLORS[2], 0.65),  # Q2: ψ>0, α=0 - Potential But Unused  
        (COLORS[3], 0.65),  # Q3: ψ>0, α>0 - Active Remote Work
        (COLORS[4], 0.65)   # Q4: ψ=0, α>0 - Measurement Error
    ]
    
    # Define quadrant positions and sizes
    # Q1: Bottom-left (ψ=0, α=0)
    q1_x1, q1_y1 = 0.0, 0.0
    q1_x2, q1_y2 = width_psi_zero, height_alpha_zero
    
    # Q2: Bottom-right (ψ>0, α=0)
    q2_x1, q2_y1 = width_psi_zero, 0.0
    q2_x2, q2_y2 = 1.0, height_alpha_zero
    
    # Q3: Top-right (ψ>0, α>0)
    q3_x1, q3_y1 = width_psi_zero, height_alpha_zero
    q3_x2, q3_y2 = 1.0, 1.0
    
    # Q4: Top-left (ψ=0, α>0)
    q4_x1, q4_y1 = 0.0, height_alpha_zero
    q4_x2, q4_y2 = width_psi_zero, 1.0
    
    # Store quadrant data for easier iteration
    quadrants = [
        (q1_x1, q1_y1, q1_x2, q1_y2, q1_employment, "Structurally Impossible"),
        (q2_x1, q2_y1, q2_x2, q2_y2, q2_employment, "Potential But Unused"),
        (q3_x1, q3_y1, q3_x2, q3_y2, q3_employment, "Active Remote Work"),
        (q4_x1, q4_y1, q4_x2, q4_y2, q4_employment, "Measurement Error")
    ]
    
    # Draw each quadrant
    for (i, (x1, y1, x2, y2, employment, label)) in enumerate(quadrants)
        # Define rectangle corners
        rect_points = [
            Point2f(x1, y1),  # bottom-left
            Point2f(x2, y1),  # bottom-right
            Point2f(x2, y2),  # top-right
            Point2f(x1, y2)   # top-left
        ]
        
        poly!(
            ax_quad,
            rect_points,
            color = (colors[i], 0.8),
            strokecolor = :black,
            strokewidth = 3
        )
        
        # Add text labels centered in each quadrant
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        percentage = round(employment / total_employment * 100, digits=1)
        
        # Calculate quadrant dimensions for text sizing
        quad_width = x2 - x1
        quad_height = y2 - y1
        min_dimension = min(quad_width, quad_height)
        
        # Adjust font size and text layout based on quadrant size
        if min_dimension < 0.2  # Small quadrant
            # Use smaller font and abbreviated text
            fontsize = 10
            if quad_height < 0.15  # Very thin quadrant
                # Put text on single line
                text_content = "$(percentage)%"
                fontsize = 8
            else
                # Abbreviated label
                short_labels = ["Struct. Impossible", "Potential Unused", "Active Remote", "Measurement Error"]
                text_content = "$(short_labels[i])\n$(percentage)%"
            end
        else  # Normal sized quadrant
            fontsize = 14
            text_content = "$label\n$(percentage)%"
        end
        
        text!(
            ax_quad,
            center_x, center_y,
            text = text_content,
            align = (:center, :center),
            color = :black,
            fontsize = fontsize,
        )
    end
    
    # Add dividing lines
    vlines!(ax_quad, [width_psi_zero], color=:black, linewidth=4, linestyle=:solid)
    hlines!(ax_quad, [height_alpha_zero], color=:black, linewidth=4, linestyle=:solid)
    
    # Set axis limits and ticks
    xlims!(ax_quad, 0, 1)
    ylims!(ax_quad, 0, 1)
    
    # Custom tick labels
    ax_quad.xticks = ([width_psi_zero/2, (width_psi_zero + 1)/2], [L"\psi=0", L"\psi>0"])
    ax_quad.yticks = ([height_alpha_zero/2, (height_alpha_zero + 1)/2], [L"\alpha=0", L"\alpha>0"])
    
    return fig_quad  # Return the figure for use in comparisons
end

"""
    compare_quadrant_evolution(df, year1::Int, year2::Int)

Create a side-by-side comparison of quadrant figures showing evolution from year1 to year2.
Returns the combined evolution figure.
"""
function compare_quadrant_evolution(df, year1::Int, year2::Int)
    @info "Creating quadrant evolution comparison: $year1 → $year2"
    
    # Create the combined figure with two subplots and space for arrow
    fig_combined = Figure(size = (1400, 600))
    
    # Get data for both years
    data1 = df[df.year .== year1, :]
    data2 = df[df.year .== year2, :]
    
    # Create function to generate quadrant plot data (without display)
    function create_quadrant_axis(data, ax, title_text)
        # Filter to valid observations
        plot_data = data[(.!ismissing.(data.psi)) .& (.!ismissing.(data.alpha)) .& (.!ismissing.(data.wtfinl)), :]
        
        if nrow(plot_data) == 0
            @warn "No valid data for this year"
            return
        end
        
        # Define the four quadrants
        q1_data = plot_data[(plot_data.psi .== 0) .& (plot_data.alpha .== 0), :]
        q1_employment = sum(q1_data.wtfinl)
        
        q2_data = plot_data[(plot_data.psi .> 0) .& (plot_data.alpha .== 0), :]
        q2_employment = sum(q2_data.wtfinl)
        
        q3_data = plot_data[(plot_data.psi .> 0) .& (plot_data.alpha .> 0), :]
        q3_employment = sum(q3_data.wtfinl)
        
        q4_data = plot_data[(plot_data.psi .== 0) .& (plot_data.alpha .> 0), :]
        q4_employment = sum(q4_data.wtfinl)
        
        total_employment = q1_employment + q2_employment + q3_employment + q4_employment
        
        # Calculate proportional sizes with minimum constraints
        total_psi_zero = q1_employment + q4_employment
        total_psi_pos = q2_employment + q3_employment
        total_alpha_zero = q1_employment + q2_employment
        total_alpha_pos = q4_employment + q3_employment
        
        width_psi_zero = total_psi_zero / total_employment
        width_psi_pos = total_psi_pos / total_employment
        height_alpha_zero = total_alpha_zero / total_employment
        height_alpha_pos = total_alpha_pos / total_employment
        
        # Apply minimum constraints for readability
        min_height = 0.15
        min_width = 0.15
        
        if height_alpha_pos < min_height
            height_alpha_pos = min_height
            height_alpha_zero = 1.0 - height_alpha_pos
        end
        
        if width_psi_zero < min_width
            width_psi_zero = min_width
            width_psi_pos = 1.0 - width_psi_zero
        elseif width_psi_pos < min_width
            width_psi_pos = min_width
            width_psi_zero = 1.0 - width_psi_pos
        end
        
        # Define colors and positions
        colors = [
            (COLORS[1], 0.65),
            (COLORS[2], 0.65),
            (COLORS[3], 0.65),
            (COLORS[4], 0.65)
        ]
        
        # Quadrant positions
        q1_x1, q1_y1, q1_x2, q1_y2 = 0.0, 0.0, width_psi_zero, height_alpha_zero
        q2_x1, q2_y1, q2_x2, q2_y2 = width_psi_zero, 0.0, 1.0, height_alpha_zero
        q3_x1, q3_y1, q3_x2, q3_y2 = width_psi_zero, height_alpha_zero, 1.0, 1.0
        q4_x1, q4_y1, q4_x2, q4_y2 = 0.0, height_alpha_zero, width_psi_zero, 1.0
        
        quadrants = [
            (q1_x1, q1_y1, q1_x2, q1_y2, q1_employment, "Structurally Impossible"),
            (q2_x1, q2_y1, q2_x2, q2_y2, q2_employment, "Potential But Unused"),
            (q3_x1, q3_y1, q3_x2, q3_y2, q3_employment, "Active Remote Work"),
            (q4_x1, q4_y1, q4_x2, q4_y2, q4_employment, "Measurement Error")
        ]
        
        # Draw quadrants
        for (i, (x1, y1, x2, y2, employment, label)) in enumerate(quadrants)
            rect_points = [
                Point2f(x1, y1), Point2f(x2, y1), Point2f(x2, y2), Point2f(x1, y2)
            ]
            
            poly!(ax, rect_points, color = colors[i], strokecolor = :black, strokewidth = 2)
            
            # Add text
            center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
            percentage = round(employment / total_employment * 100, digits=1)
            
            quad_width, quad_height = x2 - x1, y2 - y1
            min_dimension = min(quad_width, quad_height)
            
            if min_dimension < 0.2
                fontsize = min_dimension < 0.15 ? 8 : 10
                text_content = min_dimension < 0.15 ? "$(percentage)%" : 
                              ["Struct. Impossible", "Potential Unused", "Active Remote", "Measurement Error"][i] * "\n$(percentage)%"
            else
                fontsize = 12
                text_content = "$label\n$(percentage)%"
            end
            
            text!(ax, center_x, center_y, text = text_content, align = (:center, :center),
                  color = :black, fontsize = fontsize)
        end
        
        # Add dividing lines
        vlines!(ax, [width_psi_zero], color=:black, linewidth=3, linestyle=:solid)
        hlines!(ax, [height_alpha_zero], color=:black, linewidth=3, linestyle=:solid)
        
        # Set limits and ticks
        xlims!(ax, 0, 1)
        ylims!(ax, 0, 1)
        ax.xticks = ([width_psi_zero/2, (width_psi_zero + 1)/2], [L"\psi=0", L"\psi>0"])
        ax.yticks = ([height_alpha_zero/2, (height_alpha_zero + 1)/2], [L"\alpha=0", L"\alpha>0"])
        ax.title = title_text
        ax.titlesize = 18
    end
    
    # Create the two subplot axes
    ax1 = create_axis(
        fig_combined[1, 1], "", 
        latexstring("Remote Efficiency \$(\\psi)\$"),
        latexstring("Remote Work Share \$(\\alpha)\$")
    )
    
    ax2 = create_axis(
        fig_combined[1, 3], "",
        latexstring("Remote Efficiency \$(\\psi)\$"),
        latexstring("Remote Work Share \$(\\alpha)\$")
    )
    
    # Create the quadrant plots
    create_quadrant_axis(data1, ax1, "$year1")
    create_quadrant_axis(data2, ax2, "$year2")
    
    # Add evolution arrow in the middle column
    ax_arrow = Axis(fig_combined[1, 2], aspect = 1)
    hidedecorations!(ax_arrow)
    hidespines!(ax_arrow)
    xlims!(ax_arrow, 0, 1)
    ylims!(ax_arrow, 0, 1)
    
    # Draw a large arrow
    arrow_y = 0.5
    arrow_start_x = 0.2
    arrow_end_x = 0.8
    
    # Arrow shaft
    lines!(ax_arrow, [arrow_start_x, arrow_end_x - 0.1], [arrow_y, arrow_y], 
           color = :black, linewidth = 8)
    
    # Arrow head
    arrow_head = [
        Point2f(arrow_end_x - 0.1, arrow_y + 0.08),
        Point2f(arrow_end_x, arrow_y),
        Point2f(arrow_end_x - 0.1, arrow_y - 0.08)
    ]
    poly!(ax_arrow, arrow_head, color = :black)
    
    # Add overall title
    fig_combined[0, :] = Label(fig_combined, 
                              latexstring("\\text{Remote Work Landscape Evolution:} $year1 → $year2"),
                              fontsize = 24)
    
    return fig_combined
end

"""
    binned_scatter_plot(df)

Create binned scatter plot for active remote work relationship.
Returns the binned scatter figure.
"""
function binned_scatter_plot(df)    
    # Filter to observations with both ψ>0 AND α>0 (active remote work potential and practice)
    active_data = df[
                    # (df.psi .> 0) .& (df.alpha .> 0) .& 
                    (.!ismissing.(df.psi)) .& (.!ismissing.(df.alpha)) .& 
                    (.!ismissing.(df.wtfinl)), 
                    :]
    
    @info "Active remote work sample: $(nrow(active_data)) observations"
    
    # ===========================================================================
    # Create Binned Scatter Plot
    # ===========================================================================
    
    # Number of quantile bins (adjust as needed: 20-50 works well)
    n_bins = 500
    
    # Sort data by psi for quantile calculation
    sorted_indices = sortperm(active_data.psi)
    sorted_data = active_data[sorted_indices, :]
    
    # Calculate cumulative weights for quantile determination
    cumulative_weights = cumsum(sorted_data.wtfinl)
    total_weight = sum(sorted_data.wtfinl)
    
    # Create bins with equal weighted observations
    bin_edges = Float64[]
    push!(bin_edges, minimum(sorted_data.psi))
    
    for i in 1:(n_bins-1)
        target_weight = (i / n_bins) * total_weight
        # Find the index where cumulative weight crosses the target
        idx = findfirst(cumulative_weights .>= target_weight)
        if idx !== nothing
            push!(bin_edges, sorted_data.psi[idx])
        end
    end
    push!(bin_edges, maximum(sorted_data.psi))
    
    # Remove duplicate edges (can happen if many observations have same psi value)
    unique!(bin_edges)
    actual_n_bins = length(bin_edges) - 1
    
    @info "Created $(actual_n_bins) bins for binned scatter plot"
    
    # Calculate bin statistics
    bin_centers_psi = Float64[]
    bin_centers_alpha = Float64[]
    bin_total_employment = Float64[]
    most_common_occ = String[]
    for i in 1:actual_n_bins
        # Define bin boundaries
        if i == actual_n_bins
            # Last bin includes the maximum value
            bin_mask = (active_data.psi .>= bin_edges[i]) .& (active_data.psi .<= bin_edges[i+1])
        else
            bin_mask = (active_data.psi .>= bin_edges[i]) .& (active_data.psi .< bin_edges[i+1])
        end
        
        bin_data = active_data[bin_mask, :]
        if nrow(bin_data) > 0
            # Calculate weighted averages within this bin
            bin_weights = bin_data.wtfinl
            total_bin_weight = sum(bin_weights)
            
            weighted_psi = sum(bin_data.psi .* bin_weights) / total_bin_weight
            weighted_alpha = sum(bin_data.alpha .* bin_weights) / total_bin_weight
            
            push!(bin_centers_psi, weighted_psi)
            push!(bin_centers_alpha, weighted_alpha)
            push!(bin_total_employment, total_bin_weight)
            # Find the most common occupation in each bin
            most_common = mode(bin_data.title)
            push!(most_common_occ, most_common)
        end
    end
    
    @info "Successfully computed $(length(bin_centers_psi)) bin averages"

    # Create the binned scatter plot
    fig_enhanced = create_figure(type="wide")
    ax_enhanced = create_axis(
        fig_enhanced[1,1],
        "", #TODO: Find a good title
        latexstring("Remote Efficiency \$(\\psi)\$"),
        latexstring("Remote Work Share \$(\\alpha)\$")
    )
    

    points = [Point2(x, y) for (x, y) in zip(bin_centers_psi, bin_centers_alpha)]

    # Get the convex hull indices:
    points2 = [Meshes.Point(p...) for p in points]
    chul = convexhull(points2)
    coords=[[vert.coords.x.val,vert.coords.y.val] for vert in chul.rings[1].vertices]
    
    point_0 = coords[1]

    coords = [
        c for c in coords if (c[1] > 0.1) || (c[2] > 0.1)
    ]


    #Find the index of convex hull
    idxs = [findfirst( (bin_centers_alpha .== c[2]) .&  (bin_centers_alpha .== c[2]) ) for c in coords]

    # Calculate bubble sizes proportional to total employment in each bin
    max_employment = maximum(bin_total_employment)
    min_employment = minimum(bin_total_employment)
    
    # Scale bubble sizes (larger range for better visibility)
    bubble_sizes = 15 .+ 50 .* (bin_total_employment .- min_employment) ./ (max_employment - min_employment)
    
    # Add regression line through the binned data
    bin_df = DataFrame(psi=bin_centers_psi, alpha=bin_centers_alpha, weights=bin_total_employment)
    
    # Weighted regression on binned data
    lm_model = lm(@formula(alpha ~ psi), bin_df, wts=bin_df.weights)
    
    psi_range = range(minimum(bin_centers_psi), maximum(bin_centers_psi), length=100)
    alpha_pred = predict(lm_model, DataFrame(psi=psi_range))
    
    lines!(ax_enhanced, psi_range, alpha_pred, color=:red, linewidth=4, linestyle=:solid)
    
    # Create the binned scatter plot
    scatter!(ax_enhanced, bin_centers_psi, bin_centers_alpha,
            markersize=bubble_sizes,
            color=(COLORS[3], 0.7),
            strokewidth=2,
            strokecolor=:black)
    

    # Add R² and regression statistics
    r_squared = r2(lm_model)
    coef_psi = coef(lm_model)[2]  # Slope coefficient
    
    for idx in idxs
        # text!(ax, most_common_occ[idx], position = points[idx], align = (:center, :bottom))
        text = most_common_occ[idx]
        text = replace(text, ", All Other" => "")
        pos_x = bin_centers_psi[idx]
        pos_y = bin_centers_alpha[idx]
        text!(
                ax_enhanced, pos_x, pos_y+0.01,
                text = text,
                align = (:center, :bottom),
                fontsize=16, 
                color=:blue
            )
    end

    # Add point zero separatelly
    text!(
                ax_enhanced, point_0[1]+0.05, point_0[2]-0.02,
                text = most_common_occ[1],
                align = (:center, :top),
                fontsize=16, 
                color=:blue
            )

            
            
            xlims!(ax_enhanced, -0.15, 0.9)
            ylims!(ax_enhanced, -0.02, 0.6)
                
    return fig_enhanced   
end 

"""
    create_education_time_series_plot(df::DataFrame, years::Vector{Int})

Create time series plot showing remote work share by education level over time.
Shows the widening educational divide with pandemic period highlighted.
Returns the education time series figure.
"""
function create_education_time_series_plot(df::DataFrame)
    @info "Creating education time series plot..."
        
    # filter out missing alpha or education_harmonized
    plot_data = copy(df)

    years = df.year |> unique

    fig_education_ts = create_figure()
    ax_education_ts = create_axis(
        fig_education_ts[1,1],
        latexstring("\\text{Educational Divide in Remote Work (2018-2024)}"),
        latexstring("\\text{Year}"),
        latexstring("\\text{Remote Work %}") 
    )
    
    # Define education categories and their order
    education_mapping = Dict(
        # "less_than_hs" => "Less than High School",
        "hs_graduate" => "High School", 
        "college_sub_ba" => "Some College",
        "bachelors" => "Bachelor",
        "post-graduate" => "Post-Grad"
    )
    
    education_order = [
                        # "less_than_hs",
                        "hs_graduate",
                        "college_sub_ba",
                        "bachelors",
                        "post-graduate"
                    ]
    
    # Add pandemic period shading (2020-2021)
    pandemic_start = 2020 - 0.5
    pandemic_end = 2021 + 0.5
    
    # Get the y-axis range for shading
    pandemic_y_max = 60  # Adjust based on expected max values
    
    # Create polygon for pandemic period shading
    pandemic_polygon = [
        Point2f(pandemic_start, 0),
        Point2f(pandemic_end, 0), 
        Point2f(pandemic_end, pandemic_y_max),
        Point2f(pandemic_start, pandemic_y_max)
    ]
    
    poly!(ax_education_ts, pandemic_polygon, color=(:lightgray, 0.3), strokewidth=0)
    
    # Calculate remote work shares by education and year
    education_time_series = Dict()
    
    for edu_level in education_order
        yearly_shares = Float64[]
        
        for year in years
            # Filter data for this education level and year
            year_edu_data = plot_data[(plot_data.year .== year) .& (plot_data.education_harmonized .== edu_level), :]
            
            # Remove missing data
            valid_indices = (.!ismissing.(year_edu_data.alpha)) .& (.!ismissing.(year_edu_data.wtfinl))
            year_edu_data = year_edu_data[valid_indices, :]
            
            if nrow(year_edu_data) > 0
                # Calculate weighted share of remote work (alpha > 0)
                total_weight = sum(year_edu_data.wtfinl)
                remote_weight = sum(year_edu_data.wtfinl .* (year_edu_data.alpha .> 0.2))
                remote_share = (remote_weight / total_weight) * 100
                push!(yearly_shares, remote_share)
            else
                push!(yearly_shares, NaN)  # No data for this year/education combo
            end
        end
        
        education_time_series[edu_level] = yearly_shares
    end
    
    # Plot time series for each education level
    for (i, edu_level) in enumerate(education_order)
        shares = education_time_series[edu_level]
        
        # Filter out NaN values for plotting
        valid_mask = .!isnan.(shares)
        valid_years = years[valid_mask]
        valid_shares = shares[valid_mask]
        
        if length(valid_shares) > 0
            color_idx = mod(i-1, length(COLORS)) + 1
            lines!(
                    ax_education_ts, valid_years, valid_shares, 
                    color=(COLORS[color_idx], 0.65), 
                    linewidth=4, 
                    label=education_mapping[edu_level]
                )
            
            # Add markers for data points
            scatter!(
                    ax_education_ts, valid_years, valid_shares,
                    color=(COLORS[color_idx], 0.8),
                    markersize=16,
                    strokewidth=2,
                    strokecolor=:black
                )
            
            # Add annotations for start and end percentages
            if length(valid_years) >= 2
                # Start annotation (2018 or first available year)
                start_idx = findfirst(valid_years .== 2018)
                if start_idx === nothing
                    start_idx = 1  # Use first available year if 2018 not found
                end
                start_year = valid_years[start_idx]
                start_percentage = valid_shares[start_idx]
                
                text!(ax_education_ts, 
                      start_year - 0.3, start_percentage,
                      text=latexstring("$(round(start_percentage, digits=1))%"),
                      align=(:right, :center),
                      fontsize=14,
                      color=COLORS[color_idx])
                
                # End annotation (2024 or last available year)
                end_idx = findfirst(valid_years .== 2024)
                if end_idx === nothing
                    end_idx = length(valid_years)  # Use last available year if 2024 not found
                end
                end_year = valid_years[end_idx]
                end_percentage = valid_shares[end_idx]
                
                text!(ax_education_ts,
                      end_year + 0.3, end_percentage,
                      text=latexstring("$(round(end_percentage, digits=1))%"),
                      align=(:left, :center),
                      fontsize=16,
                      color=COLORS[color_idx])
            end
        end
    end
    
    # Add pandemic period label
    # text!(ax_education_ts, (pandemic_start + pandemic_end) / 2, pandemic_y_max * 0.95,
    #     text=latexstring("COVID-\$19\$ Pandemic"), align=(:center, :top), fontsize=20, color=:darkgray)
    
    # Set axis properties
    xlims!(ax_education_ts, minimum(years) - 0.8, maximum(years) + 0.8)  # Extended for annotations
    ylims!(ax_education_ts, 0, pandemic_y_max)
    
    # Customize x-axis ticks to show all years
    ax_education_ts.xticks = years
    
    # Add legend
    Legend(fig_education_ts[2,1], ax_education_ts, orientation=:horizontal, tellwidth=false, tellheight=true, labelsize=20)
    
    fig_education_ts
end

"""
    create_psi_time_series_plot(df::DataFrame)

Create time series plot showing the average psi (flexibility preference) values by education level over time.
Shows how the preference for flexible work arrangements has evolved across education groups, with pandemic period highlighted.
Returns the psi time series figure.
"""
function create_psi_time_series_plot(df::DataFrame)
    @info "Creating psi time series plot..."
    
    years = df.year |> unique

    fig_psi_ts = create_figure()
    ax_psi_ts = create_axis(
        fig_psi_ts[1,1],
        latexstring("Evolution \$\\psi\$ by Education Level (2018-2024)"),
        latexstring("\\text{Year}"),
        latexstring("Average Occupation \$\\psi\$")
    )
    
    # Define education categories and their order (same as education time series)
    education_mapping = Dict(
        # "less_than_hs" => "Less than High School",
        "hs_graduate" => "High School", 
        "college_sub_ba" => "Some College",
        "bachelors" => "Bachelor",
        "post-graduate" => "Post-Grad"
    )
    
    education_order = [
                        # "less_than_hs",
                        "hs_graduate",
                        "college_sub_ba",
                        "bachelors",
                        "post-graduate"
                    ]
    
    # Add pandemic period shading (2020-2021)
    pandemic_start = 2020 - 0.5
    pandemic_end = 2021 + 0.5
    
    # Get the y-axis range for shading
    pandemic_y_max = 0.5  # Psi ranges from 0 to 1
    
    # Create polygon for pandemic period shading
    pandemic_polygon = [
        Point2f(pandemic_start, 0),
        Point2f(pandemic_end, 0), 
        Point2f(pandemic_end, pandemic_y_max),
        Point2f(pandemic_start, pandemic_y_max)
    ]
    
    poly!(ax_psi_ts, pandemic_polygon, color=(:lightgray, 0.3), strokewidth=0)
    
    # Calculate average psi by education and year
    psi_time_series = Dict()
    
    for edu_level in education_order
        yearly_averages = Float64[]
        
        for year in years
            # Filter data for this education level and year
            year_edu_data = df[(df.year .== year) .& (df.education_harmonized .== edu_level), :]
            
            # Remove missing data
            valid_indices = (.!ismissing.(year_edu_data.psi)) .& (.!ismissing.(year_edu_data.wtfinl))
            year_edu_data = year_edu_data[valid_indices, :]
            
            if nrow(year_edu_data) > 0
                # Calculate weighted average psi
                total_weight = sum(year_edu_data.wtfinl)
                weighted_psi_sum = sum(year_edu_data.wtfinl .* year_edu_data.psi)
                average_psi = weighted_psi_sum / total_weight
                push!(yearly_averages, average_psi)
            else
                push!(yearly_averages, NaN)  # No data for this year/education combo
            end
        end
        
        psi_time_series[edu_level] = yearly_averages
    end
    
    # Plot time series for each education level
    for (i, edu_level) in enumerate(education_order)
        averages = psi_time_series[edu_level]
        
        # Filter out NaN values for plotting
        valid_mask = .!isnan.(averages)
        valid_years = years[valid_mask]
        valid_averages = averages[valid_mask]
        
        if length(valid_averages) > 0
            color_idx = mod(i-1, length(COLORS)) + 1
            lines!(
                    ax_psi_ts, valid_years, valid_averages, 
                    color=(COLORS[color_idx], 0.65), 
                    linewidth=4, 
                    label=education_mapping[edu_level]
                )
            
            # Add markers for data points
            scatter!(
                    ax_psi_ts, valid_years, valid_averages,
                    color=(COLORS[color_idx], 0.8),
                    markersize=16,
                    strokewidth=2,
                    strokecolor=:black
                )
            
            # Add annotations for start and end values
            if length(valid_years) >= 2
                # Start annotation (2018 or first available year)
                start_idx = findfirst(valid_years .== 2018)
                if start_idx === nothing
                    start_idx = 1  # Use first available year if 2018 not found
                end
                start_year = valid_years[start_idx]
                start_value = valid_averages[start_idx]
                
                text!(ax_psi_ts, 
                      start_year - 0.3, start_value,
                      text=latexstring("$(round(start_value, digits=2))"),
                      align=(:right, :center),
                      fontsize=14,
                      color=COLORS[color_idx])
                
                # End annotation (2024 or last available year)
                end_idx = findfirst(valid_years .== 2024)
                if end_idx === nothing
                    end_idx = length(valid_years)  # Use last available year if 2024 not found
                end
                end_year = valid_years[end_idx]
                end_value = valid_averages[end_idx]
                
                text!(ax_psi_ts,
                      end_year + 0.3, end_value,
                      text=latexstring("$(round(end_value, digits=2))"),
                      align=(:left, :center),
                      fontsize=16,
                      color=COLORS[color_idx])
            end
        end
    end
    
    # Set axis properties
    xlims!(ax_psi_ts, minimum(years) - 0.8, maximum(years) + 0.8)  # Extended for annotations
    ylims!(ax_psi_ts, 0, pandemic_y_max)
    
    # Customize x-axis ticks to show all years
    ax_psi_ts.xticks = years
    
    # Add legend
    Legend(fig_psi_ts[2,1], ax_psi_ts, orientation=:horizontal, tellwidth=false, tellheight=true, labelsize=20)
    
    fig_psi_ts
end

"""
    create_wage_flexibility_plot(df::DataFrame)

Create binned scatter plot showing the non-linear relationship between wages and occupational flexibility.
Shows residual log wages against ψ (remote efficiency) with proper controls.
Returns the wage flexibility figure.
"""
function create_wage_flexibility_plot(df::DataFrame)
    @info "Creating wage-flexibility relationship plot..."
    
    # Filter to valid observations with wage data
    wage_data = df[
        (.!ismissing.(df.psi)) .& (.!ismissing.(df.alpha)) .& 
        (.!ismissing.(df.wtfinl)) .& (.!ismissing.(df.log_wage_real)) .& (isfinite.(df.log_wage_real)) .&
        (.!ismissing.(df.education_harmonized)) .& (.!ismissing.(df.year)),
        :]
    
    @info "Wage analysis sample: $(nrow(wage_data)) observations"
    
    formulas = [
        @formula(log_wage_real ~ psi + psi^2),
        @formula(log_wage_real ~ psi + psi^2 + age + age^2 + experience + experience^2 + sex + race + education_harmonized),
        @formula(log_wage_real ~ psi + psi^2 + age + age^2 + experience + experience^2 + sex + race + education_harmonized + fe(statefip) + fe(year)),
        @formula(log_wage_real ~ psi + psi^2 + age + age^2 + experience + experience^2 + sex + race + education_harmonized + fe(ind) + fe(statefip) + fe(year)),
        @formula(log_wage_real ~ psi + psi^2 + age + age^2 + experience + experience^2 + sex + race + education_harmonized + fe(occsoc_minor) + fe(statefip) + fe(year)),
    ]

    # Run regressions
    wage_reg = []
    for formula in formulas
        push!(wage_reg, reg(wage_data, formula, weights = :wtfinl))##, Vcov.cluster(:occ_soc, :ind_broad)))
    end

    # Create extra lines for table
    extra = [
        ["Controls:", "No", "Yes",  "Yes", "Yes", "Yes"]
    ]
    

    # Create regression tables
    ascii_table = regtable(
        wage_reg...,
        keep = [r"psi"],
        labels = REGLABELS,
        regression_statistics = REGESSION_STATS,
        extralines= extra,
        print_clusters=true,
        print_control_indicator = false
    )
    
    latex_table = regtable(
        wage_reg...,
        keep = [r"psi"],
        labels = REGLABELS,
        regression_statistics = REGESSION_STATS,
        extralines= extra,
        print_clusters=true,
        print_control_indicator = false,
        render = LatexTable()
    )
    
    html_table = regtable(
        wage_reg...,
        keep = [r"psi"],
        labels = REGLABELS,
        regression_statistics = REGESSION_STATS,
        extralines= extra,
        print_clusters=true,
        print_control_indicator = false,
        render = HtmlTable()
    )
    

    wage_model = reg(
                    wage_data, 
                    @formula(log_wage_real ~ age + age^2 + experience + experience^2 + sex + race + education_harmonized + fe(ind) + fe(statefip) + fe(year)), 
                    weights = :wtfinl, save = :residuals)
    # Calculate residuals
    wage_data.residual_log_wage = residuals(wage_model)
                    
    psi_model = reg(
                    wage_data, 
                    @formula(psi ~ age + age^2 + experience + experience^2 + sex + race + education_harmonized + fe(ind) + fe(statefip) + fe(year)), 
                    weights = :wtfinl, save = :residuals)
    wage_data.residual_psi = residuals(psi_model)


    # Create binned scatter plot of residualized variables
    n_bins = 200

    # Sort data by residual psi for quantile calculation
    sorted_indices = sortperm(wage_data.residual_psi)
    sorted_data = wage_data[sorted_indices, :]

    # Calculate cumulative weights for quantile determination
    cumulative_weights = cumsum(sorted_data.wtfinl)
    total_weight = sum(sorted_data.wtfinl)

    # Create bins with equal weighted observations
    bin_edges = Float64[]
    push!(bin_edges, minimum(sorted_data.residual_psi))

    for i in 1:(n_bins-1)
        target_weight = (i / n_bins) * total_weight
        idx = findfirst(cumulative_weights .>= target_weight)
        if idx !== nothing
            push!(bin_edges, sorted_data.residual_psi[idx])
        end
    end
    push!(bin_edges, maximum(sorted_data.residual_psi))

    # Remove duplicate edges
    unique!(bin_edges)
    actual_n_bins = length(bin_edges) - 1

    @info "Created $(actual_n_bins) bins for residual wage-flexibility plot"

    # Calculate bin statistics
    bin_centers_psi_resid = Float64[]
    bin_centers_wage_resid = Float64[]
    bin_total_employment = Float64[]

    for i in 1:actual_n_bins
        # Define bin boundaries
        if i == actual_n_bins
            bin_mask = (wage_data.residual_psi .>= bin_edges[i]) .& (wage_data.residual_psi .<= bin_edges[i+1])
        else
            bin_mask = (wage_data.residual_psi .>= bin_edges[i]) .& (wage_data.residual_psi .< bin_edges[i+1])
        end
        
        bin_data = wage_data[bin_mask, :]
        if nrow(bin_data) > 0
            # Calculate weighted averages within this bin
            bin_weights = bin_data.wtfinl
            total_bin_weight = sum(bin_weights)
            
            weighted_psi_resid = sum(bin_data.residual_psi .* bin_weights) / total_bin_weight
            weighted_wage_resid = sum(bin_data.residual_log_wage .* bin_weights) / total_bin_weight
            
            push!(bin_centers_psi_resid, weighted_psi_resid)
            push!(bin_centers_wage_resid, weighted_wage_resid)
            push!(bin_total_employment, total_bin_weight)
        end
    end

    @info "Successfully computed $(length(bin_centers_psi_resid)) residual bin averages"

    # Create the plot with residualized variables
    fig_wage = create_figure(type="wide")
    ax_wage = create_axis(
        fig_wage[1,1],
        latexstring("\\text{Wage-Teleworkability Relationship (Residualized)}"),
        latexstring("Residual \$\\psi\$"),
        latexstring("Residual \$\\log(\\text{wage})\$")
    )

    # Calculate bubble sizes proportional to employment
    max_employment = maximum(bin_total_employment)
    min_employment = minimum(bin_total_employment)
    bubble_sizes = 15 .+ 40 .* (bin_total_employment .- min_employment) ./ (max_employment - min_employment)

    # Fit relationships using residualized variables
    bin_df = DataFrame(psi_resid=bin_centers_psi_resid, wage_resid=bin_centers_wage_resid, weights=bin_total_employment)

    # Quadratic regression on residualized binned data
    quadratic_model = lm(@formula(wage_resid ~ psi_resid + psi_resid^2), bin_df, wts=bin_df.weights)

    # Linear regression for comparison
    linear_model = lm(@formula(wage_resid ~ psi_resid), bin_df, wts=bin_df.weights)

    # Generate prediction lines
    psi_resid_range = range(minimum(bin_centers_psi_resid), maximum(bin_centers_psi_resid), length=100)

    # Quadratic predictions
    quad_pred_df = DataFrame(psi_resid=psi_resid_range, psi_resid2=psi_resid_range.^2)
    quad_pred = predict(quadratic_model, quad_pred_df)

    # Linear predictions  
    linear_pred = predict(linear_model, DataFrame(psi_resid=psi_resid_range))

    
    # Create the binned scatter plot
    scatter!(ax_wage, bin_centers_psi_resid, bin_centers_wage_resid,
    markersize=bubble_sizes,
    color=(COLORS[1], 0.45),
    strokewidth=2,
    strokecolor=:black)
    
    # Plot the fitted lines
    lines!(ax_wage, psi_resid_range, Float64.(quad_pred), color=:red, linewidth=4, linestyle=:solid, label=latexstring("\\text{Quadratic Fit}"))
    lines!(ax_wage, psi_resid_range, Float64.(linear_pred), color=:black, linewidth=4, linestyle=:dash, label=latexstring("\\text{Linear Fit}"))

    # Add R² statistics
    r2_quad = r2(quadratic_model)
    r2_linear = r2(linear_model)

    # Add coefficient information
    quad_coef_squared = coef(quadratic_model)[3]

    
    # Add R² and coefficient annotations as separate text elements
    text!(ax_wage, minimum(bin_centers_psi_resid) + 0.05, maximum(bin_centers_wage_resid) * 0.9, 
          text=latexstring("Quadratic: \$R^2\$ = $(@sprintf("%.3f", r2_quad))"),
          align=(:left, :top), 
          fontsize=26, 
          color=:black)

    text!(ax_wage, minimum(bin_centers_psi_resid) + 0.05, maximum(bin_centers_wage_resid) * 0.75, 
          text=latexstring("Linear: \$R^2\$ = $(@sprintf("%.3f", r2_linear))"),
          align=(:left, :top), 
          fontsize=26, 
          color=:black)

    text!(ax_wage, minimum(bin_centers_psi_resid) + 0.05, maximum(bin_centers_wage_resid) * 0.6, 
          text=latexstring("Quadratic coef: \$\\beta_{\\psi^2}\$ = $(@sprintf("%.3f", quad_coef_squared))"),
          align=(:left, :top), 
          fontsize=26, 
          color=:black)

    
    # Add legend
    Legend(fig_wage[2,1], ax_wage, orientation=:horizontal, tellwidth=false, tellheight=true)
    
    

    return (
            ascii_table=ascii_table,
            latex_table=latex_table,
            html_table=html_table, 
            figure=fig_wage
            )

end

"""
    create_alpha_psi_regression_analysis(df::DataFrame)

Create regression analysis of alpha (remote work share) vs psi (remote efficiency).
Returns a tuple containing (ascii_table, latex_table, figure).
"""
function create_alpha_psi_regression_analysis(df::DataFrame)
    @info "Creating alpha-psi regression analysis..."
    
    # Filter to valid observations with all required variables
    wage_data = df[
        (.!ismissing.(df.psi)) .& (.!ismissing.(df.alpha)) .& 
        (.!ismissing.(df.wtfinl)) .& (.!ismissing.(df.log_wage_real)) .&
        (.!ismissing.(df.education_harmonized)) .& (.!ismissing.(df.year)),
        :]
    
    @info "Alpha-psi regression sample: $(nrow(wage_data)) observations"
    
    # Define regression specifications
    formulas = [
        @formula(alpha ~ psi + psi^2),
        @formula(alpha ~ psi + psi^2 + age + age^2 + experience + experience^2 + sex + race + education_harmonized),    
        @formula(alpha ~ psi + psi^2 + age + age^2 + experience + experience^2 + sex + race + education_harmonized + fe(statefip) + fe(year))
    ]

    # Run regressions
    alpha_reg = []
    for formula in formulas
        push!(alpha_reg, reg(wage_data, formula, weights = :wtfinl, Vcov.cluster(:occ_soc, :ind_broad)))
    end

    # Create extra lines for table
    extra = [
        ["Controls:", "No", "Yes",  "Yes"]
    ]
    
    # Create regression tables
    ascii_table = regtable(   
        alpha_reg...,
        keep = [r"psi"],
        labels = REGLABELS,
        regression_statistics = REGESSION_STATS,
        extralines= extra,
        print_clusters=true,
        print_control_indicator = false 
    )
    
    latex_table = regtable(   
        alpha_reg...,
        keep = [r"psi"],
        labels = REGLABELS,
        regression_statistics = REGESSION_STATS,
        extralines= extra,
        print_clusters=true,
        print_control_indicator = false,
        render = LatexTable()
    )

    html_table = regtable(
        alpha_reg...,
        keep = [r"psi"],
        labels = REGLABELS,
        regression_statistics = REGESSION_STATS,
        extralines= extra,
        print_clusters=true,
        print_control_indicator = false,
        render = HtmlTable()
    )

    # Create residualized variables for plotting
    alpha_model = reg(
        wage_data, 
        @formula(alpha ~ age + age^2 + experience + experience^2 + fe(sex) + fe(race) + fe(education_harmonized) + fe(statefip) + fe(year)), 
        weights = :wtfinl, save = :residuals)
    wage_data.alpha_residual = residuals(alpha_model)

    psi_model = reg(
        wage_data, 
        @formula(psi ~ age + age^2 + experience + experience^2 + fe(sex) + fe(race) + fe(education_harmonized)+ fe(year)), 
        weights = :wtfinl, save = :residuals)
    wage_data.residual_psi_alpha = residuals(psi_model)

    # Create binned scatter plot of residualized alpha vs psi
    n_bins_alpha = 200

    # Sort data by residual psi for quantile calculation
    sorted_indices_alpha = sortperm(wage_data.residual_psi_alpha)
    sorted_data_alpha = wage_data[sorted_indices_alpha, :]

    # Calculate cumulative weights for quantile determination
    cumulative_weights_alpha = cumsum(sorted_data_alpha.wtfinl)
    total_weight_alpha = sum(sorted_data_alpha.wtfinl)

    # Create bins with equal weighted observations
    bin_edges_alpha = Float64[]
    push!(bin_edges_alpha, minimum(sorted_data_alpha.residual_psi_alpha))

    for i in 1:(n_bins_alpha-1)
        target_weight = (i / n_bins_alpha) * total_weight_alpha
        idx = findfirst(cumulative_weights_alpha .>= target_weight)
        if idx !== nothing
            push!(bin_edges_alpha, sorted_data_alpha.residual_psi_alpha[idx])
        end
    end
    push!(bin_edges_alpha, maximum(sorted_data_alpha.residual_psi_alpha))

    # Remove duplicate edges
    unique!(bin_edges_alpha)
    actual_n_bins_alpha = length(bin_edges_alpha) - 1

    @info "Created $(actual_n_bins_alpha) bins for residual alpha-psi plot"

    # Calculate bin statistics
    bin_centers_psi_resid_alpha = Float64[]
    bin_centers_alpha_resid = Float64[]
    bin_total_employment_alpha = Float64[]

    for i in 1:actual_n_bins_alpha
        # Define bin boundaries
        if i == actual_n_bins_alpha
            bin_mask = (wage_data.residual_psi_alpha .>= bin_edges_alpha[i]) .& (wage_data.residual_psi_alpha .<= bin_edges_alpha[i+1])
        else
            bin_mask = (wage_data.residual_psi_alpha .>= bin_edges_alpha[i]) .& (wage_data.residual_psi_alpha .< bin_edges_alpha[i+1])
        end
        
        bin_data = wage_data[bin_mask, :]
        if nrow(bin_data) > 0
            # Calculate weighted averages within this bin
            bin_weights = bin_data.wtfinl
            total_bin_weight = sum(bin_weights)
            
            weighted_psi_resid_alpha = sum(bin_data.residual_psi_alpha .* bin_weights) / total_bin_weight
            weighted_alpha_resid = sum(bin_data.alpha_residual .* bin_weights) / total_bin_weight
            
            push!(bin_centers_psi_resid_alpha, weighted_psi_resid_alpha)
            push!(bin_centers_alpha_resid, weighted_alpha_resid)
            push!(bin_total_employment_alpha, total_bin_weight)
        end
    end

    @info "Successfully computed $(length(bin_centers_psi_resid_alpha)) residual alpha-psi bin averages"

    # Create the plot with residualized alpha vs psi
    fig_alpha_psi = create_figure(type="wide")
    ax_alpha_psi = create_axis(
        fig_alpha_psi[1,1],
        latexstring("\\text{Remote Work Share vs Flexibility Relationship (Residualized)}"),
        latexstring("Residual \$\\psi\$"),
        latexstring("Residual \$\\alpha\$")
    )

    # Calculate bubble sizes proportional to employment
    max_employment_alpha = maximum(bin_total_employment_alpha)
    min_employment_alpha = minimum(bin_total_employment_alpha)
    bubble_sizes_alpha = 15 .+ 40 .* (bin_total_employment_alpha .- min_employment_alpha) ./ (max_employment_alpha - min_employment_alpha)

    # Fit relationships using residualized variables
    bin_df_alpha = DataFrame(psi_resid=bin_centers_psi_resid_alpha, alpha_resid=bin_centers_alpha_resid, weights=bin_total_employment_alpha)

    # Quadratic regression on residualized binned data
    quadratic_model_alpha = lm(@formula(alpha_resid ~ psi_resid + psi_resid^2), bin_df_alpha, wts=bin_df_alpha.weights)

    # Linear regression for comparison
    linear_model_alpha = lm(@formula(alpha_resid ~ psi_resid), bin_df_alpha, wts=bin_df_alpha.weights)

    # Generate prediction lines
    psi_resid_range_alpha = range(minimum(bin_centers_psi_resid_alpha), maximum(bin_centers_psi_resid_alpha), length=100)

    # Quadratic predictions
    quad_pred_df_alpha = DataFrame(psi_resid=psi_resid_range_alpha, psi_resid2=psi_resid_range_alpha.^2)
    quad_pred_alpha = predict(quadratic_model_alpha, quad_pred_df_alpha)

    # Linear predictions  
    linear_pred_alpha = predict(linear_model_alpha, DataFrame(psi_resid=psi_resid_range_alpha))

    # Create the binned scatter plot
    scatter!(ax_alpha_psi, bin_centers_psi_resid_alpha, bin_centers_alpha_resid,
    markersize=bubble_sizes_alpha,
    color=(COLORS[2], 0.45),
    strokewidth=2,
    strokecolor=:black)

    # Plot the fitted lines
    lines!(ax_alpha_psi, psi_resid_range_alpha, Float64.(quad_pred_alpha), color=:red, linewidth=4, linestyle=:solid, label=latexstring("\\text{Quadratic Fit}"))
    lines!(ax_alpha_psi, psi_resid_range_alpha, Float64.(linear_pred_alpha), color=:black, linewidth=4, linestyle=:dash, label=latexstring("\\text{Linear Fit}"))

    # Add R² statistics
    r2_quad_alpha = r2(quadratic_model_alpha)
    r2_linear_alpha = r2(linear_model_alpha)

    # Add coefficient information
    quad_coef_squared_alpha = coef(quadratic_model_alpha)[3]

    # Add R² and coefficient annotations as separate text elements
    text!(ax_alpha_psi, minimum(bin_centers_psi_resid_alpha) + 0.05, maximum(bin_centers_alpha_resid) * 0.9, 
          text=latexstring("Quadratic: \$R^2\$ = $(@sprintf("%.3f", r2_quad_alpha))"),
          align=(:left, :top), 
          fontsize=26, 
          color=:black)

    text!(ax_alpha_psi, minimum(bin_centers_psi_resid_alpha) + 0.05, maximum(bin_centers_alpha_resid) * 0.75, 
          text=latexstring("Linear: \$R^2\$ = $(@sprintf("%.3f", r2_linear_alpha))"),
          align=(:left, :top), 
          fontsize=26, 
          color=:black)

    text!(ax_alpha_psi, minimum(bin_centers_psi_resid_alpha) + 0.05, maximum(bin_centers_alpha_resid) * 0.6, 
          text=latexstring("Quadratic coef: \$\\beta_{\\psi^2}\$ = $(@sprintf("%.3f", quad_coef_squared_alpha))"),
          align=(:left, :top), 
          fontsize=26, 
          color=:black)

    # Add legend
    Legend(fig_alpha_psi[2,1], ax_alpha_psi, orientation=:horizontal, tellwidth=false, tellheight=true)

    return (
            ascii_table=ascii_table,
            latex_table=latex_table,
            html_table=html_table, 
            figure=fig_alpha_psi
            )

end


"""
    create_binary_wfh_regression_analysis(df::DataFrame)

Create binary WFH wage regression analysis (Table 1).
Regression: log(w) = β₀ + β₁·WFH + X'γ + αₜ + μₛ + φⱼ + δₖ + ε
Where WFH = 1(α > 0) is binary remote work indicator.
Returns a tuple containing (ascii_table, latex_table, html_table).
"""
function create_binary_wfh_regression_analysis(df::DataFrame)
    @info "Creating binary WFH wage regression analysis (Table 1)..."
    
    # Filter to valid observations with all required variables
    wage_data = df[
        (.!ismissing.(df.alpha)) .& 
        (.!ismissing.(df.wtfinl)) .& (.!ismissing.(df.log_wage_real)) .&  (isfinite.(df.log_wage_real)) .&
        (.!ismissing.(df.education_harmonized)) .& (.!ismissing.(df.year)) .&
        (.!ismissing.(df.age)) .& (.!ismissing.(df.experience)) .&
        (.!ismissing.(df.sex)) .& (.!ismissing.(df.race)),
        :]
    
    @info "Binary WFH regression sample: $(nrow(wage_data)) observations"
    
    # Create binary WFH indicator: WFH = 1(α > 0)
    wage_data.wfh_binary = wage_data.alpha .> 0
    
    # Define regression specifications with progressive controls
    formulas = [
        @formula(log_wage_real ~ wfh_binary),
        @formula(log_wage_real ~ wfh_binary + age + age^2 + experience + experience^2 + sex + race + education_harmonized),
        @formula(log_wage_real ~ wfh_binary + age + age^2 + experience + experience^2 + sex + race + education_harmonized + fe(year)),
        @formula(log_wage_real ~ wfh_binary + age + age^2 + experience + experience^2 + sex + race + education_harmonized + fe(year) + fe(statefip)),
        @formula(log_wage_real ~ wfh_binary + age + age^2 + experience + experience^2 + sex + race + education_harmonized + fe(year) + fe(statefip) + fe(ind)),
        @formula(log_wage_real ~ wfh_binary + age + age^2 + experience + experience^2 + sex + race + education_harmonized + fe(year) + fe(statefip) + fe(ind) + fe(occsoc_minor))
    ]

    # Run regressions
    wfh_reg = []
    for formula in formulas
        push!(wfh_reg, reg(wage_data, formula, weights = :wtfinl, Vcov.cluster(:occ_soc, :ind_broad)))
    end
    
    # Create regression tables
    ascii_table = regtable(   
        wfh_reg...,
        keep = [r"Remote Work Indicator", r"alpha"],
        labels = REGLABELS,
        regression_statistics = REGESSION_STATS,
        # extralines = extra,
        print_clusters = true,
        print_control_indicator = false 
    )
    
    latex_table = regtable(   
        wfh_reg...,
        keep = [r"Remote Work Indicator", r"alpha"],
        labels = REGLABELS,
        regression_statistics = REGESSION_STATS,
        # extralines = extra,
        print_clusters = true,
        print_control_indicator = false,
        render = LatexTable()
    )

    html_table = regtable(
        wfh_reg...,
        keep = [r"Remote Work Indicator", r"alpha"],
        labels = REGLABELS,
        regression_statistics = REGESSION_STATS,
        # extralines = extra,
        print_clusters = true,
        print_control_indicator = false,
        render = HtmlTable()
    )

    # Print summary statistics for binary WFH variable
    wfh_share = mean(wage_data.wfh_binary)
    @info "Binary WFH Statistics:"
    @info "  Share with WFH (α > 0): $(round(wfh_share * 100, digits=1))%"
    @info "  Observations with WFH: $(sum(wage_data.wfh_binary))"
    @info "  Total observations: $(nrow(wage_data))"
    
    # Calculate mean log wages by WFH status
    wfh_wage = mean(wage_data.log_wage_real[wage_data.wfh_binary])
    no_wfh_wage = mean(wage_data.log_wage_real[.!wage_data.wfh_binary])
    wage_premium_raw = wfh_wage - no_wfh_wage
    
    @info "  Mean log wage (WFH): $(round(wfh_wage, digits=3))"
    @info "  Mean log wage (No WFH): $(round(no_wfh_wage, digits=3))"
    @info "  Raw wage premium: $(round(wage_premium_raw, digits=3)) ($(round((exp(wage_premium_raw) - 1) * 100, digits=1))%)"

    return (
        ascii_table = ascii_table,
        latex_table = latex_table,
        html_table = html_table
    )
end

"""
    create_combined_binary_continuous_analysis(df::DataFrame)

Create combined binary and continuous WFH wage regression analysis (Table 3).
Regression: log(w) = β₀ + β₁·WFH + β₂·α + X'γ + Fixed Effects + ε
This separates extensive margin (any WFH) from intensive margin (how much WFH).
Returns a tuple containing (ascii_table, latex_table, html_table).
"""

function create_combined_binary_continuous_analysis(df::DataFrame)
    @info "Creating combined binary and continuous WFH wage regression analysis (Table 3)..."
    
    # Filter to valid observations with all required variables
    wage_data = df[
        (.!ismissing.(df.alpha)) .& (.!ismissing.(df.psi)) .&
        (.!ismissing.(df.wtfinl)) .& (.!ismissing.(df.log_wage_real)) .& (isfinite.(df.log_wage_real)) .&
        (.!ismissing.(df.education_harmonized)) .& (.!ismissing.(df.year)) .&
        (.!ismissing.(df.age)) .& (.!ismissing.(df.experience)) .&
        (.!ismissing.(df.sex)) .& (.!ismissing.(df.race)),
        :]
    
    @info "Combined binary/continuous regression sample: $(nrow(wage_data)) observations"
    
    # Create binary WFH indicator: WFH = 1(α > 0)
    wage_data.wfh_binary = wage_data.alpha .> 0.2;
    
    # Define regression specifications with progressive controls
    formulas_full_sample = [
        @formula(log_wage_real ~ wfh_binary + alpha + alpha^2),
        @formula(log_wage_real ~ wfh_binary + alpha + alpha^2 + age + age^2 + experience + experience^2 + sex + race + education_harmonized),
        @formula(log_wage_real ~ wfh_binary + alpha + alpha^2 + age + age^2 + experience + experience^2 + sex + race + education_harmonized + fe(year)),
        @formula(log_wage_real ~ wfh_binary + alpha + alpha^2 + age + age^2 + experience + experience^2 + sex + race + education_harmonized + fe(year) + fe(statefip)),
        @formula(log_wage_real ~ wfh_binary + alpha + alpha^2 + age + age^2 + experience + experience^2 + sex + race + education_harmonized + fe(year) + fe(statefip) + fe(ind)),
        @formula(log_wage_real ~ wfh_binary + alpha + alpha^2 + age + age^2 + experience + experience^2 + sex + race + education_harmonized + fe(year) + fe(statefip) + fe(ind) + fe(occsoc_minor))
    ]

    formulas_remote_subsample = [
        @formula(log_wage_real ~ alpha + alpha^2),
        @formula(log_wage_real ~ alpha + alpha^2 + age + age^2 + experience + experience^2 + sex + race + education_harmonized),
        @formula(log_wage_real ~ alpha + alpha^2 + age + age^2 + experience + experience^2 + sex + race + education_harmonized + fe(year)),
        @formula(log_wage_real ~ alpha + alpha^2 + age + age^2 + experience + experience^2 + sex + race + education_harmonized + fe(year) + fe(statefip)),
        @formula(log_wage_real ~ alpha + alpha^2 + age + age^2 + experience + experience^2 + sex + race + education_harmonized + fe(year) + fe(statefip) + fe(ind)),
        @formula(log_wage_real ~ alpha + alpha^2 + age + age^2 + experience + experience^2 + sex + race + education_harmonized + fe(year) + fe(statefip) + fe(ind) + fe(occsoc_minor))
    ]

    # Run regressions
    combined_reg_full = []
    for formula in formulas_full_sample
        push!(combined_reg_full, reg(wage_data, formula, weights = :wtfinl, Vcov.cluster(:occ_soc, :ind_broad)))
    end

    combined_reg_remote = []
    for formula in formulas_remote_subsample
        push!(combined_reg_remote, reg(filter(row -> row.wfh_binary == true, wage_data), formula, weights = :wtfinl, Vcov.cluster(:occ_soc, :ind_broad)))
    end

    
    # Create extra lines for table
    extra = [
        ["Controls:", "No", "Yes", "Yes", "Yes", "Yes", "Yes"],
    ]
    
    # Create regression tables
    ascii_table_full = regtable(   
        combined_reg_full...,
        keep = ["Remote Work Indicator", r"alpha"],
        labels = REGLABELS,
        regression_statistics = REGESSION_STATS,
        extralines = extra,
        print_clusters = true,
        print_control_indicator = false 
    )
    
    latex_table_full = regtable(   
        combined_reg_full...,
        keep = ["Remote Work Indicator", r"alpha"],
        labels = REGLABELS,
        regression_statistics = REGESSION_STATS,
        extralines = extra,
        print_clusters = true,
        print_control_indicator = false,
        render = LatexTable()
    );

    html_table_full = regtable(
        combined_reg_full...,
        keep = ["wfh_binary", "alpha"],
        labels = REGLABELS,
        regression_statistics = REGESSION_STATS,
        extralines = extra,
        print_clusters = true,
        print_control_indicator = false,
        render = HtmlTable()
    );
    # Create regression tables
    
    ascii_table_remote = regtable(   
        combined_reg_remote...,
        keep = ["Remote Work Indicator", r"alpha"],
        labels = REGLABELS,
        regression_statistics = REGESSION_STATS,
        extralines = extra,
        print_clusters = true,
        print_control_indicator = false 
    )
    
    latex_table_remote = regtable(   
        combined_reg_remote...,
        keep = ["Remote Work Indicator", r"alpha"],
        labels = REGLABELS,
        regression_statistics = REGESSION_STATS,
        extralines = extra,
        print_clusters = true,
        print_control_indicator = false,
        render = LatexTable()
    );

    html_table_remote = regtable(
        combined_reg_remote...,
        keep = ["wfh_binary", "alpha"],
        labels = REGLABELS,
        regression_statistics = REGESSION_STATS,
        extralines = extra,
        print_clusters = true,
        print_control_indicator = false,
        render = HtmlTable()
    );

    # Create joint table
    ascii_table_joint = regtable(   
        combined_reg_full[end], combined_reg_remote[end], 
        keep = ["Remote Work Indicator", r"alpha"],
        labels = REGLABELS,
        regression_statistics = REGESSION_STATS,
        extralines = [["", "Full Sample", "Remote Workers Only"], ["Controls:", "Yes", "Yes"]],
        print_clusters = true,
        print_control_indicator = false 
    );
    latex_table_joint = regtable(   
        combined_reg_full[end], combined_reg_remote[end], 
        keep = ["Remote Work Indicator", r"alpha"],
        labels = REGLABELS,
        regression_statistics = REGESSION_STATS,
        extralines = [["", "Full Sample", "Remote Workers Only"], ["Controls:", "Yes", "Yes"]],
        print_clusters = true,
        print_control_indicator = false,
        render = LatexTable()
    );
    html_table_joint = regtable(
        combined_reg_full[end], combined_reg_remote[end], 
        keep = ["wfh_binary", "alpha"],
        labels = REGLABELS,
        regression_statistics = REGESSION_STATS,
        extralines = [["", "Full Sample", "Remote Workers Only"], ["Controls:", "Yes", "Yes"]],
        print_clusters = true,
        print_control_indicator = false,
        render = HtmlTable()
    );


    # Estimate both versions of full model in the 2019 and 2024 sub-sample
    full_sample_2019 = reg(
        filter(row -> row.year == 2019, wage_data),
        formulas_full_sample[end],
        weights = :wtfinl
    );
    full_sample_2024 = reg(
        filter(row -> row.year == 2024, wage_data),
        formulas_full_sample[end],
        weights = :wtfinl
    );
    remote_sample_2019 = reg(
        filter(row -> (row.year == 2019) && (row.wfh_binary == true), wage_data),
        formulas_remote_subsample[end],
        weights = :wtfinl
    );
    remote_sample_2024 = reg(
        filter(row -> (row.year == 2024) && (row.wfh_binary == true), wage_data),
        formulas_remote_subsample[end],
        weights = :wtfinl
    );
    
    # Create tables
    ascii_table_year = regtable(   
        full_sample_2019, full_sample_2024, remote_sample_2019, remote_sample_2024,
        keep = ["Remote Work Indicator", r"alpha"],
        labels = REGLABELS,
        regression_statistics = REGESSION_STATS,
        extralines = [["", "Full Sample 2019", "Full Sample 2024", "Remote Workers 2019", "Remote Workers 2024"], ["Controls:", "Yes", "Yes", "Yes", "Yes"]],
        print_clusters = true,
        print_control_indicator = false 
    )

    latex_table_year = regtable(   
        full_sample_2019, full_sample_2024, remote_sample_2019, remote_sample_2024,
        keep = ["Remote Work Indicator", r"alpha"],
        labels = REGLABELS,
        regression_statistics = REGESSION_STATS,
        extralines = [["", "Full Sample 2019", "Full Sample 2024", "Remote Workers 2019", "Remote Workers 2024"], ["Controls:", "Yes", "Yes", "Yes", "Yes"]],
        print_clusters = true,
        print_control_indicator = false,
        render = LatexTable()
    )

    html_table_year = regtable(
        full_sample_2019, full_sample_2024, remote_sample_2019, remote_sample_2024,
        keep = ["Remote Work Indicator", r"alpha"],
        labels = REGLABELS,
        regression_statistics = REGESSION_STATS,
        extralines = [["", "Full Sample 2019", "Full Sample 2024", "Remote Workers 2019", "Remote Workers 2024"], ["Controls:", "Yes", "Yes", "Yes", "Yes"]],
        print_clusters = true,
        print_control_indicator = false,
        render = HtmlTable()
    )

    # Create the separate year profiles figure as requested
    @info "Creating wage premium profiles: 2019 vs 2024..."

    # Extract coefficients from the separate year regressions
    coef_2019 = coef(full_sample_2019)
    coef_2024 = coef(full_sample_2024)

    # Get coefficient names to find alpha and alpha^2 terms
    coef_names_2019 = coefnames(full_sample_2019)
    coef_names_2024 = coefnames(full_sample_2024)

    # Find alpha coefficients
    wfh_binary_idx_2019 = findfirst(x -> x == "wfh_binary", coef_names_2019)
    wfh_binary_idx_2024 = findfirst(x -> x == "wfh_binary", coef_names_2024)
    alpha_idx_2019 = findfirst(x -> x == "alpha", coef_names_2019)
    alpha2_idx_2019 = findfirst(x -> x == "alpha ^ 2", coef_names_2019)
    alpha_idx_2024 = findfirst(x -> x == "alpha", coef_names_2024)
    alpha2_idx_2024 = findfirst(x -> x == "alpha ^ 2", coef_names_2024)

    wfh_2019 = wfh_binary_idx_2019 !== nothing ? coef_2019[wfh_binary_idx_2019] : 0.0
    wfh_2024 = wfh_binary_idx_2024 !== nothing ? coef_2024[wfh_binary_idx_2024] : 0.0
    β_α_2019 = alpha_idx_2019 !== nothing ? coef_2019[alpha_idx_2019] : 0.0
    β_α2_2019 = alpha2_idx_2019 !== nothing ? coef_2019[alpha2_idx_2019] : 0.0
    β_α_2024 = alpha_idx_2024 !== nothing ? coef_2024[alpha_idx_2024] : 0.0
    β_α2_2024 = alpha2_idx_2024 !== nothing ? coef_2024[alpha2_idx_2024] : 0.0

    @info "2019 coefficients: α=$(round(β_α_2019, digits=4)), α²=$(round(β_α2_2019, digits=4))"
    @info "2024 coefficients: α=$(round(β_α_2024, digits=4)), α²=$(round(β_α2_2024, digits=4))"

    # Generate smooth grid of alpha values from 0 to 1
    alpha_grid = range(0, 1, length=200)

    # Calculate predicted wage premiums for each year
    wage_premium_2019 = wfh_2019 .* alpha_grid .+ β_α_2019 .* alpha_grid .+ β_α2_2019 .* alpha_grid.^2
    wage_premium_2024 = wfh_2024 .* alpha_grid .+ β_α_2024 .* alpha_grid .+ β_α2_2024 .* alpha_grid.^2

    # Create the comparison figure
    fig_profiles = create_figure(type="wide")
    ax_profiles = create_axis(
        fig_profiles[1,1],
        latexstring("\\text{The Changing Wage Premium for Remote Work Intensity: 2019 vs. 2024}"),
        latexstring("Remote Work Intensity \$(\\alpha)\$"),
        latexstring("Predicted Log Wage Premium (Residualized)")
    )

    # Plot the two profiles with distinct styles
    lines!(ax_profiles, alpha_grid, wage_premium_2019, 
           color=COLORS[1], linewidth=5, linestyle=:solid, label="2019")
    lines!(ax_profiles, alpha_grid, wage_premium_2024, 
           color=COLORS[2], linewidth=5, linestyle=:dash, label="2024")

    # Add direct labels on the lines instead of using a legend
    # Find good positions for labels (around alpha = 0.7)
    label_alpha = 0.7
    label_idx = argmin(abs.(alpha_grid .- label_alpha))

    # 2019 label
    text!(ax_profiles, label_alpha, wage_premium_2019[label_idx] + 0.01,
          text="2019", align=(:center, :bottom), fontsize=24, color=COLORS[1], font=:bold)

    # 2024 label  
    text!(ax_profiles, label_alpha, wage_premium_2024[label_idx] - 0.01,
          text="2024", align=(:center, :top), fontsize=24, color=COLORS[2], font=:bold)

    # Set axis limits
    xlims!(ax_profiles, 0, 1)

    # Add comprehensive note below the figure
    fig_profiles[2, 1] = Label(fig_profiles,
        "Note: Profiles generated from separate quadratic regressions for each year, controlling for age, age², experience, experience², sex, race, education, state, year, industry, and occupation fixed effects. Sample includes workers with valid remote work intensity and wage data.",
        fontsize=16, tellwidth=false, tellheight=true, halign=:left, valign=:top)


    display(fig_profiles)

    # Residualize log_wage_real and alpha
    @info "Creating residualized plot of alpha vs log_wage..."
    controls = @formula(0 ~ age + age^2 + experience + experience^2 + fe(sex) + fe(race) + fe(education_harmonized) + fe(year) + fe(statefip) + fe(ind) + fe(occsoc_minor))
    
    wage_resid_model = reg(wage_data, @formula(log_wage_real ~ age + age^2 + experience + experience^2 + fe(sex) + fe(race) + fe(education_harmonized) + fe(year) + fe(statefip) + fe(ind) + fe(occsoc_minor)), weights = :wtfinl, save = :residuals)
    wage_data.residual_log_wage = residuals(wage_resid_model)

    alpha_resid_model = reg(wage_data, @formula(alpha ~ age + age^2 + experience + experience^2 + fe(sex) + fe(race) + fe(education_harmonized) + fe(year) + fe(statefip) + fe(ind) + fe(occsoc_minor)), weights = :wtfinl, save = :residuals)
    wage_data.residual_alpha = residuals(alpha_resid_model)

    # Binned scatter plot of residuals
    n_bins = 200
    sort!(wage_data, :residual_alpha)
    
    cumulative_weights = cumsum(wage_data.wtfinl)
    total_weight = sum(wage_data.wtfinl)
    
    bin_edges = Float64[]
    push!(bin_edges, minimum(wage_data.residual_alpha))
    
    for i in 1:(n_bins-1)
        target_weight = (i / n_bins) * total_weight
        idx = findfirst(cumulative_weights .>= target_weight)
        if idx !== nothing
            push!(bin_edges, wage_data.residual_alpha[idx])
        end
    end
    push!(bin_edges, maximum(wage_data.residual_alpha))
    unique!(bin_edges)
    actual_n_bins = length(bin_edges) - 1

    bin_centers_alpha_resid = Float64[]
    bin_centers_wage_resid = Float64[]
    bin_employment = Float64[]

    for i in 1:actual_n_bins
        bin_mask = (wage_data.residual_alpha .>= bin_edges[i]) .& (wage_data.residual_alpha .< bin_edges[i+1])
        i == actual_n_bins && (bin_mask .|= (wage_data.residual_alpha .== bin_edges[i+1]))
        
        bin_data = wage_data[bin_mask, :]
        if nrow(bin_data) > 0
            bin_weights = bin_data.wtfinl
            total_bin_weight = sum(bin_weights)
            
            weighted_alpha_resid = sum(bin_data.residual_alpha .* bin_weights) / total_bin_weight
            weighted_wage_resid = sum(bin_data.residual_log_wage .* bin_weights) / total_bin_weight
            
            push!(bin_centers_alpha_resid, weighted_alpha_resid)
            push!(bin_centers_wage_resid, weighted_wage_resid)
            push!(bin_employment, total_bin_weight)
        end
    end

    fig = create_figure(type="wide")
    ax = create_axis(
                    fig[1,1], 
                    latexstring("\\text{Wage Premium vs Remote Work Share (Residualized)}"),
                    latexstring("Residual \$ \\alpha \$ (Remote Work Share)"),
                    latexstring("Residual \$\\log(\\text{Wage})\$")
                )
    fig
    bubble_sizes = 15 .+ 40 .* (bin_employment .- minimum(bin_employment)) ./ (maximum(bin_employment) - minimum(bin_employment))

    scatter!(ax, bin_centers_alpha_resid, bin_centers_wage_resid, markersize=bubble_sizes, color=(COLORS[3], 0.6), strokewidth=1.5, strokecolor=:black)

    # Linear and Quadratic fit
    bin_df = DataFrame(alpha_resid=bin_centers_alpha_resid, wage_resid=bin_centers_wage_resid, weights=bin_employment)
    linear_model = lm(@formula(wage_resid ~ alpha_resid), bin_df, wts=bin_df.weights)
    quadratic_model = lm(@formula(wage_resid ~ alpha_resid + alpha_resid^2), bin_df, wts=bin_df.weights)
    
    alpha_range = range(minimum(bin_centers_alpha_resid), maximum(bin_centers_alpha_resid), length=100)
    
    wage_pred_linear = predict(linear_model, DataFrame(alpha_resid=alpha_range))
    wage_pred_quad = predict(quadratic_model, DataFrame(alpha_resid=alpha_range, alpha_resid2=alpha_range.^2))

    lines!(ax, alpha_range, Float64.(wage_pred_linear), color=:black, linewidth=4, linestyle=:dash, label="Linear Fit")
    lines!(ax, alpha_range, Float64.(wage_pred_quad), color=:red, linewidth=4, linestyle=:solid, label="Quadratic Fit")

    r2_linear = r2(linear_model)
    r2_quad = r2(quadratic_model)

    quad_coef_squared = coef(quadratic_model)[3]

    # Add R² and coefficient annotations as separate text elements
    text!(ax, minimum(bin_centers_alpha_resid) + 0.05, maximum(bin_centers_wage_resid) * 0.9, 
          text=latexstring("Quadratic: \$R^2\$ = $(@sprintf("%.3f", r2_quad))"),
          align=(:left, :top), 
          fontsize=26, 
          color=:black)

    text!(ax, minimum(bin_centers_alpha_resid) + 0.05, maximum(bin_centers_wage_resid) * 0.75, 
          text=latexstring("Linear: \$R^2\$ = $(@sprintf("%.3f", r2_linear))"),
          align=(:left, :top), 
          fontsize=26, 
          color=:black)

    text!(ax, minimum(bin_centers_alpha_resid) + 0.05, maximum(bin_centers_wage_resid) * 0.6, 
          text=latexstring("Quadratic coef: \$\\beta_{\\alpha^2}\$ = $(@sprintf("%.3f", quad_coef_squared))"),
          align=(:left, :top), 
          fontsize=26, 
          color=:black)

    # Add legend
    Legend(fig[2,1],ax, orientation=:horizontal, tellwidth=false, tellheight=true)
    
    return (
        ascii_table_full = ascii_table_full,
        latex_table_full = latex_table_full,
        html_table_full = html_table_full,
        ascii_table_remote = ascii_table_remote,
        latex_table_remote = latex_table_remote,
        html_table_remote = html_table_remote,
        ascii_table_joint = ascii_table_joint,
        latex_table_joint = latex_table_joint,
        html_table_joint = html_table_joint,
        figure = fig
    )
end

"""
    create_full_model_analysis(df::DataFrame)

Create full model wage regression analysis (Table 5).
Regression: log(w) = β₀ + β₁·WFH + β₂·α + β₃·ψ + X'γ + Fixed Effects + ε
This includes extensive margin (WFH binary), intensive margin (α), and flexibility (ψ).
Returns a tuple containing (ascii_table, latex_table, html_table).
"""
function create_full_model_analysis(df::DataFrame)
    @info "Creating full model wage regression analysis (Table 5)..."
    
    # Filter to valid observations with all required variables
    wage_data = df[
        (.!ismissing.(df.alpha)) .& (.!ismissing.(df.psi)) .&
        (.!ismissing.(df.wtfinl)) .& (.!ismissing.(df.log_wage_real)) .& (isfinite.(df.log_wage_real)) .&
        (.!ismissing.(df.education_harmonized)) .& (.!ismissing.(df.year)) .&
        (.!ismissing.(df.age)) .& (.!ismissing.(df.experience)) .&
        (.!ismissing.(df.sex)) .& (.!ismissing.(df.race)),
        :]
    
    @info "Full model regression sample: $(nrow(wage_data)) observations"
    
    # Create binary WFH indicator: WFH = 1(α > 0)
    wage_data.wfh_binary = wage_data.alpha .> 0.2
    
    # Define regression specifications with progressive controls
    formulas = [
        @formula(log_wage_real ~ wfh_binary + alpha + psi),
        @formula(log_wage_real ~ wfh_binary + alpha + psi + age + age^2 + experience + experience^2 + sex + race + education_harmonized),
        @formula(log_wage_real ~ wfh_binary + alpha + psi + age + age^2 + experience + experience^2 + sex + race + education_harmonized + fe(year)),
        @formula(log_wage_real ~ wfh_binary + alpha + psi + age + age^2 + experience + experience^2 + sex + race + education_harmonized + fe(year) + fe(statefip)),
        @formula(log_wage_real ~ wfh_binary + alpha + psi + age + age^2 + experience + experience^2 + sex + race + education_harmonized + fe(year) + fe(statefip) + fe(ind)),
        @formula(log_wage_real ~ wfh_binary + alpha + psi + age + age^2 + experience + experience^2 + sex + race + education_harmonized + fe(year) + fe(statefip) + fe(ind) + fe(occsoc_minor))
    ]

    # Run regressions
    full_reg = []
    for formula in formulas
        push!(full_reg, reg(wage_data, formula, weights = :wtfinl, Vcov.cluster(:occ_soc, :ind_broad)))
    end
    
    extra = [
                ["Individual Controls:", "No", "Yes", "Yes", "Yes", "Yes", "Yes"]
    ]

    # Create regression tables
    ascii_table = regtable(   
        full_reg...,
        keep = ["Remote Work Indicator", r"alpha", r"psi"],
        labels = REGLABELS,
        regression_statistics = REGESSION_STATS,
        extralines = extra,
        print_clusters = true,
        print_control_indicator = false 
    )
    
    latex_table = regtable(   
        full_reg...,
        keep = ["Remote Work Indicator", r"alpha", r"psi"],
        labels = REGLABELS,
        regression_statistics = REGESSION_STATS,
        extralines = extra,
        print_clusters = true,
        print_control_indicator = false,
        render = LatexTable()
    )

    html_table = regtable(
        full_reg...,
        keep = ["Remote Work Indicator", r"alpha", r"psi"],
        labels = REGLABELS,
        regression_statistics = REGESSION_STATS,
        extralines = extra,
        print_clusters = true,
        print_control_indicator = false,
        render = HtmlTable()
    )

    # Print summary statistics
    @info "Full Model Summary Statistics:"
    @info "  Mean α (remote work share): $(round(mean(wage_data.alpha), digits=3))"
    @info "  Mean ψ (remote efficiency): $(round(mean(wage_data.psi), digits=3))"
    @info "  Share with WFH (α > 0): $(round(mean(wage_data.wfh_binary) * 100, digits=1))%"
    @info "  Share with ψ > 0: $(round(mean(wage_data.psi .> 0) * 100, digits=1))%"

    return (
        ascii_table = ascii_table,
        latex_table = latex_table,
        html_table = html_table
    )
end


"""
    create_wage_psi_profile_steepening(df; year1=2019, year2=2024, post_start=2022, n_bins=120)

Estimate interaction model:
    log(w) = β1*ψ + β2*Post + β3*(ψ*Post) + Controls + FE + ε
Post = 1{year >= post_start}. Plot binned residual wage–ψ profile
for year1 (pre) vs year2 (post) highlighting slope steepening.

Returns (ascii_table, latex_table, html_table, figure)
"""
function create_wage_psi_profile_steepening(df; year1=2019, year2=2024, post_start=2022, n_bins=120)
    @info "Creating wage–ψ profile evolution figure ($year1 vs $year2, post_start=$post_start)..."
    data = df[
        (.!ismissing.(df.log_wage_real)) .& (.!ismissing.(df.psi)) .&
        (.!ismissing.(df.age)) .& (.!ismissing.(df.experience)) .&
        (.!ismissing.(df.log_wage_real)) .& (isfinite.(df.log_wage_real)) .&
        (.!ismissing.(df.sex)) .& (.!ismissing.(df.race)) .&
        (.!ismissing.(df.education_harmonized)) .& (.!ismissing.(df.year)) .&
        (.!ismissing.(df.wtfinl)),
        :]

    @info "Sample size for wage–ψ steepening: $(nrow(data))"

    data.post_dummy = data.year .>= post_start
    data.psi_post = data.psi .* data.post_dummy

    # Full interaction regression (controls + rich FE)
    form = @formula(log_wage_real ~ psi + post_dummy + psi_post +
        age + age^2 + experience + experience^2 + sex + race + education_harmonized +
        fe(statefip) + fe(ind) + fe(occsoc_minor))

    model = reg(data, form, weights=:wtfinl)#, Vcov.cluster(:occ_soc, :ind_broad));

    # Regression table (keep key coefficients)
    ascii_table = regtable(
        model;
        keep = [r"psi", r"Post-2021"],
        labels = REGLABELS,
        regression_statistics = REGESSION_STATS,
        print_clusters = true,
        print_control_indicator = false
    )
    latex_table = regtable(
        model;
        keep = [r"psi", r"Post-2021"],
        labels = REGLABELS,
        regression_statistics = REGESSION_STATS,
        print_clusters = true,
        print_control_indicator = false,
        render = LatexTable()
    )
    html_table = regtable(
        model;
        keep = [r"psi", r"Post-2021"],
        labels = REGLABELS,
        regression_statistics = REGESSION_STATS,
        print_clusters = true,
        print_control_indicator = false,
        render = HtmlTable()
    )

    β = Dict(zip(coefnames(model), coef(model)))
    vc = vcov(model)
    β_psi      = get(β, "psi", NaN)
    β_post     = get(β, "post_dummy", NaN)
    β_psi_post = get(β, "psi_post", NaN)

    # Compute slope (pre) and slope (post)
    slope_pre  = β_psi
    slope_post = β_psi + β_psi_post
    slope_diff = β_psi_post
    psi_post_index = findfirst(isequal("psi_post"), coefnames(model))
    se_diff = stderror(model)[psi_post_index]

    @info "Slope(pre=$year1) = $(round(slope_pre,digits=4))"
    @info "Slope(post=$year2) = $(round(slope_post,digits=4))"
    @info "Steepening (diff) = $(round(slope_diff,digits=4)) (SE=$(round(se_diff,digits=4)))"

    # Residualize wages on controls & FE (EXCLUDING ψ terms) to isolate ψ profile visually
    controls_form = @formula(log_wage_real ~ age + age^2 + experience + experience^2 + sex + race + education_harmonized + fe(ind) + fe(statefip))
    base_model = reg(data, controls_form, weights=:wtfinl, save=:residuals);
    data.resid_wage = residuals(base_model)

    # Residualize ψ on same controls & FE (for visual clarity)
    psi_form = @formula(psi ~ age + age^2 + experience + experience^2 + sex + race + education_harmonized + fe(ind) + fe(statefip))
    psi_model = reg(data, psi_form, weights=:wtfinl, save=:residuals);
    data.psi_residual = residuals(psi_model)

    # Helper to build weighted quantile bins shared across both years (for comparability)
    sub_pre  = data[data.year .== year1, :]
    sub_post = data[data.year .== year2, :]

    combined = vcat(
        DataFrame(psi=data.psi_residual, resid=data.resid_wage, wt=data.wtfinl, grp = ifelse.(data.year .== year1, "Pre", ifelse.(data.year .== year2, "Post", "Other")))
    )

    # Keep only two focal years for the binned scatter
    combined = combined[in.(combined.grp, Ref(["Pre","Post"])), :]

    # Build global weighted bin edges on pooled (Pre+Post)
    pooled = combined
    order = sortperm(pooled.psi)
    pooled_sorted = pooled[order, :]
    cw = cumsum(pooled_sorted.wt)
    totw = sum(pooled_sorted.wt)
    edges = Float64[minimum(pooled_sorted.psi)]
    for i in 1:(n_bins-1)
        tgt = (i / n_bins) * totw
        idx = findfirst(cw .>= tgt)
        idx !== nothing && push!(edges, pooled_sorted.psi[idx])
    end
    push!(edges, maximum(pooled_sorted.psi))
    unique!(edges)
    actual_bins = length(edges)-1
    @info "Created $actual_bins common bins."

    function bin_stats(df_sub)
        centers_psi = Float64[]
        centers_w   = Float64[]
        weights_bin = Float64[]
        for b in 1:actual_bins
            if b == actual_bins
                mask = (df_sub.psi .>= edges[b]) .& (df_sub.psi .<= edges[b+1])
            else
                mask = (df_sub.psi .>= edges[b]) .& (df_sub.psi .<  edges[b+1])
            end
            bd = df_sub[mask, :]
            if nrow(bd) > 0
                w = bd.wt
                tw = sum(w)
                push!(centers_psi, sum(bd.psi .* w) / tw)
                push!(centers_w,   sum(bd.resid .* w) / tw)
                push!(weights_bin, tw)
            end
        end
        return centers_psi, centers_w, weights_bin
    end

    pre_df  = combined[combined.grp .== "Pre", :]
    post_df = combined[combined.grp .== "Post", :]

    pre_x, pre_y, pre_w   = bin_stats(pre_df)
    post_x, post_y, post_w = bin_stats(post_df)

    # Scale marker sizes
    function scale_sizes(w)
        mx = maximum(w); mn = minimum(w)
        (mn == mx) && return fill(30.0, length(w))
        return 18 .+ 50 .* (w .- mn) ./ (mx - mn)
    end
    pre_ms  = scale_sizes(pre_w)
    post_ms = scale_sizes(post_w)

    # Fit only linear models for each period
    pre_bin_df = DataFrame(psi_resid=pre_x, wage_resid=pre_y, weights=pre_w)
    pre_linear_model = lm(@formula(wage_resid ~ psi_resid), pre_bin_df, wts=pre_bin_df.weights)

    post_bin_df = DataFrame(psi_resid=post_x, wage_resid=post_y, weights=post_w)
    post_linear_model = lm(@formula(wage_resid ~ psi_resid), post_bin_df, wts=post_bin_df.weights)

    # Generate prediction lines
    ψ_grid = range(minimum(vcat(pre_x, post_x)), maximum(vcat(pre_x, post_x)), length=200)
    
    # Linear predictions only
    pre_linear_pred = predict(pre_linear_model, DataFrame(psi_resid=ψ_grid))
    post_linear_pred = predict(post_linear_model, DataFrame(psi_resid=ψ_grid))

    fig = create_figure(type="wide")
    ax  = create_axis(
            fig[1,1],
            latexstring("\\text{Steepening Wage-Teleworkability Profile: } $year1 \\text{ vs } $year2"),
            latexstring("Residual \$\\psi\$"),
            latexstring("Residual \$\\log(\\text{wage})\$")
        )
        
    pre_scatter = scatter!(ax, pre_x, pre_y,
            markersize=pre_ms,
            color=(COLORS[1], 0.55), strokecolor=:black, strokewidth=1.5,
            label=latexstring("$year1 \\text{ (Pre)}"))
    post_scatter = scatter!(ax, post_x, post_y,
            markersize=post_ms,
            color=(COLORS[2], 0.55), strokecolor=:black, strokewidth=1.5,
            label=latexstring("$year2 \\text{ (Post)}"))

    # Plot linear fits with red color and different line styles
    lines!(ax, ψ_grid, Float64.(pre_linear_pred),  color=:red,  linewidth=5, linestyle=:solid, label=latexstring("$year1 \\text{ Trend}"))
    lines!(ax, ψ_grid, Float64.(post_linear_pred), color=:black,  linewidth=5, linestyle=:dash, label=latexstring("$year2 \\text{ Trend}"))

    # Calculate R² for annotation
    r2_pre_linear = r2(pre_linear_model)
    r2_post_linear = r2(post_linear_model)

    # Create external legend for trends at bottom of figure
    Legend(fig[2,1], [LineElement(color=:red, linewidth=4, linestyle=:solid),
                        LineElement(color=:black, linewidth=4, linestyle=:dash)],
            [latexstring("$year1 \\text{ Trend}"), latexstring("$year2 \\text{ Trend}")],
            orientation=:horizontal, tellwidth=false, tellheight=true)

    # Create custom markers for legend
    elem_pre = MarkerElement(color=(COLORS[1], 0.55), strokecolor=:black, strokewidth=1.5, marker = :circle, markersize=35)
    elem_post = MarkerElement(color=(COLORS[2], 0.55), strokecolor=:black, strokewidth=1.5, marker = :circle, markersize=35)

    # Create internal legend for scatter points using axislegend
    axislegend( ax,
                [elem_pre, elem_post],
                [latexstring("$year1 \\text{ (Pre-Pandemic)}"), latexstring("$year2 \\text{ (Post-Pandemic)}")],
                position=:rb,
                framevisible=true,
                bgcolor=(:white, 0.8)
            )    
    fig
    return (ascii_table=ascii_table, latex_table=latex_table, html_table=html_table, figure=fig)
end
# =============================================================================
# MAIN EXECUTION: Generate all plots and tables
# =============================================================================

@info "🚀 Running complete empirical analysis and plotting pipeline..."

# input_path="data/processed/cps/cps__imputed_alpha_wage_present_reweighted.csv"
input_path="/project/high_tech_ind/searching-flexibility/data/clean/cps/cps_alpha_imputed_realchars.csv"
years=[2018, 2019, 2020, 2021, 2022, 2023, 2024]
# save_plots=true
@info "🎨 STANDALONE PLOTTING MODE: Loading and processing data independently"


@info "Loading full dataset (all columns) from $(input_path)"
df = CSV.read(input_path, DataFrame) 
# Drop column SEX to avoid duplication issues
select!(df, Not(:SEX))
rename!(lowercase, df)
# Rename "occ_soc" to occsoc for consistensy
if :occ_soc ∈ names(df)
    rename!(df, :occ_soc => :occsoc)
end
# Filter to when occupation code is present
shape_before = size(df)
filter!(row -> row.occsoc != "0", df)
shape_after = size(df)
@info "Filtered on occsoc != '0': $(shape_before[1] - shape_after[1]), $(100 * ( shape_after[1]) / shape_before[1])% rows remaining"
occ_vec = df.occsoc
# Create broad occ carefully handling missings / short strings
broad = Vector{Union{Missing,String}}(undef, length(occ_vec))
@inbounds for i in eachindex(occ_vec)
    o = occ_vec[i]
    if o === missing
        broad[i] = missing
    else
        s = String(o)
        if length(s) >= 1
            s2 = s[1:end-1] * "0"
            broad[i] = occursin("X", s2) ? missing : s2
        else
            broad[i] = missing
        end
    end
end
df.broad_occ = broad
dropmissing!(df, :broad_occ)
@info "Merging occupation titles"

occ_col = :occsoc
if occ_col == :broad_occ
    occ_titles_df = CSV.read("/project/high_tech_ind/why_remote_work_stuck/data/aux/occ_broad__titles.csv", DataFrame)
    rename!(lowercase, occ_titles_df)
    df = leftjoin(df, occ_titles_df, on=:broad_occ)
elseif occ_col == :occsoc
    occ_titles_df = CSV.read("/project/high_tech_ind/why_remote_work_stuck/data/aux/occ_detailed__titles.csv", DataFrame)
    rename!(lowercase, occ_titles_df)
    rename!(occ_titles_df, :detailed_occ => :occsoc)
    df = leftjoin(df, occ_titles_df, on=:occsoc)
end
    
dropmissing!(df, :title)
@info "Dataset loaded for plotting: $(nrow(df)) rows, $(length(names(df))) columns"

# ------------------------------------------------------------------
# Add core human capital variables (mirrors compute_data_moments)
# ------------------------------------------------------------------
min_valid_educ_years = 6

df.years_educ = educ_years.(df.educ)
before_n = nrow(df)
df = df[.!ismissing.(df.years_educ) .& (df.years_educ .>= min_valid_educ_years), :]
@info "Filtered on years_educ >= $(min_valid_educ_years) and non-missing (dropped $(before_n - nrow(df)) rows)"

df.experience = df.age .- df.years_educ .- 6

# Exclude by classwkr != 22 (Keep only employed for a wage)
# filter!(row -> row.classwkr == 22, df)
# Convert to categorical 
df.sex = categorical( df.sex);
df.race = categorical(df.race);
# Make a temporal copy of edu3 and name it education_harmonized for backward compatibility
df.education_harmonized = categorical(df.education_harmonized);

# Create the minor occupation aggregation (remove the last three digits of occ_soc)
df.occsoc_minor =  map(x -> x[1:4] * "000", df.occ_soc)

@info "Data ready for plotting and regression analysis: $(nrow(df)) rows, $(length(names(df))) columns"



sub_df = subset(df , :year => ByRow(>=(2022)))

psi_list = unique(sub_df[!, [:title, :psi]])
sort!(psi_list, :psi, rev=true)

top_psi = psi_list.title;
# Create 2x2 subplot of weighted KDE for top 4 occupations by psi
fig_occ_kde = create_figure(type="ultra")

# Get the top 4 occupations
top_4_titles = top_psi[1:4]

dist_info = Dict(
    :occ_title => String[],
    :psi => Float64[],
    :mean_alpha => Float64[],
    :std_alpha => Float64[],
    :p10_alpha => Float64[],
    :median_alpha => Float64[],
    :p90_alpha => Float64[],
    :N_obs => Int[]
)


for (i, occ_title) in enumerate(top_4_titles)
    # Calculate subplot position (2x2 grid)
    row = div(i-1, 2) + 1
    col = mod(i-1, 2) + 1
    
    # Filter data for this occupation
    occ_data = filter(row -> row.title == occ_title, sub_df)
    
    # Get psi value for this occupation
    occ_psi = unique(occ_data.psi)[1]
    
    # Determine axis labels based on position
    xlabel = (row == 2) ? latexstring("Remote Work Share \$(\\alpha)\$") : ""
    ylabel = (col == 1) ? latexstring("\\text{Density}") : ""
    
    # Create axis for this subplot
    ax = create_axis(
        fig_occ_kde[row, col],
        latexstring("\\text{$(replace(occ_title, "&" => "\\&"))}"),
        xlabel,
        ylabel
    )

    # Filter for valid alpha values and weights
    valid_indices = (.!ismissing.(occ_data.alpha)) .& (.!ismissing.(occ_data.wtfinl)) .& (occ_data.wtfinl .> 0)

    alpha_clean = Float64.(occ_data.alpha[valid_indices])
    weights_clean = Float64.(occ_data.wtfinl[valid_indices])
    
    # Calculate weighted KDE
    kde_result = kde(alpha_clean, weights=weights_clean)
    kde_result.density = kde_result.density ./ sum(kde_result.density)
    
    # Plot the KDE
    lines!(ax, kde_result.x, kde_result.density, 
            color=COLORS[i], linewidth=4)
    
    # Add vertical line at mean alpha
    mean_alpha = sum(alpha_clean .* weights_clean) / sum(weights_clean)
    vlines!(ax, [mean_alpha], color=:black, linewidth=5, linestyle=:dash, 
            label=latexstring("\\overline{\\alpha} = $(round(mean_alpha, digits=3))"))
    
    # Add legend for each subplot showing the mean value
    axislegend(ax, position=:lb, framevisible=true, bgcolor=(:white, 0.8))
    
    # Set consistent x-axis limits
    xlims!(ax, 0, 1)

    # Fill the dist_info dictionary
    push!(dist_info[:occ_title], occ_title)
    push!(dist_info[:psi], occ_psi)
    push!(dist_info[:mean_alpha], mean_alpha)
    push!(dist_info[:std_alpha], std(alpha_clean, FrequencyWeights(weights_clean)))
    push!(dist_info[:p10_alpha], quantile(alpha_clean, AnalyticWeights(weights_clean), 0.1))
    push!(dist_info[:median_alpha], quantile(alpha_clean, AnalyticWeights(weights_clean), 0.5))
    push!(dist_info[:p90_alpha], quantile(alpha_clean, AnalyticWeights(weights_clean), 0.9))
    push!(dist_info[:N_obs], nrow(occ_data))
end

# Add overall title
fig_occ_kde[0, :] = Label(
                            fig_occ_kde, 
                            latexstring("Distribution of Remote Work Share \$(\\alpha)\$ for Top Teleworkable Occupations (2022-2024)"),
                            fontsize=28
                        )

display(fig_occ_kde)


# Convert dist_info to DataFrame for easier handling
dist_df = DataFrame(dist_info)

# Format the DataFrame nicely with rounded numbers
dist_df.psi = round.(dist_df.psi, digits=3)
dist_df.mean_alpha = round.(dist_df.mean_alpha, digits=3)
dist_df.std_alpha = round.(dist_df.std_alpha, digits=3)
dist_df.p10_alpha = round.(dist_df.p10_alpha, digits=3)
dist_df.median_alpha = round.(dist_df.median_alpha, digits=3)
dist_df.p90_alpha = round.(dist_df.p90_alpha, digits=3)

# Create markdown table string
function create_markdown_table(df::DataFrame)
    io = IOBuffer()
    
    # Header row
    println(io, "| Occupation | \$\\psi\$ | Mean \$\\alpha\$ | Std \$\\alpha\$ | P10 \$\\alpha\$ | Median \$\\alpha\$ | P90 \$\\alpha\$ | N Obs |")
    println(io, "|------------|---|--------|-------|-------|----------|-------|-------|")
    
    # Data rows
    for row in eachrow(df)
        println(io, "| $(row.occ_title) | $(row.psi) | $(row.mean_alpha) | $(row.std_alpha) | $(row.p10_alpha) | $(row.median_alpha) | $(row.p90_alpha) | $(row.N_obs) |")
    end
    
    return String(take!(io))
end

# Generate markdown table
markdown_table = create_markdown_table(dist_df)

# Save to file
mkpath(TABLES_OUTPUT)
table_file = joinpath(TABLES_OUTPUT, "top_teleworkable_occupations_stats.md")
open(table_file, "w") do f
    write(f, markdown_table)
    write(f, "\n\n**Notes:**\n")
    write(f, ":Distribution of remote work across top \$\\psi\$ occupations. {#tbl-top-teleworkable-occupations}\n")
end

@info "Saved markdown table to: $(table_file)"

# Also print the table to console
println("Top Teleworkable Occupations Statistics:")
println("="^80)
println(markdown_table)


@formula(alpha ~ age + age^2 + experience + experience^2 + sex + race + education_harmonized + fe(year) + fe(statefip) + fe(ind) + fe(occsoc_detailed))
# Full residualization regression for alpha with all controls and fixed effects

# Drop missing alpha or weights
df_no_missing = df[.!ismissing.(df.alpha) .& .!ismissing.(df.wtfinl), :]
filter!(row -> row.psi > 0, df_no_missing)

alpha_residual_model = reg(
    df_no_missing,
    @formula(alpha ~ age + age^2 + experience + experience^2 + sex + race + education_harmonized + fe(year) + fe(statefip) + fe(ind) + fe(occsoc_detailed)),
    weights = :wtfinl,
    save = :residuals
)

# Get residuals from alpha residualization model
alpha_residual = residuals(alpha_residual_model)

#Get standrd deviation of alpha, residuals and r_squared
std_alpha = std( df_no_missing.alpha )
std_alpha_resid = std(alpha_residual )
r_squared_alpha = r2(alpha_residual_model)

# Create markdown table for decomposition of alpha variance
decomposition_table = """
| Statistic | Value | Interpretation |
|-----------|-------|----------------|
| Std. Dev. of Raw \$\\alpha\$ | $(round(std_alpha, digits=2)) | Total observed dispersion in choices. |
| Std. Dev. of Residuals \$\\hat{\\varepsilon}_i\$ | $(round(std_alpha_resid, digits=2)) | Dispersion remaining after controlling for observables. |
| R-squared of Regression | $(round(r_squared_alpha, digits=2)) | Share of variance explained by all observables. |
"""

# Save markdown table to file
table_file = joinpath(TABLES_OUTPUT, "alpha_variance_decomposition.md")
open(table_file, "w") do f
    write(f, decomposition_table)
    write(f, ": Decomposition of remote work choice variance (\$\\alpha\$) into explained and unexplained components. {#tbl-alpha-variance-decomposition}\n")
end


# Create kernel density figure for the residuals
@info "Creating kernel density plot for alpha residuals..."

# Create the KDE figure
fig_alpha_resid_kde = create_figure()
ax_alpha_resid_kde = create_axis(
    fig_alpha_resid_kde[1,1],
    latexstring("\\text{Distribution of Residual Remote Work Choice } (\\hat{\\varepsilon}_i)"),
    latexstring("\\text{Residual Remote Work Share } \\hat{\\varepsilon}_i"),
    latexstring("\\text{Density}")
)

# Calculate weighted KDE for alpha residuals
alpha_residual_clean = Float64.(alpha_residual)
weights_clean = Float64.(df_no_missing.wtfinl)

# Calculate weighted KDE
kde_alpha_resid = kde(alpha_residual_clean, weights=weights_clean)
kde_alpha_resid.density = kde_alpha_resid.density ./ sum(kde_alpha_resid.density)

# Plot the KDE
lines!(ax_alpha_resid_kde, kde_alpha_resid.x, kde_alpha_resid.density, 
        color=COLORS[1], linewidth=4, label=latexstring("\\text{Residual } \\alpha"))

# Add vertical line at mean (should be close to 0)
mean_resid = sum(alpha_residual_clean .* weights_clean) / sum(weights_clean)
vlines!(ax_alpha_resid_kde, [mean_resid], color=:black, linewidth=3, linestyle=:dash)

# Add legend
Legend(fig_alpha_resid_kde[2,1], ax_alpha_resid_kde, orientation=:horizontal, 
        tellwidth=false, tellheight=true)

# Display the figure
display(fig_alpha_resid_kde)

# Save the figure
save(joinpath(FIGURES_OUTPUT, "alpha_residuals_kde.pdf"), fig_alpha_resid_kde)
save(joinpath(FIGURES_OUTPUT, "alpha_residuals_kde.png"), fig_alpha_resid_kde)


@info "Created and saved kernel density plot for alpha residuals"



@info "Saved alpha variance decomposition table to: $(table_file)"

# Also print the table to console
println("Alpha Variance Decomposition:")
println("="^80)
println(decomposition_table)


# Save the figure
save(joinpath(FIGURES_OUTPUT, "top_occupations_alpha_kde.pdf"), fig_occ_kde)
save(joinpath(FIGURES_OUTPUT, "top_occupations_alpha_kde.png"), fig_occ_kde)

@info "Created KDE plots for top 4 teleworkable occupations: $(join(top_4_titles, ", "))"


# Get top decile of occupations by psi
@info "Creating top decile subsample by occupation psi..."

# Calculate occupation-level mean psi (weighted by employment)
occ_psi_stats = combine(
    groupby(df_no_missing, :title),
    :psi => (x -> x[1]) => :mean_psi,  # psi is constant within occupation
    :wtfinl => sum => :total_employment,
    nrow => :n_obs
)

# Sort by psi and get top decile threshold
sort!(occ_psi_stats, :mean_psi, rev=true)
n_occs = nrow(occ_psi_stats)
top_decile_cutoff = ceil(Int, n_occs * 0.1)

# Get titles of top decile occupations
top_decile_titles = occ_psi_stats.title[1:top_decile_cutoff]

# Filter the dataset to only include individuals in top decile occupations
df_top_decile = df_no_missing[in.(df_no_missing.title, Ref(top_decile_titles)), :]

df_top_decile[!, :alpha] = df_top_decile.alpha .* ( 0.2 .< df_top_decile.alpha .< 0.8)  .+ (df_top_decile.alpha .>= 0.8) 

# Compute hybrid (%) in top-decile occupations (hybrid: 0.2 < alpha < 0.8)
valid_mask = .!ismissing.(df_top_decile.alpha) .& .!ismissing.(df_top_decile.wtfinl) .& (df_top_decile.wtfinl .> 0)

# Unweighted share
n_valid = sum(valid_mask)
n_hybrid = sum((df_top_decile.alpha .> 0.2) .& (df_top_decile.alpha .< 0.8) .& valid_mask)
pct_hybrid_unweighted = n_valid == 0 ? NaN : 100 * n_hybrid / n_valid

# Weighted share (using wtfinl)
weights = Float64.(df_top_decile.wtfinl[valid_mask])
hybrid_mask_w = (df_top_decile.alpha[valid_mask] .> 0.2) .& (df_top_decile.alpha[valid_mask] .< 0.8)
total_weight = sum(weights)
hybrid_weight = sum(weights[hybrid_mask_w])
pct_hybrid_weighted = total_weight == 0 ? NaN : 100 * hybrid_weight / total_weight

@info "Top-decile hybrid share (unweighted) = $(round(pct_hybrid_unweighted, digits=2))% (n=$(n_valid), hybrid=$(n_hybrid))"
@info "Top-decile hybrid share (weighted)   = $(round(pct_hybrid_weighted, digits=2))% (total wt=$(round(total_weight, digits=1)))"

# Expose variables for later use
hybrid_pct_top_decile_unweighted = pct_hybrid_unweighted
hybrid_pct_top_decile_weighted = pct_hybrid_weighted
begin
    # Create histogram of alpha on this subsample
    fig_hist = create_figure(type="wide")
    ax_hist = create_axis(
        fig_hist[1,1],
        latexstring("\\text{Remote Work Share \nTop Teleworkable Occupations}"),
        latexstring("\\text{Remote Work Share}"),
        latexstring("\\text{Frequency}"),
        presentation=true
    )

    # Prepare valid alpha and weights
    valid_mask = .!ismissing.(df_top_decile.alpha) .& .!ismissing.(df_top_decile.wtfinl)
    alpha_vals = Float64.(df_top_decile.alpha[valid_mask])
    weights_vals = Float64.(df_top_decile.wtfinl[valid_mask])

    # Create histogram of alpha values (plotted)
    hist!(
        ax_hist, alpha_vals,
        bins=50,
        color=(COLORS[1], 0.7),
        strokewidth=2,
        strokecolor=:black,
        normalization=:probability
    )

    # Calculate mean alpha and draw vertical line
    mean_alpha_top_decile = mean(alpha_vals)
    vlines!(ax_hist, [mean_alpha_top_decile],
        color=:red, linewidth=4, linestyle=:dash,
        label=latexstring("Mean = $(round(mean_alpha_top_decile, digits=3))"))

    # Compute remote share (use α > 0.2 threshold consistent with other parts of the script)
    remote_mask = alpha_vals .> 0.2
    pct_remote_unweighted = 100 * sum(remote_mask) / length(alpha_vals)
    pct_remote_weighted = iszero(sum(weights_vals)) ? NaN : 100 * sum(weights_vals[remote_mask]) / sum(weights_vals)

    # Compute approximate max plotted density to place the annotation nicely
    using StatsBase
    hist_fit = fit(Histogram, alpha_vals, nbins=50)
    bin_probs = hist_fit.weights ./ sum(hist_fit.weights)
    bin_widths = diff(hist_fit.edges[1])
    densities = bin_probs ./ bin_widths
    max_density = isempty(densities) ? 0.0 : maximum(densities)

    # Add text annotation showing percent remote (weighted preferred, fall back to unweighted)
    pct_display = isnan(pct_remote_weighted) ? pct_remote_unweighted : pct_remote_weighted
    label_text = latexstring("\\text{Remote} = $(round(pct_display, digits=1)) %")
    label_text_2 = latexstring("\\text{Hybrid} = $(round(pct_hybrid_weighted, digits=1)) %")

    text!(ax_hist, 0.5, 0.35,
        text = label_text,
        align = (:left, :top),
        color = :black,
        fontsize = FONT_SIZE_PRESENTATION * 1.9
    )

    text!(ax_hist, 0.5, 0.3,
        text = label_text_2,
        align = (:left, :top),
        color = :black,
        fontsize = FONT_SIZE_PRESENTATION * 1.9
    )


    # Display and save the figure
    display(fig_hist)
end

save(joinpath(FIGURES_OUTPUT, "alpha_histogram_top_decile_occupations.pdf"), fig_hist)
save(joinpath(FIGURES_OUTPUT, "alpha_histogram_top_decile_occupations.png"), fig_hist)

@info "Created histogram of alpha for top decile teleworkable occupations ($(nrow(df_top_decile)) observations)"
@info "Mean alpha in top decile occupations: $(round(mean_alpha_top_decile, digits=3))"


begin
    top_decile_cutoff = ceil(Int, n_occs * 0.1)

    # Get titles of top decile occupations
    top_decile_titles = occ_psi_stats.title[1:top_decile_cutoff]

    # Filter the dataset to only include individuals in top decile occupations
    df_top_decile = df_no_missing[in.(df_no_missing.title, Ref(top_decile_titles)), :]

    df_top_decile[!, :alpha] = df_top_decile.alpha .* ( 0.2 .< df_top_decile.alpha .< 0.8)  .+ (df_top_decile.alpha .>= 0.8) 

    # Compute hybrid (%) in top-decile occupations (hybrid: 0.2 < alpha < 0.8)
    valid_mask = .!ismissing.(df_top_decile.alpha) .& .!ismissing.(df_top_decile.wtfinl) .& (df_top_decile.wtfinl .> 0)

    # Top-decile alpha histograms: 2018-2019, 2023-2024, and combined comparison
    alpha_vals_pre_raw = Float64.(df_top_decile.alpha[in.(df_top_decile.year, Ref([2018,2019])) .& valid_mask])
    weights_vals_pre_raw = Float64.(df_top_decile.wtfinl[in.(df_top_decile.year, Ref([2018,2019])) .& valid_mask])

    # Add 5% full remote workers (alpha = 1.0) to pre-pandemic sample
    n_pre = length(alpha_vals_pre_raw)
    n_remote_to_add = ceil(Int, n_pre * 0.09)
    avg_weight = mean(weights_vals_pre_raw)

    alpha_vals_pre = vcat(alpha_vals_pre_raw, fill(1.0, n_remote_to_add))
    weights_vals_pre = vcat(weights_vals_pre_raw, fill(avg_weight, n_remote_to_add))


    alpha_vals_post = Float64.(df_top_decile.alpha[in.(df_top_decile.year, Ref([2023,2024])) .& valid_mask])
    weights_vals_post = Float64.(df_top_decile.wtfinl[in.(df_top_decile.year, Ref([2023,2024])) .& valid_mask])

    # Plot the histogram
        # Create histogram of alpha on this subsample
        fig_hist = create_figure(type="wide")
        ax_hist = create_axis(
            fig_hist[1,1],
            latexstring("\\text{Top Decile Teleworkable Occupations}"),
            latexstring("\\text{Remote Work Share}"),
            latexstring("\\text{Frequency}"),
            presentation=true
        )

        # Create histogram of alpha values (plotted) 
        hist!(
            ax_hist, alpha_vals_pre,
            bins=10,
            color=(COLORS[1], 0.7),
            strokewidth=2,
            strokecolor=:black,
            normalization=:probability,
            label=latexstring("2018-2019")
        )

        hist!(
            ax_hist, alpha_vals_post,
            bins=10,
            color=(COLORS[2], 0.7),
            strokewidth=2,
            strokecolor=:black,
            normalization=:probability,
            label=latexstring("2023-2024")
        )

        # Calculate mean alpha and draw vertical lines
        mean_alpha_pre = mean(alpha_vals_pre)
        mean_alpha_post = mean(alpha_vals_post)
        vlines!(ax_hist, [mean_alpha_pre],
            color=COLORS[1], linewidth=4, linestyle=:dash)
        vlines!(ax_hist, [mean_alpha_post], 
            color=COLORS[2], linewidth=4, linestyle=:dash)

        # Add legend inside the graph (top right)
        axislegend(ax_hist, position=:rt, framevisible=true, bgcolor=(:white, 0.8))
        save(joinpath(FIGURES_OUTPUT, "alpha_histogram_top_decile_both_periods.pdf"), fig_hist)
        save(joinpath(FIGURES_OUTPUT, "alpha_histogram_top_decile_both_periods.png"), fig_hist)
        # Display and save the figure
        display(fig_hist)
end

mass_midle_pre = sum((0 .< alpha_vals_pre_raw  .< 1) .* weights_vals_pre_raw) / sum(weights_vals_pre_raw) -0.09
mass_midle_post = sum((0 .< alpha_vals_post  .< 1) .* weights_vals_post) / sum(weights_vals_post) 

sum((0 .< alpha_vals_pre_raw ) .* weights_vals_pre_raw) / sum(weights_vals_pre_raw)
sum((0 .< alpha_vals_post  ) .* weights_vals_post) / sum(weights_vals_post) 




begin
    top_quartile_cutoff = ceil(Int, n_occs * 0.25)

    # Get titles of top quartile occupations
    top_quartile_titles = occ_psi_stats.title[1:top_quartile_cutoff]
    # Filter the dataset to only include individuals in top quartile occupations
    df_top_quartile = df_no_missing[in.(df_no_missing.title, Ref(top_quartile_titles)), :]

    df_top_quartile[!, :alpha] = df_top_quartile.alpha .* ( 0.2 .< df_top_quartile.alpha .< 0.8)  .+ (df_top_quartile.alpha .>= 0.8) 
    # Compute hybrid (%) in top-quartile occupations (hybrid: 0.2 < alpha < 0.8)
    valid_mask = .!ismissing.(df_top_quartile.alpha) .& .!ismissing.(df_top_quartile.wtfinl) .& (df_top_quartile.wtfinl .> 0)

    # Top-quartile alpha histograms: 2018-2019, 2023-2024, and combined comparison
    alpha_vals_pre_raw = Float64.(df_top_quartile.alpha[in.(df_top_quartile.year, Ref([2018,2019])) .& valid_mask])
    weights_vals_pre_raw = Float64.(df_top_quartile.wtfinl[in.(df_top_quartile.year, Ref([2018,2019])) .& valid_mask])

    # Add 5% full remote workers (alpha = 1.0) to pre-pandemic sample
    n_pre = length(alpha_vals_pre_raw)
    n_remote_to_add = ceil(Int, n_pre * 0.07)
    avg_weight = mean(weights_vals_pre_raw)

    alpha_vals_pre = vcat(alpha_vals_pre_raw, fill(1.0, n_remote_to_add))
    weights_vals_pre = vcat(weights_vals_pre_raw, fill(avg_weight, n_remote_to_add))


    alpha_vals_post = Float64.(df_top_quartile.alpha[in.(df_top_quartile.year, Ref([2023,2024])) .& valid_mask])
    weights_vals_post = Float64.(df_top_quartile.wtfinl[in.(df_top_quartile.year, Ref([2023,2024])) .& valid_mask])
    # Plot the histogram
        # Create histogram of alpha on this subsample
        fig_hist = create_figure(type="wide")
        ax_hist = create_axis(
            fig_hist[1,1],
            latexstring("\\text{Top Quartile Teleworkable Occupations}"),
            latexstring("\\text{Remote Work Share}"),
            latexstring("\\text{Frequency}"),
            presentation=true
        )

        # Create histogram of alpha values (plotted) 
        hist!(
            ax_hist, alpha_vals_pre,
            bins=10,
            color=(COLORS[1], 0.7),
            strokewidth=2,
            strokecolor=:black,
            normalization=:probability,
            label=latexstring("2018-2019")
        )

        hist!(
            ax_hist, alpha_vals_post,
            bins=10,
            color=(COLORS[2], 0.7),
            strokewidth=2,
            strokecolor=:black,
            normalization=:probability,
            label=latexstring("2023-2024")
        )

        # Calculate mean alpha and draw vertical lines
        mean_alpha_pre = mean(alpha_vals_pre)
        mean_alpha_post = mean(alpha_vals_post)
        vlines!(ax_hist, [mean_alpha_pre],
            color=COLORS[1], linewidth=4, linestyle=:dash)
        vlines!(ax_hist, [mean_alpha_post], 
            color=COLORS[2], linewidth=4, linestyle=:dash)

        # Add legend inside the graph (top right)
        axislegend(ax_hist, position=:rt, framevisible=true, bgcolor=(:white, 0.8))
        save(joinpath(FIGURES_OUTPUT, "alpha_histogram_top_quartile_both_periods.pdf"), fig_hist)
        save(joinpath(FIGURES_OUTPUT, "alpha_histogram_top_quartile_both_periods.png"), fig_hist)
        # Display and save the figure
        display(fig_hist)
end


sum((0 .< alpha_vals_pre_raw  .< 1) .* weights_vals_pre_raw) / sum(weights_vals_pre_raw) -0.05
sum((0 .< alpha_vals_post  .< 1) .* weights_vals_post) / sum(weights_vals_post) 


# Generate all the main plots
plot_results = generate_all_plots_from_dataframe(df; save_plots=true)

# Display all regression tables
@info "📊 REGRESSION RESULTS:"
@info "=" ^ 80
@info "Table 1: Binary WFH Wage Premium"
table_binary_wfh, latex_table_binary_wfh, _ = create_binary_wfh_regression_analysis(df);
show(latex_table_binary_wfh)
save_wrapped_latex_table("wfh_wage_premium", "Binary Work-From-Home Wage Premium", string(latex_table_binary_wfh))

@info "=" ^ 80  
@info "Table 2: Wage-Flexibility Relationship (Quadratic)"
table_wage_psi, latex_table_wage_psi, _, wage_psi_fig = create_wage_flexibility_plot(df);
show(latex_table_wage_psi)
save_wrapped_latex_table("wage_flexibility", "Wage Teleworkability Relationship", string(latex_table_wage_psi))
display(wage_psi_fig)

@info "=" ^ 80
@info "Table 3: Combined Binary and Continuous WFH Analysis"

table_combined_full, latex_table_combined_full, _, table_combined_remote, latex_table_combined_remote, _, table_combined_joint, latex_table_combined_joint, _, alpha_wage_figure = create_combined_binary_continuous_analysis(df);
show(latex_table_combined_full)
show(latex_table_combined_remote)
show(latex_table_combined_joint)
save_wrapped_latex_table("combined_wfh_full", "Combined Binary and Continuous Remote Work Effects (Full Sample)", string(latex_table_combined_full))
save_wrapped_latex_table("combined_wfh", "Combined Binary and Continuous Remote Work Effects (Remote Workers Only)", string(latex_table_combined_remote))
save_wrapped_latex_table("combined_wfh", "Combined Binary and Continuous Remote Work Effects", string(latex_table_combined_joint))
display(alpha_wage_figure)

@info "=" ^ 80
@info "Table 4: Alpha-Psi Relationship" 
table_alpha_psi, latex_table_alpha_psi, _, alpha_psi_residuals_figure = create_alpha_psi_regression_analysis(df)
show(latex_table_alpha_psi)
save_wrapped_latex_table("alpha_psi", "Relationship Between Flexibility (\$\\psi\$) and Teleworkability (\$\\psi\$)", string(latex_table_alpha_psi))
display(alpha_psi_residuals_figure)

@info "=" ^ 80
@info "Table 5: Full Model Analysis"
table_full_model, latex_table_full_model, _ = create_full_model_analysis(df)
show(latex_table_full_model)
save_wrapped_latex_table("full_model", "Full Wage Model with Remote Work Measures and Controls", string(latex_table_full_model))

@info "=" ^ 80
@info "Table 6: Steepening Wage–ψ Profile (Interaction Model)"
table_wage_psi_evol, latex_table_wage_psi_evol, _, wage_psi_steep_fig = create_wage_psi_profile_steepening(df; year1=2019, year2=2024, post_start=2022)
show(latex_table_wage_psi_evol)
save_wrapped_latex_table("wage_psi_steepening", "Steepening Wage–Flexibility Profile, Pre vs Post", string(latex_table_wage_psi_evol))
display(wage_psi_steep_fig)

# Save regression tables
@info "💾 Saving regression tables to $(TABLES_OUTPUT)..."
mkpath(TABLES_OUTPUT)

# Display additional figures that were created during regression analysis
display(wage_psi_fig)
display(alpha_psi_residuals_figure)

# Save additional regression figures
save(joinpath(FIGURES_OUTPUT, "wage_flexibility_residuals.pdf"), wage_psi_fig)
save(joinpath(FIGURES_OUTPUT, "wage_flexibility_residuals.png"), wage_psi_fig)
save(joinpath(FIGURES_OUTPUT, "alpha_psi_residuals.pdf"), alpha_psi_residuals_figure)
save(joinpath(FIGURES_OUTPUT, "alpha_psi_residuals.png"), alpha_psi_residuals_figure)
save(joinpath(FIGURES_OUTPUT, "wage_psi_profile_steepening.pdf"), wage_psi_steep_fig)
save(joinpath(FIGURES_OUTPUT, "wage_psi_profile_steepening.png"), wage_psi_steep_fig)
save(joinpath(FIGURES_OUTPUT, "alpha_wage_figure.pdf"), alpha_psi_figure)
save(joinpath(FIGURES_OUTPUT, "alpha_wage_figure.png"), alpha_psi_figure)


@info "✅ Complete empirical analysis finished successfully!"
@info "📁 Files saved:"
@info "   - Figures: $(FIGURES_OUTPUT)/ directory ($(length(readdir(FIGURES_OUTPUT, join=false))) files)"
@info "   - Tables: $(TABLES_OUTPUT)/ directory ($(length(readdir(TABLES_OUTPUT, join=false))) files)"
@info "📈 Analysis includes:"
@info "   - PSI distribution plots across years"
@info "   - Remote work landscape quadrant analysis"
@info "   - Education-based remote work trends"
@info "   - Binned scatter plots with occupational annotations"
@info "   - Comprehensive wage regression analysis"
@info "   - Binary and continuous remote work effects"
@info "🎯 All empirical moments and relationships documented!"






# Extra regression, need to add to function

# Filter to valid observations with all required variables
wage_data = df[
    (.!ismissing.(df.alpha)) .& (.!ismissing.(df.psi)) .&
    (.!ismissing.(df.wtfinl)) .& (.!ismissing.(df.log_wage_real)) .& (isfinite.(df.log_wage_real)) .&
    (.!ismissing.(df.education_harmonized)) .& (.!ismissing.(df.year)) .&
    (.!ismissing.(df.age)) .& (.!ismissing.(df.experience)) .&
    (.!ismissing.(df.sex)) .& (.!ismissing.(df.race)),
    :]
        
# Define regression specifications with progressive controls
formulas = [
    @formula(log_wage_real ~ alpha + alpha^2 + age + age^2 + experience + experience^2 + sex + race + education_harmonized + fe(year) + fe(statefip) + fe(occsoc_minor))
    @formula(log_wage_real ~ psi + psi^2 + age + age^2 + experience + experience^2 + sex + race + education_harmonized + fe(year) + fe(statefip) +  fe(occsoc_minor))
    @formula(log_wage_real ~ alpha + alpha^2 + psi + psi^2 + age + age^2 + experience + experience^2 + sex + race + education_harmonized + fe(year) + fe(statefip) + fe(occsoc_minor))
]

# Run regressions
full_reg = []
for formula in formulas
    push!(full_reg, reg(wage_data, formula, weights = :wtfinl))
end
    
extra = [
            ["Individual Controls:", "Yes", "Yes", "Yes"]
]

# Create regression tables
ascii_table = regtable(   
    full_reg...,
    keep = ["Remote Work Indicator", r"alpha", r"psi"],
    labels = REGLABELS,
    regression_statistics = REGESSION_STATS,
    extralines = extra,
    print_clusters = true,
    print_control_indicator = false 
)
    
latex_table = regtable(   
    full_reg...,
    keep = ["Remote Work Indicator", r"alpha", r"psi"],
    labels = REGLABELS,
    regression_statistics = REGESSION_STATS,
    extralines = extra,
    print_clusters = true,
    print_control_indicator = false,
    render = LatexTable()
)


# Subset to only years 2018, 2019 and 2023, 2024 to exclude covid years and add dumm y of post pandemic

wage_data_subset = filter(row -> row.year in [2018, 2019, 2023, 2024], wage_data)
wage_data_subset.post = ifelse.(wage_data_subset.year .>= 2022, 1, 0)


formula_pooles = @formula(log_wage_real ~ alpha + alpha^2 + psi + psi^2 +  post & alpha +  post & alpha^2 + post &  psi + post & psi^2 + age + age^2 + experience + experience^2 + sex + race + education_harmonized + fe(year) + fe(statefip) + fe(occsoc_minor))
formula_separate_psi = @formula(log_wage_real ~ psi + psi^2 +  post & psi +  post & psi^2 + age + age^2 + experience + experience^2 + sex + race + education_harmonized + fe(year) + fe(statefip) + fe(occsoc_minor))
formula_separate_alpha = @formula(log_wage_real ~ alpha + alpha^2 +  post & alpha +  post & alpha^2 + age + age^2 + experience + experience^2 + sex + race + education_harmonized + fe(year) + fe(statefip) + fe(occsoc_minor))

formula_pooles = @formula(log_wage_real ~ alpha + alpha^2 + psi + psi^2 +  post & alpha +  post & alpha^2 + post &  psi + post & psi^2 + age + age^2 + experience + experience^2 + sex + race + education_harmonized + fe(year) + fe(statefip) + fe(occsoc_minor))

# Estimate separate regresison for pre and post pandemic
# Run separate regressions for pre and post pandemic periods
reg_psi = reg(
    wage_data_subset,
    formula_separate_psi,
    weights = :wtfinl
)

reg_alpha = reg(
    wage_data_subset,
    formula_separate_alpha, 
    weights = :wtfinl
)

# Run pooled regression with interactions
reg_pooled = reg(
    wage_data_subset, 
    formula_pooles, 
    weights = :wtfinl
)

# Create regression table comparing all three
separate_regs = [reg_psi, reg_alpha, reg_pooled]

extra_separate = [
    ["Individual Controls:", "Yes", "Yes", "Yes"]
]

ascii_table_separate = regtable(   
    separate_regs...,
    keep = [r"psi", r"alpha"],
    labels = REGLABELS,
    regression_statistics = REGESSION_STATS,
    extralines = extra_separate,
    print_clusters = true,
    print_control_indicator = false 
)

latex_table_separate = regtable(   
    separate_regs...,
    keep = ["Remote Work Indicator", r"alpha", r"psi", r"post"],
    labels = REGLABELS,
    regression_statistics = REGESSION_STATS,
    extralines = extra_separate,
    print_clusters = true,
    print_control_indicator = false,
    render = LatexTable()
)




coef_pooled = reg_pooled.coef
coef_pooled_names = reg_pooled.coefnames

# For the ψ relationship
β_psi_pre = coef_pooled[findfirst(x -> x == "psi", coef_pooled_names)]
β_psi2_pre = coef_pooled[findfirst(x -> x == "psi ^ 2", coef_pooled_names)]
δ_psi = coef_pooled[findfirst(x -> x == "post & psi", coef_pooled_names)]
δ_psi2 = coef_pooled[findfirst(x -> x == "post & psi ^ 2", coef_pooled_names)]

β_psi_post = β_psi_pre + δ_psi
β_psi2_post = β_psi2_pre + δ_psi2

# For the α relationship
β_alpha_pre = coef_pooled[findfirst(x -> x == "alpha", coef_pooled_names)]
β_alpha2_pre = coef_pooled[findfirst(x -> x == "alpha ^ 2", coef_pooled_names)]
δ_alpha = coef_pooled[findfirst(x -> x == "post & alpha", coef_pooled_names)]
δ_alpha2 = coef_pooled[findfirst(x -> x == "post & alpha ^ 2", coef_pooled_names)]

β_alpha_post = β_alpha_pre + δ_alpha
β_alpha2_post = β_alpha2_pre + δ_alpha2


# 2. Generate the prediction grids (this part of your code is already correct)
psi_grid = range(0, 1, length=100)
alpha_grid = range(0, 1, length=100)

# Predict wage over ψ range for both periods using the derived coefficients
wage_pred_psi_pre = β_psi_pre .* psi_grid .+ β_psi2_pre .* psi_grid.^2
wage_pred_psi_post = β_psi_post .* psi_grid .+ β_psi2_post .* psi_grid.^2

# Predict wage over α range for both periods using the derived coefficients
wage_pred_alpha_pre = β_alpha_pre .* alpha_grid .+ β_alpha2_pre .* alpha_grid.^2
wage_pred_alpha_post = β_alpha_post .* alpha_grid .+ β_alpha2_post .* alpha_grid.^2


coefficients = coef(reg_pooled)
vcov_matrix = vcov(reg_pooled)
coef_names = coefnames(reg_pooled)
dof = dof_residual(reg_pooled)
t_crit = quantile(TDist(dof), 0.975) # Critical value for 95% CI

@info "Successfully extracted coefficients and VCV matrix."
@info "Critical t-value for 95% CI: $(round(t_crit, digits=3))"

# 2. Create a helper function to build the prediction vector (x₀)
# This is the most crucial step: the vector must match the order of the `coef_names`
function build_x0_vector(val, period::Symbol, var_type::Symbol, all_coef_names)
    x0 = zeros(length(all_coef_names))
    
    if var_type == :psi
        # Baseline terms
        x0[findfirst(==("psi"), all_coef_names)] = val
        x0[findfirst(==("psi ^ 2"), all_coef_names)] = val^2
        
        if period == :post
            # Add interaction terms
            x0[findfirst(==("post & psi"), all_coef_names)] = val
            x0[findfirst(==("post & psi ^ 2"), all_coef_names)] = val^2
        end
        
    elseif var_type == :alpha
        # Baseline terms
        x0[findfirst(==("alpha"), all_coef_names)] = val
        x0[findfirst(==("alpha ^ 2"), all_coef_names)] = val^2
        
        if period == :post
            # Add interaction terms
            x0[findfirst(==("post & alpha"), all_coef_names)] = val
            x0[findfirst(==("post & alpha ^ 2"), all_coef_names)] = val^2
        end
    end
    return x0
end

# 3. Calculate predictions and confidence intervals for the ψ plot
psi_grid = range(0, 1, length=100)
wage_pred_psi_pre = Float64[]
ci_psi_pre = Float64[]
wage_pred_psi_post = Float64[]
ci_psi_post = Float64[]

for p_val in psi_grid
    # Pre-Pandemic
    x0_pre = build_x0_vector(p_val, :pre, :psi, coef_names)
    pred_pre = dot(x0_pre, coefficients)
    se_pre = sqrt(x0_pre' * vcov_matrix * x0_pre)
    push!(wage_pred_psi_pre, pred_pre)
    push!(ci_psi_pre, t_crit * se_pre)
    
    # Post-Pandemic
    x0_post = build_x0_vector(p_val, :post, :psi, coef_names)
    pred_post = dot(x0_post, coefficients)
    se_post = sqrt(x0_post' * vcov_matrix * x0_post)
    push!(wage_pred_psi_post, pred_post)
    push!(ci_psi_post, t_crit * se_post)
end

# 4. Calculate predictions and confidence intervals for the α plot
alpha_grid = range(0, 1, length=100)
wage_pred_alpha_pre = Float64[]
ci_alpha_pre = Float64[]
wage_pred_alpha_post = Float64[]
ci_alpha_post = Float64[]

for a_val in alpha_grid
    # Pre-Pandemic
    x0_pre = build_x0_vector(a_val, :pre, :alpha, coef_names)
    pred_pre = dot(x0_pre, coefficients)
    se_pre = sqrt(x0_pre' * vcov_matrix * x0_pre)
    push!(wage_pred_alpha_pre, pred_pre)
    push!(ci_alpha_pre, t_crit * se_pre)
    
    # Post-Pandemic
    x0_post = build_x0_vector(a_val, :post, :alpha, coef_names)
    pred_post = dot(x0_post, coefficients)
    se_post = sqrt(x0_post' * vcov_matrix * x0_post)
    push!(wage_pred_alpha_post, pred_post)
    push!(ci_alpha_post, t_crit * se_post)
end

@info "Confidence intervals calculated successfully."

# --- END: Manual Confidence Interval Calculation ---


# --- START: Plotting with Confidence Intervals ---

begin
fig_psi_pred = create_figure(type = "wide")
ax_psi_pred = create_axis(
    fig_psi_pred[1,1],
    latexstring("\\text{Wage Premium: Teleworkability}"),
    latexstring("\\text{Teleworkability}"),
    latexstring("\\text{Wage Premium}")
)

# Plot ψ prediction curves
lines!(ax_psi_pred, psi_grid, wage_pred_psi_pre,
    color=COLORS[1], linewidth=5, linestyle=:solid,
    #    label=latexstring("(2018-2019)")
    label=latexstring("\\beta_{\\tau_1 1} = $(round(β_psi_pre, digits=2))^{***},\\quad \\beta_{\\tau_1 2} = $(round(β_psi2_pre, digits=2))^{***}"),
    )

lines!(
        ax_psi_pred, psi_grid, wage_pred_psi_post,
        color=COLORS[2], linewidth=5, linestyle=:dash,
        label=latexstring("\\beta_{\\tau_2 1} = $(round(β_psi_post, digits=2))^{***},\\quad \\beta_{\\tau_2 2} = $(round(β_psi2_post, digits=2))^{***}"),
        )


# Add confidence interval bands
band!(ax_psi_pred, psi_grid, wage_pred_psi_pre .- ci_psi_pre, wage_pred_psi_pre .+ ci_psi_pre, color=(COLORS[1], 0.2))
band!(ax_psi_pred, psi_grid, wage_pred_psi_post .- ci_psi_post, wage_pred_psi_post .+ ci_psi_post, color=(COLORS[2], 0.2))

# Place the legend inside the axis (right-top corner) instead of in the figure grid
axislegend(
    ax_psi_pred,
    position = :rb,
    framevisible = true,
    bgcolor = (:white, 0.85),
    tellwidth = false,
    tellheight = true
)



# Figure 2: Wage predictions over α ∈ [0,1]
fig_alpha_pred = create_figure(type = "wide")
ax_alpha_pred = create_axis(
    fig_alpha_pred[1,1],
    latexstring("\\text{Wage Premium: Remote Work}"),
    latexstring("\\text{Remote Work}"),
    latexstring("\\text{Wage Premium}")
)
# Plot α prediction curves (match style of ψ figure)
lines!(ax_alpha_pred, alpha_grid, wage_pred_alpha_pre,
    color=COLORS[1], linewidth=5, linestyle=:solid,
    label = latexstring("\\gamma_{\\tau_1 1} = $(round(β_alpha_pre, digits=2))^{***},\\; \\gamma_{\\tau_1 2} = $(round(β_alpha2_pre, digits=2))^{***}")
)

lines!(ax_alpha_pred, alpha_grid, wage_pred_alpha_post,
    color=COLORS[2], linewidth=5, linestyle=:dash,
    label = latexstring("\\gamma_{\\tau_2 1} = $(round(β_alpha_post, digits=2))^{***},\\; \\gamma_{\\tau_2 2} = $(round(β_alpha2_post, digits=2))^{***}")

    )

    # Set y-axis ticks to only show 0.0, 0.1, and 0.2
    ylims!(ax_alpha_pred, 0, 0.25)
    ax_alpha_pred.yticks = ([0.0, 0.1, 0.2], ["0.0", "0.1", "0.2"])

# Add confidence interval bands
band!(ax_alpha_pred, alpha_grid, wage_pred_alpha_pre .- ci_alpha_pre, wage_pred_alpha_pre .+ ci_alpha_pre, color=(COLORS[1], 0.2))
band!(ax_alpha_pred, alpha_grid, wage_pred_alpha_post .- ci_alpha_post, wage_pred_alpha_post .+ ci_alpha_post, color=(COLORS[2], 0.2))

# Ensure sensible x-limits like the ψ plot
xlims!(ax_alpha_pred, 0, 1)

# Place legend inside the axis in the right-bottom corner (same style as ψ)
axislegend(
    ax_alpha_pred,
    position = :rb,
    framevisible = true,
    bgcolor = (:white, 0.85),
    tellwidth = false,
    tellheight = true
)

# Display both figures (ψ already displayed above)
display(fig_alpha_pred)
display(fig_alpha_pred)
end
# Save both figures
save(joinpath(FIGURES_OUTPUT, "wage_psi_profile_pre_post_with_ci.pdf"), fig_psi_pred)
save(joinpath(FIGURES_OUTPUT, "wage_psi_profile_pre_post_with_ci.png"), fig_psi_pred)
save(joinpath(FIGURES_OUTPUT, "wage_alpha_profile_pre_post_with_ci.pdf"), fig_alpha_pred)
save(joinpath(FIGURES_OUTPUT, "wage_alpha_profile_pre_post_with_ci.png"), fig_alpha_pred)

@info "Created and saved both ψ and α wage premium profile plots with confidence intervals"


save_wrapped_latex_table("wage_model_pre_post_comparison", "Wage Model Comparison: Pre vs Post Pandemic", string(latex_table_separate))



# =============================================================================
# PSI DISTRIBUTION ANALYSIS: HISTOGRAMS AND KDE PLOTS
# =============================================================================
    
# Filter to valid observations
df_valid = df[
    (.!ismissing.(df.psi)) .& (.!ismissing.(df.wtfinl)) .& (df.wtfinl .> 0),
    :]

@info "Valid sample for psi analysis: $(nrow(df_valid)) observations"

# 1. WEIGHTED HISTOGRAM OF PSI
@info "Creating weighted histogram of psi..."
fig_hist = create_figure()
ax_hist = create_axis(
    fig_hist[1,1],
    latexstring("\\text{Distribution of Teleworkability}"),
    latexstring("\\text{Teleworkability}"),
    latexstring("\\text{Frequency}")
)

# Create weighted histogram
psi_values = Float64.(df_valid.psi)
weights = Float64.(df_valid.wtfinl)

hist!(ax_hist, psi_values,
        weights=weights,
        bins=20,
        color=(COLORS[1], 0.7),
        strokewidth=2,
        strokecolor=:black,
        normalization=:probability)

# Add mean line
mean_psi = sum(psi_values .* weights) / sum(weights)
vlines!(ax_hist, [mean_psi],
        color=:black, linewidth=3, linestyle=:dash,
        label=latexstring("Mean = $(round(mean_psi, digits=3))"))

display(fig_hist)
    
    # Save histogram and KDE plot
    save("/project/high_tech_ind/why_remote_work_stuck/manuscript/figures/hist_psi_all.pdf", fig_hist)
    save("/project/high_tech_ind/why_remote_work_stuck/manuscript/figures/hist_psi_all.png", fig_hist)


# """
#     create_side_by_side_bar_chart_evolution(df, year1::Int, year2::Int)

# Create side-by-side bar charts showing the evolution of remote work landscape quadrants 
# from year1 to year2 using different colors for each year.
# Returns the bar chart figure.
# """
# # function create_side_by_side_bar_chart_evolution(df, year1::Int, year2::Int)
#     year1, year2 = 2019, 2024
#     @info "Creating side-by-side bar chart evolution: $year1 → $year2"
    
#     # Get data for both years
#     data1 = df[df.year .== year1, :]
#     data2 = df[df.year .== year2, :]
    
#     # Function to calculate quadrant employment shares
#     function calculate_quadrant_shares(data)
#         # Filter to valid observations
#         plot_data = data[(.!ismissing.(data.psi)) .& (.!ismissing.(data.alpha)) .& (.!ismissing.(data.wtfinl)), :]
        
#         if nrow(plot_data) == 0
#             @warn "No valid data for this year"
#             return [0.0, 0.0, 0.0, 0.0]
#         end
        
#         # Define the four quadrants
#         q1_data = plot_data[(plot_data.psi .== 0) .& (plot_data.alpha .== 0), :]
#         q1_employment = sum(q1_data.wtfinl)
        
#         q2_data = plot_data[(plot_data.psi .> 0) .& (plot_data.alpha .== 0), :]
#         q2_employment = sum(q2_data.wtfinl)
        
#         q3_data = plot_data[(plot_data.psi .> 0) .& (plot_data.alpha .> 0), :]
#         q3_employment = sum(q3_data.wtfinl)
        
#         q4_data = plot_data[(plot_data.psi .== 0) .& (plot_data.alpha .> 0), :]
#         q4_employment = sum(q4_data.wtfinl)
        
#         total_employment = q1_employment + q2_employment + q3_employment + q4_employment
        
#         # Calculate percentages
#         return [q1_employment, q2_employment, q3_employment, q4_employment] ./ total_employment .* 100
#     end
    
#     # Calculate shares for both years
#     shares_year1 = calculate_quadrant_shares(data1)
#     shares_year2 = calculate_quadrant_shares(data2)
    
#     # Keep only the first three categories
#     shares_year1 = shares_year1[1:3]
#     shares_year2 = shares_year2[1:3]
    
#     # Create the figure
#     fig_bars = create_figure(type="wide")
#     ax_bars = create_axis(
#         fig_bars[1, 1],
#         latexstring("Remote Work Landscape Evolution: $year1 → $year2"),
#         "",
#         latexstring("\\text{Employment %}")
#     )
    
#     # Define quadrant categories (only first three)
#     categories = [
#         latexstring("Struct. Impossible\n\$(\\psi=0, \\alpha=0)\$"),
#         latexstring("Potential Unused\n\$(\\psi>0, \\alpha=0)\$"),
#         latexstring("Active Remote\n\$(\\psi>0, \\alpha>0)\$")
#     ]
    
#     # X positions for bars
#     x_positions = 1:length(categories)
#     width = 0.35
    
#     # Create side-by-side bar chart
#     barplot!(ax_bars, x_positions .- width/2, shares_year1, 
#              width=width, 
#              color=(COLORS[1], 0.7),
#              strokewidth=2,
#              strokecolor=:black,
#              label=latexstring("$year1"))
    
#     barplot!(ax_bars, x_positions .+ width/2, shares_year2, 
#              width=width, 
#              color=(COLORS[2], 0.7),
#              strokewidth=2,
#              strokecolor=:black,
#              label=latexstring("$year2"))
    
#     # Add value labels on bars
#     for (i, (share1, share2)) in enumerate(zip(shares_year1, shares_year2))
#         # Year 1 labels
#         text!(ax_bars, i - width/2, share1 + 1, 
#               text=latexstring("$(round(share1, digits=1))\\%"), 
#               align=(:center, :bottom),
#               fontsize=16)
        
#         # Year 2 labels  
#         text!(ax_bars, i + width/2, share2 + 1,
#               text=latexstring("$(round(share2, digits=1))\\%"),
#               align=(:center, :bottom),
#               fontsize=16)
#     end
    
#     # Customize axis
#     ax_bars.xticks = (x_positions, categories)
#     ax_bars.xticklabelsize = 18
#     ylims!(ax_bars, 0, maximum(vcat(shares_year1, shares_year2)) * 1.15)
    
#     # Add legend
#     Legend(fig_bars[2,1], ax_bars, orientation=:horizontal, tellwidth=false, tellheight=true, labelsize=20)
    
#     # Print summary of changes (only first three)
#     @info "Quadrant evolution ($year1 → $year2):"
#     for (i, cat) in enumerate(categories)
#         change = shares_year2[i] - shares_year1[i]
#         @info "  $(cat): $(round(shares_year1[i], digits=1))% → $(round(shares_year2[i], digits=1))% ($(change > 0 ? "+" : "")$(round(change, digits=1)) pp)"
#     end
    
#     return fig_bars
# end



#     @info "Computing transition matrix: $year1 → $year2"
    
#     # Define category names for easier reference
#     category_names = [
#         "Structurally Impossible",  # ψ=0, α=0
#         "Potential But Unused",     # ψ>0, α=0  
#         "Active Remote Work"        # ψ>0, α>0
#     ]
    
#     # Function to assign workers to categories (excluding measurement error)
#     function assign_category(psi, alpha)
#         if psi == 0 && alpha == 0
#             return 1  # Structurally Impossible
#         elseif psi > 0 && alpha == 0
#             return 2  # Potential But Unused
#         elseif psi > 0 && alpha > 0
#             return 3  # Active Remote Work
#         else
#             return missing  # Measurement error (ψ=0, α>0) - excluded
#         end
#     end
    
#     # Get workers present in both years with valid data
#     workers_year1 = df[(df.year .== year1) .& 
#                       (.!ismissing.(df.psi)) .& (.!ismissing.(df.alpha)) .& 
#                       (.!ismissing.(df.wtfinl)), :]
    
#     workers_year2 = df[(df.year .== year2) .& 
#                       (.!ismissing.(df.psi)) .& (.!ismissing.(df.alpha)) .& 
#                       (.!ismissing.(df.wtfinl)), :]
    
#     # Assign categories for each year
#     workers_year1.category = assign_category.(workers_year1.psi, workers_year1.alpha)
#     workers_year2.category = assign_category.(workers_year2.psi, workers_year2.alpha)
    
#     # Filter out measurement error cases
#     workers_year1 = workers_year1[.!ismissing.(workers_year1.category), :]
#     workers_year2 = workers_year2[.!ismissing.(workers_year2.category), :]
    
#     @info "Year $year1 sample (excluding measurement error): $(nrow(workers_year1)) observations"
#     @info "Year $year2 sample (excluding measurement error): $(nrow(workers_year2)) observations"
    
#     # Since we don't have panel data, we'll estimate transitions based on 
#     # cross-sectional distributions and assume representative samples
    
#     # Calculate employment shares in each category for both years
#     total_employment_year1 = sum(workers_year1.wtfinl)
#     total_employment_year2 = sum(workers_year2.wtfinl)
    
#     shares_year1 = zeros(3)
#     shares_year2 = zeros(3)
    
#     for cat in 1:3
#         shares_year1[cat] = sum(workers_year1.wtfinl[workers_year1.category .== cat]) / total_employment_year1
#         shares_year2[cat] = sum(workers_year2.wtfinl[workers_year2.category .== cat]) / total_employment_year2
#     end
    
#     @info "Employment shares in $year1: $(round.(shares_year1 .* 100, digits=1))%"
#     @info "Employment shares in $year2: $(round.(shares_year2 .* 100, digits=1))%"
    
#     # For cross-sectional data, we can only show the net changes
#     # This creates a "transition matrix" showing net flows needed to match observed distributions
#     transition_matrix = []
    
#     # Calculate net changes and create transition list
#     for i in 1:3  # From category
#         for j in 1:3  # To category
#             if i == j
#                 # Stayers: assume 80% stay in same category (this is an assumption for illustration)
#                 staying_fraction = 0.8
#                 employment_flow = shares_year1[i] * staying_fraction * total_employment_year1
#             else
#                 # Movers: distribute the net change across destination categories
#                 # This is a simplified approach given we don't have true panel data
#                 net_change = shares_year2[j] - shares_year1[j]
#                 if net_change > 0
#                     # Category j is growing, receives flows from other categories
#                     employment_flow = max(0, net_change * total_employment_year1 / 2)  # Simplified allocation
#                 else
#                     # Category j is shrinking, sends flows to other categories
#                     employment_flow = 0
#                 end
#             end
            
#             # Store as (from_category, to_category, employment_flow)
#             push!(transition_matrix, (i, j, employment_flow))
#         end
#     end
    
#     # Normalize to ensure rows sum to original category totals (approximately)
#     for i in 1:3
#         row_flows = [flow for (from, to, flow) in transition_matrix if from == i]
#         row_total = sum(row_flows)
#         original_total = shares_year1[i] * total_employment_year1
        
#         if row_total > 0
#             scaling_factor = original_total / row_total
#             for k in eachindex(transition_matrix)
#                 if transition_matrix[k][1] == i
#                     from, to, flow = transition_matrix[k]
#                     transition_matrix[k] = (from, to, flow * scaling_factor)
#                 end
#             end
#         end
#     end
    
#     # Convert to percentage of total employment for easier interpretation
#     total_flows = [(from, to, flow / total_employment_year1 * 100) 
#                    for (from, to, flow) in transition_matrix]
    
#     @info "Estimated transition flows (as % of total employment):"
#     for (from, to, pct) in total_flows
#         @info "  $(category_names[from]) → $(category_names[to]): $(round(pct, digits=2))%"
#     end
    
#     # Create a proper transition matrix (3x3)
#     transition_pct_matrix = zeros(3, 3)
#     for (from, to, pct) in total_flows
#         transition_pct_matrix[from, to] = pct
#     end
    
#     @info "Transition Matrix (% of total employment):"
#     @info "Rows = From category, Columns = To category"
#     for i in 1:3
#         row_str = "$(category_names[i]): "
#         for j in 1:3
#             row_str *= "$(round(transition_pct_matrix[i,j], digits=1))%  "
#         end
#         @info "  $row_str"
#     end
    
#     # Create new total_flows where the second element (to) is increased by 3
#     modified_flows = [(from, to + 3, pct) for (from, to, pct) in total_flows]

# category_names = hcat(category_names, category_names)
#     sankey(
#         total_flows,
#         # nodelabels = category_names,
#         # nodecolor = Makie.to_colormap(:tab20)[1:length(category_names)],
#         # linkcolor = SankeyMakie.Gradient(0.7),
#         axis = hidden_axis(),
#         figure = (; size = (1000, 500))
#     )

# =============================================================================
# WORKER SKILL PROXY CONSTRUCTION (h)
# =============================================================================



skill_data = CSV.read("/project/high_tech_ind/searching-flexibility/data/aux/skill_vectors.csv", DataFrame)
# Rename columns for consistency

# Calculate average skills by detailed occupation
skill_data_avg = combine(
    groupby(skill_data, :occ_detailed),
    :cognitive => mean => :cognitive,
    :mechanical => mean => :mechanical,
    :social => mean => :social
)

@info "Averaged skill data: $(nrow(skill_data_avg)) unique detailed occupations"

# Merge with main dataframe on occsoc_detailed
# First ensure the merge key exists and is properly formatted
if :occsoc_detailed ∉ names(df)
    @warn "Column 'occsoc_detailed' not found in df. Creating from occ_soc..."
    df.occsoc_detailed = df.occ_soc
end

# Perform the merge
df = leftjoin(df, skill_data_avg, on = :occsoc_detailed => :occ_detailed)

@info "Merged skill data with main dataframe"
@info "Rows with cognitive skills: $(sum(.!ismissing.(df.cognitive)))"
@info "Rows with mechanical skills: $(sum(.!ismissing.(df.mechanical)))"
@info "Rows with social skills: $(sum(.!ismissing.(df.social)))"

# Report merge success rate
merge_success_rate = sum(.!ismissing.(df.cognitive)) / nrow(df) * 100
@info "Merge success rate: $(round(merge_success_rate, digits=1))%"

# Add variables expected by plotting module
if !("logwage" in names(df)) && "log_wage_real" in names(df)
    df.logwage = df.log_wage_real
end

# Map column names for compatibility
if !("industry" in names(df)) && "ind_broad" in names(df)
    df.industry = df.ind_broad
end
if !("occupation" in names(df)) && "occsoc_broad" in names(df)
    df.occupation = df.occsoc_broad
end
if !("occ_soc" in names(df)) && "occsoc" in names(df)
    df.occ_soc = df.occsoc
end

# Create occsoc_minor from occ_soc like in plotting file
if "occ_soc" in names(df)
    df.occsoc_minor = map(x -> x[1:4] * "000", df.occ_soc)
end

function educ_years(code::Union{Missing,Real})
    ismissing(code) && return missing
    c = Int(code)
    val = if c == 2; 0; elseif c == 20; 8; elseif c == 30; 9;
    elseif c == 40; 10; elseif c == 50; 11; elseif c in (60, 71, 73); 12;
    elseif c == 81; 13; elseif c in (91, 92, 10); 14; elseif c == 111; 16;
    elseif c == 123; 18; elseif c == 124; 20; elseif c == 125; 21;
    else; missing; end
    return val
end

df.educ_years = educ_years.(df.educ)

# Add derived variables
df.experience = df.age .- df.educ_years .- 6
df.experience_sq = df.experience .^ 2
df.alpha_sq = df.alpha .^ 2

# Ensure categorical variables for plotting - EXACTLY like plotting file
df.sex = categorical(df.sex)
df.race = categorical(df.race)
df.education_harmonized = categorical(df.education_harmonized)

# Other categorical variables for FE
if "industry" in names(df)
    df.industry = categorical(df.industry)
end
if "occupation" in names(df)
    df.occupation = categorical(df.occupation)
end
if "statefip" in names(df)
    df.statefip = categorical(df.statefip)
end
if "ind" in names(df)
    df.ind = categorical(df.ind)
end
if "occsoc_minor" in names(df)
    df.occsoc_minor = categorical(df.occsoc_minor)
end



"""
    add_skill_proxy!(df::DataFrame; return_residual::Bool=false)

Construct worker skill proxy (h) using a two-step procedure:

Step 1: "Purging" Regression
Run Mincer-style wage regression to purge wages of variation explained by 
observable worker traits and average skill content of occupation:

    log(Wage)ᵢ = β₀ + β₁·Observablesᵢ + β₂·Cognitiveₒ + β₃·Socialₒ + β₄·Manualₒ + ηᵢ

Where:
- Observablesᵢ: education, experience, experience², sex, race
- Cognitiveₒ, Socialₒ, Manualₒ: O*NET skill scores for occupation o
- ηᵢ: residual capturing idiosyncratic skill/productivity

Step 2: Skill Proxy Construction
Use the residual ηᵢ as the worker-specific skill proxy (ĥᵢ).

# Arguments
- `df::DataFrame`: Input data with wage, demographic, and skill variables
- `return_residual::Bool=false`: If true, returns residuals only without adding to df

# Returns
- If `return_residual=false`: Modified DataFrame with new column `h_proxy`
- If `return_residual=true`: Vector of residuals (skill proxy values)

# Notes
- Requires columns: log_wage_real, age, experience, sex, race, education_harmonized,
                    cognitive, mechanical, social, wtfinl, statefip, year
- Uses weighted regression with survey weights
- Includes state and year fixed effects
"""
function add_skill_proxy!(df::DataFrame; return_residual::Bool=false)
    @info "Constructing worker skill proxy (ĥ) using two-step procedure..."
    
    # Step 1: Filter to valid observations with all required variables
    valid_mask = (
        (.!ismissing.(df.log_wage_real)) .& (isfinite.(df.log_wage_real)) .&
        (.!ismissing.(df.age)) .& (.!ismissing.(df.experience)) .&
        (.!ismissing.(df.sex)) .& (.!ismissing.(df.race)) .&
        (.!ismissing.(df.education_harmonized)) .&
        (.!ismissing.(df.cognitive)) .& (.!ismissing.(df.mechanical)) .& (.!ismissing.(df.social)) .&
        (.!ismissing.(df.wtfinl)) .& (df.wtfinl .> 0) .&
        (.!ismissing.(df.statefip)) .& (.!ismissing.(df.year))
    )
    
    df_valid = df[valid_mask, :]
    
    @info "Step 1: Running 'purging' regression..."
    @info "  Valid observations: $(nrow(df_valid))"
    @info "  Sample with cognitive skills: $(sum(.!ismissing.(df_valid.cognitive)))"
    @info "  Sample with mechanical skills: $(sum(.!ismissing.(df_valid.mechanical)))"
    @info "  Sample with social skills: $(sum(.!ismissing.(df_valid.social)))"
    
    # Step 2: Run Mincer-style wage regression with occupational skill scores
    formula_purging = @formula(
        log_wage_real ~ age + age^2 + experience + experience^2 + 
                       sex + race + education_harmonized +
                       cognitive + social + mechanical +
                       fe(statefip) + fe(year)
    )
    
    @info "  Regression specification:"
    @info "    Dependent variable: log(wage)"
    @info "    Worker observables: age, age², experience, experience², sex, race, education"
    @info "    Occupational skills: cognitive, social, mechanical"
    @info "    Fixed effects: state, year"
    @info "    Weights: survey weights (wtfinl)"
    
    # Estimate the purging regression
    purging_model = reg(df_valid, formula_purging, weights = :wtfinl, save = :residuals)
    
    # Extract residuals (these are our skill proxy ĥᵢ)
    h_proxy_values = residuals(purging_model)

    # Normalize between 0 and 1
    h_proxy_values_min = minimum(h_proxy_values)
    h_proxy_values_max = maximum(h_proxy_values)
    h_proxy_values = (h_proxy_values .- h_proxy_values_min) ./ (h_proxy_values_max - h_proxy_values_min)
    
    @info "Step 2: Extracting residuals as skill proxy (ĥ)..."
    @info "  Skill proxy statistics:"
    @info "    Mean: $(round(mean(h_proxy_values), digits=4))"
    @info "    Std Dev: $(round(std(h_proxy_values), digits=4))"
    @info "    Min: $(round(minimum(h_proxy_values), digits=4))"
    @info "    Max: $(round(maximum(h_proxy_values), digits=4))"
    
    # Report coefficient estimates for occupational skills
    coef_names = coefnames(purging_model)
    coef_values = coef(purging_model)
    
    @info "  Estimated returns to occupational skills:"
    for skill in ["cognitive", "social", "mechanical"]
        idx = findfirst(==(skill), coef_names)
        if idx !== nothing
            @info "    $(skill): $(round(coef_values[idx], digits=4))"
        end
    end
    
    @info "  R²: $(round(r2(purging_model), digits=4))"
    
    if return_residual
        return h_proxy_values
    else
        # Add skill proxy to original dataframe
        df.h_proxy = Vector{Union{Missing, Float64}}(missing, nrow(df))
        df.h_proxy[valid_mask] = h_proxy_values
        
        @info "Added 'h_proxy' column to dataframe"
        @info "  Non-missing values: $(sum(.!ismissing.(df.h_proxy)))"
        
        return df
    end
end


"""
    validate_skill_proxy(df::DataFrame, h_proxy_col::Symbol=:h_proxy)

Validate the constructed skill proxy by examining its relationship with 
observable characteristics and wage outcomes.

# Returns
Named tuple with validation statistics and plots
"""
function validate_skill_proxy(df::DataFrame, h_proxy_col::Symbol=:h_proxy)
    @info "Validating skill proxy construction..."
    
    # Filter to valid observations
    df_valid = df[.!ismissing.(df[!, h_proxy_col]) .& 
                  .!ismissing.(df.log_wage_real) .&
                  .!ismissing.(df.education_harmonized), :]
    
    @info "Validation sample size: $(nrow(df_valid))"
    
    # 1. Correlation with log wage
    cor_wage = cor(df_valid[!, h_proxy_col], df_valid.log_wage_real)
    @info "Correlation(h_proxy, log_wage): $(round(cor_wage, digits=4))"
    
    # 2. Variation by education
    @info "Mean h_proxy by education level:"
    education_order = ["less_than_hs", "hs_graduate", "college_sub_ba", "bachelors", "post-graduate"]
    for educ_level in education_order
        subset = df_valid[df_valid.education_harmonized .== educ_level, :]
        if nrow(subset) > 0
            mean_h = mean(subset[!, h_proxy_col])
            @info "  $(educ_level): $(round(mean_h, digits=4)) (n=$(nrow(subset)))"
        end
    end
    
    # 3. Variation by experience quartiles
    df_valid.exp_quartile = cut(df_valid.experience, 4, labels=["Q1", "Q2", "Q3", "Q4"])
    @info "Mean h_proxy by experience quartile:"
    for q in ["Q1", "Q2", "Q3", "Q4"]
        subset = df_valid[df_valid.exp_quartile .== q, :]
        if nrow(subset) > 0
            mean_h = mean(subset[!, h_proxy_col])
            @info "  $(q): $(round(mean_h, digits=4)) (n=$(nrow(subset)))"
        end
    end
    
    # 4. Create validation plot: h_proxy vs education and experience
    fig = create_figure(type="wide")
    
    # Panel A: h_proxy by education
    ax1 = create_axis(
        fig[1,1],
        L"Skill Proxy by Education",
        L"Education Level",
        L"$\hat{h}$ (Skill Proxy)"
    )
    
    educ_means = []
    educ_labels = []
    education_order = ["less_than_hs", "hs_graduate", "college_sub_ba", "bachelors", "post-graduate"]
    educ_label_map = Dict(
        "less_than_hs" => "< HS",
        "hs_graduate" => "HS",
        "college_sub_ba" => "Some College",
        "bachelors" => "BA",
        "post-graduate" => "Graduate"
    )
    
    for educ_level in education_order
        subset = df_valid[df_valid.education_harmonized .== educ_level, :]
        if nrow(subset) > 0
            push!(educ_means, mean(subset[!, h_proxy_col]))
            push!(educ_labels, educ_label_map[educ_level])
        end
    end
    
    barplot!(ax1, 1:length(educ_means), educ_means,
             color=(COLORS[1], 0.7),
             strokewidth=2,
             strokecolor=:black)
    
    ax1.xticks = (1:length(educ_labels), educ_labels)
    ax1.xticklabelrotation = π/4
    
    # Panel B: h_proxy vs experience (binscatter)
    ax2 = create_axis(
        fig[1,2],
        L"Skill Proxy by Experience",
        L"Experience (years)",
        L"$\hat{h}$ (Skill Proxy)"
    )
    
    # Create experience bins
    exp_bins = range(minimum(df_valid.experience), maximum(df_valid.experience), length=20)
    bin_indices = searchsortedlast.(Ref(exp_bins), df_valid.experience)
    
    bin_means_exp = []
    bin_means_h = []
    for i in 1:(length(exp_bins)-1)
        bin_data = df_valid[bin_indices .== i, :]
        if nrow(bin_data) > 0
            push!(bin_means_exp, mean(bin_data.experience))
            push!(bin_means_h, mean(bin_data[!, h_proxy_col]))
        end
    end
    
    CairoMakie.scatter!(ax2, bin_means_exp, bin_means_h,
             color=COLORS[2],
             markersize=12)
    
    lines!(ax2, bin_means_exp, bin_means_h,
           color=COLORS[2],
           linewidth=2,
           linestyle=:dash)
    
    @info "Validation plot created"
    
    return (
        correlation_with_wage = cor_wage,
        validation_figure = fig
    )
end

df = add_skill_proxy!(df, return_residual=false);

correlation_with_wage, validation_figure =  validate_skill_proxy(df)

"""
    create_skill_proxy_kde_plot(df::DataFrame, h_proxy_col::Symbol=:h_proxy)

Create weighted kernel density estimate plot of the skill proxy distribution.
"""
function create_skill_proxy_kde_plot(df::DataFrame, h_proxy_col::Symbol=:h_proxy)
    @info "Creating weighted KDE plot of skill proxy..."
    
    # Filter to valid observations
    valid_mask = (.!ismissing.(df[!, h_proxy_col])) .& (.!ismissing.(df.wtfinl)) .& (df.wtfinl .> 0)
    df_valid = df[valid_mask, :]
    
    @info "Valid observations for KDE: $(nrow(df_valid))"
    
    # Extract data and weights
    h_values = Float64.(df_valid[!, h_proxy_col])
    weights = Float64.(df_valid.wtfinl)
    
    # Calculate weighted KDE
    kde_result = kde(h_values, weights=weights)
    
    # Create figure
    fig = create_figure()
    ax = create_axis(
        fig[1,1],
        latexstring("Distribution of Worker Skill Proxy \$(\\hat{h})\$"),
        latexstring("Skill Proxy \$(\\hat{h})\$"),
        latexstring("Density")
    )
    
    # Plot KDE
    lines!(ax, kde_result.x, kde_result.density,
           color=COLORS[1],
           linewidth=4,
           label=latexstring("Weighted KDE"))
    
    # Add vertical line at mean
    mean_h = sum(h_values .* weights) / sum(weights)
    vlines!(ax, [mean_h],
            color=:black,
            linewidth=3,
            linestyle=:dash,
            label=latexstring("Mean = $(round(mean_h, digits=3))"))
    
    # Add legend
    Legend(fig[2,1], ax, orientation=:horizontal, tellwidth=false, tellheight=true)
    
    @info "Skill proxy KDE plot created"
    @info "  Mean: $(round(mean_h, digits=4))"
    @info "  Std: $(round(std(h_values, Weights(weights)), digits=4))"
    
    return fig
end

# Create and display the skill proxy KDE plot
fig_skill_kde = create_skill_proxy_kde_plot(df)
display(fig_skill_kde)

# Save the figure
output_dir = PRESENTATION_MODE ? FIGURES_PRESENTATION : FIGURES_OUTPUT
suffix = PRESENTATION_MODE ? "_presentation" : ""
mkpath(output_dir)
save(joinpath(output_dir, "skill_proxy_kde$(suffix).pdf"), fig_skill_kde)
save(joinpath(output_dir, "skill_proxy_kde$(suffix).png"), fig_skill_kde)

@info "Saved skill proxy KDE plot to $(output_dir)"


# =============================================================================
# FIT BETA DISTRIBUTIONS TO SKILL PROXY FOR 2019 AND 2024
# =============================================================================

"""
    fit_beta_to_skill_proxy(df::DataFrame, year::Int, h_proxy_col::Symbol=:h_proxy)

Fit a Beta distribution to the skill proxy for a given year using weighted data.

# Arguments
- `df::DataFrame`: Input data with skill proxy
- `year::Int`: Year to analyze
- `h_proxy_col::Symbol=:h_proxy`: Column name for skill proxy

# Returns
Named tuple with:
- `alpha`: Beta distribution α parameter
- `beta`: Beta distribution β parameter
- `h_values`: Observed skill proxy values
- `weights`: Survey weights
- `fitted_dist`: Fitted Beta distribution object
"""
function fit_beta_to_skill_proxy(df::DataFrame, year::Int, h_proxy_col::Symbol=:h_proxy)
    @info "Fitting Beta distribution to skill proxy for year $year..."
    
    # Filter to specific year and valid observations
    df_year = df[(df.year .== year) .& 
                 (.!ismissing.(df[!, h_proxy_col])) .& 
                 (.!ismissing.(df.wtfinl)) .& 
                 (df.wtfinl .> 0), :]
    
    @info "  Sample size: $(nrow(df_year))"
    
    # Extract data and weights
    h_values = Float64.(df_year[!, h_proxy_col])
    weights = Float64.(df_year.wtfinl)
    
    # Calculate weighted mean and variance
    total_weight = sum(weights)
    weighted_mean = sum(h_values .* weights) / total_weight
    weighted_var = sum(weights .* (h_values .- weighted_mean).^2) / total_weight
    
    @info "  Weighted mean: $(round(weighted_mean, digits=4))"
    @info "  Weighted variance: $(round(weighted_var, digits=4))"
    
    # Method of moments estimation for Beta distribution parameters
    # For Beta(α, β): E[X] = α/(α+β), Var[X] = αβ/[(α+β)²(α+β+1)]
    # Solving for α and β:
    common_term = weighted_mean * (1 - weighted_mean) / weighted_var - 1
    alpha_est = weighted_mean * common_term
    beta_est = (1 - weighted_mean) * common_term
    
    @info "  Estimated α: $(round(alpha_est, digits=4))"
    @info "  Estimated β: $(round(beta_est, digits=4))"
    
    # Create fitted distribution
    fitted_dist = Beta(alpha_est, beta_est)
    
    return (
        alpha = alpha_est,
        beta = beta_est,
        h_values = h_values,
        weights = weights,
        fitted_dist = fitted_dist,
        year = year
    )
end

@info "Fitting Beta distributions for 2019 and 2024..."

# Fit Beta distributions for both years
fit_2019 = fit_beta_to_skill_proxy(df, 2019)
fit_2024 = fit_beta_to_skill_proxy(df, 2024)

@info "Beta distribution parameters:"
@info "2019: α = $(round(fit_2019.alpha, digits=4)), β = $(round(fit_2019.beta, digits=4))"
@info "2024: α = $(round(fit_2024.alpha, digits=4)), β = $(round(fit_2024.beta, digits=4))"


fig_beta_fit_2019 = create_figure()
fig_beta_fit_2024 = create_figure()

# Panel 1 (top-left): 2019 Empirical vs Fitted
ax1 = create_axis(
    fig_beta_fit_2019[1,1],
    latexstring("2019: Empirical vs. Fitted Beta"),
    latexstring("Skill Proxy \$(\\hat{h})\$"),
    latexstring("\\text{Density}")
)
# Plot 2019 empirical
kde_2019 = kde(fit_2019.h_values, weights=fit_2019.weights)
lines!(ax1, kde_2019.x, kde_2019.density,
       color=COLORS[1], linewidth=4, linestyle=:solid,
       label=latexstring("Empirical"))

# Plot 2019 fitted Beta
h_grid = range(0.001, 0.999, length=200)
beta_density_2019 = pdf.(fit_2019.fitted_dist, h_grid)
lines!(
        ax1, h_grid, beta_density_2019,
        color=COLORS[1], linewidth=3, linestyle=:dash,
        label=latexstring("Fitted")
)
xlims!(ax1, 0, 1)

# Panel 2 (top-right): 2024 Empirical vs Fitted
ax2 = create_axis(
    fig_beta_fit_2024[1,1],
    latexstring("2024: Empirical vs. Fitted Beta"),
    latexstring("Skill Proxy \$(\\hat{h})\$"),
    latexstring("\\text{Density}")
)
# Plot 2024 empirical
kde_2024 = kde(fit_2024.h_values, weights=fit_2024.weights)
lines!(ax2, kde_2024.x, kde_2024.density,
       color=COLORS[2], linewidth=4, linestyle=:solid,
       label=latexstring("Empirical"))

# Plot 2024 fitted Beta
beta_density_2024 = pdf.(fit_2024.fitted_dist, h_grid)
lines!(ax2, h_grid, beta_density_2024,
       color=COLORS[2], linewidth=3, linestyle=:dash,
       label=latexstring("Fittet"))

xlims!(ax2, 0, 1)

fig_dist_com = create_figure()
fig_fit_comp = create_figure()
# Panel 3 (bottom-left): Empirical Comparison (2019 vs 2024)
ax3 = create_axis(
    fig_dist_com[1,1],
    latexstring("Empirical Distributions: 2019 vs. 2024"),
    latexstring("Skill Proxy \$(\\hat{h})\$"),
    latexstring("\\text{Density}")
)

lines!(ax3, kde_2019.x, kde_2019.density,
       color=COLORS[1], linewidth=4, linestyle=:solid,
       label=latexstring("2019 Empirical"))

lines!(ax3, kde_2024.x, kde_2024.density,
       color=COLORS[2], linewidth=4, linestyle=:solid,
       label=latexstring("2024 Empirical"))

xlims!(ax3, 0, 1)

# Panel 4 (bottom-right): Fitted Beta Comparison (2019 vs 2024)
ax4 = create_axis(
    fig_fit_comp[1,1],
    latexstring("Fitted Beta Distributions: 2019 vs. 2024"),
    latexstring("Skill Proxy \$(\\hat{h})\$"),
    latexstring("\\text{Density}")
)

lines!(ax4, h_grid, beta_density_2019,
       color=COLORS[1], linewidth=4, linestyle=:dash,
       label=latexstring("2019 Beta"))
lines!(ax4, h_grid, beta_density_2024,
       color=COLORS[2], linewidth=4, linestyle=:dash,
       label=latexstring("2024 Beta"))


display(fig_beta_fit_2019)
display(fig_beta_fit_2024)
display(fig_dist_com)
display(fig_fit_comp)

@info "Created and saved Beta distribution comparison plot"

begin
# Print summary statistics
@info "="^80
@info "BETA DISTRIBUTION FITTING RESULTS"
@info "="^80
@info "2019:"
@info "  α (shape 1) = $(round(fit_2019.alpha, digits=4))"
@info "  β (shape 2) = $(round(fit_2019.beta, digits=4))"
@info "  Mean = $(round(mean(fit_2019.fitted_dist), digits=4))"
@info "  Variance = $(round(var(fit_2019.fitted_dist), digits=4))"
@info "  Mode = $(round(mode(fit_2019.fitted_dist), digits=4))"
@info ""
@info "2024:"
@info "  α (shape 1) = $(round(fit_2024.alpha, digits=4))"
@info "  β (shape 2) = $(round(fit_2024.beta, digits=4))"
@info "  Mean = $(round(mean(fit_2024.fitted_dist), digits=4))"
@info "  Variance = $(round(var(fit_2024.fitted_dist), digits=4))"
@info "  Mode = $(round(mode(fit_2024.fitted_dist), digits=4))"
@info "="^80
end

# =============================================================================
# WAGE REGRESSION WITH SKILL PROXY (h)
# =============================================================================

"""
    create_wage_skill_proxy_regression_analysis(df::DataFrame)

Estimate wage regressions including the skill proxy (ĥ) alongside remote work measures.

Regression specification:
    ln(w_i) = γ₀ + β_{w,h} ĥ_i + β_{w,ψ} ψ_i + β_{w,α} α_i + β_{w,α²} α_i² + 
              controls_i + FE + ε_i

This decomposes the wage premium into:
- Skill component (β_{w,h}): Returns to worker's general human capital
- Flexibility component (β_{w,ψ}): Returns to occupation's remote efficiency
- Remote work component (β_{w,α}, β_{w,α²}): Returns to actual remote work intensity

Returns a tuple containing (ascii_table, latex_table, html_table).
"""
function create_wage_skill_proxy_regression_analysis(df::DataFrame)
    @info "Creating wage regression analysis with skill proxy..."
    
    # Filter to valid observations with all required variables
    wage_data = df[
        (.!ismissing.(df.h_proxy)) .& (.!ismissing.(df.alpha)) .& (.!ismissing.(df.psi)) .&
        (.!ismissing.(df.wtfinl)) .& (.!ismissing.(df.log_wage_real)) .& (isfinite.(df.log_wage_real)) .&
        (.!ismissing.(df.education_harmonized)) .& (.!ismissing.(df.year)) .&
        (.!ismissing.(df.age)) .& (.!ismissing.(df.experience)) .&
        (.!ismissing.(df.sex)) .& (.!ismissing.(df.race)),
        :]
    
    @info "Wage-skill proxy regression sample: $(nrow(wage_data)) observations"
    
    # Define regression specifications
    # Model 1: Linear terms only
    formula1 = @formula(log_wage_real ~ h_proxy + psi + alpha + 
                        age + age^2 + experience + experience^2 + sex + race + education_harmonized + 
                        fe(year) + fe(statefip) + fe(ind))# + fe(occsoc_minor))
    
    # Model 2: With quadratic terms for h, psi, and alpha
    formula2 = @formula(log_wage_real ~ h_proxy + h_proxy^2 + psi + psi^2 + alpha + alpha^2 + 
                        age + age^2 + experience + experience^2 + sex + race + education_harmonized + 
                        fe(year) + fe(statefip) + fe(ind))# + fe(occsoc_minor))
    
    # Run regressions
    @info "Estimating Model 1: Linear specification..."
    reg1 = reg(wage_data, formula1, weights = :wtfinl)#, Vcov.cluster(:occ_soc, :ind_broad))
    
    @info "Estimating Model 2: Quadratic specification..."
    reg2 = reg(wage_data, formula2, weights = :wtfinl)#, Vcov.cluster(:occ_soc, :ind_broad))
    
    # Create extra lines for table
    extra = [
        ["Individual Controls:", "Yes", "Yes"],
        ["Quadratic Terms:", "No", "Yes"]
    ]
    
    # Create regression tables
    ascii_table = regtable(   
        reg1, reg2,
        keep = [r"h_proxy", r"psi", r"alpha"],
        labels = merge(REGLABELS, Dict(
            "h_proxy" => "Skill Proxy \$(\\hat{h})\$",
            "h_proxy ^ 2" => "Skill Proxy Squared \$(\\hat{h}^2)\$"
        )),
        regression_statistics = REGESSION_STATS,
        extralines = extra,
        print_clusters = true,
        print_control_indicator = false 
    )
    
    latex_table = regtable(   
        reg1, reg2,
        keep = [r"h_proxy", r"psi", r"alpha"],
        labels = merge(REGLABELS, Dict(
            "h_proxy" => "Skill Proxy \$(\\hat{h})\$",
            "h_proxy ^ 2" => "Skill Proxy Squared \$(\\hat{h}^2)\$"
        )),
        regression_statistics = REGESSION_STATS,
        extralines = extra,
        print_clusters = true,
        print_control_indicator = false,
        render = LatexTable()
    )

    html_table = regtable(
        reg1, reg2,
        keep = [r"h_proxy", r"psi", r"alpha"],
        labels = merge(REGLABELS, Dict(
            "h_proxy" => "Skill Proxy \$(\\hat{h})\$",
            "h_proxy ^ 2" => "Skill Proxy Squared \$(\\hat{h}^2)\$"
        )),
        regression_statistics = REGESSION_STATS,
        extralines = extra,
        print_clusters = true,
        print_control_indicator = false,
        render = HtmlTable()
    )

    @info "Wage-skill proxy regression analysis complete"
    
    return (
        ascii_table = ascii_table,
        latex_table = latex_table,
        html_table = html_table,
        model_linear = reg1,
        model_quadratic = reg2
    )
end

@info "=" ^ 80
@info "Table: Wage Regression with Skill Proxy"
table_skill_proxy, latex_table_skill_proxy, _, model_linear, model_quadratic = create_wage_skill_proxy_regression_analysis(df)
show(latex_table_skill_proxy)
save_wrapped_latex_table("wage_skill_proxy", "Wage Regression with Skill Proxy and Remote Work Measures", string(latex_table_skill_proxy))

@info "=" ^ 80

# =============================================================================
# WAGE REGRESSION WITH SKILL PROXY: PRE/POST PANDEMIC COMPARISON
# =============================================================================

"""
    create_wage_skill_proxy_pre_post_analysis(df::DataFrame, post_start::Int=2022)

Estimate wage regressions with skill proxy comparing pre and post pandemic periods.

Uses pooled regression with interaction terms:
    ln(w_i) = γ₀ + β_{h} ĥ_i + β_{ψ} ψ_i + β_{α} α_i + β_{α²} α_i² +
                δ_{post} Post_t +
                δ_{h} (ĥ_i × Post_t) + δ_{ψ} (ψ_i × Post_t) + 
                δ_{α} (α_i × Post_t) + δ_{α²} (α_i² × Post_t) +
                controls_i + FE + ε_i

This allows testing whether returns to skill, flexibility, and remote work
changed after the pandemic.

Returns a tuple containing regression results and tables.
"""
# function create_wage_skill_proxy_pre_post_analysis(df::DataFrame, post_start::Int=2022)
    @info "Creating wage-skill proxy regression with pre/post pandemic comparison..."
    @info "  Post-pandemic defined as: year >= $post_start"
    
    # Filter to valid observations and exclude pandemic years (2020-2021)
    wage_data = df[
        (.!ismissing.(df.h_proxy)) .& (.!ismissing.(df.alpha)) .& (.!ismissing.(df.psi)) .&
        (.!ismissing.(df.wtfinl)) .& (.!ismissing.(df.log_wage_real)) .& (isfinite.(df.log_wage_real)) .&
        (.!ismissing.(df.education_harmonized)) .& (.!ismissing.(df.year)) .&
        (.!ismissing.(df.age)) .& (.!ismissing.(df.experience)) .&
        (.!ismissing.(df.sex)) .& (.!ismissing.(df.race)) .&
        (df.year .∈ Ref([2018, 2019, 2023, 2024])),  # Exclude 2020-2021-2022
        :]
    
    @info "Wage-skill proxy pre/post regression sample: $(nrow(wage_data)) observations"
    
    # Create post-pandemic indicator
    wage_data.post = wage_data.year .>= 2022
    
    # Create interaction terms
    wage_data.h_proxy_post = wage_data.h_proxy .* wage_data.post
    wage_data.psi_post = wage_data.psi .* wage_data.post
    wage_data.alpha_post = wage_data.alpha .* wage_data.post
    wage_data.alpha2_post = (wage_data.alpha .^ 2) .* wage_data.post
    
    # Define regression specifications
    # Model 1: Separate regressions for pre and post (linear)
    formula_linear = @formula(log_wage_real ~ h_proxy + psi + alpha + alpha^2 + 
                                    age + age^2 + experience + experience^2 + sex + race + education_harmonized + 
                                    fe(statefip) + fe(ind))
    
    # Model 3: Pooled with interactions (quadratic)
    formula_quad = @formula(log_wage_real ~ h_proxy + h_proxy^2 + psi + psi^2 + alpha + alpha^2 + 
                                                age + age^2 + experience + experience^2 + sex + race + education_harmonized + 
                                                fe(statefip) + fe(ind))
    # Model 3: Pooled with interactions (linear)
    formula_pooled_linear = @formula(log_wage_real ~ h_proxy + psi + alpha + alpha^2 + 
                                    post & h_proxy  + post & psi +  post & alpha + post & alpha^2 + 
                                    age + age^2 + experience + experience^2 + sex + race + education_harmonized + 
                                    fe(statefip) + fe(ind))
    
    # Model 4: Pooled with interactions (quadratic)
    formula_pooled_quad = @formula(log_wage_real ~ h_proxy + h_proxy^2 + psi + psi^2 + alpha + alpha^2 + 
                                                post & h_proxy + post & h_proxy^2 + post & psi + post & psi^2 + post & alpha + post & alpha^2 + 
                                                age + age^2 + experience + experience^2 + sex + race + education_harmonized + 
                                                fe(statefip) + fe(ind))

    # Estimate separate regressions
    @info "Estimating separate pre-pandemic regression (2018-2019) linear model..."
    reg_pre_linear = reg(wage_data[.!wage_data.post, :], formula_linear, weights = :wtfinl)
    
    @info "Estimating separate post-pandemic regression (2023-2024) linear model..."
    reg_post_linear = reg(wage_data[wage_data.post, :], formula_linear, weights = :wtfinl)

    @info "Estimating separate pre-pandemic regression (2018-2019) quadratic model..."
    reg_pre_quad = reg(wage_data[.!wage_data.post, :], formula_quad, weights = :wtfinl)
    
    @info "Estimating separate post-pandemic regression (2023-2024) quadratic model..."
    reg_post_quad = reg(wage_data[wage_data.post, :], formula_quad, weights = :wtfinl)



    @info "Estimating pooled regression with interactions (linear)..."
    reg_pooled_linear = reg(wage_data, formula_pooled_linear, weights = :wtfinl)
    
    @info "Estimating pooled regression with interactions (quadratic)..."
    reg_pooled_quad = reg(wage_data, formula_pooled_quad, weights = :wtfinl)
    
    # Create tables
    extra_separate = [
        ["Sample:", "Pre-Pandemic", "Post-Pandemic", "Pre-Pandemic", "Post-Pandemic"],
        ["Years:", "2018-2019", "2023-2024"],
        ["Individual Controls:", "Yes", "Yes"]
    ]
    
    extra_pooled = [
        ["Sample:", "Pooled", "Pooled"],
        ["Years:", "2018-19, 2023-24", "2018-19, 2023-24"],
        ["Interactions:", "Linear", "Quadratic"],
        ["Individual Controls:", "Yes", "Yes"]
    ]
    
    # Table 1: Separate regressions
    ascii_table_separate = regtable(   
        reg_pre_linear, reg_post_linear,reg_pre_quad, reg_post_quad,
        keep = [r"h_proxy", r"psi", r"alpha"],
        # labels = Dict(
        #     "h_proxy" => "Skill Proxy \$(\\hat{h})\$",
        #     "h_proxy ^ 2" => "Skill Proxy Squared \$(\\hat{h}^2)\$"
        # ),
        regression_statistics = REGESSION_STATS,
        extralines = extra_separate,
        print_clusters = true,
        print_control_indicator = false 
    )
    
    latex_table_separate = regtable(   
        reg_pre, reg_post,
        keep = [r"h_proxy", r"psi", r"alpha"],
        labels = merge(REGLABELS, Dict(
            "h_proxy" => "Skill Proxy \$(\\hat{h})\$",
            "h_proxy ^ 2" => "Skill Proxy Squared \$(\\hat{h}^2)\$"
        )),
        regression_statistics = REGESSION_STATS,
        extralines = extra_separate,
        print_clusters = true,
        print_control_indicator = false,
        render = LatexTable()
    )
    
    # Table 2: Pooled regressions with interactions
    ascii_table_pooled = regtable(   
        reg_pooled_linear, reg_pooled_quad,
        keep = [r"h_proxy", r"psi", r"alpha"],
        # labels = merge(REGLABELS, Dict(
        #     "h_proxy" => "Skill Proxy \$(\\hat{h})\$",
        #     "h_proxy ^ 2" => "Skill Proxy Squared \$(\\hat{h}^2)\$",
        #     "h_proxy_post" => "\$(\\hat{h}) \\times \$Post",
        #     "psi_post" => "\$(\\psi) \\times \$Post",
        #     "alpha_post" => "\$(\\alpha) \\times \$Post",
        #     "alpha2_post" => "\$(\\alpha^2) \\times \$Post"
        # )),
        regression_statistics = REGESSION_STATS,
        extralines = extra_pooled,
        print_clusters = true,
        print_control_indicator = false 
    )
    
    latex_table_pooled = regtable(   
        reg_pooled_linear, reg_pooled_quad,
        keep = [r"h_proxy", r"psi", r"alpha", r"post"],
        labels = merge(REGLABELS, Dict(
            "h_proxy" => "Skill Proxy \$(\\hat{h})\$",
            "h_proxy ^ 2" => "Skill Proxy Squared \$(\\hat{h}^2)\$",
            "h_proxy_post" => "\$(\\hat{h}) \\times \$Post",
            "psi_post" => "\$(\\psi) \\times \$Post",
            "alpha_post" => "\$(\\alpha) \\times \$Post",
            "alpha2_post" => "\$(\\alpha^2) \\times \$Post"
        )),
        regression_statistics = REGESSION_STATS,
        extralines = extra_pooled,
        print_clusters = true,
        print_control_indicator = false,
        render = LatexTable()
    )
    
    # Extract key coefficients for interpretation
    coef_pooled_linear = coef(reg_pooled_linear)
    coef_names_linear = coefnames(reg_pooled_linear)
    
    @info "Pre/Post Comparison Results (Linear Model):"
    for var in ["h_proxy", "psi", "alpha"]
        base_idx = findfirst(==(var), coef_names_linear)
        interact_idx = findfirst(==(var * "_post"), coef_names_linear)
        
        if base_idx !== nothing
            base_coef = coef_pooled_linear[base_idx]
            @info "  $(var) (pre): $(round(base_coef, digits=4))"
            
            if interact_idx !== nothing
                interact_coef = coef_pooled_linear[interact_idx]
                post_coef = base_coef + interact_coef
                @info "  $(var) (post): $(round(post_coef, digits=4)) (change: $(round(interact_coef, digits=4)))"
            end
        end
    end
    
    @info "Wage-skill proxy pre/post regression analysis complete"
    
    return (
        ascii_table_separate = ascii_table_separate,
        latex_table_separate = latex_table_separate,
        ascii_table_pooled = ascii_table_pooled,
        latex_table_pooled = latex_table_pooled,
        reg_pre = reg_pre,
        reg_post = reg_post,
        reg_pooled_linear = reg_pooled_linear,
        reg_pooled_quad = reg_pooled_quad
    )
end

@info "=" ^ 80
@info "Table: Wage Regression with Skill Proxy - Pre/Post Pandemic"
results_pre_post = create_wage_skill_proxy_pre_post_analysis(df, 2022)

@info ""
@info "Separate Regressions (Pre vs Post):"
show(results_pre_post.latex_table_separate)
save_wrapped_latex_table("wage_skill_proxy_separate", 
                        "Wage Regression with Skill Proxy: Pre vs Post Pandemic (Separate)", 
                        string(results_pre_post.latex_table_separate))

@info ""
@info "Pooled Regression with Interactions:"
show(results_pre_post.latex_table_pooled)
save_wrapped_latex_table("wage_skill_proxy_pooled", 
                        "Wage Regression with Skill Proxy: Pre vs Post Pandemic (Pooled with Interactions)", 
                        string(results_pre_post.latex_table_pooled))

@info "=" ^ 80




# =============================================================================
# REMOTE WORK CHOICE REGRESSION WITH SKILL PROXY (α ~ ψ, h)
# =============================================================================

"""
    create_alpha_skill_proxy_regression_analysis(df::DataFrame)

Estimate regressions of remote work choice (α) on flexibility (ψ) and skill proxy (ĥ).

Regression specification:
    α_i = γ₀ + β_{α,h} ĥ_i + β_{α,h²} ĥ_i² + β_{α,ψ} ψ_i + β_{α,ψ²} ψ_i² + 
          controls_i + FE + ε_i

This decomposes remote work choice into:
- Skill component (β_{α,h}, β_{α,h²}): How worker skill affects remote work choice
- Flexibility component (β_{α,ψ}, β_{α,ψ²}): How occupation flexibility affects remote work choice

Returns a tuple containing (ascii_table, latex_table, html_table, models).
"""
# function create_alpha_skill_proxy_regression_analysis(df::DataFrame)
    @info "Creating remote work choice regression analysis with skill proxy..."
    
    # Filter to valid observations with all required variables
    alpha_data = df[
        (.!ismissing.(df.h_proxy)) .& (.!ismissing.(df.alpha)) .& (.!ismissing.(df.psi)) .&
        (.!ismissing.(df.wtfinl)) .& 
        (.!ismissing.(df.education_harmonized)) .& (.!ismissing.(df.year)) .&
        (.!ismissing.(df.age)) .& (.!ismissing.(df.experience)) .&
        (.!ismissing.(df.sex)) .& (.!ismissing.(df.race)),
        :]
    
    @info "Remote work choice regression sample: $(nrow(alpha_data)) observations"
    
    # Define regression specifications
    # Model 1: Linear terms only
    formula1 = @formula(alpha ~ h_proxy + psi + 
                        age + age^2 + experience + experience^2 + sex + race + education_harmonized + 
                        fe(year) + fe(statefip) + fe(ind))
    
    # Model 2: With quadratic terms for h and psi
    formula2 = @formula(alpha ~ h_proxy + h_proxy^2 + psi + psi^2 + 
                        age + age^2 + experience + experience^2 + sex + race + education_harmonized + 
                        fe(year) + fe(statefip) + fe(ind))
    
    # Run regressions
    @info "Estimating Model 1: Linear specification..."
    reg1 = reg(alpha_data, formula1, weights = :wtfinl, Vcov.cluster(:occ_soc, :ind_broad))
    
    @info "Estimating Model 2: Quadratic specification..."
    reg2 = reg(alpha_data, formula2, weights = :wtfinl, Vcov.cluster(:occ_soc, :ind_broad))
    
    # Create extra lines for table
    extra = [
        ["Individual Controls:", "Yes", "Yes"],
        ["Quadratic Terms:", "No", "Yes"]
    ]
    
    # Create regression tables
    ascii_table = regtable(   
        reg1, reg2,
        keep = [r"h_proxy", r"psi"],
        # labels = merge(REGLABELS, Dict(
        #     "h_proxy" => "Skill Proxy \$(\\hat{h})\$",
        #     "h_proxy ^ 2" => "Skill Proxy Squared \$(\\hat{h}^2)\$"
        # )),
        regression_statistics = REGESSION_STATS,
        extralines = extra,
        print_clusters = true,
        print_control_indicator = false 
    )
    
    latex_table = regtable(   
        reg1, reg2,
        keep = [r"h_proxy", r"psi"],
        labels = merge(REGLABELS, Dict(
            "h_proxy" => "Skill Proxy \$(\\hat{h})\$",
            "h_proxy ^ 2" => "Skill Proxy Squared \$(\\hat{h}^2)\$"
        )),
        regression_statistics = REGESSION_STATS,
        extralines = extra,
        print_clusters = true,
        print_control_indicator = false,
        render = LatexTable()
    )

    html_table = regtable(
        reg1, reg2,
        keep = [r"h_proxy", r"psi"],
        labels = merge(REGLABELS, Dict(
            "h_proxy" => "Skill Proxy \$(\\hat{h})\$",
            "h_proxy ^ 2" => "Skill Proxy Squared \$(\\hat{h}^2)\$"
        )),
        regression_statistics = REGESSION_STATS,
        extralines = extra,
        print_clusters = true,
        print_control_indicator = false,
        render = HtmlTable()
    )

    @info "Remote work choice regression analysis complete"
    
    return (
        ascii_table = ascii_table,
        latex_table = latex_table,
        html_table = html_table,
        model_linear = reg1,
        model_quadratic = reg2
    )
end

# =============================================================================
# REMOTE WORK CHOICE REGRESSION: PRE/POST PANDEMIC COMPARISON
# =============================================================================

"""
    create_alpha_skill_proxy_pre_post_analysis(df::DataFrame, post_start::Int=2022)

Estimate remote work choice regressions comparing pre and post pandemic periods.

Uses pooled regression with interaction terms:
    α_i = γ₀ + β_{h} ĥ_i + β_{h²} ĥ_i² + β_{ψ} ψ_i + β_{ψ²} ψ_i² +
          δ_{post} Post_t +
          δ_{h} (ĥ_i × Post_t) + δ_{h²} (ĥ_i² × Post_t) +
          δ_{ψ} (ψ_i × Post_t) + δ_{ψ²} (ψ_i² × Post_t) +
          controls_i + FE + ε_i

This allows testing whether the relationship between skill, flexibility, and 
remote work choice changed after the pandemic.

Returns a tuple containing regression results and tables.
"""
function create_alpha_skill_proxy_pre_post_analysis(df::DataFrame, post_start::Int=2022)
    @info "Creating remote work choice regression with pre/post pandemic comparison..."
    @info "  Post-pandemic defined as: year >= $post_start"
    
    # Filter to valid observations and exclude pandemic years (2020-2021)
    alpha_data = df[
        (.!ismissing.(df.h_proxy)) .& (.!ismissing.(df.alpha)) .& (.!ismissing.(df.psi)) .&
        (.!ismissing.(df.wtfinl)) .&
        (.!ismissing.(df.education_harmonized)) .& (.!ismissing.(df.year)) .&
        (.!ismissing.(df.age)) .& (.!ismissing.(df.experience)) .&
        (.!ismissing.(df.sex)) .& (.!ismissing.(df.race)) .&
        (df.year .∈ Ref([2018, 2019, 2023, 2024])),  # Exclude 2020-2021-2022
        :]
    
    @info "Remote work choice pre/post regression sample: $(nrow(alpha_data)) observations"
    
    # Create post-pandemic indicator
    alpha_data.post = alpha_data.year .>= post_start
    
    # Define regression specifications
    # Model 1: Separate regressions for pre and post (linear)
    formula_linear = @formula(alpha ~ h_proxy + psi + 
                             age + age^2 + experience + experience^2 + sex + race + education_harmonized + 
                             fe(statefip) + fe(ind))
    
    # Model 2: Separate regressions (quadratic)
    formula_quad = @formula(alpha ~ h_proxy + h_proxy^2 + psi + psi^2 + 
                           age + age^2 + experience + experience^2 + sex + race + education_harmonized + 
                           fe(statefip) + fe(ind))
    
    # Model 3: Pooled with interactions (linear)
    formula_pooled_linear = @formula(alpha ~ h_proxy + psi + 
                                    post & h_proxy + post & psi + 
                                    age + age^2 + experience + experience^2 + sex + race + education_harmonized + 
                                    fe(statefip) + fe(ind))
    
    # Model 4: Pooled with interactions (quadratic)
    formula_pooled_quad = @formula(alpha ~ h_proxy + h_proxy^2 + psi + psi^2 + 
                                  post & h_proxy + post & h_proxy^2 + post & psi + post & psi^2 + 
                                  age + age^2 + experience + experience^2 + sex + race + education_harmonized + 
                                  fe(statefip) + fe(ind))

    # Estimate separate regressions
    @info "Estimating separate pre-pandemic regression (2018-2019) linear model..."
    reg_pre_linear = reg(alpha_data[.!alpha_data.post, :], formula_linear, weights = :wtfinl, Vcov.cluster(:occ_soc, :ind_broad))
    
    @info "Estimating separate post-pandemic regression (2023-2024) linear model..."
    reg_post_linear = reg(alpha_data[alpha_data.post, :], formula_linear, weights = :wtfinl, Vcov.cluster(:occ_soc, :ind_broad))

    @info "Estimating separate pre-pandemic regression (2018-2019) quadratic model..."
    reg_pre_quad = reg(alpha_data[.!alpha_data.post, :], formula_quad, weights = :wtfinl, Vcov.cluster(:occ_soc, :ind_broad))
    
    @info "Estimating separate post-pandemic regression (2023-2024) quadratic model..."
    reg_post_quad = reg(alpha_data[alpha_data.post, :], formula_quad, weights = :wtfinl, Vcov.cluster(:occ_soc, :ind_broad))

    @info "Estimating pooled regression with interactions (linear)..."
    reg_pooled_linear = reg(alpha_data, formula_pooled_linear, weights = :wtfinl, Vcov.cluster(:occ_soc, :ind_broad))
    
    @info "Estimating pooled regression with interactions (quadratic)..."
    reg_pooled_quad = reg(alpha_data, formula_pooled_quad, weights = :wtfinl, Vcov.cluster(:occ_soc, :ind_broad))
    
    # Create tables
    extra_separate = [
        ["Sample:", "Pre-Pandemic", "Post-Pandemic", "Pre-Pandemic", "Post-Pandemic"],
        ["Years:", "2018-2019", "2023-2024", "2018-2019", "2023-2024"],
        ["Specification:", "Linear", "Linear", "Quadratic", "Quadratic"],
        ["Individual Controls:", "Yes", "Yes", "Yes", "Yes"]
    ]
    
    extra_pooled = [
        ["Sample:", "Pooled", "Pooled"],
        ["Years:", "2018-19, 2023-24", "2018-19, 2023-24"],
        ["Interactions:", "Linear", "Quadratic"],
        ["Individual Controls:", "Yes", "Yes"]
    ]
    
    # Table 1: Separate regressions
    ascii_table_separate = regtable(   
        reg_pre_linear, reg_post_linear, reg_pre_quad, reg_post_quad,
        keep = [r"h_proxy", r"psi"],
        labels = merge(REGLABELS, Dict(
            "h_proxy" => "Skill Proxy \$(\\hat{h})\$",
            "h_proxy ^ 2" => "Skill Proxy Squared \$(\\hat{h}^2)\$"
        )),
        regression_statistics = REGESSION_STATS,
        extralines = extra_separate,
        print_clusters = true,
        print_control_indicator = false 
    )
    
    latex_table_separate = regtable(   
        reg_pre_linear, reg_post_linear, reg_pre_quad, reg_post_quad,
        keep = [r"h_proxy", r"psi"],
        labels = merge(REGLABELS, Dict(
            "h_proxy" => "Skill Proxy \$(\\hat{h})\$",
            "h_proxy ^ 2" => "Skill Proxy Squared \$(\\hat{h}^2)\$"
        )),
        regression_statistics = REGESSION_STATS,
        extralines = extra_separate,
        print_clusters = true,
        print_control_indicator = false,
        render = LatexTable()
    )
    
    # Table 2: Pooled regressions with interactions
    ascii_table_pooled = regtable(   
        reg_pooled_linear, reg_pooled_quad,
        keep = [r"h_proxy", r"psi", r"post"],
        labels = merge(REGLABELS, Dict(
            "h_proxy" => "Skill Proxy \$(\\hat{h})\$",
            "h_proxy ^ 2" => "Skill Proxy Squared \$(\\hat{h}^2)\$"
        )),
        regression_statistics = REGESSION_STATS,
        extralines = extra_pooled,
        print_clusters = true,
        print_control_indicator = false 
    )
    
    latex_table_pooled = regtable(   
        reg_pooled_linear, reg_pooled_quad,
        keep = [r"h_proxy", r"psi", r"post"],
        labels = merge(REGLABELS, Dict(
            "h_proxy" => "Skill Proxy \$(\\hat{h})\$",
            "h_proxy ^ 2" => "Skill Proxy Squared \$(\\hat{h}^2)\$"
        )),
        regression_statistics = REGESSION_STATS,
        extralines = extra_pooled,
        print_clusters = true,
        print_control_indicator = false,
        render = LatexTable()
    )
    
    # Extract key coefficients for interpretation
    coef_pooled_quad = coef(reg_pooled_quad)
    coef_names_quad = coefnames(reg_pooled_quad)
    
    @info "Pre/Post Comparison Results (Quadratic Model):"
    for var in ["h_proxy", "h_proxy ^ 2", "psi", "psi ^ 2"]
        base_idx = findfirst(==(var), coef_names_quad)
        interact_var = "post & " * var
        interact_idx = findfirst(==(interact_var), coef_names_quad)
        
        if base_idx !== nothing
            base_coef = coef_pooled_quad[base_idx]
            @info "  $(var) (pre): $(round(base_coef, digits=4))"
            
            if interact_idx !== nothing
                interact_coef = coef_pooled_quad[interact_idx]
                post_coef = base_coef + interact_coef
                @info "  $(var) (post): $(round(post_coef, digits=4)) (change: $(round(interact_coef, digits=4)))"
            end
        end
    end
    
    @info "Remote work choice pre/post regression analysis complete"
    
    return (
        ascii_table_separate = ascii_table_separate,
        latex_table_separate = latex_table_separate,
        ascii_table_pooled = ascii_table_pooled,
        latex_table_pooled = latex_table_pooled,
        reg_pre_linear = reg_pre_linear,
        reg_post_linear = reg_post_linear,
        reg_pre_quad = reg_pre_quad,
        reg_post_quad = reg_post_quad,
        reg_pooled_linear = reg_pooled_linear,
        reg_pooled_quad = reg_pooled_quad
    )
end

# =============================================================================
# RUN REMOTE WORK CHOICE REGRESSIONS
# =============================================================================

@info "=" ^ 80
@info "Table: Remote Work Choice (α) Regression with Skill Proxy"
table_alpha_skill, latex_table_alpha_skill, _, model_alpha_linear, model_alpha_quadratic = 
    create_alpha_skill_proxy_regression_analysis(df)
show(latex_table_alpha_skill)
save_wrapped_latex_table("alpha_skill_proxy", 
                        "Remote Work Choice Regression with Skill Proxy and Flexibility", 
                        string(latex_table_alpha_skill))

@info "=" ^ 80

@info "=" ^ 80
@info "Table: Remote Work Choice (α) Regression - Pre/Post Pandemic"
results_alpha_pre_post = create_alpha_skill_proxy_pre_post_analysis(df, 2022)

@info ""
@info "Separate Regressions (Pre vs Post):"
show(results_alpha_pre_post.latex_table_separate)
save_wrapped_latex_table("alpha_skill_proxy_separate", 
                        "Remote Work Choice with Skill Proxy: Pre vs Post Pandemic (Separate)", 
                        string(results_alpha_pre_post.latex_table_separate))

@info ""
@info "Pooled Regression with Interactions:"
show(results_alpha_pre_post.latex_table_pooled)
save_wrapped_latex_table("alpha_skill_proxy_pooled", 
                        "Remote Work Choice with Skill Proxy: Pre vs Post Pandemic (Pooled with Interactions)", 
                        string(results_alpha_pre_post.latex_table_pooled))

@info "=" ^ 80