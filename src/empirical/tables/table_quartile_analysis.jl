# =============================================================================
# table_quartile_analysis.jl
#
# Purpose: Create quartile analysis tables (PSI distribution characteristics)
# Author:  Mitchell Valdes-Bobes
# Date:    2025-02-12
#
# Input: data/processed/empirical/analysis_ready_data.feather
# Output: tables/output/quartile_*.tex
# =============================================================================

using DataFrames
using Arrow
using Statistics
using StatsBase
using Printf

include("../figures/plotting_utils.jl")

"""
    compute_quartile_statistics(df)

Compute statistics by PSI quartile.
"""
function compute_quartile_statistics(df::DataFrame)
    @info "Computing quartile statistics..."
    
    # Compute weighted quartile cutoffs
    psi_clean = collect(skipmissing(df.psi))
    weights_clean = df.wtfinl[.!ismissing.(df.psi)]
    
    p25 = quantile(psi_clean, Weights(weights_clean), 0.25)
    p50 = quantile(psi_clean, Weights(weights_clean), 0.50)
    p75 = quantile(psi_clean, Weights(weights_clean), 0.75)
    
    @info "Quartile cutoffs: Q1=$p25, Q2=$p50, Q3=$p75"
    
    # Assign quartiles
    df_clean = filter(r -> !ismissing(r.psi), df)
    df_clean.quartile = map(df_clean.psi) do psi
        if psi <= p25
            1
        elseif psi <= p50
            2
        elseif psi <= p75
            3
        else
            4
        end
    end
    
    # Compute statistics by quartile
    results = combine(groupby(df_clean, :quartile)) do group
        w = group.wtfinl
        
        (
            # Sample
            n_obs = nrow(group),
            pct_sample = 100 * sum(w) / sum(df_clean.wtfinl),
            
            # PSI
            psi_mean = mean(group.psi, Weights(w)),
            psi_min = minimum(group.psi),
            psi_max = maximum(group.psi),
            
            # Wages
            wage_mean = mean(group.logwage, Weights(w)),
            wage_sd = std(group.logwage, Weights(w)),
            
            # Education (years)
            educ_mean = mean(group.years_educ, Weights(w)),
            pct_college = 100 * sum(w[group.educ_ba .| group.educ_graduate]) / sum(w),
            
            # Demographics
            pct_female = 100 * sum(w[group.sex_female]) / sum(w),
            age_mean = mean(group.age, Weights(w)),
            
            # Remote work
            pct_inperson = 100 * sum(w[group.is_inperson]) / sum(w),
            pct_hybrid = 100 * sum(w[group.is_hybrid]) / sum(w),
            pct_remote = 100 * sum(w[group.is_remote]) / sum(w),
            alpha_mean = mean(group.alpha, Weights(w))
        )
    end
    
    return results
end

"""
    create_quartile_table_latex(stats; output_path=nothing)

Create LaTeX table of quartile statistics.
"""
function create_quartile_table_latex(stats::DataFrame; output_path::Union{String,Nothing}=nothing)
    @info "Creating quartile table (LaTeX)..."
    
    # Build LaTeX table
    lines = String[]
    
    push!(lines, "\\begin{table}[htbp]")
    push!(lines, "\\centering")
    push!(lines, "\\caption{Worker Characteristics by Teleworkability Quartile}")
    push!(lines, "\\label{tab:quartile_analysis}")
    push!(lines, "\\begin{tabular}{lcccc}")
    push!(lines, "\\toprule")
    push!(lines, " & Q1 (Low) & Q2 & Q3 & Q4 (High) \\\\")
    push!(lines, "\\midrule")
    
    # Sample composition
    push!(lines, "\\multicolumn{5}{l}{\\textbf{Sample Composition}} \\\\")
    push!(lines, "N observations & " * join([format_with_commas(stats.n_obs[i]) for i in 1:4], " & ") * " \\\\")
    push!(lines, "\\% of sample & " * join([@sprintf("%.1f", stats.pct_sample[i]) for i in 1:4], " & ") * " \\\\")
    push!(lines, "\\addlinespace")
    
    # Teleworkability
    push!(lines, "\\multicolumn{5}{l}{\\textbf{Teleworkability (ψ)}} \\\\")
    push!(lines, "Mean & " * join([@sprintf("%.3f", stats.psi_mean[i]) for i in 1:4], " & ") * " \\\\")
    push!(lines, "Range & " * join(["$(format_number(stats.psi_min[i], digits=3))-$(format_number(stats.psi_max[i], digits=3))" for i in 1:4], " & ") * " \\\\")
    push!(lines, "\\addlinespace")
    
    # Wages
    push!(lines, "\\multicolumn{5}{l}{\\textbf{Wages}} \\\\")
    push!(lines, "Mean log wage & " * join([@sprintf("%.3f", stats.wage_mean[i]) for i in 1:4], " & ") * " \\\\")
    push!(lines, "SD log wage & " * join([@sprintf("%.3f", stats.wage_sd[i]) for i in 1:4], " & ") * " \\\\")
    push!(lines, "\\addlinespace")
    
    # Education
    push!(lines, "\\multicolumn{5}{l}{\\textbf{Education}} \\\\")
    push!(lines, "Mean years & " * join([@sprintf("%.1f", stats.educ_mean[i]) for i in 1:4], " & ") * " \\\\")
    push!(lines, "\\% College+ & " * join([@sprintf("%.1f", stats.pct_college[i]) for i in 1:4], " & ") * " \\\\")
    push!(lines, "\\addlinespace")
    
    # Demographics
    push!(lines, "\\multicolumn{5}{l}{\\textbf{Demographics}} \\\\")
    push!(lines, "\\% Female & " * join([@sprintf("%.1f", stats.pct_female[i]) for i in 1:4], " & ") * " \\\\")
    push!(lines, "Mean age & " * join([@sprintf("%.1f", stats.age_mean[i]) for i in 1:4], " & ") * " \\\\")
    push!(lines, "\\addlinespace")
    
    # Remote work
    push!(lines, "\\multicolumn{5}{l}{\\textbf{Work Arrangement}} \\\\")
    push!(lines, "\\% In-person & " * join([@sprintf("%.1f", stats.pct_inperson[i]) for i in 1:4], " & ") * " \\\\")
    push!(lines, "\\% Hybrid & " * join([@sprintf("%.1f", stats.pct_hybrid[i]) for i in 1:4], " & ") * " \\\\")
    push!(lines, "\\% Remote & " * join([@sprintf("%.1f", stats.pct_remote[i]) for i in 1:4], " & ") * " \\\\")
    push!(lines, "Mean α & " * join([@sprintf("%.3f", stats.alpha_mean[i]) for i in 1:4], " & ") * " \\\\")
    
    push!(lines, "\\bottomrule")
    push!(lines, "\\end{tabular}")
    push!(lines, "\\end{table}")
    
    table_text = join(lines, "\n")
    
    # Save if output path provided
    if !isnothing(output_path)
        mkpath(dirname(output_path))
        write(output_path, table_text)
        @info "Saved LaTeX table to: $output_path"
    end
    
    return table_text
end

"""
    create_summary_statistics_table(df; output_path=nothing)

Create summary statistics table for full sample.
"""
function create_summary_statistics_table(df::DataFrame; output_path::Union{String,Nothing}=nothing)
    @info "Creating summary statistics table..."
    
    w = df.wtfinl
    
    # Compute statistics
    vars = [
        ("Log real wage", df.logwage),
        ("Remote intensity (α)", df.alpha),
        ("Teleworkability (ψ)", df.psi),
        ("Years of education", df.years_educ),
        ("Age", df.age),
        ("Experience", df.experience)
    ]
    
    lines = String[]
    push!(lines, "\\begin{table}[htbp]")
    push!(lines, "\\centering")
    push!(lines, "\\caption{Summary Statistics}")
    push!(lines, "\\label{tab:summary_stats}")
    push!(lines, "\\begin{tabular}{lcccccc}")
    push!(lines, "\\toprule")
    push!(lines, "Variable & Mean & SD & P10 & P50 & P90 & N \\\\")
    push!(lines, "\\midrule")
    
    for (name, vals) in vars
        vals_clean = collect(skipmissing(vals))
        w_clean = w[.!ismissing.(vals)]
        
        m = mean(vals_clean, Weights(w_clean))
        s = std(vals_clean, Weights(w_clean))
        p10 = quantile(vals_clean, Weights(w_clean), 0.10)
        p50 = quantile(vals_clean, Weights(w_clean), 0.50)
        p90 = quantile(vals_clean, Weights(w_clean), 0.90)
        n = length(vals_clean)
        
        push!(lines, "$name & $(format_number(m)) & $(format_number(s)) & $(format_number(p10)) & $(format_number(p50)) & $(format_number(p90)) & $(format_with_commas(n)) \\\\")
    end
    
    push!(lines, "\\bottomrule")
    push!(lines, "\\end{tabular}")
    push!(lines, "\\end{table}")
    
    table_text = join(lines, "\n")
    
    if !isnothing(output_path)
        mkpath(dirname(output_path))
        write(output_path, table_text)
        @info "Saved LaTeX table to: $output_path"
    end
    
    return table_text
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
    
    @info "Creating tables..."
    
    # Summary statistics
    create_summary_statistics_table(df, 
        output_path=joinpath(TABLE_OUTPUT_DIR, "summary_statistics.tex"))
    
    # Quartile analysis
    quartile_stats = compute_quartile_statistics(df)
    create_quartile_table_latex(quartile_stats,
        output_path=joinpath(TABLE_OUTPUT_DIR, "quartile_analysis.tex"))
    
    @info "All tables created successfully!"
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
