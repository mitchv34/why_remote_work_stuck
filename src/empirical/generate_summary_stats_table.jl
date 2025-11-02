#!/usr/bin/env julia
# =============================================================================
# generate_summary_stats_table.jl
#
# Purpose: Generate summary statistics table comparing 2019 vs 2024
# Output:  LaTeX table for manuscript
# =============================================================================

using DataFrames
using CSV
using Statistics
using StatsBase
using Printf

# -----------------------------------------------------------------------------
# Helper Functions
# -----------------------------------------------------------------------------

"""Compute weighted mean"""
function wmean(values, weights)
    valid = .!ismissing.(values) .& .!ismissing.(weights) .& isfinite.(values) .& (weights .> 0)
    if sum(valid) == 0
        return missing
    end
    return sum(values[valid] .* weights[valid]) / sum(weights[valid])
end

"""Compute weighted standard deviation"""
function wstd(values, weights)
    valid = .!ismissing.(values) .& .!ismissing.(weights) .& isfinite.(values) .& (weights .> 0)
    if sum(valid) == 0
        return missing
    end
    
    w = weights[valid]
    v = values[valid]
    
    # Weighted mean
    mu = sum(v .* w) / sum(w)
    
    # Weighted variance
    variance = sum(w .* (v .- mu).^2) / sum(w)
    
    return sqrt(variance)
end

"""Compute weighted share for categorical variable"""
function wshare(values, weights, target_values)
    valid = .!ismissing.(values) .& .!ismissing.(weights) .& (weights .> 0)
    if sum(valid) == 0
        return missing
    end
    
    mask = in.(values[valid], Ref(target_values))
    return sum(weights[valid][mask]) / sum(weights[valid])
end

# -----------------------------------------------------------------------------
# Main Function
# -----------------------------------------------------------------------------

function generate_summary_stats_table()
    println("\n" * "="^80)
    println("GENERATING SUMMARY STATISTICS TABLE (2019 vs 2024)")
    println("="^80)
    
    # Load data
    data_path = "/project/high_tech_ind/why_remote_work_stuck/data/processed/cps/cps__imputed_alpha_wage_present_reweighted.csv"
    println("\n📂 Loading data from: $data_path")
    
    df = CSV.read(data_path, DataFrame)
    println("   ✅ Loaded $(nrow(df)) observations")
    
    # Filter to 2019 and 2024, employed (NO AGE FILTER to match data_moments_lean.jl)
    df_filtered = filter(row -> 
        row.YEAR in [2019, 2024] &&
        !ismissing(row.WTFINL) &&
        row.WTFINL > 0 &&
        !ismissing(row.ALPHA) &&
        !ismissing(row.psi),
        df
    )
    
    println("   ✅ Filtered to $(nrow(df_filtered)) observations (2019 & 2024, all ages)")
    
    # Split by year
    df_2019 = filter(row -> row.YEAR == 2019, df_filtered)
    df_2024 = filter(row -> row.YEAR == 2024, df_filtered)
    
    println("\n📊 Sample sizes:")
    println("   2019: $(nrow(df_2019)) observations")
    println("   2024: $(nrow(df_2024)) observations")
    
    # Count unique occupations
    n_occ_2019 = length(unique(skipmissing(df_2019.occ_soc)))
    n_occ_2024 = length(unique(skipmissing(df_2024.occ_soc)))
    
    println("   2019: $n_occ_2019 unique occupations")
    println("   2024: $n_occ_2024 unique occupations")
    
    # -----------------------------------------------------------------------------
    # Compute statistics
    # -----------------------------------------------------------------------------
    
    stats = Dict()
    
    # Remote work share (alpha)
    stats["alpha_2019_mean"] = wmean(df_2019.ALPHA, df_2019.WTFINL)
    stats["alpha_2019_sd"] = wstd(df_2019.ALPHA, df_2019.WTFINL)
    stats["alpha_2024_mean"] = wmean(df_2024.ALPHA, df_2024.WTFINL)
    stats["alpha_2024_sd"] = wstd(df_2024.ALPHA, df_2024.WTFINL)
    
    # Teleworkability (psi)
    stats["psi_2019_mean"] = wmean(df_2019.psi, df_2019.WTFINL)
    stats["psi_2019_sd"] = wstd(df_2019.psi, df_2019.WTFINL)
    stats["psi_2024_mean"] = wmean(df_2024.psi, df_2024.WTFINL)
    stats["psi_2024_sd"] = wstd(df_2024.psi, df_2024.WTFINL)
    
    # Real hourly wage
    stats["wage_2019_mean"] = wmean(df_2019.WAGE_REAL, df_2019.WTFINL)
    stats["wage_2019_sd"] = wstd(df_2019.WAGE_REAL, df_2019.WTFINL)
    stats["wage_2024_mean"] = wmean(df_2024.WAGE_REAL, df_2024.WTFINL)
    stats["wage_2024_sd"] = wstd(df_2024.WAGE_REAL, df_2024.WTFINL)
    
    # Age
    stats["age_2019_mean"] = wmean(df_2019.age_harmonized, df_2019.WTFINL)
    stats["age_2019_sd"] = wstd(df_2019.age_harmonized, df_2019.WTFINL)
    stats["age_2024_mean"] = wmean(df_2024.age_harmonized, df_2024.WTFINL)
    stats["age_2024_sd"] = wstd(df_2024.age_harmonized, df_2024.WTFINL)
    
    # Share male
    stats["male_2019"] = wshare(df_2019.sex_harmonized, df_2019.WTFINL, ["male"])
    stats["male_2024"] = wshare(df_2024.sex_harmonized, df_2024.WTFINL, ["male"])
    
    # Education shares
    stats["hs_2019"] = wshare(df_2019.education_harmonized, df_2019.WTFINL, 
                              ["hs_dropout", "hs_graduate"])
    stats["hs_2024"] = wshare(df_2024.education_harmonized, df_2024.WTFINL, 
                              ["hs_dropout", "hs_graduate"])
    
    stats["some_college_2019"] = wshare(df_2019.education_harmonized, df_2019.WTFINL, 
                                        ["college_sub_ba"])
    stats["some_college_2024"] = wshare(df_2024.education_harmonized, df_2024.WTFINL, 
                                        ["college_sub_ba"])
    
    stats["bachelor_2019"] = wshare(df_2019.education_harmonized, df_2019.WTFINL, 
                                    ["bachelors"])
    stats["bachelor_2024"] = wshare(df_2024.education_harmonized, df_2024.WTFINL, 
                                    ["bachelors"])
    
    stats["grad_2019"] = wshare(df_2019.education_harmonized, df_2019.WTFINL, 
                                ["post-graduate"])
    stats["grad_2024"] = wshare(df_2024.education_harmonized, df_2024.WTFINL, 
                                ["post-graduate"])
    
    # Sample sizes
    stats["n_2019"] = nrow(df_2019)
    stats["n_2024"] = nrow(df_2024)
    stats["n_occ_2019"] = n_occ_2019
    stats["n_occ_2024"] = n_occ_2024
    
    # -----------------------------------------------------------------------------
    # Generate LaTeX table
    # -----------------------------------------------------------------------------
    
    println("\n📝 Generating LaTeX table...")
    
    output_path = "/project/high_tech_ind/why_remote_work_stuck/manuscript/tables/summary_stats.tex"
    
    open(output_path, "w") do io
        write(io, "\\begin{table}[htbp]\n")
        write(io, "\\centering\n")
        write(io, "\\caption{Summary Statistics: CPS Sample}\n")
        write(io, "\\label{tab:summary-stats}\n")
        write(io, "\\begin{tabular}{lccccc}\n")
        write(io, "\\toprule\n")
        write(io, "& \\multicolumn{2}{c}{2019} & \\multicolumn{2}{c}{2024} & \\\\\n")
        write(io, "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5}\n")
        write(io, "Variable & Mean & (SD) & Mean & (SD) & Change \\\\\n")
        write(io, "\\midrule\n")
        write(io, "\\multicolumn{6}{l}{\\textit{Panel A: Remote Work and Wages}} \\\\\n")
        
        # Alpha
        write(io, @sprintf("Remote Work Share (\$\\alpha\$) & %.3f & (%.3f) & %.3f & (%.3f) & %+.3f \\\\\n",
            stats["alpha_2019_mean"], stats["alpha_2019_sd"],
            stats["alpha_2024_mean"], stats["alpha_2024_sd"],
            stats["alpha_2024_mean"] - stats["alpha_2019_mean"]))
        
        # Psi
        write(io, @sprintf("Teleworkability (\$\\psi\$) & %.3f & (%.3f) & %.3f & (%.3f) & %+.3f \\\\\n",
            stats["psi_2019_mean"], stats["psi_2019_sd"],
            stats["psi_2024_mean"], stats["psi_2024_sd"],
            stats["psi_2024_mean"] - stats["psi_2019_mean"]))
        
        # Wage
        write(io, @sprintf("Real Hourly Wage (\\\$) & %.2f & (%.2f) & %.2f & (%.2f) & %+.2f \\\\\n",
            stats["wage_2019_mean"], stats["wage_2019_sd"],
            stats["wage_2024_mean"], stats["wage_2024_sd"],
            stats["wage_2024_mean"] - stats["wage_2019_mean"]))
        
        write(io, "\\midrule\n")
        write(io, "\\multicolumn{6}{l}{\\textit{Panel B: Demographics}} \\\\\n")
        
        # Age
        write(io, @sprintf("Age & %.1f & (%.1f) & %.1f & (%.1f) & %+.1f \\\\\n",
            stats["age_2019_mean"], stats["age_2019_sd"],
            stats["age_2024_mean"], stats["age_2024_sd"],
            stats["age_2024_mean"] - stats["age_2019_mean"]))
        
        # Male
        write(io, @sprintf("Share Male & %.3f & & %.3f & & %+.3f \\\\\n",
            stats["male_2019"], stats["male_2024"],
            stats["male_2024"] - stats["male_2019"]))
        
        write(io, "\\midrule\n")
        write(io, "\\multicolumn{6}{l}{\\textit{Panel C: Education}} \\\\\n")
        
        # Education
        write(io, @sprintf("High School or Less & %.3f & & %.3f & & %+.3f \\\\\n",
            stats["hs_2019"], stats["hs_2024"],
            stats["hs_2024"] - stats["hs_2019"]))
        
        write(io, @sprintf("Some College & %.3f & & %.3f & & %+.3f \\\\\n",
            stats["some_college_2019"], stats["some_college_2024"],
            stats["some_college_2024"] - stats["some_college_2019"]))
        
        write(io, @sprintf("Bachelor's Degree & %.3f & & %.3f & & %+.3f \\\\\n",
            stats["bachelor_2019"], stats["bachelor_2024"],
            stats["bachelor_2024"] - stats["bachelor_2019"]))
        
        write(io, @sprintf("Graduate Degree & %.3f & & %.3f & & %+.3f \\\\\n",
            stats["grad_2019"], stats["grad_2024"],
            stats["grad_2024"] - stats["grad_2019"]))
        
        write(io, "\\midrule\n")
        write(io, "\\multicolumn{6}{l}{\\textit{Panel D: Sample Characteristics}} \\\\\n")
        
        # Sample size
        write(io, @sprintf("Observations & \\multicolumn{2}{c}{%s} & \\multicolumn{2}{c}{%s} & \\\\\n",
            replace(string(stats["n_2019"]), r"(?<=[0-9])(?=(?:[0-9]{3})+(?![0-9]))" => ","),
            replace(string(stats["n_2024"]), r"(?<=[0-9])(?=(?:[0-9]{3})+(?![0-9]))" => ",")))
        
        write(io, @sprintf("Unique Occupations (SOC) & \\multicolumn{2}{c}{%d} & \\multicolumn{2}{c}{%d} & \\\\\n",
            stats["n_occ_2019"], stats["n_occ_2024"]))
        
        write(io, "\\bottomrule\n")
        write(io, "\\end{tabular}\n")
        write(io, "\\begin{minipage}{0.95\\textwidth}\n")
        write(io, "\\footnotesize\n")
        write(io, "\\textit{Notes:} Sample includes employed workers from the Current Population Survey.\n")
        write(io, "All statistics are weighted using CPS person weights (WTFINL). Remote work share (\$\\alpha\$)\n")
        write(io, "measures the fraction of work performed remotely. Teleworkability (\$\\psi\$) is a continuous\n")
        write(io, "index of occupational remote work potential. Real wages are adjusted to 2024 dollars using CPI.\n")
        write(io, "\\end{minipage}\n")
        write(io, "\\end{table}\n")
    end
    
    println("   ✅ LaTeX table saved to: $output_path")
    
    # Print summary
    println("\n" * "="^80)
    println("SUMMARY STATISTICS")
    println("="^80)
    println(@sprintf("%-40s %10s %10s %10s", "Variable", "2019", "2024", "Change"))
    println("-"^80)
    println(@sprintf("%-40s %10.3f %10.3f %+10.3f", "Remote Work Share (α)", 
        stats["alpha_2019_mean"], stats["alpha_2024_mean"], 
        stats["alpha_2024_mean"] - stats["alpha_2019_mean"]))
    println(@sprintf("%-40s %10.3f %10.3f %+10.3f", "Teleworkability (ψ)", 
        stats["psi_2019_mean"], stats["psi_2024_mean"], 
        stats["psi_2024_mean"] - stats["psi_2019_mean"]))
    println(@sprintf("%-40s %10.2f %10.2f %+10.2f", "Real Hourly Wage (\$)", 
        stats["wage_2019_mean"], stats["wage_2024_mean"], 
        stats["wage_2024_mean"] - stats["wage_2019_mean"]))
    println(@sprintf("%-40s %10.1f %10.1f %+10.1f", "Age", 
        stats["age_2019_mean"], stats["age_2024_mean"], 
        stats["age_2024_mean"] - stats["age_2019_mean"]))
    println(@sprintf("%-40s %10.3f %10.3f %+10.3f", "Share Male", 
        stats["male_2019"], stats["male_2024"], 
        stats["male_2024"] - stats["male_2019"]))
    println(@sprintf("%-40s %10s %10s", "Observations", 
        string(stats["n_2019"]), string(stats["n_2024"])))
    println(@sprintf("%-40s %10d %10d", "Unique Occupations", 
        stats["n_occ_2019"], stats["n_occ_2024"]))
    println("="^80)
    println("\n✅ Summary statistics table generation complete!\n")
    
    return stats
end

# Run the function
if abspath(PROGRAM_FILE) == @__FILE__
    generate_summary_stats_table()
end
