# =============================================================================
# data_moments_testing.jl
#
# Purpose: Compute and print empirical moments from CPS data for:
#   1. Original ALPHA (2022-2024)
#   2. Imputed ALPHA (2018-2024)
# No saving, no SMM weighting, no simulated data generation.
# Author: Assistant (2025-08-30)
# =============================================================================

using DataFrames, CSV, Statistics, StatsBase, Printf

# Helper: Weighted quantile
function weighted_quantile(x, w, p)
    wx = [(xi, wi) for (xi, wi) in zip(x, w) if xi !== missing && wi !== missing && wi > 0 && isfinite(xi)]
    isempty(wx) && return missing
    xs, ws = first.(wx), last.(wx)
    wv = Weights(ws)
    return quantile(xs, wv, p)
end

# Helper: Weighted variance
function weighted_var(x, w)
    finite_indices = findall((!ismissing).(x) .& (!ismissing).(w) .& (w .> 0))
    length(finite_indices) <= 1 && return missing
    X, W = x[finite_indices], Weights(w[finite_indices])
    EX = mean(X, W)
    return mean((X .- EX).^2, W)
end

# Main function
function compute_and_print_moments(input_path::String, years::Vector{Int}, alpha_col::Symbol)
    println("\n===== Computing moments for years: $(years) using $(alpha_col) =====")
    df = CSV.read(input_path, DataFrame)
    # Debug: print first few raw column names
    println("[DEBUG] First 10 column names: ", join(first(names(df), min(10, length(names(df)))), ", "))
    # Identify year column (prefer YEAR, fallback to year_harmonized)
    year_col = if :YEAR in names(df)
        :YEAR
    elseif :year_harmonized in names(df)
        :year_harmonized
    else
        println("Available columns (first 30): ", join(first(names(df), min(30, length(names(df)))), ", "))
        error("No YEAR or year_harmonized column found in $(input_path)")
    end
    have_weight = :WTFINL in names(df)
    have_alpha = alpha_col in names(df)
    !have_weight && error("Column WTFINL not found in $(input_path)")
    !have_weight && error("Column WTFINL not found in $(input_path)")
    !have_alpha && error("Column $(alpha_col) not found in $(input_path)")

    # Ensure numeric types (convert if strings sneaked in)
    for c in (:WTFINL, alpha_col, :LOG_WAGE_REAL, :WAGE, :TELEWORKABLE_OCSSOC_detailed)
        if c in names(df)
            df[!, c] = try
                parse.(Float64, df[!, c])
            catch
                df[!, c]
            end
        end
    end

    println("Loaded $(size(df,1)) rows, columns: $(length(names(df)))")
    println("Available columns sample: ", join(first(names(df), min(15, length(names(df)))), ", "))

    for yr in years
        sub = view(df, df[!, year_col] .== yr, :)
        if isempty(sub)
            println("\nYear $yr: NO DATA")
            continue
        end
        w = sub.WTFINL
        # Filter out nonpositive or missing weights
        mask = (.!ismissing.(w)) .& (w .> 0)
        sub = sub[mask, :]
        isempty(sub) && begin
            println("\nYear $yr: all observations dropped after weight filtering")
            continue
        end
        w = sub.WTFINL
        alpha = sub[!, alpha_col]

        # --- Wage handling -------------------------------------------------
        # Prefer existing real log wage if present; otherwise build from raw WAGE
        raw_wage = if :WAGE in names(sub)
            sub.WAGE
        else
            fill(missing, nrow(sub))
        end
        wage_clean = Vector{Float64}(undef, length(raw_wage))
        @inbounds for i in eachindex(raw_wage)
            v = raw_wage[i]
            if v === missing || v <= 0 || v >= 250 || (abs(v - 999.99) < 1e-6)
                wage_clean[i] = NaN
            else
                wage_clean[i] = Float64(v)
            end
        end
        logwage = Vector{Union{Missing,Float64}}(undef, length(wage_clean))
        @inbounds for i in eachindex(wage_clean)
            wc = wage_clean[i]
            if isnan(wc)
                logwage[i] = missing
            else
                logwage[i] = log(wc)
            end
        end
        # Override if LOG_WAGE_REAL already present (assume already logged & real terms)
        if :LOG_WAGE_REAL in names(sub)
            lwr = sub.LOG_WAGE_REAL
            logwage = map(x -> (ismissing(x) || !isfinite(x) ? missing : x), lwr)
        end

        # --- Psi handling --------------------------------------------------
        psi_vec = if :psi in names(sub)
            sub.psi
        elseif :TELEWORKABLE_OCSSOC_detailed in names(sub)
            sub.TELEWORKABLE_OCSSOC_detailed
        elseif :TELEWORKABLE_OCSSOC_broad in names(sub)
            sub.TELEWORKABLE_OCSSOC_broad
        elseif :TELEWORKABLE_OCSSOC_minor in names(sub)
            sub.TELEWORKABLE_OCSSOC_minor
        else
            fill(missing, nrow(sub))
        end

        # Drop rows with missing alpha or logwage for corresponding calculations
        alpha_valid = alpha[.!ismissing.(alpha)]
        w_alpha = w[.!ismissing.(alpha)]
        lw_valid_mask = .!ismissing.(logwage)
        lw_valid = logwage[lw_valid_mask]
        w_lw = w[lw_valid_mask]

        mean_alpha = isempty(alpha_valid) ? missing : mean(alpha_valid, Weights(w_alpha))
        var_alpha = isempty(alpha_valid) ? missing : weighted_var(alpha_valid, w_alpha)
        mean_logwage = isempty(lw_valid) ? missing : mean(lw_valid, Weights(w_lw))
        var_logwage = isempty(lw_valid) ? missing : weighted_var(lw_valid, w_lw)
        p90_p10_logwage = (isempty(lw_valid) ? missing : (weighted_quantile(lw_valid, w_lw, 0.9) - weighted_quantile(lw_valid, w_lw, 0.1)))

        # Also compute mean raw wage (levels) for diagnostic (exclude missing/NaN)
        wage_valid_mask = .!isnan.(wage_clean) .& (wage_clean .> 0)
        wage_levels = wage_clean[wage_valid_mask]
        w_wage = w[wage_valid_mask]
        mean_wage_level = isempty(wage_levels) ? missing : mean(wage_levels, Weights(w_wage))

        println("\nYear: $yr  (n=$(nrow(sub)))")
        println("  Mean ALPHA:         $(ismissing(mean_alpha) ? "missing" : @sprintf("%.4f", mean_alpha))")
        println("  Var  ALPHA:         $(ismissing(var_alpha) ? "missing" : @sprintf("%.4f", var_alpha))")
        println("  Mean wage (level):  $(ismissing(mean_wage_level) ? "missing" : @sprintf("%.4f", mean_wage_level))")
        println("  Mean log wage:      $(ismissing(mean_logwage) ? "missing" : @sprintf("%.4f", mean_logwage))")
        println("  Var  log wage:      $(ismissing(var_logwage) ? "missing" : @sprintf("%.4f", var_logwage))")
        println("  P90-P10 log wage:   $(ismissing(p90_p10_logwage) ? "missing" : @sprintf("%.4f", p90_p10_logwage))")

        if any(.!ismissing.(psi_vec))
            psi_valid = psi_vec[.!ismissing.(psi_vec)]
            w_psi = w[.!ismissing.(psi_vec)]
            mean_psi = mean(psi_valid, Weights(w_psi))
            var_psi = weighted_var(psi_valid, w_psi)
            println("  Mean psi:           $(@sprintf("%.4f", mean_psi))")
            println("  Var  psi:           $(@sprintf("%.4f", var_psi))")
        end
    end
end

# Paths and year ranges
input_path = "data/processed/harmonized/cps_harmonized_complete_alpha.csv"

# 1. Original ALPHA (2022-2024)
compute_and_print_moments(input_path, [2022, 2023, 2024], :ALPHA)

# 2. Imputed ALPHA (2018-2024)
compute_and_print_moments(input_path, [2018, 2019, 2020, 2021, 2022, 2023, 2024], :ALPHA)
