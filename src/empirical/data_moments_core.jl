# =============================================================================
# data_moments_core.jl
#
# Purpose: Compute empirical moments from CPS-style data (core computation only).
# Author:  Mitchell Valdes-Bobes (Refactored by AI)
# Date:    2025-09-02
#
# Notes:
#   - Pure moment computation without plotting or table generation
#   - Mirrors the logic of the Stata counterpart, including weighted statistics
#     and fixed-effect regressions with clustered standard errors.
# =============================================================================

using DataFrames
using CSV
using Statistics
using StatsBase
using FixedEffectModels
using YAML
using Printf
using Random
using Dates
using LinearAlgebra

# -----------------------------------------------------------------------------
# § 1. Helper Functions
# -----------------------------------------------------------------------------

"""Map CPS education codes to approximate years of schooling."""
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

"""Weighted quantile using StatsBase."""
function weighted_quantile(x::AbstractVector, w::AbstractVector, p::Real)
    wx = [(xi, wi) for (xi, wi) in zip(x, w) if xi !== missing && wi !== missing && wi > 0 && isfinite(xi)]
    if isempty(wx)
        return missing
    end
    xs = first.(wx)
    ws = last.(wx)
    wv = Weights(ws)
    return quantile(xs, wv, p)
end

"""Robust weighted variance that filters missing values before calculation."""
function weighted_var(x::AbstractVector, w::AbstractVector)
    finite_indices = findall((!ismissing).(x) .& (!ismissing).(w) .& (w .> 0))
    if length(finite_indices) <= 1
        return missing
    end
    X = copy(x[finite_indices])
    W = Weights(w[finite_indices])
    
    EX = mean(X, W)
    
    # Stata's `summarize [pw=]` uses the uncorrected variance
    var = mean( (X .- EX).^2, W)
    return var
end

"""Create demographic and control dummy variables required for regressions."""
function add_control_dummies!(df::DataFrame)
    # Education groups
    df.educ_less_hs = map(y -> ismissing(y) ? missing : y < 12, df.years_educ)
    df.educ_hs = map(y -> ismissing(y) ? missing : y == 12, df.years_educ)
    df.educ_some_college = map(y -> ismissing(y) ? missing : 12 < y < 16, df.years_educ)
    df.educ_ba = map(y -> ismissing(y) ? missing : y == 16, df.years_educ)
    df.educ_graduate = map(y -> ismissing(y) ? missing : y > 16, df.years_educ)

    # Sex (1=male, 2=female)
    df.sex_male = map(s -> ismissing(s) ? missing : s == 1, df.sex)
    df.sex_female = map(s -> ismissing(s) ? missing : s == 2, df.sex)

    # Race groups
    df.race_white = map(r -> ismissing(r) ? missing : r == 100, df.race)
    df.race_black = map(r -> ismissing(r) ? missing : r == 200, df.race)
    df.race_asian = map(r -> ismissing(r) ? missing : r in (651, 652), df.race)
    df.race_other = map(r -> ismissing(r) ? missing : !(r in (100, 200, 651, 652)), df.race)
    return df
end

"""Write the computed moments for a given year to a YAML file."""
function write_moments_yaml(year_moments::Dict, filepath::String, target_moments_symbols::Vector{Symbol})
    @info "Writing moments to $filepath (target moments only)"

    # Only write the target moments specified in config
    open(filepath, "w") do io
        write(io, "# Data moments for year $(year_moments[:year])\n")
        write(io, "# Generated on: $(Dates.format(now(), "yyyy-mm-dd"))\n")
        write(io, "# Target moments only (from configuration)\n\n")
        write(io, "DataMoments:\n")

        for key in target_moments_symbols
            val = get(year_moments, key, missing)
            # Use "null" for missing values to match YAML standard
            val_str = ismissing(val) ? "null" : @sprintf("%.6f", val)
            write(io, "  $(key): $(val_str)\n")
        end
        
        # Always include the year for reference
        write(io, "  year: $(year_moments[:year])\n")
    end
    @info "Saved $(length(target_moments_symbols)) target moments to $filepath"
end

# -----------------------------------------------------------------------------
# § 2. SMM Weighting Matrix Calculation
# -----------------------------------------------------------------------------

"""
    compute_smm_weighting_matrix(sub_df, year_moments, regressions, target_moments_symbols)

Computes the optimal SMM weighting matrix (W*) for a given year's data using only target moments.
"""
function compute_smm_weighting_matrix(sub_df::DataFrame, year_moments::Dict, regressions::Dict, target_moments_symbols::Vector{Symbol})
    @info "Computing SMM weighting matrix for year $(year_moments[:year]) using $(length(target_moments_symbols)) target moments..."

    # Use only the target moments for the weighting matrix
    K = length(target_moments_symbols)
    @info "Target moments: $(target_moments_symbols)"
    
    Omega_sum = zeros(K, K)
    N = nrow(sub_df)
    sum_weights = sum(sub_df.wtfinl)

    # --- Pre-calculate residuals for regressions if needed ---
    if :wage_alpha in target_moments_symbols || :wage_alpha_curvature in target_moments_symbols
        sub_df.resid_c0 = residuals(regressions[:reg_c0])
        sub_df.resid_chi = residuals(regressions[:reg_chi])
    end
    
    if :wage_premium_high_psi in target_moments_symbols || :wage_slope_psi in target_moments_symbols
        sub_df.resid_psi0 = Vector{Union{Missing,Float64}}(missing, N)
        sub_df.resid_nu = Vector{Union{Missing,Float64}}(missing, N)
        rh_indices = findall((sub_df.is_hybrid .== true) .| (sub_df.is_remote .== true))
        sub_df.resid_psi0[rh_indices] = residuals(regressions[:reg_psi0])
        sub_df.resid_nu[rh_indices] = residuals(regressions[:reg_nu])
    end

    # --- Helper function to compute individual moment contribution ---
    function compute_moment_contribution(row, moment_symbol::Symbol, year_moments::Dict)
        if moment_symbol == :mean_logwage
            return row.logwage - year_moments[:mean_logwage]
        elseif moment_symbol == :var_logwage
            return (row.logwage - year_moments[:mean_logwage])^2 - year_moments[:var_logwage]
        elseif moment_symbol == :mean_alpha
            return row.alpha - year_moments[:mean_alpha]
        elseif moment_symbol == :var_alpha
            return (row.alpha - year_moments[:mean_alpha])^2 - year_moments[:var_alpha]
        elseif moment_symbol == :mean_psi
            return row.psi - year_moments[:mean_psi]
        elseif moment_symbol == :var_psi
            return (row.psi - year_moments[:mean_psi])^2 - year_moments[:var_psi]
        elseif moment_symbol == :inperson_share
            return row.is_inperson - year_moments[:inperson_share]
        elseif moment_symbol == :hybrid_share
            return row.is_hybrid - year_moments[:hybrid_share]
        elseif moment_symbol == :remote_share
            return row.is_remote - year_moments[:remote_share]
        elseif moment_symbol == :p90_p10_logwage
            # This is an aggregate moment - set to 0 for individual contributions
            return 0.0
        elseif moment_symbol == :diff_alpha_high_lowpsi
            term_high = row.high_psi * (row.alpha - year_moments[:mean_alpha_highpsi])
            term_low = (1 - row.high_psi) * (row.alpha - year_moments[:mean_alpha_lowpsi])
            return term_high - term_low
        elseif moment_symbol == :wage_alpha
            return row.is_inperson * row.resid_c0
        elseif moment_symbol == :wage_alpha_curvature
            return row.alpha * row.resid_chi
        elseif moment_symbol == :wage_premium_high_psi
            return row.high_psi * row.resid_psi0
        elseif moment_symbol == :wage_slope_psi
            return row.psi * row.resid_nu
        elseif moment_symbol == :market_tightness
            # This is an aggregate moment - set to 0 for individual contributions  
            return 0.0
        else
            @warn "Unknown moment symbol: $moment_symbol"
            return 0.0
        end
    end

    # --- Loop over individuals to compute moment contributions (g_i) ---
    for i in 1:N
        row = sub_df[i, :]
        w_i = row.wtfinl
        (ismissing(w_i) || w_i <= 0) && continue

        g_i = zeros(K)
        try
            # Compute contributions for each target moment
            for (j, moment_symbol) in enumerate(target_moments_symbols)
                g_i[j] = compute_moment_contribution(row, moment_symbol, year_moments)
            end

            # Add weighted contribution to the sum
            Omega_sum .+= w_i * (g_i * g_i')
        catch e
            @warn "Error computing moment contributions for observation $i: $e"
            continue
        end
    end

    # --- Assemble the final weighting matrix ---
    Omega_micro = Omega_sum / sum_weights
    
    # Handle numerical stability
    # Add small regularization to diagonal if needed
    if any(diag(Omega_micro) .≤ 0)
        @warn "Found non-positive diagonal elements in covariance matrix, adding regularization"
        reg_term = 1e-8 * maximum(diag(Omega_micro))
        Omega_micro += reg_term * I(K)
    end

    # The optimal weighting matrix is the inverse of Omega
    # Use pinv for numerical stability in case the matrix is nearly singular
    W_star = pinv(Omega_micro)

    return W_star, target_moments_symbols
end

# -----------------------------------------------------------------------------
# § 3. Main Function
# -----------------------------------------------------------------------------

"""
    compute_data_moments(; kwargs...)

Computes empirical moments from CPS data, mirroring the logic of the Stata script.
"""
function compute_data_moments(;
    config_path::String="config/mpi_seach_frechet_config.yaml",
    target_year::Union{Int,Nothing}=nothing,  # NEW: Select specific year for close circuit
    input_path::String="data/processed/cps/cps__imputed_alpha_wage_present_reweighted.csv",
    years::Vector{Int}=[2018, 2019, 2020, 2021, 2022, 2023, 2024],
    alpha_tol::Float64=0.2,
    low_psi_pct::Float64=0.25,
    high_psi_pct::Float64=0.75,
    agg_productivity::Dict{Int,Float64}=Dict(2022 => 1.0971, 2023 => 1.1179, 2024 => 1.1481, 2025 => 1.1554),
    market_tightness::Dict{Int,Float64}=Dict(2022 => 2.0, 2023 => 1.4, 2024 => 1.1, 2025 => 1.07),
    min_valid_educ_years::Int=6,
    output_dir::String="data/results/data_moments",
    write_outputs::Bool=true,
    seed::Int=12345
)

    # Load configuration file and extract target moments
    @info "Loading configuration from $config_path"
    config = YAML.load_file(config_path)
    
    # Extract the moments to compute from config
    if haskey(config, "target_moments") && haskey(config["target_moments"], "moments_to_use")
        target_moment_names = config["target_moments"]["moments_to_use"]
        @info "Target moments from config: $(target_moment_names)"
    else
        error("Configuration file must contain 'target_moments.moments_to_use' field")
    end
    
    # Convert to symbols for internal use
    target_moments_symbols = Symbol.(target_moment_names)
    
    # Handle year selection for close circuit
    if target_year !== nothing
        if target_year ∉ years
            @warn "Target year $target_year not in years list $(years). Adding it."
            years = sort(unique(vcat(years, target_year)))
        end
        @info "🎯 CLOSE CIRCUIT MODE: Computing moments specifically for year $target_year"
        @info "   This will generate files for optimization close circuit:"
        @info "   - data_moments_$(target_year).yaml"
        @info "   - smm_weighting_matrix_$(target_year).csv"
    else
        @info "📊 MULTI-YEAR MODE: Computing moments for all years: $(years)"
    end

    # --- 1. Data Loading and Preparation ---
    @info "Reading and preparing data from $input_path"
    required_cols = [   
                        # Observation year
                        :YEAR,
                        # Final weight
                        :WTFINL,
                        # Mincer equation controls
                        :AGE,
                        :SEX,
                        :RACE,
                        :EDUC,
                        :ind_broad,
                        :OCCSOC_broad,
                        # Outcomes (remote work and wage)
                        :ALPHA,
                        :LOG_WAGE_REAL,
                        # Teleworkability to construct ψ variable
                        :TELEWORKABLE_OCSSOC_detailed,
                        :TELEWORKABLE_OCSSOC_broad,
                        :TELEWORKABLE_OCSSOC_minor
                    ]

    df = CSV.read(input_path, DataFrame, select=required_cols)
    rename!(lowercase, df)
    # Rename columns to match expected names
    rename!(df, :ind_broad => :industry)
    rename!(df, :occsoc_broad => :occupation)
    # Ensure required columns exist and have correct types
    for col in [:log_wage_real, :alpha, :educ, :age, :sex, :race, :wtfinl]
        df[!, col] = tryparse.(Float64, string.(df[!, col]))
    end

    # Create core variables
    df.logwage = map(x -> (ismissing(x) || x == 0 ? missing : x), df.log_wage_real)
    df.years_educ = educ_years.(df.educ)
    df = df[.!ismissing.(df.years_educ) .& (df.years_educ .>= min_valid_educ_years), :]
    df.experience = df.age .- df.years_educ .- 6
    df.experience_sq = df.experience .^ 2
    
    # Construct psi using hierarchy (detailed -> broad -> minor)
    df.psi = coalesce.(
        df.teleworkable_ocssoc_detailed,
        df.teleworkable_ocssoc_broad,
        df.teleworkable_ocssoc_minor
        )
    dropmissing!(df, :psi)
        
    # Filter years 
    df = df[in.(df.year, Ref(years)), :]

    # Create work arrangement and control dummies
    df.is_inperson = map(x -> ismissing(x) ? missing : x <= alpha_tol, df.alpha)
    df.is_remote = map(x -> ismissing(x) ? missing : x >= 1 - alpha_tol, df.alpha)
    df.is_hybrid = map(x -> ismissing(x) ? missing : (alpha_tol < x < 1 - alpha_tol), df.alpha)
    df.alpha_sq = df.alpha .^ 2
    add_control_dummies!(df)

    # --- 2. Moment Calculation Loop ---
    all_moments = DataFrame()
    base_controls = term(:experience) + term(:experience_sq)
    full_controls = base_controls + fe(:educ) + fe(:sex) + fe(:race) + fe(:industry) + fe(:occupation)

    # Drop missing and nothing logwage observations
    dropmissing!(df, :logwage)
    filter!(:logwage => x -> x !== nothing, df)
    # Make sure that type is vector of floats to avoid errors
    df.logwage = convert(Vector{Float64}, df.logwage)

    for yr in years
        @info "Computing moments for year $yr..."
        sub = @view df[ (df.year .== yr) .& (.!isinf.(df.logwage)), :]

        # Calculate yearly psi quantiles for high/low groups
        psi_q_low_yr = weighted_quantile(sub.psi, sub.wtfinl, low_psi_pct)
        psi_q_high_yr = weighted_quantile(sub.psi, sub.wtfinl, high_psi_pct)
        sub_df = DataFrame(sub) # Create a mutable copy to add columns
        sub_df.high_psi = map(p -> ismissing(p) ? missing : p >= psi_q_high_yr, sub_df.psi)

        # --- Basic Moments (computed only if needed) ---
        year_moments = Dict{Symbol,Any}(:year => yr)
        
        # Helper function to check if a moment is needed
        function is_needed(moment_name::Symbol)
            return moment_name in target_moments_symbols
        end
        
        # Compute only the requested moments
        if is_needed(:mean_logwage)
            year_moments[:mean_logwage] = mean(sub_df.logwage, Weights(sub_df.wtfinl))
        end
        if is_needed(:var_logwage)
            year_moments[:var_logwage] = weighted_var(sub_df.logwage, Weights(sub_df.wtfinl))
        end
        if is_needed(:p90_p10_logwage)
            year_moments[:p90_p10_logwage] = weighted_quantile(sub_df.logwage, sub_df.wtfinl, 0.9) - weighted_quantile(sub_df.logwage, sub_df.wtfinl, 0.1)
        end
        if is_needed(:mean_alpha)
            year_moments[:mean_alpha] = mean(sub_df.alpha, Weights(sub_df.wtfinl))
        end
        if is_needed(:var_alpha)
            year_moments[:var_alpha] = weighted_var(sub_df.alpha, Weights(sub_df.wtfinl))
        end
        if is_needed(:inperson_share)
            year_moments[:inperson_share] = mean(sub_df.is_inperson, Weights(sub_df.wtfinl))
        end
        if is_needed(:hybrid_share)
            year_moments[:hybrid_share] = mean(sub_df.is_hybrid, Weights(sub_df.wtfinl))
        end
        if is_needed(:remote_share)
            year_moments[:remote_share] = mean(sub_df.is_remote, Weights(sub_df.wtfinl))
        end
        if is_needed(:mean_psi)
            year_moments[:mean_psi] = mean(sub_df.psi, Weights(sub_df.wtfinl))
        end
        if is_needed(:var_psi)
            year_moments[:var_psi] = weighted_var(sub_df.psi, Weights(sub_df.wtfinl))
        end

        # --- Regression-Based Moments (computed only if needed) ---
        rh_sample = @view sub_df[(sub_df.is_hybrid .== true) .| (sub_df.is_remote .== true), :]

        # Save regression objects for weighting matrix computation
        regressions = Dict{Symbol,Any}()
        try
            # Only run regressions if their moments are needed
            if is_needed(:diff_logwage_inperson_remote) || is_needed(:wage_alpha)
                regressions[:reg_c0] = reg(sub_df, term(:logwage) ~ term(:is_hybrid) + term(:is_inperson) + full_controls, Vcov.cluster(:industry, :occupation), weights=:wtfinl,  save = :residuals)
                if is_needed(:diff_logwage_inperson_remote)
                    year_moments[:diff_logwage_inperson_remote] = coef(regressions[:reg_c0])[2]
                end
            end

            # Moments for c0 and chi (continuous alpha approach)
            if is_needed(:wage_alpha) || is_needed(:wage_alpha_curvature)
                regressions[:reg_chi] = reg(sub_df, term(:logwage) ~ term(:alpha) + term(:alpha_sq) + full_controls, Vcov.cluster(:industry, :occupation), weights=:wtfinl,  save = :residuals)
                if is_needed(:wage_alpha)
                    year_moments[:wage_alpha] = coef(regressions[:reg_chi])[1]
                end
                if is_needed(:wage_alpha_curvature)
                    year_moments[:wage_alpha_curvature] = coef(regressions[:reg_chi])[2]
                end
            end

            # Moment for psi0 (high_psi premium in RH sample)
            if is_needed(:wage_premium_high_psi)
                regressions[:reg_psi0] = reg(rh_sample, term(:logwage) ~ term(:high_psi) + full_controls, Vcov.cluster(:industry, :occupation), weights=:wtfinl,  save = :residuals)
                year_moments[:wage_premium_high_psi] = coef(regressions[:reg_psi0])[1]
            end

            # Moment for nu (psi slope in RH sample)
            if is_needed(:wage_slope_psi)
                regressions[:reg_nu] = reg(rh_sample, term(:logwage) ~ term(:psi) + full_controls, Vcov.cluster(:industry, :occupation), weights=:wtfinl,  save = :residuals)
                year_moments[:wage_slope_psi] = coef(regressions[:reg_nu])[1]
            end
        catch e
            @warn "A regression failed for year $yr, some moments will be missing. Error: $e"
        end

        # --- Conditional Mean Moments ---
        if is_needed(:diff_alpha_high_lowpsi)
            high_psi_sample = @view sub_df[sub_df.high_psi .== true, :]
            low_psi_sample = @view sub_df[sub_df.high_psi .== false, :]
            year_moments[:mean_alpha_highpsi] = mean(high_psi_sample.alpha, Weights(high_psi_sample.wtfinl))
            year_moments[:mean_alpha_lowpsi] = mean(low_psi_sample.alpha, Weights(low_psi_sample.wtfinl))
            if !ismissing(year_moments[:mean_alpha_highpsi]) && !ismissing(year_moments[:mean_alpha_lowpsi])
                year_moments[:diff_alpha_high_lowpsi] = year_moments[:mean_alpha_highpsi] - year_moments[:mean_alpha_lowpsi]
            end
        end

        # --- Aggregate Moments ---
        if is_needed(:agg_productivity)
            year_moments[:agg_productivity] = get(agg_productivity, yr, missing)
        end
        if is_needed(:market_tightness)
            year_moments[:market_tightness] = get(market_tightness, yr, missing)
        end
        if is_needed(:job_finding_rate)
            year_moments[:job_finding_rate] = missing # Placeholder
        end

        # --- Store Results ---
        push!(all_moments, year_moments, cols=:union)
        if write_outputs
            mkpath(output_dir)
            write_moments_yaml(year_moments, joinpath(output_dir, "data_moments_$(yr).yaml"), target_moments_symbols)

            if !isempty(regressions)
                W_star, W_keys = compute_smm_weighting_matrix(sub_df, year_moments, regressions, target_moments_symbols)
                W_df = DataFrame(W_star, W_keys)
                insertcols!(W_df, 1, :moment => W_keys)
                w_path = joinpath(output_dir, "smm_weighting_matrix_$(yr).csv")
                CSV.write(w_path, W_df)
                @info "Saved SMM weighting matrix for year $yr to $w_path ($(length(target_moments_symbols))x$(length(target_moments_symbols)))"
                
                # Close circuit validation for target year
                if target_year !== nothing && yr == target_year
                    @info "🎯 CLOSE CIRCUIT VALIDATION for year $target_year:"
                    @info "   ✅ Target moments: $(length(target_moments_symbols)) moments"
                    @info "   ✅ Weighting matrix: $(size(W_star,1))x$(size(W_star,2))"
                    @info "   ✅ Files ready for optimization:"
                    @info "      - $(joinpath(output_dir, "data_moments_$(yr).yaml"))"
                    @info "      - $(w_path)"
                    @info "   🔄 These files can be used in optimization configs!"
                end
            else
                @warn "Skipping weighting matrix for year $yr due to regression failures."
            end

        end
    end

    # --- 3. Final Output ---
    if write_outputs
        csv_path = joinpath(output_dir, "data_moments_by_year.csv")
        CSV.write(csv_path, all_moments)
        @info "Saved summary of all moments to $csv_path"
        
        # Close circuit summary
        if target_year !== nothing
            target_data = all_moments[all_moments.year .== target_year, :]
            if nrow(target_data) > 0
                println("\n" * "="^80)
                println("🎯 CLOSE CIRCUIT SUMMARY FOR YEAR $target_year")
                println("="^80)
                println("Target moments computed:")
                for moment in target_moments_symbols
                    val = get(target_data[1, :], moment, missing)
                    val_str = ismissing(val) ? "MISSING" : @sprintf("%.6f", val)
                    println("  $moment: $val_str")
                end
                println("\nFiles generated:")
                println("  📄 data_moments_$(target_year).yaml")
                println("  📊 smm_weighting_matrix_$(target_year).csv")
                println("  📈 data_moments_by_year.csv")
                println("\n✅ Ready for optimization loop!")
                println("="^80)
            end
        end
    end

    return all_moments, df  # Return both moments and processed data for plotting
end
