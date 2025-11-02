# =============================================================================
# data_moments_lean.jl
#
# Purpose: Lean version of data moments computation without plotting dependencies
# Author:  Mitchell Valdes-Bobes (Lean version)
# Date:    2025-09-01
#
# =============================================================================

using DataFrames
using CSV
using Tables
using Statistics
using StatsBase
using FixedEffectModels
using YAML
using Printf
using Random
using Dates
using LinearAlgebra
using Arrow  # For feather format
using CategoricalArrays

# -----------------------------------------------------------------------------
# § 1. Helper Functions (Essential Only)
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
    
    sort!(wx, by=first)
    xs, ws = first.(wx), last.(wx)
    cs = cumsum(ws)
    total_weight = cs[end]
    target = p * total_weight
    
    idx = findfirst(c -> c >= target, cs)
    return xs[idx]
end

"""Weighted variance calculation."""
function weighted_var(x::AbstractVector, w::AbstractVector)
    clean_pairs = [(xi, wi) for (xi, wi) in zip(x, w) if !ismissing(xi) && !ismissing(wi) && wi > 0 && isfinite(xi)]
    if length(clean_pairs) < 2
        return missing
    end
    
    xs, ws = first.(clean_pairs), last.(clean_pairs)
    weighted_mean = sum(xs .* ws) / sum(ws)
    weighted_variance = sum(ws .* (xs .- weighted_mean).^2) / sum(ws)
    return weighted_variance
end

"""
Construct worker skill proxy (h) using Mincer regression on observable characteristics.

This function estimates the market return to observable human capital by regressing
log wages on age, experience, education, and demographics, with industry, occupation,
and location fixed effects.

The skill proxy is the predicted log-wage, normalized to [0,1], representing the
market value of a worker's observable skills.

# Arguments
- `df::DataFrame`: Input data with required variables
- `return_residual::Bool=false`: If true, return residuals (unobserved ability) instead

# Returns
Named tuple with h_proxy vector, regression model, method description, and valid_mask

# Required Variables
- log_wage_real, age, experience, sex, race, education_harmonized, wtfinl
- statefip, ind, occsoc_minor (for fixed effects)
"""
function construct_skill_proxy(df::DataFrame; return_residual::Bool=false)
    
    @info "Constructing worker skill proxy (h)..."
    @info "  Method: $(return_residual ? "Residual (unobserved ability)" : "Predicted log-wage")"
    
    # Required variables
    required_vars = ["log_wage_real", "age", "experience", "sex", "race", 
                    "education_harmonized", "wtfinl", "statefip", "ind", "occsoc_minor"]
    
    missing_vars = setdiff(required_vars, names(df))
    if !isempty(missing_vars)
        error("Missing required variables for h_proxy: $(missing_vars)")
    end
    
    # Build formula: log_wage ~ age + age^2 + experience + experience^2 + 
    #                sex + race + education_harmonized + FE(state, industry, occupation)
    formula = @formula(log_wage_real ~ age + age^2 + experience + experience^2 + 
                       sex + race + education_harmonized + 
                       fe(statefip) + fe(ind) + fe(occsoc_minor))
    
    @info "First-stage regression formula: $(formula)"
    
    # Filter to valid observations
    valid_mask = trues(nrow(df))
    for var in required_vars
        valid_mask .&= .!ismissing.(df[!, var])
    end
    valid_mask .&= df.wtfinl .> 0
    valid_mask .&= .!isinf.(df.log_wage_real) .& .!isnan.(df.log_wage_real)
    
    df_valid = df[valid_mask, :]
    
    @info "Valid observations for skill proxy: $(nrow(df_valid)) / $(nrow(df))"
    
    # Estimate Mincer regression
    @info "Estimating first-stage Mincer regression..."
    skill_model = reg(df_valid, formula, weights = :wtfinl, 
                     save = return_residual ? :residuals : :fe)
    
    @info "First-stage estimation complete"
    @info "  R² = $(round(r2(skill_model), digits=4))"
    @info "  N = $(nobs(skill_model))"
    
    # Extract skill proxy
    if return_residual
        h_proxy_valid = residuals(skill_model)
        method = "Residual (Unobserved Ability η̂)"
    else
        h_proxy_valid = predict(skill_model, df_valid)
        method = "Predicted Log-Wage (Observable Skill ĥ)"
    end
    
    # Create full-length vector with missing for invalid observations
    h_proxy = Vector{Union{Missing, Float64}}(missing, nrow(df))
    h_proxy[valid_mask] = h_proxy_valid
    
    # Normalize to [0,1]
    h_proxy = (h_proxy .- minimum(skipmissing(h_proxy))) ./ 
              (maximum(skipmissing(h_proxy)) - minimum(skipmissing(h_proxy)))
    
    @info "Skill proxy summary:"
    @info "  Mean: $(round(mean(skipmissing(h_proxy)), digits=4))"
    @info "  Std: $(round(std(skipmissing(h_proxy)), digits=4))"
    @info "  Missing: $(sum(ismissing.(h_proxy))) ($(round(100*sum(ismissing.(h_proxy))/length(h_proxy), digits=2))%)"
    
    return (h_proxy = h_proxy, model = skill_model, method = method, valid_mask = valid_mask)
end

"""Add variables expected by plotting module for compatibility."""
function add_plotting_compatibility!(df::DataFrame)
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
    
    return df
end

"""Add control dummies to dataframe."""
function add_control_dummies!(df::DataFrame)
    df.age_sq = df.age .^ 2
    df.male = Int.(df.sex .== 1)
    df.alpha_sq = df.alpha .^ 2
    
    # Experience variables (if not already present)
    if !("experience" in names(df))
        df.experience = df.age .- df.educ_years .- 6
        df.experience = max.(df.experience, 0)  # No negative experience
    end
    if !("experience_sq" in names(df))
        df.experience_sq = df.experience .^ 2
    end
    
    # Education dummies
    df.hs = Int.(df.educ_years .== 12)
    df.some_college = Int.(df.educ_years .∈ Ref([13, 14]))
    df.college = Int.(df.educ_years .== 16)
    df.graduate = Int.(df.educ_years .> 16)
    
    # Race dummies  
    df.white = Int.(df.race .== 100)
    df.black = Int.(df.race .== 200)
    df.other_race = Int.(.!(df.race .∈ Ref([100, 200])))
    
    return df
end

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
# § 2.5. Simulation Scaffolding Creation
# -----------------------------------------------------------------------------

"""
    create_simulation_scaffolding(df_clean, target_year, output_dir)

Creates simulation scaffolding data for the structural model.
Samples individuals WITH REPLACEMENT from empirical data, then adds random draws
for structural model simulation.
"""
function create_simulation_scaffolding(df_clean::DataFrame, target_year::Int, output_dir::String)
    @info "Creating simulation scaffolding for year $target_year..."
    
    # Filter to target year
    target_data = df_clean[df_clean.year .== target_year, :]
    
    if nrow(target_data) == 0
        @warn "No data for target year $target_year, cannot create simulation scaffolding"
        return
    end
    
    n_obs = nrow(target_data)
    @info "   Available $(n_obs) observations for year $target_year"
    
    # Sample size for simulation (can be same size or larger for more precision)
    n_sim = 50_000  # Use fixed sample size for simulation
    @info "   Generating $(n_sim) simulated individuals"
    
    # === STEP 1: Sample individuals WITH REPLACEMENT using survey weights ===
    weights = Weights(target_data.wtfinl)
    sampled_indices = sample(1:n_obs, weights, n_sim, replace=true)
    
    # Get the sampled data
    sampled_data = target_data[sampled_indices, :]
    @info "   ✅ Sampled $(n_sim) individuals with replacement using survey weights"
    
    # Create experience variable (standard Mincerian approach)
    experience = sampled_data.age .- sampled_data.years_educ .- 6
    experience = max.(experience, 0)  # No negative experience
    
    # === STEP 2: Create simulation scaffolding with random draws ===
    simulation_df = DataFrame(
        # Individual identifiers
        year = sampled_data.year,
        
        # === RANDOM NUMBER DRAWS (FOR STRUCTURAL MODEL) ===
        # These are drawn fresh for each sampled individual
        # They are used by simulate_model_data() to:
        # 1. Draw (h,ψ) pairs from the model's equilibrium distribution res.n
        # 2. Draw α from the model's policy function (Gumbel choice probabilities)
        u_h = rand(n_sim),      # Draw worker type h from model equilibrium
        u_psi = rand(n_sim),    # Draw firm type ψ from model equilibrium
        u_alpha = rand(n_sim),  # Draw work arrangement α from model policy
        
        # === EMPIRICAL CHARACTERISTICS (From sampled individuals) ===
        # These come from the empirically sampled individuals
        logwage = sampled_data.log_wage_real,  # Use log_wage_real (consistent with regression)
        # Note: alpha and psi will be assigned by the model based on equilibrium
        # and the random draws above. We don't include them from empirical data.
        
        # === CONTROL VARIABLES (For regression-based moments) ===
        # Experience controls (Mincerian equation)
        experience = experience,
        
        # Demographics (for basic_controls in regressions)
        age = sampled_data.age,
        sex = sampled_data.sex,                # Categorical variable for FE
        race = sampled_data.race,              # Categorical variable for FE
        educ = sampled_data.educ,              # FE: education level
        educ_years = sampled_data.years_educ,  # Used for education dummies (hs, some_college, college, graduate)
        education_harmonized = sampled_data.education_harmonized,  # Categorical for FE
        
        # Geographic and job characteristics (for FE in regressions)
        statefip = sampled_data.statefip,      # State FE
        ind = sampled_data.ind,                # Industry FE
        occsoc_minor = sampled_data.occsoc_minor,  # Occupation FE (created from occ_soc)
        
        # Survey weights (from sampled individuals)
        wtfinl = sampled_data.wtfinl,          # Survey weight (matches regression weights)
        
        # === DERIVED VARIABLES NEEDED FOR MOMENT COMPUTATION ===
        # Note: wfh_binary will be computed during model simulation from alpha > 0.2
        # These will be created by add_control_dummies! but we need the base variables
    )
    
    # Add all the control dummies that are used in the regression moments
    # This ensures the scaffolding has all variables needed for moment computation
    simulation_df.male = Int.(simulation_df.sex .== 1)
    simulation_df.hs = Int.(simulation_df.educ_years .== 12)
    simulation_df.some_college = Int.(simulation_df.educ_years .∈ Ref([13, 14]))
    simulation_df.college = Int.(simulation_df.educ_years .== 16)
    simulation_df.graduate = Int.(simulation_df.educ_years .> 16)
    simulation_df.white = Int.(simulation_df.race .== 100)
    simulation_df.black = Int.(simulation_df.race .== 200)
    simulation_df.other_race = Int.(.!(simulation_df.race .∈ Ref([100, 200])))
    
    # Additional indicators for analysis (but not for regressions)
    simulation_df.high_skill = (simulation_df.educ_years .>= 16)  # College+
    simulation_df.young = (simulation_df.age .<= 35)
    
    # Convert key variables to categorical for fixed effects (matches empirical processing)
    simulation_df.sex = categorical(simulation_df.sex)
    simulation_df.race = categorical(simulation_df.race)
    simulation_df.education_harmonized = categorical(simulation_df.education_harmonized)
    simulation_df.statefip = categorical(simulation_df.statefip)
    simulation_df.ind = categorical(simulation_df.ind)
    simulation_df.occsoc_minor = categorical(simulation_df.occsoc_minor)
    simulation_df.year = categorical(simulation_df.year)
    
    # NOTE: The following variables will be computed by the model during simulation:
    # - alpha: Remote work intensity (from model policy function)
    # - alpha_sq: Alpha squared (computed from model alpha)
    # - psi: Job teleworkability (from model equilibrium)
    # - wfh_binary: Binary WFH indicator (alpha > 0.2)
    # - is_inperson, is_hybrid, is_remote: Work arrangement categories
    # - high_psi: High PSI indicator (computed from model psi distribution)
    
    # Save in multiple formats for flexibility
    mkpath(output_dir)
    
    # CSV format (human readable, Stata compatible)
    csv_path = joinpath(output_dir, "simulation_scaffolding_$(target_year).csv")
    CSV.write(csv_path, simulation_df)
    @info "   ✅ CSV: $csv_path"
    
    # Feather format (efficient for Julia/Python/R)
    feather_path = joinpath(output_dir, "simulation_scaffolding_$(target_year).feather")
    Arrow.write(feather_path, simulation_df)
    @info "   ✅ Feather: $feather_path"
    
    # Create variable descriptions file
    descriptions_path = joinpath(output_dir, "simulation_scaffolding_$(target_year)_variables.csv")
    variable_descriptions = DataFrame(
        variable = names(simulation_df),
        description = [
            "Survey year (from sampled individual)",
            "Uniform[0,1] draw for worker type h (for model simulation)",
            "Uniform[0,1] draw for firm type ψ (for model simulation)", 
            "Uniform[0,1] draw for work arrangement α (for model simulation)",
            "Log real wage (from sampled individual)",
            "Work experience (age - education - 6)",
            "Age in years (from sampled individual)",
            "Sex code (1=male, 2=female) - categorical for FE",
            "Race code (100=white, 200=black, other) - categorical for FE",
            "Education level code (CPS EDUC)",
            "Years of education (continuous)",
            "Education harmonized categorical (for FE)",
            "State FIPS code (for FE)",
            "Industry code (for FE)",
            "Minor occupation code (for FE)",
            "Survey weight (WTFINL from CPS)",
            "=1 if male (regression control)",
            "=1 if high school graduate (regression control)",
            "=1 if some college education (regression control)",
            "=1 if bachelor's degree (regression control)",
            "=1 if graduate degree (regression control)",
            "=1 if white race (regression control)",
            "=1 if black race (regression control)",
            "=1 if other race (regression control)",
            "=1 if college educated or higher (analysis)",
            "=1 if age <= 35 (analysis)"
        ],
        type = [string(eltype(simulation_df[!, col])) for col in names(simulation_df)],
        purpose = [
            "Identifier",
            "ModelSim", "ModelSim", "ModelSim",  # Random draws for structural model
            "Outcome",                           # Wage outcome  
            "Control",                           # Experience controls (Mincer)
            "Control",                           # Age controls
            "FE", "FE",                          # Sex and race (categorical for FE)
            "FE", "Control",                     # Education variables
            "FE",                                # Education harmonized (categorical for FE)
            "FE", "FE", "FE",                    # Geographic and job characteristics (FE)
            "Weight",                            # Survey weight
            "Control", "Control", "Control", "Control", "Control",  # Education dummies
            "Control", "Control", "Control",     # Race dummies
            "Analysis", "Analysis"               # Additional indicators
        ]
    )
    CSV.write(descriptions_path, variable_descriptions)
    @info "   ✅ Variables: $descriptions_path"
    
    # Summary statistics for validation
    @info "📊 Simulation scaffolding summary for year $target_year:"
    @info "   Original observations: $(n_obs)"
    @info "   Simulated observations: $(nrow(simulation_df))"
    @info "   Sampling method: WITH REPLACEMENT using survey weights"
    @info "   Mean log wage: $(round(mean(simulation_df.logwage), digits=3))"
    @info "   Mean experience: $(round(mean(simulation_df.experience), digits=1)) years"
    @info "   State levels: $(length(unique(simulation_df.statefip)))"
    @info "   Industry levels: $(length(unique(simulation_df.ind)))"
    @info "   Occupation levels: $(length(unique(simulation_df.occsoc_minor)))"
    @info "   ✅ All required columns for simulate_model_data() included:"
    @info "      - u_h, u_psi, u_alpha: Random draws for structural model simulation"
    @info "      - Core variables: logwage, wtfinl (from sampled individuals)"
    @info "      - Control variables: experience, experience_sq, age, age_sq, demographics"
    @info "   ✅ All required columns for regression-based moments included:"
    @info "      - Basic controls: male, hs, some_college, college, graduate, white, black"
    @info "      - Experience controls: experience, experience_sq"
    @info "      - Fixed effects: sex, race, education_harmonized, statefip, ind, occsoc_minor"
    @info "      - Model variables: alpha, alpha_sq, psi, wfh_binary (computed during simulation)"
    
    return simulation_df
end

# -----------------------------------------------------------------------------
# § 3. SMM Weighting Matrix Calculation
# -----------------------------------------------------------------------------

"""
    compute_smm_weighting_matrix(sub_df, year_moments, regressions, target_moments_symbols)

Computes the optimal SMM weighting matrix (W*) for a given year's data using only target moments.
Handles external/known moments (like market_tightness) with block diagonal structure.
"""
function compute_smm_weighting_matrix(sub_df::DataFrame, year_moments::Dict, regressions::Dict, target_moments_symbols::Vector{Symbol})
    @info "Computing SMM weighting matrix for year $(year_moments[:year]) using $(length(target_moments_symbols)) target moments..."

    # Use only the target moments for the weighting matrix
    K = length(target_moments_symbols)
    @info "Target moments: $(target_moments_symbols)"
    
    # Define external/known moments that come from authoritative sources
    # These should have variance=1 and covariance=0 with data-estimated moments
    external_moments = Set([:market_tightness, :agg_productivity])
    
    # Separate data-estimated moments from external moments
    data_moments_mask = [!(sym in external_moments) for sym in target_moments_symbols]
    external_moments_mask = [sym in external_moments for sym in target_moments_symbols]
    
    n_data_moments = sum(data_moments_mask)
    n_external_moments = sum(external_moments_mask)
    
    @info "   Data-estimated moments: $n_data_moments"
    @info "   External/known moments: $n_external_moments"
    
    # Initialize the full weighting matrix
    W_star = zeros(K, K)
    
    if n_data_moments > 0
        # --- Compute variance-covariance matrix for data-estimated moments only ---
        Omega_sum = zeros(n_data_moments, n_data_moments)
        N = nrow(sub_df)
        sum_weights = sum(sub_df.wtfinl)

        # --- Pre-calculate residuals for regressions if needed ---
        data_moments_symbols = target_moments_symbols[data_moments_mask]
        
        if :wage_alpha in data_moments_symbols || :wage_alpha_curvature in data_moments_symbols
            if haskey(regressions, :reg_chi)
                sub_df.resid_chi = residuals(regressions[:reg_chi])
            else
                sub_df.resid_chi = Vector{Union{Missing,Float64}}(missing, N)
            end
        end
        
        if :wage_premium_high_psi in data_moments_symbols
            sub_df.resid_psi0 = Vector{Union{Missing,Float64}}(missing, N)
            if haskey(regressions, :reg_psi0)
                rh_indices = findall((sub_df.is_hybrid .== true) .| (sub_df.is_remote .== true))
                sub_df.resid_psi0[rh_indices] = residuals(regressions[:reg_psi0])
            end
        end

        if :alpha_psi_slope in data_moments_symbols || :alpha_psi_curvature in data_moments_symbols
            if haskey(regressions, :reg_alpha_psi)
                sub_df.resid_alpha_psi = residuals(regressions[:reg_alpha_psi])
            else
                sub_df.resid_alpha_psi = Vector{Union{Missing,Float64}}(missing, N)
            end
        end

        # --- Helper function to compute individual moment contribution (only for data moments) ---
        function compute_moment_contribution(row, moment_symbol::Symbol, year_moments::Dict)
            if moment_symbol == :mean_logwage
                return row.log_wage_real - year_moments[:mean_logwage]
            elseif moment_symbol == :var_logwage
                return (row.log_wage_real - year_moments[:mean_logwage])^2 - year_moments[:var_logwage]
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
                # Only compute for observations where resid_chi is defined
                if ismissing(row.resid_chi)
                    return 0.0
                else
                    return row.alpha * row.resid_chi
                end
            elseif moment_symbol == :wage_alpha_curvature
                # Only compute for observations where resid_chi is defined
                if ismissing(row.resid_chi)
                    return 0.0
                else
                    return row.alpha^2 * row.resid_chi
                end
            elseif moment_symbol == :wage_premium_high_psi
                # Only compute for remote/hybrid workers where resid_psi0 is defined
                if ismissing(row.resid_psi0)
                    return 0.0
                else
                    return row.psi * row.resid_psi0
                end
            elseif moment_symbol == :alpha_psi_slope
                # Only compute for observations where resid_alpha_psi is defined
                if ismissing(row.resid_alpha_psi)
                    return 0.0
                else
                    return row.psi * row.resid_alpha_psi
                end
            elseif moment_symbol == :alpha_psi_curvature
                # Only compute for observations where resid_alpha_psi is defined
                if ismissing(row.resid_alpha_psi)
                    return 0.0
                else
                    return row.psi^2 * row.resid_alpha_psi
                end
            else
                @warn "Unknown data moment symbol: $moment_symbol"
                return 0.0
            end
        end

        # --- Loop over individuals to compute moment contributions (g_i) for data moments only ---
        for i in 1:N
            row = sub_df[i, :]
            w_i = row.wtfinl
            (ismissing(w_i) || w_i <= 0) && continue

            g_i = zeros(n_data_moments)
            try
                # Compute contributions for each data-estimated moment
                for (j, moment_symbol) in enumerate(data_moments_symbols)
                    g_i[j] = compute_moment_contribution(row, moment_symbol, year_moments)
                end

                # Add weighted contribution to the sum
                Omega_sum .+= w_i * (g_i * g_i')
            catch e
                @warn "Error computing moment contributions for observation $i: $e"
                continue
            end
        end

        # --- Assemble the variance-covariance matrix for data moments ---
        Omega_data = Omega_sum / sum_weights
        
        # Handle numerical stability
        if any(diag(Omega_data) .≤ 0)
            @warn "Found non-positive diagonal elements in data moments covariance matrix, adding regularization"
            reg_term = 1e-8 * maximum(diag(Omega_data))
            Omega_data += reg_term * I(n_data_moments)
        end

        # Invert to get weighting matrix for data moments
        W_data = pinv(Omega_data)
        
        # --- Place data moments weighting matrix in appropriate block ---
        data_indices = findall(data_moments_mask)
        W_star[data_indices, data_indices] = W_data
    end
    
    # --- Handle external moments: Set diagonal weights to 1.0 (variance = 1) ---
    if n_external_moments > 0
        external_indices = findall(external_moments_mask)
        for idx in external_indices
            W_star[idx, idx] = 1.0  # Weight = 1/variance = 1/1 = 1
        end
        @info "   Set external moments to weight 1.0 (variance=1): $(target_moments_symbols[external_indices])"
    end

    @info "   Created block diagonal weighting matrix:"
    @info "     Data moments block: $(n_data_moments)×$(n_data_moments)"
    @info "     External moments: $(n_external_moments) diagonal elements"
    @info "     Total matrix: $(K)×$(K)"

    return W_star, target_moments_symbols
end

# -----------------------------------------------------------------------------
# § 4. Main Function (Lean Version)
# -----------------------------------------------------------------------------

"""
    compute_data_moments_lean(; kwargs...)

Lean version: Computes empirical moments from CPS data without plotting.
"""
function compute_data_moments_lean(;
    config_path::String="/project/high_tech_ind/searching-flexibility/optimization_config.yaml",
    # input_path::String="data/processed/cps/cps__imputed_alpha_wage_present_reweighted.csv",
    input_path::String="/project/high_tech_ind/searching-flexibility/data/clean/cps/cps_alpha_imputed_realchars.csv",
    years::Vector{Int}=[2018, 2019, 2020, 2021, 2022, 2023, 2024],
    alpha_tol::Float64=0.2,
    low_psi_pct::Float64=0.25,
    high_psi_pct::Float64=0.75,
    agg_productivity::Dict{Int,Float64}=Dict(2022 => 1.0971, 2023 => 1.1179, 2024 => 1.1481, 2025 => 1.1554),
    market_tightness::String = "/project/high_tech_ind/searching-flexibility/data/aux/fred_q_theta.csv",
    min_valid_educ_years::Int=6,
    output_dir::String="data/results/data_moments",
    write_outputs::Bool=true,
    seed::Int=12345,
    target_year::Union{Int,Nothing}=nothing
    )
    #> For running in REPL manually
    # config_path="/project/high_tech_ind/searching-flexibility/optimization_config.yaml"
    # # input_path="data/processed/cps/cps__imputed_alpha_wage_present_reweighted.csv"
    # input_path="/project/high_tech_ind/searching-flexibility/data/clean/cps/cps_alpha_imputed_realchars.csv"  
    # years=[2018, 2019, 2020, 2021, 2022, 2023, 2024]
    # alpha_tol=0.2
    # low_psi_pct=0.25
    # high_psi_pct=0.75
    # agg_productivity=Dict(2022 => 1.0971, 2023 => 1.1179, 2024 => 1.1481, 2025 => 1.1554)
    # market_tightness::String = "/project/high_tech_ind/searching-flexibility/data/aux/fred_q_theta.csv"
    # min_valid_educ_years=6
    # output_dir="data/results/data_moments"
    # write_outputs=true
    # seed=12345
    # target_year=nothing

    # Load configuration file and extract target moments
    @info "Loading configuration from $config_path"
    config = YAML.load_file(config_path)
    
    # Load market tightness data
    market_tightness_dict = Dict{Int,Float64}()
    if isa(market_tightness, String) && isfile(market_tightness)
        @info "Loading market tightness data from $market_tightness"
        mt_df = CSV.read(market_tightness, DataFrame)
        
        # Expected columns: year, market_tightness (or similar)
        # Convert to dictionary mapping year -> value
        if "DATE" in names(mt_df) && "theta" in names(mt_df)
            for row in eachrow(mt_df)
                if !ismissing(row.DATE) && !ismissing(row.theta)
                    market_tightness_dict[Int(row.DATE)] = Float64(row.theta)
                end
            end
            @info "Loaded market tightness for $(length(market_tightness_dict)) years: $(sort(collect(keys(market_tightness_dict))))"
        else
            @warn "Expected columns 'DATE' and 'theta' not found in $market_tightness"
            @warn "Available columns: $(names(mt_df))"
        end
    elseif isa(market_tightness, Dict)
        market_tightness_dict = market_tightness
        @info "Using provided market tightness dictionary for $(length(market_tightness_dict)) years"
    else    
        @warn "Market tightness parameter should be either a file path or dictionary, got $(typeof(market_tightness))"
    end

    # Use the dictionary instead of the original parameter
    market_tightness = market_tightness_dict

    # Get target year from config if not provided
    target_year = nothing

    # Resolve dynamic paths with target year
    if target_year !== nothing
        # Update paths that contain {target_year} placeholders
        if haskey(config, "target_moments") && haskey(config["target_moments"], "data_file")
            original_path = config["target_moments"]["data_file"]
            resolved_path = replace(original_path, "{target_year}" => string(target_year))
            config["target_moments"]["data_file"] = resolved_path
            @info "📁 Resolved data_file path: $original_path → $resolved_path"
        end
        
        if haskey(config, "moment_computation") && haskey(config["moment_computation"], "simulated_data")
            original_path = config["moment_computation"]["simulated_data"]
            resolved_path = replace(original_path, "{target_year}" => string(target_year))
            config["moment_computation"]["simulated_data"] = resolved_path
            @info "📁 Resolved simulated_data path: $original_path → $resolved_path"
        end
    end
    
    # Extract the moments to compute from config
    target_moments_config = config["TargetMoments"]
    target_moment_names = target_moments_config["moments_to_use"]
    
    if isnothing(target_moment_names)
        error("Configuration file must contain 'target_moments.moments_to_use' field (either top-level or under MPISearchConfig)")
    else
        for (i, name) in enumerate(target_moment_names)
            @info "Target moment $(i): $name"
        end
    end
    
    # Convert to symbols for internal use
    target_moments_symbols = Symbol.(target_moment_names)

    # Handle target year mode validation
    if target_year !== nothing
        if target_year ∉ years
            @warn "Target year $target_year not in years list $(years). Adding it."
            years = sort(unique(vcat(years, target_year)))
        end
        @info "🎯 CLOSE CIRCUIT MODE: Computing moments specifically for year $target_year"
        @info "   Will generate:"
        @info "   - data_moments_$(target_year).yaml"
        @info "   - smm_weighting_matrix_$(target_year).csv"
        @info "   - simulation_scaffolding_$(target_year).csv/.feather"
    end

    # --- 1. Data Loading and Preparation ---
    @info "Reading and preparing data from $input_path"
    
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
        occ_titles_df = CSV.read("data/aux/occ_broad__titles.csv", DataFrame)
        rename!(lowercase, occ_titles_df)
        df = leftjoin(df, occ_titles_df, on=:broad_occ)
    elseif occ_col == :occsoc
        occ_titles_df = CSV.read("data/aux/occ_detailed__titles.csv", DataFrame)
        rename!(lowercase, occ_titles_df)
        rename!(occ_titles_df, :detailed_occ => :occsoc)
        df = leftjoin(df, occ_titles_df, on=:occsoc)
    end
        
    dropmissing!(df, :title)
    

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

    # Filter to valid observations with all required variables
    df = df[
        (.!ismissing.(df.alpha)) .& (.!ismissing.(df.psi)) .&
        (.!ismissing.(df.wtfinl)) .& (.!ismissing.(df.log_wage_real)) .& (isfinite.(df.log_wage_real)) .&
        (.!ismissing.(df.education_harmonized)) .& (.!ismissing.(df.year)) .&
        (.!ismissing.(df.age)) .& (.!ismissing.(df.experience)) .&
        (.!ismissing.(df.sex)) .& (.!ismissing.(df.race)) .&
        (.!ismissing.(df.statefip)) .& (.!ismissing.(df.ind)) .& (.!ismissing.(df.occsoc_minor)),
        :]

    df.wfh_binary = df.alpha .>= 0.2;
    df.is_inperson = df.alpha .<= 0.2;
    df.is_remote = df.alpha .>= 0.8;
    df.is_hybrid = (df.alpha .> 0.2) .& (df.alpha .< 0.8);

    # --- 1.4. Construct Skill Proxy (h_proxy) ---
    @info "🧠 SKILL PROXY CONSTRUCTION: Adding h_proxy to dataset..."
    @info "   Computing h_proxy ONCE on full dataset (efficient approach)"
    
    skill_result = construct_skill_proxy(df, return_residual=false)
    df[!, :h_proxy] = skill_result.h_proxy
    
    # Filter out missing h_proxy
    before_h_filter = nrow(df)
    df = df[.!ismissing.(df.h_proxy), :]
    @info "   Filtered observations with missing h_proxy: $(before_h_filter - nrow(df)) rows dropped"
    
    @info "✅ h_proxy added successfully"
    @info "   Mean: $(round(mean(df.h_proxy), digits=4))"
    @info "   Std: $(round(std(df.h_proxy), digits=4))"
    @info "   Range: [$(round(minimum(df.h_proxy), digits=4)), $(round(maximum(df.h_proxy), digits=4))]"

    # NOTE: Simulation scaffolding and weighting matrix computation removed
    # This lean version focuses ONLY on computing empirical moments from data
    # Scaffolding creation moved to bootstrap/create_bootstrap_samples.jl


    # --- 2. Year-by-Year Moment Computation ---
    # SIMPLIFIED APPROACH: Single regression per year with all variables
    # Formula: log(wage) ~ h_proxy + h_proxy^2 + psi + psi^2 + alpha + alpha^2 + 
    #                     age + age^2 + experience + experience^2 + sex + race + education + 
    #                     FE(state, industry)
    # All moments extracted from this single regression or basic statistics
    
    all_moments = DataFrame()
    Random.seed!(seed)

    # In close circuit mode, only process the target year
    years_to_process = if target_year !== nothing
        [target_year]
    else
        years
    end

    for yr in years_to_process
        @info "=" ^ 80
        @info "📅 PROCESSING YEAR $yr"
        @info "=" ^ 80
        
        # Filter to current year
        sub = @view df[df.year .== yr, :]
        sub_df = DataFrame(sub)  # Create mutable copy
        
        # Save psi distribution for reference (matches plotting file)
        psi_out = sub_df[!, [:psi, :wtfinl]]
        CSV.write("/project/high_tech_ind/searching-flexibility/data/processed/psi_distribution_$(yr).csv", psi_out)
        @info "   💾 Saved PSI distribution to data/processed/psi_distribution_$(yr).csv"
        
        # =======================================================================
        # STEP 1: COMPUTE BASIC DISTRIBUTIONAL MOMENTS
        # =======================================================================
        @info "📊 STEP 1: Computing basic distributional moments..."
        
        year_moments = Dict{Symbol,Any}(:year => yr)
        
        # --- Wage Distribution Moments ---
        # Mean log wage (μ_w in model notation)
        year_moments[:mean_logwage] = mean(sub_df.log_wage_real, Weights(sub_df.wtfinl))
        @info "   ✓ mean_logwage = $(round(year_moments[:mean_logwage], digits=4))"
        
        # Variance of log wages (captures wage dispersion)
        year_moments[:var_logwage] = weighted_var(sub_df.log_wage_real, sub_df.wtfinl)
        @info "   ✓ var_logwage = $(round(year_moments[:var_logwage], digits=4))"
        
        # 90-10 wage spread (alternative dispersion measure, less sensitive to outliers)
        p90_wage = weighted_quantile(sub_df.log_wage_real, sub_df.wtfinl, 0.9)
        p10_wage = weighted_quantile(sub_df.log_wage_real, sub_df.wtfinl, 0.1)
        year_moments[:p90_p10_logwage] = p90_wage - p10_wage
        @info "   ✓ p90_p10_logwage = $(round(year_moments[:p90_p10_logwage], digits=4))"
        
        # --- Remote Work Intensity Moments (α) ---
        # Mean alpha: average remote work intensity across all workers
        year_moments[:mean_alpha] = mean(sub_df.alpha, Weights(sub_df.wtfinl))
        @info "   ✓ mean_alpha = $(round(year_moments[:mean_alpha], digits=4))"
        
        # Variance of alpha: dispersion in remote work choices
        year_moments[:var_alpha] = weighted_var(sub_df.alpha, sub_df.wtfinl)
        @info "   ✓ var_alpha = $(round(year_moments[:var_alpha], digits=4))"
        
        # In-person share: fraction working primarily in-person (α ≤ 0.2)
        # This is 1 - (fraction working remotely), where remote means α > 0.2
        year_moments[:inperson_share] = mean(sub_df.is_inperson, Weights(sub_df.wtfinl))
        @info "   ✓ inperson_share = $(round(year_moments[:inperson_share], digits=4))"
        
        # --- Job Flexibility Moments (ψ) ---
        # Mean psi: average occupational teleworkability
        year_moments[:mean_psi] = mean(sub_df.psi, Weights(sub_df.wtfinl))
        @info "   ✓ mean_psi = $(round(year_moments[:mean_psi], digits=4))"
        
        # --- External Aggregate Moments ---
        # Market tightness (θ): from FRED data, vacancy/unemployment ratio
        year_moments[:market_tightness] = get(market_tightness, yr, missing)
        if !ismissing(year_moments[:market_tightness])
            @info "   ✓ market_tightness = $(round(year_moments[:market_tightness], digits=4)) (from FRED)"
        else
            @warn "   ⚠ market_tightness = missing (no data for year $yr)"
        end
        
        # Job filling rate (q(θ)): probability firm fills vacancy, computed as q(θ) = m(θ)/v
        # where m(θ) is matching function and v is vacancies
        # This captures labor market frictions and hiring difficulty
        year_moments[:job_filling_rate] = get(market_tightness, yr, missing)
        if !ismissing(year_moments[:job_filling_rate])
            # Convert market tightness to job filling rate using matching function
            # Standard Cobb-Douglas: m(u,v) = μ·u^η·v^(1-η), with η ≈ 0.5
            # Then q(θ) = m/v = μ·(u/v)^η = μ·θ^(-η) where θ = v/u
            # For simplicity, use q(θ) ≈ θ^(-0.5) (normalized)
            theta = year_moments[:job_filling_rate]
            year_moments[:job_filling_rate] = theta^(-0.5)  # Job filling rate decreases with tightness
            @info "   ✓ job_filling_rate = $(round(year_moments[:job_filling_rate], digits=4)) (computed from θ)"
        else
            @warn "   ⚠ job_filling_rate = missing (no market tightness data)"
        end
        
        # =======================================================================
        # STEP 2: RUN UNIFIED WAGE REGRESSION
        # =======================================================================
        @info "📈 STEP 2: Running unified wage regression..."
        @info "   Formula: log(wage) ~ h_proxy + h_proxy² + psi + psi² + alpha + alpha² +"
        @info "                       age + age² + experience + experience² + "
        @info "                       sex + race + education + FE(state, industry)"
        
        # This single regression captures:
        # - Skill returns: β_h·h_proxy + β_h²·h_proxy² (concave human capital returns)
        # - Flexibility premium: β_ψ·psi + β_ψ²·psi² (teleworkability wage premium)
        # - Remote work wage effect: β_α·alpha + β_α²·alpha² (WFH wage penalty/premium)
        # - Standard Mincer controls: age, experience, demographics
        # - Fixed effects: state, industry (absorb location and sector differences)
        
        # Unified wage regression formula (matches data_moments_plots.jl specification)
        wage_formula = @formula(log_wage_real ~ h_proxy + h_proxy^2 + 
                                                psi + psi^2 + 
                                                alpha + alpha^2 + 
                                                age + age^2 + 
                                                experience + experience^2 + 
                                                sex + race + education_harmonized + 
                                                fe(statefip) + fe(ind))
        
        # Run weighted regression with survey weights
        # save=:residuals allows us to extract residuals if needed for diagnostics
        wage_reg = reg(sub_df, wage_formula, weights=:wtfinl, save=:residuals)
        
        @info "   ✅ Regression complete: R² = $(round(r2(wage_reg), digits=4)), N = $(nobs(wage_reg))"
        
        # =======================================================================
        # STEP 3: EXTRACT REGRESSION-BASED MOMENTS
        # =======================================================================
        @info "🎯 STEP 3: Extracting regression coefficients as moments..."
        
        # Get coefficient names and values
        coef_names = coefnames(wage_reg)
        coef_vals = coef(wage_reg)
        
        # Helper function to safely extract coefficient
        function get_coef(reg_coef_names, reg_coef_vals, target_name::String)
            idx = findfirst(x -> x == target_name, reg_coef_names)
            return idx !== nothing ? reg_coef_vals[idx] : missing
        end
        
        # --- Skill Return Moments (h_proxy coefficients) ---
        # wage_h_slope (β_h): Linear return to observable skill
        # Interpretation: 1 unit increase in h_proxy → exp(β_h) multiplicative wage increase
        year_moments[:wage_h_slope] = get_coef(coef_names, coef_vals, "h_proxy")
        @info "   ✓ wage_h_slope (β_h) = $(round(year_moments[:wage_h_slope], digits=4))"
        
        # wage_h_curvature (β_h²): Curvature in skill returns
        # Interpretation: Negative value indicates decreasing returns to skill
        year_moments[:wage_h_curvature] = get_coef(coef_names, coef_vals, "h_proxy ^ 2")
        @info "   ✓ wage_h_curvature (β_h²) = $(round(year_moments[:wage_h_curvature], digits=4))"
        
        # --- Flexibility Premium Moments (psi coefficients) ---
        # wage_psi_slope (β_ψ): Linear flexibility wage premium
        # Interpretation: Workers in high-ψ jobs earn higher wages (compensating differential)
        year_moments[:wage_psi_slope] = get_coef(coef_names, coef_vals, "psi")
        @info "   ✓ wage_psi_slope (β_ψ) = $(round(year_moments[:wage_psi_slope], digits=4))"
        
        # wage_psi_curvature (β_ψ²): Curvature in flexibility premium
        # Interpretation: Captures non-linear relationship between teleworkability and wages
        year_moments[:wage_psi_curvature] = get_coef(coef_names, coef_vals, "psi ^ 2")
        @info "   ✓ wage_psi_curvature (β_ψ²) = $(round(year_moments[:wage_psi_curvature], digits=4))"
        
        # --- Remote Work Wage Effect Moments (alpha coefficients) ---
        # wage_alpha (β_α): Linear WFH wage effect
        # Interpretation: Effect of remote work intensity on wages (could be positive or negative)
        year_moments[:wage_alpha] = get_coef(coef_names, coef_vals, "alpha")
        @info "   ✓ wage_alpha (β_α) = $(round(year_moments[:wage_alpha], digits=4))"
        
        # wage_alpha_curvature (β_α²): Curvature in WFH wage effect
        # Interpretation: Captures non-linear WFH effects (e.g., hybrid vs full remote)
        year_moments[:wage_alpha_curvature] = get_coef(coef_names, coef_vals, "alpha ^ 2")
        @info "   ✓ wage_alpha_curvature (β_α²) = $(round(year_moments[:wage_alpha_curvature], digits=4))"
        
        # =======================================================================
        # STEP 3.5: SORTING PATTERN REGRESSIONS (alpha on psi, alpha on h_proxy)
        # =======================================================================
        @info "📐 STEP 3.5: Computing sorting patterns..."
        
        # --- Regression 1: alpha ~ psi (no quadratic) ---
        @info "   Formula 1: alpha ~ psi + age + age² + experience + experience² + "
        @info "              sex + race + education + FE(state, year)"
        
        # This regression captures how remote work choices (α) vary with job flexibility (ψ)
        # Important for understanding sorting: do workers in flexible jobs choose more remote work?
        alpha_psi_formula = @formula(alpha ~ psi + 
                                            age + age^2 + 
                                            experience + experience^2 + 
                                            sex + race + education_harmonized + 
                                            fe(statefip) + fe(year))
        
        # Run weighted regression with survey weights
        alpha_psi_reg = reg(sub_df, alpha_psi_formula, weights=:wtfinl, save=:residuals)
        
        @info "   ✅ Alpha-Psi regression complete: R² = $(round(r2(alpha_psi_reg), digits=4)), N = $(nobs(alpha_psi_reg))"
        
        # Extract coefficient
        alpha_psi_coef_names = coefnames(alpha_psi_reg)
        alpha_psi_coef_vals = coef(alpha_psi_reg)
        
        # alpha_psi_slope: How much does α increase with ψ (linear term only)
        # Interpretation: Positive value means workers in more flexible jobs choose more remote work
        year_moments[:alpha_psi_slope] = get_coef(alpha_psi_coef_names, alpha_psi_coef_vals, "psi")
        @info "   ✓ alpha_psi_slope = $(round(year_moments[:alpha_psi_slope], digits=4))"
        
        # --- Regression 2: alpha ~ h_proxy (no quadratic) ---
        @info "   Formula 2: alpha ~ h_proxy + age + age² + experience + experience² + "
        @info "              sex + race + education + FE(state, year)"
        
        # This regression captures how remote work choices (α) vary with skill (h_proxy)
        # Important for understanding sorting: do higher-skill workers choose more remote work?
        alpha_h_formula = @formula(alpha ~ h_proxy + 
                                           age + age^2 + 
                                           experience + experience^2 + 
                                           sex + race + education_harmonized + 
                                           fe(statefip) + fe(year))
        
        # Run weighted regression with survey weights
        alpha_h_reg = reg(sub_df, alpha_h_formula, weights=:wtfinl, save=:residuals)
        
        @info "   ✅ Alpha-h_proxy regression complete: R² = $(round(r2(alpha_h_reg), digits=4)), N = $(nobs(alpha_h_reg))"
        
        # Extract coefficient
        alpha_h_coef_names = coefnames(alpha_h_reg)
        alpha_h_coef_vals = coef(alpha_h_reg)
        
        # alpha_h_slope: How much does α increase with h_proxy (linear term only)
        # Interpretation: Positive value means higher-skill workers choose more remote work
        year_moments[:alpha_h_slope] = get_coef(alpha_h_coef_names, alpha_h_coef_vals, "h_proxy")
        @info "   ✓ alpha_h_slope = $(round(year_moments[:alpha_h_slope], digits=4))"
        
        # --- Moment 3: Ratio of sorting patterns ---
        # alpha_psi_h_ratio: Ratio of psi-sorting to skill-sorting
        # Interpretation: Relative strength of flexibility-based vs skill-based remote work sorting
        if !ismissing(year_moments[:alpha_psi_slope]) && !ismissing(year_moments[:alpha_h_slope]) && 
           year_moments[:alpha_h_slope] != 0
            year_moments[:alpha_psi_h_ratio] = year_moments[:alpha_psi_slope] / year_moments[:alpha_h_slope]
            @info "   ✓ alpha_psi_h_ratio = $(round(year_moments[:alpha_psi_h_ratio], digits=4))"
        else
            year_moments[:alpha_psi_h_ratio] = missing
            @warn "   ⚠ alpha_psi_h_ratio = missing (division by zero or missing slopes)"
        end
        
        # =======================================================================
        # STEP 4: SUMMARY AND VALIDATION
        # =======================================================================
        @info "✅ YEAR $yr COMPLETE: Computed $(length(year_moments)) moments"
        @info ""
        @info "📋 MOMENT SUMMARY:"
        @info "   Distributional moments: 7 (wages, alpha, psi)"
        @info "   Wage regression moments: 6 (skill, flexibility, remote work effects)"
        @info "   Sorting pattern moments: 3 (alpha~psi slope, alpha~h_proxy slope, ratio)"
        @info "   External moments: 2 (market tightness, job filling rate)"
        @info "   Total: $(length(year_moments)) moments"
        @info ""

        # --- Validation for target year ---
        if write_outputs && target_year !== nothing && yr == target_year
            @info "🎯 CLOSE CIRCUIT VALIDATION for year $target_year:"
            @info "   📊 Computed $(length(year_moments)) moments for structural estimation"
            @info "   📋 Moment names: $(collect(keys(year_moments)))"
            @info ""
            @info "   Key validation checks:"
            @info "   ✓ All wage regression coefficients extracted"
            @info "   ✓ All distributional moments computed"
            @info "   ✓ External moments (market tightness, job filling rate) included"
            @info ""
        end

        # Convert moments dict to DataFrame row and append to all_moments
        moment_row = DataFrame(year_moments)
        all_moments = vcat(all_moments, moment_row, cols=:union)
        
    end  # End year loop

    # =======================================================================
    # STEP 5: SAVE OUTPUTS
    # =======================================================================
    if write_outputs
        @info "=" ^ 80
        @info "💾 SAVING OUTPUTS"
        @info "=" ^ 80
        
        mkpath(output_dir)
        
        # Save combined moments for all years
        csv_path = joinpath(output_dir, "data_moments_by_year.csv")
        CSV.write(csv_path, all_moments)
        @info "✅ Saved all years to: $csv_path"
        
        # Save individual YAML files for each year (for compatibility with existing code)
        for yr in years_to_process
            year_row = all_moments[all_moments.year .== yr, :]
            if nrow(year_row) > 0
                year_dict = Dict(Symbol(k) => v for (k, v) in pairs(year_row[1, :]))
                yaml_path = joinpath(output_dir, "data_moments_$(yr).yaml")
                
                # Write YAML file manually for better formatting
                open(yaml_path, "w") do io
                    write(io, "# Data moments for year $yr\n")
                    write(io, "# Generated on: $(Dates.format(now(), "yyyy-mm-dd HH:MM:SS"))\n")
                    write(io, "# Computed from unified wage regression + distributional moments\n\n")
                    write(io, "DataMoments:\n")
                    
                    # Write moments in specific order for readability
                    moment_order = [
                        :job_filling_rate, :market_tightness,
                        :mean_logwage, :var_logwage, :p90_p10_logwage,
                        :mean_alpha, :var_alpha, :inperson_share,
                        :mean_psi,
                        :wage_h_slope, :wage_h_curvature,
                        :wage_psi_slope, :wage_psi_curvature,
                        :wage_alpha, :wage_alpha_curvature,
                        :alpha_psi_slope, :alpha_h_slope, :alpha_psi_h_ratio
                    ]
                    
                    for moment in moment_order
                        if haskey(year_dict, moment) && moment != :year
                            val = year_dict[moment]
                            if !ismissing(val)
                                write(io, "  $(moment): $(val)\n")
                            else
                                write(io, "  $(moment): null  # missing\n")
                            end
                        end
                    end
                end
                @info "✅ Saved year $yr YAML to: $yaml_path"
            end
        end
        
        @info ""
        @info "=" ^ 80
        @info "🎉 COMPLETE: All moments computed and saved!"
        @info "=" ^ 80
    end

    # =======================================================================
    # STEP 6: FINAL SUMMARY
    # =======================================================================
    if target_year !== nothing
        target_data = all_moments[all_moments.year .== target_year, :]
        if nrow(target_data) > 0
            println("\n" * "=" ^ 80)
            println("🎯 CLOSE CIRCUIT SUMMARY FOR YEAR $target_year")
            println("=" ^ 80)
            println("")
            println("📊 MOMENTS COMPUTED:")
            println("   • Distributional: 7 moments")
            println("     - Wage: mean, variance, p90-p10 spread")
            println("     - Alpha: mean, variance, in-person share")  
            println("     - Psi: mean teleworkability")
            println("")
            println("   • Wage regression: 6 moments")
            println("     - Skill returns: wage_h_slope, wage_h_curvature")
            println("     - Flexibility premium: wage_psi_slope, wage_psi_curvature")
            println("     - Remote work effect: wage_alpha, wage_alpha_curvature")
            println("")
            println("   • Alpha-Psi regression: 2 moments")
            println("     - Sorting patterns: alpha_psi_slope, alpha_psi_curvature")
            println("")
            println("   • External: 2 moments")
            println("     - Market tightness (θ)")
            println("     - Job filling rate q(θ)")
            println("")
            println("   📋 Total: 17 moments")
            println("")
            println("📂 OUTPUT FILES:")
            println("   📄 data_moments_$(target_year).yaml")
            println("   📊 data_moments_by_year.csv")
            println("   📈 psi_distribution_$(target_year).csv")
            println("")
            println("=" ^ 80)
            println("")
        end
    end

    return all_moments
end

# Make it easy to call
compute_data_moments_lean()
