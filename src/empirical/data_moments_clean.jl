# =============================================================================
# data_moments_clean.jl
#
# Purpose: Wrapper script that runs all data moments analysis components.
# Author:  Mitchell Valdes-Bobes (Refactored by AI)
# Date:    2025-09-02
#
# Notes:
#   - This script now coordinates the modular components:
#     * data_moments_core.jl - Core moment computation
#     * data_moments_plots.jl - Visualization
#     * data_moments_tables.jl - Table generation
#   - Can be run as before for full analysis, or components can be run separately
# =============================================================================

# Include the modular components
include("data_moments_core.jl")
include("data_moments_plots.jl")  
include("data_moments_tables.jl")

"""
    run_full_analysis(; kwargs...)

Run the complete data moments analysis: computation, plots, and tables.
This maintains backward compatibility with the original script.
"""
function run_full_analysis(; kwargs...)
    @info "🚀 FULL ANALYSIS MODE: Running complete data moments analysis"
    @info "   📊 Computing moments..."
    @info "   🎨 Generating plots..."
    @info "   📄 Creating tables..."
    
    # Run core computation
    all_moments, df = compute_data_moments(; kwargs...)
    
    # Generate plots
    generate_all_plots(; kwargs...)
    
    # Generate tables
    generate_all_tables(; kwargs...)
    
    @info "✅ Full analysis complete!"
    return all_moments, df
end

# Maintain backward compatibility by running full analysis when this file is executed
if abspath(PROGRAM_FILE) == @__FILE__
    run_full_analysis()
end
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
    # =============================================================================
    # Plotting
    
    # Plot 1: Weighted KDE of psi by year (psi > 0 only)
    fig1 = ModelPlotting.create_figure(type="wide")
    ax1 = ModelPlotting.create_axis(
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
            
            color_idx = mod(i-1, length(ModelPlotting.COLORS)) + 1
            lines!(ax1, kde_yr.x, kde_yr.density, color=ModelPlotting.COLORS[color_idx], linewidth=3, label=latexstring("$yr"))
        end
    end
    xlims!(ax1, 0, 1)
    Legend(fig1[2,1], ax1, orientation=:horizontal, tellwidth=false, tellheight=true)
    display(fig1)

    # Alternative Figure 1_1: Box plots of psi distribution by year
    fig1_1 = ModelPlotting.create_figure(type="wide")
    ax1_1 = ModelPlotting.create_axis(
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
            
            # Create boxplot for this year
            x_pos = fill(i, length(psi_sample))
            color_idx = mod(i-1, length(ModelPlotting.COLORS)) + 1
            boxplot!(ax1_1, x_pos, psi_sample, 
                    whiskerwidth = 1, 
                    width = 0.4,
                    color = (ModelPlotting.COLORS[color_idx], 0.65), 
                    whiskercolor = (ModelPlotting.COLORS[color_idx], 1),
                    mediancolor = :black)
        end
    end
    
    # Set x-axis labels and limits
    ax1_1.xticks = (1:length(years_sorted), latexstring.(string.(years_sorted)))
    ylims!(ax1_1, -0.1, 1.1)
    display(fig1_1)
    
    fig2 = ModelPlotting.create_figure(type="wide")
    ax2 = ModelPlotting.create_axis(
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

    barplot!(ax2, x_positions .- width/2, psi_zero_props_plot, width=width, color=(ModelPlotting.COLORS[1], 0.65), label=L"\psi = 0")
    barplot!(ax2, x_positions .+ width/2, psi_positive_props_plot, width=width, color=(ModelPlotting.COLORS[2], 0.65), label=L"\psi > 0")

    ax2.xticks = (x_positions, year_labels)
    ylims!(ax2, 0, 1)
    Legend(fig2[2,1], ax2, orientation=:horizontal, tellwidth=false, tellheight=true)
    display(fig2)

    # Save figures if output directory exists
    if write_outputs
        save(joinpath("figures", "psi_distribution_by_year.pdf"), fig1)
        save(joinpath("figures", "psi_distribution_by_year.png"), fig1)
        save(joinpath("figures", "psi_distribution_by_year_box.pdf"), fig1_1)
        save(joinpath("figures", "psi_distribution_by_year_box.png"), fig1_1)
        save(joinpath("figures", "psi_proportions_by_year.pdf"), fig2)
        save(joinpath("figures", "psi_proportions_by_year.png"), fig2)
        @info "Saved psi distribution plots to figures/"
    end

    # --- 2. Moment Calculation Loop ---dis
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

    return all_moments
end

compute_data_moments()


# Add this function to compute characteristics by ψ quartiles
function load_occupation_mapping(csv_path::String)
    """Load occupation minor group mapping from CSV file"""
    occ_df = CSV.read(csv_path, DataFrame)
    
    # Create mapping dictionary from minor group code to title
    occ_mapping = Dict{String, String}()
    for row in eachrow(occ_df)
        # Extract the first part of the minor group code (e.g., "11-1000" -> "11-1")
        minor_code = string(row."Minor Group")
        title = row.Title
        occ_mapping[minor_code] = title
    end
    
    return occ_mapping
end

function map_occupation_to_minor_group(occupation_code, occ_mapping::Dict{String, String})
    """Map detailed occupation code to minor group title"""
    if ismissing(occupation_code) || occupation_code == ""
        return "Unknown"
    end
    
    occ_str = string(occupation_code)
    
    # Replace last 3 characters with zeros (e.g., "11-1234" -> "11-1000")
    if length(occ_str) >= 6  # Minimum length for format "XX-XXXX"
        minor_key = occ_str[1:end-3] * "000"
        if haskey(occ_mapping, minor_key)
            return occ_mapping[minor_key]
        end
    end
    
    return "Other/Unknown"
end

function compute_quartile_characteristics_with_minor_groups(df::DataFrame, occ_csv_path::String)
    @info "Computing distribution of groups across ψ quartiles..."
    
    # Load occupation mapping
    occ_mapping = load_occupation_mapping(occ_csv_path)
    
    # Create quartiles based on weighted distribution of ψ
    df_clean = filter(row -> !ismissing(row.psi) && !ismissing(row.wtfinl) && row.wtfinl > 0 && 
                           !ismissing(row.logwage) && isfinite(row.logwage), df)
    
    @info "After filtering: $(nrow(df_clean)) observations"
    
    # Map occupations to minor groups
    df_clean.occupation_minor = map(occ -> map_occupation_to_minor_group(occ, occ_mapping), df_clean.occupation)
    
    # Calculate weighted quartile cutoffs
    psi_values = df_clean.psi
    weights = df_clean.wtfinl
    
    @info "ψ range: $(minimum(psi_values)) to $(maximum(psi_values))"
    
    quartile_cutoffs = [
        weighted_quantile(psi_values, weights, 0.25),
        weighted_quantile(psi_values, weights, 0.5), 
        weighted_quantile(psi_values, weights, 0.75),
        maximum(psi_values)
    ]
    
    @info "Quartile cutoffs: $quartile_cutoffs"
    
    # Simple quartile assignment based on cutoffs
    df_clean.psi_quartile = map(df_clean.psi) do psi_val
        if psi_val <= quartile_cutoffs[1]
            return 1
        elseif psi_val <= quartile_cutoffs[2]
            return 2
        elseif psi_val <= quartile_cutoffs[3]
            return 3
        else
            return 4
        end
    end
    
    # Check quartile distribution
    quartile_counts = combine(groupby(df_clean, :psi_quartile), nrow => :count)
    @info "Quartile distribution: $quartile_counts"
    
    # Initialize results DataFrame
    results = DataFrame()
    
    # First, compute overall characteristics for each quartile (for summary statistics)
    for q in [1, 2, 3, 4, 0]  # 0 represents "All Workers"
        if q == 0
            subset = df_clean
            quartile_name = "All Workers"
        else
            subset = filter(row -> row.psi_quartile == q, df_clean)
            quartile_name = q == 1 ? "Lowest 25%" : 
                           q == 2 ? "2nd Quartile" :
                           q == 3 ? "3rd Quartile" : "Highest 25%"
        end
        
        if nrow(subset) == 0
            @warn "No observations in quartile $q ($quartile_name)"
            continue
        end
        
        @info "Processing quartile $q ($quartile_name): $(nrow(subset)) observations"
        
        # Calculate weighted characteristics
        w = Weights(subset.wtfinl)
        
        # Convert hourly wage (clamp extreme values to prevent Inf)
        hourly_wages = exp.(clamp.(subset.logwage, -10, 10))
        
        char_dict = Dict{String, Any}(
            "Category" => "Overall",
            "Group" => quartile_name,
            "Variable" => "Summary Statistics",
            
            # Panel A: Worker Characteristics
            "Mean_Hourly_Wage" => mean(hourly_wages, w),
            "Bachelor_Plus_Pct" => mean(subset.educ_ba .|| subset.educ_graduate, w) * 100,
            "Some_College_Pct" => mean(subset.educ_some_college, w) * 100,
            "HS_Or_Less_Pct" => mean(subset.educ_less_hs .|| subset.educ_hs, w) * 100,
            "Mean_Age" => mean(subset.age, w),
            "Percent_Female" => mean(subset.sex_female, w) * 100,
            
            # Panel B: Job Characteristics  
            "Mean_Experience" => mean(subset.experience, w),
            "Mean_Alpha" => mean(subset.alpha, w),
            "Remote_Share_Pct" => mean(subset.is_remote, w) * 100,
            "Hybrid_Share_Pct" => mean(subset.is_hybrid, w) * 100,
            "Inperson_Share_Pct" => mean(subset.is_inperson, w) * 100
        )
        
        push!(results, char_dict, cols=:union)
    end
    
    # Now compute distributions: what % of each group is in each quartile
    
    # Education distributions
    education_groups = [
        ("Bachelor_Plus", df_clean.educ_ba .|| df_clean.educ_graduate),
        ("Some_College", df_clean.educ_some_college),
        ("HS_Or_Less", df_clean.educ_less_hs .|| df_clean.educ_hs)
    ]
    
    for (educ_name, educ_indicator) in education_groups
        educ_subset = df_clean[educ_indicator, :]
        if nrow(educ_subset) > 0
            educ_total_weight = sum(educ_subset.wtfinl)
            
            char_dict = Dict{String, Any}(
                "Category" => "Education",
                "Group" => educ_name,
                "Variable" => "Quartile Distribution"
            )
            
            for q in 1:4
                quartile_weight = sum(educ_subset.wtfinl[educ_subset.psi_quartile .== q])
                quartile_pct = (quartile_weight / educ_total_weight) * 100
                
                quartile_name = q == 1 ? "Lowest 25%" : 
                               q == 2 ? "2nd Quartile" :
                               q == 3 ? "3rd Quartile" : "Highest 25%"
                char_dict[quartile_name] = quartile_pct
            end
            
            push!(results, char_dict, cols=:union)
        end
    end
    
    # Gender distributions
    gender_groups = [
        ("Male", df_clean.sex_male),
        ("Female", df_clean.sex_female)
    ]
    
    for (gender_name, gender_indicator) in gender_groups
        gender_subset = df_clean[gender_indicator, :]
        if nrow(gender_subset) > 0
            gender_total_weight = sum(gender_subset.wtfinl)
            
            char_dict = Dict{String, Any}(
                "Category" => "Gender",
                "Group" => gender_name,
                "Variable" => "Quartile Distribution"
            )
            
            for q in 1:4
                quartile_weight = sum(gender_subset.wtfinl[gender_subset.psi_quartile .== q])
                quartile_pct = (quartile_weight / gender_total_weight) * 100
                
                quartile_name = q == 1 ? "Lowest 25%" : 
                               q == 2 ? "2nd Quartile" :
                               q == 3 ? "3rd Quartile" : "Highest 25%"
                char_dict[quartile_name] = quartile_pct
            end
            
            push!(results, char_dict, cols=:union)
        end
    end
    
    # Industry distributions
    industries = unique(skipmissing(df_clean.industry))
    for industry in industries
        industry_subset = df_clean[df_clean.industry .== industry, :]
        if nrow(industry_subset) > 50  # Only include industries with sufficient observations
            industry_total_weight = sum(industry_subset.wtfinl)
            
            char_dict = Dict{String, Any}(
                "Category" => "Industry",
                "Group" => string(industry),
                "Variable" => "Quartile Distribution"
            )
            
            for q in 1:4
                quartile_weight = sum(industry_subset.wtfinl[industry_subset.psi_quartile .== q])
                quartile_pct = (quartile_weight / industry_total_weight) * 100
                
                quartile_name = q == 1 ? "Lowest 25%" : 
                                q == 2 ? "2nd Quartile" :
                                q == 3 ? "3rd Quartile" : "Highest 25%"
                char_dict[quartile_name] = quartile_pct
            end
            
            push!(results, char_dict, cols=:union)
        end
    end
    
    # Occupation minor group distributions
    minor_groups = unique(skipmissing(df_clean.occupation_minor))
    for minor_group in minor_groups
        if minor_group != "Other/Unknown"
            occ_subset = df_clean[df_clean.occupation_minor .== minor_group, :]
            if nrow(occ_subset) > 50  # Only include occupations with sufficient observations
                occ_total_weight = sum(occ_subset.wtfinl)
                
                char_dict = Dict{String, Any}(
                    "Category" => "Occupation",
                    "Group" => minor_group,
                    "Variable" => "Quartile Distribution"
                )
                
                for q in 1:4
                    quartile_weight = sum(occ_subset.wtfinl[occ_subset.psi_quartile .== q])
                    quartile_pct = (quartile_weight / occ_total_weight) * 100
                    
                    quartile_name = q == 1 ? "Lowest 25%" : 
                                    q == 2 ? "2nd Quartile" :
                                    q == 3 ? "3rd Quartile" : "Highest 25%"
                    char_dict[quartile_name] = quartile_pct
                end
                
                push!(results, char_dict, cols=:union)
            end
        end
    end
    
    return results
end

function create_formatted_table_distributions(quartile_data::DataFrame, df_clean::DataFrame, output_path::Union{String, Nothing} = nothing)
    @info "Creating formatted distribution table..."
    
    # Separate the data by category
    overall_data = filter(row -> row.Category == "Overall", quartile_data)
    education_data = filter(row -> row.Category == "Education", quartile_data)
    gender_data = filter(row -> row.Category == "Gender", quartile_data)
    industry_data = filter(row -> row.Category == "Industry", quartile_data)
    
    # Calculate total weighted counts for each group
    total_weight = sum(df_clean.wtfinl)
    
    # Create markdown table
    markdown_lines = []
    quartile_order = ["Lowest 25%", "2nd Quartile", "3rd Quartile", "Highest 25%"]
    
    # Header with better formatting
    header = "| Group | " * join(quartile_order, " | ") * " |"
    push!(markdown_lines, header)
    
    # Separator line
    separator = "|:------|" * repeat(":------:|", length(quartile_order))
    push!(markdown_lines, separator)
    
    # Education Section
    push!(markdown_lines, "| **Education Distribution** | | | | |")
    for row in eachrow(education_data)
        # Calculate counts for this education group
        group_name = row.Group
        if group_name == "Bachelor_Plus"
            group_subset = df_clean[df_clean.educ_ba .|| df_clean.educ_graduate, :]
            display_name = "Bachelor's+"
        elseif group_name == "Some_College"
            group_subset = df_clean[df_clean.educ_some_college, :]
            display_name = "Some College/Associate"
        elseif group_name == "HS_Or_Less"
            group_subset = df_clean[df_clean.educ_less_hs .|| df_clean.educ_hs, :]
            display_name = "High School or Less"
        else
            continue
        end
        
        group_weight = sum(group_subset.wtfinl)
        group_pct = (group_weight / total_weight) * 100
        
        row_line = "| $(display_name) ($(@sprintf("%.1f%%", group_pct)))"
        for quartile in quartile_order
            if haskey(row, quartile) && !ismissing(row[quartile])
                formatted_val = @sprintf("%.1f%%", row[quartile])
            else
                formatted_val = "—"
            end
            row_line *= " | $(formatted_val)"
        end
        row_line *= " |"
        push!(markdown_lines, row_line)
    end
    
    # Gender Section
    push!(markdown_lines, "| | | | | |")
    push!(markdown_lines, "| **Gender Distribution** | | | | |")
    for row in eachrow(gender_data)
        group_name = row.Group
        if group_name == "Male"
            group_subset = df_clean[df_clean.sex_male, :]
        elseif group_name == "Female"
            group_subset = df_clean[df_clean.sex_female, :]
        else
            continue
        end
        
        group_weight = sum(group_subset.wtfinl)
        group_pct = (group_weight / total_weight) * 100
        
        row_line = "| $(group_name) ($(@sprintf("%.1f%%", group_pct)))"
        for quartile in quartile_order
            if haskey(row, quartile) && !ismissing(row[quartile])
                formatted_val = @sprintf("%.1f%%", row[quartile])
            else
                formatted_val = "—"
            end
            row_line *= " | $(formatted_val)"
        end
        row_line *= " |"
        push!(markdown_lines, row_line)
    end
    
    # Top Industries Section (ranked by % in highest quartile)
    push!(markdown_lines, "| | | | | |")
    push!(markdown_lines, "| **Top Industries (by % in Highest Quartile)** | | | | |")
    
    # Sort industries by their share in the highest quartile
    industry_highest = []
    for row in eachrow(industry_data)
        if haskey(row, "Highest 25%") && !ismissing(row["Highest 25%"])
            push!(industry_highest, (row.Group, row["Highest 25%"], row))
        end
    end
    sort!(industry_highest, by=x->x[2], rev=true)
    
    for (industry_name, highest_pct, row) in industry_highest[1:min(10, length(industry_highest))]
        clean_name = titlecase(replace(industry_name, "_" => " "))
        
        # Calculate counts for this industry
        industry_subset = df_clean[df_clean.industry .== industry_name, :]
        industry_weight = sum(industry_subset.wtfinl)
        industry_pct = (industry_weight / total_weight) * 100
        
        row_line = "| $(clean_name) ($(@sprintf("%.1f%%", industry_pct)))"
        for quartile in quartile_order
            if haskey(row, quartile) && !ismissing(row[quartile])
                formatted_val = @sprintf("%.1f%%", row[quartile])
            else
                formatted_val = "—"
            end
            row_line *= " | $(formatted_val)"
        end
        row_line *= " |"
        push!(markdown_lines, row_line)
    end
    
    # Add table caption
    push!(markdown_lines, "")
    push!(markdown_lines, ": Distribution of demographic and industry groups across \$\\psi\$ quartiles. Numbers in parentheses show overall share of workforce. {#tbl-quartile-distribution tbl-colwidths=\"[60,10,10,10,10]\"}")
    
    # Join all lines
    markdown_table = join(markdown_lines, "\n")
    
    # Save to file or print to console
    if output_path !== nothing
        # Create tables directory if it doesn't exist
        tables_dir = dirname(output_path)
        if !isdir(tables_dir)
            mkpath(tables_dir)
        end
        
        open(output_path, "w") do file
            write(file, markdown_table)
        end
        @info "Saved distribution table to $output_path"
    else
        # Print markdown table to console
        println("\n" * "="^120)
        println("TABLE: Distribution of Groups Across ψ Quartiles (% of each group in each quartile)")
        println("="^120)
        println(markdown_table)
        println("="^120)
        @info "Printed distribution table to console"
    end
    
    return markdown_table
end

function create_occupation_table_by_average_psi(df::DataFrame, occ_csv_path::String, output_path::Union{String, Nothing} = nothing)
    @info "Creating occupation table ranked by average ψ..."
    
    # Load occupation mapping
    occ_mapping = load_occupation_mapping(occ_csv_path)
    
    # Filter and prepare data
    df_clean = filter(row -> !ismissing(row.psi) && !ismissing(row.wtfinl) && row.wtfinl > 0 && 
                            !ismissing(row.logwage) && isfinite(row.logwage), df)
    
    # Map occupations to minor groups
    df_clean.occupation_minor = map(occ -> map_occupation_to_minor_group(occ, occ_mapping), df_clean.occupation)
    
    # Calculate total workforce for percentages
    total_weight = sum(df_clean.wtfinl)
    
    # Calculate average psi for each occupation
    occupation_stats = []
    
    minor_groups = unique(skipmissing(df_clean.occupation_minor))
    for minor_group in minor_groups
        if minor_group != "Other/Unknown"
            occ_subset = df_clean[df_clean.occupation_minor .== minor_group, :]
            if nrow(occ_subset) > 50  # Only include occupations with sufficient observations
                
                # Calculate weighted average psi for this occupation
                w = Weights(occ_subset.wtfinl)
                avg_psi = mean(occ_subset.psi, w)
                occ_weight = sum(occ_subset.wtfinl)
                occ_share = (occ_weight / total_weight) * 100
                occ_count = nrow(occ_subset)
                
                push!(occupation_stats, (minor_group, avg_psi, occ_share, occ_count))
            end
        end
    end
    
    # Sort by average psi
    sort!(occupation_stats, by=x->x[2], rev=true)
    
    # Calculate summary statistics
    # Average psi for occupations with psi > 0
    positive_psi_stats = filter(x -> x[2] > 0, occupation_stats)
    if !isempty(positive_psi_stats)
        # Weight by employment share for overall average
        total_positive_weight = sum(x[3] for x in positive_psi_stats)
        weighted_avg_psi = sum(x[2] * x[3] for x in positive_psi_stats) / total_positive_weight
    else
        weighted_avg_psi = 0.0
    end
    
    # Percentage of employment with psi = 0
    zero_psi_stats = filter(x -> x[2] == 0, occupation_stats)
    pct_employment_zero_psi = sum(x[3] for x in zero_psi_stats)
    
    # Get occupations with psi = 0 and randomly sample 10
    Random.seed!(42)  # For reproducibility
    zero_psi_sample = if length(zero_psi_stats) > 10
        StatsBase.sample(zero_psi_stats, 10, replace=false)
    else
        zero_psi_stats
    end
    
    # Create markdown table with 4 columns
    markdown_lines = []
    
    # Header
    header = "| Top 10 Occupations | Avg \$\\psi\$ | Sample of Occupations with \$\\psi\$ = 0 |"
    push!(markdown_lines, header)
    
    # Separator line
    separator = "|:------|:------:|:------|"
    push!(markdown_lines, separator)
    
    # Summary row
    summary_left = "\$\\mathbb{E}[\\psi \\mid \\psi > 0] = $(@sprintf("%.3f", weighted_avg_psi))\$"
    summary_right = "Share \$\\psi = 0\$: $(@sprintf("%.1f%%", pct_employment_zero_psi))"
    
    # Get top 10 
    top_10 = occupation_stats[1:min(10, length(occupation_stats))]
    
    # Create rows with top 10 and zero psi sample side by side
    max_rows = max(length(top_10), length(zero_psi_sample))
    
    for i in 1:max_rows
        row_line = "|"
        
        # Top 10 occupation
        if i <= length(top_10)
            occ_name, avg_psi, occ_share, occ_count = top_10[i]
            formatted_name = "$(occ_name)"
            row_line *= " $(formatted_name) | $(@sprintf("%.3f", avg_psi)) |"
        else
            row_line *= " | |"
        end
        
        # Zero psi sample occupation
        if i <= length(zero_psi_sample)
            occ_name, avg_psi, occ_share, occ_count = zero_psi_sample[i]
            formatted_name = "$(occ_name)"
            row_line *= " $(formatted_name) |"
        else
            row_line *= " |"
        end
        
        push!(markdown_lines, row_line)
    end
    
    # Add separator line before summaries
    push!(markdown_lines, "| | | |")
    push!(markdown_lines, "| $(summary_left) | | $(summary_right) |")
    # Add table caption
    push!(markdown_lines, "")
    push!(markdown_lines, ": Occupations ranked by average remote work efficiency (\$\\psi\$). {#tbl-occupation-ranking tbl-colwidths=\"[45,10,45]\"}")
    
    # Join all lines
    markdown_table = join(markdown_lines, "\n")
    
    # Save to file or print to console
    if output_path !== nothing
        # Create tables directory if it doesn't exist
        tables_dir = dirname(output_path)
        if !isdir(tables_dir)
            mkpath(tables_dir)
        end
        
        open(output_path, "w") do file
            write(file, markdown_table)
        end
        @info "Saved occupation table to $output_path"
    else
        # Print markdown table to console
        println("\n" * "="^80)
        println("TABLE: Top 10 and Bottom 10 Occupations by Average ψ")
        println("="^80)
        println(markdown_table)
        println("="^80)
        @info "Printed occupation table to console"
    end
    
    return markdown_table
end


# Add this to your main function after computing moments but before the return statement
occ_csv_path = "data/aux/occ_minor_titles.csv"
quartile_results = compute_quartile_characteristics_with_minor_groups(df, occ_csv_path)

# Create tables directory and save tables with proper formatting
tables_dir = "tables"
create_formatted_table_distributions(quartile_results, df, joinpath(tables_dir, "quartile_distribution.md"))

# Create separate occupation table ranked by average psi
create_occupation_table_by_average_psi(df, occ_csv_path, joinpath(tables_dir, "occupation_ranking.md"))