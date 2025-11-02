# =============================================================================
# data_moments_tables.jl
#
# Purpose: Generate tables for empirical moments analysis
# Author:  Mitchell Valdes-Bobes (Refactored by AI)  
# Date:    2025-09-02
#
# Notes:
#   - Standalone table generation module for data moments analysis
#   - Can be run independently after data_moments_core.jl
# =============================================================================

using DataFrames
using CSV
using Statistics
using StatsBase
using Printf
using Random

# Include core functions to access data if needed
include("data_moments_core.jl")

# -----------------------------------------------------------------------------
# § 1. Helper Functions for Table Generation
# -----------------------------------------------------------------------------

"""Load occupation minor group mapping from CSV file"""
function load_occupation_mapping(csv_path::String)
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

"""Map detailed occupation code to minor group title"""
function map_occupation_to_minor_group(occupation_code, occ_mapping::Dict{String, String})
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

# -----------------------------------------------------------------------------
# § 2. Quartile Analysis Functions
# -----------------------------------------------------------------------------

"""
    compute_quartile_characteristics_with_minor_groups(df::DataFrame, occ_csv_path::String)

Compute distribution of groups across ψ quartiles.
"""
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

# -----------------------------------------------------------------------------
# § 3. Table Formatting Functions
# -----------------------------------------------------------------------------

"""
    create_formatted_table_distributions(quartile_data::DataFrame, df_clean::DataFrame, output_path::Union{String, Nothing} = nothing)

Create formatted distribution table showing % of each group in each quartile.
"""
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

"""
    create_occupation_table_by_average_psi(df::DataFrame, occ_csv_path::String, output_path::Union{String, Nothing} = nothing)

Create occupation table ranked by average ψ.
"""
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

# -----------------------------------------------------------------------------
# § 4. Main Table Generation Function
# -----------------------------------------------------------------------------

"""
    generate_all_tables(; config_path::String="config/mpi_seach_frechet_config.yaml",
                         input_path::String="data/processed/cps/cps__imputed_alpha_wage_present_reweighted.csv",
                         occ_csv_path::String="data/aux/occ_minor_titles.csv",
                         output_dir::String="tables",
                         years::Vector{Int}=[2018, 2019, 2020, 2021, 2022, 2023, 2024])

Generate all tables by loading data and calling table generation functions.
Can be run standalone after data_moments_core.jl has been created.
"""
function generate_all_tables(;
    config_path::String="config/mpi_seach_frechet_config.yaml",
    input_path::String="data/processed/cps/cps__imputed_alpha_wage_present_reweighted.csv",
    occ_csv_path::String="data/aux/occ_minor_titles.csv",
    output_dir::String="tables",
    years::Vector{Int}=[2018, 2019, 2020, 2021, 2022, 2023, 2024]
)
    
    @info "📊 TABLE GENERATION MODE: Creating tables independently from moment computation"
    
    # Check if occupation mapping file exists
    if !isfile(occ_csv_path)
        @warn "Occupation mapping file not found at $occ_csv_path. Tables will be limited."
        return nothing
    end
    
    try
        @info "Running core data processing to get clean dataframe..."
        all_moments, df = compute_data_moments(
            config_path=config_path,
            input_path=input_path,
            years=years,
            write_outputs=false  # Don't write outputs, just get the data
        )
        
        @info "✅ Data processed successfully. Creating tables..."
        
        # Generate quartile analysis
        quartile_results = compute_quartile_characteristics_with_minor_groups(df, occ_csv_path)
        
        # Create tables directory
        mkpath(output_dir)
        
        # Generate formatted tables
        dist_table = create_formatted_table_distributions(
            quartile_results, 
            df, 
            joinpath(output_dir, "quartile_distribution.md")
        )
        
        occ_table = create_occupation_table_by_average_psi(
            df, 
            occ_csv_path, 
            joinpath(output_dir, "occupation_ranking.md")
        )
        
        @info "✅ All tables generated successfully!"
        @info "   📄 $(joinpath(output_dir, "quartile_distribution.md"))"
        @info "   📄 $(joinpath(output_dir, "occupation_ranking.md"))"
        
        return (dist_table, occ_table)
        
    catch e
        @error "Failed to generate tables: $e"
        rethrow(e)
    end
end

# Allow running this file directly for standalone table generation
if abspath(PROGRAM_FILE) == @__FILE__
    @info "📊 Running data_moments_tables.jl in standalone mode..."
    generate_all_tables()
end
