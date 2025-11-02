"""
verify_alpha_moments.jl

Quick script to verify the alpha moment computation matches data_moments_2019.yaml
"""

using CSV, DataFrames, Statistics, StatsBase

# Read the data
data_path = "/project/high_tech_ind/why_remote_work_stuck/data/processed/cps/cps__imputed_alpha_wage_present_reweighted.csv"
println("Reading data from: $data_path")
df = CSV.read(data_path, DataFrame)

println("\nOriginal data: $(nrow(df)) rows")
println("Columns: $(names(df))")

# Apply the filters from data_moments_lean.jl (lines 859-867)
# Note: Column names are uppercase in CSV
df = df[
    (.!ismissing.(df.ALPHA)) .& (.!ismissing.(df.psi)) .&
    (.!ismissing.(df.WTFINL)) .& (.!ismissing.(df.LOG_WAGE_REAL)) .& (isfinite.(df.LOG_WAGE_REAL)) .&
    (.!ismissing.(df.education_harmonized)) .& (.!ismissing.(df.YEAR)) .&
    (.!ismissing.(df.AGE)) .&
    (.!ismissing.(df.SEX)) .& (.!ismissing.(df.RACE)) .&
    (.!ismissing.(df.STATEFIP)) .& (.!ismissing.(df.IND)),
    :]

println("\nAfter filtering: $(nrow(df)) rows")

# Subset to 2019
df_2019 = df[df.YEAR .== 2019, :]
println("\n2019 data: $(nrow(df_2019)) rows")

# Compute weighted mean ALPHA for 2019
mean_alpha_2019 = mean(df_2019.ALPHA, Weights(df_2019.WTFINL))
println("\n=== 2019 ALPHA MOMENT ===")
println("Weighted mean ALPHA: $(round(mean_alpha_2019, digits=6))")
println("Expected (from data_moments_2019.yaml): 0.068934")
println("Match: $(abs(mean_alpha_2019 - 0.068934) < 0.001)")

# Compute weighted mean ALPHA for 2024
df_2024 = df[df.YEAR .== 2024, :]
println("\n2024 data: $(nrow(df_2024)) rows")
mean_alpha_2024 = mean(df_2024.ALPHA, Weights(df_2024.WTFINL))
println("\n=== 2024 ALPHA MOMENT ===")
println("Weighted mean ALPHA: $(round(mean_alpha_2024, digits=6))")
println("Expected (from data_moments_2024.yaml): 0.158196")
println("Match: $(abs(mean_alpha_2024 - 0.158196) < 0.001)")

# Show some basic statistics
println("\n=== ALPHA STATISTICS (2019) ===")
println("Min: $(minimum(df_2019.ALPHA))")
println("Max: $(maximum(df_2019.ALPHA))")
println("Unweighted mean: $(mean(df_2019.ALPHA))")
println("Weighted mean: $(mean_alpha_2019)")
println("Weighted std: $(sqrt(var(df_2019.ALPHA, Weights(df_2019.WTFINL), corrected=false)))")

println("\n=== ALPHA STATISTICS (2024) ===")
println("Min: $(minimum(df_2024.ALPHA))")
println("Max: $(maximum(df_2024.ALPHA))")
println("Unweighted mean: $(mean(df_2024.ALPHA))")
println("Weighted mean: $(mean_alpha_2024)")
println("Weighted std: $(sqrt(var(df_2024.ALPHA, Weights(df_2024.WTFINL), corrected=false)))")
