#!/usr/bin/env julia
# Quick script to regenerate just the wage_flexibility_residuals figure

using DataFrames
using Arrow
using Statistics
using StatsBase
using LaTeXStrings
using CairoMakie
using FixedEffectModels
using GLM
using Printf

# Load the main data moments plots functions
include("data_moments_plots.jl")

# Load data
@info "Loading data..."
df = load_cps_data()

@info "Creating wage-flexibility plot..."
table_wage_psi, latex_table_wage_psi, _, wage_psi_fig = create_wage_flexibility_plot(df)

# Save the figure
@info "Saving wage_flexibility_residuals figure..."
output_dir = "/project/high_tech_ind/why_remote_work_stuck/manuscript/figures"
save(joinpath(output_dir, "wage_flexibility_residuals.pdf"), wage_psi_fig)
save(joinpath(output_dir, "wage_flexibility_residuals.png"), wage_psi_fig)

@info "✅ Figure regenerated successfully!"
@info "   - $(joinpath(output_dir, "wage_flexibility_residuals.pdf"))"
@info "   - $(joinpath(output_dir, "wage_flexibility_residuals.png"))"
