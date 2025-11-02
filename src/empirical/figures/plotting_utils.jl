# =============================================================================
# plotting_utils.jl
#
# Purpose: Shared utilities for creating publication-ready figures
# Author:  Mitchell Valdes-Bobes
# Date:    2025-02-12
#
# Provides:
# - Standardized figure/axis creation
# - Consistent styling (fonts, colors, sizes)
# - Helper functions for common plot operations
# =============================================================================

using CairoMakie
using Printf

# Define constants (use global scope to avoid redefinition warnings)
global COLORS = [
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

global BACKGROUND_COLOR = :white
global FONT_CHOICE = "CMU Serif"
global FONT_SIZE_MANUSCRIPT = 14
global FONT_SIZE_PRESENTATION = 24
global FONT_SIZE = FONT_SIZE_PRESENTATION

global FIGURE_OUTPUT_DIR = "figures/output"
global PRESENTATION_OUTPUT_DIR = "figures/presentation"
global TABLE_OUTPUT_DIR = "tables/output"

# Presentation mode flag - set to true for larger fonts and simpler labels
global PRESENTATION_MODE = false

# Label mappings: Greek/technical -> Plain English for presentations
global LABEL_MAPPINGS = Dict(
    # Variables
    "ψ" => "Remote Efficiency",
    "α" => "Remote Work Share",
    "ĥ" => "Worker Skill",
    "h" => "Worker Skill",
    "w" => "Wage",
    
    # Full labels
    "Teleworkability (ψ)" => "Job Remote Efficiency",
    "Remote Work Intensity (α)" => "Remote Work Share",
    "Remote Work Share (α)" => "Remote Work Share",
    "Remote Efficiency (ψ)" => "Job Remote Efficiency",
    "Skill Proxy (ĥ)" => "Worker Skill Level",
    "Log Real Wage" => "Wage (log scale)",
    "Mean Log Real Wage" => "Average Wage (log scale)",
    
    # Work arrangements
    "In-person (α ≤ 0.2)" => "Fully In-Office",
    "Hybrid (0.2 < α < 0.8)" => "Hybrid Work",
    "Remote (α ≥ 0.8)" => "Fully Remote",
    
    # Statistical terms
    "Density" => "Frequency",
    "IQR (25th-75th)" => "Middle 50%",
)

# -----------------------------------------------------------------------------
# Label Translation
# -----------------------------------------------------------------------------

"""
    translate_label(label::String; use_plain=PRESENTATION_MODE)

Translate technical/Greek labels to plain English for presentations.

# Arguments
- `label::String`: Original label (may contain Greek letters or technical terms)
- `use_plain::Bool`: If true, translate to plain English (default: PRESENTATION_MODE)

# Returns
- `String`: Translated label (or original if no translation exists)
"""
function translate_label(label::String; use_plain::Bool=PRESENTATION_MODE)
    if !use_plain
        return label
    end
    
    # Try exact match first
    if haskey(LABEL_MAPPINGS, label)
        return LABEL_MAPPINGS[label]
    end
    
    # Try replacing Greek letters within the string
    result = label
    for (greek, plain) in LABEL_MAPPINGS
        result = replace(result, greek => plain)
    end
    
    return result
end

# -----------------------------------------------------------------------------
# Figure Creation
# -----------------------------------------------------------------------------

"""
    create_figure(; type="normal", presentation=PRESENTATION_MODE)

Create a standardized figure with consistent sizing.

# Arguments
- `type::String`: Figure type - "normal", "wide", "tall", "ultrawide", "ultra"
- `presentation::Bool`: If true, use presentation-optimized settings

# Returns
- `Figure`: Configured figure with standardized styling
"""
function create_figure(; type="normal", presentation::Bool=PRESENTATION_MODE)
    # Adjust sizes for presentation mode
    size_multiplier = presentation ? 1.2 : 1.0
    
    size, scale = if type == "wide"
        (Int(1200 * size_multiplier), Int(800 * size_multiplier)), 1.5
    elseif type == "tall"
        (Int(800 * size_multiplier), Int(1200 * size_multiplier)), 1.5
    elseif type == "ultrawide"
        (Int(1400 * size_multiplier), Int(600 * size_multiplier)), 1.5
    elseif type == "ultra"
        (Int(1600 * size_multiplier), Int(1200 * size_multiplier)), 1.5
    else
        (Int(800 * size_multiplier), Int(600 * size_multiplier)), 1.0
    end
    
    # Use larger font size multiplier in presentation mode
    font_multiplier = presentation ? 1.3 : 1.0
    
    return Figure(
        size = size,
        fontsize = FONT_SIZE * scale * font_multiplier,
        backgroundcolor = BACKGROUND_COLOR,
        fonts = (; regular=FONT_CHOICE, italic=FONT_CHOICE, bold=FONT_CHOICE)
    )
end

"""
    create_axis(position, title, xlabel, ylabel; presentation=PRESENTATION_MODE)

Create a standardized axis with consistent styling.

# Arguments
- `position`: Grid position in figure (e.g., fig[1,1])
- `title`: Plot title (can be LaTeX string)
- `xlabel`: X-axis label
- `ylabel`: Y-axis label
- `presentation::Bool`: If true, use presentation-optimized settings

# Returns
- `Axis`: Configured axis with standardized styling
"""
function create_axis(position, title, xlabel, ylabel; presentation::Bool=PRESENTATION_MODE)
    # Translate labels if in presentation mode
    title_text = translate_label(title, use_plain=presentation)
    xlabel_text = translate_label(xlabel, use_plain=presentation)
    ylabel_text = translate_label(ylabel, use_plain=presentation)
    
    # Larger multipliers for presentation
    font_mult = presentation ? 1.4 : 1.0
    tick_mult = presentation ? 1.0 : 0.8  # Don't shrink ticks in presentation mode
    
    return Axis(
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
        backgroundcolor = BACKGROUND_COLOR,
        xgridcolor = (:gray, 0.2),
        ygridcolor = (:gray, 0.2),
        xgridwidth = 0.5,
        ygridwidth = 0.5,
    )
end

# -----------------------------------------------------------------------------
# Saving
# -----------------------------------------------------------------------------

"""
    save_figure(fig, filename; output_dir=FIGURE_OUTPUT_DIR, formats=["png", "pdf"], 
                presentation=PRESENTATION_MODE)

Save figure to multiple formats.

# Arguments
- `fig`: Figure object to save
- `filename`: Base filename (without extension)
- `output_dir`: Output directory (default: FIGURE_OUTPUT_DIR or PRESENTATION_OUTPUT_DIR)
- `formats`: Vector of formats to save
- `presentation::Bool`: If true, save to presentation directory with "_presentation" suffix
"""
function save_figure(fig, filename; 
                     output_dir::Union{String,Nothing}=nothing, 
                     formats=["png", "pdf"],
                     presentation::Bool=PRESENTATION_MODE)
    # Determine output directory
    if output_dir === nothing
        output_dir = presentation ? PRESENTATION_OUTPUT_DIR : FIGURE_OUTPUT_DIR
    end
    
    # Add presentation suffix if in presentation mode
    file_suffix = presentation ? "_presentation" : ""
    
    mkpath(output_dir)
    
    for fmt in formats
        filepath = joinpath(output_dir, "$(filename)$(file_suffix).$fmt")
        save(filepath, fig)
        @info "Saved: $filepath"
    end
end

# -----------------------------------------------------------------------------
# Color Helpers
# -----------------------------------------------------------------------------

"""Get color by index (cycles through COLORS)."""
get_color(i::Int) = COLORS[mod1(i, length(COLORS))]

"""Get multiple colors."""
get_colors(n::Int) = [get_color(i) for i in 1:n]

# -----------------------------------------------------------------------------
# Formatting Helpers
# -----------------------------------------------------------------------------

"""Format number with specified decimal places."""
format_number(x; digits=2) = @sprintf("%.*f", digits, x)

"""Format as percentage."""
format_percent(x; digits=1) = @sprintf("%.*f%%", digits, 100*x)

"""Format large numbers with commas."""
function format_with_commas(x::Real)
    s = string(round(Int, x))
    n = length(s)
    parts = String[]
    for i in n:-3:1
        push!(parts, s[max(1,i-2):i])
    end
    return join(reverse(parts), ",")
end

export create_figure, create_axis, save_figure
export get_color, get_colors
export format_number, format_percent, format_with_commas
export translate_label
export COLORS, FONT_SIZE, FIGURE_OUTPUT_DIR, PRESENTATION_OUTPUT_DIR, TABLE_OUTPUT_DIR
export PRESENTATION_MODE, LABEL_MAPPINGS
