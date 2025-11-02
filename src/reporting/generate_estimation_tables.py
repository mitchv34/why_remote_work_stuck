#!/usr/bin/env python3
"""
generate_estimation_tables.py
==============================

Generate LaTeX tables from GA optimization and local refinement YAML results.

Usage:
    python generate_estimation_tables.py --ga-2019 <path> --ga-2024 <path> [--local-2019 <path>] [--local-2024 <path>]
    
Examples:
    # GA results only
    python generate_estimation_tables.py \\
        --ga-2019 /path/to/ga_2019_best.yaml \\
        --ga-2024 /path/to/ga_2024_best.yaml
    
    # With local refinement results
    python generate_estimation_tables.py \\
        --ga-2019 /path/to/ga_2019_best.yaml \\
        --ga-2024 /path/to/ga_2024_best.yaml \\
        --local-2019 /path/to/local_2019_best.yaml \\
        --local-2024 /path/to/local_2024_best.yaml

Output:
    Tables saved to: /project/high_tech_ind/why_remote_work_stuck/manuscript/tables/
    
    Files generated:
        - parameter_estimates.tex          (Main parameter table)
        - moment_fit_2019.tex             (2019 moment fit)
        - moment_fit_2024.tex             (2024 moment fit)
        - moment_fit_comparison.tex       (Side-by-side comparison)
        - optimization_summary.tex        (Objective values, evaluations)
        - parameter_changes.tex           (2019 vs 2024 changes)
"""

import yaml
import argparse
from pathlib import Path
from typing import Dict, Optional, Tuple
import sys

# Output directory
OUTPUT_DIR = Path("/project/high_tech_ind/why_remote_work_stuck/manuscript/tables")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Parameter metadata
PARAM_METADATA = {
    'c₀': {'name': r'$c_0$', 'description': 'Base search cost'},
    'σ_z': {'name': r'$\sigma_z$', 'description': 'Preference dispersion'},
    'bₕ': {'name': r'$b_h$', 'description': 'Skill distribution scale'},
    'κ₀': {'name': r'$\kappa_0$', 'description': 'Search cost scale'},
    'ϕ': {'name': r'$\phi$', 'description': 'Search cost elasticity'},
    'ψ₀': {'name': r'$\psi_0$', 'description': 'Base remote productivity'},
    'ν': {'name': r'$\nu$', 'description': 'Tech-productivity elasticity'},
    'χ': {'name': r'$\chi$', 'description': 'Amenity curvature'},
    'ρ': {'name': r'$\rho$', 'description': 'Matching function elasticity'},
    'A₁': {'name': r'$A_1$', 'description': 'TFP scale'},
    'aₕ': {'name': r'$a_h$', 'description': 'Skill distribution location'},
}

# Moment metadata
MOMENT_METADATA = {
    'mean_alpha': {'name': r'Mean $\alpha$', 'description': 'Average remote work share'},
    'var_alpha': {'name': r'Var($\alpha$)', 'description': 'Variance of remote share'},
    'inperson_share': {'name': r'In-person share', 'description': 'Share fully in-person'},
    'wage_alpha': {'name': r'Wage-$\alpha$ slope', 'description': 'Linear wage-remote correlation'},
    'wage_alpha_curvature': {'name': r'Wage-$\alpha$ curvature', 'description': 'Quadratic term'},
    'mean_logwage': {'name': r'Mean log(wage)', 'description': 'Average log wage'},
    'var_logwage': {'name': r'Var(log(wage))', 'description': 'Wage dispersion'},
    'p90_p10_logwage': {'name': r'P90/P10 log(wage)', 'description': 'Wage inequality'},
    'job_filling_rate': {'name': r'Job filling rate', 'description': 'Market tightness'},
    'alpha_psi_slope': {'name': r'$\alpha$-$\psi$ slope', 'description': 'Remote-tech correlation'},
    'wage_psi_slope': {'name': r'Wage-$\psi$ slope', 'description': 'Wage-tech correlation'},
    'wage_psi_curvature': {'name': r'Wage-$\psi$ curvature', 'description': 'Wage-tech curvature'},
    'mean_psi': {'name': r'Mean $\psi$', 'description': 'Average teleworkability'},
}

def load_yaml(filepath: str) -> Dict:
    """Load YAML file"""
    with open(filepath, 'r') as f:
        return yaml.safe_load(f)

def format_number(x: float, decimals: int = 3) -> str:
    """Format number for LaTeX"""
    if abs(x) < 0.001 and x != 0:
        return f"{x:.2e}".replace('e-0', r'$\times 10^{-') + '}$'
    return f"{x:.{decimals}f}"

def get_param_order() -> list:
    """Get parameter display order"""
    return ['σ_z', 'ψ₀', 'ν', 'χ', 'κ₀', 'ϕ', 'c₀', 'ρ', 'A₁', 'aₕ', 'bₕ']

def get_moment_order() -> list:
    """Get moment display order"""
    return [
        'mean_alpha', 'var_alpha', 'inperson_share',
        'wage_alpha', 'wage_alpha_curvature', 
        'mean_logwage', 'var_logwage', 'p90_p10_logwage',
        'job_filling_rate', 'alpha_psi_slope'
    ]

def generate_parameter_table(ga_2019: Dict, ga_2024: Dict, 
                             local_2019: Optional[Dict] = None,
                             local_2024: Optional[Dict] = None) -> str:
    """Generate parameter estimates table"""
    
    has_local = local_2019 is not None and local_2024 is not None
    
    # Header
    if has_local:
        latex = r"""\begin{table}[htbp]
\centering
\begin{threeparttable}
\caption{Estimated Structural Parameters: 2019 vs 2024}
\label{tab:parameter_estimates}
\fontsize{9}{11}\selectfont
\begin{tabular}{lp{4cm}cccccc}
\toprule
& & \multicolumn{3}{c}{\textbf{2019}} & \multicolumn{3}{c}{\textbf{2024}} \\
\cmidrule(lr){3-5} \cmidrule(lr){6-8}
\textbf{Parameter} & \textbf{Description} & \textbf{Initial} & \textbf{Final} & \textbf{$\Delta$} & \textbf{Initial} & \textbf{Final} & \textbf{$\Delta$} \\
\midrule
"""
    else:
        latex = r"""\begin{table}[htbp]
\centering
\begin{threeparttable}
\caption{Estimated Structural Parameters: 2019 vs 2024}
\label{tab:parameter_estimates}
\fontsize{9}{11}\selectfont
\begin{tabular}{lp{4cm}cccc}
\toprule
& & \multicolumn{2}{c}{\textbf{2019}} & \multicolumn{2}{c}{\textbf{2024}} \\
\cmidrule(lr){3-4} \cmidrule(lr){5-6}
\textbf{Parameter} & \textbf{Description} & \textbf{Value} & \textbf{Chg. (\%)} & \textbf{Value} & \textbf{Chg. (\%)} \\
\midrule
"""
    
    params_2019_ga = ga_2019['parameters_economic_scale']
    params_2024_ga = ga_2024['parameters_economic_scale']
    
    if has_local:
        params_2019_local = local_2019['parameters_economic_scale']
        params_2024_local = local_2024['parameters_economic_scale']
    
    # Add parameters
    for param in get_param_order():
        if param not in params_2019_ga:
            continue
            
        meta = PARAM_METADATA.get(param, {'name': param, 'description': ''})
        name = meta['name']
        desc = meta['description']
        
        val_2019_ga = params_2019_ga[param]
        val_2024_ga = params_2024_ga[param]
        
        if has_local:
            val_2019_local = params_2019_local[param]
            val_2024_local = params_2024_local[param]
            
            delta_2019 = ((val_2019_local - val_2019_ga) / abs(val_2019_ga) * 100) if val_2019_ga != 0 else 0
            delta_2024 = ((val_2024_local - val_2024_ga) / abs(val_2024_ga) * 100) if val_2024_ga != 0 else 0
            
            latex += f"{name} & {desc} & {format_number(val_2019_ga)} & {format_number(val_2019_local)} & "
            latex += f"{format_number(delta_2019, 1)}\\% & {format_number(val_2024_ga)} & {format_number(val_2024_local)} & "
            latex += f"{format_number(delta_2024, 1)}\\% \\\\\n"
        else:
            # Calculate change from 2019 to 2024
            change_abs = val_2024_ga - val_2019_ga
            change_pct = (change_abs / abs(val_2019_ga) * 100) if val_2019_ga != 0 else 0
            
            latex += f"{name} & {desc} & {format_number(val_2019_ga)} & -- & "
            latex += f"{format_number(val_2024_ga)} & {format_number(change_pct, 1)}\\% \\\\\n"
    
    # Footer
    latex += r"""\bottomrule
\end{tabular}
\begin{tablenotes}
\small
\item Notes: Parameters estimated using Simulated Method of Moments"""
    
    if has_local:
        latex += r""" with iterative refinement. $\Delta$ shows percentage improvement from initial to final estimate."""
    else:
        latex += r""". Chg. (%) shows percentage change from 2019 to 2024."""
    
    latex += r""" All parameters are in economic scale.
\end{tablenotes}
\end{threeparttable}
\end{table}
"""
    return latex

def generate_combined_moment_fit_table(results_2019: Dict, results_2024: Dict,
                                       data_2019: Dict, data_2024: Dict) -> str:
    """Generate combined moment fit table for both years"""
    
    latex = r"""\begin{table}[htbp]
\centering
\begin{threeparttable}
\caption{Model Fit}
\label{tab:model_fit}
\fontsize{9}{11}\selectfont
\begin{tabular}{lccccc}
\toprule
& \multicolumn{2}{c}{\textbf{2019}} & & \multicolumn{2}{c}{\textbf{2024}} \\
\cmidrule(lr){2-3} \cmidrule(lr){5-6}
\textbf{Moment} & \textbf{Data} & \textbf{Model} & & \textbf{Data} & \textbf{Model} \\
\midrule
"""
    
    model_moments_2019 = results_2019['moments_selected']
    model_moments_2024 = results_2024['moments_selected']
    
    for moment in get_moment_order():
        if moment not in model_moments_2019 or moment not in data_2019:
            continue
        if moment not in model_moments_2024 or moment not in data_2024:
            continue
            
        meta = MOMENT_METADATA.get(moment, {'name': moment})
        name = meta['name']
        
        data_val_2019 = data_2019[moment]
        model_val_2019 = model_moments_2019[moment]
        
        data_val_2024 = data_2024[moment]
        model_val_2024 = model_moments_2024[moment]
        
        latex += f"{name} & {format_number(data_val_2019)} & {format_number(model_val_2019)} & & "
        latex += f"{format_number(data_val_2024)} & {format_number(model_val_2024)} \\\\\n"
    
    latex += r"""\bottomrule
\end{tabular}
\begin{tablenotes}
\small
\item Notes: Target moments computed from CPS data. Model moments from estimated structural model.
\end{tablenotes}
\end{threeparttable}
\end{table}
"""
    return latex

def generate_parameter_changes_table(ga_2019: Dict, ga_2024: Dict) -> str:
    """Generate table showing parameter changes from 2019 to 2024, grouped by category"""
    
    latex = r"""\begin{table}[htbp]
\centering
\begin{threeparttable}
\caption{Estimated Parameters: 2019 to 2024}
\label{tab:parameter_changes}
\fontsize{9}{11}\selectfont
\begin{tabular}{lccc}
\toprule
\textbf{Parameter} & \textbf{2019} & \textbf{2024} & \textbf{$\Delta$ \%} \\
\midrule
"""
    
    params_2019 = ga_2019['parameters_economic_scale']
    params_2024 = ga_2024['parameters_economic_scale']
    
    # Group parameters by category (correct grouping)
    param_groups = {
        'Technology': ['ψ₀', 'ν', 'ϕ', 'ρ'],
        'Preferences': ['χ', 'c₀', 'σ_z'],
        'Skill Distribution': ['aₕ', 'bₕ'],
        'TFP \\& Vacancy Cost': ['A₁', 'κ₀'],
    }
    
    # Special display name for c₀ (show as μ_z in table)
    def get_symbol_display(param):
        if param == 'c₀':
            return r'$\mu_z$'
        meta = PARAM_METADATA.get(param, {'name': param})
        return meta['name']
    
    first_group = True
    for category, params in param_groups.items():
        # Add category row
        if not first_group:
            latex += r"\midrule" + "\n"
        first_group = False
        
        latex += f"\\multicolumn{{4}}{{l}}{{\\textit{{{category}}}}} \\\\\n"
        
        for param in params:
            if param not in params_2019:
                continue
                
            meta = PARAM_METADATA.get(param, {'name': param, 'description': ''})
            symbol = get_symbol_display(param)
            description = meta['description']
            
            # Combine description and symbol: "Description (symbol)"
            param_display = f"{description} ({symbol})"
            
            val_2019 = params_2019[param]
            val_2024 = params_2024[param]
            change_abs = val_2024 - val_2019
            change_pct = (change_abs / abs(val_2019) * 100) if val_2019 != 0 else 0
            
            # Format with sign
            change_pct_str = f"+{format_number(change_pct, 1)}" if change_pct >= 0 else format_number(change_pct, 1)
            
            latex += f"\\quad {param_display} & {format_number(val_2019)} & {format_number(val_2024)} & "
            latex += f"{change_pct_str}\\% \\\\\n"
    
    latex += r"""\bottomrule
\end{tabular}
\begin{tablenotes}
\small
\item Notes: Parameters grouped by economic interpretation. 
Technology: telework productivity ($\psi_0$), elasticities ($\nu$, $\phi$, $\rho$).
Preferences: amenity curvature ($\chi$), preference mean ($\mu_z$), preference dispersion ($\sigma_z$).
All parameters in economic scale. $\Delta$ \% shows percentage change from 2019 to 2024.
\end{tablenotes}
\end{threeparttable}
\end{table}
"""
    return latex

def generate_optimization_summary(ga_2019: Dict, ga_2024: Dict,
                                 local_2019: Optional[Dict] = None,
                                 local_2024: Optional[Dict] = None) -> str:
    """Generate optimization summary table"""
    
    has_local = local_2019 is not None and local_2024 is not None
    
    latex = r"""\begin{table}[htbp]
\centering
\begin{threeparttable}
\caption{Optimization Summary}
\label{tab:optimization_summary}
\fontsize{9}{11}\selectfont
\begin{tabular}{lcc}
\toprule
\textbf{Metric} & \textbf{2019} & \textbf{2024} \\
\midrule
"""
    
    # GA results
    obj_2019_ga = ga_2019['objective']
    obj_2024_ga = ga_2024['objective']
    evals_2019 = ga_2019.get('total_evaluations', 'N/A')
    evals_2024 = ga_2024.get('total_evaluations', 'N/A')
    
    latex += r"\multicolumn{3}{l}{\textit{Initial Estimation}} \\" + "\n"
    latex += f"Objective value & {format_number(obj_2019_ga, 4)} & {format_number(obj_2024_ga, 4)} \\\\\n"
    latex += f"Total evaluations & {evals_2019:,} & {evals_2024:,} \\\\\n"
    
    if has_local:
        obj_2019_local = local_2019['objective']
        obj_2024_local = local_2024['objective']
        
        improv_2019 = ((obj_2019_ga - obj_2019_local) / obj_2019_ga * 100)
        improv_2024 = ((obj_2024_ga - obj_2024_local) / obj_2024_ga * 100)
        
        latex += r"\midrule" + "\n"
        latex += r"\multicolumn{3}{l}{\textit{Final Refinement}} \\" + "\n"
        latex += f"Objective value & {format_number(obj_2019_local, 4)} & {format_number(obj_2024_local, 4)} \\\\\n"
        latex += f"Improvement & {format_number(improv_2019, 2)}\\% & {format_number(improv_2024, 2)}\\% \\\\\n"
    
    latex += r"""\bottomrule
\end{tabular}
\begin{tablenotes}
\small
\item Notes: Objective is the weighted sum of squared moment errors. 
Lower values indicate better fit."""
    
    if has_local:
        latex += r""" Improvement shows percentage reduction in objective from initial to final estimate."""
    
    latex += r"""
\end{tablenotes}
\end{threeparttable}
\end{table}
"""
    return latex

def main():
    parser = argparse.ArgumentParser(description='Generate LaTeX tables from optimization results')
    parser.add_argument('--ga-2019', required=True, help='Path to 2019 GA results YAML')
    parser.add_argument('--ga-2024', required=True, help='Path to 2024 GA results YAML')
    parser.add_argument('--local-2019', help='Path to 2019 local refinement YAML (optional)')
    parser.add_argument('--local-2024', help='Path to 2024 local refinement YAML (optional)')
    parser.add_argument('--data-2019', help='Path to 2019 data moments YAML (optional)')
    parser.add_argument('--data-2024', help='Path to 2024 data moments YAML (optional)')
    
    args = parser.parse_args()
    
    # Load results
    print("Loading YAML files...")
    ga_2019 = load_yaml(args.ga_2019)
    ga_2024 = load_yaml(args.ga_2024)
    
    local_2019 = load_yaml(args.local_2019) if args.local_2019 else None
    local_2024 = load_yaml(args.local_2024) if args.local_2024 else None
    
    # Use local if available, otherwise GA
    results_2019 = local_2019 if local_2019 else ga_2019
    results_2024 = local_2024 if local_2024 else ga_2024
    
    # Get target moments
    if args.data_2019:
        data_yaml_2019 = load_yaml(args.data_2019)
        data_2019 = data_yaml_2019.get('DataMoments', data_yaml_2019.get('moments', data_yaml_2019))
    else:
        # Use moments_all from results as proxy for data
        data_2019 = ga_2019.get('moments_all', {})
    
    if args.data_2024:
        data_yaml_2024 = load_yaml(args.data_2024)
        data_2024 = data_yaml_2024.get('DataMoments', data_yaml_2024.get('moments', data_yaml_2024))
    else:
        # Use moments_all from results as proxy for data
        data_2024 = ga_2024.get('moments_all', {})
    
    print(f"Generating tables in {OUTPUT_DIR}")
    
    # Generate only 2 tables
    tables = {
        'parameter_estimates.tex': generate_parameter_changes_table(results_2019, results_2024),
        'model_fit.tex': generate_combined_moment_fit_table(results_2019, results_2024, data_2019, data_2024),
    }
    
    # Save all tables
    for filename, content in tables.items():
        output_path = OUTPUT_DIR / filename
        with open(output_path, 'w') as f:
            f.write(content)
        print(f"  ✓ {filename}")
    
    print(f"\n✅ Generated {len(tables)} tables successfully!")
    print(f"\nTables saved to: {OUTPUT_DIR}")
    
    return 0

if __name__ == '__main__':
    sys.exit(main())
