// ********************************************************************************
// * author: Mitchell Valdes-Bobes (valdsbobes@wisc.edu)  
// * date created: 2025-09-02
// * Main execution script for CPS WFH wage analysis
// ********************************************************************************

// Initialize paths
do "$path_code/00_init_cps.do"

// Global analysis settings
global y_var = "log_wage_real"
global weight_var = "wtfinl" 

// Sample restrictions
global year_min = 2018
global year_max = 2024
global remove_years = "" // years to remove, e.g. "2020 2021" for COVID

// Control variables (following data_moments_lean.jl approach)
global dem_controls = "age age2 experience experience2 male hs some_college college graduate white black"

// Fixed effects specifications (using STATE instead of CBSA)
global fe1 = "year"
global fe2 = "year statefip"
global fe3 = "year statefip ind_cat" 
global fe4 = "year statefip occup_cat"
global fe5 = "year statefip occup_cat classwkr ind_cat"

// Clustering options
global cluster_list = "statefip" // can add: "ind_cat occup_cat"

// Which regression sets to run
global run_binary = 1       // Set A: Binary WFH analysis
global run_continuous = 1   // Set B: Continuous alpha analysis  
global run_combined = 1     // Set C: Both binary and continuous
global run_telework = 1     // Set D: Teleworkability (full sample)
global run_telework_sub = 1 // Set E: Teleworkability (psi > 0 only)
global run_full_model = 1   // Set F: All variables combined

// Robustness checks
global run_covid_robust = 1 // Exclude COVID years
global run_subsamples = 1   // Different age/education groups

// *******************************************************
// * Load and Clean the Data
// *******************************************************
import delimited "$path_data/cps__imputed_alpha_wage_present_reweighted.csv", clear
do "$path_code/02_basic_cleaning_cps.do"

// *******************************************************
// * Main Regression Analysis
// *******************************************************

// Set A: Binary WFH Analysis
if $run_binary == 1 {
    global main_x = "wfh_cat"
    global filename_suffix = "binary_wfh"
    do "$path_code/03_reg_wage_wfh_binary.do"
}

// Set B: Continuous Alpha Analysis  
if $run_continuous == 1 {
    global main_x = "alpha"
    global filename_suffix = "continuous_alpha"
    do "$path_code/03_reg_wage_wfh_binary.do" // Same script, different X
}

// Set C: Combined Analysis
if $run_combined == 1 {
    global main_x = "wfh_cat alpha"
    global filename_suffix = "combined_wfh_alpha"
    do "$path_code/03_reg_wage_wfh_binary.do"
}

// Set D & E: Teleworkability Analysis
if $run_telework == 1 | $run_telework_sub == 1 {
    do "$path_code/04_reg_wage_wfh_telework.do"
}

// Set F: Full Model
if $run_full_model == 1 {
    global main_x = "wfh_cat alpha psi"
    global filename_suffix = "full_model"
    do "$path_code/03_reg_wage_wfh_binary.do"
}

// *******************************************************
// * Robustness Checks
// *******************************************************
if $run_covid_robust == 1 | $run_subsamples == 1 {
    do "$path_code/05_robustness_checks.do"
}

di "Analysis complete! Check results in:"
di "LaTeX tables: $path_tables"
di "Markdown tables: $path_tables_md"
