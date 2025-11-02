// ********************************************************************************
// * author: Mitchell Valdes-Bobes (valdsbobes@wisc.edu)
// * date created: 2025-09-02  
// * Teleworkability analysis: Full sample vs teleworkable jobs only
// ********************************************************************************

local y_var = "$y_var"

// *******************************************************
// * Set D: Teleworkability Analysis (Full Sample)
// *******************************************************
if $run_telework == 1 {
    
    di "Running Set D: Teleworkability analysis (full sample)"
    
    global main_x = "psi"
    global filename_suffix = "telework_full"
    
    foreach c in $cluster_list {
        local cluster_type = "`c'"
        
        if "`cluster_type'" == "statefip" {
            local vce_setting = "vce(cluster statefip)"
            local filename = "reg_wage_telework_full_cl_state"
        }
        else if "`cluster_type'" == "robust" {
            local vce_setting = "vce(robust)"
            local filename = "reg_wage_telework_full_robust"
        }
        else {
            local vce_setting = "vce(cluster `cluster_type')"
            local filename = "reg_wage_telework_full_cl_`cluster_type'"
        }
        
        if "$weight_var" != "" {
            local weight_cond = "[aweight=$weight_var]"
            local filename = "`filename'_w"
        }
        else {
            local weight_cond = ""
        }
        
        di "  Sample: Full sample (N=" _N ")"
        di "  Variable: psi (teleworkability)"
        di "  Clustering: `vce_setting'"
        
        eststo clear
        local reg_list = ""
        
        forvalues i = 1/5 {
            local fe_spec = "${fe`i'}"
            local reg_name = "reg_d`i'"
            local reg_list = "`reg_list' `reg_name'"
            
            qui reghdfe `y_var' psi $dem_controls `weight_cond', ///
                absorb(`fe_spec') `vce_setting'
            est store `reg_name'
            
            // Add FE indicators
            local row_year = cond(strpos("`fe_spec'", "year") > 0, "YES", "NO")
            local row_state = cond(strpos("`fe_spec'", "statefip") > 0, "YES", "NO")
            local row_ind = cond(strpos("`fe_spec'", "ind_cat") > 0, "YES", "NO")
            local row_occup = cond(strpos("`fe_spec'", "occup_cat") > 0, "YES", "NO")
            local row_class = cond(strpos("`fe_spec'", "classwkr") > 0, "YES", "NO")
            
            estadd local row_year "`row_year'": `reg_name'
            estadd local row_state "`row_state'": `reg_name'
            estadd local row_ind "`row_ind'": `reg_name'
            estadd local row_occup "`row_occup'": `reg_name'
            estadd local row_class "`row_class'": `reg_name'
            estadd local row_demo "YES": `reg_name'
        }
        
        // Export results
        esttab `reg_list' using "$path_tables/`filename'.tex", replace ///
            nogaps se star(* 0.1 ** 0.05 *** 0.01) label nomtitles ///
            keep(psi) stats(N r2, fmt(0 3)) ///
            title("Teleworkability and Wages: Full Sample") ///
            addnotes("Sample: All private sector workers, 2018-2024" ///
                     "Teleworkability measured by occupation-level index" ///
                     "Demographics included: Age, Experience, Gender, Education, Race") ///
            scalars("row_year Year FE" "row_state State FE" "row_ind Industry FE" ///
                    "row_occup Occupation FE" "row_class Class FE" "row_demo Demographics")
    }
}

// *******************************************************
// * Set E: Teleworkability Analysis (Teleworkable Jobs Only) 
// *******************************************************
if $run_telework_sub == 1 {
    
    di "Running Set E: Teleworkability analysis (psi > 0 only)"
    
    // Count and preserve full sample
    preserve
    keep if psi > 0 & !missing(psi)
    
    di "  Sample: Teleworkable jobs only (N=" _N ")"
    
    foreach c in $cluster_list {
        local cluster_type = "`c'"
        
        if "`cluster_type'" == "statefip" {
            local vce_setting = "vce(cluster statefip)"
            local filename = "reg_wage_telework_sub_cl_state"
        }
        else if "`cluster_type'" == "robust" {
            local vce_setting = "vce(robust)"
            local filename = "reg_wage_telework_sub_robust"
        }
        else {
            local vce_setting = "vce(cluster `cluster_type')"
            local filename = "reg_wage_telework_sub_cl_`cluster_type'"
        }
        
        if "$weight_var" != "" {
            local weight_cond = "[aweight=$weight_var]"
            local filename = "`filename'_w"
        }
        else {
            local weight_cond = ""
        }
        
        eststo clear
        local reg_list = ""
        
        forvalues i = 1/5 {
            local fe_spec = "${fe`i'}"
            local reg_name = "reg_e`i'"
            local reg_list = "`reg_list' `reg_name'"
            
            qui reghdfe `y_var' psi $dem_controls `weight_cond', ///
                absorb(`fe_spec') `vce_setting'
            est store `reg_name'
            
            // Add FE indicators
            local row_year = cond(strpos("`fe_spec'", "year") > 0, "YES", "NO")
            local row_state = cond(strpos("`fe_spec'", "statefip") > 0, "YES", "NO")
            local row_ind = cond(strpos("`fe_spec'", "ind_cat") > 0, "YES", "NO")
            local row_occup = cond(strpos("`fe_spec'", "occup_cat") > 0, "YES", "NO")
            local row_class = cond(strpos("`fe_spec'", "classwkr") > 0, "YES", "NO")
            
            estadd local row_year "`row_year'": `reg_name'
            estadd local row_state "`row_state'": `reg_name'
            estadd local row_ind "`row_ind'": `reg_name'
            estadd local row_occup "`row_occup'": `reg_name'
            estadd local row_class "`row_class'": `reg_name'
            estadd local row_demo "YES": `reg_name'
        }
        
        // Export results
        esttab `reg_list' using "$path_tables/`filename'.tex", replace ///
            nogaps se star(* 0.1 ** 0.05 *** 0.01) label nomtitles ///
            keep(psi) stats(N r2, fmt(0 3)) ///
            title("Teleworkability and Wages: Teleworkable Jobs Only") ///
            addnotes("Sample: Private sector workers in teleworkable jobs (psi>0), 2018-2024" ///
                     "Analysis of wage variation within teleworkable occupations" ///
                     "Demographics included: Age, Experience, Gender, Education, Race") ///
            scalars("row_year Year FE" "row_state State FE" "row_ind Industry FE" ///
                    "row_occup Occupation FE" "row_class Class FE" "row_demo Demographics")
        
        // Create Markdown version for teleworkable subsample
        file open mdfile using "$path_tables_md/cps_telework_subsample.md", write replace
        
        file write mdfile "# Teleworkability and Wages: Teleworkable Jobs Only" _n _n
        file write mdfile "**Sample:** Private sector workers in teleworkable jobs (ψ > 0), 2018-2024" _n
        file write mdfile "**Dependent Variable:** Log real hourly wage" _n
        file write mdfile "**Key Variable:** Teleworkability index (ψ)" _n
        file write mdfile "**Standard Errors:** Clustered at state level" _n _n
        
        file write mdfile "| | (1) | (2) | (3) | (4) | (5) |" _n
        file write mdfile "|---|-----|-----|-----|-----|-----|" _n
        
        // Teleworkability coefficient
        file write mdfile "| **Teleworkability (ψ)** | "
        forvalues i = 1/5 {
            est restore reg_e`i'
            local coef = _b[psi]
            local se = _se[psi]
            local pval = 2 * ttail(e(df_r), abs(`coef'/`se'))
            local stars = ""
            if `pval' < 0.01 local stars = "***"
            else if `pval' < 0.05 local stars = "**"
            else if `pval' < 0.1 local stars = "*"
            
            local coef_str = string(`coef', "%9.4f")
            if `i' < 5 {
                file write mdfile "`coef_str'`stars' | "
            }
            else {
                file write mdfile "`coef_str'`stars' |" _n
            }
        }
        
        // Standard errors
        file write mdfile "| | "
        forvalues i = 1/5 {
            est restore reg_e`i'
            local se = _se[psi]
            local se_str = string(`se', "%9.4f")
            if `i' < 5 {
                file write mdfile "(`se_str') | "
            }
            else {
                file write mdfile "(`se_str') |" _n
            }
        }
        
        file write mdfile "|---|-----|-----|-----|-----|-----|" _n
        
        // Fixed effects
        local fe_names "Year State Industry Occupation Demographics"
        local fe_vars "row_year row_state row_ind row_occup row_demo"
        
        local j = 1
        foreach fe_type in `fe_names' {
            local fe_var : word `j' of `fe_vars'
            file write mdfile "| `fe_type' FE | "
            forvalues i = 1/5 {
                est restore reg_e`i'
                local fe_val = e(`fe_var')
                if `i' < 5 {
                    file write mdfile "`fe_val' | "
                }
                else {
                    file write mdfile "`fe_val' |" _n
                }
            }
            local j = `j' + 1
        }
        
        file write mdfile "|---|-----|-----|-----|-----|-----|" _n
        
        // Observations and R-squared
        file write mdfile "| Observations | "
        forvalues i = 1/5 {
            est restore reg_e`i'
            local n = e(N)
            if `i' < 5 {
                file write mdfile "`n' | "
            }
            else {
                file write mdfile "`n' |" _n
            }
        }
        
        file write mdfile "| R-squared | "
        forvalues i = 1/5 {
            est restore reg_e`i'
            local r2 = e(r2)
            local r2_str = string(`r2', "%9.3f")
            if `i' < 5 {
                file write mdfile "`r2_str' | "
            }
            else {
                file write mdfile "`r2_str' |" _n
            }
        }
        
        file write mdfile _n "**Notes:**" _n
        file write mdfile "- Sample restricted to jobs with positive teleworkability (ψ > 0)" _n
        file write mdfile "- Analysis examines wage differences within teleworkable occupations" _n  
        file write mdfile "- Demographics: Age, Age², Experience, Experience², Gender, Education, Race" _n
        file write mdfile "- *p<0.1, **p<0.05, ***p<0.01" _n
        
        file close mdfile
        
        di "Saved LaTeX table: $path_tables/`filename'.tex"
        di "Saved Markdown table: $path_tables_md/cps_telework_subsample.md"
    }
    
    restore  // Return to full sample
}

di "Teleworkability analysis complete"
