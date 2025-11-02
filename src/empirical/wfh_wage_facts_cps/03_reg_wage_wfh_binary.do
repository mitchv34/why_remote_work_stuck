// ********************************************************************************
// * author: Mitchell Valdes-Bobes (valdsbobes@wisc.edu)
// * date created: 2025-09-02
// * Main regression analysis: Binary, Continuous, and Combined WFH effects
// ********************************************************************************

// This script runs Sets A, B, C, and F based on the global main_x variable

local y_var = "$y_var"
local main_x = "$main_x"
local filename = "reg_wage_wfh_$filename_suffix"

// Set up clustering
foreach c in $cluster_list {
    local cluster_type = "`c'"
    
    if "`cluster_type'" == "statefip" {
        local vce_setting = "vce(cluster statefip)"
        local filename_cluster = "`filename'_cl_state"
    }
    else if "`cluster_type'" == "robust" {
        local vce_setting = "vce(robust)"
        local filename_cluster = "`filename'_robust"
    }
    else {
        local vce_setting = "vce(cluster `cluster_type')"
        local filename_cluster = "`filename'_cl_`cluster_type'"
    }
    
    // Weight specification
    if "$weight_var" != "" {
        local weight_cond = "[aweight=$weight_var]"
        local filename_final = "`filename_cluster'_w"
    }
    else {
        local weight_cond = ""
        local filename_final = "`filename_cluster'"
    }
    
    di "Running regressions with:"
    di "  Y variable: `y_var'"
    di "  X variable(s): `main_x'"
    di "  Clustering: `vce_setting'"
    di "  Weights: `weight_cond'"
    di "  Filename: `filename_final'"
    
    // ************************************************************************
    // * Run regressions across different FE specifications
    // ************************************************************************
    
    eststo clear
    local reg_list = ""
    
    // Loop through fixed effects specifications
    forvalues i = 1/5 {
        local fe_spec = "${fe`i'}"
        local reg_name = "reg`i'"
        local reg_list = "`reg_list' `reg_name'"
        
        di "Running regression `i': FE = `fe_spec'"
        
        // Run regression with reghdfe
        qui reghdfe `y_var' `main_x' $dem_controls `weight_cond', ///
            absorb(`fe_spec') `vce_setting'
        est store `reg_name'
        
        // Add fixed effects indicators for table footnotes
        local row_year = "NO"
        local row_state = "NO"
        local row_ind = "NO"
        local row_occup = "NO"
        local row_class = "NO"
        local row_demo = "YES"  // Demographics always included
        
        if strpos("`fe_spec'", "year") > 0 {
            local row_year = "YES"
        }
        if strpos("`fe_spec'", "statefip") > 0 {
            local row_state = "YES"
        }
        if strpos("`fe_spec'", "ind_cat") > 0 {
            local row_ind = "YES"
        }
        if strpos("`fe_spec'", "occup_cat") > 0 {
            local row_occup = "YES"
        }
        if strpos("`fe_spec'", "classwkr") > 0 {
            local row_class = "YES"
        }
        
        // Add to stored estimates
        estadd local row_year "`row_year'": `reg_name'
        estadd local row_state "`row_state'": `reg_name'
        estadd local row_ind "`row_ind'": `reg_name'
        estadd local row_occup "`row_occup'": `reg_name'
        estadd local row_class "`row_class'": `reg_name'
        estadd local row_demo "`row_demo'": `reg_name'
    }
    
    // ************************************************************************
    // * Create and export tables
    // ************************************************************************
    
    // Determine which variables to keep in output based on main_x
    local keep_vars = ""
    if strpos("`main_x'", "wfh_cat") > 0 {
        local keep_vars = "`keep_vars' wfh_cat"
    }
    if strpos("`main_x'", "alpha") > 0 {
        // Check if we have both alpha and wfh_cat to avoid duplicate
        if strpos("`main_x'", "wfh_cat") == 0 {
            local keep_vars = "`keep_vars' alpha"
        }
        else {
            local keep_vars = "`keep_vars' alpha"
        }
    }
    if strpos("`main_x'", "psi") > 0 {
        local keep_vars = "`keep_vars' psi"
    }
    
    // Display results in Stata
    esttab `reg_list', ///
        nogaps label nomtitles ///
        se star(* 0.1 ** 0.05 *** 0.01) ///
        keep(`keep_vars') ///
        stats(N r2) ///
        scalars("row_year Year FE" "row_state State FE" "row_ind Industry FE" ///
                "row_occup Occupation FE" "row_class Class FE" "row_demo Demographics")
    
    // Export LaTeX table
    esttab `reg_list' using "$path_tables/`filename_final'.tex", replace ///
        nogaps ///
        se star(* 0.1 ** 0.05 *** 0.01) ///
        label ///
        nomtitles ///
        keep(`keep_vars') ///
        stats(N r2, fmt(0 3) labels("Observations" "R-squared")) ///
        title("WFH Wage Premium Analysis: $filename_suffix") ///
        addnotes("Sample: Private sector workers, 2018-2024" ///
                 "Demographics: Age, Age², Experience, Experience², Gender, Education, Race" ///
                 "Standard errors clustered at state level" ///
                 "Dependent variable: Log real hourly wage") ///
        scalars("row_year Year FE" "row_state State FE" "row_ind Industry FE" ///
                "row_occup Occupation FE" "row_class Class FE" "row_demo Demographics")
    
    // Create Markdown table
    file open mdfile using "$path_tables_md/cps_wfh_`filename_suffix'.md", write replace
    
    file write mdfile "# WFH Wage Premium Analysis: $filename_suffix" _n _n
    file write mdfile "**Sample:** Private sector workers, 2018-2024" _n
    file write mdfile "**Dependent Variable:** Log real hourly wage" _n  
    file write mdfile "**Standard Errors:** Clustered at state level" _n _n
    
    // Table header
    file write mdfile "| Variable | (1) | (2) | (3) | (4) | (5) |" _n
    file write mdfile "|----------|-----|-----|-----|-----|-----|" _n
    
    // Extract and write coefficients
    forvalues i = 1/5 {
        local reg_name = "reg`i'"
        
        // Get coefficient and standard error for each variable in keep_vars
        local coef_row = ""
        foreach var in `keep_vars' {
            local coef = _b[`var']
            local se = _se[`var']
            local coef_str = string(`coef', "%9.4f")
            local se_str = string(`se', "%9.4f")
            
            // Add significance stars
            local pval = 2 * ttail(e(df_r), abs(`coef'/`se'))
            local stars = ""
            if `pval' < 0.01 local stars = "***"
            else if `pval' < 0.05 local stars = "**"
            else if `pval' < 0.1 local stars = "*"
            
            if `i' == 1 {
                file write mdfile "| `var' | `coef_str'`stars' | "
            }
            else if `i' < 5 {
                file write mdfile "`coef_str'`stars' | "
            }
            else {
                file write mdfile "`coef_str'`stars' |" _n
                file write mdfile "| | (`se_str') | "
            }
        }
        
        // Write standard errors row for each coefficient
        if `i' < 5 {
            file write mdfile "(`se_str') | "
        }
        else {
            file write mdfile "(`se_str') |" _n
        }
    }
    
    // Add fixed effects indicators
    file write mdfile "|----------|-----|-----|-----|-----|-----|" _n
    file write mdfile "| Year FE | "
    forvalues i = 1/5 {
        est restore reg`i'
        local fe_indicator = e(row_year)
        if `i' < 5 {
            file write mdfile "`fe_indicator' | "
        }
        else {
            file write mdfile "`fe_indicator' |" _n
        }
    }
    
    file write mdfile "| State FE | "
    forvalues i = 1/5 {
        est restore reg`i'
        local fe_indicator = e(row_state)
        if `i' < 5 {
            file write mdfile "`fe_indicator' | "
        }
        else {
            file write mdfile "`fe_indicator' |" _n
        }
    }
    
    file write mdfile "| Industry FE | "
    forvalues i = 1/5 {
        est restore reg`i'
        local fe_indicator = e(row_ind)
        if `i' < 5 {
            file write mdfile "`fe_indicator' | "
        }
        else {
            file write mdfile "`fe_indicator' |" _n
        }
    }
    
    file write mdfile "| Occupation FE | "
    forvalues i = 1/5 {
        est restore reg`i'
        local fe_indicator = e(row_occup)
        if `i' < 5 {
            file write mdfile "`fe_indicator' | "
        }
        else {
            file write mdfile "`fe_indicator' |" _n
        }
    }
    
    file write mdfile "| Demographics | YES | YES | YES | YES | YES |" _n
    file write mdfile "|----------|-----|-----|-----|-----|-----|" _n
    
    // Add sample size and R-squared
    file write mdfile "| Observations | "
    forvalues i = 1/5 {
        est restore reg`i'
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
        est restore reg`i'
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
    file write mdfile "- Demographics include: Age, Age², Experience, Experience², Gender, Education dummies, Race dummies" _n
    file write mdfile "- *p<0.1, **p<0.05, ***p<0.01" _n
    file write mdfile "- Sample restricted to private sector workers" _n
    
    file close mdfile
    
    di "Saved LaTeX table: $path_tables/`filename_final'.tex"
    di "Saved Markdown table: $path_tables_md/cps_wfh_`filename_suffix'.md"
}

di "Regression analysis complete for: $filename_suffix"
