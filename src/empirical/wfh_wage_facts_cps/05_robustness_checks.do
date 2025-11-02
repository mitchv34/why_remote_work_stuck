// ********************************************************************************
// * author: Mitchell Valdes-Bobes (valdsbobes@wisc.edu) 
// * date created: 2025-09-02
// * Robustness checks: COVID periods, subsamples, alternative clustering
// ********************************************************************************

local y_var = "$y_var"

// *******************************************************
// * Robustness Check 1: COVID Period Analysis
// *******************************************************
if $run_covid_robust == 1 {
    
    di "Running COVID period robustness checks..."
    
    // Store original sample size
    local n_full = _N
    
    // R1a: Exclude COVID years (2020-2021)
    preserve
    drop if inlist(year, 2020, 2021)
    local n_no_covid = _N
    
    di "R1a: Excluding COVID years (N=`n_no_covid' vs full N=`n_full')"
    
    global main_x = "wfh_cat"
    global filename_suffix = "nocovid"
    
    eststo clear
    local reg_list = ""
    
    // Run key specifications only (FE2 and FE4)
    foreach fe_num in 2 4 {
        local fe_spec = "${fe`fe_num'}"
        local reg_name = "reg_nc`fe_num'"
        local reg_list = "`reg_list' `reg_name'"
        
        qui reghdfe `y_var' wfh_cat $dem_controls [aweight=$weight_var], ///
            absorb(`fe_spec') vce(cluster statefip)
        est store `reg_name'
        
        local row_year = cond(strpos("`fe_spec'", "year") > 0, "YES", "NO")
        local row_state = cond(strpos("`fe_spec'", "statefip") > 0, "YES", "NO")
        local row_ind = cond(strpos("`fe_spec'", "ind_cat") > 0, "YES", "NO")
        local row_occup = cond(strpos("`fe_spec'", "occup_cat") > 0, "YES", "NO")
        
        estadd local row_year "`row_year'": `reg_name'
        estadd local row_state "`row_state'": `reg_name'
        estadd local row_ind "`row_ind'": `reg_name'
        estadd local row_occup "`row_occup'": `reg_name'
        estadd local row_demo "YES": `reg_name'
    }
    
    esttab `reg_list' using "$path_tables/robustness_nocovid.tex", replace ///
        nogaps se star(* 0.1 ** 0.05 *** 0.01) label nomtitles ///
        keep(wfh_cat) stats(N r2, fmt(0 3)) ///
        title("WFH Wage Premium: Excluding COVID Years (2020-2021)") ///
        addnotes("Sample: Private sector workers, 2018-2019 and 2022-2024") ///
        scalars("row_year Year FE" "row_state State FE" "row_ind Industry FE" ///
                "row_occup Occupation FE" "row_demo Demographics")
    
    restore
    
    // R1b: COVID period only
    preserve  
    keep if inlist(year, 2020, 2021)
    local n_covid_only = _N
    
    if `n_covid_only' > 100 {  // Only run if sufficient observations
        di "R1b: COVID period only (N=`n_covid_only')"
        
        eststo clear
        local reg_list = ""
        
        foreach fe_num in 2 4 {
            local fe_spec = "${fe`fe_num'}"
            local reg_name = "reg_co`fe_num'"
            local reg_list = "`reg_list' `reg_name'"
            
            qui reghdfe `y_var' wfh_cat $dem_controls [aweight=$weight_var], ///
                absorb(`fe_spec') vce(cluster statefip)
            est store `reg_name'
        }
        
        esttab `reg_list' using "$path_tables/robustness_covid_only.tex", replace ///
            nogaps se star(* 0.1 ** 0.05 *** 0.01) label nomtitles ///
            keep(wfh_cat) stats(N r2, fmt(0 3)) ///
            title("WFH Wage Premium: COVID Period Only (2020-2021)")
    }
    else {
        di "Insufficient observations in COVID period (`n_covid_only'), skipping"
    }
    
    restore
    
    // R1c: Pre vs Post COVID comparison  
    preserve
    
    // Create period indicators
    gen pre_covid = (year <= 2019)
    gen post_covid = (year >= 2022)
    keep if pre_covid == 1 | post_covid == 1  // Drop COVID years for clean comparison
    
    // Interaction analysis
    gen wfh_post = wfh_cat * post_covid
    
    di "R1c: Pre vs Post COVID comparison"
    
    qui reghdfe `y_var' wfh_cat post_covid wfh_post $dem_controls [aweight=$weight_var], ///
        absorb(${fe4}) vce(cluster statefip)
    est store reg_prepost
    
    esttab reg_prepost using "$path_tables/robustness_prepost_covid.tex", replace ///
        nogaps se star(* 0.1 ** 0.05 *** 0.01) label nomtitles ///
        keep(wfh_cat post_covid wfh_post) stats(N r2, fmt(0 3)) ///
        title("WFH Wage Premium: Pre vs Post COVID") ///
        addnotes("Sample: 2018-2019 and 2022-2024 (excluding COVID period)" ///
                 "wfh\_post = WFH × Post-COVID interaction")
    
    restore
}

// *******************************************************
// * Robustness Check 2: Subsample Analysis
// *******************************************************
if $run_subsamples == 1 {
    
    di "Running subsample robustness checks..."
    
    // R2a: Prime age workers (25-54)
    preserve
    keep if prime_age == 1
    local n_prime = _N
    
    di "R2a: Prime age workers 25-54 (N=`n_prime')"
    
    qui reghdfe `y_var' wfh_cat $dem_controls [aweight=$weight_var], ///
        absorb(${fe4}) vce(cluster statefip)
    est store reg_prime
    
    restore
    
    // R2b: High education workers (college+)
    preserve
    keep if high_educ == 1
    local n_college = _N
    
    di "R2b: College educated workers (N=`n_college')"
    
    qui reghdfe `y_var' wfh_cat $dem_controls [aweight=$weight_var], ///
        absorb(${fe4}) vce(cluster statefip)
    est store reg_college
    
    restore
    
    // R2c: High teleworkability jobs
    preserve
    keep if high_psi == 1
    local n_high_psi = _N
    
    di "R2c: High teleworkability jobs (N=`n_high_psi')"
    
    qui reghdfe `y_var' wfh_cat $dem_controls [aweight=$weight_var], ///
        absorb(${fe4}) vce(cluster statefip)
    est store reg_high_psi
    
    restore
    
    // Export subsample results
    esttab reg_prime reg_college reg_high_psi using "$path_tables/robustness_subsamples.tex", replace ///
        nogaps se star(* 0.1 ** 0.05 *** 0.01) label ///
        mtitles("Prime Age" "College+" "High Teleowrk") ///
        keep(wfh_cat) stats(N r2, fmt(0 3)) ///
        title("WFH Wage Premium: Subsample Analysis") ///
        addnotes("All specifications include full demographics and FE4 (Year + State + Occupation)")
    
    // Create comprehensive Markdown robustness table
    file open mdfile using "$path_tables_md/cps_robustness_checks.md", write replace
    
    file write mdfile "# Robustness Checks: WFH Wage Premium" _n _n
    file write mdfile "**Dependent Variable:** Log real hourly wage" _n
    file write mdfile "**Key Variable:** WFH indicator (binary)" _n
    file write mdfile "**Base Specification:** Year + State + Occupation FE + Demographics" _n _n
    
    file write mdfile "## A. Time Period Robustness" _n _n
    file write mdfile "| Sample Period | WFH Coefficient | Std. Error | Observations | R² |" _n
    file write mdfile "|---------------|-----------------|------------|-------------|-----|" _n
    
    // Extract and format results for each robustness check
    est restore reg_nc4  // No COVID
    local coef_nc = _b[wfh_cat]
    local se_nc = _se[wfh_cat]
    local n_nc = e(N)
    local r2_nc = e(r2)
    local pval_nc = 2 * ttail(e(df_r), abs(`coef_nc'/`se_nc'))
    local stars_nc = ""
    if `pval_nc' < 0.01 local stars_nc = "***"
    else if `pval_nc' < 0.05 local stars_nc = "**"
    else if `pval_nc' < 0.1 local stars_nc = "*"
    
    file write mdfile "| Excluding COVID (2018-19, 2022-24) | " ///
        string(`coef_nc', "%9.4f") "`stars_nc' | " ///
        string(`se_nc', "%9.4f") " | " ///
        "`n_nc' | " string(`r2_nc', "%9.3f") " |" _n
    
    file write mdfile _n "## B. Subsample Analysis" _n _n
    file write mdfile "| Subsample | WFH Coefficient | Std. Error | Observations | R² |" _n
    file write mdfile "|-----------|-----------------|------------|-------------|-----|" _n
    
    // Prime age
    est restore reg_prime
    local coef_p = _b[wfh_cat]
    local se_p = _se[wfh_cat]
    local n_p = e(N)
    local r2_p = e(r2)
    local pval_p = 2 * ttail(e(df_r), abs(`coef_p'/`se_p'))
    local stars_p = ""
    if `pval_p' < 0.01 local stars_p = "***"
    else if `pval_p' < 0.05 local stars_p = "**"
    else if `pval_p' < 0.1 local stars_p = "*"
    
    file write mdfile "| Prime Age (25-54) | " ///
        string(`coef_p', "%9.4f") "`stars_p' | " ///
        string(`se_p', "%9.4f") " | " ///
        "`n_p' | " string(`r2_p', "%9.3f") " |" _n
    
    // College educated
    est restore reg_college
    local coef_c = _b[wfh_cat]
    local se_c = _se[wfh_cat]
    local n_c = e(N)
    local r2_c = e(r2)
    local pval_c = 2 * ttail(e(df_r), abs(`coef_c'/`se_c'))
    local stars_c = ""
    if `pval_c' < 0.01 local stars_c = "***"
    else if `pval_c' < 0.05 local stars_c = "**"
    else if `pval_c' < 0.1 local stars_c = "*"
    
    file write mdfile "| College Educated | " ///
        string(`coef_c', "%9.4f") "`stars_c' | " ///
        string(`se_c', "%9.4f") " | " ///
        "`n_c' | " string(`r2_c', "%9.3f") " |" _n
    
    // High teleworkability
    est restore reg_high_psi
    local coef_h = _b[wfh_cat]
    local se_h = _se[wfh_cat]
    local n_h = e(N)
    local r2_h = e(r2)
    local pval_h = 2 * ttail(e(df_r), abs(`coef_h'/`se_h'))
    local stars_h = ""
    if `pval_h' < 0.01 local stars_h = "***"
    else if `pval_h' < 0.05 local stars_h = "**"
    else if `pval_h' < 0.1 local stars_h = "*"
    
    file write mdfile "| High Teleworkability | " ///
        string(`coef_h', "%9.4f") "`stars_h' | " ///
        string(`se_h', "%9.4f") " | " ///
        "`n_h' | " string(`r2_h', "%9.3f") " |" _n
    
    file write mdfile _n "**Notes:**" _n
    file write mdfile "- All specifications include demographics (age, experience, gender, education, race)" _n
    file write mdfile "- Fixed effects: Year + State + Occupation + Demographics" _n
    file write mdfile "- Standard errors clustered at state level" _n
    file write mdfile "- *p<0.1, **p<0.05, ***p<0.01" _n
    file write mdfile "- High teleworkability defined as above 75th percentile of ψ" _n
    
    file close mdfile
}

di "All robustness checks complete!"
di "LaTeX tables saved to: $path_tables/"
di "Markdown tables saved to: $path_tables_md/"
