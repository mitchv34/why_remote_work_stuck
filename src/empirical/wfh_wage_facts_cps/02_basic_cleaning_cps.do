// ********************************************************************************
// * author: Mitchell Valdes-Bobes (valdsbobes@wisc.edu)
// * date created: 2025-09-02
// * Data cleaning and variable creation for CPS WFH analysis
// ********************************************************************************

// Display initial data info
di "Initial dataset info:"
di "Observations: " _N
describe alpha log_wage_real wtfinl psi, short
di "Sample of key variables:"
list alpha log_wage_real psi in 1/5

// Drop missing observations
drop if missing(log_wage_real)
drop if missing(alpha)
drop if missing(wtfinl) | wtfinl <= 0

// Year filters
drop if year < $year_min | year > $year_max

// Remove specific years if requested
foreach y in $remove_years {
    drop if year == `y'
}

// *******************************************************
// * Create main variables of interest
// *******************************************************

// Binary WFH indicator from continuous alpha
gen wfh_cat = (alpha > 0) if !missing(alpha)
label var wfh_cat "1(WFH > 0)"

// Keep original alpha as continuous measure
label var alpha "WFH intensity (0-1)"

// Use existing psi variable from original data (no transformation needed)
label var psi "Teleworkability index"

// *******************************************************
// * Create control variables (following data_moments_lean.jl)
// *******************************************************

// Age controls
gen age2 = age^2
label var age "Age" 
label var age2 "Age squared"

// Experience (standard Mincer approach)
// First need to create education years from EDUC codes
gen educ_years = .
replace educ_years = 0 if educ == 2
replace educ_years = 8 if educ == 20
replace educ_years = 9 if educ == 30
replace educ_years = 10 if educ == 40
replace educ_years = 11 if educ == 50
replace educ_years = 12 if inlist(educ, 60, 71, 73)
replace educ_years = 13 if educ == 81
replace educ_years = 14 if inlist(educ, 91, 92, 10)
replace educ_years = 16 if educ == 111
replace educ_years = 18 if educ == 123
replace educ_years = 20 if educ == 124
replace educ_years = 21 if educ == 125

gen experience = age - educ_years - 6
replace experience = max(0, experience)  // No negative experience
gen experience2 = experience^2
label var experience "Work experience (years)"
label var experience2 "Experience squared"

// Gender dummy
gen male = (sex == 1)
label var male "Male"

// Education dummies
gen hs = (educ_years == 12)
gen some_college = inrange(educ_years, 13, 14)  
gen college = (educ_years == 16)
gen graduate = (educ_years > 16) if !missing(educ_years)
label var hs "High school"
label var some_college "Some college"
label var college "College graduate"
label var graduate "Graduate degree"

// Race dummies
gen white = (race == 100)
gen black = (race == 200) 
// Note: Other race is the omitted category
label var white "White"
label var black "Black"

// *******************************************************
// * Create categorical variables for fixed effects
// *******************************************************

// Industry categories (encode existing ind_broad)
encode ind_broad, gen(ind_cat)
label var ind_cat "Industry category"

// Occupation categories (encode existing occsoc_broad)  
tostring occsoc_broad, replace
encode occsoc_broad, gen(occup_cat)
label var occup_cat "Occupation category"

// Class of worker (already numeric)
label var classwkr "Class of worker"

// State identifier
label var statefip "State FIPS code"

// *******************************************************
// * Sample restrictions
// *******************************************************

// Private sector workers only (following original analysis)
// CLASSWKR == 22 is private sector employee
keep if classwkr == 22

// Valid education
drop if missing(educ_years) | educ_years < 6

// Valid teleworkability 
drop if missing(psi)

// *******************************************************
// * Create additional analysis variables
// *******************************************************

// Work arrangement intensity categories for descriptive analysis
gen wfh_intensity = 0 if alpha == 0
replace wfh_intensity = 1 if alpha > 0 & alpha < 0.5
replace wfh_intensity = 2 if alpha >= 0.5 & alpha < 1 
replace wfh_intensity = 3 if alpha == 1
label define wfh_int 0 "In-person" 1 "Low remote" 2 "High remote" 3 "Full remote"
label values wfh_intensity wfh_int
label var wfh_intensity "WFH intensity categories"

// High teleworkability dummy (for interaction analysis)
sum psi [aweight=wtfinl], detail
gen high_psi = (psi > r(p75)) if !missing(psi)
label var high_psi "High teleworkability (>75th pct)"

// Sample indicators for robustness
gen prime_age = inrange(age, 25, 54)
gen high_educ = (educ_years >= 16)
gen pre_covid = (year <= 2019)
gen covid_period = inlist(year, 2020, 2021)
gen post_covid = (year >= 2022)

label var prime_age "Prime age (25-54)"
label var high_educ "College educated"
label var pre_covid "Pre-COVID (≤2019)"
label var covid_period "COVID period (2020-2021)" 
label var post_covid "Post-COVID (≥2022)"

// *******************************************************
// * Summary statistics
// *******************************************************
di "Sample size after cleaning: " _N
di "Years covered: " year[1] " to " year[_N]

sum $y_var wfh_cat alpha psi age experience educ_years [aweight=wtfinl]

tab year
tab wfh_intensity [aweight=wtfinl]

di "Data cleaning complete."
