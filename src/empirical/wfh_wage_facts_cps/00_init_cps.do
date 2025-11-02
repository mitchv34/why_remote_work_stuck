// ********************************************************************************
// * author: Mitchell Valdes-Bobes (valdsbobes@wisc.edu)
// * date created: 2025-09-02
// * This file sets and initializes the path for the CPS WFH wage analysis.
// ********************************************************************************

// Install required packages if needed
cap which estout
if _rc != 0 {
    di "Installing estout package..."
    ssc install estout
}

cap which reghdfe
if _rc != 0 {
    di "Installing reghdfe package..."
    ssc install reghdfe
}

cap which ftools
if _rc != 0 {
    di "Installing ftools package..."
    ssc install ftools
}

local unix = 1  // Set to 1 for Linux/Mac, 0 for Windows
global project_name = "searching-flexibility"

if `unix' == 1{
	global dir "/project/high_tech_ind/$project_name"
	cd "$dir"
}
else {
	global dir = "V:\high_tech_ind\$project_name"
	cd "$dir"
}

global path_data = "$dir/data/processed/cps/"
global path_code = "$dir/src/empirical/wfh_wage_facts_cps/"
global path_tables = "$dir/tables/cps_analysis/"
global path_tables_md = "$dir/tables/"

// Ensure directories exist
cap mkdir "$path_tables"
cap mkdir "$path_tables_md"

// Display paths for verification
di "Data path: $path_data"
di "Code path: $path_code"  
di "Tables path: $path_tables"
di "Markdown tables path: $path_tables_md"
