"""Statistical matching (SIPP -> CPS) utilities.

This subpackage provides a simplified yearly averaging approach for imputing 
remote work intensity (ALPHA) from SIPP to CPS. The pipeline calculates yearly 
averages of remote work fraction from SIPP employed sample and assigns these 
uniformly to all CPS workers in the same year.

Core entrypoint: see `impute_remote_work_match.py` for CLI and functions.
"""

from .impute_remote_work_match import (
    run_yearly_imputation,
    load_sipp_data,
    load_cps_data, 
    calculate_yearly_averages,
    impute_alpha_yearly_average,
    create_diagnostics,
)

__all__ = [
    'run_yearly_imputation',
    'load_sipp_data',
    'load_cps_data',
    'calculate_yearly_averages', 
    'impute_alpha_yearly_average',
    'create_diagnostics',
]
