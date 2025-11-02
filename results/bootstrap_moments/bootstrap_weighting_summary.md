# Bootstrap Weighting Matrices Summary

Generated on: 2025-10-08 13:26:17

## Year 2019

### Standard Deviation Inverses (1/σ)

| Moment | 1/σ |
|--------|-----|
| job_filling_rate | 29.5547 |
| wage_alpha | 13.461 |
| wage_h_curvature | 7.5857 |
| wage_psi_slope | 26.0963 |
| var_alpha | 6838.4289 |
| p90_p10_logwage | 108.9068 |
| wage_psi_curvature | 19.5211 |
| alpha_psi_slope | 366.1004 |
| wage_h_slope | 7.4152 |
| wage_alpha_curvature | 6.1983 |
| mean_alpha | 1978.8855 |
| market_tightness | 28.4293 |
| mean_psi | 907.2324 |
| inperson_share | 695.3425 |
| var_logwage | 214.9641 |
| alpha_h_slope | 147.2672 |
| mean_logwage | 335.5082 |
| alpha_psi_h_ratio | 123.3169 |

### SMM Weighting Matrix

- Dimensions: 18 × 18
- Diagonal elements (precision): [29.5547, 28.4293, 163875.2107, 64854.1515, 20034.571, 902111.3072, 988413.3173, 434111.1878, 553502.3144, 499.3464, 527.6484, 5010.3818, 2487.9755, 1060.5981, 206.9816, 697542.3544, 242891.7905, 115961.3381]
- Matrix condition number: 35077.99

## Year 2024

### Standard Deviation Inverses (1/σ)

| Moment | 1/σ |
|--------|-----|
| job_filling_rate | 28.9049 |
| wage_alpha | 23.4028 |
| wage_h_curvature | 7.8141 |
| wage_psi_slope | 26.4943 |
| var_alpha | 969.542 |
| p90_p10_logwage | 81.31 |
| wage_psi_curvature | 19.2156 |
| alpha_psi_slope | 130.7582 |
| wage_h_slope | 7.5929 |
| wage_alpha_curvature | 22.7246 |
| mean_alpha | 620.3718 |
| market_tightness | 9.3021 |
| mean_psi | 853.1656 |
| inperson_share | 508.8611 |
| var_logwage | 146.4636 |
| alpha_h_slope | 54.8991 |
| mean_logwage | 308.7359 |
| alpha_psi_h_ratio | 97.8739 |

### SMM Weighting Matrix

- Dimensions: 18 × 18
- Diagonal elements (precision): [28.9049, 9.3021, 124745.3651, 27791.0305, 9515.3393, 657044.308, 768334.7625, 440703.735, 547946.2109, 464.5855, 505.4976, 5026.6808, 2398.8084, 10019.4296, 9249.1224, 476741.6745, 165727.2849, 341792.354]
- Matrix condition number: 105706.36

## Files Created

For each year YYYY:
- `bootstrap_moment_std_inv_YYYY.csv`: 1/std(moment) for weighting
- `bootstrap_smm_weighting_matrix_YYYY.csv`: Inverse covariance matrix
- `bootstrap_data_moments_YYYY.yaml`: Mean moments from bootstrap

