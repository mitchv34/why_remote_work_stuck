"""
Merge imputed ALPHA values with the complete original CPS dataset.

This script takes:
1. The complete original CPS data (with wages, teleworkability, etc.)
2. Our harmonized imputed ALPHA values
3. Merges them to create a complete dataset for moments computation

Author: Assistant
Date: 2025-08-30
"""

import pandas as pd
import polars as pl
import os
from typing import Tuple, Dict, Any

def create_mapping_key(df: pl.DataFrame, is_cps: bool = True) -> pl.DataFrame:
    """Create unique mapping keys for merging datasets."""
    if is_cps:
        # For CPS: use year + individual-level identifiers
        # We need to be careful about what identifies a unique observation
        mapping_cols = ['YEAR', 'SERIAL', 'PERNUM'] if all(col in df.columns for col in ['YEAR', 'SERIAL', 'PERNUM']) else ['YEAR']
    else:
        # For harmonized data: use year + demographics to match
        mapping_cols = ['year_harmonized']
    
    # Add demographics for better matching if available
    demo_cols = []
    for col in ['AGE', 'SEX', 'EDUC', 'OCC', 'IND']:
        if col in df.columns:
            demo_cols.append(col)
    
    return df.select(mapping_cols + demo_cols)

def merge_imputed_alpha_with_complete_cps(
    complete_cps_path: str = "data/processed/cps/cps_alpha_wage_present_reweighted.csv",
    harmonized_alpha_path: str = "data/processed/harmonized/cps_harmonized_alpha.csv",
    output_path: str = "data/processed/cps/cps_complete_with_imputed_alpha.csv"
) -> None:
    """
    Merge imputed ALPHA values with complete CPS dataset.
    
    Args:
        complete_cps_path: Path to complete CPS data with all variables
        harmonized_alpha_path: Path to harmonized data with imputed ALPHA
        output_path: Where to save the merged dataset
    """
    
    print("🔄 Loading datasets...")
    
    # Load complete CPS data
    print(f"   📊 Loading complete CPS data from {complete_cps_path}")
    cps_complete = pl.read_csv(complete_cps_path)
    print(f"      • Shape: {cps_complete.shape}")
    print(f"      • Columns: {list(cps_complete.columns)}")
    
    # Load harmonized data with imputed ALPHA
    print(f"   📈 Loading harmonized data with imputed ALPHA from {harmonized_alpha_path}")
    harmonized = pl.read_csv(harmonized_alpha_path)
    print(f"      • Shape: {harmonized.shape}")
    print(f"      • Columns: {list(harmonized.columns)}")
    
    # Check data ranges
    print(f"\n📅 Year ranges:")
    cps_years = cps_complete['YEAR'].unique().sort()
    harmonized_years = harmonized['year_harmonized'].unique().sort()
    print(f"   • Complete CPS: {cps_years.to_list()}")
    print(f"   • Harmonized: {harmonized_years.to_list()}")
    
    # Create mapping between harmonized variables and CPS variables
    print(f"\n🔗 Creating mapping strategy...")
    
    # Strategy 1: Try to map by harmonized variables back to CPS codes
    # This is complex because we need to reverse the harmonization mapping
    
    # Strategy 2: Create a row-by-row merge for pre-2022 years where we don't have original ALPHA
    # This is safer but requires careful ordering assumption
    
    # Let's check if the data is in the same order by comparing some statistics
    print(f"\n🔍 Checking data alignment...")
    
    # Filter to overlapping years for comparison
    common_years = [year for year in cps_years if year in harmonized_years]
    print(f"   • Common years: {common_years}")
    
    if not common_years:
        print("   ❌ No common years found between datasets!")
        return
    
    # For now, let's use a simpler approach for pre-2022 data:
    # Create separate dataset with imputed ALPHA for all years
    print(f"\n🛠️ Creating complete dataset with imputed ALPHA...")
    
    # Method: Create demographic groups and merge by demographics + year
    # This is more robust than assuming row order
    
    # First, let's map the harmonized variables back to CPS format
    harmonized_mapped = harmonized.with_columns([
        pl.col('year_harmonized').alias('YEAR'),
        pl.col('age_harmonized').alias('AGE_harmonized'),
        pl.col('sex_harmonized').alias('SEX_harmonized'),  
        pl.col('education_harmonized').alias('EDUC_harmonized'),
        pl.col('unified_occ').alias('OCC_harmonized'),
        pl.col('unified_ind').alias('IND_harmonized'),
        pl.col('ALPHA').alias('ALPHA_IMPUTED')
    ])
    
    # Create a mapping table for education codes
    education_mapping = {
        'less_than_hs': [2, 20, 30, 40, 50],  # Less than high school
        'hs_graduate': [60, 71, 73],          # High school
        'college_sub_ba': [81, 91, 92, 10],   # Some college
        'college_ba': [111],                   # Bachelor's
        'masters': [123],                     # Master's
        'professional': [124],                # Professional
        'doctorate': [125]                    # Doctorate
    }
    
    # Reverse the education mapping
    educ_code_to_harmonized = {}
    for harmonized_cat, codes in education_mapping.items():
        for code in codes:
            educ_code_to_harmonized[code] = harmonized_cat
    
    # Add harmonized education to complete CPS
    cps_with_harmonized = cps_complete.with_columns([
        pl.col('EDUC').map_elements(lambda x: educ_code_to_harmonized.get(x, None), return_dtype=pl.Utf8).alias('EDUC_harmonized'),
        pl.when(pl.col('SEX') == 1).then(pl.lit('male'))
        .when(pl.col('SEX') == 2).then(pl.lit('female'))
        .otherwise(None).alias('SEX_harmonized'),
        pl.col('AGE').alias('AGE_harmonized')
    ])
    
    # Now merge by demographics
    print(f"   🔗 Merging by demographics...")
    
    # Join on multiple demographic variables for better matching
    join_keys = ['YEAR', 'AGE_harmonized', 'SEX_harmonized', 'EDUC_harmonized']
    
    # For years before 2022, we want to use imputed ALPHA
    # For years 2022+, we can compare original vs imputed
    
    merged = cps_with_harmonized.join(
        harmonized_mapped.select(['YEAR', 'AGE_harmonized', 'SEX_harmonized', 'EDUC_harmonized', 'ALPHA_IMPUTED']),
        on=join_keys,
        how='left'
    )
    
    print(f"   📊 Merge results:")
    print(f"      • Original CPS rows: {cps_complete.height:,}")
    print(f"      • Merged rows: {merged.height:,}")
    print(f"      • Rows with imputed ALPHA: {merged.filter(pl.col('ALPHA_IMPUTED').is_not_null()).height:,}")
    
    # Create final ALPHA column that uses imputed for pre-2022, original for 2022+
    final_dataset = merged.with_columns([
        pl.when(pl.col('YEAR') < 2022)
        .then(pl.col('ALPHA_IMPUTED'))
        .otherwise(pl.col('ALPHA'))
        .alias('ALPHA_FINAL'),
        
        # Keep both versions for comparison
        pl.col('ALPHA').alias('ALPHA_ORIGINAL'),
        pl.col('ALPHA_IMPUTED').alias('ALPHA_IMPUTED')
    ])
    
    # Check coverage by year
    print(f"\n📈 Coverage by year:")
    coverage_by_year = final_dataset.group_by('YEAR').agg([
        pl.len().alias('total_obs'),
        pl.col('ALPHA_ORIGINAL').is_not_null().sum().alias('original_alpha_count'),
        pl.col('ALPHA_IMPUTED').is_not_null().sum().alias('imputed_alpha_count'),
        pl.col('ALPHA_FINAL').is_not_null().sum().alias('final_alpha_count')
    ]).sort('YEAR')
    
    for row in coverage_by_year.iter_rows(named=True):
        year = row['YEAR']
        total = row['total_obs']
        original = row['original_alpha_count']
        imputed = row['imputed_alpha_count']
        final = row['final_alpha_count']
        
        print(f"   {year}: {total:,} total | {original:,} original | {imputed:,} imputed | {final:,} final ({final/total*100:.1f}%)")
    
    # Save the complete dataset
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    final_dataset.write_csv(output_path)
    
    print(f"\n💾 Saved complete dataset with imputed ALPHA to {output_path}")
    print(f"   📊 Final dataset shape: {final_dataset.shape}")
    
    # Show some summary statistics
    print(f"\n📊 ALPHA Summary Statistics:")
    
    # Pre-2022 (imputed only)
    pre_2022 = final_dataset.filter(pl.col('YEAR') < 2022)
    if pre_2022.height > 0:
        pre_alpha_stats = pre_2022.select(pl.col('ALPHA_FINAL')).describe()
        print(f"   Pre-2022 (imputed): {pre_2022.height:,} observations")
        print(f"   • Mean: {pre_2022['ALPHA_FINAL'].mean():.4f}")
        print(f"   • Std:  {pre_2022['ALPHA_FINAL'].std():.4f}")
    
    # 2022+ (can compare original vs imputed)
    post_2022 = final_dataset.filter(pl.col('YEAR') >= 2022)
    if post_2022.height > 0:
        print(f"   2022+ (both available): {post_2022.height:,} observations")
        orig_mean = post_2022['ALPHA_ORIGINAL'].mean()
        imp_mean = post_2022['ALPHA_IMPUTED'].mean()
        print(f"   • Original mean: {orig_mean:.4f}")
        print(f"   • Imputed mean:  {imp_mean:.4f}")
        print(f"   • Difference:    {abs(orig_mean - imp_mean):.4f}")
    
    print(f"\n✅ Complete dataset ready for moments computation!")
    
    return final_dataset

if __name__ == "__main__":
    merge_imputed_alpha_with_complete_cps()
