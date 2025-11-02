from __future__ import annotations
"""Simple yearly averaging imputation: SIPP -> CPS for remote work intensity (ALPHA).

This implements the conservative yearly averaging approach that has been working well:
1. Load processed SIPP data with p_remote_day_year (fraction of work days remote)
2. Filter to employed sample using conservative thresholds (0.0/1.0)
3. Calculate yearly averages of remote work fraction from SIPP employed sample
4. Assign these yearly averages uniformly to all CPS workers in the same year
5. Write imputed CPS file with ALPHA column for use in structural model

Key features:
- Simple and robust: no complex statistical matching
- Conservative classification: clear remote vs in-person distinction
- Uniform within-year assignment: all workers in year Y get same ALPHA value
- Reflects aggregate remote work trends over time
"""

import argparse
from pathlib import Path
import logging
import polars as pl
import pandas as pd
import numpy as np
import time
import statsmodels.api as sm

logger = logging.getLogger(__name__)


def load_sipp_data(sipp_path: Path) -> pl.DataFrame:
    """Load and prepare SIPP data for yearly averaging.
    
    Returns SIPP employed sample with conservative classification using 0.0/1.0 thresholds.
    """
    logger.info(f"Loading SIPP data from {sipp_path}")
    start_time = time.time()
    
    # Load SIPP data
    sipp = pl.read_csv(sipp_path, infer_schema_length=10000)
    logger.info(f"SIPP loaded: {sipp.height:,} rows in {time.time()-start_time:.1f}s")
    
    # Filter to employed sample using conservative approach
    # Keep only people with clear work arrangement classification
    sipp_employed = sipp.filter(
        (pl.col('s_full_remote_year') == 1) | 
        (pl.col('s_hybrid_year') == 1) | 
        (pl.col('s_inperson_year') == 1)
    )
    logger.info(f"SIPP employed sample: {sipp_employed.height:,} rows")
    
    return sipp_employed


def load_sipp_data_pandas(sipp_path: Path) -> pd.DataFrame:
    """Load and prepare SIPP data as pandas DataFrame for beta regression.
    
    Returns SIPP employed sample with harmonized characteristics comparable to CPS.
    """
    logger.info(f"Loading SIPP data as pandas from {sipp_path}")
    start_time = time.time()
    
    # Load SIPP data as pandas
    sipp = pd.read_csv(sipp_path)
    logger.info(f"SIPP loaded: {len(sipp):,} rows in {time.time()-start_time:.1f}s")
    
    # Filter to employed sample using conservative approach
    employed_filter = (
        (sipp['s_full_remote_year'] == 1) | 
        (sipp['s_hybrid_year'] == 1) | 
        (sipp['s_inperson_year'] == 1)
    )
    sipp_employed = sipp[employed_filter].copy()
    logger.info(f"SIPP employed sample: {len(sipp_employed):,} rows")
    
    return sipp_employed


def harmonize_characteristics(sipp_df: pd.DataFrame, cps_df: pl.DataFrame) -> tuple[pd.DataFrame, pl.DataFrame]:
    """Harmonize characteristics between SIPP and CPS for comparable matching variables.
    
    Returns harmonized SIPP (pandas) and CPS (polars) with consistent variable definitions.
    """
    logger.info("Harmonizing characteristics between SIPP and CPS...")
    
    # Convert CPS to pandas for easier harmonization
    cps_pd = cps_df.to_pandas()
    
    # =================================================================
    # YEAR HARMONIZATION
    # =================================================================
    # Ensure consistent year column name
    if 'YEAR' in cps_pd.columns and 'year' in sipp_df.columns:
        cps_pd = cps_pd.rename(columns={'YEAR': 'year'})
    
    # =================================================================
    # USE EXISTING HARMONIZED VARIABLES
    # =================================================================
    
    # SEX: Both datasets have harmonized 'sex' column 
    # Also keep raw SEX/ESEX for backup
    if 'SEX' in cps_pd.columns and 'ESEX' in sipp_df.columns:
        sipp_df = sipp_df.rename(columns={'ESEX': 'SEX'})
    
    # EDUCATION: Use harmonized edu3 (lt_ba, ba, adv)
    # Both datasets should have this
    
    # =================================================================
    # AGE HARMONIZATION
    # =================================================================
    # Create age4 from raw age variables for working-age population (25-64)
    
    def create_age4_from_raw_age(df, age_col):
        """Create age4 categories from raw age for working-age population."""
        df = df.copy()
        
        def categorize_age(age):
            if pd.isna(age):
                return None
            
            try:
                age_val = int(age)
                if 25 <= age_val <= 34:
                    return '25-34'
                elif 35 <= age_val <= 44:
                    return '35-44'
                elif 45 <= age_val <= 54:
                    return '45-54'
                elif 55 <= age_val <= 64:
                    return '55-64'
                else:
                    # Ages outside working range (0-24, 65+) 
                    return None
            except (ValueError, TypeError):
                return None
        
        # Create or update age4
        df['age4'] = df[age_col].apply(categorize_age)
        return df
    
    # Apply age harmonization to both datasets
    if 'TAGE' in sipp_df.columns:
        sipp_df = create_age4_from_raw_age(sipp_df, 'TAGE')
    elif 'AGE' in sipp_df.columns:
        sipp_df = create_age4_from_raw_age(sipp_df, 'AGE')
    
    if 'AGE' in cps_pd.columns:
        cps_pd = create_age4_from_raw_age(cps_pd, 'AGE')
    elif 'TAGE' in cps_pd.columns:
        cps_pd = create_age4_from_raw_age(cps_pd, 'TAGE')

    # AGE: Use harmonized age4 groups
    # Both datasets should have this
    
    # RACE: Keep raw race coding for now
    if 'RACE' in cps_pd.columns and 'ERACE' in sipp_df.columns:
        sipp_df = sipp_df.rename(columns={'ERACE': 'RACE'})
    
    # =================================================================
    # OCCUPATION HARMONIZATION
    # =================================================================
    # Create OCCSOC_broad in SIPP from 'occ' column to match CPS OCCSOC_broad
    
    def create_occsoc_broad_from_sipp_occ(df):
        """Create OCCSOC_broad from SIPP 'occ' field to match CPS format."""
        if 'occ' not in df.columns:
            return df
            
        df = df.copy()
        
        def clean_occ_to_broad(occ_code):
            if pd.isna(occ_code):
                return None
            
            try:
                # Convert to string and clean
                occ_str = str(occ_code).strip()
                
                # Replace any 'X' with '0'
                occ_clean = occ_str.replace('X', '0')
                
                # Remove any non-digit characters except hyphens
                import re
                occ_clean = re.sub(r'[^0-9-]', '', occ_clean)
                
                # Handle formats like "29-12XX" -> "29-1200"
                if '-' in occ_clean:
                    parts = occ_clean.split('-')
                    if len(parts) == 2:
                        major = parts[0]
                        minor = parts[1]
                        
                        # Ensure major is 2 digits
                        if len(major) == 1:
                            major = '0' + major
                        elif len(major) > 2:
                            major = major[:2]
                            
                        # For broad classification, set last digit to 0
                        if len(minor) >= 3:
                            minor_broad = minor[:3] + '0'
                        elif len(minor) == 2:
                            minor_broad = minor + '00'
                        elif len(minor) == 1:
                            minor_broad = minor + '000'
                        else:
                            minor_broad = '0000'
                            
                        return f"{major}-{minor_broad}"
                else:
                    # Handle codes without hyphens
                    if len(occ_clean) >= 4:
                        # Assume first 2 digits are major, rest are minor
                        major = occ_clean[:2]
                        minor = occ_clean[2:]
                        
                        # Set last digit to 0 for broad classification
                        if len(minor) >= 3:
                            minor_broad = minor[:3] + '0'
                        else:
                            minor_broad = minor.ljust(4, '0')
                            minor_broad = minor_broad[:3] + '0'
                            
                        return f"{major}-{minor_broad}"
                    else:
                        return None
                        
            except Exception:
                return None
        
        df['OCCSOC_broad'] = df['occ'].apply(clean_occ_to_broad)
        
        # Create occ_major from OCCSOC_broad
        def create_occ_major_from_broad(broad_code):
            if pd.isna(broad_code):
                return 'Missing'
            
            try:
                # Extract first 2 digits
                if '-' in str(broad_code):
                    major_code = int(str(broad_code).split('-')[0])
                else:
                    major_code = int(str(broad_code)[:2])
                
                # Map to major groups
                if major_code in [11, 13]:
                    return 'Management'
                elif 15 <= major_code <= 29:
                    return 'Professional'  
                elif 31 <= major_code <= 39:
                    return 'Service'
                elif major_code == 41:
                    return 'Sales'
                elif major_code == 43:
                    return 'Office'
                elif 45 <= major_code <= 59:
                    return 'Blue_Collar'
                else:
                    return 'Other'
            except (ValueError, TypeError):
                return 'Other'
        
        df['occ_major'] = df['OCCSOC_broad'].apply(create_occ_major_from_broad)
        return df
    
    sipp_df = create_occsoc_broad_from_sipp_occ(sipp_df)
    
    # For CPS, create OCCSOC_broad from OCCSOC if needed, then create occ_major
    def create_occ_major_from_cps_occsoc(df):
        """Create occ_major from CPS OCCSOC column (which has better coverage than OCCSOC_broad)."""
        df = df.copy()
        
        # If OCCSOC_broad is missing but OCCSOC exists, create it
        if 'OCCSOC' in df.columns:
            def convert_occsoc_to_broad(occ_code):
                if pd.isna(occ_code) or str(occ_code) == '0':
                    return None
                    
                try:
                    occ_str = str(occ_code).strip()
                    
                    if '-' in occ_str:
                        parts = occ_str.split('-')
                        if len(parts) == 2:
                            major = parts[0]
                            minor = parts[1]
                            
                            # For broad classification, set last digit to 0
                            if len(minor) >= 4:
                                minor_broad = minor[:3] + '0'
                            elif len(minor) == 3:
                                minor_broad = minor + '0'
                            elif len(minor) == 2:
                                minor_broad = minor + '00'
                            else:
                                minor_broad = minor.ljust(4, '0')
                                minor_broad = minor_broad[:3] + '0'
                                
                            return f'{major}-{minor_broad}'
                    return occ_str
                except:
                    return None
            
            # Fill missing OCCSOC_broad from OCCSOC
            if 'OCCSOC_broad' not in df.columns:
                df['OCCSOC_broad'] = df['OCCSOC'].apply(convert_occsoc_to_broad)
            else:
                # Fill nulls in OCCSOC_broad with converted OCCSOC
                mask_missing = df['OCCSOC_broad'].isna()
                df.loc[mask_missing, 'OCCSOC_broad'] = df.loc[mask_missing, 'OCCSOC'].apply(convert_occsoc_to_broad)
        
        # Create occ_major from OCCSOC_broad
        def cps_broad_to_major(broad_code):
            if pd.isna(broad_code) or str(broad_code) == '0':
                return 'Missing'
            
            try:
                # Extract first 2 digits
                if '-' in str(broad_code):
                    major_code = int(str(broad_code).split('-')[0])
                else:
                    major_code = int(str(broad_code)[:2])
                
                # Map to major groups (same logic as SIPP)
                if major_code in [11, 13]:
                    return 'Management'
                elif 15 <= major_code <= 29:
                    return 'Professional'  
                elif 31 <= major_code <= 39:
                    return 'Service'
                elif major_code == 41:
                    return 'Sales'
                elif major_code == 43:
                    return 'Office'
                elif 45 <= major_code <= 59:
                    return 'Blue_Collar'
                else:
                    return 'Other'
            except (ValueError, TypeError):
                return 'Other'
        
        df['occ_major'] = df['OCCSOC_broad'].apply(cps_broad_to_major)
        return df
    
    cps_pd = create_occ_major_from_cps_occsoc(cps_pd)
    
    # =================================================================
    # FINAL CLEANUP: DROP MISSING OBSERVATIONS
    # =================================================================
    # Drop observations with missing values in key harmonization variables
    
    key_vars = ['age4', 'occ_major', 'ind_major', 'edu3', 'sex']
    
    # Check initial counts
    sipp_initial = len(sipp_df)
    cps_initial = len(cps_pd)
    
    # Drop missing values in SIPP
    for var in key_vars:
        if var in sipp_df.columns:
            before = len(sipp_df)
            sipp_df = sipp_df[sipp_df[var].notna()]
            dropped = before - len(sipp_df)
            if dropped > 0:
                logger.info(f"SIPP: Dropped {dropped:,} observations with missing {var}")
    
    # Drop missing values in CPS (handle different cases for missing)
    for var in key_vars:
        if var in cps_pd.columns:
            before = len(cps_pd)
            cps_pd = cps_pd[
                (cps_pd[var].notna()) & 
                (cps_pd[var] != 'Missing') & 
                (cps_pd[var] != '0')
            ]
            dropped = before - len(cps_pd)
            if dropped > 0:
                logger.info(f"CPS: Dropped {dropped:,} observations with missing {var}")
    
    # Report final counts
    sipp_final = len(sipp_df)
    cps_final = len(cps_pd)
    
    logger.info(f"Final counts after dropping missing observations:")
    logger.info(f"  SIPP: {sipp_initial:,} -> {sipp_final:,} ({sipp_final/sipp_initial*100:.1f}% retained)")
    logger.info(f"  CPS: {cps_initial:,} -> {cps_final:,} ({cps_final/cps_initial*100:.1f}% retained)")
    
    # =================================================================
    # INDUSTRY HARMONIZATION  
    # =================================================================
    # Use SIPP 'ind' and CPS 'INDNAICS' for NAICS-based harmonization
    
    def create_ind_major_from_naics(df, naics_col='ind'):
        """Create major industry groups from NAICS codes."""
        if naics_col not in df.columns:
            return df
            
        df = df.copy()
        df['ind_major'] = 'Other'
        
        def map_naics_to_major(naics_code):
            if pd.isna(naics_code):
                return 'Missing'
            
            # Convert to string and handle various formats
            naics_str = str(naics_code).strip()
            
            # Skip invalid codes like '0'
            if naics_str in ['0', '0.0', 'nan']:
                return 'Missing'
                
            try:
                # Extract first 2-3 digits for major sector classification
                if '-' in naics_str:
                    naics_num = int(naics_str.split('-')[0])
                else:
                    naics_num = int(float(naics_str))  # Handle potential floats
                
                # Map to major groups using NAICS sectors
                if 11 <= naics_num <= 115:
                    return 'Agriculture'
                elif 211 <= naics_num <= 213:
                    return 'Extraction'
                elif naics_num == 22 or naics_num == 23:
                    return 'Construction'  
                elif 31 <= naics_num <= 339:
                    return 'Manufacturing'
                elif 42 <= naics_num <= 45 or 441 <= naics_num <= 459:
                    return 'Trade'
                elif 481 <= naics_num <= 493:
                    return 'Transportation'
                elif 51 <= naics_num <= 519:
                    return 'Information'
                elif 52 <= naics_num <= 53:
                    return 'Finance'
                elif 54 <= naics_num <= 56:
                    return 'Professional_Services'
                elif 61 <= naics_num <= 624:
                    return 'Education_Health'
                elif 71 <= naics_num <= 72:
                    return 'Arts_Entertainment'
                elif 81 <= naics_num <= 814:
                    return 'Other_Services'
                elif 92 <= naics_num <= 928:
                    return 'Public_Admin'
                else:
                    return 'Other'
            except (ValueError, TypeError):
                return 'Other'
        
        df['ind_major'] = df[naics_col].apply(map_naics_to_major)
        return df
    
    # Apply NAICS harmonization to both datasets
    sipp_df = create_ind_major_from_naics(sipp_df, 'ind')
    
    # For CPS, use INDNAICS instead of ind_broad
    if 'INDNAICS' in cps_pd.columns:
        cps_pd = create_ind_major_from_naics(cps_pd, 'INDNAICS')
    elif 'ind_broad' in cps_pd.columns:
        # Fallback to ind_broad if INDNAICS not available
        cps_pd['ind_major'] = cps_pd['ind_broad'].fillna('Missing')
    
    # =================================================================
    # FINAL VARIABLE SELECTION
    # =================================================================
    # Define common variables for matching
    common_vars = ['year']
    
    # Add demographic variables if available in both
    if 'sex' in sipp_df.columns and 'sex' in cps_pd.columns:
        common_vars.append('sex')
    elif 'SEX' in sipp_df.columns and 'SEX' in cps_pd.columns:
        common_vars.append('SEX')
    
    if 'edu3' in sipp_df.columns and 'edu3' in cps_pd.columns:
        common_vars.append('edu3')
    elif 'EDUC' in sipp_df.columns and 'EDUC' in cps_pd.columns:
        common_vars.append('EDUC')
    
    if 'age4' in sipp_df.columns and 'age4' in cps_pd.columns:
        common_vars.append('age4')
    elif 'AGE' in sipp_df.columns and 'AGE' in cps_pd.columns:
        common_vars.append('AGE')
    
    if 'RACE' in sipp_df.columns and 'RACE' in cps_pd.columns:
        common_vars.append('RACE')
    
    # Add job characteristics if successfully harmonized
    if 'occ_major' in sipp_df.columns and 'occ_major' in cps_pd.columns:
        common_vars.append('occ_major')
    
    if 'ind_major' in sipp_df.columns and 'ind_major' in cps_pd.columns:
        common_vars.append('ind_major')
    
    # Keep only common variables that exist in both datasets
    sipp_vars = [v for v in common_vars if v in sipp_df.columns]
    cps_vars = [v for v in common_vars if v in cps_pd.columns]
    common_final = list(set(sipp_vars) & set(cps_vars))
    
    # Add SIPP-specific variables (target and weights)
    sipp_specific = ['p_remote_day_year']  # Target variable
    if 'wsum_pm' in sipp_df.columns:
        sipp_specific.append('wsum_pm')
    elif 'WPFINWGT' in sipp_df.columns:
        sipp_specific.append('WPFINWGT')
    
    sipp_final_vars = common_final + [v for v in sipp_specific if v in sipp_df.columns]
    
    # Add CPS-specific variables (weights)  
    cps_specific = ['WTFINL']
    cps_final_vars = common_final + [v for v in cps_specific if v in cps_pd.columns]
    
    # Select final variables and clean missing values
    sipp_harmonized = sipp_df[sipp_final_vars].copy()
    cps_harmonized = cps_pd[cps_final_vars].copy()
    
    # Convert missing values to string for categorical variables
    categorical_vars = ['sex', 'edu3', 'age4', 'occ_major', 'ind_major']
    for var in categorical_vars:
        if var in sipp_harmonized.columns:
            sipp_harmonized[var] = sipp_harmonized[var].fillna('Missing').astype(str)
        if var in cps_harmonized.columns:
            cps_harmonized[var] = cps_harmonized[var].fillna('Missing').astype(str)
    
    logger.info(f"Harmonization complete:")
    logger.info(f"  Common matching variables: {common_final}")
    logger.info(f"  SIPP final shape: {sipp_harmonized.shape}")
    logger.info(f"  CPS final shape: {cps_harmonized.shape}")
    
    # Convert CPS back to polars
    cps_harmonized_pl = pl.from_pandas(cps_harmonized)
    
    return sipp_harmonized, cps_harmonized_pl


def test_harmonization(cps_path: Path, sipp_path: Path) -> None:
    """Test the harmonization between SIPP and CPS characteristics."""
    logger.info("=" * 80)
    logger.info("TESTING CHARACTERISTIC HARMONIZATION")
    logger.info("=" * 80)
    
    # Load data
    sipp_df = load_sipp_data_pandas(sipp_path)
    cps_df = pl.read_csv(cps_path, infer_schema_length=10000)
    
    # Apply filters to overlap years only
    overlap_years = [2018, 2019, 2020, 2021, 2022, 2023, 2024]
    sipp_df = sipp_df[sipp_df['year'].isin(overlap_years)]
    
    # Determine year column in CPS and filter
    cps_year_col = 'YEAR' if 'YEAR' in cps_df.columns else 'year'
    cps_df = cps_df.filter(pl.col(cps_year_col).is_in(overlap_years))
    
    logger.info(f"After year filtering:")
    logger.info(f"  SIPP: {len(sipp_df):,} rows")
    logger.info(f"  CPS: {cps_df.height:,} rows")
    
    # Perform harmonization
    sipp_harm, cps_harm = harmonize_characteristics(sipp_df, cps_df)
    
    # Show characteristics comparison
    logger.info("\n" + "=" * 60)
    logger.info("CHARACTERISTIC COMPARISON")
    logger.info("=" * 60)
    
    common_vars = [col for col in sipp_harm.columns if col in cps_harm.columns]
    logger.info(f"Common variables for matching: {common_vars}")
    
    # Show distributions for key categorical variables
    categorical_vars = ['SEX', 'age_group', 'educ_group', 'occ_broad', 'ind_broad']
    
    for var in categorical_vars:
        if var in common_vars:
            logger.info(f"\n--- {var.upper()} DISTRIBUTION ---")
            
            # SIPP distribution
            sipp_dist = sipp_harm[var].value_counts(normalize=True).sort_index()
            logger.info("SIPP:")
            for idx, val in sipp_dist.items():
                logger.info(f"  {idx}: {val:.3f}")
            
            # CPS distribution  
            cps_dist = cps_harm.group_by(var).agg(pl.len().alias('count')).with_columns(
                (pl.col('count') / pl.col('count').sum()).alias('pct')
            ).sort(var)
            logger.info("CPS:")
            for row in cps_dist.iter_rows(named=True):
                logger.info(f"  {row[var]}: {row['pct']:.3f}")
    
    # Show target variable (ALPHA) distribution in SIPP
    if 'p_remote_day_year' in sipp_harm.columns:
        logger.info(f"\n--- SIPP TARGET VARIABLE (p_remote_day_year) ---")
        alpha_stats = sipp_harm['p_remote_day_year'].describe()
        logger.info("SIPP remote work intensity distribution:")
        for stat, val in alpha_stats.items():
            logger.info(f"  {stat}: {val:.4f}")
        
        # Show by year
        alpha_by_year = sipp_harm.groupby('year')['p_remote_day_year'].agg(['mean', 'std', 'count'])
        logger.info("\nSIPP remote work by year:")
        for year, stats in alpha_by_year.iterrows():
            logger.info(f"  {year}: mean={stats['mean']:.4f}, std={stats['std']:.4f}, n={stats['count']}")
    
    # ================================================================
    # COMPREHENSIVE WORKFORCE COMPOSITION COMPARISON
    # ================================================================
    logger.info("\n" + "="*80)
    logger.info("COMPREHENSIVE WORKFORCE COMPOSITION COMPARISON")
    logger.info("="*80)
    
    # Function to calculate and display composition comparison
    def compare_compositions(sipp_df, cps_df, variable):
        logger.info(f"\n--- {variable.upper()} COMPOSITION ---")
        
        # Debug: Show sample values for IND_MAJOR
        if variable == 'ind_major':
            logger.info(f"\n🔍 DEBUGGING {variable.upper()} - SAMPLE VALUES:")
            logger.info(f"SIPP column '{variable}' sample values:")
            sipp_sample = sipp_df[variable].dropna().head(10).tolist()
            logger.info(f"  {sipp_sample}")
            logger.info(f"SIPP unique values ({len(sipp_df[variable].unique())} total):")
            sipp_unique = sorted(sipp_df[variable].dropna().unique())
            logger.info(f"  {sipp_unique}")
            
            logger.info(f"\nCPS column '{variable}' sample values:")
            # For polars dataframe
            cps_sample_data = cps_df.select(variable).filter(pl.col(variable).is_not_null()).head(10)
            cps_sample = [row[variable] for row in cps_sample_data.iter_rows(named=True)]
            logger.info(f"  {cps_sample}")
            
            # Get unique values from CPS
            cps_unique_data = cps_df.select(variable).filter(pl.col(variable).is_not_null()).unique().sort(variable)
            cps_unique = [row[variable] for row in cps_unique_data.iter_rows(named=True)]
            logger.info(f"CPS unique values ({len(cps_unique)} total):")
            logger.info(f"  {cps_unique}")
            
            # Check missing values
            sipp_missing = sipp_df[variable].isna().sum()
            cps_missing = cps_df.select(pl.col(variable).is_null().sum()).item()
            logger.info(f"\nMissing values:")
            logger.info(f"  SIPP: {sipp_missing:,} / {len(sipp_df):,} ({sipp_missing/len(sipp_df)*100:.1f}%)")
            logger.info(f"  CPS: {cps_missing:,} / {cps_df.height:,} ({cps_missing/cps_df.height*100:.1f}%)")
            
        # SIPP composition
        sipp_comp = sipp_df[variable].value_counts(normalize=True).sort_index()
        # CPS composition  
        cps_comp_raw = cps_df.group_by(variable).agg(pl.len().alias('count')).with_columns(
            (pl.col('count') / pl.col('count').sum()).alias('pct')
        ).sort(variable)
        
        # Convert CPS to dict for easier comparison
        cps_comp = {}
        for row in cps_comp_raw.iter_rows(named=True):
            if row[variable] is not None:
                cps_comp[row[variable]] = row['pct']
        
        # Create comparison table
        all_categories = sorted(set(list(sipp_comp.index) + list(cps_comp.keys())))
        
        logger.info(f"{'Category':<20} {'SIPP %':<10} {'CPS %':<10} {'Difference':<12} {'Ratio':<8}")
        logger.info("-" * 65)
        
        total_diff = 0
        for cat in all_categories:
            sipp_pct = sipp_comp.get(cat, 0) * 100
            cps_pct = cps_comp.get(cat, 0) * 100
            diff = cps_pct - sipp_pct
            ratio = cps_pct / sipp_pct if sipp_pct > 0 else float('inf')
            
            logger.info(f"{str(cat):<20} {sipp_pct:<10.2f} {cps_pct:<10.2f} {diff:<12.2f} {ratio:<8.2f}")
            total_diff += abs(diff)
        
        logger.info(f"{'TOTAL ABS DIFF:':<20} {'':<10} {'':<10} {total_diff:<12.2f}")
        
        return total_diff
    
    # Compare all harmonized characteristics
    composition_diffs = {}
    
    for var in ['sex', 'edu3', 'age4', 'occ_major', 'ind_major']:
        if var in sipp_harm.columns and var in cps_harm.columns:
            diff = compare_compositions(sipp_harm, cps_harm, var)
            composition_diffs[var] = diff
    
    # Year comparison (special handling since it's important for trends)
    logger.info(f"\n--- YEAR DISTRIBUTION ---")
    logger.info(f"{'Year':<8} {'SIPP %':<10} {'CPS %':<10} {'SIPP N':<12} {'CPS N':<12}")
    logger.info("-" * 60)
    
    sipp_year_dist = sipp_harm['year'].value_counts(normalize=True).sort_index()
    cps_year_dist_raw = cps_harm.group_by('year').agg(pl.len().alias('count')).with_columns(
        (pl.col('count') / pl.col('count').sum()).alias('pct')
    ).sort('year')
    
    sipp_year_counts = sipp_harm['year'].value_counts().sort_index()
    
    for row in cps_year_dist_raw.iter_rows(named=True):
        year = row['year']
        if year is not None:
            cps_pct = row['pct'] * 100
            cps_count = row['count']
            sipp_pct = sipp_year_dist.get(year, 0) * 100
            sipp_count = sipp_year_counts.get(year, 0)
            
            logger.info(f"{year:<8} {sipp_pct:<10.2f} {cps_pct:<10.2f} {sipp_count:<12,} {cps_count:<12,}")
    
    # Summary of composition differences
    logger.info(f"\n--- COMPOSITION ALIGNMENT SUMMARY ---")
    logger.info(f"{'Variable':<15} {'Total Abs Diff':<15} {'Alignment':<15}")
    logger.info("-" * 45)
    
    for var, diff in composition_diffs.items():
        if diff < 5:
            alignment = "Excellent"
        elif diff < 10:
            alignment = "Good"
        elif diff < 20:
            alignment = "Fair"
        else:
            alignment = "Poor"
        
        logger.info(f"{var:<15} {diff:<15.2f} {alignment:<15}")
    
    logger.info(f"\nInterpretation:")
    logger.info(f"- Total Abs Diff < 5%: Excellent alignment")
    logger.info(f"- Total Abs Diff < 10%: Good alignment") 
    logger.info(f"- Total Abs Diff < 20%: Fair alignment")
    logger.info(f"- Total Abs Diff >= 20%: Poor alignment (may need reweighting)")
    
    logger.info("=" * 80)
    logger.info("HARMONIZATION TEST COMPLETE")
    logger.info("=" * 80)


def run_beta_regression_imputation(
    cps_path: Path,
    sipp_path: Path,
    output_path: Path,
) -> Path:
    """Run beta regression imputation following the pooled model approach.
    
    Steps:
    1. Consolidate and prepare SIPP data with squeezed ALPHA
    2. Define pooled model formula with interactions
    3. Convert to pandas and train the model
    4. Predict on CPS data and return results
    """
    logger.info("=" * 80)
    logger.info("STARTING BETA REGRESSION IMPUTATION PIPELINE")
    logger.info("=" * 80)
    
    # ================================================================
    # STEP 1: CONSOLIDATE AND PREPARE DATA
    # ================================================================
    logger.info("Step 1: Loading and preparing SIPP data...")
    
    # Load SIPP as pandas for beta regression
    sipp_df_pd = load_sipp_data_pandas(sipp_path)
    
    # Load CPS
    logger.info("Loading CPS data...")
    cps_df = pl.read_csv(cps_path, infer_schema_length=10000)
    
    # Filter to overlap years only
    overlap_years = [2018, 2019, 2020, 2021, 2022, 2023, 2024]
    sipp_df_pd = sipp_df_pd[sipp_df_pd['year'].isin(overlap_years)]
    
    # Determine year column in CPS and filter
    cps_year_col = 'YEAR' if 'YEAR' in cps_df.columns else 'year'
    cps_df = cps_df.filter(pl.col(cps_year_col).is_in(overlap_years))
    
    logger.info(f"Data after year filtering:")
    logger.info(f"  SIPP: {len(sipp_df_pd):,} rows")
    logger.info(f"  CPS: {cps_df.height:,} rows")
    
    # Harmonize characteristics
    logger.info("Harmonizing characteristics...")
    sipp_harmonized, cps_harmonized = harmonize_characteristics(sipp_df_pd, cps_df)
    
    # Convert SIPP back to polars for easier manipulation
    sipp_pl = pl.from_pandas(sipp_harmonized)
    
    # Create squeezed ALPHA variable (values strictly between 0 and 1)
    logger.info("Creating squeezed ALPHA variable for beta regression...")
    n = sipp_pl.height
    sipp_pl = sipp_pl.with_columns(
        ((pl.col('p_remote_day_year') * (n - 1) + 0.5) / n).alias('ALPHA_squeezed')
    )
    
    # Verify squeezed ALPHA is in (0,1)
    alpha_min = sipp_pl.get_column('ALPHA_squeezed').min()
    alpha_max = sipp_pl.get_column('ALPHA_squeezed').max()
    logger.info(f"Squeezed ALPHA range: {alpha_min:.6f} - {alpha_max:.6f}")
    
    if alpha_min <= 0 or alpha_max >= 1:
        logger.warning("⚠️  Squeezed ALPHA not strictly in (0,1) interval!")
    else:
        logger.info("✅ Squeezed ALPHA properly bounded in (0,1)")
    
    # ================================================================
    # STEP 2: CONSISTENT DATA PREPARATION FOR BOTH DATASETS
    # ================================================================
    logger.info("Step 2: Preparing consistent data for model training and prediction...")
    
    # Convert both to pandas for consistent processing
    sipp_pd_for_model = sipp_pl.to_pandas()
    cps_pd_for_pred = cps_harmonized.to_pandas()
    
    # Handle missing values consistently for both datasets
    categorical_vars = ['year', 'occ_major', 'edu3', 'age4', 'sex', 'ind_major']
    
    # Fill missing values and convert to strings for both datasets
    for var in categorical_vars:
        if var in sipp_pd_for_model.columns:
            sipp_pd_for_model[var] = sipp_pd_for_model[var].fillna('Missing').astype(str)
        if var in cps_pd_for_pred.columns:
            cps_pd_for_pred[var] = cps_pd_for_pred[var].fillna('Missing').astype(str)
    
    # Ensure year column has consistent name in CPS
    if 'YEAR' in cps_pd_for_pred.columns and 'year' not in cps_pd_for_pred.columns:
        cps_pd_for_pred['year'] = cps_pd_for_pred['YEAR'].fillna('Missing').astype(str)
    
    # Get the union of all categorical levels from both datasets to ensure consistency
    logger.info("Ensuring consistent categorical levels between SIPP and CPS...")
    for var in categorical_vars:
        if var in sipp_pd_for_model.columns and var in cps_pd_for_pred.columns:
            # Get all unique levels from both datasets
            sipp_levels = set(sipp_pd_for_model[var].unique())
            cps_levels = set(cps_pd_for_pred[var].unique())
            all_levels = sorted(sipp_levels.union(cps_levels))
            
            # Convert to categorical with same levels in both datasets
            sipp_pd_for_model[var] = pd.Categorical(sipp_pd_for_model[var], categories=all_levels)
            cps_pd_for_pred[var] = pd.Categorical(cps_pd_for_pred[var], categories=all_levels)
            
            logger.info(f"  {var}: {len(all_levels)} levels ({len(sipp_levels)} in SIPP, {len(cps_levels)} in CPS)")
    
    # ================================================================
    # STEP 3: DEFINE THE POOLED MODEL FORMULA  
    # ================================================================
    logger.info("Step 3: Defining pooled model formula...")
    
    # Create interaction terms between YEAR and key predictors
    formula = """ALPHA_squeezed ~ C(year) * C(occ_major) + 
                                 C(year) * C(edu3) + 
                                 C(age4) + C(sex)"""
    
    # Add industry if available
    if 'ind_major' in sipp_pd_for_model.columns:
        formula += " + C(ind_major)"
    
    logger.info(f"Model formula: {formula}")
    
    # ================================================================
    # STEP 4: TRAIN THE MODEL
    # ================================================================
    logger.info("Step 4: Training pooled beta regression model...")
    
    try:
        # Use the BetaModel class from statsmodels.othermod.betareg
        from statsmodels.othermod.betareg import BetaModel
        
        # Use formula interface for beta regression
        pooled_model = BetaModel.from_formula(formula, data=sipp_pd_for_model)
        result = pooled_model.fit()
        
        logger.info("✅ Beta regression model fitted successfully!")
        logger.info(f"Model summary:")
        logger.info(f"  Observations: {result.nobs}")
        logger.info(f"  Log-likelihood: {result.llf:.2f}")
        logger.info(f"  AIC: {result.aic:.2f}")
        
        # Show key coefficient info
        logger.info("Key coefficients (first 10):")
        params = result.params.head(10)
        for param, coef in params.items():
            logger.info(f"  {param}: {coef:.4f}")
            
    except ImportError:
        logger.error("❌ statsmodels.othermod.betareg not available. Please install: pip install statsmodels>=0.13")
        raise
    except Exception as e:
        logger.error(f"❌ Model training failed: {e}")
        raise
    
    # ================================================================
    # STEP 5: PREDICT ON CPS DATA
    # ================================================================
    logger.info("Step 5: Generating predictions on CPS data...")
    
    logger.info(f"Predicting on {len(cps_pd_for_pred):,} CPS observations...")
    
    try:
        # Generate predictions (data already prepared consistently above)
        imputed_alpha = result.predict(cps_pd_for_pred)
        
        logger.info("✅ Predictions generated successfully!")
        logger.info(f"Imputed ALPHA statistics:")
        logger.info(f"  Min: {imputed_alpha.min():.4f}")
        logger.info(f"  Max: {imputed_alpha.max():.4f}")
        logger.info(f"  Mean: {imputed_alpha.mean():.4f}")
        logger.info(f"  Std: {imputed_alpha.std():.4f}")
        
        # Add predictions back to CPS polars DataFrame
        cps_with_predictions = cps_harmonized.with_columns(
            pl.Series("Y_imputed_ALPHA", imputed_alpha)
        )
        
        # Also add the original harmonized variables for completeness
        cps_final = cps_with_predictions.with_columns(
            pl.col("Y_imputed_ALPHA").alias("ALPHA")  # Main ALPHA for structural model
        )
        
    except Exception as e:
        logger.error(f"❌ Prediction failed: {e}")
        raise
    
    # ================================================================
    # STEP 6: DIAGNOSTICS AND OUTPUT
    # ================================================================
    logger.info("Step 6: Creating diagnostics...")
    
    # Year-level diagnostics
    year_col = 'year' if 'year' in cps_final.columns else 'YEAR'
    year_stats = cps_final.group_by(year_col).agg([
        pl.col('ALPHA').mean().alias('mean_alpha'),
        pl.col('ALPHA').std().alias('std_alpha'),
        pl.len().alias('count')
    ]).sort(year_col)
    
    logger.info("Imputed ALPHA by year:")
    for row in year_stats.iter_rows(named=True):
        year = row[year_col]
        mean_alpha = row['mean_alpha']
        std_alpha = row['std_alpha']
        count = row['count']
        logger.info(f"  {year}: mean={mean_alpha:.4f}, std={std_alpha:.4f}, n={count:,}")
    
    # Compare with original yearly averages from SIPP
    sipp_yearly = sipp_pl.group_by('year').agg([
        pl.col('p_remote_day_year').mean().alias('sipp_mean')
    ]).sort('year')
    
    logger.info("\nComparison with SIPP yearly averages:")
    for sipp_row in sipp_yearly.iter_rows(named=True):
        year = sipp_row['year']
        sipp_mean = sipp_row['sipp_mean']
        # Find corresponding CPS year
        cps_year_data = year_stats.filter(pl.col(year_col) == year)
        if cps_year_data.height > 0:
            cps_mean = cps_year_data.get_column('mean_alpha')[0]
            diff = cps_mean - sipp_mean
            logger.info(f"  {year}: SIPP={sipp_mean:.4f}, CPS_imputed={cps_mean:.4f}, diff={diff:.4f}")
    
    # ================================================================
    # STEP 7: SAVE OUTPUT
    # ================================================================
    logger.info("Step 7: Saving output...")
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cps_final.write_csv(str(output_path))
    
    logger.info("=" * 80)
    logger.info("BETA REGRESSION IMPUTATION COMPLETED SUCCESSFULLY")
    logger.info("=" * 80)
    logger.info(f"Output written to: {output_path}")
    logger.info(f"Final dataset: {cps_final.height:,} rows, {len(cps_final.columns)} columns")
    logger.info(f"Beta regression model captured year-specific and interaction effects")
    
    return output_path
    """Load and prepare SIPP data for yearly averaging.
    
    Returns SIPP employed sample with conservative classification using 0.0/1.0 thresholds.
    """
    logger.info(f"Loading SIPP data from {sipp_path}")
    start_time = time.time()
    
    # Load SIPP data
    sipp = pl.read_csv(sipp_path, infer_schema_length=10000)
    logger.info(f"SIPP loaded: {sipp.height:,} rows in {time.time()-start_time:.1f}s")
    
    # Filter to employed sample using conservative approach
    # Keep only people with clear work arrangement classification
    sipp_employed = sipp.filter(
        (pl.col('s_full_remote_year') == 1) | 
        (pl.col('s_hybrid_year') == 1) | 
        (pl.col('s_inperson_year') == 1)
    )
    logger.info(f"SIPP employed sample: {sipp_employed.height:,} rows")
    
    return sipp_employed


def calculate_yearly_averages(sipp_employed: pl.DataFrame) -> pl.DataFrame:
    """Calculate yearly averages of remote work fraction from SIPP employed sample."""
    logger.info("Calculating yearly averages of remote work fraction...")
    
    yearly_averages = sipp_employed.group_by('year').agg([
        pl.col('p_remote_day_year').mean().alias('avg_remote_fraction'),
        pl.len().alias('sipp_sample_size')
    ]).sort('year')
    
    logger.info("SIPP yearly remote work averages:")
    for row in yearly_averages.iter_rows(named=True):
        year = row['year']
        avg_remote = row['avg_remote_fraction']
        sample_size = row['sipp_sample_size']
        logger.info(f"  {year}: {avg_remote:.4f} (n={sample_size:,})")
    
    return yearly_averages


def load_cps_data(cps_path: Path) -> pl.DataFrame:
    """Load processed CPS data."""
    logger.info(f"Loading CPS data from {cps_path}")
    start_time = time.time()
    
    cps = pl.read_csv(cps_path, infer_schema_length=10000)
    logger.info(f"CPS loaded: {cps.height:,} rows in {time.time()-start_time:.1f}s")
    
    return cps


def impute_alpha_yearly_average(cps: pl.DataFrame, yearly_averages: pl.DataFrame) -> pl.DataFrame:
    """Impute ALPHA using simple yearly averaging approach.
    
    Assigns the same ALPHA value to all CPS workers within each year based on 
    SIPP yearly averages of remote work fraction. Only keeps CPS years that 
    have corresponding SIPP data.
    """
    logger.info("Performing yearly average imputation...")
    
    # Standardize year column names for join
    # CPS uses 'YEAR', SIPP uses 'year' - need to harmonize
    cps_year_col = 'YEAR' if 'YEAR' in cps.columns else 'year'
    sipp_year_col = 'year' if 'year' in yearly_averages.columns else 'YEAR'
    
    # Get available SIPP years
    sipp_years = set(yearly_averages.get_column(sipp_year_col).to_list())
    logger.info(f"SIPP years available: {sorted(sipp_years)}")
    
    # Filter CPS to only years with SIPP data
    cps_before = cps.height
    cps_years_before = sorted(cps.get_column(cps_year_col).unique().to_list())
    
    cps_filtered = cps.filter(pl.col(cps_year_col).is_in(list(sipp_years)))
    cps_after = cps_filtered.height
    cps_years_after = sorted(cps_filtered.get_column(cps_year_col).unique().to_list())
    
    dropped_years = set(cps_years_before) - set(cps_years_after)
    logger.info(f"CPS years before filter: {cps_years_before}")
    logger.info(f"CPS years after filter: {cps_years_after}")
    if dropped_years:
        logger.info(f"Dropped CPS years without SIPP data: {sorted(dropped_years)}")
        logger.info(f"Dropped {cps_before - cps_after:,} CPS records ({((cps_before - cps_after)/cps_before)*100:.1f}%)")
    
    # Rename for consistent join
    if cps_year_col != 'year':
        cps_filtered = cps_filtered.with_columns(pl.col(cps_year_col).alias('year'))
    if sipp_year_col != 'year':
        yearly_averages = yearly_averages.with_columns(pl.col(sipp_year_col).alias('year'))
    
    # Join yearly averages to CPS data (inner join to ensure no nulls)
    cps_imputed = cps_filtered.join(yearly_averages, on='year', how='inner')
    
    # Create ALPHA column from yearly averages
    cps_imputed = cps_imputed.with_columns(
        pl.col('avg_remote_fraction').alias('ALPHA')
    )
    
    # Verify imputation
    alpha_summary = cps_imputed.group_by('year').agg([
        pl.col('ALPHA').first().alias('alpha_value'),
        pl.col('ALPHA').n_unique().alias('unique_alphas'),
        pl.len().alias('cps_records'),
        pl.col('ALPHA').is_null().sum().alias('null_count')
    ]).sort('year')
    
    logger.info("CPS ALPHA imputation verification:")
    for row in alpha_summary.iter_rows(named=True):
        year = row['year']
        alpha = row['alpha_value']
        unique = row['unique_alphas']
        records = row['cps_records']
        nulls = row['null_count']
        alpha_str = f"{alpha:.4f}" if alpha is not None else "NULL"
        logger.info(f"  {year}: ALPHA={alpha_str}, unique_values={unique}, records={records:,}, nulls={nulls}")
    
    # Check for missing values (should be none with inner join)
    total_nulls = cps_imputed.get_column('ALPHA').is_null().sum()
    if total_nulls > 0:
        logger.warning(f"⚠️  Found {total_nulls} missing ALPHA values - unexpected with inner join")
    else:
        logger.info("✅ No missing ALPHA values - all years have SIPP data")
    
    # Check for perfect uniformity within years (should be 1 unique value per year)
    max_unique = alpha_summary.get_column('unique_alphas').max()
    if max_unique == 1:
        logger.info("✅ Perfect uniformity: exactly 1 unique ALPHA value per year")
    else:
        logger.warning(f"⚠️  Multiple ALPHA values within years detected (max={max_unique})")
    
    return cps_imputed


def create_diagnostics(cps_imputed: pl.DataFrame) -> dict:
    """Create diagnostic statistics for the imputation."""
    diagnostics = {}
    
    # Determine year column name (could be 'year' or 'YEAR')
    year_col = 'year' if 'year' in cps_imputed.columns else 'YEAR'
    
    # Overall statistics
    total_records = cps_imputed.height
    years_available = sorted(cps_imputed.get_column(year_col).unique().to_list())
    alpha_range = (
        cps_imputed.get_column('ALPHA').min(),
        cps_imputed.get_column('ALPHA').max()
    )
    
    diagnostics.update({
        'total_records': total_records,
        'years_available': years_available,
        'alpha_min': alpha_range[0],
        'alpha_max': alpha_range[1],
        'year_count': len(years_available)
    })
    
    # Weighted averages by year (if weights available)
    if 'WTFINL' in cps_imputed.columns:
        weighted_stats = cps_imputed.group_by(year_col).agg([
            (pl.col('ALPHA') * pl.col('WTFINL')).sum() / pl.col('WTFINL').sum(),
            pl.col('WTFINL').sum().alias('total_weight')
        ]).rename({'ALPHA': 'weighted_alpha'}).sort(year_col)
        
        logger.info("Weighted ALPHA averages by year:")
        for row in weighted_stats.iter_rows(named=True):
            year = row[year_col]
            w_alpha = row['weighted_alpha'] 
            weight = row['total_weight']
            logger.info(f"  {year}: {w_alpha:.4f} (weight={weight:,.0f})")
    
    return diagnostics


def run_yearly_imputation(
    cps_path: Path,
    sipp_path: Path,
    output_path: Path,
) -> Path:
    """Run the complete yearly averaging imputation pipeline.
    
    Args:
        cps_path: Path to processed CPS data
        sipp_path: Path to processed SIPP data  
        output_path: Path for output CSV with imputed ALPHA
        
    Returns:
        Path to the output file
    """
    logger.info("=" * 80)
    logger.info("STARTING YEARLY AVERAGING IMPUTATION PIPELINE")
    logger.info("=" * 80)
    
    # Step 1: Load and prepare SIPP data
    sipp_employed = load_sipp_data(sipp_path)
    
    # Step 2: Calculate yearly averages
    yearly_averages = calculate_yearly_averages(sipp_employed)
    
    # Step 3: Load CPS data
    cps = load_cps_data(cps_path)
    
    # Step 4: Perform imputation
    cps_imputed = impute_alpha_yearly_average(cps, yearly_averages)
    
    # Step 5: Create diagnostics
    diagnostics = create_diagnostics(cps_imputed)
    
    # Step 6: Clean up and select final columns
    # Keep essential columns for structural model
    year_col = 'year' if 'year' in cps_imputed.columns else 'YEAR'
    essential_cols = [
        year_col, 'WTFINL', 'AGE', 'SEX', 'RACE', 'EDUC',
        'ALPHA'  # Our imputed remote work intensity
    ]
    
    # Add any additional columns that exist in CPS
    additional_cols = [col for col in cps_imputed.columns 
                      if col not in essential_cols and col != 'avg_remote_fraction' and col != 'sipp_sample_size']
    
    final_cols = essential_cols + additional_cols
    final_cols = [col for col in final_cols if col in cps_imputed.columns]
    
    cps_final = cps_imputed.select(final_cols)
    
    # Step 7: Write output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cps_final.write_csv(str(output_path))
    
    logger.info("=" * 80)
    logger.info("IMPUTATION PIPELINE COMPLETED SUCCESSFULLY")
    logger.info("=" * 80)
    logger.info(f"Output written to: {output_path}")
    logger.info(f"Final dataset: {cps_final.height:,} rows, {len(cps_final.columns)} columns")
    logger.info(f"Years covered: {diagnostics['years_available']}")
    logger.info(f"ALPHA range: {diagnostics['alpha_min']:.4f} - {diagnostics['alpha_max']:.4f}")
    
    return output_path


def main():  # pragma: no cover
    """Command line interface for yearly averaging imputation."""
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    parser = argparse.ArgumentParser(
        description='SIPP -> CPS remote work imputation: yearly averages or beta regression.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Use default paths with yearly averaging (default)
  python impute_remote_work_match.py
  
  # Use sophisticated beta regression imputation
  python impute_remote_work_match.py --method beta-regression
  
  # Specify custom paths with beta regression
  python impute_remote_work_match.py --method beta-regression --cps data/processed/cps/cps_processed.csv --sipp data/processed/sipp/sipp_py_B.csv.gz --out output/cps_with_alpha_beta.csv
  
  # Test characteristic harmonization
  python impute_remote_work_match.py --test-harmonization --cps data/processed/cps/cps_processed.csv --sipp data/processed/sipp/sipp_py_B.csv.gz
        """
    )
    
    parser.add_argument('--cps', type=str, 
                       default='data/processed/cps/cps_processed.csv',
                       help='Path to processed CPS CSV file')
    parser.add_argument('--sipp', type=str,
                       default='data/processed/sipp/sipp_py_B.csv.gz', 
                       help='Path to processed SIPP CSV file')
    parser.add_argument('--out', type=str, 
                       default='output/cps_with_remote_match_conservative.csv',
                       help='Output CSV path for imputed CPS data')
    parser.add_argument('--method', type=str, choices=['yearly', 'beta-regression'],
                       default='yearly',
                       help='Imputation method: yearly averages or sophisticated beta regression')
    parser.add_argument('--test-harmonization', action='store_true',
                       help='Test characteristic harmonization between SIPP and CPS (no imputation)')
    
    args = parser.parse_args()

    # Convert to Path objects
    cps_path = Path(args.cps)
    sipp_path = Path(args.sipp)
    output_path = Path(args.out)
    
    # Check inputs exist
    if not cps_path.exists():
        raise FileNotFoundError(f"CPS file not found: {cps_path}")
    if not sipp_path.exists():
        raise FileNotFoundError(f"SIPP file not found: {sipp_path}")

    if args.test_harmonization:
        # Test harmonization only
        test_harmonization(cps_path, sipp_path)
    elif args.method == 'beta-regression':
        # Run sophisticated beta regression imputation
        result_path = run_beta_regression_imputation(
            cps_path=cps_path,
            sipp_path=sipp_path,
            output_path=output_path,
        )
        logger.info(f"✅ Beta regression imputation completed successfully: {result_path}")
    else:
        # Run the yearly averaging imputation
        result_path = run_yearly_imputation(
            cps_path=cps_path,
            sipp_path=sipp_path,
            output_path=output_path,
        )
        logger.info(f"✅ Yearly averaging imputation completed successfully: {result_path}")


if __name__ == '__main__':
    main()
