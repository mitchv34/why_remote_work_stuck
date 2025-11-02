#!/usr/bin/env python3
"""
Comprehensive Data Harmonization Script

This script creates harmonized variables across SIPP and CPS datasets:
- Education: 5-level detailed education categories
- Age: Filtered 20-75 years with age groups  
- Sex: Standardized male/female coding

Usage:
    python src/empirical/stat_matching/harmonize_variables.py
"""

import pandas as pd
import polars as pl
import numpy as np
import os
import gzip
from pathlib import Path
from pathlib import Path

# Define unified 5-category education schema
education_categories = {
    'less_than_hs': 'Less than High School (no diploma)',
    'hs_graduate': 'High School Graduate / GED',
    'college_sub_ba': 'Some College or Associate Degree',
    'bachelors': "Bachelor's Degree", 
    'post-graduate': 'Post-Graduate Degree (Masters, Professional, Doctorate)'
}

def create_soc_groupings(occ_soc_col):
    """
    Create SOC groupings using only occ_soc column:
    - detailed: last digit != 0 (e.g., 11-1111)
    - broad: last digit == 0 and second-to-last != 0 (e.g., 11-1110)  
    - minor: last three digits == 000 and 4th-to-last != 0 (e.g., 11-1000)
    """
    # Normalize to 7-char SOC and replace X with 0
    normalized = (
        occ_soc_col.astype(str)
        .str.strip()
        .str.replace(r'(?i)X', '0', regex=True)
        .str.slice(0, 7)
        .replace('0', None)  # treat single '0' as null
    )
    
    # Create groupings
    detailed = np.where(
        normalized.notna() & (normalized.str[-1:] != '0'),
        normalized,
        None
    )
    
    broad = np.where(
        normalized.notna() & (normalized.str[-1:] == '0') & (normalized.str[-2:-1] != '0'),
        normalized,
        np.where(
            normalized.notna() & (normalized.str[-1:] != '0'),
            normalized.str[:-1] + '0',
            None
        )
    )
    
    minor = np.where(
        normalized.notna() & (normalized.str[-3:] == '000') & (normalized.str[-4:-3] != '0'),
        normalized,
        np.where(
            normalized.notna() & (normalized.str[-1:] != '0'),
            normalized.str[:-3] + '000',
            np.where(
                normalized.notna() & (normalized.str[-1:] == '0') & (normalized.str[-2:-1] != '0'),
                normalized.str[:-3] + '000',
                None
            )
        )
    )
    
    return detailed, broad, minor

def add_teleworkability_from_crosswalk(df, occ_col_name, dataset_name):
    """
    Add teleworkability (psi) to harmonized data by first mapping OCC codes to SOC, then assigning teleworkability.
    
    Args:
        df: DataFrame with occupation codes
        occ_col_name: Name of the occupation column ('TJB1_OCC' for SIPP, 'OCC' for CPS)
        dataset_name: 'SIPP' or 'CPS' for logging
        
    Returns:
        DataFrame with psi column added
    """
    if occ_col_name not in df.columns:
        print(f"⚠️  Warning: {occ_col_name} column not found in {dataset_name} data. Adding null psi column.")
        if hasattr(df, 'with_columns'):  # Polars
            return df.with_columns(pl.lit(None).alias("psi"))
        else:  # Pandas
            df['psi'] = None
            return df
    
    try:
        # Load OCC->SOC crosswalk
        occ_soc_path = Path("data/aux/OCC_SOC_CW.csv")
        if not occ_soc_path.exists():
            print(f"⚠️  Warning: OCC-SOC crosswalk not found at {occ_soc_path}. Adding null psi column.")
            if hasattr(df, 'with_columns'):  # Polars
                return df.with_columns(pl.lit(None).alias("psi"))
            else:  # Pandas
                df['psi'] = None
                return df
        
        # Load teleworkability crosswalk
        tw_path = Path("data/aux/wfh_estimates.csv")
        if not tw_path.exists():
            print(f"⚠️  Warning: Teleworkability file not found at {tw_path}. Adding null psi column.")
            if hasattr(df, 'with_columns'):  # Polars
                return df.with_columns(pl.lit(None).alias("psi"))
            else:  # Pandas
                df['psi'] = None
                return df
        
        if hasattr(df, 'with_columns'):  # Polars DataFrame
            # Load crosswalks
            occ_soc_cw = pl.read_csv(str(occ_soc_path))
            tw_df = pl.read_csv(str(tw_path))
            
            # Step 1: Map OCC to SOC using crosswalk (like in ipums_process.py and sipp_process.py)
            # Normalize OCC codes and map to SOC
            df_with_soc = df.with_columns(
                pl.col(occ_col_name).cast(pl.Utf8).str.strip_chars().alias("__occ_clean")
            ).join(
                occ_soc_cw.select([
                    pl.col("OCC").cast(pl.Utf8).str.strip_chars().alias("__occ_clean"),
                    pl.col("SOC").alias("occ_soc")
                ]),
                on="__occ_clean",
                how="left"
            ).drop("__occ_clean")
            
            # Step 2: Create SOC groupings from the mapped SOC codes
            df_with_groupings = df_with_soc.with_columns([
                # Normalize SOC codes: replace X with 0, take first 7 chars
                pl.col("occ_soc").cast(pl.Utf8).str.strip_chars()
                    .str.replace_all(r"(?i)X", "0")
                    .str.slice(0, 7)
                    .pipe(lambda x: pl.when(x == "0").then(None).otherwise(x))
                    .alias("__soc_norm")
            ])
            
            # Create detailed/broad/minor SOC groupings
            detailed_mask = pl.col("__soc_norm").str.slice(-1) != "0"
            broad_mask = (pl.col("__soc_norm").str.slice(-1) == "0") & (pl.col("__soc_norm").str.slice(-2, 1) != "0")
            minor_mask = (pl.col("__soc_norm").str.slice(-3) == "000") & (pl.col("__soc_norm").str.slice(-4, 1) != "0")
            
            df_with_groupings = df_with_groupings.with_columns([
                pl.when(detailed_mask).then(pl.col("__soc_norm")).otherwise(None).alias("soc_detailed"),
                pl.when(broad_mask).then(pl.col("__soc_norm"))
                  .when(detailed_mask).then(pl.col("__soc_norm").str.slice(0, 6) + pl.lit("0"))
                  .otherwise(None).alias("soc_broad"),
                pl.when(minor_mask).then(pl.col("__soc_norm"))
                  .when(detailed_mask).then(pl.col("__soc_norm").str.slice(0, 4) + pl.lit("000"))
                  .when(broad_mask).then(pl.col("__soc_norm").str.slice(0, 4) + pl.lit("000"))
                  .otherwise(None).alias("soc_minor"),
            ])
            
            # Step 3: Prepare teleworkability lookups
            tw_clean = tw_df.select([
                pl.col("OCC_CODE").cast(pl.Utf8).str.strip_chars()
                    .str.slice(0, 7)
                    .str.replace_all(r"(?i)X", "0")
                    .alias("OCC"),
                pl.col("ESTIMATE_WFH_ABLE").cast(pl.Float64).alias("TELEWORKABLE"),
            ])
            
            # Create detailed/broad/minor teleworkability aggregations
            tw_detailed = tw_clean.group_by("OCC").agg(
                pl.col("TELEWORKABLE").mean().alias("tw_detailed")
            )
            
            tw_broad = tw_detailed.with_columns(
                (pl.col("OCC").str.slice(0, 6) + pl.lit("0")).alias("OCC_broad")
            ).group_by("OCC_broad").agg(
                pl.col("tw_detailed").mean().alias("tw_broad")
            )
            
            tw_minor = tw_detailed.with_columns(
                (pl.col("OCC").str.slice(0, 4) + pl.lit("000")).alias("OCC_minor")
            ).group_by("OCC_minor").agg(
                pl.col("tw_detailed").mean().alias("tw_minor")
            )
            
            # Step 4: Join teleworkability scores
            result = (
                df_with_groupings
                .join(tw_detailed, left_on="soc_detailed", right_on="OCC", how="left")
                .join(tw_broad, left_on="soc_broad", right_on="OCC_broad", how="left")
                .join(tw_minor, left_on="soc_minor", right_on="OCC_minor", how="left")
            )
            
            # Step 5: Create psi using hierarchy (detailed -> broad -> minor)
            result = result.with_columns(
                pl.coalesce([
                    pl.col("tw_detailed"),
                    pl.col("tw_broad"),
                    pl.col("tw_minor")
                ]).alias("psi")
            ).drop([
                "__soc_norm", "soc_detailed", "soc_broad", "soc_minor",
                "tw_detailed", "tw_broad", "tw_minor",
                "OCC", "OCC_broad", "OCC_minor"
            ], strict=False)
            
        else:  # Pandas DataFrame
            # Load crosswalks
            occ_soc_cw = pd.read_csv(str(occ_soc_path))
            tw_df = pd.read_csv(str(tw_path))
            
            # Step 1: Map OCC to SOC
            occ_mapping = occ_soc_cw.copy()
            occ_mapping['OCC'] = occ_mapping['OCC'].astype(str).str.strip()
            occ_mapping['SOC'] = occ_mapping['SOC'].astype(str).str.strip()
            
            df['__occ_clean'] = df[occ_col_name].astype(str).str.strip()
            df_with_soc = df.merge(
                occ_mapping[['OCC', 'SOC']].rename(columns={'OCC': '__occ_clean', 'SOC': 'occ_soc'}),
                on='__occ_clean',
                how='left'
            ).drop(columns=['__occ_clean'])
            
            # Step 2: Create SOC groupings and teleworkability mapping (simplified)
            def normalize_soc(soc_code):
                if pd.isna(soc_code):
                    return None
                soc_str = str(soc_code).strip().upper().replace('X', '0')[:7]
                return soc_str if len(soc_str) == 7 and soc_str != '0' else None
            
            def get_soc_groupings(soc_code):
                if pd.isna(soc_code):
                    return None, None, None
                norm_soc = normalize_soc(soc_code)
                if not norm_soc:
                    return None, None, None
                    
                # Detailed: exact code if last digit != 0
                detailed = norm_soc if norm_soc[-1] != '0' else None
                
                # Broad: XX-XXX0 format
                if norm_soc[-1] == '0' and norm_soc[-2] != '0':
                    broad = norm_soc
                elif norm_soc[-1] != '0':
                    broad = norm_soc[:-1] + '0'
                else:
                    broad = None
                
                # Minor: XX-X000 format
                if norm_soc[-3:] == '000' and norm_soc[-4] != '0':
                    minor = norm_soc
                elif norm_soc[-3:] != '000':
                    minor = norm_soc[:-3] + '000'
                else:
                    minor = None
                    
                return detailed, broad, minor
            
            # Apply SOC groupings
            soc_groupings = df_with_soc['occ_soc'].apply(get_soc_groupings)
            df_with_soc['soc_detailed'] = [x[0] for x in soc_groupings]
            df_with_soc['soc_broad'] = [x[1] for x in soc_groupings]
            df_with_soc['soc_minor'] = [x[2] for x in soc_groupings]
            
            # Step 3: Create teleworkability mappings
            tw_clean = tw_df.copy()
            tw_clean['OCC_norm'] = tw_clean['OCC_CODE'].apply(normalize_soc)
            tw_clean = tw_clean.dropna(subset=['OCC_norm'])
            
            # Create teleworkability dictionaries
            tw_detailed_dict = tw_clean.groupby('OCC_norm')['ESTIMATE_WFH_ABLE'].mean().to_dict()
            
            tw_broad_data = tw_clean.copy()
            tw_broad_data['OCC_broad'] = tw_broad_data['OCC_norm'].str[:6] + '0'
            tw_broad_dict = tw_broad_data.groupby('OCC_broad')['ESTIMATE_WFH_ABLE'].mean().to_dict()
            
            tw_minor_data = tw_clean.copy()
            tw_minor_data['OCC_minor'] = tw_minor_data['OCC_norm'].str[:4] + '000'
            tw_minor_dict = tw_minor_data.groupby('OCC_minor')['ESTIMATE_WFH_ABLE'].mean().to_dict()
            
            # Step 4: Assign psi using hierarchy
            def get_psi(detailed, broad, minor):
                if pd.notna(detailed) and detailed in tw_detailed_dict:
                    return tw_detailed_dict[detailed]
                elif pd.notna(broad) and broad in tw_broad_dict:
                    return tw_broad_dict[broad]
                elif pd.notna(minor) and minor in tw_minor_dict:
                    return tw_minor_dict[minor]
                else:
                    return None
            
            df_with_soc['psi'] = [
                get_psi(d, b, m) for d, b, m in zip(
                    df_with_soc['soc_detailed'],
                    df_with_soc['soc_broad'],
                    df_with_soc['soc_minor']
                )
            ]
            
            # Clean up temporary columns
            result = df_with_soc.drop(columns=['soc_detailed', 'soc_broad', 'soc_minor'])
        
        # Report coverage
        if hasattr(result, 'height'):  # Polars
            total_rows = result.height
            psi_coverage = result.filter(pl.col("psi").is_not_null()).height
        else:  # Pandas
            total_rows = len(result)
            psi_coverage = result['psi'].notna().sum()
            
        coverage_pct = (psi_coverage / total_rows) * 100 if total_rows > 0 else 0
        print(f"✅ {dataset_name}: Added psi (teleworkability) - {psi_coverage:,}/{total_rows:,} ({coverage_pct:.1f}%) with valid scores")
        
        return result
        
    except Exception as e:
        print(f"⚠️  Error adding teleworkability to {dataset_name}: {e}")
        if hasattr(df, 'with_columns'):  # Polars
            return df.with_columns(pl.lit(None).alias("psi"))
        else:  # Pandas
            df['psi'] = None
            return df

def map_sipp_education(educ_code):
    """Map SIPP EEDUC codes to unified 7-category schema."""
    if pd.isna(educ_code):
        return None
    try:
        code = int(educ_code)
        if code in [31,32,33,34,35,36,37,38]:
            return 'less_than_hs'
        if code == 39:
            return 'hs_graduate'
        if code in [40,41,42]:  # some college + associate
            return 'college_sub_ba'
        if code == 43:
            return 'bachelors'
        if code in [44, 45, 46]:
            return 'post-graduate'
        return None
    except (ValueError, TypeError):
        return None

def map_cps_education(educ_code):
    """Map CPS EDUC codes to unified 7-category schema."""
    if pd.isna(educ_code):
        return None
    try:
        code = int(educ_code)
        if code in [1, 2, 10, 11, 12, 13, 14, 20, 21, 22, 30, 31, 32, 40, 50, 60]:
            return 'less_than_hs'
        if code in [71,73]:
            return 'hs_graduate'
        if code in [80, 81, 90, 91, 92, 100, 110]:
            return 'college_sub_ba'
        if code in [111, 120, 121, 122]:
            return 'bachelors'
        if code in [123, 124, 125]:
            return 'post-graduate'
        return None
    except (ValueError, TypeError):
        return None

def harmonize_years_sipp(df, year_col='year'):
    """Filter SIPP to common years with CPS."""
    print(f"   📅 Processing SIPP years using {year_col}...")
    
    if year_col not in df.columns:
        print(f"   ❌ {year_col} not found in SIPP")
        return df
    
    initial_count = len(df)
    common_years = [2018, 2019, 2020, 2021, 2022, 2023, 2024]
    
    # Filter to common years
    df = df[df[year_col].isin(common_years)]
    final_count = len(df)
    dropped_years = initial_count - final_count
    
    df['year_harmonized'] = df[year_col]
    
    print(f"      • Common years: {min(common_years)}-{max(common_years)}")
    print(f"      • Dropped {dropped_years:,} observations from non-common years")
    print(f"      • Final count: {final_count:,} ({final_count/initial_count*100:.1f}% retained)")
    
    return df

def harmonize_years_cps(df, year_col='YEAR'):
    """Filter CPS to common years with SIPP."""
    print(f"   📅 Processing CPS years using {year_col}...")
    
    if year_col not in df.columns:
        print(f"   ❌ {year_col} not found in CPS")
        return df
    
    initial_count = df.height
    common_years = [2018, 2019, 2020, 2021, 2022, 2023, 2024]
    
    # Filter to common years
    df = df.filter(pl.col(year_col).is_in(common_years))
    final_count = df.height
    dropped_years = initial_count - final_count
    
    df = df.with_columns([
        pl.col(year_col).alias('year_harmonized')
    ])
    
    print(f"      • Common years: {min(common_years)}-{max(common_years)}")
    print(f"      • Dropped {dropped_years:,} observations from non-common years")
    print(f"      • Final count: {final_count:,} ({final_count/initial_count*100:.1f}% retained)")
    
    return df

def harmonize_age_sipp(df, age_col='TAGE'):
    """Harmonize SIPP age: filter 20-75, keep raw age values, drop missing."""
    print(f"   🎂 Processing SIPP age using {age_col}...")
    
    if age_col not in df.columns:
        print(f"   ❌ {age_col} not found in SIPP")
        return df
    
    initial_count = len(df)
    
    # Drop missing age values
    df = df[df[age_col].notna()]
    after_missing = len(df)
    dropped_missing = initial_count - after_missing
    
    # Filter age range 20-75
    df = df[(df[age_col] >= 20) & (df[age_col] <= 75)]
    after_filter = len(df)
    dropped_age_range = after_missing - after_filter
    
    # Keep raw age values (no grouping)
    df['age_harmonized'] = df[age_col]
    
    print(f"      • Dropped {dropped_missing:,} missing age observations")
    print(f"      • Dropped {dropped_age_range:,} outside age range 20-75")
    print(f"      • Final count: {after_filter:,} ({after_filter/initial_count*100:.1f}% retained)")
    print(f"      • Age range: {df['age_harmonized'].min():.0f} to {df['age_harmonized'].max():.0f} years")
    
    return df

def harmonize_age_cps(df, age_col='AGE'):
    """Harmonize CPS age: filter 20-75, keep raw age values, drop missing."""
    print(f"   🎂 Processing CPS age using {age_col}...")
    
    if age_col not in df.columns:
        print(f"   ❌ {age_col} not found in CPS")
        return df
    
    initial_count = df.height
    
    # Drop missing age values and filter age range 20-75
    df = df.filter(
        (pl.col(age_col).is_not_null()) & 
        (pl.col(age_col) >= 20) & 
        (pl.col(age_col) <= 75)
    )
    
    final_count = df.height
    dropped_total = initial_count - final_count
    
    # Keep raw age values (no grouping)
    df = df.with_columns([
        pl.col(age_col).alias('age_harmonized')
    ])
    
    print(f"      • Dropped {dropped_total:,} observations (missing + outside 20-75)")
    print(f"      • Final count: {final_count:,} ({final_count/initial_count*100:.1f}% retained)")
    print(f"      • Age range: {df['age_harmonized'].min()} to {df['age_harmonized'].max()} years")
    
    return df

def harmonize_sex_sipp(df, sex_col='ESEX'):
    """Harmonize SIPP sex: create male/female, drop missing."""
    print(f"   ⚧ Processing SIPP sex using {sex_col}...")
    
    if sex_col not in df.columns:
        print(f"   ❌ {sex_col} not found in SIPP")
        return df
    
    initial_count = len(df)
    
    # Drop missing sex values
    df = df[df[sex_col].notna()]
    after_missing = len(df)
    dropped_missing = initial_count - after_missing
    
    # Map SIPP sex codes (1=male, 2=female)
    def map_sipp_sex(sex_code):
        if pd.isna(sex_code):
            return None
        try:
            code = int(sex_code)
            if code == 1:
                return 'male'
            elif code == 2:
                return 'female'
            else:
                return None
        except (ValueError, TypeError):
            return None
    
    df['sex_harmonized'] = df[sex_col].apply(map_sipp_sex)
    
    # Drop any remaining invalid sex codes
    df = df[df['sex_harmonized'].notna()]
    final_count = len(df)
    dropped_invalid = after_missing - final_count
    
    print(f"      • Dropped {dropped_missing:,} missing sex observations")
    print(f"      • Dropped {dropped_invalid:,} invalid sex codes")
    print(f"      • Final count: {final_count:,} ({final_count/initial_count*100:.1f}% retained)")
    
    return df

def harmonize_sex_cps(df, sex_col='SEX'):
    """Harmonize CPS sex: create male/female, drop missing."""
    print(f"   ⚧ Processing CPS sex using {sex_col}...")
    
    if sex_col not in df.columns:
        print(f"   ❌ {sex_col} not found in CPS")
        return df
    
    initial_count = df.height
    
    # Map CPS sex codes (1=male, 2=female) and drop missing/invalid
    df = df.with_columns([
        pl.when(pl.col(sex_col) == 1).then(pl.lit('male'))
        .when(pl.col(sex_col) == 2).then(pl.lit('female'))
        .otherwise(None).alias('sex_harmonized')
    ]).filter(pl.col('sex_harmonized').is_not_null())
    
    final_count = df.height
    dropped_total = initial_count - final_count
    
    print(f"      • Dropped {dropped_total:,} observations (missing + invalid sex codes)")
    print(f"      • Final count: {final_count:,} ({final_count/initial_count*100:.1f}% retained)")
    
    return df

def filter_occ_ind_codes(df, occ_col='OCC', ind_col='IND', dataset_name="Dataset"):
    """Filter out invalid OCC and IND codes for both SIPP and CPS."""
    print(f"   🏭 Processing {dataset_name} occupation and industry filtering...")
    
    # Determine dataframe type and initial count
    is_polars = hasattr(df, 'height')
    initial_count = df.height if is_polars else len(df)
    
    # Codes to filter out
    invalid_occ_codes = [0, 9840]  # 0=Not in universe, 9840=Armed Forces
    invalid_ind_codes = [0, 9890]  # 0=N/A (not applicable), 9890=Armed Forces
    
    # Apply filters
    if occ_col in df.columns:
        if is_polars:  # Polars
            df = df.filter(~pl.col(occ_col).is_in(invalid_occ_codes))
        else:  # Pandas
            df = df[~df[occ_col].isin(invalid_occ_codes)]
    
    if ind_col in df.columns:
        if is_polars:  # Polars
            df = df.filter(~pl.col(ind_col).is_in(invalid_ind_codes))
        else:  # Pandas
            df = df[~df[ind_col].isin(invalid_ind_codes)]
    
    final_count = df.height if is_polars else len(df)
    dropped_total = initial_count - final_count
    
    print(f"      • Dropped {dropped_total:,} observations with invalid OCC/IND codes")
    print(f"      • Final count: {final_count:,} ({final_count/initial_count*100:.1f}% retained)")
    
    return df

def build_unified_occ_ind_codes(sipp_df, cps_df):
    """Create unified occupation and industry code columns."""
    if 'TJB1_OCC' in sipp_df.columns:
        sipp_df['unified_occ'] = sipp_df['TJB1_OCC'].astype('Int64').astype(str)
    else:
        sipp_df['unified_occ'] = None
    if 'TJB1_IND' in sipp_df.columns:
        sipp_df['unified_ind'] = sipp_df['TJB1_IND'].astype('Int64').astype(str)
    else:
        sipp_df['unified_ind'] = None
    
    # For CPS, ensure string versions for unified codes
    if 'OCC' in cps_df.columns:
        cps_df = cps_df.with_columns(pl.col('OCC').cast(pl.Utf8).alias('unified_occ'))
    else:
        cps_df = cps_df.with_columns(pl.lit(None).alias('unified_occ'))
    if 'IND' in cps_df.columns:
        cps_df = cps_df.with_columns(pl.col('IND').cast(pl.Utf8).alias('unified_ind'))
    else:
        cps_df = cps_df.with_columns(pl.lit(None).alias('unified_ind'))
        
    return sipp_df, cps_df

def apply_common_support(sipp_df, cps_df):
    """Filter both SIPP and CPS to only include occupation and industry codes present in both."""
    print("\n🤝 Applying common support filtering for OCC and IND codes...")
    
    # Get common codes
    sipp_occ = set(sipp_df['unified_occ'].dropna().unique())
    cps_occ = set(cps_df.select('unified_occ').drop_nulls().to_series().to_list())
    common_occ = sipp_occ.intersection(cps_occ)
    
    sipp_ind = set(sipp_df['unified_ind'].dropna().unique())
    cps_ind = set(cps_df.select('unified_ind').drop_nulls().to_series().to_list())
    common_ind = sipp_ind.intersection(cps_ind)
    
    # Filter SIPP
    sipp_initial = len(sipp_df)
    sipp_df = sipp_df[sipp_df['unified_occ'].isin(common_occ) & sipp_df['unified_ind'].isin(common_ind)]
    sipp_final = len(sipp_df)
    
    # Filter CPS
    cps_initial = cps_df.height
    cps_df = cps_df.filter(pl.col('unified_occ').is_in(common_occ) & pl.col('unified_ind').is_in(common_ind))
    cps_final = cps_df.height
    
    print(f"   SIPP: Dropped {sipp_initial - sipp_final:,} rows ({ (sipp_initial - sipp_final) / sipp_initial * 100:.1f}%)")
    print(f"   CPS:  Dropped {cps_initial - cps_final:,} rows ({ (cps_initial - cps_final) / cps_initial * 100:.1f}%)")
    
    return sipp_df, cps_df

def process_sipp_data():
    """Load, harmonize, and filter SIPP data."""
    print("\n" + "="*50)
    print("🚀 PROCESSING SIPP DATA")
    print("="*50)
    
    # Try different possible SIPP file paths
    sipp_paths = [
        'data/raw/sipp/sipp_2018_2024_merged.csv',
        'data/raw/sipp/sipp_2018_2024.csv.gz',
        'data/raw/sipp/sipp_2018_2024.csv'
    ]
    
    sipp_path = None
    for path in sipp_paths:
        if os.path.exists(path):
            sipp_path = path
            break
    
    if sipp_path is None:
        print(f"❌ SIPP file not found in any of these locations: {sipp_paths}")
        return None
    
    print(f"   Loading SIPP data from {sipp_path}...")
    if sipp_path.endswith('.gz'):
        sipp_df = pd.read_csv(sipp_path, compression='gzip', low_memory=False)
    else:
        sipp_df = pd.read_csv(sipp_path, low_memory=False)
    print(f"✅ SIPP loaded: {len(sipp_df):,} rows")
    
    # Education harmonization
    print(f"\n🎓 SIPP Education Harmonization")
    print("-" * 30)
    if 'EEDUC' in sipp_df.columns:
        sipp_df['education_harmonized'] = sipp_df['EEDUC'].apply(map_sipp_education)
    else:
        print("❌ No EEDUC column found in SIPP")
        return None
        
    # Year harmonization
    print(f"\n📅 SIPP Year Harmonization")
    print("-" * 30)
    sipp_df = harmonize_years_sipp(sipp_df)
    
    # Age harmonization
    print(f"\n🎂 SIPP Age Harmonization")
    print("-" * 30)
    sipp_df = harmonize_age_sipp(sipp_df)
    
    # Sex harmonization
    print(f"\n⚧ SIPP Sex Harmonization")
    print("-" * 30)
    sipp_df = harmonize_sex_sipp(sipp_df)
    
    # Occupation and Industry filtering  
    print(f"\n🏭 SIPP Occupation and Industry Filtering")
    print("-" * 30)
    sipp_df = filter_occ_ind_codes(sipp_df, occ_col='TJB1_OCC', ind_col='TJB1_IND', dataset_name="SIPP")
    
    print(f"\n📊 SIPP Final Results:")
    print(f"   • Final observations: {len(sipp_df):,}")
    
    return sipp_df

def calculate_cps_alpha(df):
    """Calculate ALPHA (remote work intensity) from TELWRKPAY/TELWRKHR/UHRSWORKT.
    
    Based on the logic from ipums_process.py:
    - TELWRKPAY=0: NIU (not in universe) -> None
    - TELWRKPAY=2: No telework -> 0.0  
    - TELWRKPAY=1: Calculate TELWRKHR/UHRSWORKT ratio
    - Handle missing/invalid codes (997, 999) -> None
    - Clip final result to [0, 1]
    """
    # Check if required columns exist
    required_cols = ["TELWRKHR", "TELWRKPAY", "UHRSWORKT"]
    missing_cols = [col for col in required_cols if col not in df.columns]
    
    if missing_cols:
        print(f"   ⚠️  Missing columns for ALPHA calculation: {missing_cols}")
        print(f"   📝 Adding ALPHA column as null")
        return df.with_columns(pl.lit(None).cast(pl.Float64).alias("ALPHA"))
    
    print(f"   ✅ All required columns present: {required_cols}")
    
    # Cast to appropriate numeric types
    df = df.with_columns([
        pl.col("TELWRKHR").cast(pl.Float64),
        pl.col("TELWRKPAY").cast(pl.Int64), 
        pl.col("UHRSWORKT").cast(pl.Float64),
    ])
    
    # Count initial data availability
    initial_telwrkpay = df.filter(pl.col("TELWRKPAY").is_not_null()).height
    print(f"   📊 Non-null TELWRKPAY records: {initial_telwrkpay:,}")
    
    # ALPHA calculation logic
    df = df.with_columns(
        pl.when(pl.col("TELWRKPAY") == 0)  # NIU (Not In Universe)
         .then(pl.lit(None))
        .when(pl.col("TELWRKPAY") == 2)    # No telework
         .then(0.0)
        .when(pl.col("TELWRKPAY") == 1)    # Has telework - compute ratio
         .then(
            pl.when(
                # Handle missing/invalid hour codes  
                pl.col("UHRSWORKT").is_in([0.0, 997.0, 999.0]) | 
                (pl.col("TELWRKHR") == 999.0) |
                pl.col("UHRSWORKT").is_null() | 
                pl.col("TELWRKHR").is_null()
            ).then(pl.lit(None))
             .otherwise(pl.col("TELWRKHR") / pl.col("UHRSWORKT"))
         )
        .otherwise(pl.lit(None))  # Any other TELWRKPAY codes
        .alias("ALPHA")
    )
    
    # Clip ALPHA to [0, 1] range
    df = df.with_columns(
        pl.when(pl.col("ALPHA").is_not_null())
        .then(pl.col("ALPHA").clip(0.0, 1.0))
        .otherwise(pl.col("ALPHA"))
        .alias("ALPHA")
    )
    
    # Report statistics
    alpha_stats = df.select([
        pl.col("ALPHA").count().alias("total_obs"),
        pl.col("ALPHA").is_not_null().sum().alias("non_null_alpha"),
        pl.col("ALPHA").filter(pl.col("ALPHA") == 0.0).count().alias("zero_alpha"),
        pl.col("ALPHA").filter(pl.col("ALPHA") > 0.0).count().alias("positive_alpha"),
        pl.col("ALPHA").filter(pl.col("ALPHA") == 1.0).count().alias("full_remote"),
        pl.col("ALPHA").mean().alias("mean_alpha"),
    ])
    
    # Extract values properly
    stats_row = alpha_stats.row(0)
    total_obs, non_null_alpha, zero_alpha, positive_alpha, full_remote, mean_alpha = stats_row
    
    print(f"   📈 ALPHA Statistics:")
    print(f"      • Total observations: {total_obs:,}")
    print(f"      • Non-null ALPHA: {non_null_alpha:,} ({non_null_alpha/total_obs*100:.1f}%)")
    print(f"      • Zero remote (ALPHA=0): {zero_alpha:,}")
    print(f"      • Some remote (ALPHA>0): {positive_alpha:,}")
    print(f"      • Full remote (ALPHA=1): {full_remote:,}")
    if mean_alpha is not None:
        print(f"      • Mean ALPHA: {mean_alpha:.4f}")
    
    # Year-wise breakdown
    if "year_harmonized" in df.columns:
        print(f"   📅 ALPHA by Year:")
        year_stats = df.group_by("year_harmonized").agg([
            pl.col("ALPHA").count().alias("total"),
            pl.col("ALPHA").is_not_null().sum().alias("with_alpha"),
            pl.col("ALPHA").mean().alias("mean_alpha")
        ]).sort("year_harmonized")
        
        for row in year_stats.iter_rows():
            year, total, with_alpha, mean_alpha = row
            coverage = with_alpha/total*100 if total > 0 else 0
            mean_str = f"{mean_alpha:.4f}" if mean_alpha is not None else "N/A"
            print(f"      • {year}: {with_alpha:,}/{total:,} ({coverage:.1f}%) - Mean: {mean_str}")
    
    return df

def process_cps_data():
    """Load, harmonize, and filter CPS data."""
    print("\n" + "="*50)
    print("🚀 PROCESSING CPS DATA")
    print("="*50)
    
    cps_files = [
        'data/raw/cps/cps_2013_2025.csv.gz',
        'data/raw/cps/cps_2013_2025_a.csv.gz',
        'data/raw/cps/cps_2013_2025_b.csv.gz'
    ]
    
    cps_df = None
    for path in cps_files:
        if os.path.exists(path):
            try:
                print(f"   Trying {path}...")
                cps_df = pl.read_csv(path, infer_schema_length=10000)
                print(f"✅ CPS loaded: {cps_df.height:,} rows")
                
                if 'OCC' in cps_df.columns:
                    cps_df = cps_df.with_columns(pl.col('OCC').cast(pl.Int64))
                if 'IND' in cps_df.columns:
                    cps_df = cps_df.with_columns(pl.col('IND').cast(pl.Int64))
                
                break
            except Exception as e:
                print(f"   ❌ Error loading {path}: {e}")
    
    if cps_df is None:
        print(f"❌ No CPS file could be loaded")
        return None
    
    # Education harmonization  
    print(f"\n🎓 CPS Education Harmonization")
    print("-" * 30)
    if 'EDUC' in cps_df.columns:
        cps_df = cps_df.with_columns([
            pl.when(pl.col('EDUC').is_in([1,2,10,11,12,13,14,20,21,22,30,31,32,40,50,60])).then(pl.lit('less_than_hs'))
            .when(pl.col('EDUC').is_in([71,73])).then(pl.lit('hs_graduate'))
            .when(pl.col('EDUC').is_in([80,81,90,91,92,100,110])).then(pl.lit('college_sub_ba'))
            .when(pl.col('EDUC').is_in([111,120,121,122])).then(pl.lit('bachelors'))
            .when(pl.col('EDUC').is_in([123,124,125])).then(pl.lit('post-graduate'))
            .otherwise(None).alias('education_harmonized')
        ])
    else:
        print(f"❌ No EDUC column found in CPS")
        return None
    
    # Year harmonization
    print(f"\n📅 CPS Year Harmonization")
    print("-" * 30)
    cps_df = harmonize_years_cps(cps_df)
    
    # Age harmonization
    print(f"\n🎂 CPS Age Harmonization")
    print("-" * 30)
    cps_df = harmonize_age_cps(cps_df)
    
    # Sex harmonization
    print(f"\n⚧ CPS Sex Harmonization")
    print("-" * 30)
    cps_df = harmonize_sex_cps(cps_df)
    
    # ALPHA calculation (remote work intensity)
    print(f"\n🏠 CPS ALPHA Calculation (Remote Work Intensity)")
    print("-" * 30)
    cps_df = calculate_cps_alpha(cps_df)
    
    # Occupation and Industry filtering
    print(f"\n🏭 CPS Occupation and Industry Filtering")
    print("-" * 30)
    cps_df = filter_occ_ind_codes(cps_df, occ_col='OCC', ind_col='IND', dataset_name="CPS")
    
    print(f"\n📊 CPS Final Results:")
    print(f"   • Final observations: {cps_df.height:,}")
    
    return cps_df

def generate_summary_tables(sipp_df, cps_df):
    """Generate comprehensive demographic and economic summary tables with enhanced detail (Markdown & LaTeX)."""
    print("\n🧮 Generating enhanced summary statistics tables (CPS vs SIPP)...")
    tables_dir = "tables"
    os.makedirs(tables_dir, exist_ok=True)
    
    # Detect weight columns
    sipp_weight_col = next((c for c in ["wsum_pm","weight","panel_weight"] if c in sipp_df.columns), None)
    cps_weight_col = "WTFINL" if hasattr(cps_df,'columns') and 'WTFINL' in cps_df.columns else None
    cps_pd = cps_df.to_pandas() if hasattr(cps_df,'to_pandas') else cps_df

    def _series(x):
        return x.to_pandas() if hasattr(x,'to_pandas') else (x.to_series() if hasattr(x,'to_series') else x)

    def wmean(v,w):
        v = _series(v)
        if v is None or len(v)==0: return float('nan')
        if w is None: return float(pd.Series(v).mean())
        w = pd.Series(w); v = pd.Series(v)
        denom = w.sum()
        return float((v*w).sum()/denom) if denom else float('nan')

    def wstd(v,w):
        v = _series(v)
        if v is None or len(v)==0: return float('nan')
        v = pd.Series(v)
        if w is None: return float(v.std())
        w = pd.Series(w); denom = w.sum()
        if denom==0: return float('nan')
        mean = (v*w).sum()/denom
        var_num = (w*(v-mean)**2).sum()
        eff_n = denom**2/(w**2).sum() if (w**2).sum() else 1
        var = var_num/max(eff_n-1,1)
        return float(var**0.5)

    def wquant(values, weights, qs):
        vals = pd.Series(values)
        if weights is None:
            return [float(vals.quantile(q)) for q in qs]
        dfq = pd.DataFrame({'v':vals,'w':pd.Series(weights)}).sort_values('v')
        cum = dfq['w'].cumsum(); tot = dfq['w'].sum(); out=[]
        for q in qs:
            thr = q*tot
            row = dfq.loc[cum>=thr].head(1)
            out.append(float(row['v'].iloc[0]) if not row.empty else float('nan'))
        return out

    def share(df, weight_col, col, positive_values):
        if col not in df.columns:
            return float('nan')
        mask = df[col].isin(positive_values) if isinstance(positive_values, (list, set, tuple)) else (df[col] == positive_values)
        if weight_col and weight_col in df.columns:
            w = df[weight_col]; denom = w.sum()
            return float((w[mask].sum() / denom) if denom else float('nan'))
        return float(mask.mean())

    # Extract enhanced statistics
    sipp_age = _series(sipp_df['age_harmonized']).astype(float)
    cps_age = _series(cps_pd['age_harmonized']).astype(float)
    sipp_w = _series(sipp_df[sipp_weight_col]) if sipp_weight_col else None
    cps_w = _series(cps_pd[cps_weight_col]) if cps_weight_col else None
    
    # Age statistics
    sipp_age_mean, sipp_age_sd = wmean(sipp_age,sipp_w), wstd(sipp_age,sipp_w)
    cps_age_mean, cps_age_sd = wmean(cps_age,cps_w), wstd(cps_age,cps_w)
    cps_q25,cps_q50,cps_q75 = wquant(cps_age,cps_w,[0.25,0.5,0.75])
    sipp_q25,sipp_q50,sipp_q75 = wquant(sipp_age,sipp_w,[0.25,0.5,0.75])
    
    # Demographic shares
    cps_share_male = share(cps_pd, cps_weight_col, 'sex_harmonized', 'male')
    sipp_share_male = share(sipp_df, sipp_weight_col, 'sex_harmonized', 'male')
    higher_ed = {"bachelors","post-graduate"}
    cps_share_high_ed = share(cps_pd, cps_weight_col, 'education_harmonized', list(higher_ed))
    sipp_share_high_ed = share(sipp_df, sipp_weight_col, 'education_harmonized', list(higher_ed))
    
    # Additional education breakdowns
    cps_share_hs_grad = share(cps_pd, cps_weight_col, 'education_harmonized', 'hs_graduate')
    sipp_share_hs_grad = share(sipp_df, sipp_weight_col, 'education_harmonized', 'hs_graduate')
    cps_share_some_college = share(cps_pd, cps_weight_col, 'education_harmonized', 'college_sub_ba')
    sipp_share_some_college = share(sipp_df, sipp_weight_col, 'education_harmonized', 'college_sub_ba')
    cps_share_advanced = share(cps_pd, cps_weight_col, 'education_harmonized', 'post-graduate')
    sipp_share_advanced = share(sipp_df, sipp_weight_col, 'education_harmonized', 'post-graduate')
    
    # Age group breakdowns
    def age_group_share(df, weight_col, min_age, max_age):
        if 'age_harmonized' not in df.columns:
            return float('nan')
        mask = (df['age_harmonized'] >= min_age) & (df['age_harmonized'] <= max_age)
        if weight_col and weight_col in df.columns:
            w = df[weight_col]; denom = w.sum()
            return float((w[mask].sum() / denom) if denom else float('nan'))
        return float(mask.mean())
    
    cps_share_young = age_group_share(cps_pd, cps_weight_col, 20, 34)
    sipp_share_young = age_group_share(sipp_df, sipp_weight_col, 20, 34)
    cps_share_mid = age_group_share(cps_pd, cps_weight_col, 35, 49)
    sipp_share_mid = age_group_share(sipp_df, sipp_weight_col, 35, 49)
    cps_share_older = age_group_share(cps_pd, cps_weight_col, 50, 75)
    sipp_share_older = age_group_share(sipp_df, sipp_weight_col, 50, 75)

    # Sample sizes and weights
    n_cps = len(cps_pd)
    n_sipp = len(sipp_df)
    wsum_cps = float(cps_pd[cps_weight_col].sum()) if cps_weight_col and cps_weight_col in cps_pd.columns else float('nan')
    wsum_sipp = float(sipp_df[sipp_weight_col].sum()) if sipp_weight_col and sipp_weight_col in sipp_df.columns else float('nan')

    # Unique occupation/industry counts
    n_occ_cps = cps_pd['unified_occ'].nunique() if 'unified_occ' in cps_pd.columns else 0
    n_occ_sipp = sipp_df['unified_occ'].nunique() if 'unified_occ' in sipp_df.columns else 0
    n_ind_cps = cps_pd['unified_ind'].nunique() if 'unified_ind' in cps_pd.columns else 0
    n_ind_sipp = sipp_df['unified_ind'].nunique() if 'unified_ind' in sipp_df.columns else 0

    def fmt_mean_sd(mean, sd):
        return "N/A" if mean is None or sd is None or pd.isna(mean) or pd.isna(sd) else f"{mean:.1f} ({sd:.1f})"
    def fmt_share(x):
        return "N/A" if x is None or pd.isna(x) else f"{x:.3f}"
    def fmt_pct(x):
        return "N/A" if x is None or pd.isna(x) else f"{x*100:.1f}%"

    # Build enhanced summary table with much more detail
    rows = [
        ["**Sample Characteristics**","",""],
        ["Observations", f"{n_cps:,}", f"{n_sipp:,}"],
        ["Unique Occupation Codes", f"{n_occ_cps:,}", f"{n_occ_sipp:,}"],
        ["Unique Industry Codes", f"{n_ind_cps:,}", f"{n_ind_sipp:,}"],
        ["","",""],
        ["**Age Distribution**","",""],
        ["Age (Mean (SD))", fmt_mean_sd(cps_age_mean,cps_age_sd), fmt_mean_sd(sipp_age_mean,sipp_age_sd)],
        ["Age p25 / p50 / p75", f"{cps_q25:.0f} / {cps_q50:.0f} / {cps_q75:.0f}", f"{sipp_q25:.0f} / {sipp_q50:.0f} / {sipp_q75:.0f}"],
        ["Share Age 20-34", fmt_pct(cps_share_young), fmt_pct(sipp_share_young)],
        ["Share Age 35-49", fmt_pct(cps_share_mid), fmt_pct(sipp_share_mid)],
        ["Share Age 50-75", fmt_pct(cps_share_older), fmt_pct(sipp_share_older)],
        ["","",""],
        ["**Gender & Education**","",""],
        ["Share Male", fmt_pct(cps_share_male), fmt_pct(sipp_share_male)],
        ["Share High School Graduate", fmt_pct(cps_share_hs_grad), fmt_pct(sipp_share_hs_grad)],
        ["Share Some College/Associate", fmt_pct(cps_share_some_college), fmt_pct(sipp_share_some_college)],
        ["Share Bachelor's or Higher", fmt_pct(cps_share_high_ed), fmt_pct(sipp_share_high_ed)],
        ["Share Advanced Degree (Post-Grad)", fmt_pct(cps_share_advanced), fmt_pct(sipp_share_advanced)],
    ]

    # Create enhanced Markdown tables
    md_lines = [
        "| Variable | CPS Sample | SIPP Sample |",
        "|:------------------------------------------------|:-------------|:--------------|",
        *[f"| {r[0]} | {r[1]} | {r[2]} |" for r in rows],
        "",
        ": Summary statistics showing detailed breakdowns {#tbl-enhanced-summary-stats}",
    ]

    # Detailed education distribution table
    edu_order=["less_than_hs","hs_graduate","college_sub_ba","bachelors","post-graduate"]
    edu_labels={"less_than_hs":"< High School","hs_graduate":"High School/GED","college_sub_ba":"Some College/Associate","bachelors":"Bachelor's","post-graduate":"Post-Graduate"}
    
    def wshare(df,wcol,col,val):
        if col not in df.columns: return float('nan')
        mask = df[col]==val
        if wcol and wcol in df.columns:
            w = df[wcol]; den = w.sum(); return float((w[mask].sum()/den) if den else float('nan'))
        return float(mask.mean())
    
    def wcount(df,wcol,col,val):
        if col not in df.columns: return 0
        mask = df[col]==val
        if wcol and wcol in df.columns:
            return int(df[mask][wcol].sum())
        return int(mask.sum())
    
    edu_rows=[]
    for cat in edu_order:
        cps_share = wshare(cps_pd,cps_weight_col,'education_harmonized',cat)
        sipp_share = wshare(sipp_df,sipp_weight_col,'education_harmonized',cat)
        cps_count = wcount(cps_pd,cps_weight_col,'education_harmonized',cat)
        sipp_count = wcount(sipp_df,sipp_weight_col,'education_harmonized',cat)
        edu_rows.append([
            edu_labels.get(cat,cat), 
            f"{fmt_pct(cps_share)} ({cps_count:,})", 
            f"{fmt_pct(sipp_share)} ({sipp_count:,})"
        ])
    
    md_lines += [
        "",
        "| Education Category | CPS Share (Count) | SIPP Share (Count) |",
        "|:-------------------|:------------------|:-------------------|",
        *[f"| {r[0]} | {r[1]} | {r[2]} |" for r in edu_rows],
        "",
        ": Detailed education breakdown with percentages and population counts {#tbl-detailed-education}",
    ]

    # Write markdown file
    with open(os.path.join(tables_dir,'summary_stats.md'),'w') as f:
        f.write("\n".join(md_lines))
    print("   📝 Enhanced Markdown tables written -> tables/summary_stats.md")

    # Enhanced LaTeX tables
    def esc(x): return x.replace('%','\\%').replace('_','\\_') if isinstance(x,str) else x
    latex = [
        "% Auto-generated enhanced tables (CPS vs SIPP)",
        "\\begin{table}[!htbp]","\\centering",
        "\\caption{Summary Statistics of Harmonized CPS and SIPP Samples}",
        "\\label{tbl-enhanced-summary-stats}",
        "\\begin{tabular}{lcc}","\\toprule",
        "Variable & CPS Sample & SIPP Sample \\\\","\\midrule",
        *[f"{esc(r[0])} & {esc(r[1])} & {esc(r[2])} \\\\" for r in rows],
        "\\bottomrule","\\end{tabular}","\\end{table}",
        "","% Detailed education distribution table",
        "\\begin{table}[!htbp]","\\centering",
        "\\caption{Education Distribution by Category}",
        "\\label{tbl-detailed-education}",
        "\\begin{tabular}{lcc}","\\toprule",
        "Education Category & CPS Share (Count) & SIPP Share (Count) \\\\","\\midrule",
        *[f"{esc(r[0])} & {esc(r[1])} & {esc(r[2])} \\\\" for r in edu_rows],
        "\\bottomrule","\\end{tabular}","\\end{table}"
    ]
    
    with open(os.path.join(tables_dir,'summary_stats.tex'),'w') as f:
        f.write("\n".join(latex))
    print("   📄 Enhanced LaTeX tables written -> tables/summary_stats.tex")
    print("✅ Enhanced summary statistics tables generated with much more detail!")

def main():
    """Main function to orchestrate the data harmonization process."""
    print("="*80)
    print("COMPREHENSIVE DATA HARMONIZATION")
    print("="*80)
    
    print("\n📚 EDUCATION HARMONIZATION PLAN")
    print("="*50)
    
    print("📊 Harmonized Education Categories (5 levels):")
    for i, (code, desc) in enumerate(education_categories.items(), 1):
        print(f"   {i:2d}. {code}: {desc}")
    
    # Process both datasets
    sipp_df = process_sipp_data()
    if sipp_df is None:
        print("❌ Failed to process SIPP data")
        return None, None
        
    cps_df = process_cps_data()
    if cps_df is None:
        print("❌ Failed to process CPS data")
        return None, None
        
    # Build unified raw OCC/IND codes
    sipp_df, cps_df = build_unified_occ_ind_codes(sipp_df, cps_df)

    # Apply common support filtering
    sipp_df, cps_df = apply_common_support(sipp_df, cps_df)
    
    # Add teleworkability (psi) after filtering to improve efficiency
    print(f"\n🔬 Adding teleworkability (psi) to filtered datasets...")
    
    # Add psi to both SIPP and CPS using unified_occ column
    sipp_df = add_teleworkability_from_crosswalk(sipp_df, 'unified_occ', 'SIPP')
    cps_df = add_teleworkability_from_crosswalk(cps_df, 'unified_occ', 'CPS')
    
    # Export harmonized datasets
    out_dir = "data/processed/harmonized"
    os.makedirs(out_dir, exist_ok=True)
    
    print(f"\n💾 Saving complete datasets with harmonized variables...")
    
    # For SIPP: Save all columns
    sipp_out = os.path.join(out_dir, 'sipp_harmonized_complete.csv')
    sipp_df.to_csv(sipp_out, index=False)
    print(f"   📊 SIPP: {len(sipp_df.columns)} columns, {len(sipp_df):,} rows")
    
    # For CPS: Save all columns
    cps_out = os.path.join(out_dir, 'cps_harmonized_complete.csv')
    cps_df.write_csv(cps_out)
    print(f"   📊 CPS: {len(cps_df.columns)} columns, {cps_df.height:,} rows")
    
    print(f"\n💾 Saved complete SIPP -> {sipp_out}")
    print(f"💾 Saved complete CPS  -> {cps_out}")
    print("\n✅ Comprehensive harmonization complete!")
    
    # Generate enhanced summary statistics tables
    try:
        generate_summary_tables(sipp_df, cps_df)
    except Exception as e:
        print(f"⚠️  Failed to generate summary tables: {e}")
    
    return sipp_df, cps_df

if __name__ == "__main__":
    main()
