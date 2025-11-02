#!/usr/bin/env python3
"""
Comprehensive Data Harmonization Script

This script creates harmonized variables across SIPP and CPS datasets:
- Education: 7-level detailed education categories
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

# Define unified 7-category education schema
education_categories = {
    'less_than_hs': 'Less than High School (no diploma)',
    'hs_graduate': 'High School Graduate / GED',
    'college_sub_ba': 'Some College or Associate Degree',
    'bachelors': "Bachelor's Degree", 
    'masters': "Master's Degree",
    'professional': 'Professional Degree',
    'doctorate': 'Doctorate Degree'
}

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
        if code == 44:
            return 'masters'
        if code == 45:
            return 'professional'
        if code == 46:
            return 'doctorate'
        return None
    except (ValueError, TypeError):
        return None

def map_cps_education(educ_code):
    """Map CPS EDUC codes to unified 7-category schema."""
    if pd.isna(educ_code):
        return None
    try:
        code = int(educ_code)
        if code in [1,2,10,20,30,40,50,60]:
            return 'less_than_hs'
        if code in [71,73]:
            return 'hs_graduate'
        if code == 81:  # associate (and some college combined)
            return 'college_sub_ba'
        if code in [91,92]:
            return 'bachelors'
        if code == 111:
            return 'masters'
        if code in [123,124]:
            return 'professional'
        if code == 125:
            return 'doctorate'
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
    if 'occ' in sipp_df.columns:
        sipp_df['unified_occ'] = sipp_df['occ'].astype('Int64').astype(str)
    else:
        sipp_df['unified_occ'] = None
    if 'ind' in sipp_df.columns:
        sipp_df['unified_ind'] = sipp_df['ind'].astype('Int64').astype(str)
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
    
    sipp_path = 'data/raw/sipp/sipp_2018_2024_merged.csv'
    if not os.path.exists(sipp_path):
        print(f"❌ SIPP file not found at {sipp_path}")
        return None
    
    print(f"   Loading SIPP data from {sipp_path}...")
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
    sipp_df = filter_occ_ind_codes(sipp_df, occ_col='occ', ind_col='ind', dataset_name="SIPP")
    
    print(f"\n📊 SIPP Final Results:")
    print(f"   • Final observations: {len(sipp_df):,}")
    
    return sipp_df

def process_cps_data():
    """Load, harmonize, and filter CPS data."""
    print("\n" + "="*50)
    print("🚀 PROCESSING CPS DATA")
    print("="*50)
    
    cps_files = [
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
            pl.when(pl.col('EDUC').is_in([1,2,10,20,30,40,50,60])).then(pl.lit('less_than_hs'))
            .when(pl.col('EDUC').is_in([71,73])).then(pl.lit('hs_graduate'))
            .when(pl.col('EDUC') == 81).then(pl.lit('college_sub_ba'))
            .when(pl.col('EDUC').is_in([91,92])).then(pl.lit('bachelors'))
            .when(pl.col('EDUC') == 111).then(pl.lit('masters'))
            .when(pl.col('EDUC').is_in([123,124])).then(pl.lit('professional'))
            .when(pl.col('EDUC') == 125).then(pl.lit('doctorate'))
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
    higher_ed = {"bachelors","masters","professional","doctorate"}
    cps_share_high_ed = share(cps_pd, cps_weight_col, 'education_harmonized', list(higher_ed))
    sipp_share_high_ed = share(sipp_df, sipp_weight_col, 'education_harmonized', list(higher_ed))
    
    # Additional education breakdowns
    cps_share_hs_grad = share(cps_pd, cps_weight_col, 'education_harmonized', 'hs_graduate')
    sipp_share_hs_grad = share(sipp_df, sipp_weight_col, 'education_harmonized', 'hs_graduate')
    cps_share_some_college = share(cps_pd, cps_weight_col, 'education_harmonized', 'college_sub_ba')
    sipp_share_some_college = share(sipp_df, sipp_weight_col, 'education_harmonized', 'college_sub_ba')
    cps_share_advanced = share(cps_pd, cps_weight_col, 'education_harmonized', ['masters','professional','doctorate'])
    sipp_share_advanced = share(sipp_df, sipp_weight_col, 'education_harmonized', ['masters','professional','doctorate'])
    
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
        ["Observations (unweighted)", f"{n_cps:,}", f"{n_sipp:,}"],
        ["Weighted Population (millions)", f"{wsum_cps/1e6:.1f}" if not pd.isna(wsum_cps) else "N/A", f"{wsum_sipp/1e6:.1f}" if not pd.isna(wsum_sipp) else "N/A"],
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
        ["Share Advanced Degree (MA+)", fmt_pct(cps_share_advanced), fmt_pct(sipp_share_advanced)],
    ]

    # Create enhanced Markdown tables
    md_lines = [
        "#| label: tbl-enhanced-summary-stats",
        "#| tbl-cap: \"Enhanced Demographic Summary of Harmonized CPS and SIPP Samples\"",
        "#| tbl-colwidths: [50, 25, 25]",
        "",
        "| Variable | CPS Sample | SIPP Sample |",
        "|:------------------------------------------------|:-------------|:--------------|",
        *[f"| {r[0]} | {r[1]} | {r[2]} |" for r in rows],
        "",
        ": Enhanced summary statistics showing detailed breakdowns {#tbl-enhanced-summary-stats}",
    ]

    # Detailed education distribution table
    edu_order=["less_than_hs","hs_graduate","college_sub_ba","bachelors","masters","professional","doctorate"]
    edu_labels={"less_than_hs":"< High School","hs_graduate":"High School/GED","college_sub_ba":"Some College/Associate","bachelors":"Bachelor's","masters":"Master's","professional":"Professional","doctorate":"Doctorate"}
    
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
        "#| label: tbl-detailed-education",
        "#| tbl-cap: \"Detailed Education Distribution (Weighted % and Counts)\"",
        "#| tbl-colwidths: [40, 30, 30]",
        "",
        "| Education Category | CPS Share (Count) | SIPP Share (Count) |",
        "|:-------------------|:------------------|:-------------------|",
        *[f"| {r[0]} | {r[1]} | {r[2]} |" for r in edu_rows],
        "",
        ": Detailed education breakdown with weighted percentages and population counts {#tbl-detailed-education}",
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
        "\\caption{Enhanced Demographic Summary of Harmonized CPS and SIPP Samples}",
        "\\label{tbl-enhanced-summary-stats}",
        "\\begin{tabular}{lcc}","\\toprule",
        "Variable & CPS Sample & SIPP Sample \\\\","\\midrule",
        *[f"{esc(r[0])} & {esc(r[1])} & {esc(r[2])} \\\\" for r in rows],
        "\\bottomrule","\\end{tabular}","\\end{table}",
        "","% Detailed education distribution table",
        "\\begin{table}[!htbp]","\\centering",
        "\\caption{Detailed Education Distribution (Weighted \\% and Counts)}",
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
    
    print("📊 Harmonized Education Categories (7 levels):")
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
