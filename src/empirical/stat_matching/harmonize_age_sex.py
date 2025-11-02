#!/usr/bin/env python3
"""
Age and Sex Harmonization Script

This script creates harmonized age and sex variables for both SIPP and CPS datasets,
filters observations to ages 20-75, and drops missing values in both variables.

Usage:
    python src/empirical/stat_matching/harmonize_age_sex.py
"""

import pandas as pd
import polars as pl
import numpy as np
import os

def harmonize_age_sex():
    """Create harmonized age and sex variables for both SIPP and CPS datasets."""
    
    print("="*80)
    print("AGE AND SEX HARMONIZATION")
    print("="*80)
    
    # =================================================================
    # AGE AND SEX HARMONIZATION PLAN
    # =================================================================
    
    print("\n👥 AGE AND SEX HARMONIZATION PLAN")
    print("="*50)
    
    # Define age categories
    age_categories = {
        '20-24': 'Ages 20-24',
        '25-29': 'Ages 25-29',
        '30-34': 'Ages 30-34',
        '35-39': 'Ages 35-39',
        '40-44': 'Ages 40-44',
        '45-49': 'Ages 45-49',
        '50-54': 'Ages 50-54',
        '55-59': 'Ages 55-59',
        '60-64': 'Ages 60-64',
        '65-69': 'Ages 65-69',
        '70-75': 'Ages 70-75'
    }
    
    print("📊 Age Categories (11 levels, 20-75 years):")
    for i, (code, desc) in enumerate(age_categories.items(), 1):
        print(f"   {i:2d}. {code}: {desc}")
    
    # Define sex categories
    sex_categories = {
        'male': 'Male',
        'female': 'Female'
    }
    
    print("\n⚧ Sex Categories (2 levels):")
    for i, (code, desc) in enumerate(sex_categories.items(), 1):
        print(f"   {i}. {code}: {desc}")
    
    print("\n🎯 Filtering Strategy:")
    print("   • Age range: 20-75 years (working age population)")
    print("   • Drop observations with missing age or sex")
    print("   • Create comparable codes across surveys")
    
    # =================================================================
    # AGE HARMONIZATION FUNCTIONS
    # =================================================================
    
    def categorize_age(age):
        """Categorize age into 5-year groups (20-75)."""
        if pd.isna(age):
            return None
            
        try:
            age_val = int(age)
            
            if 20 <= age_val <= 24:
                return '20-24'
            elif 25 <= age_val <= 29:
                return '25-29'
            elif 30 <= age_val <= 34:
                return '30-34'
            elif 35 <= age_val <= 39:
                return '35-39'
            elif 40 <= age_val <= 44:
                return '40-44'
            elif 45 <= age_val <= 49:
                return '45-49'
            elif 50 <= age_val <= 54:
                return '50-54'
            elif 55 <= age_val <= 59:
                return '55-59'
            elif 60 <= age_val <= 64:
                return '60-64'
            elif 65 <= age_val <= 69:
                return '65-69'
            elif 70 <= age_val <= 75:
                return '70-75'
            else:
                # Outside age range
                return None
                
        except (ValueError, TypeError):
            return None
    
    # =================================================================
    # SEX HARMONIZATION FUNCTIONS
    # =================================================================
    
    def map_sipp_sex(sex_code):
        """Map SIPP sex codes to harmonized categories."""
        if pd.isna(sex_code):
            return None
            
        try:
            # SIPP uses 1=Male, 2=Female for ESEX
            code = int(sex_code)
            if code == 1:
                return 'male'
            elif code == 2:
                return 'female'
            else:
                return None
        except (ValueError, TypeError):
            # Check if it's already string format
            if isinstance(sex_code, str):
                sex_lower = sex_code.lower().strip()
                if sex_lower in ['male', 'm']:
                    return 'male'
                elif sex_lower in ['female', 'f']:
                    return 'female'
            return None
    
    def map_cps_sex(sex_code):
        """Map CPS sex codes to harmonized categories."""
        if pd.isna(sex_code):
            return None
            
        try:
            # CPS uses 1=Male, 2=Female for SEX
            code = int(sex_code)
            if code == 1:
                return 'male'
            elif code == 2:
                return 'female'
            else:
                return None
        except (ValueError, TypeError):
            # Check if it's already string format
            if isinstance(sex_code, str):
                sex_lower = sex_code.lower().strip()
                if sex_lower in ['male', 'm']:
                    return 'male'
                elif sex_lower in ['female', 'f']:
                    return 'female'
            return None
    
    # =================================================================
    # LOAD AND PROCESS SIPP DATA
    # =================================================================
    
    print("\n🔍 PROCESSING SIPP DATA...")
    sipp_path = "data/processed/sipp/sipp_py_B.csv.gz"
    
    if not os.path.exists(sipp_path):
        print(f"❌ SIPP file not found: {sipp_path}")
        return
    
    try:
        sipp_df = pd.read_csv(sipp_path)
        print(f"✅ SIPP loaded: {len(sipp_df):,} rows")
        
        initial_count = len(sipp_df)
        
        # Check age columns
        if 'TAGE' in sipp_df.columns:
            print(f"   Using TAGE column for age")
            age_col = 'TAGE'
        elif 'AGE' in sipp_df.columns:
            print(f"   Using AGE column for age")
            age_col = 'AGE'
        else:
            print(f"❌ No age column found in SIPP")
            return
        
        # Check sex columns
        if 'ESEX' in sipp_df.columns:
            print(f"   Using ESEX column for sex")
            sex_col = 'ESEX'
        elif 'sex' in sipp_df.columns:
            print(f"   Using sex column for sex")
            sex_col = 'sex'
        else:
            print(f"❌ No sex column found in SIPP")
            return
        
        # Create harmonized variables
        print(f"   Creating age_harmonized (20-75 years)...")
        sipp_df['age_harmonized'] = sipp_df[age_col].apply(categorize_age)
        
        print(f"   Creating sex_harmonized...")
        sipp_df['sex_harmonized'] = sipp_df[sex_col].apply(map_sipp_sex)
        
        # Filter age range (20-75)
        before_age_filter = len(sipp_df)
        sipp_df = sipp_df[sipp_df['age_harmonized'].notna()]
        after_age_filter = len(sipp_df)
        age_filtered = before_age_filter - after_age_filter
        print(f"   Filtered ages outside 20-75: {age_filtered:,} observations removed")
        
        # Drop missing sex
        before_sex_filter = len(sipp_df)
        sipp_df = sipp_df[sipp_df['sex_harmonized'].notna()]
        after_sex_filter = len(sipp_df)
        sex_filtered = before_sex_filter - after_sex_filter
        print(f"   Dropped missing sex: {sex_filtered:,} observations removed")
        
        final_count = len(sipp_df)
        retention_rate = final_count / initial_count * 100
        print(f"   Final SIPP: {final_count:,} observations ({retention_rate:.1f}% retained)")
        
        # Show distributions
        print(f"\n📊 SIPP Age Distribution:")
        age_dist = sipp_df['age_harmonized'].value_counts().sort_index()
        for age_cat in age_categories.keys():
            count = age_dist.get(age_cat, 0)
            pct = count / len(sipp_df) * 100
            print(f"   {age_cat}: {count:7,} ({pct:5.1f}%)")
        
        print(f"\n📊 SIPP Sex Distribution:")
        sex_dist = sipp_df['sex_harmonized'].value_counts()
        for sex_cat in sex_categories.keys():
            count = sex_dist.get(sex_cat, 0)
            pct = count / len(sipp_df) * 100
            print(f"   {sex_cat}: {count:7,} ({pct:5.1f}%)")
        
    except Exception as e:
        print(f"❌ Error processing SIPP: {e}")
        return
    
    # =================================================================
    # LOAD AND PROCESS CPS DATA
    # =================================================================
    
    print("\n🔍 PROCESSING CPS DATA...")
    
    # Try different CPS files
    cps_files = [
        "data/processed/cps/cps_processed.csv",
        "data/processed/cps/cps_test_sample_good.csv",
        "data/processed/cps/cps_test_sample.csv"
    ]
    
    cps_df = None
    cps_path = None
    
    for path in cps_files:
        if os.path.exists(path):
            try:
                print(f"   Trying {path}...")
                cps_df = pl.read_csv(path, infer_schema_length=10000)
                cps_path = path
                print(f"✅ CPS loaded: {cps_df.height:,} rows")
                break
            except Exception as e:
                print(f"   ❌ Error loading {path}: {e}")
                continue
    
    if cps_df is None:
        print(f"❌ No CPS file could be loaded")
        return
    
    initial_cps_count = cps_df.height
    
    # Check columns
    if 'AGE' not in cps_df.columns:
        print(f"❌ AGE column not found in CPS")
        return
    
    if 'SEX' not in cps_df.columns:
        print(f"❌ SEX column not found in CPS")
        return
    
    print(f"   Using AGE and SEX columns")
    
    # Apply harmonization using polars
    def pl_categorize_age(age_series):
        """Polars-compatible age categorization."""
        return age_series.map_elements(categorize_age, return_dtype=pl.Utf8)
    
    def pl_map_cps_sex(sex_series):
        """Polars-compatible CPS sex mapping."""
        return sex_series.map_elements(map_cps_sex, return_dtype=pl.Utf8)
    
    # Create harmonized variables
    print(f"   Creating age_harmonized (20-75 years)...")
    cps_df = cps_df.with_columns([
        pl_categorize_age(pl.col('AGE')).alias('age_harmonized')
    ])
    
    print(f"   Creating sex_harmonized...")
    cps_df = cps_df.with_columns([
        pl_map_cps_sex(pl.col('SEX')).alias('sex_harmonized')
    ])
    
    # Filter age range and missing values
    before_filter = cps_df.height
    cps_df = cps_df.filter(
        (pl.col('age_harmonized').is_not_null()) &
        (pl.col('sex_harmonized').is_not_null())
    )
    after_filter = cps_df.height
    filtered_count = before_filter - after_filter
    
    retention_rate = after_filter / initial_cps_count * 100
    print(f"   Filtered out-of-range/missing: {filtered_count:,} observations removed")
    print(f"   Final CPS: {after_filter:,} observations ({retention_rate:.1f}% retained)")
    
    # Show distributions
    print(f"\n📊 CPS Age Distribution:")
    cps_age_dist = cps_df.select('age_harmonized').group_by('age_harmonized').len().sort('age_harmonized')
    
    # Convert to dict for easier access
    cps_age_dict = {}
    for row in cps_age_dist.iter_rows(named=True):
        cps_age_dict[row['age_harmonized']] = row['len']
    
    for age_cat in age_categories.keys():
        count = cps_age_dict.get(age_cat, 0)
        pct = count / cps_df.height * 100
        print(f"   {age_cat}: {count:7,} ({pct:5.1f}%)")
    
    print(f"\n📊 CPS Sex Distribution:")
    cps_sex_dist = cps_df.select('sex_harmonized').group_by('sex_harmonized').len()
    
    cps_sex_dict = {}
    for row in cps_sex_dist.iter_rows(named=True):
        cps_sex_dict[row['sex_harmonized']] = row['len']
    
    for sex_cat in sex_categories.keys():
        count = cps_sex_dict.get(sex_cat, 0)
        pct = count / cps_df.height * 100
        print(f"   {sex_cat}: {count:7,} ({pct:5.1f}%)")
    
    # =================================================================
    # CROSS-SURVEY COMPARISON
    # =================================================================
    
    print(f"\n📊 CROSS-SURVEY AGE COMPARISON")
    print("="*60)
    print(f"{'Age Group':<10} {'SIPP %':<10} {'CPS %':<10} {'Difference':<12} {'Ratio'}")
    print("-" * 60)
    
    total_age_diff = 0
    for age_cat in age_categories.keys():
        sipp_count = age_dist.get(age_cat, 0)
        sipp_pct = sipp_count / len(sipp_df) * 100
        
        cps_count = cps_age_dict.get(age_cat, 0)
        cps_pct = cps_count / cps_df.height * 100
        
        diff = sipp_pct - cps_pct
        ratio = sipp_pct / cps_pct if cps_pct > 0 else float('inf')
        
        total_age_diff += abs(diff)
        
        print(f"{age_cat:<10} {sipp_pct:6.1f}%    {cps_pct:6.1f}%    {diff:8.1f}     {ratio:6.2f}")
    
    print("-" * 60)
    print(f"{'TOTAL ABS DIFF:':<32} {total_age_diff:8.1f}%")
    
    print(f"\n📊 CROSS-SURVEY SEX COMPARISON")
    print("="*60)
    print(f"{'Sex':<10} {'SIPP %':<10} {'CPS %':<10} {'Difference':<12} {'Ratio'}")
    print("-" * 60)
    
    total_sex_diff = 0
    for sex_cat in sex_categories.keys():
        sipp_count = sex_dist.get(sex_cat, 0)
        sipp_pct = sipp_count / len(sipp_df) * 100
        
        cps_count = cps_sex_dict.get(sex_cat, 0)
        cps_pct = cps_count / cps_df.height * 100
        
        diff = sipp_pct - cps_pct
        ratio = sipp_pct / cps_pct if cps_pct > 0 else float('inf')
        
        total_sex_diff += abs(diff)
        
        print(f"{sex_cat:<10} {sipp_pct:6.1f}%    {cps_pct:6.1f}%    {diff:8.1f}     {ratio:6.2f}")
    
    print("-" * 60)
    print(f"{'TOTAL ABS DIFF:':<32} {total_sex_diff:8.1f}%")
    
    # Overall alignment quality
    overall_diff = (total_age_diff + total_sex_diff) / 2
    
    if overall_diff < 5:
        alignment = "Excellent"
    elif overall_diff < 10:
        alignment = "Good"
    elif overall_diff < 20:
        alignment = "Fair"
    else:
        alignment = "Poor"
    
    print(f"\n🏆 OVERALL ALIGNMENT QUALITY: {alignment} ({overall_diff:.1f}% avg difference)")
    
    # =================================================================
    # SAVE HARMONIZED DATA
    # =================================================================
    
    print(f"\n💾 SAVING HARMONIZED DATA...")
    
    # Save SIPP
    sipp_output = "data/processed/sipp/sipp_age_sex_harmonized.csv"
    sipp_df.to_csv(sipp_output, index=False)
    print(f"✅ SIPP saved: {sipp_output}")
    
    # Save CPS (sample if too large)
    if cps_df.height > 1000000:
        print(f"   CPS dataset large ({cps_df.height:,} rows), saving sample...")
        cps_sample = cps_df.sample(1000000)
        cps_output = "data/processed/cps/cps_age_sex_harmonized_sample.csv"
        cps_sample.write_csv(cps_output)
    else:
        cps_output = "data/processed/cps/cps_age_sex_harmonized.csv"
        cps_df.write_csv(cps_output)
    
    print(f"✅ CPS saved: {cps_output}")
    
    print(f"\n🎉 AGE AND SEX HARMONIZATION COMPLETE!")
    print("="*80)

if __name__ == "__main__":
    harmonize_age_sex()
