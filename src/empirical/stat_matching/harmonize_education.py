#!/usr/bin/env python3
"""
Comprehensive Data Harmonization Script

This script creates harmonized variables across SIPP and CPS datasets:
- Education: 8-level detailed education categories
- Age: Filtered 20-75 years with age groups  
- Sex: Standardized male/female coding

Usage:
    python src/empirical/stat_matching/harmonize_education.py
"""

import pandas as pd
import polars as pl
import numpy as np
import os

def harmonize_all_variables():
    """Create harmonized education, age, and sex variables for both SIPP and CPS datasets."""
    
    print("="*80)
    print("COMPREHENSIVE DATA HARMONIZATION")
    print("="*80)
    
    # =================================================================
    # EDUCATION HARMONIZATION FUNCTIONS
    # =================================================================
    
    def harmonize_all_variables():
    """Create harmonized education, age, and sex variables for both SIPP and CPS datasets."""
    
    print("="*80)
    print("COMPREHENSIVE DATA HARMONIZATION")
    print("="*80)
    
    # =================================================================
    # EDUCATION HARMONIZATION FUNCTIONS
    # =================================================================
    
    print("
📚 EDUCATION HARMONIZATION PLAN")
    print("="*50)
    
    # Define the harmonized education categories
    education_categories = {
        'less_than_hs': 'Less than High School (incl. no diploma)',
        'hs_graduate': 'High School Graduate',
        'some_college': 'Some College (any duration, no degree)',
        'associates': "Associate's Degree",
        'bachelors': "Bachelor's Degree", 
        'masters': "Master's Degree",
        'professional': 'Professional Degree',
        'doctorate': 'Doctorate Degree'
    }
    
    print("📊 Harmonized Education Categories (8 levels):")
    for i, (code, desc) in enumerate(education_categories.items(), 1):
        print(f"   {i:2d}. {code}: {desc}")
    
    # =================================================================
    # SIPP EDUCATION MAPPING
    # =================================================================
    
    def map_sipp_education(educ_code):
        """Map SIPP education codes to harmonized categories."""
        if pd.isna(educ_code):
            return None
            
        try:
            code = int(educ_code)
            
            # SIPP Education Codes (EEDUC)
            if code in [31, 32, 33, 34, 35, 36, 37, 38]:  # Less than HS
                return 'less_than_hs'
            elif code == 39:  # High school graduate/GED
                return 'hs_graduate'  
            elif code in [40, 41, 42]:  # Some college, no degree
                return 'some_college'
            elif code == 43:  # Associate's degree
                return 'associates'
            elif code == 44:  # Bachelor's degree
                return 'bachelors'
            elif code == 45:  # Master's degree
                return 'masters'
            elif code == 46:  # Professional/Doctorate
                # SIPP combines professional and doctorate into code 46
                return 'professional'  # Default to professional for code 46
            else:
                return None
                
        except (ValueError, TypeError):
            return None
    
    # =================================================================
    # CPS EDUCATION MAPPING
    # =================================================================
    
    def map_cps_education(educ_code):
        """Map CPS education codes to harmonized categories."""
        if pd.isna(educ_code):
            return None
            
        try:
            code = int(educ_code)
            
            # CPS Education Codes (detailed mapping)
            # Less than high school (codes 31-38 in SIPP equivalent)
            if code in [31, 32, 33, 34, 35, 36, 37, 38]:
                return 'less_than_hs'
            # High school graduate
            elif code == 39:
                return 'hs_graduate'
            # Some college categories - merge short and long duration
            elif code in [40, 41, 42]:
                return 'some_college'
            # Associate's degree
            elif code == 43:
                return 'associates'
            # Bachelor's degree
            elif code == 44:
                return 'bachelors'
            # Master's degree
            elif code == 45:
                return 'masters'
            elif code == 124:  # Professional degree
                return 'professional'
            elif code == 125:  # Doctorate
                return 'doctorate'
            else:
                return None
                
        except (ValueError, TypeError):
            return None
    print("="*50)
    
    # Define the harmonized education categories
    education_categories = {
        'less_than_hs': 'Less than High School (incl. no diploma)',
        'hs_graduate': 'High School Graduate',
        'some_college': 'Some College (any duration, no degree)',
        'associates': "Associate's Degree",
        'bachelors': "Bachelor's Degree", 
        'masters': "Master's Degree",
        'professional': 'Professional Degree',
        'doctorate': 'Doctorate Degree'
    }
    
    print("📊 Harmonized Education Categories (8 levels):")
    for i, (code, desc) in enumerate(education_categories.items(), 1):
        print(f"   {i:2d}. {code}: {desc}")
    
    # =================================================================
    # SIPP EDUCATION MAPPING
    # =================================================================
    
    def map_sipp_education(educ_code):
        """Map SIPP education codes to harmonized categories."""
        if pd.isna(educ_code):
            return None
            
        try:
            code = int(educ_code)
            
            # SIPP Response Codes
            if 31 <= code <= 38:  # Less than HS (31-38: grades K-12 no diploma, including 38)
                return 'less_than_hs'  # Merged: less_than_hs + hs_no_diploma
            elif code == 39:  # High School Graduate
                return 'hs_graduate'
            elif code in [40, 41]:  # Some college (any duration, no degree)
                return 'some_college'  # Merged: some_college_short + some_college_long
            elif code == 42:  # Associate's degree
                return 'associates'
            elif code == 43:  # Bachelor's degree
                return 'bachelors'
            elif code == 44:  # Master's degree
                return 'masters'
            elif code == 45:  # Professional degree
                return 'professional'
            elif code == 46:  # Doctorate
                return 'doctorate'
            else:
                return None
                
        except (ValueError, TypeError):
            return None
    
    # =================================================================
    # CPS EDUCATION MAPPING
    # =================================================================
    
    def map_cps_education(educ_code):
        """Map CPS education codes to harmonized categories."""
        if pd.isna(educ_code):
            return None
            
        try:
            code = int(educ_code)
            
            # CPS Response Codes
            if code in [0, 1, 2] or code == 999:  # NIU/Missing/None
                return None
            elif 10 <= code <= 72:  # Grades 1-12 (including no diploma)
                return 'less_than_hs'  # Merged: less_than_hs + hs_no_diploma
            elif code == 73:  # High school diploma
                return 'hs_graduate'
            elif code in [80, 81, 100, 120, 121, 122]:  # Some college, no degree (any duration)
                return 'some_college'  # Merged: some_college_short + some_college_long
            elif code in [90, 91, 92]:  # Associate's degree (2 years or occupational/academic)
                return 'associates'
            elif code in [110, 111]:  # 4 years college / Bachelor's
                return 'bachelors'
            elif code == 123:  # Master's degree
                return 'masters'
            elif code == 124:  # Professional degree
                return 'professional'
            elif code == 125:  # Doctorate
                return 'doctorate'
            else:
                return None
                
        except (ValueError, TypeError):
            return None
    
    # =================================================================
    # AGE HARMONIZATION FUNCTIONS
    # =================================================================
    
    def harmonize_age_sipp(df, age_col='TAGE'):
        """Harmonize SIPP age: filter 20-75, create age groups, drop missing."""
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
        
        # Create age groups
        def create_age_groups(age):
            if pd.isna(age):
                return None
            age_val = int(age)
            if 20 <= age_val <= 29:
                return '20-29'
            elif 30 <= age_val <= 39:
                return '30-39'
            elif 40 <= age_val <= 49:
                return '40-49'
            elif 50 <= age_val <= 59:
                return '50-59'
            elif 60 <= age_val <= 69:
                return '60-69'
            elif 70 <= age_val <= 75:
                return '70-75'
            else:
                return None
        
        df['age_harmonized'] = df[age_col]
        df['age_group'] = df[age_col].apply(create_age_groups)
        
        print(f"      • Dropped {dropped_missing:,} missing age observations")
        print(f"      • Dropped {dropped_age_range:,} outside age range 20-75")
        print(f"      • Final count: {after_filter:,} ({after_filter/initial_count*100:.1f}% retained)")
        
        return df
    
    def harmonize_age_cps(df, age_col='AGE'):
        """Harmonize CPS age: filter 20-75, create age groups, drop missing."""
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
        
        # Create age groups
        df = df.with_columns([
            pl.col(age_col).alias('age_harmonized'),
            pl.when((pl.col(age_col) >= 20) & (pl.col(age_col) <= 29)).then(pl.lit('20-29'))
            .when((pl.col(age_col) >= 30) & (pl.col(age_col) <= 39)).then(pl.lit('30-39'))
            .when((pl.col(age_col) >= 40) & (pl.col(age_col) <= 49)).then(pl.lit('40-49'))
            .when((pl.col(age_col) >= 50) & (pl.col(age_col) <= 59)).then(pl.lit('50-59'))
            .when((pl.col(age_col) >= 60) & (pl.col(age_col) <= 69)).then(pl.lit('60-69'))
            .when((pl.col(age_col) >= 70) & (pl.col(age_col) <= 75)).then(pl.lit('70-75'))
            .otherwise(None).alias('age_group')
        ])
        
        print(f"      • Dropped {dropped_total:,} observations (missing + outside 20-75)")
        print(f"      • Final count: {final_count:,} ({final_count/initial_count*100:.1f}% retained)")
        
        return df
    
    # =================================================================
    # SEX HARMONIZATION FUNCTIONS
    # =================================================================
    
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
        
        # Check education columns
        if 'EEDUC' in sipp_df.columns:
            print(f"   Using EEDUC column for harmonization (SIPP-style codes)")
            educ_col = 'EEDUC'
        elif 'EDUC' in sipp_df.columns:
            print(f"   Using EDUC column for harmonization (CPS-style codes)")
            educ_col = 'EDUC'
        else:
            print(f"❌ No education column found in SIPP")
            return
        
        # Apply harmonization
        print(f"   Creating harmonized education variable...")
        if educ_col == 'EEDUC':
            # Use SIPP mapping for EEDUC
            sipp_df['education_harmonized'] = sipp_df[educ_col].apply(map_sipp_education)
        else:
            # Use CPS mapping for EDUC
            sipp_df['education_harmonized'] = sipp_df[educ_col].apply(map_cps_education)
        
        # Show results
        print(f"\n📊 SIPP Education Distribution:")
        sipp_edu_dist = sipp_df['education_harmonized'].value_counts()
        total_valid = sipp_edu_dist.sum()
        
        for category in education_categories.keys():
            count = sipp_edu_dist.get(category, 0)
            pct = count / total_valid * 100 if total_valid > 0 else 0
            print(f"   {category:20s}: {count:8,} ({pct:5.1f}%)")
        
        missing = sipp_df['education_harmonized'].isna().sum()
        print(f"   {'Missing':20s}: {missing:8,} ({missing/len(sipp_df)*100:5.1f}%)")
        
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
    
    # Check education column
    if 'EDUC' not in cps_df.columns:
        print(f"❌ EDUC column not found in CPS")
        return
    
    print(f"   Using EDUC column for harmonization")
    
    # Apply harmonization using polars
    def pl_map_cps_education(educ_series):
        """Polars-compatible CPS education mapping."""
        return educ_series.map_elements(map_cps_education, return_dtype=pl.Utf8)
    
    cps_df = cps_df.with_columns([
        pl_map_cps_education(pl.col('EDUC')).alias('education_harmonized')
    ])
    
    # Show results
    print(f"\n📊 CPS Education Distribution:")
    cps_edu_dist = cps_df.select('education_harmonized').filter(
        pl.col('education_harmonized').is_not_null()
    ).group_by('education_harmonized').count().sort('education_harmonized')
    
    total_valid = cps_edu_dist.select(pl.col('count').sum()).item()
    
    # Convert to dict for easier access
    cps_dist_dict = {}
    for row in cps_edu_dist.iter_rows(named=True):
        cps_dist_dict[row['education_harmonized']] = row['count']
    
    for category in education_categories.keys():
        count = cps_dist_dict.get(category, 0)
        pct = count / total_valid * 100 if total_valid > 0 else 0
        print(f"   {category:20s}: {count:8,} ({pct:5.1f}%)")
    
    missing = cps_df.select(pl.col('education_harmonized').is_null().sum()).item()
    print(f"   {'Missing':20s}: {missing:8,} ({missing/cps_df.height*100:5.1f}%)")
    
    # =================================================================
    # CROSS-SURVEY COMPARISON
    # =================================================================
    
    print(f"\n📊 CROSS-SURVEY COMPARISON")
    print("="*70)
    print(f"{'Category':<20} {'SIPP %':<10} {'CPS %':<10} {'Difference':<12} {'Ratio'}")
    print("-" * 70)
    
    total_abs_diff = 0
    
    # Calculate totals correctly
    sipp_total_valid = sipp_edu_dist.sum()
    cps_total_valid = total_valid
    
    for category in education_categories.keys():
        sipp_count = sipp_edu_dist.get(category, 0)
        sipp_pct = sipp_count / sipp_total_valid * 100 if sipp_total_valid > 0 else 0
        
        cps_count = cps_dist_dict.get(category, 0)
        cps_pct = cps_count / cps_total_valid * 100 if cps_total_valid > 0 else 0
        
        diff = sipp_pct - cps_pct
        ratio = sipp_pct / cps_pct if cps_pct > 0 else float('inf')
        
        total_abs_diff += abs(diff)
        
        print(f"{category:<20} {sipp_pct:6.1f}%    {cps_pct:6.1f}%    {diff:8.1f}     {ratio:6.2f}")
    
    print("-" * 70)
    print(f"{'TOTAL ABS DIFF:':<42} {total_abs_diff:8.1f}%")
    
    # Alignment quality
    if total_abs_diff < 5:
        alignment = "Excellent"
    elif total_abs_diff < 10:
        alignment = "Good"
    elif total_abs_diff < 20:
        alignment = "Fair"
    else:
        alignment = "Poor"
    
    print(f"{'ALIGNMENT QUALITY:':<42} {alignment}")
    
    # =================================================================
    # SAVE HARMONIZED DATA
    # =================================================================
    
    print(f"\n💾 SAVING HARMONIZED DATA...")
    
    # Save SIPP
    sipp_output = "data/processed/sipp/sipp_education_harmonized.csv"
    sipp_df.to_csv(sipp_output, index=False)
    print(f"✅ SIPP saved: {sipp_output}")
    
    # Save CPS (sample if too large)
    if cps_df.height > 1000000:
        print(f"   CPS dataset large ({cps_df.height:,} rows), saving sample...")
        cps_sample = cps_df.sample(1000000)
        cps_output = "data/processed/cps/cps_education_harmonized_sample.csv"
        cps_sample.write_csv(cps_output)
    else:
        cps_output = "data/processed/cps/cps_education_harmonized.csv"
        cps_df.write_csv(cps_output)
    
    print(f"✅ CPS saved: {cps_output}")
    
    print(f"\n🎉 EDUCATION HARMONIZATION COMPLETE!")
    print("="*80)

def harmonize_all_variables():
    """
    Complete harmonization pipeline for education, age, and sex variables.
    Loads SIPP and CPS data, harmonizes variables, and shows alignment.
    """
    print("🔄 Starting comprehensive variable harmonization...")
    print("=" * 70)
    
    # Load datasets
    print("\n📊 Loading datasets...")
    sipp_df = load_sipp_data()
    cps_df = load_cps_data()
    
    if sipp_df is None or cps_df is None:
        print("❌ Failed to load datasets")
        return
    
    print(f"   • SIPP initial: {len(sipp_df):,} observations")
    print(f"   • CPS initial: {cps_df.height:,} observations")
    
    # Education harmonization
    print("\n🎓 Education Harmonization")
    print("-" * 30)
    sipp_df = harmonize_education_sipp(sipp_df)
    cps_df = harmonize_education_cps(cps_df)
    
    # Age harmonization  
    print("\n🎂 Age Harmonization")
    print("-" * 30)
    sipp_df = harmonize_age_sipp(sipp_df)
    cps_df = harmonize_age_cps(cps_df)
    
    # Sex harmonization
    print("\n⚧ Sex Harmonization") 
    print("-" * 30)
    sipp_df = harmonize_sex_sipp(sipp_df)
    cps_df = harmonize_sex_cps(cps_df)
    
    print(f"\n📈 Final sample sizes:")
    print(f"   • SIPP final: {len(sipp_df):,} observations")
    print(f"   • CPS final: {cps_df.height:,} observations")
    
    # Show variable distributions
    print("\n" + "=" * 70)
    print("📊 FINAL HARMONIZED VARIABLE DISTRIBUTIONS")
    print("=" * 70)
    
    # Education alignment
    print("\n🎓 Education Distribution Comparison:")
    compare_education_distributions(sipp_df, cps_df)
    
    # Age alignment
    print("\n🎂 Age Group Distribution Comparison:")
    compare_age_distributions(sipp_df, cps_df)
    
    # Sex alignment  
    print("\n⚧ Sex Distribution Comparison:")
    compare_sex_distributions(sipp_df, cps_df)
    
    print("\n✅ Comprehensive harmonization complete!")
    return sipp_df, cps_df

def compare_age_distributions(sipp_df, cps_df):
    """Compare age group distributions between SIPP and CPS."""
    # SIPP age distribution
    sipp_age = sipp_df['age_group'].value_counts().sort_index()
    sipp_age_pct = (sipp_age / sipp_age.sum() * 100).round(1)
    
    # CPS age distribution
    cps_age = cps_df.group_by('age_group').agg(pl.len().alias('count')).sort('age_group')
    cps_age_total = cps_age['count'].sum()
    cps_age_dict = {row[0]: (row[1], row[1]/cps_age_total*100) for row in cps_age.iter_rows()}
    
    # Combine and compare
    print("   Age Group       SIPP          CPS          Difference")
    print("   " + "-" * 50)
    
    all_ages = set(sipp_age.index) | set(cps_age_dict.keys())
    total_diff = 0
    
    for age_group in sorted(all_ages):
        sipp_count = sipp_age.get(age_group, 0)
        sipp_pct = sipp_age_pct.get(age_group, 0.0)
        
        if age_group in cps_age_dict:
            cps_count, cps_pct = cps_age_dict[age_group]
            cps_pct = round(cps_pct, 1)
        else:
            cps_count, cps_pct = 0, 0.0
        
        diff = abs(sipp_pct - cps_pct)
        total_diff += diff
        
        print(f"   {age_group:10s} {sipp_count:6,} ({sipp_pct:4.1f}%) {cps_count:6,} ({cps_pct:4.1f}%) {diff:6.1f}pp")
    
    print("   " + "-" * 50)
    print(f"   Total absolute difference: {total_diff:.1f} percentage points")

def compare_sex_distributions(sipp_df, cps_df):
    """Compare sex distributions between SIPP and CPS."""
    # SIPP sex distribution
    sipp_sex = sipp_df['sex_harmonized'].value_counts().sort_index()
    sipp_sex_pct = (sipp_sex / sipp_sex.sum() * 100).round(1)
    
    # CPS sex distribution
    cps_sex = cps_df.group_by('sex_harmonized').agg(pl.len().alias('count')).sort('sex_harmonized')
    cps_sex_total = cps_sex['count'].sum()
    cps_sex_dict = {row[0]: (row[1], row[1]/cps_sex_total*100) for row in cps_sex.iter_rows()}
    
    # Combine and compare
    print("   Sex             SIPP          CPS          Difference")
    print("   " + "-" * 50)
    
    all_sexes = set(sipp_sex.index) | set(cps_sex_dict.keys())
    total_diff = 0
    
    for sex in sorted(all_sexes):
        sipp_count = sipp_sex.get(sex, 0)
        sipp_pct = sipp_sex_pct.get(sex, 0.0)
        
        if sex in cps_sex_dict:
            cps_count, cps_pct = cps_sex_dict[sex]
            cps_pct = round(cps_pct, 1)
        else:
            cps_count, cps_pct = 0, 0.0
        
        diff = abs(sipp_pct - cps_pct)
        total_diff += diff
        
        print(f"   {sex:10s} {sipp_count:6,} ({sipp_pct:4.1f}%) {cps_count:6,} ({cps_pct:4.1f}%) {diff:6.1f}pp")
    
    print("   " + "-" * 50)
    print(f"   Total absolute difference: {total_diff:.1f} percentage points")


if __name__ == "__main__":
    harmonize_all_variables()
