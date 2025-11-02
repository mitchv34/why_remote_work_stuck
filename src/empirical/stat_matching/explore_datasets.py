#!/usr/bin/env python3
"""
Dataset Column Explorer

This script loads the SIPP and CPS datasets and displays all available columns,
their data types, and sample values to help understand the data structure.

Usage:
    python src/empirical/stat_matching/explore_datasets.py
"""

import pandas as pd
import polars as pl
import numpy as np
import os
from pathlib import Path

def explore_dataset_structure():
    """Explore and display the structure of SIPP and CPS datasets."""
    
    print("="*80)
    print("DATASET COLUMN EXPLORER")
    print("="*80)
    
    # =================================================================
    # LOAD SIPP DATA
    # =================================================================
    print("\n🔍 LOADING SIPP DATA...")
    sipp_path = "data/processed/sipp/sipp_py_B.csv.gz"
    
    if not os.path.exists(sipp_path):
        print(f"❌ SIPP file not found: {sipp_path}")
        return
    
    try:
        sipp_df = pd.read_csv(sipp_path)
        print(f"✅ SIPP loaded successfully: {len(sipp_df):,} rows")
    except Exception as e:
        print(f"❌ Error loading SIPP: {e}")
        return
    
    # =================================================================
    # LOAD CPS DATA
    # =================================================================
    print("\n🔍 LOADING CPS DATA...")
    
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
                if path.endswith('.csv'):
                    cps_df = pl.read_csv(path, infer_schema_length=10000)
                    cps_path = path
                    print(f"✅ CPS loaded successfully: {cps_df.height:,} rows")
                    break
            except Exception as e:
                print(f"   ❌ Error loading {path}: {e}")
                continue
    
    if cps_df is None:
        print(f"❌ No CPS file could be loaded")
        return
    
    # =================================================================
    # DISPLAY SIPP STRUCTURE
    # =================================================================
    print("\n" + "="*80)
    print("📊 SIPP DATASET STRUCTURE")
    print("="*80)
    
    print(f"\n📏 SIPP Overview:")
    print(f"   • File: {sipp_path}")
    print(f"   • Rows: {len(sipp_df):,}")
    print(f"   • Columns: {len(sipp_df.columns)}")
    
    print(f"\n📋 SIPP Column Information:")
    print(f"{'Column Name':<25} {'Data Type':<15} {'Non-Null':<12} {'Sample Values'}")
    print("-" * 80)
    
    for col in sorted(sipp_df.columns):
        dtype = str(sipp_df[col].dtype)
        non_null = f"{sipp_df[col].notna().sum():,}"
        
        # Get sample values
        sample_vals = sipp_df[col].dropna().head(5).tolist()
        sample_str = str(sample_vals)[:40] + "..." if len(str(sample_vals)) > 40 else str(sample_vals)
        
        print(f"{col:<25} {dtype:<15} {non_null:<12} {sample_str}")
    
    # =================================================================
    # DISPLAY CPS STRUCTURE
    # =================================================================
    print("\n" + "="*80)
    print("📊 CPS DATASET STRUCTURE")
    print("="*80)
    
    print(f"\n📏 CPS Overview:")
    print(f"   • File: {cps_path}")
    print(f"   • Rows: {cps_df.height:,}")
    print(f"   • Columns: {len(cps_df.columns)}")
    
    print(f"\n📋 CPS Column Information:")
    print(f"{'Column Name':<25} {'Data Type':<15} {'Non-Null':<12} {'Sample Values'}")
    print("-" * 80)
    
    for col in sorted(cps_df.columns):
        col_info = cps_df.select(pl.col(col)).dtypes[0]
        dtype = str(col_info)
        non_null = cps_df.select(pl.col(col).is_not_null().sum()).item()
        
        # Get sample values
        sample_data = cps_df.select(col).filter(pl.col(col).is_not_null()).head(5)
        sample_vals = [row[col] for row in sample_data.iter_rows(named=True)]
        sample_str = str(sample_vals)[:40] + "..." if len(str(sample_vals)) > 40 else str(sample_vals)
        
        print(f"{col:<25} {dtype:<15} {non_null:<12,} {sample_str}")
    
    # =================================================================
    # COMPARE COMMON COLUMNS
    # =================================================================
    print("\n" + "="*80)
    print("🔗 COMMON COLUMNS ANALYSIS")
    print("="*80)
    
    sipp_cols = set(sipp_df.columns)
    cps_cols = set(cps_df.columns)
    
    common_cols = sipp_cols.intersection(cps_cols)
    sipp_only = sipp_cols - cps_cols
    cps_only = cps_cols - sipp_cols
    
    print(f"\n📊 Column Overlap Summary:")
    print(f"   • SIPP total columns: {len(sipp_cols)}")
    print(f"   • CPS total columns: {len(cps_cols)}")
    print(f"   • Common columns: {len(common_cols)}")
    print(f"   • SIPP-only columns: {len(sipp_only)}")
    print(f"   • CPS-only columns: {len(cps_only)}")
    
    if common_cols:
        print(f"\n🤝 Common Columns ({len(common_cols)}):")
        for col in sorted(common_cols):
            print(f"   • {col}")
    
    if sipp_only:
        print(f"\n📘 SIPP-Only Columns ({len(sipp_only)}):")
        for col in sorted(list(sipp_only)[:20]):  # Show first 20
            print(f"   • {col}")
        if len(sipp_only) > 20:
            print(f"   ... and {len(sipp_only) - 20} more")
    
    if cps_only:
        print(f"\n📗 CPS-Only Columns ({len(cps_only)}):")
        for col in sorted(list(cps_only)[:20]):  # Show first 20
            print(f"   • {col}")
        if len(cps_only) > 20:
            print(f"   ... and {len(cps_only) - 20} more")
    
    # =================================================================
    # KEY VARIABLE ANALYSIS
    # =================================================================
    print("\n" + "="*80)
    print("🔑 KEY VARIABLES FOR HARMONIZATION")
    print("="*80)
    
    key_vars = {
        'Age': ['AGE', 'TAGE', 'age4', 'age'],
        'Sex/Gender': ['SEX', 'ESEX', 'sex', 'FEMALE'],
        'Education': ['EDU', 'EDUC', 'edu3', 'EDUCA', 'EDUCATION'],
        'Occupation': ['OCC', 'occ', 'OCCSOC', 'OCCSOC_broad', 'occ_major', 'occ2_harmonized'],
        'Industry': ['IND', 'ind', 'INDNAICS', 'ind_major', 'INDUSTRY'],
        'Year': ['YEAR', 'year', 'YYYY'],
        'Weights': ['WEIGHT', 'WTFINL', 'WPFINWGT'],
        'Remote Work': ['REMOTE', 'TELEWORK', 'WFH', 'p_remote_day_year', 'ALPHA']
    }
    
    print(f"\n🔍 Available Key Variables:")
    
    for category, var_list in key_vars.items():
        print(f"\n{category}:")
        sipp_found = [v for v in var_list if v in sipp_cols]
        cps_found = [v for v in var_list if v in cps_cols]
        
        print(f"   SIPP: {sipp_found if sipp_found else 'None found'}")
        print(f"   CPS:  {cps_found if cps_found else 'None found'}")
    
    print("\n" + "="*80)
    print("✅ DATASET EXPLORATION COMPLETE")
    print("="*80)

if __name__ == "__main__":
    explore_dataset_structure()



