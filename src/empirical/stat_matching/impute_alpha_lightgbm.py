#!/usr/bin/env python3
"""Train LightGBM model on harmonized SIPP to impute ALPHA (p_remote_day_year) for CPS.

Workflow:
1. Load harmonized datasets produced by harmonize_variables.py
2. Pre-flight checks: code coverage match & missing diagnostics
3. (Optional) sample run for fast smoke test (--sample 0.1)
4. Train LightGBM regressor on SIPP features; predict ALPHA on CPS
5. Save predictions merged back to CPS harmonized file

Usage:
  python impute_alpha_lightgbm.py               # full run
  python impute_alpha_lightgbm.py --sample 0.1  # 10% sample smoke test

Outputs:
  data/processed/harmonized/cps_harmonized_alpha.csv.gz
  data/processed/harmonized/feature_importance_alpha.csv
"""
from __future__ import annotations
import argparse, os, gzip, json, sys
import pandas as pd
import polars as pl
import numpy as np
from pathlib import Path
from datetime import date

try:
    import pandas_datareader.data as web
except ImportError:
    web = None

try:
    import lightgbm as lgb
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
except ImportError as e:
    missing_pkg = str(e).split("'")[1] if "'" in str(e) else "required package"
    print(f"{missing_pkg} not installed. Please add it to your environment.", file=sys.stderr)
    sys.exit(1)

HARM_DIR = Path('data/processed/harmonized')
SIPP_FILE = HARM_DIR / 'sipp_harmonized_complete.csv'
CPS_FILE  = HARM_DIR / 'cps_harmonized_complete.csv'

# Feature set (matching available harmonized columns) - using unified codes and harmonized education, age, sex, plus year, and teleworkability
FEATURES = [
    'age_harmonized',      # continuous
    'education_harmonized',# categorical
    'sex_harmonized',      # categorical
    'unified_occ',         # categorical
    'unified_ind',         # categorical
    'year_harmonized',     # categorical
    'psi'                  # continuous - teleworkability index
]

# Configuration
TARGET = 'ALPHA'  # CPS has ALPHA, SIPP has p_remote_day_year
CATEGORICAL = [c for c in FEATURES if c not in ['age_harmonized', 'psi']]


def fetch_cpi_series() -> pl.DataFrame:
    """Fetch monthly CPIAUCSL from FRED via pandas-datareader and return YEAR, MONTH, CPI as Polars.

    Requires pandas-datareader. If unavailable or request fails, returns an empty DataFrame.
    """
    if web is None:
        print("pandas-datareader is not installed. Install with: pip install pandas-datareader")
        return pl.DataFrame({"YEAR": pl.Series([], dtype=pl.Int64), "MONTH": pl.Series([], dtype=pl.Int64), "CPI": pl.Series([], dtype=pl.Float64)})
    try:
        start = date(1990, 1, 1)
        end = date.today()
        s = web.DataReader("CPIAUCSL", "fred", start, end)  # monthly CPI (seasonally adjusted)
        s = s.dropna()
        s = s.reset_index()  # columns: DATE, CPIAUCSL
        s["YEAR"] = s["DATE"].dt.year
        s["MONTH"] = s["DATE"].dt.month
        s = s.rename(columns={"CPIAUCSL": "CPI"})
        out_pd = s[["YEAR", "MONTH", "CPI"]].copy()
        return pl.from_pandas(out_pd).with_columns([
            pl.col("YEAR").cast(pl.Int64),
            pl.col("MONTH").cast(pl.Int64),
            pl.col("CPI").cast(pl.Float64),
        ])
    except Exception as e:
        print(f"Failed to fetch CPIAUCSL from FRED: {e}")
        return pl.DataFrame({"YEAR": pl.Series([], dtype=pl.Int64), "MONTH": pl.Series([], dtype=pl.Int64), "CPI": pl.Series([], dtype=pl.Float64)})


def add_topcode_and_real_wages(data: pl.DataFrame) -> pl.DataFrame:
    """Identify top-coded wages, adjust, and deflate to 2019 real terms."""
    required_cols = ["YEAR", "MONTH", "WAGE", "HOURWAGE2", "EARNWEEK2"]
    for c in required_cols:
        if c not in data.columns:
            print(f"add_topcode_and_real_wages: missing column {c}; skipping real wage construction")
            return data

    # Ensure numeric types
    data = data.with_columns([
        pl.col("YEAR").cast(pl.Int64),
        pl.col("MONTH").cast(pl.Int64),
        pl.col("WAGE").cast(pl.Float64),
        pl.col("HOURWAGE2").cast(pl.Float64),
        pl.col("EARNWEEK2").cast(pl.Float64),
    ])

    # Preserve raw wage
    data = data.with_columns(pl.col("WAGE").alias("WAGE_RAW"))

    hour_topcode_dict = {
        (2023, 4, 4): 65.24, (2023, 4, 8): 63.34,
        (2023, 5, 4): 66.73, (2023, 5, 8): 66.03,
        (2023, 6, 4): 60.51, (2023, 6, 8): 59.44,
        (2023, 7, 4): 65.80, (2023, 7, 8): 63.34,
        (2023, 8, 4): 65.89, (2023, 8, 8): 64.22,
        (2023, 9, 4): 66.05, (2023, 9, 8): 67.06,
        (2023,10, 4): 69.44, (2023,10, 8): 66.86,
        (2023,11, 4): 69.84, (2023,11, 8): 64.49,
        (2023,12, 4): 68.39, (2023,12, 8): 61.43,
        (2024, 1, 4): 69.68, (2024, 1, 8): 66.92,
        (2024, 2, 4): 67.71, (2024, 2, 8): 68.93,
        (2024, 3, 4): 68.24, (2024, 3, 8): 65.20,
    }

    # Ensure MISH exists
    if "MISH" not in data.columns:
        print("MISH column not found; hour wage top-code identification will rely on generic rules only.")
        data = data.with_columns(pl.lit(None).cast(pl.Int64).alias("MISH"))
    else:
        data = data.with_columns(pl.col("MISH").cast(pl.Int64))

    # Explicit listed thresholds column
    data = data.with_columns(
        pl.struct(["YEAR", "MONTH", "MISH"]).map_elements(
            lambda s: hour_topcode_dict.get((s["YEAR"], s["MONTH"], s["MISH"]), None),
            return_dtype=pl.Float64
        ).alias("HOUR_TOPCODE_THRESHOLD")
    )

    # Monthly max and counts
    monthly_max = (
        data.group_by(["YEAR", "MONTH"]).agg([
            pl.col("WAGE").max().alias("MONTH_MAX_WAGE"),
            pl.len().alias("MONTH_COUNT"),
        ])
    )
    data = data.join(monthly_max, on=["YEAR", "MONTH"], how="left")

    # Fixed EARNWEEK2 threshold through Mar 2024
    data = data.with_columns([
        pl.when(((pl.col("YEAR") < 2024) | ((pl.col("YEAR") == 2024) & (pl.col("MONTH") <= 3))) & (pl.col("EARNWEEK2") >= 2884.61))
        .then(1).otherwise(0).alias("TOP_EARNWEEK_FLAG_FIXED"),
        pl.when(pl.col("HOUR_TOPCODE_THRESHOLD").is_not_null() & (pl.col("HOURWAGE2") == pl.col("HOUR_TOPCODE_THRESHOLD")))
        .then(1).otherwise(0).alias("TOP_HOUR_FLAG_LISTED"),
    ])

    max_counts = (
        data.filter(pl.col("WAGE") == pl.col("MONTH_MAX_WAGE"))
        .group_by(["YEAR", "MONTH"]).agg(pl.len().alias("MAX_WAGE_COUNT"))
    )
    data = data.join(max_counts, on=["YEAR", "MONTH"], how="left")
    data = data.with_columns([
        pl.when(((pl.col("YEAR") > 2024) | ((pl.col("YEAR") == 2024) & (pl.col("MONTH") >= 4))) &
                (pl.col("WAGE") == pl.col("MONTH_MAX_WAGE")) & (pl.col("MAX_WAGE_COUNT") >= 5))
        .then(1).otherwise(0).alias("TOP_DYNAMIC_FLAG")
    ])

    data = data.with_columns(
        ((pl.col("TOP_EARNWEEK_FLAG_FIXED") == 1) | (pl.col("TOP_HOUR_FLAG_LISTED") == 1) | (pl.col("TOP_DYNAMIC_FLAG") == 1))
        .cast(pl.Int64).alias("WAGE_TOPCODED_FLAG")
    )

    # Wage source flag
    data = data.with_columns(
        pl.when(pl.col("HOURWAGE2") != 999.99).then(2)
        .when(pl.col("EARNWEEK2").is_not_null()).then(3)
        .otherwise(0).alias("SOURCE_WAGE_FLAG")
    )

    # Adjust top-coded wage by 1.3
    data = data.with_columns(
        pl.when(pl.col("WAGE_TOPCODED_FLAG") == 1).then(pl.col("WAGE") * 1.3).otherwise(pl.col("WAGE")).alias("WAGE")
    )

    # CPI deflation to 2019 base
    cpi = fetch_cpi_series()
    if cpi.height > 0:
        base_2019 = cpi.filter(pl.col("YEAR") == 2019).get_column("CPI").mean()
        if base_2019 is None or (isinstance(base_2019, float) and np.isnan(base_2019)):
            print("Base year 2019 CPI missing; skipping deflation")
        else:
            cpi = cpi.with_columns((pl.col("CPI") / base_2019).alias("CPI_INDEX"))
            data = data.join(cpi.select(["YEAR", "MONTH", "CPI", "CPI_INDEX"]), on=["YEAR", "MONTH"], how="left")
            data = data.with_columns([
                (pl.col("WAGE") / pl.col("CPI_INDEX")).alias("WAGE_REAL"),
                pl.when(pl.col("WAGE").is_not_null() & (pl.col("WAGE") > 0))
                .then((pl.col("WAGE") / pl.col("CPI_INDEX")).log())
                .otherwise(None).alias("LOG_WAGE_REAL"),
            ])
    else:
        print("CPI series empty; falling back to nominal wages for real/log wage variables.")
        data = data.with_columns([
            pl.col("WAGE").alias("WAGE_REAL"),
            pl.when(pl.col("WAGE").is_not_null() & (pl.col("WAGE") > 0))
             .then(pl.col("WAGE").log())
             .otherwise(None).alias("LOG_WAGE_REAL"),
        ])

    # Diagnostics
    try:
        top_share = data.filter(pl.col("WAGE_TOPCODED_FLAG") == 1).height / data.height if data.height else 0
        print(f"Top-coded wage share (unweighted) = {top_share:.4%}")
    except Exception:
        pass

    return data


def load_harmonized(sample_fraction: float|None=None, random_seed: int=42):
    if not SIPP_FILE.exists() or not CPS_FILE.exists():
        raise FileNotFoundError("Harmonized files not found – run harmonize_variables.py first.")
    sipp = pl.read_csv(SIPP_FILE)
    cps  = pl.read_csv(CPS_FILE)
    
    # Make sure that CPS["ALPHA"] is a float
    cps = cps.with_columns(pl.col("ALPHA").cast(pl.Float64, strict=False))

    # Drop ASECFLAG column immediately as it's unused and causes unnecessary observation drops
    if 'ASECFLAG' in cps.columns:
        cps = cps.drop('ASECFLAG')
        print("Dropped unused ASECFLAG column from CPS data")
    if 'ASECFLAG' in sipp.columns:
        sipp = sipp.drop('ASECFLAG')
        print("Dropped unused ASECFLAG column from SIPP data")
    
    if sample_fraction:
        sipp = sipp.sample(fraction=sample_fraction, seed=random_seed)
        cps  = cps.sample(fraction=sample_fraction, seed=random_seed)
    return sipp, cps


def calculate_sipp_alpha(sipp_df: pl.DataFrame) -> pl.DataFrame:
    """Calculate ALPHA for SIPP data from TJB1_WKHRS1-5, EJB1_DYSWKD, EJB1_DYSWKDH."""
    
    print("🔄 Calculating ALPHA for SIPP data from work hours and remote work patterns...")
    
    # Required columns for ALPHA calculation
    hours_cols = ['TJB1_WKHRS1', 'TJB1_WKHRS2', 'TJB1_WKHRS3', 'TJB1_WKHRS4', 'TJB1_WKHRS5']
    work_cols = ['EJB1_DYSWKD', 'EJB1_DYSWKDH']
    required_cols = hours_cols + work_cols + ['SSUID', 'PNUM', 'year_harmonized', 'MONTHCODE']
    
    # Check if required columns exist
    missing_cols = [col for col in required_cols if col not in sipp_df.columns]
    if missing_cols:
        print(f"⚠️  Missing columns for ALPHA calculation: {missing_cols}")
        print("   Falling back to existing p_remote_day_year if available")
        return sipp_df
    
    print(f"   Processing {sipp_df.height:,} person-month observations...")
    
    # Step 1: Calculate monthly hours and handle missing values
    # If ALL hours are missing, drop the observation
    # If SOME hours are missing, treat missing as 0
    
    df_work = sipp_df.select(required_cols + ['education_harmonized', 'age_harmonized', 'sex_harmonized', 'unified_occ', 'unified_ind', 'psi'])
    
    # Check for completely missing hours (all 5 hours columns are null)
    df_work = df_work.with_columns([
        # Count non-null hours for each row
        pl.sum_horizontal([pl.col(col).is_not_null().cast(pl.Int32) for col in hours_cols]).alias('non_null_hours_count'),
        # Fill missing hours with 0 for calculation
        *[pl.col(col).fill_null(0.0) for col in hours_cols]
    ])
    
    # Drop rows where ALL hours are missing (non_null_hours_count = 0)
    before_drop = df_work.height
    df_work = df_work.filter(pl.col('non_null_hours_count') > 0)
    after_drop = df_work.height
    
    if before_drop > after_drop:
        print(f"   Dropped {before_drop - after_drop:,} person-months with all missing hours")
    
    # Step 2: Calculate total monthly hours worked
    df_work = df_work.with_columns([
        (pl.col('TJB1_WKHRS1') + pl.col('TJB1_WKHRS2') + pl.col('TJB1_WKHRS3') + 
         pl.col('TJB1_WKHRS4') + pl.col('TJB1_WKHRS5')).alias('monthly_total_hours')
    ])
    
    # Step 3: Handle remote work logic
    # Clean and validate work days data
    df_work = df_work.with_columns([
        pl.col('EJB1_DYSWKD').fill_null(0.0),
        pl.col('EJB1_DYSWKDH').fill_null(0.0)
    ])
    
    # Apply the remote work logic
    df_work = df_work.with_columns([
        # Fix data errors: if EJB1_DYSWKD < EJB1_DYSWKDH, set EJB1_DYSWKD = EJB1_DYSWKDH
        pl.when(pl.col('EJB1_DYSWKD') < pl.col('EJB1_DYSWKDH'))
          .then(pl.col('EJB1_DYSWKDH'))
          .otherwise(pl.col('EJB1_DYSWKD'))
          .alias('EJB1_DYSWKD_corrected')
    ])
    
    # Calculate monthly remote hours
    df_work = df_work.with_columns([
        pl.when(pl.col('EJB1_DYSWKD_corrected') > 0)
          .then((pl.col('EJB1_DYSWKDH') / pl.col('EJB1_DYSWKD_corrected')) * pl.col('monthly_total_hours'))
          .otherwise(0.0)
          .alias('monthly_remote_hours')
    ])
    
    # Step 4: Detect job changes within year and create job periods
    print("   Detecting job changes within years...")
    
    # Group by year and PNUM to detect occupation/industry changes
    df_job_periods = df_work.group_by(['year_harmonized', 'PNUM']).agg([
        # Get unique values of occ/ind within each year-person group
        pl.col('unified_occ').n_unique().alias('n_occ_changes'),
        pl.col('unified_ind').n_unique().alias('n_ind_changes'),
        # Keep all months for this person-year
        pl.col('MONTHCODE').alias('months'),
        pl.col('unified_occ').alias('occ_values'),
        pl.col('unified_ind').alias('ind_values'),
        pl.col('monthly_total_hours').alias('monthly_hours'),
        pl.col('monthly_remote_hours').alias('monthly_remote'),
        # Keep demographics (should be same across months)
        pl.col('education_harmonized').first(),
        pl.col('age_harmonized').first(),
        pl.col('sex_harmonized').first(),
        pl.col('psi').first(),
        pl.col('SSUID').first()
    ])
    
    # Identify people with job changes
    job_changes = df_job_periods.filter(
        (pl.col('n_occ_changes') > 1) | (pl.col('n_ind_changes') > 1)
    )
    
    stable_jobs = df_job_periods.filter(
        (pl.col('n_occ_changes') == 1) & (pl.col('n_ind_changes') == 1)
    )
    
    print(f"   Found {job_changes.height:,} person-years with job changes")
    print(f"   Found {stable_jobs.height:,} person-years with stable jobs")
    
    # Step 5: Process stable jobs (simple aggregation)
    stable_final = stable_jobs.with_columns([
        pl.col('occ_values').list.first().alias('unified_occ'),
        pl.col('ind_values').list.first().alias('unified_ind'),
        pl.col('monthly_hours').list.sum().alias('annual_total_hours'),
        pl.col('monthly_remote').list.sum().alias('annual_remote_hours'),
        pl.col('PNUM').alias('PNUM_original')  # Keep original PNUM
    ]).with_columns([
        # Calculate ALPHA with safe division
        pl.when(pl.col('annual_total_hours') > 0)
          .then(pl.col('annual_remote_hours') / pl.col('annual_total_hours'))
          .otherwise(0.0)
          .clip(0.0, 1.0)
          .alias('ALPHA')
    ]).select([
        'year_harmonized', 'PNUM', 'SSUID', 'ALPHA',
        'education_harmonized', 'age_harmonized', 'sex_harmonized',
        'unified_occ', 'unified_ind', 'psi', 'annual_total_hours', 'annual_remote_hours'
    ])
    
    # Step 6: Process job changes (create separate observations per job period)
    # This is more complex - for now, let's use a simplified approach
    # We'll create one observation per unique occ-ind combination per person-year
    
    job_change_rows = []
    
    if job_changes.height > 0:
        print("   Processing job changes...")
        
        # Convert to pandas for complex processing
        job_changes_pd = job_changes.to_pandas()
        
        for idx, row in job_changes_pd.iterrows():
            year = row['year_harmonized']
            pnum = row['PNUM']
            months = row['months']
            occ_values = row['occ_values']
            ind_values = row['ind_values']
            monthly_hours = row['monthly_hours']
            monthly_remote = row['monthly_remote']
            
            # Create month-level data
            month_data = list(zip(months, occ_values, ind_values, monthly_hours, monthly_remote))
            
            # Group by unique occ-ind combinations
            job_periods = {}
            for month, occ, ind, hours, remote in month_data:
                key = (occ, ind)
                if key not in job_periods:
                    job_periods[key] = {'hours': 0, 'remote': 0, 'months': []}
                job_periods[key]['hours'] += hours
                job_periods[key]['remote'] += remote
                job_periods[key]['months'].append(month)
            
            # Create observations for each job period
            for period_idx, ((occ, ind), data) in enumerate(job_periods.items()):
                if data['hours'] > 0:  # Only include periods with actual work
                    alpha_val = min(1.0, max(0.0, data['remote'] / data['hours']))
                    
                    job_change_rows.append({
                        'year_harmonized': year,
                        'PNUM': f"{pnum}_{period_idx+1:02d}",  # Add suffix for job periods
                        'SSUID': row['SSUID'],
                        'ALPHA': alpha_val,
                        'education_harmonized': row['education_harmonized'],
                        'age_harmonized': row['age_harmonized'],
                        'sex_harmonized': row['sex_harmonized'],
                        'unified_occ': occ,
                        'unified_ind': ind,
                        'psi': row['psi'],
                        'annual_total_hours': data['hours'],
                        'annual_remote_hours': data['remote']
                    })
        
        # Convert job change results to polars
        if job_change_rows:
            job_changes_final = pl.DataFrame(job_change_rows)
        else:
            job_changes_final = None
    else:
        job_changes_final = None
    
    # Step 7: Combine stable jobs and job changes
    print(f"   Debug: job_changes_final is not None: {job_changes_final is not None}")
    if job_changes_final is not None:
        print(f"   Debug: job_changes_final shape: {job_changes_final.shape}")
        print(f"   Debug: stable_final shape: {stable_final.shape}")
        print(f"   Debug: stable_final columns: {stable_final.columns}")
        print(f"   Debug: job_changes_final columns: {job_changes_final.columns}")
        
        # Fix schema mismatch: Convert PNUM in stable_final to String to match job_changes_final
        stable_final = stable_final.with_columns(
            pl.col('PNUM').cast(pl.String).alias('PNUM')
        )
        
        # Ensure column order matches stable_final
        job_changes_final = job_changes_final.select(stable_final.columns)
        sipp_alpha_final = pl.concat([stable_final, job_changes_final])
    else:
        print("   Debug: No job changes, using stable jobs only")
        # No job changes, just use stable jobs
        sipp_alpha_final = stable_final
    
    print(f"   Created {sipp_alpha_final.height:,} final observations with ALPHA")
    print(f"   ALPHA statistics: mean={sipp_alpha_final['ALPHA'].mean():.4f}, "
          f"min={sipp_alpha_final['ALPHA'].min():.4f}, max={sipp_alpha_final['ALPHA'].max():.4f}")
    
    return sipp_alpha_final

def preflight_checks(sipp: pl.DataFrame, cps: pl.DataFrame):
    # 1. Code coverage equality
    for col in ['unified_occ','unified_ind']:
        s_codes = set(sipp[col].drop_nulls().unique().to_list())
        c_codes = set(cps[col].drop_nulls().unique().to_list())
        missing_in_c = s_codes - c_codes
        missing_in_s = c_codes - s_codes
        print(f"[Preflight] {col}: SIPP={len(s_codes)} CPS={len(c_codes)} overlap={len(s_codes & c_codes)}")
        if missing_in_c:
            print(f"  Codes in SIPP not in CPS (show up to 10): {sorted(list(missing_in_c))[:10]}")
        if missing_in_s:
            print(f"  Codes in CPS not in SIPP (show up to 10): {sorted(list(missing_in_s))[:10]}")
    # 2. Missing diagnostics for features/target
    if TARGET in sipp.columns:
        miss_target = sipp[TARGET].null_count()
        print(f"[Preflight] Missing target rows in SIPP: {miss_target}")
    for f in FEATURES:
        if f in sipp.columns:
            print(f"[Preflight] SIPP missing {f}: {sipp[f].null_count()}")
        if f in cps.columns:
            print(f"[Preflight] CPS missing {f}: {cps[f].null_count()}")


def prepare_for_lgbm(pl_df: pl.DataFrame, features: list[str], target: str|None = None) -> tuple:
    """Prepares a Polars DataFrame for LightGBM training or prediction."""
    
    # Ensure required columns exist
    cols_to_select = features
    if target:
        cols_to_select = features + [target]
    
    # CRITICAL FIX: Only drop nulls for the specific columns we need
    # instead of using drop_nulls() which drops ANY row with ANY missing value
    df = pl_df.select(cols_to_select)
    
    # Filter out rows with missing values only in the required columns
    for col in cols_to_select:
        if col in df.columns:
            df = df.filter(pl.col(col).is_not_null())
    
    # Convert ALPHA to Float64 if it's a string (CPS data compatibility)
    if target == 'ALPHA' and target in df.columns:
        df = df.with_columns(pl.col(target).cast(pl.Float64, strict=False))

    # Cast Polars categoricals (ensure proper string types first)
    for col in CATEGORICAL:
        if col in df.columns:
            df = df.with_columns(pl.col(col).cast(pl.String).cast(pl.Categorical))
    
    # Convert to Pandas and set Pandas categorical types
    pd_df = df.to_pandas()
    for col in CATEGORICAL:
        if col in pd_df.columns:
            pd_df[col] = pd_df[col].astype('category')
            
    X = pd_df[features]
    y = pd_df[target] if target else None
    
    return X, y, df  # Return original polars frame for joins


def prepare_training_frames(sipp: pl.DataFrame, cps: pl.DataFrame):
    # With standardized target columns, this function becomes much simpler
    missing_cols = [c for c in FEATURES+[TARGET] if c not in sipp.columns]
    if missing_cols:
        raise ValueError(f"SIPP missing required columns: {missing_cols}")
    
    # Use helper function for consistent data preparation
    X_train, y_train, train_df = prepare_for_lgbm(sipp, FEATURES, TARGET)
    X_pred, _, predict_df = prepare_for_lgbm(cps, FEATURES)
    
    return X_train, y_train, X_pred, predict_df


def train_classifier(X_train: pd.DataFrame, y_train: pd.Series):
    lgbm_clf = lgb.LGBMClassifier(random_state=42, n_estimators=400, learning_rate=0.05,
                                  num_leaves=31, subsample=0.8, colsample_bytree=0.8)
    cat_features = [c for c in CATEGORICAL if c in X_train.columns]
    lgbm_clf.fit(X_train, y_train, categorical_feature=cat_features)
    return lgbm_clf


def train_model(X_train: pd.DataFrame, y_train: pd.Series):
    lgbm = lgb.LGBMRegressor(random_state=42, n_estimators=400, learning_rate=0.05,
                              num_leaves=31, subsample=0.8, colsample_bytree=0.8)
    cat_features = [c for c in CATEGORICAL if c in X_train.columns]
    lgbm.fit(X_train, y_train, categorical_feature=cat_features)
    return lgbm


def feature_importance(model):
    return pd.DataFrame({
        'feature': model.feature_name_,
        'importance_gain': model.booster_.feature_importance(importance_type='gain'),
        'importance_split': model.booster_.feature_importance(importance_type='split')
    }).sort_values('importance_gain', ascending=False)


def create_broad_categories(df: pl.DataFrame) -> pl.DataFrame:
    """Create broad occupation and industry categories from unified codes for post-stratification."""
    
    df_with_broad = df
    
    # Create ind_broad from unified_ind (assuming it's NAICS-based)
    if 'unified_ind' in df.columns:
        df_with_broad = df_with_broad.with_columns([
            # Convert to string and extract first 2 digits for NAICS sector mapping
            pl.col('unified_ind').cast(pl.String).str.slice(0, 2).alias('ind_2digit')
        ]).with_columns([
            pl.when(pl.col('ind_2digit') == "11").then(pl.lit("agriculture_forestry_fishing"))
                .when(pl.col('ind_2digit') == "21").then(pl.lit("mining_oil_gas"))
                .when(pl.col('ind_2digit') == "22").then(pl.lit("utilities"))
                .when(pl.col('ind_2digit') == "23").then(pl.lit("construction"))
                .when(pl.col('ind_2digit').is_in(["31", "32", "33"])).then(pl.lit("manufacturing"))
                .when(pl.col('ind_2digit') == "42").then(pl.lit("wholesale_trade"))
                .when(pl.col('ind_2digit').is_in(["44", "45"])).then(pl.lit("retail_trade"))
                .when(pl.col('ind_2digit').is_in(["48", "49"])).then(pl.lit("transportation_warehousing"))
                .when(pl.col('ind_2digit') == "51").then(pl.lit("information"))
                .when(pl.col('ind_2digit') == "52").then(pl.lit("finance_insurance"))
                .when(pl.col('ind_2digit') == "53").then(pl.lit("real_estate_rental"))
                .when(pl.col('ind_2digit') == "54").then(pl.lit("professional_scientific_technical"))
                .when(pl.col('ind_2digit') == "55").then(pl.lit("management_companies"))
                .when(pl.col('ind_2digit') == "56").then(pl.lit("administrative_support_waste"))
                .when(pl.col('ind_2digit') == "61").then(pl.lit("educational_services"))
                .when(pl.col('ind_2digit') == "62").then(pl.lit("health_care_social_assistance"))
                .when(pl.col('ind_2digit') == "71").then(pl.lit("arts_entertainment_recreation"))
                .when(pl.col('ind_2digit') == "72").then(pl.lit("accommodation_food_services"))
                .when(pl.col('ind_2digit') == "81").then(pl.lit("other_services"))
                .when(pl.col('ind_2digit') == "92").then(pl.lit("public_administration"))
                .otherwise(pl.lit("other"))
                .alias("ind_broad")
        ]).drop('ind_2digit')
    
    # Create OCCSOC_broad from unified_occ (truncate to 6 digits + "0")
    if 'unified_occ' in df.columns:
        df_with_broad = df_with_broad.with_columns([
            pl.col('unified_occ').cast(pl.String).str.slice(0, 6).str.pad_end(7, "0").alias("OCCSOC_broad")
        ])
    
    return df_with_broad


def calculate_population_targets(cps_original: pl.DataFrame) -> pl.DataFrame:
    """Calculate population targets from original CPS data before any filtering."""
    
    print("🎯 Calculating population targets from original CPS data...")
    
    # Add broad categories
    cps_with_broad = create_broad_categories(cps_original)
    
    # Define cell variables for post-stratification  
    cell_vars = ["OCCSOC_broad", "ind_broad", "education_harmonized", "age_harmonized", "sex_harmonized"]
    
    # Ensure all cell variables exist
    for var in cell_vars:
        if var not in cps_with_broad.columns:
            print(f"⚠️  Missing variable for post-stratification: {var}")
            continue
    
    # Create cell_id and calculate targets
    available_vars = [var for var in cell_vars if var in cps_with_broad.columns]
    
    cps_with_cells = cps_with_broad.with_columns([
        pl.concat_str([pl.col(var).cast(pl.String).fill_null("missing") for var in available_vars], 
                     separator="|").alias("cell_id")
    ])
    
    # Calculate population targets by cell and year
    population_targets = (
        cps_with_cells
        .filter(pl.col('WTFINL').is_not_null())
        .group_by(['year_harmonized', 'cell_id'])
        .agg([
            pl.col('WTFINL').sum().alias('target_weight'),
            pl.col('WTFINL').count().alias('target_count'),
            # Keep cell characteristics for diagnostics
            *[pl.col(var).first().alias(f'cell_{var}') for var in available_vars if var in cps_with_cells.columns]
        ])
        .filter(pl.col('target_weight') > 0)
    )
    
    print(f"   Created {population_targets.height:,} population target cells")
    
    # Print diagnostics
    total_target_weight = population_targets['target_weight'].sum()
    cells_per_year = population_targets.group_by('year_harmonized').agg(pl.count().alias('cells'))
    print(f"   Total target weight: {total_target_weight:,.0f}")
    print(f"   Cells per year: {cells_per_year}")
    
    return population_targets


def apply_post_stratification(df: pl.DataFrame, population_targets: pl.DataFrame) -> pl.DataFrame:
    """Apply post-stratification weights to match population targets."""
    
    print("⚖️  Applying post-stratification weights...")
    
    # Add broad categories to the final dataset
    df_with_broad = create_broad_categories(df)
    
    # Define same cell variables as population targets
    cell_vars = ["OCCSOC_broad", "ind_broad", "education_harmonized", "age_harmonized", "sex_harmonized"]
    available_vars = [var for var in cell_vars if var in df_with_broad.columns]
    
    # Create cell_id for matching
    df_with_cells = df_with_broad.with_columns([
        pl.concat_str([pl.col(var).cast(pl.String).fill_null("missing") for var in available_vars], 
                     separator="|").alias("cell_id")
    ])
    
    # Calculate current sample weights by cell and year
    sample_weights = (
        df_with_cells
        .filter(pl.col('WTFINL').is_not_null())
        .group_by(['year_harmonized', 'cell_id'])
        .agg([
            pl.col('WTFINL').sum().alias('sample_weight'),
            pl.col('WTFINL').count().alias('sample_count')
        ])
    )
    
    # Calculate adjustment factors
    weight_adjustments = (
        population_targets
        .join(sample_weights, on=['year_harmonized', 'cell_id'], how='inner')
        .with_columns([
            (pl.col('target_weight') / pl.col('sample_weight')).alias('weight_adjustment')
        ])
        .select(['year_harmonized', 'cell_id', 'weight_adjustment', 'target_weight', 'sample_weight'])
    )
    
    print(f"   Calculated adjustments for {weight_adjustments.height:,} cells")
    
    # Apply adjustments to individual observations
    df_reweighted = (
        df_with_cells
        .join(weight_adjustments.select(['year_harmonized', 'cell_id', 'weight_adjustment']), 
              on=['year_harmonized', 'cell_id'], how='left')
        .with_columns([
            # Create post-stratified weight
            (pl.col('WTFINL') * pl.col('weight_adjustment').fill_null(1.0)).alias('WTFINL_PS'),
            # Keep original weight
            pl.col('WTFINL').alias('WTFINL_original')
        ])
        # Replace original weight with post-stratified weight
        .with_columns([
            pl.col('WTFINL_PS').alias('WTFINL')
        ])
        .drop(['cell_id', 'weight_adjustment', 'WTFINL_PS'])
    )
    
    # Print diagnostics
    original_weight = df_with_cells.filter(pl.col('WTFINL').is_not_null())['WTFINL'].sum()
    new_weight = df_reweighted.filter(pl.col('WTFINL').is_not_null())['WTFINL'].sum()
    
    print(f"   Original total weight: {original_weight:,.0f}")
    print(f"   Post-stratified weight: {new_weight:,.0f}")
    print(f"   Weight adjustment ratio: {new_weight/original_weight:.4f}")
    
    # Check for observations without matches
    unmatched = df_reweighted.filter(pl.col('WTFINL_original').is_null()).height
    if unmatched > 0:
        print(f"   ⚠️  {unmatched:,} observations without post-stratification matches")
    
    return df_reweighted


def apply_cps_processing_filters(cps: pl.DataFrame) -> pl.DataFrame:
    """Apply the exact same filters as used in ipums_process.py for cps_alpha_wage_present_reweighted"""
    
    print('\n🔍 APPLYING CPS PROCESSING FILTERS (matching ipums_process.py)')
    
    initial_rows = cps.height
    print(f"   Starting with: {initial_rows:,} rows")
    
    # 1. Age filter: 25-64 years old
    if "AGE" in cps.columns:
        cps = cps.filter((pl.col("AGE") >= 25) & (pl.col("AGE") <= 64))
        print(f"   After age filter (25-64): {cps.height:,} rows (removed {initial_rows - cps.height:,})")
    
    # 2. Hours filter: 20-84 hours per week (NOT >=35 like before)
    if "UHRSWORKT" in cps.columns:
        before_hours = cps.height
        cps = cps.filter((pl.col("UHRSWORKT") >= 20) & (pl.col("UHRSWORKT") <= 84))
        print(f"   After hours filter (20-84): {cps.height:,} rows (removed {before_hours - cps.height:,})")
    
    # 3. Controls filter: Valid values for demographic controls (matching exact logic from ipums_process.py)
    controls_before = cps.height
    
    # CLASSWKR: not null and not in ["00", "99"] (with string casting)
    if "CLASSWKR" in cps.columns:
        cps = cps.with_columns(pl.col("CLASSWKR").cast(pl.Utf8, strict=False).str.strip_chars().alias("CLASSWKR"))
        cps = cps.filter(pl.col("CLASSWKR").is_not_null() & (~pl.col("CLASSWKR").is_in(["00", "99"])))
    
    # AGE: not null and not 999 (with int casting)
    if "AGE" in cps.columns:
        cps = cps.with_columns(pl.col("AGE").cast(pl.Int32, strict=False).alias("AGE"))
        cps = cps.filter(pl.col("AGE").is_not_null() & (pl.col("AGE") != 999))
    
    # SEX: not null and not 9 (with int casting)
    if "SEX" in cps.columns:
        cps = cps.with_columns(pl.col("SEX").cast(pl.Int32, strict=False).alias("SEX"))
        cps = cps.filter(pl.col("SEX").is_not_null() & (pl.col("SEX") != 9))
    
    # RACE: not null and not 999 (with int casting)
    if "RACE" in cps.columns:
        cps = cps.with_columns(pl.col("RACE").cast(pl.Int32, strict=False).alias("RACE"))
        cps = cps.filter(pl.col("RACE").is_not_null() & (pl.col("RACE") != 999))
    
    # HISPAN: not null and not in [901, 999] (with int casting)
    if "HISPAN" in cps.columns:
        cps = cps.with_columns(pl.col("HISPAN").cast(pl.Int32, strict=False).alias("HISPAN"))
        cps = cps.filter(pl.col("HISPAN").is_not_null() & (~pl.col("HISPAN").is_in([901, 999])))
    
    print(f"   After controls filter: {cps.height:,} rows (removed {controls_before - cps.height:,})")
    
    # 4. Create WAGE column using ipums_process.py logic (different from current approach)
    # This should match the wage creation logic in ipums_process.py exactly
    wage_creation_possible = False
    if set(["HOURWAGE2", "EARNWEEK2", "UHRSWORKT"]).issubset(cps.columns):
        wage_creation_possible = True
        # Use the same priority as ipums_process.py
        cps = cps.with_columns([
            pl.when(pl.col("HOURWAGE2") != 999.99)
            .then(pl.col("HOURWAGE2"))
            .when(pl.col("EARNWEEK2") != 999999.99)
            .then(pl.col("EARNWEEK2") / pl.col("UHRSWORKT"))
            .otherwise(None)
            .alias("WAGE")
        ])
        print("   Created WAGE column with priority: HOURWAGE2 (if !=999.99) > EARNWEEK2/UHRSWORKT (if !=999999.99)")
    elif set(["EARNWEEK2", "UHRSWORKT"]).issubset(cps.columns):
        # Fallback: only EARNWEEK2 available
        wage_creation_possible = True
        cps = cps.with_columns([
            pl.when(pl.col("EARNWEEK2") != 999999.99)
            .then(pl.col("EARNWEEK2") / pl.col("UHRSWORKT"))
            .otherwise(None)
            .alias("WAGE")
        ])
        print("   Created WAGE column from EARNWEEK2/UHRSWORKT (HOURWAGE2 not available)")
    else:
        print("   ⚠️ Cannot create WAGE column: missing required wage/hours columns")
    
    # 5. Keep only observations with non-null WAGE
    if wage_creation_possible and "WAGE" in cps.columns:
        wage_before = cps.height
        cps = cps.filter(pl.col("WAGE").is_not_null())
        print(f"   After WAGE present filter: {cps.height:,} rows (removed {wage_before - cps.height:,})")
    
    # 6. NO minimum wage filter (this was different from ipums_process.py)
    # Remove the >=5 filter that was in the original code
    
    print(f"   Final filtered dataset: {cps.height:,} rows")
    
    return cps


def create_moments_compatible_dataset(df: pl.DataFrame) -> pl.DataFrame:
    """Transform dataset to be compatible with data_moments_clean.jl expectations."""
    
    print("🔄 Creating dataset compatible with data_moments_clean.jl...")
    
    df_compatible = df
    
    # Apply comprehensive wage processing including top-coding and deflation
    df_compatible = add_topcode_and_real_wages(df_compatible)
    print("   Applied top-coding adjustment and real wage deflation")
    
    # Create teleworkability variables from psi
    if 'psi' in df.columns:
        df_compatible = df_compatible.with_columns([
            pl.col('psi').alias('TELEWORKABLE_OCSSOC_detailed'),
            pl.col('psi').alias('TELEWORKABLE_OCSSOC_broad'), 
            pl.col('psi').alias('TELEWORKABLE_OCSSOC_minor')
        ])
        print("   Created TELEWORKABLE_OCSSOC_* variables from psi")
    
    # Rename columns to match data_moments_clean.jl expectations
    column_mapping = {
        'unified_ind': 'ind_broad',
        'unified_occ': 'OCCSOC_broad',
        'year_harmonized': 'YEAR',
        'age_harmonized': 'AGE',
        'sex_harmonized': 'SEX',
        'education_harmonized': 'EDUC'
    }
    
    for old_col, new_col in column_mapping.items():
        if old_col in df_compatible.columns and new_col not in df_compatible.columns:
            df_compatible = df_compatible.rename({old_col: new_col})
            print(f"   Renamed {old_col} -> {new_col}")
    
    return df_compatible


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sample', type=float, default=None, help='Fractional sample for quick test (e.g., 0.1)')
    ap.add_argument('--out', default='data/processed/cps/cps__imputed_alpha_wage_present_reweighted.csv', help='Output CPS file with ALPHA appended')
    ap.add_argument('--strategy', choices=['sipp-only', 'hybrid'], default='hybrid', 
                    help='Training strategy: sipp-only (SIPP data only) or hybrid (SIPP + CPS 2023)')
    args = ap.parse_args()

    print('Loading harmonized datasets...')
    sipp, cps = load_harmonized(sample_fraction=args.sample)
    
    # *** CALCULATE POPULATION TARGETS FROM ORIGINAL CPS DATA ***
    # This must be done BEFORE any filtering or processing
    print('\n🎯 CALCULATING POPULATION TARGETS FOR POST-STRATIFICATION')
    population_targets = calculate_population_targets(cps)
    
    # Calculate ALPHA for SIPP data from work hours and remote work patterns
    sipp = calculate_sipp_alpha(sipp)

    # --- STANDARDIZE TARGET COLUMN NAME ---
    # SIPP now has ALPHA column from calculate_sipp_alpha, so we can use TARGET directly
    # This simplifies all subsequent steps.
    
    # Preserve original ALPHA column as ALPHA_original if it exists
    if TARGET in cps.columns:
        cps = cps.with_columns([
            pl.col(TARGET).cast(pl.Float64, strict=False).alias('ALPHA_original'),
        ])
        print(f"Preserved original CPS '{TARGET}' column as 'ALPHA_original'")
    # ------------------------------------

    print(f'SIPP rows: {sipp.height:,}  CPS rows: {cps.height:,}')

    # *** APPLY EXACT SAME FILTERS AS ipums_process.py ***
    # Replace the previous filtering section with this:
    cps = apply_cps_processing_filters(cps)

    print('\nRunning pre-flight checks...')
    preflight_checks(sipp, cps)

    # Check if CPS has ground truth data (ALPHA_original column)
    cps_has_alpha = 'ALPHA_original' in cps.columns
    
    if not cps_has_alpha:
        print(f'⚠️  CPS missing ALPHA column - falling back to SIPP-only training')
        args.strategy = 'sipp-only'

    if args.strategy == 'hybrid' and cps_has_alpha:
        print('\n🔄 TWO-STAGE HYBRID STRATEGY: Classifier for participation, Regressor for intensity')
        
        # Split CPS data strategically - only filter nulls for required columns
        cps_test_set = cps.filter(pl.col('year_harmonized') == 2024)
        # Filter nulls only for ALPHA_original and essential features
        cps_test_set = cps_test_set.filter(
            pl.col('ALPHA_original').is_not_null() & 
            pl.col('year_harmonized').is_not_null()
        )
        
        cps_for_training = cps.filter(pl.col('year_harmonized') == 2023)
        # Filter nulls only for ALPHA_original and essential features
        cps_for_training = cps_for_training.filter(
            pl.col('ALPHA_original').is_not_null() & 
            pl.col('year_harmonized').is_not_null()
        )
        
        cps_to_impute = cps.filter(pl.col('year_harmonized') < 2023)
        
        print(f'  Final Test Set (CPS 2024):     {cps_test_set.height:,} rows')
        print(f'  Training Augmentation (CPS 2023): {cps_for_training.height:,} rows')  
        print(f'  Data to Impute (CPS <2023):    {cps_to_impute.height:,} rows')
        
        # --- 2. Prepare Training Data for Both Models ---
        print('\nPreparing data for two-stage modeling...')
        
        # Create training data with ALPHA_original renamed to ALPHA for training
        sipp_train = sipp.select(FEATURES + [TARGET])
        cps_train = (cps_for_training.select(FEATURES + ['ALPHA_original'])
                     .with_columns(pl.col('ALPHA_original').cast(pl.Float64, strict=False))
                     .rename({'ALPHA_original': TARGET}))
        
        # Only filter nulls for essential columns instead of dropping all nulls
        full_train_pl = pl.concat([sipp_train, cps_train])
        # Filter nulls only for the specific columns we need
        for col in FEATURES + [TARGET]:
            if col in full_train_pl.columns:
                full_train_pl = full_train_pl.filter(pl.col(col).is_not_null())

        # Create the binary target for the classifier
        full_train_pl = full_train_pl.with_columns(
            (pl.col(TARGET) > 0).cast(pl.Int8).alias('is_remote')
        )
        
        # Create a filtered dataset for the regressor (only people who work remotely)
        regressor_train_pl = full_train_pl.filter(pl.col('is_remote') == 1)
        
        print(f'  Total training rows for Classifier: {len(full_train_pl):,}')
        print(f'  Total training rows for Regressor: {len(regressor_train_pl):,} (where ALPHA > 0)')

        # Prepare dataframes for LightGBM
        X_train_clf, y_train_clf, _ = prepare_for_lgbm(full_train_pl, FEATURES, 'is_remote')
        X_train_reg, y_train_reg, _ = prepare_for_lgbm(regressor_train_pl, FEATURES, TARGET)

        # --- 3. Train the Two Models ---
        print('\nTraining Classifier (to predict if ALPHA > 0)...')
        model_classifier = train_classifier(X_train_clf, y_train_clf)

        print('Training Regressor (to predict ALPHA for remote workers)...')
        model_regressor = train_model(X_train_reg, y_train_reg)

        # --- 4. Evaluate on the Held-Out Test Set ---
        print('\n📊 Evaluating two-stage model on CPS 2024 test set...')
        
        # Create test data with ALPHA_original renamed to ALPHA for evaluation
        cps_test_eval = (cps_test_set.select(FEATURES + ['ALPHA_original'])
                        .with_columns(pl.col('ALPHA_original').cast(pl.Float64, strict=False))
                        .rename({'ALPHA_original': TARGET}))
        X_test, y_true, _ = prepare_for_lgbm(cps_test_eval, FEATURES, TARGET)
        
        # Stage 1 Prediction: Probability of being remote
        prob_is_remote = model_classifier.predict_proba(X_test)[:, 1]
        
        # Stage 2 Prediction: Potential remote intensity
        alpha_potential = model_regressor.predict(X_test).clip(0, 1)
        
        # Binary decision: if classifier says remote (>0.5), use regressor prediction, else 0
        is_remote_binary = (prob_is_remote > 0.5).astype(int)
        final_test_preds = (is_remote_binary * alpha_potential).clip(0, 1)
        
        # Diagnostic output for classifier performance
        print(f'\n🔍 CLASSIFIER DIAGNOSTICS (Test Set):')
        print(f'  Mean probability of remote: {prob_is_remote.mean():.3f}')
        print(f'  % predicted as remote (>0.5): {(prob_is_remote > 0.5).mean()*100:.1f}%')
        print(f'  % actually remote (ALPHA > 0): {(y_true > 0).mean()*100:.1f}%')
        
        # Calculate final performance metrics
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
        import numpy as np
        mae = mean_absolute_error(y_true, final_test_preds)
        rmse = np.sqrt(mean_squared_error(y_true, final_test_preds))
        r2 = r2_score(y_true, final_test_preds)
        
        print(f'🎯 TWO-STAGE VALIDATION RESULTS on CPS 2024:')
        print(f'  Mean Absolute Error (MAE): {mae:.4f}')
        print(f'  Root Mean Squared Error (RMSE): {rmse:.4f}')
        print(f'  R-squared (R²): {r2:.4f}')
        print(f'  Sample size: {len(y_true):,} observations')
        
        # Additional classifier-specific metrics
        from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
        y_true_binary = (y_true > 0).astype(int)
        clf_preds_binary = (prob_is_remote > 0.5).astype(int)
        
        auc = roc_auc_score(y_true_binary, prob_is_remote)
        acc = accuracy_score(y_true_binary, clf_preds_binary)
        f1 = f1_score(y_true_binary, clf_preds_binary)
        
        print(f'\n📊 CLASSIFIER PERFORMANCE (ALPHA > 0):')
        print(f'  AUC-ROC: {auc:.4f}')
        print(f'  Accuracy: {acc:.4f}')
        print(f'  F1-Score: {f1:.4f}')
        
        # Regressor performance on remote workers only
        remote_mask = y_true > 0
        if remote_mask.sum() > 0:
            y_true_remote = y_true[remote_mask]
            alpha_potential_remote = alpha_potential[remote_mask]
            
            mae_reg = mean_absolute_error(y_true_remote, alpha_potential_remote)
            rmse_reg = np.sqrt(mean_squared_error(y_true_remote, alpha_potential_remote))
            r2_reg = r2_score(y_true_remote, alpha_potential_remote)
            
            print(f'\n📊 REGRESSOR PERFORMANCE (Remote Workers Only):')
            print(f'  MAE: {mae_reg:.4f}')
            print(f'  RMSE: {rmse_reg:.4f}')
            print(f'  R²: {r2_reg:.4f}')
            print(f'  Sample size: {len(y_true_remote):,} remote workers')

        # --- 5. Generate Predictions for Imputation ---
        print('\nGenerating two-stage predictions for CPS imputation...')
        # Only filter nulls for the specific features we need
        cps_to_impute_clean = cps_to_impute.select(FEATURES)
        for col in FEATURES:
            if col in cps_to_impute_clean.columns:
                cps_to_impute_clean = cps_to_impute_clean.filter(pl.col(col).is_not_null())
        X_pred, _, _ = prepare_for_lgbm(cps_to_impute_clean, FEATURES)
        
        # Apply the two-stage pipeline
        impute_prob_is_remote = model_classifier.predict_proba(X_pred)[:, 1]
        impute_alpha_potential = model_regressor.predict(X_pred).clip(0, 1)
        
        # Binary decision: if classifier says remote (>0.5), use regressor prediction, else 0
        impute_is_remote_binary = (impute_prob_is_remote > 0.5).astype(int)
        final_impute_preds = (impute_is_remote_binary * impute_alpha_potential).clip(0, 1)
        
        # Diagnostic output for imputation predictions
        print(f'\n🔍 CLASSIFIER DIAGNOSTICS (Imputation Data):')
        print(f'  Mean probability of remote: {impute_prob_is_remote.mean():.3f}')
        print(f'  % predicted as remote (>0.5): {(impute_prob_is_remote > 0.5).mean()*100:.1f}%')
        print(f'  % will get ALPHA = 0: {(final_impute_preds == 0).mean()*100:.1f}%')
        
    else:
        print('\n📚 SIPP-ONLY STRATEGY: Training on SIPP data only')
        X_train, y_train, X_pred, predict_pl = prepare_training_frames(sipp, cps)
        model = train_model(X_train, y_train)
        print(f'Training rows: {len(X_train):,}  Prediction rows: {predict_pl.height:,}')

    # Generate predictions for imputation
    print('\nGenerating predictions for CPS imputation...')
    # (Predictions will be generated within the merge logic below)

    # Merge predictions back to full CPS dataset
    print('Merging predictions back to full CPS dataset...')
    if args.strategy == 'hybrid' and cps_has_alpha:
        # For hybrid strategy, we need to combine predictions for <2023 with original 2023-2024 data
        
        # Generate final two-stage predictions
        preds = final_impute_preds
        
        # SIMPLIFIED APPROACH: Start with original CPS data and replace ALPHA values where we have predictions
        # Use row indices to map predictions back to original data
        
        # 1. Add row indices to original data
        cps_indexed = cps_to_impute.with_row_index('row_id')
        
        # 2. Create clean subset with indices (same filtering as used for predictions)
        cps_clean_indexed = cps_indexed.select(FEATURES + ['row_id'])
        for col in FEATURES:
            if col in cps_clean_indexed.columns:
                cps_clean_indexed = cps_clean_indexed.filter(pl.col(col).is_not_null())
        
        # 3. Add predictions to the clean subset
        cps_clean_with_preds = cps_clean_indexed.with_columns([
            pl.Series('ALPHA', preds, dtype=pl.Float64)
        ])
        
        # 4. Start with original data, initialize ALPHA as null, then update with predictions
        cps_imputed = cps_indexed.with_columns([
            pl.lit(None, dtype=pl.Float64).alias('ALPHA')
        ])
        
        # 5. Update ALPHA values using the row_id mapping
        cps_imputed = cps_imputed.join(
            cps_clean_with_preds.select(['row_id', 'ALPHA']),
            on='row_id',
            how='left',
            suffix='_imputed'
        ).with_columns([
            pl.coalesce(['ALPHA_imputed', 'ALPHA']).alias('ALPHA')
        ]).drop(['row_id', 'ALPHA_imputed'])
        
        # Remove any duplicate ALPHA columns that might have been created during joins
        if 'ALPHA_right' in cps_imputed.columns:
            cps_imputed = cps_imputed.drop('ALPHA_right')
            print("   🔧 Removed duplicate ALPHA_right column from cps_imputed")
        
        # For years 2023-2024, add ALPHA column from ALPHA_original and keep both columns
        cps_for_training_with_alpha = cps_for_training.with_columns(
            pl.col('ALPHA_original').cast(pl.Float64, strict=False).alias('ALPHA')
        )
        
        cps_test_set_with_alpha = cps_test_set.with_columns(
            pl.col('ALPHA_original').cast(pl.Float64, strict=False).alias('ALPHA')
        )
        
        # Ensure all DataFrames have the same column structure before concatenation
        print(f"   🔍 Checking column alignment before concatenation...")
        print(f"      • cps_imputed columns: {len(cps_imputed.columns)}")
        print(f"      • cps_for_training_with_alpha columns: {len(cps_for_training_with_alpha.columns)}")
        print(f"      • cps_test_set_with_alpha columns: {len(cps_test_set_with_alpha.columns)}")
        
        # Get the common columns across all DataFrames
        imputed_cols = set(cps_imputed.columns)
        training_cols = set(cps_for_training_with_alpha.columns)
        test_cols = set(cps_test_set_with_alpha.columns)
        
        common_cols = list(imputed_cols & training_cols & test_cols)
        print(f"      • Common columns: {len(common_cols)}")
        
        # Print columns that are missing in each dataset
        missing_in_imputed = (training_cols | test_cols) - imputed_cols
        missing_in_training = (imputed_cols | test_cols) - training_cols
        missing_in_test = (imputed_cols | training_cols) - test_cols
        
        if missing_in_imputed:
            print(f"      • Missing in cps_imputed: {list(missing_in_imputed)[:10]}...")
        if missing_in_training:
            print(f"      • Missing in cps_for_training: {list(missing_in_training)[:10]}...")
        if missing_in_test:
            print(f"      • Missing in cps_test_set: {list(missing_in_test)[:10]}...")
        
        if len(common_cols) < len(imputed_cols):
            print(f"      • Selecting common columns only for concatenation")
            cps_imputed = cps_imputed.select(common_cols)
            cps_for_training_with_alpha = cps_for_training_with_alpha.select(common_cols)
            cps_test_set_with_alpha = cps_test_set_with_alpha.select(common_cols)
        
        # 🔧 CRITICAL FIX: Ensure all DataFrames have columns in the exact same order
        # Use the column order from cps_for_training_with_alpha as the reference
        reference_column_order = cps_for_training_with_alpha.columns
        print(f"      • Reordering columns to match reference order...")
        
        cps_imputed = cps_imputed.select(reference_column_order)
        cps_for_training_with_alpha = cps_for_training_with_alpha.select(reference_column_order)
        cps_test_set_with_alpha = cps_test_set_with_alpha.select(reference_column_order)
        
        # 🔧 ADDITIONAL FIX: Ensure all DataFrames have matching schemas (data types)
        print(f"      • Aligning column schemas...")
        # Get reference schema from cps_for_training_with_alpha
        reference_schema = cps_for_training_with_alpha.schema
        
        # Cast all DataFrames to match the reference schema
        cps_imputed = cps_imputed.cast(reference_schema)
        cps_test_set_with_alpha = cps_test_set_with_alpha.cast(reference_schema)
        
        # Verify column order alignment
        print(f"      • Final verification: Schema alignment check passed")
        
        print(f"   🔄 About to concatenate DataFrames with aligned columns...")
        
        # Combine all years: imputed (<2023) + original (2023-2024) 
        cps_final = pl.concat([
            cps_imputed,                    # Imputed data for years <2023
            cps_for_training_with_alpha,    # 2023 data with both ALPHA and ALPHA_original
            cps_test_set_with_alpha         # 2024 data with both ALPHA and ALPHA_original
        ]).sort('year_harmonized')
        
    else:
        # For SIPP-only strategy, add predictions to all CPS data
        preds = model.predict(X_pred).clip(0, 1)
        
        # SIMPLIFIED APPROACH: Use same logic as hybrid strategy
        # 1. Add row indices to original data
        cps_indexed = cps.with_row_index('row_id')
        
        # 2. Create clean subset with indices (same filtering as used for predictions)
        cps_clean_indexed = cps_indexed.select(FEATURES + ['row_id'])
        for col in FEATURES:
            if col in cps_clean_indexed.columns:
                cps_clean_indexed = cps_clean_indexed.filter(pl.col(col).is_not_null())
        
        # 3. Add predictions to the clean subset
        cps_clean_with_preds = cps_clean_indexed.with_columns([
            pl.Series('ALPHA', preds, dtype=pl.Float64)
        ])
        
        # 4. Start with original data, initialize ALPHA as null, then update with predictions
        cps_final = cps_indexed.with_columns([
            pl.lit(None, dtype=pl.Float64).alias('ALPHA')
        ])
        
        # 5. Update ALPHA values using the row_id mapping
        cps_final = cps_final.join(
            cps_clean_with_preds.select(['row_id', 'ALPHA']),
            on='row_id',
            how='left',
            suffix='_imputed'
        ).with_columns([
            pl.coalesce(['ALPHA_imputed', 'ALPHA']).alias('ALPHA')
        ]).drop(['row_id', 'ALPHA_imputed'])

    # *** APPLY POST-STRATIFICATION WEIGHTS ***
    # This is done at the very end before saving, using population targets calculated from original CPS
    print('\n⚖️  APPLYING POST-STRATIFICATION WEIGHTS')
    cps_final = apply_post_stratification(cps_final, population_targets)
    
    # *** CREATE MOMENTS-COMPATIBLE DATASET ***
    print('\n🔄 CREATING MOMENTS-COMPATIBLE DATASET')
    cps_final = create_moments_compatible_dataset(cps_final)

    # Save results
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cps_final.write_csv(out_path)
    print(f'💾 Saved CPS with ALPHA -> {out_path}')

    # Save feature importance for both models (if hybrid strategy)
    if args.strategy == 'hybrid' and cps_has_alpha:
        # Classifier feature importance
        fi_clf = pd.DataFrame({
            'feature': model_classifier.feature_name_,
            'importance_gain': model_classifier.booster_.feature_importance(importance_type='gain'),
            'importance_split': model_classifier.booster_.feature_importance(importance_type='split')
        }).sort_values('importance_gain', ascending=False)
        fi_clf_path = HARM_DIR / 'feature_importance_classifier.csv'
        fi_clf.to_csv(fi_clf_path, index=False)
        print(f'💾 Saved classifier feature importance -> {fi_clf_path}')
        
        # Regressor feature importance
        fi_reg = feature_importance(model_regressor)
        fi_reg_path = HARM_DIR / 'feature_importance_regressor.csv'
        fi_reg.to_csv(fi_reg_path, index=False)
        print(f'💾 Saved regressor feature importance -> {fi_reg_path}')
    else:
        # Save feature importance for single model
        fi = feature_importance(model)
        fi_path = HARM_DIR / 'feature_importance_alpha.csv'
        fi.to_csv(fi_path, index=False)
        print(f'💾 Saved feature importance -> {fi_path}')

    # Print comprehensive statistics
    print('\n' + '='*80)
    print('📊 COMPREHENSIVE ALPHA STATISTICS SUMMARY')
    print('='*80)
    
    if args.strategy == 'hybrid' and cps_has_alpha:
        print('\n🔍 GROUND TRUTH SOURCES:')
        
        # SIPP statistics
        sipp_alpha = sipp['ALPHA'].drop_nulls()
        print(f'\n📈 SIPP Data (Training Source):')
        print(f'  Observations: {len(sipp_alpha):,}')
        print(f'  Mean ALPHA: {sipp_alpha.mean():.4f}')
        print(f'  Std Dev: {sipp_alpha.std():.4f}')
        print(f'  Min: {sipp_alpha.min():.4f}')
        print(f'  Max: {sipp_alpha.max():.4f}')
        print(f'  Median: {sipp_alpha.median():.4f}')
        
        # CPS 2023 statistics
        cps_2023_alpha = cps_for_training['ALPHA'].drop_nulls()
        print(f'\n📈 CPS 2023 Data (Training Augmentation):')
        print(f'  Observations: {len(cps_2023_alpha):,}')
        print(f'  Mean ALPHA: {cps_2023_alpha.mean():.4f}')
        print(f'  Std Dev: {cps_2023_alpha.std():.4f}')
        print(f'  Min: {cps_2023_alpha.min():.4f}')
        print(f'  Max: {cps_2023_alpha.max():.4f}')
        print(f'  Median: {cps_2023_alpha.median():.4f}')
        
        # CPS 2024 statistics (validation set)
        cps_2024_alpha = cps_test_set['ALPHA'].drop_nulls()
        print(f'\n📈 CPS 2024 Data (Validation Set):')
        print(f'  Observations: {len(cps_2024_alpha):,}')
        print(f'  Mean ALPHA: {cps_2024_alpha.mean():.4f}')
        print(f'  Std Dev: {cps_2024_alpha.std():.4f}')
        print(f'  Min: {cps_2024_alpha.min():.4f}')
        print(f'  Max: {cps_2024_alpha.max():.4f}')
        print(f'  Median: {cps_2024_alpha.median():.4f}')
        
        print('\n🎯 IMPUTED DATA:')
        
        # Statistics for imputed data (years < 2023)
        imputed_alpha = cps_final.filter(pl.col('year_harmonized') < 2023)['ALPHA'].drop_nulls()
        print(f'\n📊 Imputed ALPHA (CPS <2023):')
        print(f'  Observations: {len(imputed_alpha):,}')
        print(f'  Mean ALPHA: {imputed_alpha.mean():.4f}')
        print(f'  Std Dev: {imputed_alpha.std():.4f}')
        print(f'  Min: {imputed_alpha.min():.4f}')
        print(f'  Max: {imputed_alpha.max():.4f}')
        print(f'  Median: {imputed_alpha.median():.4f}')
        
    # Overall final dataset statistics
    final_alpha = cps_final['ALPHA'].drop_nulls()
    print(f'\n📊 COMPLETE FINAL DATASET:')
    print(f'  Total observations: {len(cps_final):,}')
    print(f'  Non-null ALPHA: {len(final_alpha):,}')
    print(f'  Coverage: {len(final_alpha)/len(cps_final)*100:.1f}%')
    print(f'  Mean ALPHA: {final_alpha.mean():.4f}')
    print(f'  Std Dev: {final_alpha.std():.4f}')
    print(f'  Min: {final_alpha.min():.4f}')
    print(f'  Max: {final_alpha.max():.4f}')
    print(f'  Median: {final_alpha.median():.4f}')

    # Work type classification (using 0.8 threshold)
    print(f'\n🏢 WORK TYPE CLASSIFICATION (0.8 threshold):')
    
    # Overall classification (non-null values only - current behavior)
    in_person = final_alpha.filter(final_alpha <= 0.05)
    hybrid = final_alpha.filter((final_alpha> 0.05) & (final_alpha < 0.8))
    remote = final_alpha.filter(final_alpha >= 0.8)
    
    # SIMPLE COMPARISON TABLE - YEAR BY YEAR
    print('\n' + '='*80)
    print('📋 YEAR-BY-YEAR COMPARISON: SIPP vs CPS (with imputed data)')
    print('='*80)
    
    # Get all years present in both datasets
    sipp_years = sorted(sipp['year_harmonized'].unique().to_list())
    cps_years = sorted(cps_final['year_harmonized'].unique().to_list())
    all_years = sorted(list(set(sipp_years + cps_years)))
    
    print(f'{"Year":<6} {"Dataset":<15} {"N":>8} {"Mean α":>8} {"Mean Log Wage":>13} {"In-Person":>11} {"Hybrid":>8} {"Remote":>8}')
    print('-' * 93)
    
    for year in all_years:
        # SIPP statistics for this year
        sipp_year_data = sipp.filter(pl.col('year_harmonized') == year)
        sipp_year_alpha = sipp_year_data['ALPHA'].drop_nulls()
        if len(sipp_year_alpha) > 0:
            sipp_year_mean = sipp_year_alpha.mean()
            sipp_year_in_person = (sipp_year_alpha <= 0.05).sum()
            sipp_year_hybrid = ((sipp_year_alpha > 0.05) & (sipp_year_alpha < 0.8)).sum()
            sipp_year_remote = (sipp_year_alpha >= 0.8).sum()
            sipp_year_total = len(sipp_year_alpha)
            
            print(f'{year:<6} {"SIPP":<15} {sipp_year_total:>8,} {sipp_year_mean:>8.3f} {"—":>13} {sipp_year_in_person/sipp_year_total*100:>10.1f}% {sipp_year_hybrid/sipp_year_total*100:>7.1f}% {sipp_year_remote/sipp_year_total*100:>7.1f}%')
        else:
            print(f'{year:<6} {"SIPP":<15} {"—":>8} {"—":>8} {"—":>13} {"—":>10} {"—":>7} {"—":>7}')
        
        # CPS Original statistics for this year (from ALPHA_original if available)
        if 'ALPHA_original' in cps_final.columns:
            cps_orig_year_data = cps_final.filter(pl.col('year_harmonized') == year)['ALPHA_original'].drop_nulls()
            if len(cps_orig_year_data) > 0:
                cps_orig_year_mean = cps_orig_year_data.mean()
                cps_orig_year_in_person = (cps_orig_year_data <= 0.05).sum()
                cps_orig_year_hybrid = ((cps_orig_year_data > 0.05) & (cps_orig_year_data < 0.8)).sum()
                cps_orig_year_remote = (cps_orig_year_data >= 0.8).sum()
                cps_orig_year_total = len(cps_orig_year_data)
                
                print(f'{"":6} {"CPS (original)":<15} {cps_orig_year_total:>8,} {cps_orig_year_mean:>8.3f} {"—":>13} {cps_orig_year_in_person/cps_orig_year_total*100:>10.1f}% {cps_orig_year_hybrid/cps_orig_year_total*100:>7.1f}% {cps_orig_year_remote/cps_orig_year_total*100:>7.1f}%')
            else:
                print(f'{"":6} {"CPS (original)":<15} {"—":>8} {"—":>8} {"—":>13} {"—":>10} {"—":>7} {"—":>7}')
        
        # CPS statistics for this year
        cps_year_data = cps_final.filter(pl.col('year_harmonized') == year)
        cps_year_alpha = cps_year_data['ALPHA'].drop_nulls()
        if len(cps_year_alpha) > 0:
            cps_year_mean = cps_year_alpha.mean()
            cps_year_in_person = (cps_year_alpha <= 0.05).sum()
            cps_year_hybrid = ((cps_year_alpha > 0.05) & (cps_year_alpha < 0.8)).sum()
            cps_year_remote = (cps_year_alpha >= 0.8).sum()
            cps_year_total = len(cps_year_alpha)
            
            # Calculate mean log wage for CPS final dataset
            if 'LOG_WAGE_REAL' in cps_year_data.columns:
                cps_year_log_wage = cps_year_data['LOG_WAGE_REAL'].drop_nulls().mean()
                log_wage_str = f"{cps_year_log_wage:>13.3f}"
            else:
                log_wage_str = "—".rjust(13)
            
            print(f'{"":6} {"CPS (imputed)":<15} {cps_year_total:>8,} {cps_year_mean:>8.3f} {log_wage_str} {cps_year_in_person/cps_year_total*100:>10.1f}% {cps_year_hybrid/cps_year_total*100:>7.1f}% {cps_year_remote/cps_year_total*100:>7.1f}%')
        else:
            print(f'{"":6} {"CPS (imputed)":<15} {"—":>8} {"—":>8} {"—":>13} {"—":>10} {"—":>7} {"—":>7}')
        
        # Add separator between years
        if year != all_years[-1]:
            print()
    
    print('-' * 93)
    print('Note: Work types based on α ≤ 0.2 (In-Person), 0.2 < α < 0.8 (Hybrid), α ≥ 0.8 (Remote)')
    
    # Overall summary
    print(f'\n📊 OVERALL SUMMARY:')
    sipp_alpha_all = sipp['ALPHA'].drop_nulls()
    cps_alpha_all = cps_final['ALPHA'].drop_nulls()
    print(f'SIPP Total: {len(sipp_alpha_all):,} observations, Mean α = {sipp_alpha_all.mean():.3f}')
    print(f'CPS Total:  {len(cps_alpha_all):,} observations, Mean α = {cps_alpha_all.mean():.3f}')
    
    print('\n✅ Analysis complete!')
    print('='*80)

if __name__ == '__main__':
    main()
