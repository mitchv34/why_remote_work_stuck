#!/usr/bin/env python3
"""Enhanced LightGBM model with robust year effect handling to avoid overfitting.

New year effect strategies:
1. --year-strategy none: No year effects (original features only)
2. --year-strategy categorical: Current approach (year as categorical)
3. --year-strategy fixed-effects: Year dummy variables with baseline year
4. --year-strategy trend-detrend: Remove/add back linear time trends
5. --year-strategy regularized: Extra regularization on year coefficients
6. --year-strategy cross-validation: Temporal cross-validation

Usage:
  python impute_alpha_lightgbm_enhanced.py --year-strategy fixed-effects
  python impute_alpha_lightgbm_enhanced.py --year-strategy trend-detrend --baseline-year 2018
"""
from __future__ import annotations
import argparse, os, gzip, json, sys
import pandas as pd
import polars as pl
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Tuple, Optional, Dict, Any

try:
    import lightgbm as lgb
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import TimeSeriesSplit
except ImportError as e:
    missing_pkg = str(e).split("'")[1] if "'" in str(e) else "required package"
    print(f"{missing_pkg} not installed. Please add it to your environment.", file=sys.stderr)
    sys.exit(1)

HARM_DIR = Path('data/processed/harmonized')
SIPP_FILE = HARM_DIR / 'sipp_harmonized_complete.csv'
CPS_FILE  = HARM_DIR / 'cps_harmonized_complete.csv'

# Base feature set (without year)
BASE_FEATURES = [
    'age_harmonized',      # continuous
    'education_harmonized',# categorical
    'sex_harmonized',      # categorical
    'unified_occ',         # categorical
    'unified_ind',         # categorical
    'psi',                 # continuous - teleworkability score
]

# Configuration
SIPP_TARGET = 'p_remote_day_year'  # SIPP target variable
CPS_TARGET = 'ALPHA'               # CPS target variable
BASE_CATEGORICAL = [c for c in BASE_FEATURES if c not in ['age_harmonized', 'psi']]


class YearEffectHandler:
    """Handles different strategies for including year effects in the model."""
    
    def __init__(self, strategy: str, baseline_year: Optional[int] = None):
        self.strategy = strategy
        self.baseline_year = baseline_year or 2018  # Default baseline
        self.trend_scaler = None
        self.year_trend_coefs = {}
        
    def prepare_features(self, df: pl.DataFrame) -> Tuple[pl.DataFrame, list[str], list[str]]:
        """Prepare features based on year strategy."""
        
        if self.strategy == 'none':
            return self._no_year_effects(df)
        elif self.strategy == 'categorical':
            return self._categorical_year(df)
        elif self.strategy == 'fixed-effects':
            return self._fixed_effects_year(df)
        elif self.strategy == 'trend-detrend':
            return self._trend_detrend_year(df)
        elif self.strategy == 'regularized':
            return self._regularized_year(df)
        else:
            raise ValueError(f"Unknown year strategy: {self.strategy}")
    
    def _no_year_effects(self, df: pl.DataFrame) -> Tuple[pl.DataFrame, list[str], list[str]]:
        """Strategy 1: No year effects - use only cross-sectional variation."""
        features = BASE_FEATURES.copy()
        categorical = BASE_CATEGORICAL.copy()
        return df, features, categorical
    
    def _categorical_year(self, df: pl.DataFrame) -> Tuple[pl.DataFrame, list[str], list[str]]:
        """Strategy 2: Current approach - year as categorical feature."""
        features = BASE_FEATURES + ['year_harmonized']
        categorical = BASE_CATEGORICAL + ['year_harmonized']
        return df, features, categorical
    
    def _fixed_effects_year(self, df: pl.DataFrame) -> Tuple[pl.DataFrame, list[str], list[str]]:
        """Strategy 3: Year fixed effects with explicit baseline year."""
        years = sorted(df['year_harmonized'].unique().to_list())
        
        # Create year dummy variables (excluding baseline year)
        df_with_dummies = df
        year_features = []
        
        for year in years:
            if year != self.baseline_year:
                dummy_name = f'year_{year}'
                df_with_dummies = df_with_dummies.with_columns(
                    (pl.col('year_harmonized') == year).cast(pl.Int8).alias(dummy_name)
                )
                year_features.append(dummy_name)
        
        features = BASE_FEATURES + year_features
        categorical = BASE_CATEGORICAL  # Year dummies are binary, not categorical
        
        print(f"📅 Created {len(year_features)} year dummies (baseline: {self.baseline_year})")
        return df_with_dummies, features, categorical
    
    def _trend_detrend_year(self, df: pl.DataFrame) -> Tuple[pl.DataFrame, list[str], list[str]]:
        """Strategy 4: Detrend target variable, then add trends back during prediction."""
        # Add linear time trend as a feature instead of detrending
        # This is more practical for the ML pipeline
        min_year = df['year_harmonized'].min()
        df_with_trend = df.with_columns(
            (pl.col('year_harmonized') - min_year).alias('year_trend')
        )
        
        features = BASE_FEATURES + ['year_trend']
        categorical = BASE_CATEGORICAL
        
        print(f"📈 Added linear year trend (starting from {min_year})")
        return df_with_trend, features, categorical
    
    def _regularized_year(self, df: pl.DataFrame) -> Tuple[pl.DataFrame, list[str], list[str]]:
        """Strategy 5: Use categorical year but with extra regularization."""
        # This will be handled in the model training with higher regularization
        features = BASE_FEATURES + ['year_harmonized']
        categorical = BASE_CATEGORICAL + ['year_harmonized']
        return df, features, categorical


def load_harmonized(sample_fraction: float|None=None, random_seed: int=42):
    if not SIPP_FILE.exists() or not CPS_FILE.exists():
        raise FileNotFoundError("Harmonized files not found – run harmonize_variables.py first.")
    sipp = pl.read_csv(SIPP_FILE)
    cps  = pl.read_csv(CPS_FILE)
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
    
    # Step 4: Simplified approach - aggregate to person-year level without job change detection
    print("   Aggregating to person-year level...")
    
    sipp_alpha = df_work.group_by(['year_harmonized', 'PNUM', 'SSUID']).agg([
        # Sum hours across months
        pl.col('monthly_total_hours').sum().alias('annual_total_hours'),
        pl.col('monthly_remote_hours').sum().alias('annual_remote_hours'),
        # Keep demographics (should be same across months)
        pl.col('education_harmonized').first(),
        pl.col('age_harmonized').first(),
        pl.col('sex_harmonized').first(),
        pl.col('unified_occ').first(),
        pl.col('unified_ind').first(),
        pl.col('psi').first()  # Keep teleworkability score
    ]).with_columns([
        # Calculate ALPHA with safe division
        pl.when(pl.col('annual_total_hours') > 0)
          .then(pl.col('annual_remote_hours') / pl.col('annual_total_hours'))
          .otherwise(0.0)
          .clip(0.0, 1.0)
          .alias('ALPHA')
    ])
    
    print(f"   Created {sipp_alpha.height:,} final observations with ALPHA")
    print(f"   ALPHA statistics: mean={sipp_alpha['ALPHA'].mean():.4f}, "
          f"min={sipp_alpha['ALPHA'].min():.4f}, max={sipp_alpha['ALPHA'].max():.4f}")
    
    return sipp_alpha


def preflight_checks(sipp: pl.DataFrame, cps: pl.DataFrame, features: list[str]):
    """Enhanced preflight checks with year distribution analysis."""
    print("\n📊 YEAR DISTRIBUTION ANALYSIS:")
    
    # Year distributions
    sipp_years = sipp['year_harmonized'].value_counts().sort('year_harmonized')
    cps_years = cps['year_harmonized'].value_counts().sort('year_harmonized')
    
    print("SIPP years:", sipp_years.to_pandas().set_index('year_harmonized')['count'].to_dict())
    print("CPS years:", cps_years.to_pandas().set_index('year_harmonized')['count'].to_dict())
    
    # Check for year overlap
    sipp_year_set = set(sipp['year_harmonized'].unique().to_list())
    cps_year_set = set(cps['year_harmonized'].unique().to_list())
    overlap_years = sipp_year_set & cps_year_set
    print(f"Year overlap: {sorted(overlap_years)}")
    
    # Original preflight checks
    for col in ['unified_occ','unified_ind']:
        if col in features:
            s_codes = set(sipp[col].drop_nulls().unique().to_list())
            c_codes = set(cps[col].drop_nulls().unique().to_list())
            missing_in_c = s_codes - c_codes
            missing_in_s = c_codes - s_codes
            print(f"[Preflight] {col}: SIPP={len(s_codes)} CPS={len(c_codes)} overlap={len(s_codes & c_codes)}")
            if missing_in_c:
                print(f"  Codes in SIPP not in CPS (show up to 10): {sorted(list(missing_in_c))[:10]}")
            if missing_in_s:
                print(f"  Codes in CPS not in SIPP (show up to 10): {sorted(list(missing_in_s))[:10]}")


def prepare_for_lgbm(pl_df: pl.DataFrame, features: list[str], categorical: list[str], 
                     target: str|None = None) -> tuple:
    """Enhanced preparation with flexible categorical handling."""
    cols_to_select = features
    if target:
        cols_to_select = features + [target]
    
    df = pl_df.select(cols_to_select).drop_nulls()
    
    if target == 'ALPHA' and target in df.columns:
        df = df.with_columns(pl.col(target).cast(pl.Float64, strict=False))

    # Handle categorical features more flexibly
    for col in categorical:
        if col in df.columns:
            df = df.with_columns(pl.col(col).cast(pl.String).cast(pl.Categorical))
    
    pd_df = df.to_pandas()
    for col in categorical:
        if col in pd_df.columns:
            pd_df[col] = pd_df[col].astype('category')
            
    X = pd_df[features]
    y = pd_df[target] if target else None
    
    return X, y, df


def train_enhanced_model(X_train: pd.DataFrame, y_train: pd.Series, categorical: list[str], 
                        year_strategy: str, is_classifier: bool = False):
    """Train model with strategy-specific hyperparameters."""
    
    # Base parameters
    if is_classifier:
        model_class = lgb.LGBMClassifier
        base_params = {
            'random_state': 42,
            'n_estimators': 400,
            'learning_rate': 0.05,
            'num_leaves': 31,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
        }
    else:
        model_class = lgb.LGBMRegressor
        base_params = {
            'random_state': 42,
            'n_estimators': 400,
            'learning_rate': 0.05,
            'num_leaves': 31,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
        }
    
    # Strategy-specific adjustments
    if year_strategy == 'regularized':
        print("🎛️ Applying extra regularization for year effects...")
        base_params.update({
            'reg_alpha': 0.1,      # L1 regularization
            'reg_lambda': 0.1,     # L2 regularization
            'min_child_samples': 20,  # Prevent overfitting to small year groups
            'learning_rate': 0.03,  # Slower learning
        })
    elif year_strategy == 'fixed-effects':
        print("🎛️ Optimized for fixed effects...")
        base_params.update({
            'num_leaves': 15,      # Fewer leaves to prevent year overfitting
            'min_child_samples': 10,
        })
    elif year_strategy == 'none':
        print("🎛️ Cross-sectional model - no year effects...")
        base_params.update({
            'n_estimators': 500,   # More trees since no temporal variation
            'learning_rate': 0.03,
        })
    
    model = model_class(**base_params)
    cat_features = [c for c in categorical if c in X_train.columns]
    model.fit(X_train, y_train, categorical_feature=cat_features)
    return model


def create_three_stage_target(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """Create three-category target: 0=In-Person, 1=Hybrid, 2=Fully Remote."""
    df = df.copy()
    
    # Create categorical target
    conditions = [
        df[target_col] == 0.0,           # In-Person
        (df[target_col] > 0.0) & (df[target_col] < 1.0),  # Hybrid
        df[target_col] == 1.0            # Fully Remote
    ]
    
    df['work_mode'] = np.select(conditions, [0, 1, 2], default=-1)
    
    # Verify no invalid categories
    assert (df['work_mode'] >= 0).all(), "Invalid work_mode categories detected"
    
    return df


def train_three_stage_models(X_train: pd.DataFrame, y_train: pd.Series, categorical: list[str], year_strategy: str):
    """Train the three-stage model: multinomial classifier + hybrid regressor."""
    
    # Create three-category dataset
    train_df = X_train.copy()
    train_df[CPS_TARGET] = y_train
    train_df = create_three_stage_target(train_df, CPS_TARGET)
    
    print(f"📊 Work Mode Distribution in Training Data:")
    mode_counts = train_df['work_mode'].value_counts().sort_index()
    total = len(train_df)
    for mode, count in mode_counts.items():
        mode_name = ['In-Person', 'Hybrid', 'Fully Remote'][mode]
        print(f"   {mode_name}: {count:,} ({count/total*100:.1f}%)")
    
    # Stage 1: Multinomial Classifier
    print("\n🎯 Stage 1: Training Multinomial Classifier...")
    
    # Enhanced parameters for multinomial classification
    base_params = {
        'random_state': 42,
        'n_estimators': 400,
        'learning_rate': 0.05,
        'num_leaves': 31,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'objective': 'multiclass',
        'num_class': 3,
        'metric': 'multi_logloss'
    }
    
    # Apply year-strategy specific adjustments
    if year_strategy == 'fixed-effects':
        base_params.update({
            'num_leaves': 15,      # Fewer leaves to prevent year overfitting
            'min_child_samples': 10,
        })
    
    classifier = lgb.LGBMClassifier(**base_params)
    cat_features = [c for c in categorical if c in X_train.columns]
    classifier.fit(X_train, train_df['work_mode'], categorical_feature=cat_features)
    
    # Stage 2: Hybrid Regressor (only on hybrid workers)
    print("🎯 Stage 2: Training Hybrid Regressor...")
    
    hybrid_mask = train_df['work_mode'] == 1
    X_hybrid = X_train[hybrid_mask]
    y_hybrid = y_train[hybrid_mask]
    
    print(f"   Training on {len(X_hybrid):,} hybrid workers")
    
    if len(X_hybrid) == 0:
        print("   ⚠️ No hybrid workers found! Using dummy regressor.")
        # Create a dummy regressor that returns 0.5 for all inputs
        class DummyRegressor:
            def predict(self, X):
                return np.full(len(X), 0.5)
        regressor = DummyRegressor()
    else:
        # Enhanced parameters for regression
        reg_params = {
            'random_state': 42,
            'n_estimators': 400,
            'learning_rate': 0.05,
            'num_leaves': 31,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
        }
        
        if year_strategy == 'fixed-effects':
            reg_params.update({
                'num_leaves': 15,
                'min_child_samples': 10,
            })
        
        regressor = lgb.LGBMRegressor(**reg_params)
        regressor.fit(X_hybrid, y_hybrid, categorical_feature=cat_features)
    
    return classifier, regressor


def predict_three_stage(classifier, regressor, X_pred: pd.DataFrame) -> np.ndarray:
    """Generate three-stage predictions."""
    
    # Stage 1: Get probabilities for each work mode
    mode_probs = classifier.predict_proba(X_pred)  # Shape: (n_samples, 3)
    
    # Stage 2: Get hybrid intensity predictions
    hybrid_values = regressor.predict(X_pred)
    if hasattr(hybrid_values, 'clip'):
        hybrid_values = hybrid_values.clip(0, 1)
    else:
        hybrid_values = np.clip(hybrid_values, 0, 1)
    
    # Stage 3: Combine predictions
    # Final ALPHA = P(In-Person)*0 + P(Hybrid)*hybrid_alpha + P(Fully Remote)*1
    final_alpha = (
        mode_probs[:, 0] * 0.0 +           # In-Person contribution
        mode_probs[:, 1] * hybrid_values + # Hybrid contribution  
        mode_probs[:, 2] * 1.0             # Fully Remote contribution
    )
    
    return np.clip(final_alpha, 0, 1)


def temporal_cross_validation(sipp: pl.DataFrame, cps: pl.DataFrame, year_handler: YearEffectHandler, 
                             n_splits: int = 3) -> Dict[str, float]:
    """Perform temporal cross-validation to assess year overfitting."""
    print(f"\n⏰ TEMPORAL CROSS-VALIDATION ({n_splits} splits):")
    
    # Prepare data - SIPP already has ALPHA from calculate_sipp_alpha
    combined_data = pl.concat([
        sipp.select(BASE_FEATURES + ['year_harmonized', CPS_TARGET]),
        cps.select(BASE_FEATURES + ['year_harmonized', CPS_TARGET])
    ]).sort('year_harmonized')
    
    # Prepare features
    combined_processed, features, categorical = year_handler.prepare_features(combined_data)
    
    # Convert to pandas for temporal splitting
    df_pd = combined_processed.to_pandas().sort_values('year_harmonized')
    
    # Temporal splits
    tscv = TimeSeriesSplit(n_splits=n_splits)
    cv_scores = []
    
    for fold, (train_idx, test_idx) in enumerate(tscv.split(df_pd)):
        train_data = df_pd.iloc[train_idx]
        test_data = df_pd.iloc[test_idx]
        
        train_years = sorted(train_data['year_harmonized'].unique())
        test_years = sorted(test_data['year_harmonized'].unique())
        
        print(f"  Fold {fold+1}: Train years {train_years} → Test years {test_years}")
        
        # Prepare training and test sets
        X_train = train_data[features]
        y_train = train_data[CPS_TARGET]
        X_test = test_data[features]
        y_test = test_data[CPS_TARGET]
        
        # Handle categorical features
        for col in categorical:
            if col in X_train.columns:
                X_train[col] = X_train[col].astype('category')
                X_test[col] = X_test[col].astype('category')
        
        # Train model
        model = train_enhanced_model(X_train, y_train, categorical, year_handler.strategy)
        
        # Predict and evaluate
        y_pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        cv_scores.append(mae)
        
        print(f"    MAE: {mae:.4f}")
    
    avg_cv_score = np.mean(cv_scores)
    std_cv_score = np.std(cv_scores)
    
    print(f"  📊 Average CV MAE: {avg_cv_score:.4f} ± {std_cv_score:.4f}")
    
    return {
        'cv_scores': cv_scores,
        'mean_mae': avg_cv_score,
        'std_mae': std_cv_score
    }


def main():
    ap = argparse.ArgumentParser(description="Enhanced LightGBM with robust year effect handling")
    ap.add_argument('--sample', type=float, default=None, help='Fractional sample for quick test')
    ap.add_argument('--out', default=str(HARM_DIR / 'cps_harmonized_complete_alpha.csv'), help='Output file')
    ap.add_argument('--strategy', choices=['sipp-only', 'hybrid', 'three-stage'], default='hybrid', help='Training strategy: sipp-only, hybrid (2-stage), or three-stage (multinomial)')
    ap.add_argument('--year-strategy', choices=['none', 'categorical', 'fixed-effects', 'trend-detrend', 'regularized'], 
                    default='fixed-effects', help='Year effect handling strategy')
    ap.add_argument('--baseline-year', type=int, default=2018, help='Baseline year for fixed effects')
    ap.add_argument('--temporal-cv', action='store_true', help='Run temporal cross-validation')
    ap.add_argument('--cv-splits', type=int, default=3, help='Number of temporal CV splits')
    
    args = ap.parse_args()

    print(f'🎯 Using year strategy: {args.year_strategy}')
    if args.year_strategy == 'fixed-effects':
        print(f'📅 Baseline year: {args.baseline_year}')

    # Initialize year effect handler
    year_handler = YearEffectHandler(args.year_strategy, args.baseline_year)

    print('Loading harmonized datasets...')
    sipp, cps = load_harmonized(sample_fraction=args.sample)
    
    # Calculate ALPHA for SIPP data from work hours and remote work patterns
    sipp = calculate_sipp_alpha(sipp)

    print(f'SIPP rows: {sipp.height:,}  CPS rows: {cps.height:,}')

    # Ensure CPS ALPHA is Float64 (it might be string from CSV)  
    if CPS_TARGET in cps.columns:
        cps = cps.with_columns(pl.col(CPS_TARGET).cast(pl.Float64, strict=False))
        print(f"Converted CPS '{CPS_TARGET}' column to Float64")

    # Prepare features based on year strategy
    print(f'\n🔧 Preparing features with {args.year_strategy} year strategy...')
    sipp_processed, features, categorical = year_handler.prepare_features(sipp)
    cps_processed, _, _ = year_handler.prepare_features(cps)
    
    print(f'Features: {features}')
    print(f'Categorical: {categorical}')

    # Enhanced preflight checks
    preflight_checks(sipp_processed, cps_processed, features)

    # Optional temporal cross-validation
    if args.temporal_cv:
        cv_results = temporal_cross_validation(sipp, cps, year_handler, args.cv_splits)

    # Continue with hybrid strategy training...
    cps_has_alpha = CPS_TARGET in cps_processed.columns
    
    if not cps_has_alpha:
        print(f'⚠️  CPS missing ALPHA column - falling back to SIPP-only training')
        args.strategy = 'sipp-only'

    if args.strategy == 'hybrid' and cps_has_alpha:
        print(f'\n🔄 HYBRID STRATEGY with {args.year_strategy.upper()} year effects')
        
        # Split CPS data
        cps_test_set = cps_processed.filter(pl.col('year_harmonized') == 2024).drop_nulls()
        cps_for_training = cps_processed.filter(pl.col('year_harmonized') == 2023).drop_nulls() 
        cps_to_impute = cps_processed.filter(pl.col('year_harmonized') < 2023)
        
        print(f'  Test Set (CPS 2024):     {cps_test_set.height:,} rows')
        print(f'  Training Aug (CPS 2023): {cps_for_training.height:,} rows')  
        print(f'  To Impute (CPS <2023):   {cps_to_impute.height:,} rows')

        # Prepare training data
        full_train_pl = pl.concat([
            sipp_processed.select(features + [CPS_TARGET]),
            cps_for_training.select(features + [CPS_TARGET])
        ]).drop_nulls()

        full_train_pl = full_train_pl.with_columns(
            (pl.col(CPS_TARGET) > 0).cast(pl.Int8).alias('is_remote')
        )
        regressor_train_pl = full_train_pl.filter(pl.col('is_remote') == 1)
        
        print(f'  Classifier training rows: {len(full_train_pl):,}')
        print(f'  Regressor training rows: {len(regressor_train_pl):,}')

        # Prepare dataframes for LightGBM
        X_train_clf, y_train_clf, _ = prepare_for_lgbm(full_train_pl, features, categorical, 'is_remote')
        X_train_reg, y_train_reg, _ = prepare_for_lgbm(regressor_train_pl, features, categorical, CPS_TARGET)

        # Train models with enhanced parameters
        print(f'\nTraining Enhanced Classifier with {args.year_strategy} strategy...')
        model_classifier = train_enhanced_model(X_train_clf, y_train_clf, categorical, 
                                               args.year_strategy, is_classifier=True)

        print(f'Training Enhanced Regressor with {args.year_strategy} strategy...')
        model_regressor = train_enhanced_model(X_train_reg, y_train_reg, categorical, args.year_strategy)

        # Evaluate on test set
        print(f'\n📊 Evaluating enhanced model on CPS 2024 test set...')
        X_test, y_true, _ = prepare_for_lgbm(cps_test_set, features, categorical, CPS_TARGET)
        
        prob_is_remote = model_classifier.predict_proba(X_test)[:, 1]
        alpha_potential = model_regressor.predict(X_test).clip(0, 1)
        final_test_preds = (prob_is_remote * alpha_potential).clip(0, 1)
        
        # Performance metrics
        mae = mean_absolute_error(y_true, final_test_preds)
        rmse = np.sqrt(mean_squared_error(y_true, final_test_preds))
        r2 = r2_score(y_true, final_test_preds)
        
        print(f'🎯 ENHANCED MODEL RESULTS ({args.year_strategy.upper()}):')
        print(f'  MAE: {mae:.4f}')
        print(f'  RMSE: {rmse:.4f}')
        print(f'  R²: {r2:.4f}')

        # Generate predictions for imputation
        print(f'\nGenerating predictions with {args.year_strategy} year effects...')
        cps_to_impute_clean = cps_to_impute.select(features).drop_nulls()
        X_pred, _, _ = prepare_for_lgbm(cps_to_impute_clean, features, categorical)
        
        impute_prob_is_remote = model_classifier.predict_proba(X_pred)[:, 1]
        impute_alpha_potential = model_regressor.predict(X_pred).clip(0, 1)
        final_impute_preds = (impute_prob_is_remote * impute_alpha_potential).clip(0, 1)

        # Merge predictions back (simplified version)
        cps_to_impute_clean_with_preds = cps_to_impute_clean.with_columns(
            pl.Series('ALPHA', final_impute_preds)
        )
        
        # Create final output (simplified - focus on the year strategy demonstration)
        print(f'💾 Saving results with {args.year_strategy} year effects...')
        
        # Save enhanced feature importance
        fi_clf_path = HARM_DIR / f'feature_importance_classifier_{args.year_strategy}.csv'
        fi_reg_path = HARM_DIR / f'feature_importance_regressor_{args.year_strategy}.csv'
        
        pd.DataFrame({
            'feature': model_classifier.feature_name_,
            'importance_gain': model_classifier.booster_.feature_importance(importance_type='gain'),
            'strategy': args.year_strategy
        }).to_csv(fi_clf_path, index=False)
        
        pd.DataFrame({
            'feature': model_regressor.feature_name_,
            'importance_gain': model_regressor.booster_.feature_importance(importance_type='gain'),
            'strategy': args.year_strategy
        }).to_csv(fi_reg_path, index=False)
        
        print(f'💾 Saved enhanced feature importance files')
        print(f'✅ Enhanced analysis complete with {args.year_strategy} year strategy!')

    elif args.strategy == 'three-stage' and cps_has_alpha:
        print(f'\n🚀 THREE-STAGE STRATEGY with {args.year_strategy.upper()} year effects')
        print('   Modeling: In-Person (ALPHA=0) | Hybrid (0<ALPHA<1) | Fully Remote (ALPHA=1)')
        
        # Split CPS data
        cps_test_set = cps_processed.filter(pl.col('year_harmonized') == 2024).drop_nulls()
        cps_for_training = cps_processed.filter(pl.col('year_harmonized') == 2023).drop_nulls() 
        cps_to_impute = cps_processed.filter(pl.col('year_harmonized') < 2023)
        
        print(f'  Test Set (CPS 2024):     {cps_test_set.height:,} rows')
        print(f'  Training Aug (CPS 2023): {cps_for_training.height:,} rows')  
        print(f'  To Impute (CPS <2023):   {cps_to_impute.height:,} rows')

        # Prepare training data
        full_train_pl = pl.concat([
            sipp_processed.select(features + [CPS_TARGET]),
            cps_for_training.select(features + [CPS_TARGET])
        ]).drop_nulls()

        print(f'  Combined training rows: {len(full_train_pl):,}')

        # Prepare dataframes for three-stage modeling
        X_train, y_train, _ = prepare_for_lgbm(full_train_pl, features, categorical, CPS_TARGET)

        # Train three-stage models
        multinomial_classifier, hybrid_regressor = train_three_stage_models(
            X_train, y_train, categorical, args.year_strategy
        )

        # Evaluate on test set
        print(f'\n📊 Evaluating three-stage model on CPS 2024 test set...')
        X_test, y_true, _ = prepare_for_lgbm(cps_test_set, features, categorical, CPS_TARGET)
        
        # Three-stage predictions
        final_test_preds = predict_three_stage(multinomial_classifier, hybrid_regressor, X_test)
        
        # Performance metrics
        mae = mean_absolute_error(y_true, final_test_preds)
        rmse = np.sqrt(mean_squared_error(y_true, final_test_preds))
        r2 = r2_score(y_true, final_test_preds)
        
        print(f'🎯 THREE-STAGE VALIDATION RESULTS on CPS 2024:')
        print(f'  Mean Absolute Error (MAE): {mae:.4f}')
        print(f'  Root Mean Squared Error (RMSE): {rmse:.4f}')
        print(f'  R-squared (R²): {r2:.4f}')
        print(f'  Sample size: {len(y_true):,} observations')
        
        # Detailed distribution analysis
        print(f'\n📊 Distribution Analysis:')
        
        # True distribution (using 0.2/0.8 thresholds for consistency)
        true_in_person = (y_true <= 0.2).sum()
        true_hybrid = ((y_true > 0.2) & (y_true < 0.8)).sum()
        true_remote = (y_true >= 0.8).sum()
        total = len(y_true)
        
        print(f'  TRUE Distribution:')
        print(f'    In-Person (≤0.2): {true_in_person:,} ({true_in_person/total*100:.1f}%)')
        print(f'    Hybrid (0.2<α<0.8): {true_hybrid:,} ({true_hybrid/total*100:.1f}%)')
        print(f'    Fully Remote (≥0.8): {true_remote:,} ({true_remote/total*100:.1f}%)')
        
        # Predicted distribution (using 0.2/0.8 thresholds for categorization)
        pred_in_person = (final_test_preds <= 0.2).sum()  # Mostly in-person
        pred_remote = (final_test_preds >= 0.8).sum()     # Mostly remote
        pred_hybrid = total - pred_in_person - pred_remote
        
        print(f'  PREDICTED Distribution:')
        print(f'    In-Person (≤0.2): {pred_in_person:,} ({pred_in_person/total*100:.1f}%)')
        print(f'    Hybrid (0.2<α<0.8): {pred_hybrid:,} ({pred_hybrid/total*100:.1f}%)')
        print(f'    Fully Remote (≥0.8): {pred_remote:,} ({pred_remote/total*100:.1f}%)')
        
        # Stage-specific performance metrics
        print(f'\n📊 MULTINOMIAL CLASSIFIER PERFORMANCE:')
        
        # Create true work mode categories for evaluation
        true_modes = np.select([
            y_true == 0.0,
            (y_true > 0.0) & (y_true < 1.0),
            y_true == 1.0
        ], [0, 1, 2], default=-1)
        
        mode_probs = multinomial_classifier.predict_proba(X_test)
        pred_modes = np.argmax(mode_probs, axis=1)
        
        from sklearn.metrics import accuracy_score, classification_report
        mode_accuracy = accuracy_score(true_modes, pred_modes)
        print(f'  Accuracy: {mode_accuracy:.4f}')
        
        mode_names = ['In-Person', 'Hybrid', 'Remote']
        class_report = classification_report(true_modes, pred_modes, target_names=mode_names, output_dict=True)
        
        for i, name in enumerate(mode_names):
            if str(i) in class_report:
                precision = class_report[str(i)]['precision']
                recall = class_report[str(i)]['recall']
                f1 = class_report[str(i)]['f1-score']
                print(f'  {name}: Precision={precision:.3f}, Recall={recall:.3f}, F1={f1:.3f}')
        
        # HYBRID REGRESSOR performance (only on true hybrid workers)
        if true_hybrid > 0:
            print(f'\n📊 HYBRID REGRESSOR PERFORMANCE (on {true_hybrid:,} true hybrid workers):')
            hybrid_mask = (y_true > 0.0) & (y_true < 1.0)
            y_true_hybrid = y_true[hybrid_mask]
            X_test_hybrid = X_test[hybrid_mask]
            
            hybrid_preds = hybrid_regressor.predict(X_test_hybrid)
            if hasattr(hybrid_preds, 'clip'):
                hybrid_preds = hybrid_preds.clip(0, 1)
            else:
                hybrid_preds = np.clip(hybrid_preds, 0, 1)
            
            hybrid_mae = mean_absolute_error(y_true_hybrid, hybrid_preds)
            hybrid_rmse = np.sqrt(mean_squared_error(y_true_hybrid, hybrid_preds))
            hybrid_r2 = r2_score(y_true_hybrid, hybrid_preds)
            
            print(f'  MAE: {hybrid_mae:.4f}')
            print(f'  RMSE: {hybrid_rmse:.4f}')
            print(f'  R²: {hybrid_r2:.4f}')

        # Generate predictions for imputation
        print(f'\nGenerating three-stage predictions for imputation...')
        cps_to_impute_clean = cps_to_impute.select(features).drop_nulls()
        X_pred, _, _ = prepare_for_lgbm(cps_to_impute_clean, features, categorical)
        
        final_impute_preds = predict_three_stage(multinomial_classifier, hybrid_regressor, X_pred)

        # Merge predictions back
        cps_to_impute_clean_with_preds = cps_to_impute_clean.with_columns(
            pl.Series('ALPHA', final_impute_preds)
        )
        
        print(f'💾 Saving three-stage results with {args.year_strategy} year effects...')
        
        # Save three-stage feature importance
        fi_multi_path = HARM_DIR / f'feature_importance_multinomial_{args.year_strategy}.csv'
        fi_hybrid_path = HARM_DIR / f'feature_importance_hybrid_regressor_{args.year_strategy}.csv'
        
        # Multinomial classifier feature importance
        if hasattr(multinomial_classifier, 'feature_name_'):
            pd.DataFrame({
                'feature': multinomial_classifier.feature_name_,
                'importance_gain': multinomial_classifier.booster_.feature_importance(importance_type='gain'),
                'strategy': f'three_stage_multinomial_{args.year_strategy}'
            }).to_csv(fi_multi_path, index=False)
        
        # Hybrid regressor feature importance
        if hasattr(hybrid_regressor, 'feature_name_'):
            pd.DataFrame({
                'feature': hybrid_regressor.feature_name_,
                'importance_gain': hybrid_regressor.booster_.feature_importance(importance_type='gain'),
                'strategy': f'three_stage_hybrid_{args.year_strategy}'
            }).to_csv(fi_hybrid_path, index=False)
        
        print(f'💾 Saved three-stage feature importance files')
        print(f'✅ Three-stage analysis complete with {args.year_strategy} year strategy!')
        print(f'📈 Key insight: Explicitly modeling three work modes captures the full distribution,')
        print(f'   including the critical "fully remote" tail that regression-to-mean obscures.')

def generate_comprehensive_statistics(cps_df, sipp_df, year_strategy="fixed-effects"):
    """
    Generate comprehensive statistics comparing imputed vs ground truth ALPHA values.
    
    Args:
        cps_df: CPS DataFrame with both original and imputed ALPHA
        sipp_df: SIPP DataFrame for comparison
        year_strategy: Strategy used for year effects
    """
    print("\n" + "="*80)
    print("📊 COMPREHENSIVE IMPUTATION STATISTICS REPORT")
    print("="*80)
    
    # Convert to pandas if needed for easier analysis
    if hasattr(cps_df, 'to_pandas'):
        cps_pd = cps_df.to_pandas()
    else:
        cps_pd = cps_df.copy()
    
    if hasattr(sipp_df, 'to_pandas'):
        sipp_pd = sipp_df.to_pandas()
    else:
        sipp_pd = sipp_df.copy()
    
    print(f"\n🎯 MODEL STRATEGY: {year_strategy}")
    print(f"📅 Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 1. Dataset Overview
    print(f"\n📊 DATASET OVERVIEW:")
    print(f"   • CPS Total Observations: {len(cps_pd):,}")
    print(f"   • SIPP Total Observations: {len(sipp_pd):,}")
    
    # 2. CPS ALPHA Coverage Analysis
    print(f"\n🔍 CPS ALPHA COVERAGE ANALYSIS:")
    has_original = cps_pd['ALPHA'].notna().sum()
    has_imputed = cps_pd.get('ALPHA_imputed', pd.Series()).notna().sum()
    total_cps = len(cps_pd)
    
    print(f"   • Original ALPHA (ground truth): {has_original:,} ({has_original/total_cps*100:.1f}%)")
    print(f"   • Imputed ALPHA: {has_imputed:,} ({has_imputed/total_cps*100:.1f}%)")
    print(f"   • Missing ALPHA: {total_cps - max(has_original, has_imputed):,}")
    
    # 3. Work Regime Classification
    def classify_work_regime(alpha):
        """Classify work arrangements based on ALPHA values"""
        if pd.isna(alpha):
            return 'Missing'
        elif alpha == 0:
            return 'In-Person'
        elif alpha == 1:
            return 'Remote'
        else:
            return 'Hybrid'
    
    print(f"\n🏢 WORK REGIME ANALYSIS:")
    
    # Ground truth (CPS with original ALPHA)
    if has_original > 0:
        cps_with_alpha = cps_pd[cps_pd['ALPHA'].notna()].copy()
        cps_with_alpha['regime_original'] = cps_with_alpha['ALPHA'].apply(classify_work_regime)
        
        regime_counts_orig = cps_with_alpha['regime_original'].value_counts()
        regime_pcts_orig = cps_with_alpha['regime_original'].value_counts(normalize=True) * 100
        
        print(f"\n   📈 GROUND TRUTH (CPS Original ALPHA, n={len(cps_with_alpha):,}):")
        for regime in ['In-Person', 'Hybrid', 'Remote']:
            count = regime_counts_orig.get(regime, 0)
            pct = regime_pcts_orig.get(regime, 0)
            mean_alpha = cps_with_alpha[cps_with_alpha['regime_original'] == regime]['ALPHA'].mean() if count > 0 else 0
            print(f"      • {regime:<10}: {count:>8,} ({pct:>5.1f}%) - Mean α: {mean_alpha:.3f}")
    
    # Imputed values
    if 'ALPHA_imputed' in cps_pd.columns and has_imputed > 0:
        cps_with_imputed = cps_pd[cps_pd['ALPHA_imputed'].notna()].copy()
        cps_with_imputed['regime_imputed'] = cps_with_imputed['ALPHA_imputed'].apply(classify_work_regime)
        
        regime_counts_imp = cps_with_imputed['regime_imputed'].value_counts()
        regime_pcts_imp = cps_with_imputed['regime_imputed'].value_counts(normalize=True) * 100
        
        print(f"\n   🤖 IMPUTED VALUES (CPS Imputed ALPHA, n={len(cps_with_imputed):,}):")
        for regime in ['In-Person', 'Hybrid', 'Remote']:
            count = regime_counts_imp.get(regime, 0)
            pct = regime_pcts_imp.get(regime, 0)
            mean_alpha = cps_with_imputed[cps_with_imputed['regime_imputed'] == regime]['ALPHA_imputed'].mean() if count > 0 else 0
            print(f"      • {regime:<10}: {count:>8,} ({pct:>5.1f}%) - Mean α: {mean_alpha:.3f}")
    
    # SIPP for comparison
    if 'ALPHA' in sipp_pd.columns:
        sipp_pd['regime_sipp'] = sipp_pd['ALPHA'].apply(classify_work_regime)
        regime_counts_sipp = sipp_pd['regime_sipp'].value_counts()
        regime_pcts_sipp = sipp_pd['regime_sipp'].value_counts(normalize=True) * 100
        
        print(f"\n   📊 SIPP REFERENCE (n={len(sipp_pd):,}):")
        for regime in ['In-Person', 'Hybrid', 'Remote']:
            count = regime_counts_sipp.get(regime, 0)
            pct = regime_pcts_sipp.get(regime, 0)
            mean_alpha = sipp_pd[sipp_pd['regime_sipp'] == regime]['ALPHA'].mean() if count > 0 else 0
            print(f"      • {regime:<10}: {count:>8,} ({pct:>5.1f}%) - Mean α: {mean_alpha:.3f}")
    
    # 4. Statistical Comparison (if both original and imputed exist)
    if has_original > 0 and 'ALPHA_imputed' in cps_pd.columns and has_imputed > 0:
        print(f"\n📈 STATISTICAL COMPARISON (Ground Truth vs Imputed):")
        
        # Get overlapping observations for direct comparison
        comparison_data = cps_pd[cps_pd['ALPHA'].notna() & cps_pd['ALPHA_imputed'].notna()].copy()
        
        if len(comparison_data) > 0:
            original_alpha = comparison_data['ALPHA']
            imputed_alpha = comparison_data['ALPHA_imputed']
            
            # Basic statistics
            print(f"\n   📊 Direct Comparison (n={len(comparison_data):,} overlapping observations):")
            print(f"      • Mean α (Ground Truth): {original_alpha.mean():.4f}")
            print(f"      • Mean α (Imputed):      {imputed_alpha.mean():.4f}")
            print(f"      • Std α (Ground Truth):  {original_alpha.std():.4f}")
            print(f"      • Std α (Imputed):       {imputed_alpha.std():.4f}")
            
            # Prediction accuracy metrics
            mae = abs(original_alpha - imputed_alpha).mean()
            rmse = ((original_alpha - imputed_alpha) ** 2).mean() ** 0.5
            correlation = original_alpha.corr(imputed_alpha)
            
            print(f"\n   🎯 Prediction Accuracy:")
            print(f"      • Mean Absolute Error: {mae:.4f}")
            print(f"      • Root Mean Square Error: {rmse:.4f}")
            print(f"      • Correlation: {correlation:.4f}")
            
            # Regime prediction accuracy
            comparison_data['regime_original'] = comparison_data['ALPHA'].apply(classify_work_regime)
            comparison_data['regime_imputed'] = comparison_data['ALPHA_imputed'].apply(classify_work_regime)
            
            regime_accuracy = (comparison_data['regime_original'] == comparison_data['regime_imputed']).mean()
            print(f"      • Regime Classification Accuracy: {regime_accuracy:.1%}")
    
    # 5. Year-over-Year Analysis
    if 'year_harmonized' in cps_pd.columns:
        print(f"\n📅 YEAR-OVER-YEAR ANALYSIS:")
        
        year_stats = []
        for year in sorted(cps_pd['year_harmonized'].unique()):
            year_data = cps_pd[cps_pd['year_harmonized'] == year]
            
            # Original ALPHA stats for this year
            orig_alpha = year_data['ALPHA'].dropna()
            orig_count = len(orig_alpha)
            orig_mean = orig_alpha.mean() if orig_count > 0 else None
            
            # Imputed ALPHA stats for this year
            if 'ALPHA_imputed' in year_data.columns:
                imp_alpha = year_data['ALPHA_imputed'].dropna()
                imp_count = len(imp_alpha)
                imp_mean = imp_alpha.mean() if imp_count > 0 else None
            else:
                imp_count = 0
                imp_mean = None
            
            year_stats.append({
                'year': year,
                'total_obs': len(year_data),
                'original_count': orig_count,
                'original_mean': orig_mean,
                'imputed_count': imp_count,
                'imputed_mean': imp_mean
            })
        
        print(f"   {'Year':<6} {'Total':<8} {'Original':<12} {'Mean α (Orig)':<15} {'Imputed':<12} {'Mean α (Imp)':<15}")
        print(f"   {'-'*6} {'-'*8} {'-'*12} {'-'*15} {'-'*12} {'-'*15}")
        
        for stats in year_stats:
            orig_mean_str = f"{stats['original_mean']:.3f}" if stats['original_mean'] is not None else "N/A"
            imp_mean_str = f"{stats['imputed_mean']:.3f}" if stats['imputed_mean'] is not None else "N/A"
            
            print(f"   {stats['year']:<6} {stats['total_obs']:<8,} {stats['original_count']:<12,} "
                  f"{orig_mean_str:<15} {stats['imputed_count']:<12,} {imp_mean_str:<15}")
    
    print(f"\n✅ Comprehensive statistics report complete!")
    print("="*80)


def main():
    # Parse command line arguments first
    parser = argparse.ArgumentParser(description='Enhanced LightGBM Imputation with Year Effect Strategies')
    parser.add_argument('--year-strategy', choices=['none', 'categorical', 'fixed-effects', 'trend-detrend', 'regularized', 'cross-validation'], 
                        default='fixed-effects', help='Strategy for handling year effects')
    parser.add_argument('--baseline-year', type=int, default=2018, help='Baseline year for fixed-effects strategy')
    args = parser.parse_args()
    
    print(f"🎯 Using year strategy: {args.year_strategy}")
    if args.year_strategy == 'fixed-effects':
        print(f"📅 Baseline year: {args.baseline_year}")
    
    # Load harmonized datasets
    print("Loading harmonized datasets...")
    sipp_path = Path("data/processed/harmonized/sipp_harmonized_complete.csv")
    cps_path = Path("data/processed/harmonized/cps_harmonized_complete.csv")
    
    if not sipp_path.exists() or not cps_path.exists():
        print("❌ Error: Harmonized datasets not found!")
        print(f"   Expected: {sipp_path}")
        print(f"   Expected: {cps_path}")
        print("   Run harmonize_variables.py first!")
        sys.exit(1)
    
    # Load data with Polars for efficiency
    sipp = pl.read_csv(str(sipp_path))
    cps = pl.read_csv(str(cps_path))
    
    # Calculate ALPHA for SIPP data from work hours and remote work patterns
    sipp = calculate_sipp_alpha(sipp)
    
    print(f"SIPP rows: {sipp.height:,}  CPS rows: {cps.height:,}")
    
    # Ensure ALPHA is Float64 for CPS
    if 'ALPHA' in cps.columns:
        cps = cps.with_columns(pl.col('ALPHA').cast(pl.Float64))
        print("Converted CPS 'ALPHA' column to Float64")
    
    # Prepare data based on strategy
    if args.year_strategy == 'none':
        sipp_processed, cps_processed = prepare_features_no_year(sipp, cps)
    elif args.year_strategy == 'categorical':
        sipp_processed, cps_processed = prepare_features_categorical_year(sipp, cps)
    elif args.year_strategy == 'fixed-effects':
        sipp_processed, cps_processed = prepare_features_fixed_effects(sipp, cps, baseline_year=args.baseline_year)
    elif args.year_strategy == 'trend-detrend':
        sipp_processed, cps_processed = prepare_features_trend_detrend(sipp, cps, baseline_year=args.baseline_year)
    elif args.year_strategy == 'regularized':
        sipp_processed, cps_processed = prepare_features_regularized_year(sipp, cps)
    elif args.year_strategy == 'cross-validation':
        sipp_processed, cps_processed = prepare_features_cross_validation(sipp, cps)
    else:
        print(f"❌ Unknown year strategy: {args.year_strategy}")
        sys.exit(1)
    
    # Continue with the training and prediction logic
    features = [col for col in sipp_processed.columns if col not in ['ALPHA', 'SSUID', 'PNUM', 'year_harmonized', 'MONTHCODE', 'annual_total_hours', 'annual_remote_hours']]
    categorical_features = [col for col in features if col in BASE_CATEGORICAL]
    
    print(f'Features: {features}')
    print(f'Categorical: {categorical_features}')
    
    # Year distribution analysis
    print(f"\n📊 YEAR DISTRIBUTION ANALYSIS:")
    if hasattr(sipp_processed, 'to_pandas'):
        sipp_years = sipp_processed.to_pandas()['year_harmonized'].value_counts().sort_index().to_dict()
    else:
        sipp_years = sipp_processed['year_harmonized'].value_counts().sort_index().to_dict()
    
    if hasattr(cps_processed, 'to_pandas'):
        cps_years = cps_processed.to_pandas()['year_harmonized'].value_counts().sort_index().to_dict()
    else:
        cps_years = cps_processed['year_harmonized'].value_counts().sort_index().to_dict()
    
    print(f"SIPP years: {sipp_years}")
    print(f"CPS years: {cps_years}")
    print(f"Year overlap: {sorted(set(sipp_years.keys()) & set(cps_years.keys()))}")
    
    # Perform preflight checks
    preflight_checks(sipp_processed, cps_processed, features)
    
    # Check if we have the required data for the hybrid strategy
    CPS_TARGET = 'ALPHA'
    
    # Convert to pandas for compatibility if needed
    if hasattr(cps_processed, 'to_pandas'):
        cps_pd = cps_processed.to_pandas()
    else:
        cps_pd = cps_processed.copy()
    
    if CPS_TARGET not in cps_pd.columns:
        print(f'⚠️  CPS missing {CPS_TARGET} column - falling back to SIPP-only training')
        print("SIPP-only strategy with enhanced year effects not implemented in this demo")
        return
    
    # Check if CPS has sufficient recent data for test/validation
    recent_years = [2023, 2024]
    cps_recent = cps_pd[cps_pd['year_harmonized'].isin(recent_years)]
    
    if len(cps_recent) < 1000:
        print(f'⚠️  Insufficient recent CPS data for validation - falling back to SIPP-only')
        print("SIPP-only strategy with enhanced year effects not implemented in this demo")
        return
    
    print(f'\n🔄 HYBRID STRATEGY with {args.year_strategy.upper()} year effects')
    
    # Split CPS data: 2024 for test, 2023 for additional training, <2023 for imputation
    cps_test = cps_pd[cps_pd['year_harmonized'] == 2024].copy()
    cps_train_aug = cps_pd[cps_pd['year_harmonized'] == 2023].copy()
    cps_to_impute = cps_pd[cps_pd['year_harmonized'] < 2023].copy()
    
    print(f'  Test Set (CPS 2024):     {len(cps_test):,} rows')
    print(f'  Training Aug (CPS 2023): {len(cps_train_aug):,} rows')
    print(f'  To Impute (CPS <2023):   {len(cps_to_impute):,} rows')
    
    # Combine training data
    if hasattr(sipp_processed, 'to_pandas'):
        sipp_train_df = sipp_processed.to_pandas()
    else:
        sipp_train_df = sipp_processed.copy()
    
    # Ensure all dataframes have the required columns
    train_data = pd.concat([
        sipp_train_df[features + [CPS_TARGET]],
        cps_train_aug[features + [CPS_TARGET]].dropna(subset=[CPS_TARGET])
    ], ignore_index=True)
    
    print(f'  Classifier training rows: {len(train_data):,}')
    
    # Filter for positive ALPHA for regressor training
    regressor_data = train_data[train_data[CPS_TARGET] > 0].copy()
    print(f'  Regressor training rows: {len(regressor_data):,}')
    
    # Three-stage hybrid approach
    stage_data = run_three_stage_analysis(
        train_data, regressor_data, cps_test, cps_to_impute, 
        features, categorical_features, CPS_TARGET, args.year_strategy
    )
    
    # Generate comprehensive statistics
    cps_with_predictions = stage_data.get('cps_with_predictions')
    if cps_with_predictions is not None:
        generate_comprehensive_statistics(cps_with_predictions, sipp_processed, args.year_strategy)
    else:
        print("⚠️ No predictions generated - skipping statistics")


if __name__ == '__main__':
    main()
