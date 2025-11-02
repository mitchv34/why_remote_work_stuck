#!/usr/bin/env python3
"""
Impute ALPHA for CPS using real characteristics (no broad groups), trained on SIPP person-months.

Data inputs:
- data/clean/sipp/sipp_pm.csv           (from sipp_process.py)
- data/clean/cps/cps_2018_2024.csv      (from ipums_process.py)

Features (real characteristics):
- OCCSOC (7-char SOC), INDNAICS (full NAICS string), EDUC, AGE, SEX, YEAR, psi
Target:
- SIPP: p_remote (p_remote person-month); aggregated to person-year worker-level ALPHA proxy
- CPS: ALPHA (post-2022 ground truth). We'll train on SIPP and optionally calibrate on CPS 2023.

Output:
- data/clean/cps/cps_alpha_imputed_realchars.csv

Notes:
- Uses LightGBM with categorical features (OCCSOC, INDNAICS, EDUC, SEX, YEAR).
- Keeps AGE and psi as continuous.
- Only filters nulls for required columns to avoid dropping mass unnecessarily.
"""
from __future__ import annotations

import sys
from pathlib import Path
import polars as pl
import pandas as pd
import numpy as np

try:
    import lightgbm as lgb
except ImportError:
    print("lightgbm is required. pip install lightgbm", file=sys.stderr)
    raise

REPO = Path(__file__).resolve().parents[2]
SIPP_PM = REPO / "data/clean/sipp/sipp_pm.csv"
CPS_F   = REPO / "data/clean/cps/cps_2018_2024.csv"
OUT_F   = REPO / "data/clean/cps/cps_alpha_imputed_realchars.csv"
RESULTS_OUT = REPO / "results/alpha_imputation_yearly_summary_realchars.csv"

FEATURES = [
    "OCCSOC",        # categorical (7-char)
    "INDNAICS",      # categorical (string)
    "EDUC",          # unified: CPS EDUC, SIPP EEDUC -> EDUC
    "SEX",           # unified: CPS SEX, SIPP ESEX -> SEX
    "YEAR",          # categorical (CPS YEAR; SIPP derive from SPANEL if available?)
    "AGE",           # unified: CPS AGE, SIPP TAGE -> AGE
    "psi",           # continuous teleworkability from OCCSOC
]
TARGET_SIPP = "p_remote"     # from SIPP person-month
TARGET_CPS  = "ALPHA"        # CPS post-2022

CAT_FEATURES = [c for c in ["OCCSOC","INDNAICS","EDUC","SEX","YEAR"] if c in FEATURES]


def _ensure_columns(df: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return df


def load_inputs(sample: float|None=None, seed: int=42) -> tuple[pl.DataFrame, pl.DataFrame]:
    # Force likely mixed-type columns to strings to avoid CSV parse failures (e.g., NAICS like "44-45")
    sipp = pl.read_csv(
        str(SIPP_PM),
        infer_schema_length=10000,
        dtypes={
            "IND_MAPPED": pl.Utf8,
            "INDNAICS": pl.Utf8,
            "OCCSOC": pl.Utf8,
        },
    )
    cps  = pl.read_csv(
        str(CPS_F),
        infer_schema_length=10000,
        dtypes={
            "IND_MAPPED": pl.Utf8,
            "INDNAICS": pl.Utf8,
            "OCCSOC": pl.Utf8,
        },
    )

    # Keep only columns we need
    # Harmonize SIPP column names to CPS-style where needed
    sipp = sipp.with_columns([
        pl.col("EEDUC").alias("EDUC") if "EEDUC" in sipp.columns else pl.lit(None).alias("EDUC"),
        pl.col("ESEX").alias("SEX") if "ESEX" in sipp.columns else pl.lit(None).alias("SEX"),
        pl.col("TAGE").alias("AGE") if "TAGE" in sipp.columns else pl.lit(None).alias("AGE"),
    ])
    # YEAR: SIPP person-months may not have YEAR; try to infer from SPANEL if present; else set null
    if "YEAR" not in sipp.columns:
        if "SPANEL" in sipp.columns:
            sipp = sipp.with_columns(pl.col("SPANEL").alias("YEAR"))
        else:
            sipp = sipp.with_columns(pl.lit(None).alias("YEAR"))

    s_cols = [c for c in FEATURES + [TARGET_SIPP, "SSUID","PNUM"] if c in sipp.columns]
    # Keep ALL CPS columns (pass-through for plotting). We'll add aliases later if needed.
    sipp = sipp.select(s_cols)

    # Basic typing
    for col in ["OCCSOC","INDNAICS"]:
        if col in sipp.columns:
            sipp = sipp.with_columns(pl.col(col).cast(pl.Utf8))
        if col in cps.columns:
            cps = cps.with_columns(pl.col(col).cast(pl.Utf8))
    # Common integer-like ids/categories
    for col in ["EDUC","SEX","YEAR","STATEFIP","RACE"]:
        if col in sipp.columns:
            sipp = sipp.with_columns(pl.col(col).cast(pl.Int32, strict=False))
        if col in cps.columns:
            cps = cps.with_columns(pl.col(col).cast(pl.Int32, strict=False))
    # Common float-like measures
    for col in ["AGE","psi", TARGET_SIPP, TARGET_CPS, "WTFINL", "LOG_WAGE_REAL",
                "TELEWORKABLE_OCSSOC_detailed", "TELEWORKABLE_OCSSOC_broad", "TELEWORKABLE_OCSSOC_minor"]:
        if col in sipp.columns:
            sipp = sipp.with_columns(pl.col(col).cast(pl.Float64, strict=False))
        if col in cps.columns:
            cps = cps.with_columns(pl.col(col).cast(pl.Float64, strict=False))
    # Ensure some string-like pass-throughs
    for col in ["IND_MAPPED","IND","OCC_SOC","EDUCATION_HARMONIZED"]:
        if col in cps.columns:
            cps = cps.with_columns(pl.col(col).cast(pl.Utf8, strict=False))

    if sample and 0 < sample < 1:
        sipp = sipp.sample(fraction=sample, seed=seed)
        cps  = cps.sample(fraction=sample, seed=seed)

    return sipp, cps


def prepare_frames(sipp: pl.DataFrame, cps: pl.DataFrame):
    # Filter SIPP rows with required fields present
    req = FEATURES + [TARGET_SIPP]
    s_train = sipp
    for col in req:
        if col in s_train.columns:
            s_train = s_train.filter(pl.col(col).is_not_null())

    # CPS rows with all feature values present for prediction; keep row index for alignment
    cps_idx = cps.with_row_index("__rid")
    exprs = [pl.col(col).is_not_null() for col in FEATURES if col in cps.columns]
    mask = None
    for e in exprs:
        mask = e if mask is None else (mask & e)
    c_pred = cps_idx if mask is None else cps_idx.filter(mask)

    # CPS rows with observed ALPHA for validation
    c_train = cps.filter(pl.col(TARGET_CPS).is_not_null()) if TARGET_CPS in cps.columns else pl.DataFrame()

    # Build pandas frames with categoricals
    def to_pd(df: pl.DataFrame, include_targets: bool = True) -> pd.DataFrame:
        cols = FEATURES.copy()
        if include_targets:
            if TARGET_SIPP in df.columns:
                cols.append(TARGET_SIPP)
            if TARGET_CPS in df.columns:
                cols.append(TARGET_CPS)
        pdf = df.select(cols).to_pandas()
        for c in CAT_FEATURES:
            if c in pdf.columns:
                pdf[c] = pdf[c].astype("category")
        return pdf

    s_pd = to_pd(s_train)
    c_pred_pd = to_pd(c_pred, include_targets=False)
    c_train_pd = to_pd(c_train) if c_train.height > 0 else None

    return s_pd, c_pred_pd, c_train_pd, cps_idx, c_pred


def train_lgbm_regressor(X: pd.DataFrame, y: pd.Series) -> lgb.LGBMRegressor:
    model = lgb.LGBMRegressor(
        random_state=42,
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=63,
        subsample=0.8,
        colsample_bytree=0.8,
    )
    cat_features = [c for c in CAT_FEATURES if c in X.columns]
    model.fit(X, y, categorical_feature=cat_features)
    return model


def _compute_yearly_summary(
    df: pl.DataFrame,
    alpha_col: str,
    year_col: str,
    weight_col: str | None,
    src_label: str,
) -> pl.DataFrame:
    cols = [c for c in [alpha_col, year_col] if c in df.columns]
    if weight_col and weight_col in df.columns:
        cols.append(weight_col)
    base = df.select(cols).drop_nulls([alpha_col, year_col])
    if weight_col is None or weight_col not in base.columns:
        base = base.with_columns(pl.lit(1.0).alias("__w"))
        wcol = "__w"
    else:
        wcol = weight_col

    base = base.with_columns([
        pl.when(pl.col(alpha_col) <= 0.2).then(pl.col(wcol)).otherwise(0.0).alias("w_inperson"),
        pl.when((pl.col(alpha_col) > 0.2) & (pl.col(alpha_col) < 0.8)).then(pl.col(wcol)).otherwise(0.0).alias("w_hybrid"),
        pl.when(pl.col(alpha_col) >= 0.8).then(pl.col(wcol)).otherwise(0.0).alias("w_remote"),
        (pl.col(alpha_col) * pl.col(wcol)).alias("w_alpha"),
    ])

    agg = (
        base.group_by(year_col)
        .agg([
            pl.col(wcol).sum().alias("w_sum"),
            pl.col("w_inperson").sum().alias("w_inperson_sum"),
            pl.col("w_hybrid").sum().alias("w_hybrid_sum"),
            pl.col("w_remote").sum().alias("w_remote_sum"),
            pl.col("w_alpha").sum().alias("w_alpha_sum"),
        ])
        .with_columns([
            (pl.col("w_alpha_sum") / pl.col("w_sum")).alias(f"mean_alpha_{src_label}"),
            (pl.col("w_inperson_sum") / pl.col("w_sum")).alias(f"share_inperson_{src_label}"),
            (pl.col("w_hybrid_sum") / pl.col("w_sum")).alias(f"share_hybrid_{src_label}"),
            (pl.col("w_remote_sum") / pl.col("w_sum")).alias(f"share_remote_{src_label}"),
        ])
        .select([
            pl.col(year_col).alias("YEAR"),
            f"mean_alpha_{src_label}",
            f"share_inperson_{src_label}",
            f"share_hybrid_{src_label}",
            f"share_remote_{src_label}",
        ])
        .sort("YEAR")
    )
    return agg

def run(sample: float|None=None) -> Path:
    sipp, cps = load_inputs(sample)

    # Prepare frames
    s_pd, c_pred_pd, c_train_pd, cps_idx, c_pred = prepare_frames(sipp, cps)

    # Train on SIPP p_remote as proxy of ALPHA
    y_sipp = np.clip(s_pd[TARGET_SIPP].astype(float).to_numpy(), 0, 1)
    X_sipp = s_pd[FEATURES]
    model = train_lgbm_regressor(X_sipp, y_sipp)

    # Optional: sanity eval on CPS rows with ALPHA
    if c_train_pd is not None and TARGET_CPS in c_train_pd.columns:
        from sklearn.metrics import mean_absolute_error, r2_score
        Xc = c_train_pd[FEATURES]
        yc = c_train_pd[TARGET_CPS]
        preds_c = np.clip(model.predict(Xc), 0, 1)
        mae = mean_absolute_error(yc, preds_c)
        r2 = r2_score(yc, preds_c)
        print(f"Validation on CPS (ALPHA present): MAE={mae:.4f}, R2={r2:.4f}, N={len(yc):,}")

    # Predict for CPS rows eligible (aligned by order to c_pred)
    Xp = c_pred_pd[FEATURES]
    preds = np.clip(model.predict(Xp), 0, 1)

    # Map predictions to __rid from c_pred
    rid_series = c_pred.select("__rid").to_series().to_list()
    pred_map = pl.DataFrame({"__rid": rid_series, "ALPHA_imputed": preds})

    # Join back to original CPS order
    cps_out = cps_idx.join(pred_map, on="__rid", how="left").drop("__rid")

    # If CPS already has ALPHA, preserve as ALPHA_original; then create final ALPHA for plotting
    if TARGET_CPS in cps_out.columns:
        cps_out = cps_out.with_columns(pl.col(TARGET_CPS).cast(pl.Float64, strict=False).alias("ALPHA_original"))
    # Final ALPHA column used by plotting (lowercased later to alpha)
    cps_out = cps_out.with_columns(
        pl.coalesce([pl.col("ALPHA_original"), pl.col("ALPHA_imputed")]).alias("ALPHA")
    )

    # Provide aliases required by plotting script (do not transform content)
    # - OCC_SOC for clustering
    if "OCCSOC" in cps_out.columns and "OCC_SOC" not in cps_out.columns:
        cps_out = cps_out.with_columns(pl.col("OCCSOC").alias("OCC_SOC"))
    # - IND_BROAD from IND_MAPPED if missing
    if "IND_BROAD" not in cps_out.columns and "IND_MAPPED" in cps_out.columns:
        cps_out = cps_out.with_columns(pl.col("IND_MAPPED").alias("IND_BROAD"))
    # - Ensure IND exists (fallback to INDNAICS or IND_MAPPED if needed)
    if "IND" not in cps_out.columns:
        if "INDNAICS" in cps_out.columns:
            cps_out = cps_out.with_columns(pl.col("INDNAICS").alias("IND"))
        elif "IND_MAPPED" in cps_out.columns:
            cps_out = cps_out.with_columns(pl.col("IND_MAPPED").alias("IND"))

    # Feature importance summary
    try:
        importances = getattr(model, "feature_importances_", None)
        if importances is not None:
            order = np.argsort(importances)[::-1]
            top = [(FEATURES[i], float(importances[i])) for i in order[:10]]
            print("Top feature importances:")
            for name, val in top:
                print(f"  {name}: {val:.2f}")
    except Exception as e:
        print(f"Feature importance unavailable: {e}")

    # Yearly summaries and comparison
    cps_for_sum = cps_out.with_columns(
        pl.coalesce([pl.col("ALPHA_original"), pl.col("ALPHA_imputed")]).alias("ALPHA_final")
    )
    cps_summary = _compute_yearly_summary(
        cps_for_sum,
        alpha_col="ALPHA_final",
        year_col="YEAR",
        weight_col="WTFINL" if "WTFINL" in cps_for_sum.columns else None,
        src_label="cps",
    )
    sipp_summary = _compute_yearly_summary(
        sipp,
        alpha_col=TARGET_SIPP,
        year_col="YEAR",
        weight_col="WPFINWGT" if "WPFINWGT" in sipp.columns else None,
        src_label="sipp",
    )
    compare = cps_summary.join(sipp_summary, on="YEAR", how="outer")

    print("CPS yearly summary (thresholds 0.2/0.8):")
    print(cps_summary.to_pandas().to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nSIPP yearly summary (thresholds 0.2/0.8):")
    print(sipp_summary.to_pandas().to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nCombined yearly comparison (CPS vs SIPP):")
    print(compare.to_pandas().to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # Create education aggregation before exporting
    def _harmonize_educ_cps(df: pl.DataFrame) -> pl.DataFrame:
        if "EDUC" not in df.columns:
            return df.with_columns(pl.lit(None).alias("education_harmonized"))
        edu = pl.col("EDUC").cast(pl.Int32, strict=False)
        edu_h = (
            pl.when(edu.is_null()).then(None)
            .when(edu < 72).then(pl.lit("less_than_hs"))
            .when(edu.is_in([72, 73])).then(pl.lit("hs_graduate"))
            .when(edu.is_in([80, 81, 90, 91, 92, 100, 110])).then(pl.lit("college_sub_ba"))
            .when(edu == 111).then(pl.lit("bachelors"))
            .when(edu.is_in([120, 121, 122, 123,124, 125])).then(pl.lit("post-graduate"))
            .otherwise(None)
            .alias("education_harmonized")
        )
        return df.with_columns([edu_h])
    
    cps_out = cps_out.with_columns([
        pl.col("EDUC").cast(pl.Int32, strict=False) if "EDUC" in cps.columns else pl.lit(None).alias("EDUC")
    ])
    cps_out = _harmonize_educ_cps(cps_out)

    OUT_F.parent.mkdir(parents=True, exist_ok=True)
    cps_out.write_csv(str(OUT_F))
    RESULTS_OUT.parent.mkdir(parents=True, exist_ok=True)
    compare.write_csv(str(RESULTS_OUT))
    print(f"Saved imputed CPS with ALPHA_imputed -> {OUT_F}")
    print(f"Saved yearly comparison -> {RESULTS_OUT}")

    return OUT_F


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=float, default=None, help="Optional fraction (0-1) to subsample both SIPP and CPS for a smoke test")
    args = ap.parse_args()
    run(sample=args.sample)
