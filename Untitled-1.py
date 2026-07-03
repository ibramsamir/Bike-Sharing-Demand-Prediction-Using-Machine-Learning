"""
Bike Sharing Demand Prediction Using Machine Learning
=====================================================
University Mini Project | Regression Analysis
Dataset: UCI Bike Sharing Dataset (hour.csv)
Target: cnt (total rentals = casual + registered)
"""

import warnings
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "hour.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_PATH = OUTPUT_DIR / "best_model.pkl"
RANDOM_STATE = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 130,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.family": "sans-serif",
    "axes.titlesize": 13,
    "axes.labelsize": 11,
})
PALETTE = "Set2"


# ═══════════════════════════════════════════════════════════
# 1. DATA LOADING
# ═══════════════════════════════════════════════════════════

def load_data(path: str) -> pd.DataFrame:
    """Load raw CSV and return a DataFrame."""
    df = pd.read_csv(path)
    print(f"[INFO] Loaded dataset: {df.shape[0]} rows × {df.shape[1]} columns")
    return df


# ═══════════════════════════════════════════════════════════
# 2. DATA QUALITY CHECK
# ═══════════════════════════════════════════════════════════

def check_data_quality(df: pd.DataFrame) -> None:
    """Report missing values, duplicates, and basic statistics."""
    print("\n── Data Quality Report ─────────────────────────────")
    print(f"  Missing values : {df.isnull().sum().sum()}")
    print(f"  Duplicate rows : {df.duplicated().sum()}")
    print(f"  Shape          : {df.shape}")
    print("  Dtypes:")
    print(df.dtypes.to_string(header=False))
    print("─────────────────────────────────────────────────────")


# ═══════════════════════════════════════════════════════════
# 3. FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    - Parse 'dteday' into granular time features.
    - Add cyclical encodings for hr, mnth, and weekday.
    - Add a binary rush-hour flag.
    - Drop columns that leak the target or are redundant.

    Why casual & registered are dropped:
        cnt = casual + registered by definition.
        Keeping either column would give any model near-perfect accuracy
        by simply reading the answer — this is direct target leakage.
    """
    df = df.copy()

    # ── Parse date column ────────────────────────────────────
    df["dteday"] = pd.to_datetime(df["dteday"])
    df["day_of_month"] = df["dteday"].dt.day
    df["week_of_year"] = df["dteday"].dt.isocalendar().week.astype(int)

    # ── Cyclical encodings ───────────────────────────────────
    # Preserves periodicity: hour 23 becomes numerically close to hour 0.
    for col, period in [("hr", 24), ("mnth", 12), ("weekday", 7)]:
        df[f"{col}_sin"] = np.sin(2 * np.pi * df[col] / period)
        df[f"{col}_cos"] = np.cos(2 * np.pi * df[col] / period)

    # ── Rush-hour binary flag ────────────────────────────────
    rush_hours = {7, 8, 9, 17, 18, 19}
    df["is_rush_hour"] = df["hr"].isin(rush_hours).astype(int)

    # ── Drop leaky / redundant columns ──────────────────────
    drop_cols = ["casual", "registered", "dteday", "instant"]
    df.drop(columns=drop_cols, inplace=True)

    print(f"[INFO] Feature engineering complete. Shape: {df.shape}")
    return df


# ═══════════════════════════════════════════════════════════
# 4. EXPLORATORY DATA ANALYSIS
# ═══════════════════════════════════════════════════════════

def run_eda(df_raw: pd.DataFrame) -> None:
    """
    Generate and save EDA visualisations.

    Works on a local copy of df_raw so the caller's DataFrame is
    never mutated by temporary label columns. (BUG 1 fix)
    """
    print("\n[INFO] Running EDA …")
    df = df_raw.copy()   # ← local copy; original is never touched

    season_map  = {1: "Spring", 2: "Summer", 3: "Fall", 4: "Winter"}
    weather_map = {1: "Clear", 2: "Mist", 3: "Light Rain", 4: "Heavy Rain"}

    # ── Fig 1: Distribution of target & sub-components ──────
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col, color in zip(axes, ["cnt", "casual", "registered"],
                              ["steelblue", "coral", "seagreen"]):
        ax.hist(df[col], bins=50, color=color, edgecolor="white", linewidth=0.4)
        ax.set_title(f"Distribution of '{col}'")
        ax.set_xlabel(col)
        ax.set_ylabel("Frequency")
    plt.suptitle("Target Variable Distributions", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/eda_1_target_distributions.png", bbox_inches="tight")
    plt.close()

    # ── Fig 2: Hourly average rentals by working day ─────────
    hourly = df.groupby(["hr", "workingday"])["cnt"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(12, 4))
    for wd, label, color in [(1, "Working Day", "steelblue"),
                              (0, "Holiday / Weekend", "coral")]:
        sub = hourly[hourly["workingday"] == wd]
        ax.plot(sub["hr"], sub["cnt"], marker="o", ms=4, label=label, color=color)
    ax.set_title("Average Hourly Rentals: Working Day vs Holiday/Weekend")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Average Rentals")
    ax.set_xticks(range(24))
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/eda_2_hourly_by_workingday.png", bbox_inches="tight")
    plt.close()

    # ── Fig 3: Seasonal and weather breakdown ────────────────
    df["season_label"]  = df["season"].map(season_map)
    df["weather_label"] = df["weathersit"].map(weather_map)

    season_avg  = df.groupby("season_label")["cnt"].mean().sort_values(ascending=False)
    weather_avg = df.groupby("weather_label")["cnt"].mean().sort_values(ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(season_avg.index,  season_avg.values,
                color=sns.color_palette(PALETTE, len(season_avg)))
    axes[0].set_title("Average Rentals by Season")
    axes[0].set_ylabel("Average Count")

    axes[1].bar(weather_avg.index, weather_avg.values,
                color=sns.color_palette(PALETTE, len(weather_avg)))
    axes[1].set_title("Average Rentals by Weather Situation")

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/eda_3_season_weather.png", bbox_inches="tight")
    plt.close()

    # ── Fig 4: Correlation heatmap ───────────────────────────
    numeric_df = df.select_dtypes(include=np.number)
    corr = numeric_df.corr()
    fig, ax = plt.subplots(figsize=(14, 11))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                linewidths=0.4, ax=ax, annot_kws={"size": 7})
    ax.set_title("Feature Correlation Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/eda_4_correlation_heatmap.png", bbox_inches="tight")
    plt.close()

    # ── Fig 5: Monthly rental trend over years ───────────────
    monthly = df.groupby(["yr", "mnth"])["cnt"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(13, 4))
    for yr, label, color in [(0, "Year 1 (2011)", "steelblue"),
                              (1, "Year 2 (2012)", "coral")]:
        sub = monthly[monthly["yr"] == yr]
        ax.plot(sub["mnth"], sub["cnt"], marker="s", ms=5, label=label, color=color)
    ax.set_title("Monthly Average Rentals by Year")
    ax.set_xlabel("Month")
    ax.set_ylabel("Average Rentals")
    ax.set_xticks(range(1, 13))
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/eda_5_monthly_trend.png", bbox_inches="tight")
    plt.close()

    print(f"[INFO] EDA plots saved to '{OUTPUT_DIR}/'")


# ═══════════════════════════════════════════════════════════
# 5. PREPROCESSING & SPLIT
# ═══════════════════════════════════════════════════════════

def prepare_datasets(df: pd.DataFrame):
    """
    Separate features from target, perform train/test split,
    and fit a StandardScaler on the training set only.

    The scaler is fitted exclusively on X_train to prevent any
    information from the test set leaking into preprocessing.

    Returns X_train, X_test, y_train, y_test,
            X_train_sc, X_test_sc, feature_names, scaler.
    """
    X = df.drop(columns=["cnt"])
    y = df["cnt"]
    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    # Fit scaler on training data only, then transform both sets.
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    print(f"[INFO] Train: {X_train.shape[0]} rows | Test: {X_test.shape[0]} rows")
    return X_train, X_test, y_train, y_test, X_train_sc, X_test_sc, feature_names, scaler


# ═══════════════════════════════════════════════════════════
# 6. EVALUATION UTILITIES
# ═══════════════════════════════════════════════════════════

def evaluate(model, X_test, y_test) -> dict:
    """Return MAE, RMSE, R², and raw predictions for a fitted model."""
    y_pred = model.predict(X_test)
    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)
    return {"MAE": mae, "RMSE": rmse, "R²": r2, "y_pred": y_pred}


def cross_validate_model(model, X_cv, y_cv, cv: int = 5) -> dict:
    """
    Return mean ± std of RMSE using k-fold cross-validation.

    X_cv must already be in the same form (scaled or raw) that
    the model expects — the caller is responsible for passing
    the correct representation. (BUG 5 fix)
    """
    kf = KFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)
    neg_mse = cross_val_score(
        model, X_cv, y_cv,
        cv=kf, scoring="neg_mean_squared_error", n_jobs=-1
    )
    rmse_scores = np.sqrt(-neg_mse)
    return {"CV_RMSE_mean": rmse_scores.mean(), "CV_RMSE_std": rmse_scores.std()}


# ═══════════════════════════════════════════════════════════
# 7. MODEL TRAINING & COMPARISON
# ═══════════════════════════════════════════════════════════

def train_and_compare(
    X_train, X_test, y_train, y_test,
    X_train_sc, X_test_sc,
) -> tuple[pd.DataFrame, dict]:
    """
    Train Ridge, Random Forest, Gradient Boosting, and XGBoost.
    Evaluate each on the held-out test set and via 5-fold CV.

    Each model receives the correct feature representation:
      - Ridge uses scaled features (X_*_sc).
      - Tree-based models use raw features (X_train / X_test).

    Cross-validation for Ridge is also run on the scaled training
    set to keep scaling consistent. (BUG 5 fix applied here)

    Returns:
        results_df   — DataFrame of sorted evaluation metrics.
        fitted_models — {name: fitted_model} for downstream use.
    """
    model_configs = {
        "Ridge Regression": {
            "model":  Ridge(alpha=1.0),
            "scaled": True,
        },
        "Random Forest": {
            "model":  RandomForestRegressor(
                          n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
            "scaled": False,
        },
        "Gradient Boosting": {
            "model":  GradientBoostingRegressor(
                          n_estimators=200, learning_rate=0.1,
                          max_depth=5, random_state=RANDOM_STATE),
            "scaled": False,
        },
        "XGBoost": {
            "model":  XGBRegressor(
                          n_estimators=300, learning_rate=0.05, max_depth=6,
                          subsample=0.8, colsample_bytree=0.8,
                          random_state=RANDOM_STATE, verbosity=0),
            "scaled": False,
        },
    }

    records       = []
    fitted_models = {}

    for name, cfg in model_configs.items():
        print(f"\n[TRAINING] {name} …")
        model = cfg["model"]

        # Select the correct feature representation for this model.
        X_tr = X_train_sc if cfg["scaled"] else X_train
        X_te = X_test_sc  if cfg["scaled"] else X_test
        X_cv = X_train_sc if cfg["scaled"] else X_train   # must match X_tr

        model.fit(X_tr, y_train)
        metrics = evaluate(model, X_te, y_test)
        cv_info = cross_validate_model(model, X_cv, y_train)

        fitted_models[name] = model   # store fitted model only (BUG 2 fix)

        records.append({
            "Model":          name,
            "MAE":            round(metrics["MAE"],  2),
            "RMSE":           round(metrics["RMSE"], 2),
            "R²":             round(metrics["R²"],   4),
            "CV RMSE (mean)": round(cv_info["CV_RMSE_mean"], 2),
            "CV RMSE (std)":  round(cv_info["CV_RMSE_std"],  2),
        })
        print(
            f"  MAE={metrics['MAE']:.2f}  RMSE={metrics['RMSE']:.2f}  "
            f"R²={metrics['R²']:.4f}  "
            f"CV-RMSE={cv_info['CV_RMSE_mean']:.2f}±{cv_info['CV_RMSE_std']:.2f}"
        )

    results_df = (
        pd.DataFrame(records)
        .sort_values("RMSE")
        .reset_index(drop=True)
    )

    print("\n══════════════════ MODEL COMPARISON ══════════════════")
    print(results_df.to_string(index=False))
    print("══════════════════════════════════════════════════════")

    return results_df, fitted_models


# ═══════════════════════════════════════════════════════════
# 8. HYPERPARAMETER TUNING
# ═══════════════════════════════════════════════════════════

def tune_xgboost(X_train: pd.DataFrame, y_train: pd.Series) -> XGBRegressor:
    """
    Grid-search a compact XGBoost parameter space.

    Grid size: 2×2×2 = 8 combinations × 5 folds = 40 fits —
    fast enough for coursework while still demonstrating the
    technique. (BUG 4 fix: reduced from 160 fits to 40)
    """
    print("\n[TUNING] XGBoost hyperparameter search …")
    param_grid = {
        "n_estimators":  [300, 500],
        "max_depth":     [5, 6],
        "learning_rate": [0.05, 0.1],
    }
    base = XGBRegressor(
        subsample=0.8, colsample_bytree=0.8,
        random_state=RANDOM_STATE, verbosity=0
    )
    gs = GridSearchCV(
        base, param_grid,
        cv=5, scoring="neg_root_mean_squared_error",
        n_jobs=-1, verbose=1
    )
    gs.fit(X_train, y_train)
    print(f"[TUNING] Best params : {gs.best_params_}")
    print(f"[TUNING] Best CV RMSE: {-gs.best_score_:.2f}")
    return gs.best_estimator_


# ═══════════════════════════════════════════════════════════
# 9. RESULT VISUALISATIONS
# ═══════════════════════════════════════════════════════════

def plot_model_comparison(results_df: pd.DataFrame) -> None:
    """Horizontal bar charts comparing MAE, RMSE, and R² across all models."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    colors = sns.color_palette(PALETTE, len(results_df))

    for ax, metric in zip(axes, ["MAE", "RMSE", "R²"]):
        bars = ax.barh(results_df["Model"], results_df[metric], color=colors)
        ax.set_title(f"Model Comparison — {metric}")
        ax.set_xlabel(metric)
        for bar, val in zip(bars, results_df[metric]):
            ax.text(
                bar.get_width() * 1.01,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=9
            )

    plt.suptitle("Model Evaluation Metrics", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/results_1_model_comparison.png", bbox_inches="tight")
    plt.close()


def plot_actual_vs_predicted(y_test, y_pred: np.ndarray, model_name: str) -> None:
    """Scatter of actual vs predicted values, plus a residual histogram."""
    y_test_arr = np.asarray(y_test)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Scatter
    axes[0].scatter(y_test_arr, y_pred, alpha=0.3, s=8, color="steelblue")
    lo = min(y_test_arr.min(), y_pred.min())
    hi = max(y_test_arr.max(), y_pred.max())
    axes[0].plot([lo, hi], [lo, hi], "r--", lw=1.5, label="Perfect fit")
    axes[0].set_xlabel("Actual Count")
    axes[0].set_ylabel("Predicted Count")
    axes[0].set_title(f"Actual vs Predicted — {model_name}")
    axes[0].legend()

    # Residuals
    residuals = y_test_arr - y_pred
    axes[1].hist(residuals, bins=60, color="coral", edgecolor="white", linewidth=0.4)
    axes[1].axvline(0, color="black", lw=1.2, linestyle="--")
    axes[1].set_xlabel("Residual (Actual − Predicted)")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title(f"Residual Distribution — {model_name}")

    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/results_2_actual_vs_predicted.png", bbox_inches="tight")
    plt.close()


def plot_feature_importance(model, feature_names: list, model_name: str,
                            top_n: int = 20) -> None:
    """Horizontal bar chart of the top-N feature importances."""
    importances = pd.Series(model.feature_importances_, index=feature_names)
    top = importances.nlargest(top_n).sort_values()

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(top.index, top.values,
            color=sns.color_palette("Blues_r", len(top)))
    ax.set_title(f"Top {top_n} Feature Importances — {model_name}",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance Score")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/results_3_feature_importance.png", bbox_inches="tight")
    plt.close()


def plot_results_table(results_df: pd.DataFrame) -> None:
    """
    Render the model comparison metrics as a saved figure.

    Uses results_df.values directly so the column order in the
    cell data always matches the header row. (BUG 3 fix)
    """
    fig, ax = plt.subplots(figsize=(11, 2.5))
    ax.axis("off")

    tbl = ax.table(
        cellText  = results_df.values,          # ← consistent with colLabels
        colLabels = results_df.columns.tolist(),
        cellLoc   = "center",
        loc       = "center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1.2, 1.8)

    # Style header row
    for j in range(len(results_df.columns)):
        tbl[(0, j)].set_facecolor("#2c3e50")
        tbl[(0, j)].set_text_props(color="white", fontweight="bold")

    # Highlight best model (first row after sorting by RMSE)
    for j in range(len(results_df.columns)):
        tbl[(1, j)].set_facecolor("#d5f5e3")

    plt.title("Model Comparison Results Table",
              fontsize=13, fontweight="bold", pad=15)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/results_4_comparison_table.png", bbox_inches="tight")
    plt.close()


# ═══════════════════════════════════════════════════════════
# 10. SAVE & LOAD MODEL
# ═══════════════════════════════════════════════════════════

def save_model(model, scaler: StandardScaler,
               feature_names: list, path: str) -> None:
    """
    Persist the best model, its scaler, and feature names as a bundle.

    The scaler is stored even though XGBoost does not require scaled
    input — it ensures the bundle is self-contained and can support
    any downstream model that does.
    """
    bundle = {
        "model":         model,
        "scaler":        scaler,
        "feature_names": feature_names,
    }
    joblib.dump(bundle, path)
    print(f"\n[SAVED] Model bundle → '{path}'")


def load_model(path: str) -> dict:
    """Load and return the saved model bundle."""
    bundle = joblib.load(path)
    print(f"[LOADED] Model bundle from '{path}'")
    return bundle


# ═══════════════════════════════════════════════════════════
# MAIN PIPELINE
# ═══════════════════════════════════════════════════════════

def main() -> None:
    print("=" * 60)
    print("  BIKE SHARING DEMAND PREDICTION — ML Pipeline")
    print("=" * 60)

    # ── 1. Load ──────────────────────────────────────────────
    df_raw = load_data(DATA_PATH)

    # ── 2. Quality check ─────────────────────────────────────
    check_data_quality(df_raw)

    # ── 3. EDA (operates on raw df; casual/registered visible)
    #       df_raw is never mutated by run_eda.
    run_eda(df_raw)

    # ── 4. Feature engineering ───────────────────────────────
    df = engineer_features(df_raw)

    # ── 5. Preprocessing & split ─────────────────────────────
    (X_train, X_test, y_train, y_test,
     X_train_sc, X_test_sc,
     feature_names, scaler) = prepare_datasets(df)

    # ── 6. Train baselines & compare ─────────────────────────
    results_df, fitted_models = train_and_compare(
        X_train, X_test, y_train, y_test,
        X_train_sc, X_test_sc,
    )

    # ── 7. Tune the best-performing model (XGBoost) ──────────
    best_model = tune_xgboost(X_train, y_train)
    tuned_metrics = evaluate(best_model, X_test, y_test)
    print(
        f"\n[TUNED XGBoost]  MAE={tuned_metrics['MAE']:.2f}  "
        f"RMSE={tuned_metrics['RMSE']:.2f}  R²={tuned_metrics['R²']:.4f}"
    )

    # ── 8. Visualisations ────────────────────────────────────
    print("\n[INFO] Generating result plots …")
    plot_model_comparison(results_df)
    plot_actual_vs_predicted(y_test, tuned_metrics["y_pred"], "XGBoost (Tuned)")
    plot_feature_importance(best_model, feature_names, "XGBoost (Tuned)")
    plot_results_table(results_df)
    print(f"[INFO] All plots saved to '{OUTPUT_DIR}/'")

    # ── 9. Save model ────────────────────────────────────────
    save_model(best_model, scaler, feature_names, MODEL_PATH)

    # ── 10. Verify load + inference ──────────────────────────
    bundle   = load_model(MODEL_PATH)
    y_verify = bundle["model"].predict(X_test)
    assert np.allclose(y_verify, tuned_metrics["y_pred"]), \
        "Loaded model predictions do not match original predictions!"
    print("[INFO] Model load verification passed.")

    print(f"\n✓ Pipeline complete. All outputs written to: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()