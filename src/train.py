"""Model training, CV tuning, MLflow tracking, and held-out evaluation."""

import json
import os
from datetime import datetime, timezone

os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict
from sklearn.pipeline import Pipeline

from src.config import (
    ALL_FEATURES,
    AREA_UNIT,
    ARTIFACTS_DIR,
    CATEGORICAL_FEATURES,
    CURRENCY,
    CV_FOLDS,
    FIGURES_DIR,
    METADATA_PATH,
    MLFLOW_DB_PATH,
    MLRUNS_DIR,
    MODEL_PATH,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    REPORTS_DIR,
)
from src.data_prep import load_raw_dataset, make_leakage_aware_split
from src.features import build_preprocessor

sns.set_theme(style="whitegrid", context="notebook")


def compute_metrics(y_true, y_pred) -> dict:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def make_pipeline(regressor, log_target: bool = True) -> Pipeline:
    if log_target:
        reg = TransformedTargetRegressor(
            regressor=regressor,
            func=np.log1p,
            inverse_func=np.expm1,
        )
    else:
        reg = regressor

    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", reg),
        ]
    )


def build_candidate_specs():
    """Return candidate model specs: (name, base_pipeline, param_grid)."""
    return [
        (
            "Baseline (Median)",
            make_pipeline(DummyRegressor(strategy="median"), log_target=False),
            {},
        ),
        (
            "Linear Regression",
            make_pipeline(LinearRegression(), log_target=True),
            {},
        ),
        (
            "Ridge Regression",
            make_pipeline(Ridge(random_state=RANDOM_STATE), log_target=True),
            {"model__regressor__alpha": [0.5, 1.0, 5.0, 15.0, 50.0]},
        ),
        (
            "Lasso Regression",
            make_pipeline(Lasso(max_iter=10000, random_state=RANDOM_STATE), log_target=True),
            {"model__regressor__alpha": [0.0005, 0.001, 0.003, 0.01, 0.03]},
        ),
        (
            "Random Forest",
            make_pipeline(RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1), log_target=True),
            {
                "model__regressor__n_estimators": [200],
                "model__regressor__max_depth": [10, 16, None],
                "model__regressor__min_samples_leaf": [1, 3],
            },
        ),
        (
            "Gradient Boosting",
            make_pipeline(GradientBoostingRegressor(random_state=RANDOM_STATE), log_target=True),
            {
                "model__regressor__n_estimators": [150, 250],
                "model__regressor__learning_rate": [0.05, 0.1],
                "model__regressor__max_depth": [3, 4],
            },
        ),
    ]


def train_and_evaluate() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MLRUNS_DIR.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB_PATH.as_posix()}")
    if mlflow.get_experiment_by_name("ames-real-estate-price-prediction") is None:
        mlflow.create_experiment(
            "ames-real-estate-price-prediction",
            artifact_location=MLRUNS_DIR.as_uri(),
        )
    mlflow.set_experiment("ames-real-estate-price-prediction")

    raw_df = load_raw_dataset()
    X_train, X_test, y_train, y_test, train_df, test_df = make_leakage_aware_split(raw_df)

    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }

    results = []
    best_estimators = {}

    for name, pipe, param_grid in build_candidate_specs():
        with mlflow.start_run(run_name=name):
            search = GridSearchCV(
                estimator=pipe,
                param_grid=param_grid if param_grid else {},
                cv=cv,
                scoring=scoring,
                refit="mae",
                n_jobs=-1,
            )
            search.fit(X_train, y_train)
            idx = search.best_index_

            cv_mae = float(-search.cv_results_["mean_test_mae"][idx])
            cv_rmse = float(-search.cv_results_["mean_test_rmse"][idx])
            cv_r2 = float(search.cv_results_["mean_test_r2"][idx])

            best_est = search.best_estimator_
            best_estimators[name] = best_est

            mlflow.log_param("model_family", name)
            mlflow.log_param("cv_folds", CV_FOLDS)
            mlflow.log_param("train_rows", len(X_train))
            mlflow.log_param("test_rows", len(X_test))
            for pk, pv in search.best_params_.items():
                mlflow.log_param(pk, pv)

            mlflow.log_metric("cv_mae_usd", cv_mae)
            mlflow.log_metric("cv_rmse_usd", cv_rmse)
            mlflow.log_metric("cv_r2", cv_r2)

            # Evaluate candidate on held-out test set for transparent comparison table
            # (Model selection uses CV MAE ONLY, never test metrics!)
            test_pred = best_est.predict(X_test)
            test_metrics = compute_metrics(y_test, test_pred)
            mlflow.log_metric("test_mae_usd", test_metrics["mae"])
            mlflow.log_metric("test_rmse_usd", test_metrics["rmse"])
            mlflow.log_metric("test_r2", test_metrics["r2"])

            results.append({
                "Model": name,
                "Best_Params": json.dumps(search.best_params_) if search.best_params_ else "default",
                "CV_MAE": cv_mae,
                "CV_RMSE": cv_rmse,
                "CV_R2": cv_r2,
                "Test_MAE": test_metrics["mae"],
                "Test_RMSE": test_metrics["rmse"],
                "Test_R2": test_metrics["r2"],
            })

    results_df = pd.DataFrame(results).sort_values("CV_MAE", ascending=True).reset_index(drop=True)
    winner_name = results_df.loc[0, "Model"]
    winner_pipeline = best_estimators[winner_name]

    # Out-of-fold predictions on training set ONLY for conformal relative 80% prediction interval
    oof_preds = cross_val_predict(winner_pipeline, X_train, y_train, cv=cv, n_jobs=-1)
    rel_residuals = (y_train.to_numpy() - oof_preds) / np.maximum(oof_preds, 1.0)
    q_low = float(np.quantile(rel_residuals, 0.10))
    q_high = float(np.quantile(rel_residuals, 0.90))

    # Held-out test evaluation of winning model
    y_pred_test = winner_pipeline.predict(X_test)
    winner_test_metrics = compute_metrics(y_test, y_pred_test)
    low_bound = y_pred_test * (1.0 + q_low)
    high_bound = y_pred_test * (1.0 + q_high)
    empirical_coverage = float(np.mean((y_test.to_numpy() >= low_bound) & (y_test.to_numpy() <= high_bound)))

    # Log final winning model as registered MLflow artifact
    model_version = datetime.now(timezone.utc).strftime("v%Y%m%d-%H%M%S")
    with mlflow.start_run(run_name=f"FINAL_{winner_name}"):
        mlflow.log_param("selected_model", winner_name)
        mlflow.log_param("model_version", model_version)
        mlflow.log_param("interval_method", "OOF relative residual quantiles (10th-90th pct)")
        mlflow.log_metric("test_mae_usd", winner_test_metrics["mae"])
        mlflow.log_metric("test_rmse_usd", winner_test_metrics["rmse"])
        mlflow.log_metric("test_r2", winner_test_metrics["r2"])
        mlflow.log_metric("interval_80_test_coverage", empirical_coverage)
        mlflow.sklearn.log_model(
            winner_pipeline,
            name="model",
            serialization_format="cloudpickle",
        )

    # Save model pipeline locally for FastAPI inference
    joblib.dump(winner_pipeline, MODEL_PATH)

    # Save training baseline statistics for MLOps drift monitoring
    numeric_baselines = {}
    for col in NUMERIC_FEATURES:
        s = pd.to_numeric(X_train[col], errors="coerce")
        numeric_baselines[col] = {
            "mean": float(s.mean()),
            "std": float(max(s.std(), 1e-6)),
            "median": float(s.median()),
            "p05": float(s.quantile(0.05)),
            "p95": float(s.quantile(0.95)),
        }

    categorical_baselines = {}
    for col in CATEGORICAL_FEATURES:
        vc = X_train[col].astype(str).value_counts(normalize=True)
        categorical_baselines[col] = {k: float(v) for k, v in vc.items()}

    metadata = {
        "model_version": model_version,
        "selected_model": winner_name,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "Ames Housing (OpenML house_prices)",
        "currency": CURRENCY,
        "area_unit": AREA_UNIT,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "cv_folds": CV_FOLDS,
        "cv_metrics": {
            "mae": float(results_df.loc[0, "CV_MAE"]),
            "rmse": float(results_df.loc[0, "CV_RMSE"]),
            "r2": float(results_df.loc[0, "CV_R2"]),
        },
        "test_metrics": winner_test_metrics,
        "prediction_interval": {
            "confidence": 0.80,
            "method": "Split/OOF conformal relative residual quantiles (10th-90th percentile on training CV)",
            "q_low_rel": q_low,
            "q_high_rel": q_high,
            "test_empirical_coverage": empirical_coverage,
        },
        "prediction_baseline": {
            "mean": float(np.mean(oof_preds)),
            "std": float(np.std(oof_preds)),
            "median": float(np.median(oof_preds)),
        },
        "numeric_baselines": numeric_baselines,
        "categorical_baselines": categorical_baselines,
        "candidate_comparison": results_df.to_dict(orient="records"),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # --- Residual Analysis on Held-Out Test Set ---
    eval_df = X_test.copy()
    eval_df["Actual"] = y_test.to_numpy()
    eval_df["Predicted"] = y_pred_test
    eval_df["Residual"] = eval_df["Actual"] - eval_df["Predicted"]
    eval_df["AbsError"] = eval_df["Residual"].abs()
    eval_df["YrSold"] = test_df["YrSold"].to_numpy()

    eval_df["PriceRange"] = pd.cut(
        eval_df["Actual"],
        bins=[0, 130000, 200000, 300000, 1000000],
        labels=["<$130k", "$130k-$200k", "$200k-$300k", ">$300k"],
    )

    by_price = (
        eval_df.groupby("PriceRange", observed=False)
        .agg(
            Count=("Actual", "count"),
            MAE=("AbsError", "mean"),
            RMSE=("Residual", lambda s: float(np.sqrt(np.mean(s ** 2)))),
            Mean_Bias=("Residual", "mean"),
        )
    )

    by_type = (
        eval_df.groupby("BldgType")
        .agg(
            Count=("Actual", "count"),
            MAE=("AbsError", "mean"),
            RMSE=("Residual", lambda s: float(np.sqrt(np.mean(s ** 2)))),
            Mean_Bias=("Residual", "mean"),
        )
        .sort_values("Count", ascending=False)
    )

    by_nb = (
        eval_df.groupby("Neighborhood")
        .agg(
            Count=("Actual", "count"),
            MAE=("AbsError", "mean"),
            RMSE=("Residual", lambda s: float(np.sqrt(np.mean(s ** 2)))),
            Mean_Bias=("Residual", "mean"),
        )
        .sort_values("MAE", ascending=False)
    )

    by_year = (
        eval_df.groupby("YrSold")
        .agg(
            Count=("Actual", "count"),
            MAE=("AbsError", "mean"),
            RMSE=("Residual", lambda s: float(np.sqrt(np.mean(s ** 2)))),
        )
        .sort_index()
    )

    # Permutation importance on held-out test set for interpretability
    perm = permutation_importance(
        winner_pipeline,
        X_test,
        y_test,
        n_repeats=10,
        random_state=RANDOM_STATE,
        scoring="neg_mean_absolute_error",
    )
    imp_df = (
        pd.DataFrame({
            "Feature": ALL_FEATURES,
            "Importance_MAE_Increase": perm.importances_mean,
        })
        .sort_values("Importance_MAE_Increase", ascending=False)
    )

    # Plot 1: Model comparison
    fig, ax = plt.subplots(figsize=(9, 4.5))
    plot_df = results_df.sort_values("CV_MAE", ascending=True)
    x = np.arange(len(plot_df))
    width = 0.38
    ax.bar(x - width / 2, plot_df["CV_MAE"], width, label="5-Fold CV MAE", color="#2563eb")
    ax.bar(x + width / 2, plot_df["Test_MAE"], width, label="Held-out Test MAE", color="#10b981")
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["Model"], rotation=20, ha="right")
    ax.set_ylabel("MAE (USD)")
    ax.set_title("Model Comparison: 5-Fold CV vs. Held-Out Test MAE")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eval_model_comparison.png", dpi=150)
    plt.close(fig)

    # Plot 2: Actual vs Predicted + Residuals
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].scatter(eval_df["Actual"], eval_df["Predicted"], alpha=0.6, s=24, color="#2563eb")
    lims = [min(eval_df["Actual"].min(), eval_df["Predicted"].min()), max(eval_df["Actual"].max(), eval_df["Predicted"].max())]
    axes[0].plot(lims, lims, "r--", lw=1.5, label="Ideal (y = x)")
    axes[0].set_title(f"{winner_name}: Actual vs. Predicted (Test Set)")
    axes[0].set_xlabel("Actual SalePrice (USD)")
    axes[0].set_ylabel("Predicted SalePrice (USD)")
    axes[0].legend()

    axes[1].scatter(eval_df["Predicted"], eval_df["Residual"], alpha=0.6, s=24, color="#0d9488")
    axes[1].axhline(0, color="#dc2626", linestyle="--", lw=1.5)
    axes[1].set_title(f"{winner_name}: Residuals vs. Predicted Price")
    axes[1].set_xlabel("Predicted SalePrice (USD)")
    axes[1].set_ylabel("Residual = Actual - Predicted (USD)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eval_residuals.png", dpi=150)
    plt.close(fig)

    # Plot 3: Feature importance
    fig, ax = plt.subplots(figsize=(8.5, 5))
    imp_plot = imp_df.sort_values("Importance_MAE_Increase", ascending=True)
    ax.barh(imp_plot["Feature"], imp_plot["Importance_MAE_Increase"], color="#1d4ed8")
    ax.set_title(f"{winner_name}: Permutation Feature Importance (MAE Increase in USD)")
    ax.set_xlabel("Mean MAE Increase when Shuffled (USD)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eval_feature_importance.png", dpi=150)
    plt.close(fig)

    # Write evaluation_report.md
    lines = [
        "# Model Training & Held-Out Evaluation Report",
        "",
        f"- **Selected Final Model**: **{winner_name}** (`{model_version}`)",
        f"- **Selection Criterion**: Lowest 5-fold CV MAE inside the training split (`n={len(X_train)}`)",
        f"- **Held-Out Test Split**: `{len(X_test)}` unseen properties (20%, stratified by price quantiles)",
        f"- **Prediction Interval (80% Conformal)**: Relative residual quantiles `[{q_low:+.1%}, {q_high:+.1%}]`, empirical test coverage = **{empirical_coverage:.1%}**",
        "",
        "## 1. Candidate Model Comparison",
        "| Model | Best Params | CV MAE (USD) | CV RMSE (USD) | CV R² | Test MAE (USD) | Test RMSE (USD) | Test R² |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in results_df.iterrows():
        lines.append(
            f"| {r['Model']} | `{r['Best_Params']}` | ${r['CV_MAE']:,.0f} | ${r['CV_RMSE']:,.0f} | {r['CV_R2']:.3f} "
            f"| ${r['Test_MAE']:,.0f} | ${r['Test_RMSE']:,.0f} | {r['Test_R2']:.3f} |"
        )

    lines.extend([
        "",
        "![Model Comparison](figures/eval_model_comparison.png)",
        "",
        "## 2. Final Model Held-Out Diagnostics",
        "![Actual vs Predicted and Residuals](figures/eval_residuals.png)",
        "",
        "## 3. Practical Interpretability (Permutation Importance)",
        "| Feature | MAE Increase if Shuffled (USD) |",
        "| --- | ---: |",
    ])
    for _, r in imp_df.iterrows():
        lines.append(f"| `{r['Feature']}` | ${r['Importance_MAE_Increase']:,.0f} |")

    lines.extend([
        "",
        "![Feature Importance](figures/eval_feature_importance.png)",
        "",
        "## 4. Residual Analysis on Held-Out Test Data",
        "",
        "### 4.1 By Price Range",
        "| Price Range | Count | MAE (USD) | RMSE (USD) | Mean Bias (Actual - Pred) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for pr, r in by_price.iterrows():
        lines.append(f"| {pr} | {int(r['Count'])} | ${r['MAE']:,.0f} | ${r['RMSE']:,.0f} | ${r['Mean_Bias']:+,.0f} |")

    lines.extend([
        "",
        "### 4.2 By Property Type (`BldgType`)",
        "| BldgType | Count | MAE (USD) | RMSE (USD) | Mean Bias (Actual - Pred) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for bt, r in by_type.iterrows():
        lines.append(f"| `{bt}` | {int(r['Count'])} | ${r['MAE']:,.0f} | ${r['RMSE']:,.0f} | ${r['Mean_Bias']:+,.0f} |")

    lines.extend([
        "",
        "### 4.3 By Sale Year (`YrSold`)",
        "| YrSold | Count | MAE (USD) | RMSE (USD) |",
        "| --- | ---: | ---: | ---: |",
    ])
    for yr, r in by_year.iterrows():
        lines.append(f"| {int(yr)} | {int(r['Count'])} | ${r['MAE']:,.0f} | ${r['RMSE']:,.0f} |")

    lines.extend([
        "",
        "### 4.4 By Location (`Neighborhood`, sorted by highest MAE)",
        "| Neighborhood | Count | MAE (USD) | RMSE (USD) | Mean Bias (Actual - Pred) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for nb, r in by_nb.iterrows():
        lines.append(f"| `{nb}` | {int(r['Count'])} | ${r['MAE']:,.0f} | ${r['RMSE']:,.0f} | ${r['Mean_Bias']:+,.0f} |")

    (REPORTS_DIR / "evaluation_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Winner: {winner_name} | Test MAE: ${winner_test_metrics['mae']:,.0f} | Test RMSE: ${winner_test_metrics['rmse']:,.0f} | Test R2: {winner_test_metrics['r2']:.3f}")
    print(f"80% Conformal Interval Test Coverage: {empirical_coverage:.1%}")
    print(f"Saved pipeline to {MODEL_PATH} and report to {REPORTS_DIR / 'evaluation_report.md'}")


if __name__ == "__main__":
    train_and_evaluate()
