"""MLOps monitoring: input drift, missing rates, latency, and rolling error tracking."""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    ALL_FEATURES,
    FEEDBACK_LOG_PATH,
    LOGS_DIR,
    METADATA_PATH,
    NUMERIC_FEATURES,
    PREDICTIONS_LOG_PATH,
    REPORTS_DIR,
)


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


def compute_monitoring_summary() -> dict:
    """Compute live monitoring metrics from prediction & feedback logs vs training baseline."""
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    preds = _read_jsonl(PREDICTIONS_LOG_PATH)
    feedback = _read_jsonl(FEEDBACK_LOG_PATH)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_version": metadata["model_version"],
        "selected_model": metadata["selected_model"],
        "total_predictions_logged": len(preds),
        "total_actual_sales_logged": len(feedback),
        "latency_ms": {"avg": None, "p95": None},
        "prediction_stats_usd": {"mean": None, "min": None, "max": None, "baseline_mean": metadata["prediction_baseline"]["mean"]},
        "missing_value_rates": {},
        "feature_drift": {},
        "rolling_accuracy": {"mae_usd": None, "rmse_usd": None, "baseline_test_mae_usd": metadata["test_metrics"]["mae"]},
        "alerts": [],
        "retraining_recommended": False,
    }

    if preds:
        latencies = [float(p["latency_ms"]) for p in preds if "latency_ms" in p]
        if latencies:
            summary["latency_ms"] = {
                "avg": round(float(np.mean(latencies)), 2),
                "p95": round(float(np.percentile(latencies, 95)), 2),
            }
            if summary["latency_ms"]["p95"] > 250.0:
                summary["alerts"].append(f"High p95 latency ({summary['latency_ms']['p95']} ms > 250 ms)")

        est_prices = [float(p["estimated_price"]) for p in preds]
        summary["prediction_stats_usd"] = {
            "mean": round(float(np.mean(est_prices)), 2),
            "min": round(float(np.min(est_prices)), 2),
            "max": round(float(np.max(est_prices)), 2),
            "baseline_mean": round(metadata["prediction_baseline"]["mean"], 2),
        }
        pred_z = abs(np.mean(est_prices) - metadata["prediction_baseline"]["mean"]) / max(
            metadata["prediction_baseline"]["std"], 1.0
        )
        if len(preds) >= 10 and pred_z > 1.0:
            summary["alerts"].append(f"Prediction distribution shift detected (|z|={pred_z:.2f} > 1.0)")

        feat_df = pd.DataFrame([p["features"] for p in preds])
        for col in ALL_FEATURES:
            miss_rate = float(feat_df[col].isna().mean()) if col in feat_df else 1.0
            summary["missing_value_rates"][col] = round(miss_rate, 4)
            if miss_rate > 0.05:
                summary["alerts"].append(f"Missing-value rate > 5% for {col} ({miss_rate:.1%})")

        for col in NUMERIC_FEATURES:
            if col not in feat_df:
                continue
            vals = pd.to_numeric(feat_df[col], errors="coerce").dropna()
            if vals.empty:
                continue
            base = metadata["numeric_baselines"][col]
            z_shift = abs(float(vals.mean()) - base["mean"]) / base["std"]
            out_of_range = float(((vals < base["p05"]) | (vals > base["p95"])).mean())
            drifted = len(vals) >= 10 and (z_shift > 1.0 or out_of_range > 0.25)
            summary["feature_drift"][col] = {
                "live_mean": round(float(vals.mean()), 2),
                "train_mean": round(base["mean"], 2),
                "z_shift": round(z_shift, 2),
                "outside_train_p05_p95_rate": round(out_of_range, 3),
                "drift_flag": drifted,
            }
            if drifted:
                summary["alerts"].append(f"Input drift on {col} (z={z_shift:.2f}, tail_rate={out_of_range:.1%})")

    if feedback:
        actuals = np.array([float(f["actual_price_usd"]) for f in feedback])
        predicted = np.array([float(f["predicted_price_usd"]) for f in feedback])
        mae = float(np.mean(np.abs(actuals - predicted)))
        rmse = float(np.sqrt(np.mean((actuals - predicted) ** 2)))
        baseline_mae = metadata["test_metrics"]["mae"]
        summary["rolling_accuracy"] = {
            "mae_usd": round(mae, 2),
            "rmse_usd": round(rmse, 2),
            "baseline_test_mae_usd": round(baseline_mae, 2),
        }
        if len(feedback) >= 10 and mae > baseline_mae * 1.25:
            summary["alerts"].append(
                f"Accuracy degradation: rolling MAE (${mae:,.0f}) exceeds 1.25x test baseline (${baseline_mae:,.0f})"
            )
            summary["retraining_recommended"] = True

    if len(summary["alerts"]) >= 2:
        summary["retraining_recommended"] = True

    return summary


def write_monitoring_report() -> Path:
    """Write a human-readable Markdown monitoring report."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    s = compute_monitoring_summary()

    lines = [
        "# MLOps Monitoring Report",
        "",
        f"- **Generated (UTC)**: `{s['generated_at_utc']}`",
        f"- **Active Model**: **{s['selected_model']}** (`{s['model_version']}`)",
        f"- **Predictions Logged**: {s['total_predictions_logged']}",
        f"- **Observed Actual Sales Logged**: {s['total_actual_sales_logged']}",
        f"- **Retraining Recommended**: **{'YES' if s['retraining_recommended'] else 'NO'}**",
        "",
        "## 1. Latency & Prediction Summary",
        f"- **Average Latency**: {s['latency_ms']['avg']} ms | **p95 Latency**: {s['latency_ms']['p95']} ms",
        f"- **Live Mean Prediction**: {s['prediction_stats_usd']['mean']} USD (Training Baseline: {s['prediction_stats_usd']['baseline_mean']} USD)",
        "",
        "## 2. Rolling Accuracy (Observed Sales vs. Predictions)",
        f"- **Rolling MAE**: {s['rolling_accuracy']['mae_usd']} USD (Held-Out Test Baseline: {s['rolling_accuracy']['baseline_test_mae_usd']} USD)",
        f"- **Rolling RMSE**: {s['rolling_accuracy']['rmse_usd']} USD",
        "",
        "## 3. Input Drift Check (Live vs. Training Baseline)",
    ]

    if s["feature_drift"]:
        lines.extend([
            "| Feature | Live Mean | Train Mean | |z-shift| | Outside Train p05-p95 | Drift Flag |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ])
        for feat, d in s["feature_drift"].items():
            lines.append(
                f"| `{feat}` | {d['live_mean']} | {d['train_mean']} | {d['z_shift']} | {d['outside_train_p05_p95_rate']:.1%} | {d['drift_flag']} |"
            )
    else:
        lines.append("No prediction traffic logged yet.")

    lines.extend(["", "## 4. Active Alerts"])
    if s["alerts"]:
        for alert in s["alerts"]:
            lines.append(f"- ⚠️ {alert}")
    else:
        lines.append("- ✅ No drift, latency, missingness, or accuracy alerts triggered.")

    out_path = REPORTS_DIR / "monitoring_report.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


if __name__ == "__main__":
    path = write_monitoring_report()
    print(f"Monitoring report written to {path}")
