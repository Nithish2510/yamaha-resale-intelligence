"""Create report figures from the generated dataset and model outputs."""

from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from yamaha_resale.paths import DATA_PATH, REPORTS_DIR


def create_figures(data_path=DATA_PATH, reports_dir=REPORTS_DIR) -> list[str]:
    data = pd.read_csv(data_path)
    reports_dir = reports_dir
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    outputs = []

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(data["resale_price_inr"] / 1000, bins=45, color="#236c83", alpha=0.9)
    ax.set(title="Simulated resale price distribution", xlabel="Resale price (₹ thousands)", ylabel="Listings")
    fig.tight_layout()
    path = figures_dir / "price_distribution.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    outputs.append(str(path))

    by_model = data.groupby("model")["resale_price_inr"].median().sort_values()
    fig, ax = plt.subplots(figsize=(9, 6))
    by_model.plot.barh(ax=ax, color="#36a18b")
    ax.set(title="Median simulated resale price by model label", xlabel="Price (₹)", ylabel="")
    fig.tight_layout()
    path = figures_dir / "median_price_by_model.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    outputs.append(str(path))

    predictions_path = reports_dir / "predictions.csv"
    if predictions_path.exists():
        preds = pd.read_csv(predictions_path)
        fig, ax = plt.subplots(figsize=(6.5, 6))
        ax.scatter(preds["resale_price_inr"], preds["predicted_resale_price_inr"], s=13, alpha=0.35, color="#e06f42")
        low = min(preds["resale_price_inr"].min(), preds["predicted_resale_price_inr"].min())
        high = max(preds["resale_price_inr"].max(), preds["predicted_resale_price_inr"].max())
        ax.plot([low, high], [low, high], linestyle="--", color="#222222", linewidth=1)
        ax.set(title="Later-window predictions", xlabel="Simulated actual price (₹)", ylabel="Predicted price (₹)")
        fig.tight_layout()
        path = figures_dir / "actual_vs_predicted.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        outputs.append(str(path))

    importance_path = reports_dir / "feature_importance.csv"
    if importance_path.exists():
        importance = pd.read_csv(importance_path).head(15).sort_values("importance")
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.barh(importance["feature"], importance["importance"], color="#7a6fbd")
        ax.set(title="Top model feature importances", xlabel="Tree importance", ylabel="")
        fig.tight_layout()
        path = figures_dir / "feature_importance.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        outputs.append(str(path))

    return outputs


def write_summary(reports_dir=REPORTS_DIR) -> None:
    metrics = json.loads((reports_dir / "metrics.json").read_text(encoding="utf-8"))
    lines = [
        "# Generated run summary",
        "",
        "> The project dataset and its outcomes are simulated. Metrics are not real-market validation.",
        "",
        f"- Rows: {metrics['rows_total']:,} ({metrics['train_rows']:,} train / {metrics['test_rows']:,} later-window test)",
        f"- Train period ends: {metrics['train_through']}",
        f"- Test period starts: {metrics['test_from']}",
        f"- MAE: ₹{metrics['mae_inr']:,.0f}",
        f"- RMSE: ₹{metrics['rmse_inr']:,.0f}",
        f"- R²: {metrics['r2']:.4f}",
        f"- WAPE: {metrics['wape']:.1%}",
        "",
        "These scores assess reconstruction of the generator's patterns only.",
    ]
    (reports_dir / "run_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
