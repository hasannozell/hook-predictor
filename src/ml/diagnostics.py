"""Regresyon Hata Teşhisi (Residual Analysis) ve Öğrenme Eğrisi (Learning Curve) Modülü."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import matplotlib
import numpy as np
from scipy import stats
from sklearn.base import clone
from sklearn.model_selection import KFold, learning_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def generate_regression_diagnostics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    output_path: Path,
) -> Dict[str, Any]:
    """Actual vs Predicted, Residuals vs Predicted ve Residual dağılımı grafiğini üretir."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    residuals = y_t - y_p

    mean_res = float(np.mean(residuals))
    std_res = float(np.std(residuals, ddof=1))
    skew_res = float(stats.skew(residuals)) if std_res > 1e-9 else 0.0
    kurt_res = float(stats.kurtosis(residuals)) if std_res > 1e-9 else 0.0

    # Shapiro-Wilk normallik testi (en fazla 500 örneklemde)
    sample_res = residuals[: min(len(residuals), 500)]
    shapiro_stat, shapiro_p = stats.shapiro(sample_res) if len(sample_res) >= 3 else (0.0, 1.0)

    # Homoskedastisite kontrolü (|residual| ile y_pred korelasyonu)
    hetero_r, hetero_p = stats.pearsonr(y_p, np.abs(residuals)) if std_res > 1e-9 else (0.0, 1.0)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")

    # 1. Actual vs Predicted
    ax = axes[0]
    ax.set_facecolor("#FFFFFF")
    ax.scatter(y_t, y_p, alpha=0.45, s=18, color="#2563A6", edgecolors="none")
    lims = [min(y_t.min(), y_p.min()), max(y_t.max(), y_p.max())]
    ax.plot(lims, lims, linestyle="--", color="#C86D1F", linewidth=1.3, label="İdeal (y = ŷ)")
    ax.set_title("Gerçek vs. Tahmin (y vs ŷ)", color="#172B4D", fontsize=10.2, fontweight="bold", loc="left")
    ax.set_xlabel("Gerçek Viralite Skoru (y)", fontsize=9, color="#334155")
    ax.set_ylabel("Tahmini Viralite Skoru (ŷ)", fontsize=9, color="#334155")
    ax.legend(frameon=True, facecolor="#F4F6F9", edgecolor="#CBD5E1", fontsize=8)

    # 2. Residuals vs Predicted
    ax = axes[1]
    ax.set_facecolor("#FFFFFF")
    ax.scatter(y_p, residuals, alpha=0.45, s=18, color="#475569", edgecolors="none")
    ax.axhline(0.0, color="#172B4D", linestyle="--", linewidth=1.3)
    ax.axhline(2 * std_res, color="#C86D1F", linestyle=":", linewidth=1.1, label="±2σ Bandı")
    ax.axhline(-2 * std_res, color="#C86D1F", linestyle=":", linewidth=1.1)
    ax.set_title("Hata Dağılımı (Residual vs ŷ)", color="#172B4D", fontsize=10.2, fontweight="bold", loc="left")
    ax.set_xlabel("Tahmini Viralite Skoru (ŷ)", fontsize=9, color="#334155")
    ax.set_ylabel("Hata (y − ŷ)", fontsize=9, color="#334155")
    ax.legend(frameon=True, facecolor="#F4F6F9", edgecolor="#CBD5E1", fontsize=8)

    # 3. Residual Histogram + Normal Fit
    ax = axes[2]
    ax.set_facecolor("#FFFFFF")
    ax.hist(residuals, bins=26, density=True, color="#16836B", alpha=0.78, edgecolor="#FFFFFF")
    x_grid = np.linspace(residuals.min(), residuals.max(), 200)
    ax.plot(x_grid, stats.norm.pdf(x_grid, mean_res, max(std_res, 1e-6)), color="#172B4D", linewidth=1.5, label="Normal Eğri")
    ax.set_title("Hata Yoğunluğu (Normallik)", color="#172B4D", fontsize=10.2, fontweight="bold", loc="left")
    ax.set_xlabel("Hata (y − ŷ)", fontsize=9, color="#334155")
    ax.set_ylabel("Yoğunluk", fontsize=9, color="#334155")
    ax.legend(frameon=True, facecolor="#F4F6F9", edgecolor="#CBD5E1", fontsize=8)

    for a in axes:
        a.tick_params(colors="#334155", labelsize=8.5)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        for sp in ("bottom", "left"):
            a.spines[sp].set_color("#94A3B8")
        a.grid(linestyle=":", alpha=0.45, color="#CBD5E1")

    fig.suptitle(
        f"Regresyon Hata Teşhis Paneli — {model_name}",
        color="#172B4D",
        fontsize=11.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, facecolor="#FFFFFF", bbox_inches="tight")
    plt.close(fig)

    pct_within_2sigma = round(float(np.mean(np.abs(residuals) <= 2 * std_res) * 100.0), 2)
    return {
        "residual_mean": round(mean_res, 4),
        "residual_std": round(std_res, 4),
        "residual_skewness": round(skew_res, 4),
        "residual_kurtosis": round(kurt_res, 4),
        "shapiro_stat": round(float(shapiro_stat), 4),
        "shapiro_p_value": float(f"{shapiro_p:.3e}"),
        "heteroscedasticity_r": round(float(hetero_r), 4),
        "heteroscedasticity_p": float(f"{hetero_p:.3e}"),
        "within_2sigma_pct": pct_within_2sigma,
    }


def generate_learning_curve(
    estimator: Any,
    X: Any,
    y: np.ndarray,
    model_name: str,
    output_path: Path,
    random_state: int = 42,
) -> Dict[str, Any]:
    """5-katlı CV ile öğrenme eğrisi (Bias-Variance analizi) üretir ve grafiğini kaydeder."""
    cv = KFold(n_splits=5, shuffle=True, random_state=random_state)
    train_sizes_rel = np.linspace(0.15, 1.0, 6)

    train_sizes, train_scores, val_scores = learning_curve(
        clone(estimator),
        X,
        y,
        cv=cv,
        train_sizes=train_sizes_rel,
        scoring="r2",
        n_jobs=-1,
    )

    tr_mean = np.mean(train_scores, axis=1)
    tr_std = np.std(train_scores, axis=1)
    va_mean = np.mean(val_scores, axis=1)
    va_std = np.std(val_scores, axis=1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    ax.plot(train_sizes, tr_mean, "o-", color="#2563A6", linewidth=2.0, markersize=5, label="Eğitim Skoru (R²)")
    ax.fill_between(train_sizes, tr_mean - tr_std, tr_mean + tr_std, alpha=0.14, color="#2563A6")

    ax.plot(train_sizes, va_mean, "s-", color="#16836B", linewidth=2.0, markersize=5, label="5-Katlı Doğrulama Skoru (R²)")
    ax.fill_between(train_sizes, va_mean - va_std, va_mean + va_std, alpha=0.14, color="#16836B")

    ax.set_title(
        f"Öğrenme Eğrisi (Learning Curve) — {model_name}",
        color="#172B4D",
        fontsize=11.2,
        fontweight="bold",
        loc="left",
        pad=10,
    )
    ax.set_xlabel("Eğitim Örneklem Boyutu (Video Sayısı)", fontsize=9.5, color="#334155")
    ax.set_ylabel("Açıklanan Varyans (R²)", fontsize=9.5, color="#334155")
    ax.tick_params(colors="#334155", labelsize=8.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax.spines[sp].set_color("#94A3B8")
    ax.grid(linestyle=":", alpha=0.5, color="#CBD5E1")
    ax.legend(loc="lower right", frameon=True, facecolor="#FAF9F6", edgecolor="#CBD5E1", fontsize=8.8)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, facecolor="#FFFFFF")
    plt.close(fig)

    final_gap = round(float(tr_mean[-1] - va_mean[-1]), 4)
    if final_gap > 0.12:
        diagnosis = "Orta/Yüksek Varyans (Hafif Overfitting) — Daha fazla veri veya güçlü düzenlileştirme faydalı olabilir."
    elif va_mean[-1] < 0.55:
        diagnosis = "Yüksek Yanlılık (Underfitting) — Ek açıklayıcı öznitelikler gerekebilir."
    else:
        diagnosis = "Dengeli Bias–Variance Profili — Eğitim ve doğrulama eğrileri sağlıklı biçimde yakınsamaktadır."

    return {
        "train_sizes": [int(s) for s in train_sizes],
        "train_r2_mean": [round(float(v), 4) for v in tr_mean],
        "train_r2_std": [round(float(v), 4) for v in tr_std],
        "val_r2_mean": [round(float(v), 4) for v in va_mean],
        "val_r2_std": [round(float(v), 4) for v in va_std],
        "final_train_val_gap": final_gap,
        "diagnosis": diagnosis,
    }
