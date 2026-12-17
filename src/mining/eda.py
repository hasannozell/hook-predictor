"""Keşifsel Veri Analizi (EDA), Korelasyon, Aykırı Değer (IQR/Z-Score) ve VIF Modülü.

Veri Madenciliği CRISP-DM (Data Understanding & Preparation) gereksinimleri:
- Betimleyici istatistikler (mean, median, std, skewness, kurtosis, eksik değer oranları)
- IQR (1.5 × IQR) ve Z-Score (|z| > 3) aykırı değer analizi
- Pearson (doğrusal) ve Spearman (monotonik) korelasyon matrisleri + p-değerleri
- VIF (Variance Inflation Factor) ile çoklu doğrusal bağlantı tespiti
- Yayın kalitesinde açık temalı grafikler (Heatmap & Dağılım Grafikleri)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LinearRegression

from src.config import (
    DB_PATH,
    EDA_CORR_PLOT_PATH,
    EDA_DIST_PLOT_PATH,
    EDA_REPORT_PATH,
    MODELS_DIR,
)
from src.database import load_videos_df
from src.nlp.feature_extractor import FEATURE_LABELS_TR, build_feature_matrix

matplotlib.use("Agg")
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)

EDA_NUMERIC_VARS = [
    ("views", "İzlenme Sayısı"),
    ("likes", "Beğeni Sayısı"),
    ("comments", "Yorum Sayısı"),
    ("engagement_rate", "Etkileşim Oranı (%)"),
    ("virality_score", "Viralite Skoru (0-100)"),
    ("publish_hour", "Paylaşım Saati"),
]

CORR_FEATURE_SUBSET = [
    "has_question_hook",
    "trigger_word_count",
    "urgency_word_count",
    "has_number_hook",
    "hook_char_len",
    "hashtag_count",
    "hashtag_optimal_band",
    "excess_hashtags",
    "sentiment_intensity",
    "emoji_count",
    "is_prime_time",
    "is_dead_hours",
]


def _compute_vif(df_num: pd.DataFrame) -> List[Dict[str, Any]]:
    """Seçili sayısal öznitelikler için Variance Inflation Factor (VIF) hesaplar."""
    results: List[Dict[str, Any]] = []
    cols = list(df_num.columns)
    X_all = df_num.to_numpy(dtype=float)

    for idx, col in enumerate(cols):
        y_col = X_all[:, idx]
        if np.std(y_col) < 1e-9:
            continue
        other_idx = [j for j in range(len(cols)) if j != idx]
        X_other = X_all[:, other_idx]
        reg = LinearRegression()
        reg.fit(X_other, y_col)
        r2 = float(reg.score(X_other, y_col))
        vif_val = 999.0 if r2 >= 0.999 else round(1.0 / (1.0 - r2), 3)
        status = "Yüksek (VIF≥10)" if vif_val >= 10 else ("Orta (5≤VIF<10)" if vif_val >= 5 else "Kabul Edilebilir (<5)")
        results.append(
            {
                "feature": col,
                "label_tr": FEATURE_LABELS_TR.get(col, col),
                "vif": vif_val,
                "status": status,
            }
        )
    results.sort(key=lambda r: r["vif"], reverse=True)
    return results


def _plot_correlation_heatmap(corr_df: pd.DataFrame, output_path: Path) -> None:
    """Akademik yayın kalitesinde Pearson korelasyon ısı haritası kaydeder."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(10.5, 8.0), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    cmap = sns.diverging_palette(28, 220, s=72, l=46, as_cmap=True)
    sns.heatmap(
        corr_df,
        annot=True,
        fmt=".2f",
        cmap=cmap,
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        linecolor="#F4F6F9",
        cbar_kws={"shrink": 0.82, "label": "Pearson Korelasyon Katsayısı (r)"},
        annot_kws={"size": 8},
        ax=ax,
    )
    ax.set_title(
        "Öznitelikler ve Hedef Değişkenler Arası Korelasyon Matrisi (Pearson r)",
        color="#172B4D",
        fontsize=11.5,
        fontweight="bold",
        pad=14,
        loc="left",
    )
    ax.tick_params(axis="x", rotation=40, labelsize=8.5, colors="#1E293B")
    ax.tick_params(axis="y", rotation=0, labelsize=8.5, colors="#1E293B")
    for lbl in ax.get_xticklabels():
        lbl.set_horizontalalignment("right")

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, facecolor="#FFFFFF")
    plt.close(fig)


def _plot_distributions(df: pd.DataFrame, feat_df: pd.DataFrame, output_path: Path) -> None:
    """Viralite skoru, etkileşim oranı, log-izlenme ve hashtag dağılım panelini kaydeder."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.2), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")

    panels = [
        (axes[0, 0], df["virality_score"], "Viralite Skoru Dağılımı (0–100)", "Viralite Skoru", "#2563A6"),
        (axes[0, 1], df["engagement_rate"], "Etkileşim Oranı Dağılımı (%)", "Etkileşim Oranı (%)", "#16836B"),
        (axes[1, 0], np.log10(df["views"].clip(lower=1)), "İzlenme Sayısı Dağılımı (log10)", "log10(İzlenme)", "#475569"),
        (axes[1, 1], feat_df["hashtag_count"], "Hashtag Sayısı Dağılımı", "Hashtag Adedi", "#C86D1F"),
    ]

    for ax, series, title, xlabel, color in panels:
        ax.set_facecolor("#FFFFFF")
        vals = series.astype(float).dropna()
        bins = range(0, int(vals.max()) + 2) if xlabel == "Hashtag Adedi" else 28
        ax.hist(vals, bins=bins, color=color, alpha=0.84, edgecolor="#FFFFFF", linewidth=0.6)
        mean_v = float(vals.mean())
        med_v = float(vals.median())
        ax.axvline(mean_v, color="#172B4D", linestyle="--", linewidth=1.2, label=f"Ort: {mean_v:.2f}")
        ax.axvline(med_v, color="#C86D1F", linestyle=":", linewidth=1.4, label=f"Medyan: {med_v:.2f}")
        ax.set_title(title, color="#172B4D", fontsize=10.2, fontweight="bold", loc="left", pad=8)
        ax.set_xlabel(xlabel, color="#334155", fontsize=9)
        ax.set_ylabel("Frekans (Video Sayısı)", color="#334155", fontsize=9)
        ax.tick_params(colors="#334155", labelsize=8.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("bottom", "left"):
            ax.spines[sp].set_color("#94A3B8")
        ax.grid(axis="y", linestyle=":", alpha=0.5, color="#CBD5E1")
        ax.legend(frameon=True, facecolor="#FAF9F6", edgecolor="#CBD5E1", fontsize=8)

    plt.tight_layout(pad=1.6)
    fig.savefig(output_path, dpi=150, facecolor="#FFFFFF")
    plt.close(fig)


def run_eda_analysis(
    source: Optional[str] = None,
    db_path: Path = DB_PATH,
    report_path: Path = EDA_REPORT_PATH,
    corr_plot_path: Path = EDA_CORR_PLOT_PATH,
    dist_plot_path: Path = EDA_DIST_PLOT_PATH,
) -> Dict[str, Any]:
    """Tam EDA, aykırı değer (IQR/Z-score), korelasyon ve VIF analizini çalıştırır."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_videos_df(source=source, db_path=db_path)
    if len(df) < 20:
        raise ValueError(f"EDA için en az 20 kayıt gerekli; mevcut: {len(df)}")

    feat_df = build_feature_matrix(df)
    combined = pd.concat([df.reset_index(drop=True), feat_df.reset_index(drop=True)], axis=1)

    # 1. Betimleyici istatistikler & eksik değerler
    descriptive_rows: List[Dict[str, Any]] = []
    outlier_rows: List[Dict[str, Any]] = []

    analysis_cols = list(EDA_NUMERIC_VARS) + [
        ("hook_char_len", "Kanca Uzunluğu (krk)"),
        ("hashtag_count", "Hashtag Sayısı"),
        ("trigger_word_count", "Tetikleyici Kelime Sayısı"),
        ("sentiment_intensity", "Duygusal Yoğunluk"),
    ]

    for col, label in analysis_cols:
        series = combined[col]
        if isinstance(series, pd.DataFrame):
            series = series.iloc[:, 0]
        s = series.astype(float)
        missing_n = int(s.isna().sum())
        clean = s.dropna()

        q1 = float(clean.quantile(0.25))
        q3 = float(clean.quantile(0.75))
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        iqr_outliers = int(((clean < lower_bound) | (clean > upper_bound)).sum())

        std_val = float(clean.std(ddof=1))
        if std_val > 1e-9:
            z_scores = np.abs((clean - float(clean.mean())) / std_val)
            z_outliers = int((z_scores > 3.0).sum())
        else:
            z_outliers = 0

        descriptive_rows.append(
            {
                "variable": col,
                "label_tr": label,
                "count": int(len(clean)),
                "missing": missing_n,
                "mean": round(float(clean.mean()), 3),
                "median": round(float(clean.median()), 3),
                "std": round(std_val, 3),
                "min": round(float(clean.min()), 3),
                "q1": round(q1, 3),
                "q3": round(q3, 3),
                "max": round(float(clean.max()), 3),
                "skewness": round(float(stats.skew(clean)), 3) if std_val > 1e-9 else 0.0,
                "kurtosis": round(float(stats.kurtosis(clean)), 3) if std_val > 1e-9 else 0.0,
            }
        )

        outlier_rows.append(
            {
                "variable": col,
                "label_tr": label,
                "q1": round(q1, 2),
                "q3": round(q3, 2),
                "iqr": round(iqr, 2),
                "iqr_lower": round(lower_bound, 2),
                "iqr_upper": round(upper_bound, 2),
                "iqr_outlier_count": iqr_outliers,
                "iqr_outlier_pct": round((iqr_outliers / max(len(clean), 1)) * 100.0, 2),
                "z3_outlier_count": z_outliers,
                "z3_outlier_pct": round((z_outliers / max(len(clean), 1)) * 100.0, 2),
            }
        )

    # Metin alanları boşluk kontrolü
    missing_text = {
        "empty_title": int((df["title"].fillna("").str.strip() == "").sum()),
        "empty_hook": int((df["hook_text"].fillna("").str.strip() == "").sum()),
        "empty_hashtags": int((df["hashtags"].fillna("").str.strip() == "").sum()),
    }

    # 2. Hedefle Pearson & Spearman korelasyonları + p-değerleri
    y_vir = df["virality_score"].astype(float).to_numpy()
    y_eng = df["engagement_rate"].astype(float).to_numpy()
    target_corrs: List[Dict[str, Any]] = []

    for col in CORR_FEATURE_SUBSET:
        x = feat_df[col].astype(float).to_numpy()
        if np.std(x) < 1e-9:
            continue
        p_r, p_p = stats.pearsonr(x, y_vir)
        s_r, s_p = stats.spearmanr(x, y_vir)
        e_r, _ = stats.pearsonr(x, y_eng)
        target_corrs.append(
            {
                "feature": col,
                "label_tr": FEATURE_LABELS_TR.get(col, col),
                "pearson_r_virality": round(float(p_r), 4),
                "pearson_p_value": float(f"{p_p:.2e}"),
                "spearman_rho_virality": round(float(s_r), 4),
                "spearman_p_value": float(f"{s_p:.2e}"),
                "pearson_r_engagement": round(float(e_r), 4),
                "significant_005": bool(p_p < 0.05),
            }
        )
    target_corrs.sort(key=lambda r: abs(r["pearson_r_virality"]), reverse=True)

    # 3. Korelasyon ısı haritası (seçili öznitelikler + hedefler)
    heat_cols = CORR_FEATURE_SUBSET[:10]
    heat_df = feat_df[heat_cols].copy()
    heat_df["virality_score"] = df["virality_score"].astype(float).values
    heat_df["engagement_rate"] = df["engagement_rate"].astype(float).values
    short_labels = {
        "has_question_hook": "Soru Kancası",
        "trigger_word_count": "Tetikleyici",
        "urgency_word_count": "Aciliyet",
        "has_number_hook": "Sayı/Liste",
        "hook_char_len": "Kanca Uz.",
        "hashtag_count": "Hashtag #",
        "hashtag_optimal_band": "Tag (3-5)",
        "excess_hashtags": "Tag (>5)",
        "sentiment_intensity": "Duygu Yoğ.",
        "emoji_count": "Emoji #",
        "virality_score": "Viralite",
        "engagement_rate": "Etkileşim %",
    }
    corr_matrix = heat_df.rename(columns=short_labels).corr(method="pearson")
    _plot_correlation_heatmap(corr_matrix, corr_plot_path)
    _plot_distributions(df, feat_df, dist_plot_path)

    # 4. VIF Analizi (tekrarlı olmayan temel sayısal öznitelikler)
    vif_cols = [
        "has_question_hook",
        "trigger_word_count",
        "urgency_word_count",
        "has_number_hook",
        "hook_char_len",
        "hashtag_count",
        "sentiment_polarity",
        "sentiment_intensity",
        "emoji_count",
        "uppercase_ratio",
        "is_prime_time",
        "is_dead_hours",
        "is_tiktok",
    ]
    vif_rows = _compute_vif(feat_df[vif_cols])

    source_counts = df["source"].value_counts().to_dict() if "source" in df.columns else {}
    report = {
        "n_samples": len(df),
        "source_filter": source or "all",
        "source_counts": {str(k): int(v) for k, v in source_counts.items()},
        "missing_text_fields": missing_text,
        "descriptive_stats": descriptive_rows,
        "outlier_analysis": outlier_rows,
        "target_correlations": target_corrs,
        "vif_analysis": vif_rows,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("EDA, korelasyon, aykırı değer ve VIF raporu kaydedildi -> %s", report_path)
    return report


if __name__ == "__main__":
    run_eda_analysis()
