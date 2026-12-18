"""Gerçek (scraped) vs. Sentetik (seed) Veri Kıyaslama ve Sim-to-Real Transfer Modülü.

Akademik Amaç:
1. Sentetik simülasyon (`seed`) ile canlı kazınan gerçek YouTube Shorts (`scraped`)
   verilerinin dağılım farklarını istatistiksel testlerle (Kolmogorov-Smirnov, Mann-Whitney U) ölçer.
2. Dört deneysel rejimde model başarısını karşılaştırır:
   - Seed → Seed (Sentetik Alan İçi)
   - Scraped → Scraped (Gerçek Veri Alan İçi)
   - Seed → Scraped (Sim-to-Real Çapraz Genelleme Transferi)
   - Hybrid (Seed + Scraped_Train) → Scraped_Test
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split

from src.config import (
    DB_PATH,
    MODELS_DIR,
    SOURCE_COMPARISON_PLOT_PATH,
    SOURCE_COMPARISON_REPORT_PATH,
)
from src.database import load_videos_df
from src.nlp.feature_extractor import build_feature_matrix

matplotlib.use("Agg")
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)


def _plot_source_comparison(
    seed_scores: np.ndarray,
    scraped_scores: np.ndarray,
    regime_rows: List[Dict[str, Any]],
    output_path: Path,
) -> None:
    """Sentetik vs. Gerçek dağılım ve 4 rejimli MAE/R² karşılaştırma grafiği."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")

    # Sol: Dağılım Karşılaştırması
    ax = axes[0]
    ax.set_facecolor("#FFFFFF")
    ax.hist(seed_scores, bins=24, density=True, alpha=0.52, color="#2563A6", edgecolor="#FFFFFF", label=f"Sentetik / Seed (n={len(seed_scores)})")
    ax.hist(scraped_scores, bins=20, density=True, alpha=0.58, color="#16836B", edgecolor="#FFFFFF", label=f"Gerçek / Scraped (n={len(scraped_scores)})")
    ax.axvline(float(np.mean(seed_scores)), color="#172B4D", linestyle="--", linewidth=1.2)
    ax.axvline(float(np.mean(scraped_scores)), color="#16836B", linestyle=":", linewidth=1.5)
    ax.set_title("Viralite Skoru Dağılımı: Sentetik vs. Gerçek", color="#172B4D", fontsize=10.5, fontweight="bold", loc="left")
    ax.set_xlabel("Viralite Skoru (0–100)", fontsize=9.2, color="#334155")
    ax.set_ylabel("Yoğunluk", fontsize=9.2, color="#334155")
    ax.legend(frameon=True, facecolor="#F4F6F9", edgecolor="#CBD5E1", fontsize=8.3)

    # Sağ: 4 Deneysel Rejim Test MAE Karşılaştırması
    ax2 = axes[1]
    ax2.set_facecolor("#FFFFFF")
    labels = [r["regime"] for r in regime_rows][::-1]
    maes = [r["mae"] for r in regime_rows][::-1]
    r2s = [r["r2"] for r in regime_rows][::-1]
    bar_colors = ["#16836B", "#C86D1F", "#2563A6", "#64748B"][: len(labels)]

    bars = ax2.barh(labels, maes, color=bar_colors, height=0.56, edgecolor="#172B4D", linewidth=0.3)
    ax2.set_title("Deneysel Rejimlere Göre Test MAE (Düşük = İyi)", color="#172B4D", fontsize=10.5, fontweight="bold", loc="left")
    ax2.set_xlabel("Ortalama Mutlak Hata — MAE (Puan)", fontsize=9.2, color="#334155")
    ax2.set_xlim(0, max(maes) * 1.32 if maes else 10)

    for bar, mae_v, r2_v in zip(bars, maes, r2s):
        ax2.text(
            mae_v + max(maes) * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"MAE={mae_v:.2f} | R²={r2_v:.3f}",
            va="center",
            color="#172B4D",
            fontsize=8.2,
            fontweight="bold",
        )

    for a in axes:
        a.tick_params(colors="#334155", labelsize=8.6)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        for sp in ("bottom", "left"):
            a.spines[sp].set_color("#94A3B8")
        a.grid(linestyle=":", alpha=0.5, color="#CBD5E1")

    plt.tight_layout(pad=1.5)
    fig.savefig(output_path, dpi=150, facecolor="#FFFFFF")
    plt.close(fig)


def run_source_comparison(
    min_scraped: int = 30,
    db_path: Path = DB_PATH,
    report_path: Path = SOURCE_COMPARISON_REPORT_PATH,
    plot_path: Path = SOURCE_COMPARISON_PLOT_PATH,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Gerçek (scraped) ve sentetik (seed) veri setlerini istatistiksel ve ML açısından kıyaslar."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df_seed = load_videos_df(source="seed", verified_only=True, db_path=db_path)
    df_scraped = load_videos_df(source="scraped", verified_only=True, db_path=db_path)

    now_iso = datetime.now(timezone.utc).isoformat()
    if len(df_scraped) < min_scraped or len(df_seed) < min_scraped:
        status_report = {
            "generated_at": now_iso,
            "status": "insufficient_scraped_data",
            "seed_count": int(len(df_seed)),
            "scraped_verified_count": int(len(df_scraped)),
            "min_required": int(min_scraped),
            "recommended_target": 500,
            "message": (
                f"Gerçek vs. Sentetik kıyaslaması için en az {min_scraped} doğrulanmış canlı kazınmış "
                f"video gereklidir (mevcut: {len(df_scraped)}). "
                "Gerçek veri toplamak için terminalde `python -m src.scraper.youtube_shorts_scraper --mode http --max-per-query 25` "
                "komutunu çalıştırın veya Deneyler sayfasından gerçek CSV verisi içe aktarın."
            ),
            "distribution_tests": [],
            "regime_benchmarks": [],
        }
        report_path.write_text(json.dumps(status_report, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("Kaynak kıyaslaması beklemede: doğrulanmış scraped=%d (en az %d gerekli).", len(df_scraped), min_scraped)
        return status_report

    X_seed = build_feature_matrix(df_seed)
    X_scraped = build_feature_matrix(df_scraped)
    y_seed = df_seed["virality_score"].astype(float).to_numpy()
    y_scraped = df_scraped["virality_score"].astype(float).to_numpy()

    # 1. İstatistiksel Dağılım Karşılaştırması (KS-Testi & Mann-Whitney U)
    dist_vars = [
        ("virality_score", "Viralite Skoru (0–100)", y_seed, y_scraped),
        ("engagement_rate", "Etkileşim Oranı (%)", df_seed["engagement_rate"].astype(float).to_numpy(), df_scraped["engagement_rate"].astype(float).to_numpy()),
        ("log10_views", "log10(İzlenme)", np.log10(df_seed["views"].clip(lower=1).astype(float).to_numpy()), np.log10(df_scraped["views"].clip(lower=1).astype(float).to_numpy())),
        ("hashtag_count", "Hashtag Sayısı", X_seed["hashtag_count"].to_numpy(), X_scraped["hashtag_count"].to_numpy()),
        ("hook_char_len", "Kanca Uzunluğu (krk)", X_seed["hook_char_len"].to_numpy(), X_scraped["hook_char_len"].to_numpy()),
        ("has_question_hook", "Soru Kancası Oranı", X_seed["has_question_hook"].to_numpy(), X_scraped["has_question_hook"].to_numpy()),
    ]
    dist_rows: List[Dict[str, Any]] = []
    for var_key, label, s_arr, r_arr in dist_vars:
        ks_stat, ks_p = stats.ks_2samp(s_arr, r_arr)
        _, mw_p = stats.mannwhitneyu(s_arr, r_arr, alternative="two-sided")
        dist_rows.append(
            {
                "variable": var_key,
                "label_tr": label,
                "seed_mean": round(float(np.mean(s_arr)), 3),
                "scraped_mean": round(float(np.mean(r_arr)), 3),
                "seed_median": round(float(np.median(s_arr)), 3),
                "scraped_median": round(float(np.median(r_arr)), 3),
                "ks_stat": round(float(ks_stat), 4),
                "ks_p_value": float(f"{ks_p:.3e}"),
                "mw_p_value": float(f"{mw_p:.3e}"),
                "significantly_different": bool(ks_p < 0.05),
            }
        )

    # 2. Dört Deneysel Rejim Kıyaslaması
    n_splits_real = min(5, max(3, len(df_scraped) // 10))
    cv_seed = KFold(n_splits=5, shuffle=True, random_state=random_state)
    cv_real = KFold(n_splits=n_splits_real, shuffle=True, random_state=random_state)

    Xs_tr, Xs_te, ys_tr, ys_te = train_test_split(X_seed, y_seed, test_size=0.2, random_state=random_state)
    Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(X_scraped, y_scraped, test_size=0.2, random_state=random_state)

    def _make_model() -> HistGradientBoostingRegressor:
        return HistGradientBoostingRegressor(max_iter=200, max_depth=6, learning_rate=0.05, random_state=random_state)

    # Rejim A: Seed -> Seed
    m_seed = _make_model()
    seed_cv_r2 = float(np.mean(cross_val_score(m_seed, Xs_tr, ys_tr, cv=cv_seed, scoring="r2", n_jobs=-1)))
    m_seed.fit(Xs_tr, ys_tr)
    p_ss = m_seed.predict(Xs_te)

    # Rejim B: Scraped -> Scraped (Gerçek Alan İçi)
    m_real = _make_model()
    real_cv_r2 = float(np.mean(cross_val_score(m_real, Xr_tr, yr_tr, cv=cv_real, scoring="r2", n_jobs=-1)))
    m_real.fit(Xr_tr, yr_tr)
    p_rr = m_real.predict(Xr_te)

    # Rejim C: Seed -> Scraped (Sim-to-Real Transfer)
    p_sr = m_seed.predict(X_scraped)

    # Rejim D: Hybrid (Seed + Scraped_Train) -> Scraped_Test
    X_hyb_tr = pd.concat([Xs_tr, Xr_tr], axis=0, ignore_index=True)
    y_hyb_tr = np.concatenate([ys_tr, yr_tr])
    m_hyb = _make_model()
    m_hyb.fit(X_hyb_tr, y_hyb_tr)
    p_hr = m_hyb.predict(Xr_te)

    regime_rows = [
        {
            "regime": "Seed → Seed (Sentetik)",
            "train_source": f"seed ({len(Xs_tr)})",
            "eval_source": f"seed_test ({len(Xs_te)})",
            "cv_r2": round(seed_cv_r2, 4),
            "r2": round(float(r2_score(ys_te, p_ss)), 4),
            "mae": round(float(mean_absolute_error(ys_te, p_ss)), 3),
            "rmse": round(float(np.sqrt(mean_squared_error(ys_te, p_ss))), 3),
        },
        {
            "regime": "Scraped → Scraped (Gerçek)",
            "train_source": f"scraped ({len(Xr_tr)})",
            "eval_source": f"scraped_test ({len(Xr_te)})",
            "cv_r2": round(real_cv_r2, 4),
            "r2": round(float(r2_score(yr_te, p_rr)), 4),
            "mae": round(float(mean_absolute_error(yr_te, p_rr)), 3),
            "rmse": round(float(np.sqrt(mean_squared_error(yr_te, p_rr))), 3),
        },
        {
            "regime": "Seed → Scraped (Sim-to-Real)",
            "train_source": f"seed ({len(Xs_tr)})",
            "eval_source": f"scraped_all ({len(X_scraped)})",
            "cv_r2": None,
            "r2": round(float(r2_score(y_scraped, p_sr)), 4),
            "mae": round(float(mean_absolute_error(y_scraped, p_sr)), 3),
            "rmse": round(float(np.sqrt(mean_squared_error(y_scraped, p_sr))), 3),
        },
        {
            "regime": "Hybrid → Scraped (Birleşik)",
            "train_source": f"seed+scraped ({len(X_hyb_tr)})",
            "eval_source": f"scraped_test ({len(Xr_te)})",
            "cv_r2": None,
            "r2": round(float(r2_score(yr_te, p_hr)), 4),
            "mae": round(float(mean_absolute_error(yr_te, p_hr)), 3),
            "rmse": round(float(np.sqrt(mean_squared_error(yr_te, p_hr))), 3),
        },
    ]

    _plot_source_comparison(y_seed, y_scraped, regime_rows, plot_path)

    report = {
        "generated_at": now_iso,
        "status": "ready",
        "seed_count": int(len(df_seed)),
        "scraped_verified_count": int(len(df_scraped)),
        "min_required": int(min_scraped),
        "recommended_target": 500,
        "distribution_tests": dist_rows,
        "regime_benchmarks": regime_rows,
        "scientific_summary": (
            f"Gerçek (n={len(df_scraped)}) ve sentetik (n={len(df_seed)}) veri setleri karşılaştırıldı. "
            f"Gerçek alan içi MAE = {regime_rows[1]['mae']} (R² = {regime_rows[1]['r2']}), "
            f"Sim-to-Real transfer MAE = {regime_rows[2]['mae']} (R² = {regime_rows[2]['r2']}), "
            f"Hibrit (Seed+Scraped) gerçek test MAE = {regime_rows[3]['mae']} olarak ölçüldü."
        ),
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Gerçek vs. Sentetik kıyaslama raporu kaydedildi -> %s", report_path)
    return report


if __name__ == "__main__":
    run_source_comparison()
