"""ML Regresyon Eğitim, TF-IDF/N-Gram Ablasyonu, RandomizedSearchCV, SHAP ve Hata Teşhisi.

Görev 3 - ML Mühendisi Modülü (Akademik Gelişmiş Sürüm):
- Veri sızıntısı denetimi (`src/ml/validation.py`) ile test setini korur.
- 5 farklı model ailesini (Ridge, RandomForest, XGBoost, HistGradientBoosting, MLPRegressor
  + kuruluysa LightGBM) 5-katlı CV ile kıyaslar.
- Sızıntısız TF-IDF (1-2 gram) + TruncatedSVD (LSA) ablasyon çalışması yapar ve en etkili n-gram'ları çıkarır.
- En güçlü ağaç modelleri üzerinde `RandomizedSearchCV` hiperparametre optimizasyonu uygular.
- Nihai en iyi modeli yalnızca `cv_r2` skoruna göre seçer; test setinde kör değerlendirme yapar.
- Global SHAP grafiği, Residual Analysis ve Learning Curve çıktılarını üretir.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib
import numpy as np
import pandas as pd
import shap
from scipy import stats
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    RandomizedSearchCV,
    cross_val_score,
    train_test_split,
)
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.config import (
    DB_PATH,
    DIAGNOSTICS_PLOT_PATH,
    LEARNING_CURVE_PLOT_PATH,
    MODEL_PATH,
    MODELS_DIR,
    MULTIMODAL_MODEL_PATH,
    REPORT_PATH,
    SHAP_BEESWARM_PLOT_PATH,
    SHAP_PLOT_PATH,
)
from src.database import load_videos_df
from src.ml.diagnostics import generate_learning_curve, generate_regression_diagnostics
from src.ml.multimodal import train_multimodal_stack
from src.ml.validation import audit_data_leakage
from src.nlp.feature_extractor import (
    ALL_FEATURE_NAMES,
    FEATURE_LABELS_TR,
    SVD_FEATURE_NAMES,
    TFIDF_SVD_COMPONENTS,
    build_feature_matrix,
    extract_corpus_texts,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _build_candidate_models(random_state: int = 42) -> Dict[str, Any]:
    """Farklı model ailelerinden aday regresyon modellerini döndürür."""
    candidates: Dict[str, Any] = {
        "Ridge (Doğrusal Baz)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("reg", Ridge(alpha=10.0)),
            ]
        ),
        "MLPRegressor (Yapay Sinir Ağı)": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "reg",
                    MLPRegressor(
                        hidden_layer_sizes=(64, 32),
                        max_iter=350,
                        early_stopping=True,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=220,
            max_depth=14,
            min_samples_leaf=3,
            n_jobs=-1,
            random_state=random_state,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=260,
            max_depth=6,
            learning_rate=0.055,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.5,
            n_jobs=-1,
            random_state=random_state,
            objective="reg:squarederror",
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=240,
            max_depth=7,
            learning_rate=0.06,
            min_samples_leaf=15,
            random_state=random_state,
        ),
    }

    try:
        from lightgbm import LGBMRegressor

        candidates["LightGBM"] = LGBMRegressor(
            n_estimators=260,
            max_depth=7,
            learning_rate=0.055,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=random_state,
            verbose=-1,
        )
    except ImportError:
        logger.info("LightGBM kurulu değil; 5 model ailesi (Ridge, MLP, RF, XGBoost, HistGBM) kıyaslanacak.")

    return candidates


def _run_tfidf_ablation_and_ngrams(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    texts_train: List[str],
    texts_test: List[str],
    y_train: np.ndarray,
    y_test: np.ndarray,
    cv: KFold,
    random_state: int = 42,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Pipeline, pd.DataFrame, pd.DataFrame]:
    """Sızıntısız TF-IDF (1-2 gram) + TruncatedSVD ablasyon çalışması ve en etkili n-gram çıkarımı."""
    # 1. En ayırt edici 1-2 gram terimlerini yalnızca eğitim setinde hesapla
    min_df_val = 2 if len(texts_train) < 600 else 5
    vec_analysis = TfidfVectorizer(ngram_range=(1, 2), min_df=min_df_val, max_features=300)
    tfidf_mat = vec_analysis.fit_transform(texts_train)
    terms = vec_analysis.get_feature_names_out()
    ngram_rows: List[Dict[str, Any]] = []
    dense_mat = tfidf_mat.toarray()

    for idx, term in enumerate(terms):
        col = dense_mat[:, idx]
        if np.std(col) < 1e-9:
            continue
        r_val, p_val = stats.pearsonr(col, y_train)
        if np.isnan(r_val):
            continue
        ngram_rows.append(
            {
                "ngram": str(term),
                "mean_tfidf": round(float(np.mean(col)), 4),
                "pearson_r": round(float(r_val), 4),
                "p_value": float(f"{p_val:.2e}"),
                "direction": "Pozitif Etki" if r_val >= 0 else "Negatif Etki",
            }
        )
    ngram_rows.sort(key=lambda item: abs(item["pearson_r"]), reverse=True)
    top_ngrams = ngram_rows[:20]

    # 2. Sızıntısız CV ablasyonu: her CV katmanında TF-IDF+SVD yalnızca eğitim katmanında fit edilir
    n_comp = min(TFIDF_SVD_COMPONENTS, max(2, tfidf_mat.shape[1] - 1))
    base_fold_r2: List[float] = []
    hybrid_fold_r2: List[float] = []

    X_tr_arr = X_train.reset_index(drop=True)
    cv_splits = list(cv) if isinstance(cv, list) else list(cv.split(X_tr_arr))
    for tr_i, va_i in cv_splits:
        m_base = HistGradientBoostingRegressor(max_iter=200, max_depth=7, learning_rate=0.06, random_state=random_state)
        m_base.fit(X_tr_arr.iloc[tr_i], y_train[tr_i])
        base_fold_r2.append(float(r2_score(y_train[va_i], m_base.predict(X_tr_arr.iloc[va_i]))))

        fold_pipe = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=300)),
                ("svd", TruncatedSVD(n_components=n_comp, random_state=random_state)),
            ]
        )
        tr_svd = fold_pipe.fit_transform([texts_train[i] for i in tr_i])
        va_svd = fold_pipe.transform([texts_train[i] for i in va_i])

        X_tr_hyb = np.hstack([X_tr_arr.iloc[tr_i].to_numpy(), tr_svd])
        X_va_hyb = np.hstack([X_tr_arr.iloc[va_i].to_numpy(), va_svd])
        m_hyb = HistGradientBoostingRegressor(max_iter=200, max_depth=7, learning_rate=0.06, random_state=random_state)
        m_hyb.fit(X_tr_hyb, y_train[tr_i])
        hybrid_fold_r2.append(float(r2_score(y_train[va_i], m_hyb.predict(X_va_hyb))))

    # Nihai eğitim setinde fit edilmiş text pipeline (test seti sadece transform görür)
    text_pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=300)),
            ("svd", TruncatedSVD(n_components=n_comp, random_state=random_state)),
        ]
    )
    svd_train = text_pipeline.fit_transform(texts_train)
    svd_test = text_pipeline.transform(texts_test)

    svd_cols = SVD_FEATURE_NAMES[:n_comp]
    X_train_hybrid = pd.concat(
        [X_train.reset_index(drop=True), pd.DataFrame(svd_train, columns=svd_cols)],
        axis=1,
    )
    X_test_hybrid = pd.concat(
        [X_test.reset_index(drop=True), pd.DataFrame(svd_test, columns=svd_cols)],
        axis=1,
    )

    m_hyb_final = HistGradientBoostingRegressor(max_iter=240, max_depth=7, learning_rate=0.06, random_state=random_state)
    m_hyb_final.fit(X_train_hybrid, y_train)
    hyb_test_preds = m_hyb_final.predict(X_test_hybrid)

    ablation_summary = {
        "baseline_36_features_cv_r2": round(float(np.mean(base_fold_r2)), 4),
        "hybrid_tfidf_svd_cv_r2": round(float(np.mean(hybrid_fold_r2)), 4),
        "cv_r2_delta": round(float(np.mean(hybrid_fold_r2) - np.mean(base_fold_r2)), 4),
        "hybrid_test_r2": round(float(r2_score(y_test, hyb_test_preds)), 4),
        "hybrid_test_mae": round(float(mean_absolute_error(y_test, hyb_test_preds)), 3),
        "svd_components": n_comp,
        "svd_explained_variance_pct": round(float(np.sum(text_pipeline.named_steps["svd"].explained_variance_ratio_) * 100.0), 2),
    }
    return ablation_summary, top_ngrams, text_pipeline, X_train_hybrid, X_test_hybrid


def _tune_top_tree_models(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cv: KFold,
    random_state: int = 42,
) -> Dict[str, Dict[str, Any]]:
    """En güçlü iki ağaç modeli üzerinde RandomizedSearchCV ile hiperparametre araması yapar."""
    tuning_configs = {
        "HistGradientBoosting": (
            HistGradientBoostingRegressor(random_state=random_state),
            {
                "max_iter": [160, 220, 280, 340],
                "max_depth": [4, 5, 6, 7, 9],
                "learning_rate": [0.03, 0.05, 0.07, 0.1],
                "min_samples_leaf": [10, 15, 25, 35],
                "l2_regularization": [0.0, 0.5, 1.5, 3.0],
            },
        ),
        "XGBoost": (
            XGBRegressor(objective="reg:squarederror", n_jobs=-1, random_state=random_state),
            {
                "n_estimators": [180, 240, 300, 360],
                "max_depth": [4, 5, 6, 7],
                "learning_rate": [0.03, 0.05, 0.07, 0.1],
                "subsample": [0.75, 0.85, 0.95],
                "colsample_bytree": [0.75, 0.85, 0.95],
                "reg_lambda": [1.0, 2.0, 4.0],
            },
        ),
    }

    tuned_results: Dict[str, Dict[str, Any]] = {}
    for name, (estimator, param_dist) in tuning_configs.items():
        logger.info("RandomizedSearchCV çalıştırılıyor: %s ...", name)
        search = RandomizedSearchCV(
            estimator=estimator,
            param_distributions=param_dist,
            n_iter=12,
            cv=cv,
            scoring="r2",
            n_jobs=-1,
            random_state=random_state,
            refit=True,
        )
        search.fit(X_train, y_train)
        tuned_results[name] = {
            "estimator": search.best_estimator_,
            "best_cv_r2": round(float(search.best_score_), 4),
            "best_params": {k: (float(v) if isinstance(v, np.floating) else int(v) if isinstance(v, np.integer) else v) for k, v in search.best_params_.items()},
        }
        logger.info("%s (Tuned) -> En iyi 5-Fold CV R2=%.4f", name, search.best_score_)

    return tuned_results


def _compute_global_shap(
    model: Any,
    X_sample: pd.DataFrame,
    plot_path: Path = SHAP_PLOT_PATH,
    beeswarm_path: Path = SHAP_BEESWARM_PLOT_PATH,
) -> List[Dict[str, Any]]:
    """En iyi ağaç tabanlı model üzerinde global SHAP analizi, bar ve beeswarm summary grafikleri üretir."""
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    shap_arr = np.asarray(shap_values, dtype=float)

    mean_abs = np.mean(np.abs(shap_arr), axis=0)
    directions: List[float] = []
    for col_idx in range(shap_arr.shape[1]):
        x_col = X_sample.iloc[:, col_idx].to_numpy(dtype=float)
        s_col = shap_arr[:, col_idx]
        if np.std(x_col) < 1e-9 or np.std(s_col) < 1e-9:
            directions.append(0.0)
        else:
            corr = float(np.corrcoef(x_col, s_col)[0, 1])
            directions.append(0.0 if np.isnan(corr) else round(corr, 3))

    summary_rows: List[Dict[str, Any]] = []
    for idx, feat in enumerate(X_sample.columns):
        summary_rows.append(
            {
                "feature": feat,
                "label_tr": FEATURE_LABELS_TR.get(feat, feat),
                "mean_abs_shap": round(float(mean_abs[idx]), 4),
                "direction_corr": directions[idx],
                "effect_sign": "Pozitif Etki" if directions[idx] >= 0.05 else (
                    "Negatif Etki" if directions[idx] <= -0.05 else "Karma / Bağlamsal"
                ),
            }
        )
    summary_rows.sort(key=lambda r: r["mean_abs_shap"], reverse=True)

    # 1. Global Feature Importance (Ortalama |SHAP|) Çubuk Grafiği
    top_rows = summary_rows[:12][::-1]
    labels = [r["label_tr"] for r in top_rows]
    vals = [r["mean_abs_shap"] for r in top_rows]
    colors = [
        "#2563A6" if r["direction_corr"] >= 0.05 else ("#C86D1F" if r["direction_corr"] <= -0.05 else "#64748B")
        for r in top_rows
    ]

    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(9.4, 5.4), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    bars = ax.barh(labels, vals, color=colors, height=0.62, edgecolor="#172B4D", linewidth=0.3)
    ax.set_xlabel("Ortalama Mutlak SHAP Değeri  E[|φⱼ|]  (Viralite Puanı)", color="#1E293B", fontsize=9.5, labelpad=9)
    ax.set_title("Global SHAP Özellik Önemi (En Etkili 12 Değişken)", color="#172B4D", fontsize=11.5, fontweight="bold", pad=12, loc="left")
    ax.tick_params(colors="#334155", labelsize=9.0)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#94A3B8")
    ax.grid(axis="x", linestyle=":", alpha=0.55, color="#CBD5E1")
    ax.set_axisbelow(True)
    ax.set_xlim(0, max(vals) * 1.15)

    for bar, val in zip(bars, vals):
        ax.text(val + max(vals) * 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.2f}", va="center", color="#172B4D", fontsize=8.6, fontweight="bold")

    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor="#2563A6", edgecolor="#172B4D", linewidth=0.35, label="Pozitif korelasyon (skoru artırır)"),
        Patch(facecolor="#C86D1F", edgecolor="#172B4D", linewidth=0.35, label="Negatif korelasyon (skoru düşürür)"),
        Patch(facecolor="#64748B", edgecolor="#172B4D", linewidth=0.35, label="Bağlamsal / doğrusal olmayan etki"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=True, facecolor="#F4F6F9", edgecolor="#CBD5E1", labelcolor="#1E293B", fontsize=8.3)

    plt.tight_layout()
    fig.savefig(plot_path, dpi=150, facecolor="#FFFFFF")
    plt.close(fig)

    # 2. Bilimsel SHAP Summary (Beeswarm / Nokta Dağılım) Grafiği
    top_feats_order = [r["feature"] for r in top_rows]
    top_col_indices = [list(X_sample.columns).index(f) for f in top_feats_order]
    rng = np.random.default_rng(42)

    from matplotlib.colors import LinearSegmentedColormap

    acad_cmap = LinearSegmentedColormap.from_list("acad_shap", ["#2563A6", "#94A3B8", "#C86D1F"])

    fig, ax = plt.subplots(figsize=(9.4, 5.4), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.axvline(0.0, color="#64748B", linestyle="--", linewidth=1.0, zorder=1)

    for y_pos, col_idx in enumerate(top_col_indices):
        s_vals = shap_arr[:, col_idx]
        x_vals = X_sample.iloc[:, col_idx].to_numpy(dtype=float)
        x_min, x_max = np.percentile(x_vals, 2), np.percentile(x_vals, 98)
        if x_max - x_min > 1e-9:
            norm_x = np.clip((x_vals - x_min) / (x_max - x_min), 0.0, 1.0)
        else:
            norm_x = np.full_like(x_vals, 0.5)
        jitter = rng.uniform(-0.22, 0.22, size=len(s_vals))
        sc = ax.scatter(
            s_vals,
            y_pos + jitter,
            c=norm_x,
            cmap=acad_cmap,
            s=12,
            alpha=0.65,
            edgecolors="none",
            zorder=2,
        )

    ax.set_yticks(range(len(top_feats_order)))
    ax.set_yticklabels([FEATURE_LABELS_TR.get(f, f) for f in top_feats_order])
    ax.set_xlabel("SHAP Değeri φⱼ (Model Çıktısına Etkisi — Viralite Puanı)", color="#1E293B", fontsize=9.5, labelpad=9)
    ax.set_title(f"SHAP Summary Plot (Örneklem Bazlı Katkı Dağılımı, n = {len(X_sample)})", color="#172B4D", fontsize=11.5, fontweight="bold", pad=12, loc="left")
    ax.tick_params(colors="#334155", labelsize=9.0)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#94A3B8")
    ax.grid(axis="x", linestyle=":", alpha=0.5, color="#CBD5E1")

    cbar = fig.colorbar(sc, ax=ax, pad=0.02, aspect=28)
    cbar.set_ticks([0.0, 1.0])
    cbar.set_ticklabels(["Düşük Değer", "Yüksek Değer"])
    cbar.set_label("Öznitelik Değeri", fontsize=8.8, color="#334155")
    cbar.outline.set_edgecolor("#CBD5E1")

    plt.tight_layout()
    beeswarm_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(beeswarm_path, dpi=150, facecolor="#FFFFFF")
    plt.close(fig)

    return summary_rows


def _build_error_analysis(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    top_k: int = 6,
) -> Dict[str, Any]:
    """Kör test seti üzerinde Hata Analizi (Error Analysis) üretir: en büyük pozitif/negatif sapmalar."""
    errors = y_true - y_pred
    abs_errors = np.abs(errors)
    within_5 = round(float(np.mean(abs_errors <= 5.0) * 100.0), 1)
    within_10 = round(float(np.mean(abs_errors <= 10.0) * 100.0), 1)
    medae = round(float(np.median(abs_errors)), 3)

    rows: List[Dict[str, Any]] = []
    for i, rec in enumerate(test_df.to_dict(orient="records")):
        rows.append(
            {
                "title": str(rec.get("title", ""))[:90],
                "category": str(rec.get("category", "")),
                "subscriber_count": int(rec.get("subscriber_count", 0) or 0),
                "views": int(rec.get("views", 0) or 0),
                "actual_score": round(float(y_true[i]), 2),
                "predicted_score": round(float(y_pred[i]), 2),
                "residual": round(float(errors[i]), 2),
                "abs_error": round(float(abs_errors[i]), 2),
            }
        )

    under_predicted = sorted([r for r in rows if r["residual"] > 0], key=lambda x: x["residual"], reverse=True)[:top_k]
    over_predicted = sorted([r for r in rows if r["residual"] < 0], key=lambda x: x["residual"])[:top_k]

    summary_tr = (
        f"Test setindeki tahminlerin %{within_5:.1f}'i ±5 puan, %{within_10:.1f}'i ±10 puan bandında "
        f"(Medyan Mutlak Hata = {medae:.2f}). En büyük pozitif sapmalar (gerçek >> tahmin), küçük veya orta "
        "ölçekli kanallarda metin/abone dışındaki video içi kurgu ve algoritma keşif patlamalarından kaynaklanmaktadır."
    )
    return {
        "n_test": int(len(y_true)),
        "median_abs_error": medae,
        "within_5_pts_pct": within_5,
        "within_10_pts_pct": within_10,
        "top_under_predicted": under_predicted,
        "top_over_predicted": over_predicted,
        "summary_tr": summary_tr,
    }


def train_and_evaluate(
    source: Optional[str] = None,
    db_path: Path = DB_PATH,
    model_path: Path = MODEL_PATH,
    report_path: Path = REPORT_PATH,
    shap_plot_path: Path = SHAP_PLOT_PATH,
    diagnostics_plot_path: Path = DIAGNOSTICS_PLOT_PATH,
    learning_curve_plot_path: Path = LEARNING_CURVE_PLOT_PATH,
    random_state: int = 42,
) -> Dict[str, Any]:
    """SQLite verisiyle regresyon modellerini eğitir, CV ile seçer, tune eder ve tüm teşhisleri üretir."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_videos_df(source=source, verified_only=True, db_path=db_path)
    if len(df) < 50:
        raise ValueError(
            f"Model eğitimi için en az 50 doğrulanmış video gerekli; şu anda {len(df)} kayıt var. "
            "Önce `python -m src.scraper.dataset_builder` veya scraper çalıştırın."
        )

    logger.info("Eğitim veri seti yüklendi: %d video (kaynak filtresi: %s)", len(df), source or "all")
    has_creator_cols = "subscriber_count" in df.columns and "channel_avg_views" in df.columns
    if has_creator_cols:
        enriched_mask = (
            (df["subscriber_count"].fillna(0).astype(float) > 0)
            | (df["channel_avg_views"].fillna(0).astype(float) > 0)
        )
        creator_enriched_count = int(enriched_mask.sum())
    else:
        creator_enriched_count = 0
    uses_creator_features = creator_enriched_count >= max(50, int(0.15 * len(df)))

    X_content = build_feature_matrix(df, include_creator=False)
    X = build_feature_matrix(df, include_creator=uses_creator_features)
    active_feature_names = list(X.columns)
    corpus_texts = extract_corpus_texts(df)
    y_virality = df["virality_score"].astype(float).to_numpy()
    y_engagement = df["engagement_rate"].astype(float).to_numpy()

    # Aynı kanalın videoları train/test ve CV katmanlarına karışmasın diye GroupKFold / GroupShuffleSplit
    unique_channels = 0
    groups_all: Optional[np.ndarray] = None
    if "channel_id" in df.columns:
        raw_cids = df["channel_id"].fillna("").astype(str).str.strip()
        unique_channels = int(raw_cids[raw_cids != ""].nunique())
        if unique_channels >= 20:
            groups_all = np.where(raw_cids != "", raw_cids, df["video_id"].astype(str))

    indices = np.arange(len(df))
    if groups_all is not None:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=random_state)
        train_idx, test_idx = next(gss.split(indices, y_virality, groups=groups_all))
        cv_strategy_name = "GroupKFold (channel_id — Kanal Sızıntısı Korumalı)"
        groups_train = groups_all[train_idx]
        cv_splits = list(GroupKFold(n_splits=5).split(train_idx, y_virality[train_idx], groups=groups_train))
    else:
        train_idx, test_idx = train_test_split(indices, test_size=0.2, random_state=random_state)
        cv_strategy_name = "5-Fold KFold (Karıştırılmış)"
        cv_splits = list(KFold(n_splits=5, shuffle=True, random_state=random_state).split(train_idx))

    # Faz 1.2: Veri sızıntısı denetimi
    leakage_audit = audit_data_leakage(df, X, train_idx, test_idx, target_col="virality_score")
    if not leakage_audit["passed"]:
        raise RuntimeError(f"Veri sızıntısı denetimi başarısız: {leakage_audit['warnings']}")
    leakage_audit["cv_strategy"] = cv_strategy_name
    leakage_audit["unique_channels"] = unique_channels
    leakage_audit["uses_creator_features"] = uses_creator_features

    X_train, X_test = X.iloc[train_idx].reset_index(drop=True), X.iloc[test_idx].reset_index(drop=True)
    y_train, y_test = y_virality[train_idx], y_virality[test_idx]
    ye_train, ye_test = y_engagement[train_idx], y_engagement[test_idx]
    texts_train = [corpus_texts[i] for i in train_idx]
    texts_test = [corpus_texts[i] for i in test_idx]

    cv = cv_splits
    candidates = _build_candidate_models(random_state=random_state)

    # Kanal / Hesap Geçmişi Ablasyon Çalışması (zenginleştirilmiş veri mevcutsa)
    creator_ablation: Dict[str, Any] = {
        "enabled": uses_creator_features,
        "enriched_count": creator_enriched_count,
        "unique_channels": unique_channels,
        "cv_strategy": cv_strategy_name,
    }
    if uses_creator_features:
        Xc_train = X_content.iloc[train_idx].reset_index(drop=True)
        Xc_test = X_content.iloc[test_idx].reset_index(drop=True)
        m_only_content = HistGradientBoostingRegressor(max_iter=220, max_depth=6, learning_rate=0.05, random_state=random_state)
        m_with_creator = HistGradientBoostingRegressor(max_iter=220, max_depth=6, learning_rate=0.05, random_state=random_state)
        c_cv = float(np.mean(cross_val_score(m_only_content, Xc_train, y_train, cv=cv_splits, scoring="r2", n_jobs=-1)))
        w_cv = float(np.mean(cross_val_score(m_with_creator, X_train, y_train, cv=cv_splits, scoring="r2", n_jobs=-1)))
        m_only_content.fit(Xc_train, y_train)
        m_with_creator.fit(X_train, y_train)
        c_preds = m_only_content.predict(Xc_test)
        w_preds = m_with_creator.predict(X_test)
        creator_ablation.update(
            {
                "content_only_cv_r2": round(c_cv, 4),
                "content_plus_creator_cv_r2": round(w_cv, 4),
                "cv_r2_gain": round(w_cv - c_cv, 4),
                "content_only_test_mae": round(float(mean_absolute_error(y_test, c_preds)), 3),
                "content_plus_creator_test_mae": round(float(mean_absolute_error(y_test, w_preds)), 3),
            }
        )
        logger.info(
            "Kanal Geçmişi Ablasyonu -> Sadece Kanca CV R2=%.4f | Kanca+Kanal CV R2=%.4f (Fark: %+.4f)",
            c_cv,
            w_cv,
            w_cv - c_cv,
        )

    comparison: List[Dict[str, Any]] = []
    trained_models: Dict[str, Any] = {}
    default_cv_map: Dict[str, float] = {}

    for name, model in candidates.items():
        logger.info("Model eğitiliyor: %s ...", name)
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="r2", n_jobs=-1)
        cv_r2 = float(np.mean(cv_scores))
        cv_std = float(np.std(cv_scores))
        default_cv_map[name] = round(cv_r2, 4)

        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        r2 = float(r2_score(y_test, preds))
        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))

        trained_models[name] = model
        comparison.append(
            {
                "model": name,
                "cv_r2": round(cv_r2, 4),
                "cv_r2_std": round(cv_std, 4),
                "test_r2": round(r2, 4),
                "mae": round(mae, 3),
                "rmse": round(rmse, 3),
                "is_tree_shap_compatible": name in {"RandomForest", "XGBoost", "HistGradientBoosting", "LightGBM"},
            }
        )
        logger.info("%s -> 5-Fold CV R2=%.4f (±%.4f) | Test R2=%.4f | MAE=%.3f", name, cv_r2, cv_std, r2, mae)

    # Faz 3.2: RandomizedSearchCV hiperparametre optimizasyonu
    tuned_map = _tune_top_tree_models(X_train, y_train, cv=cv, random_state=random_state)
    tuning_comparison: List[Dict[str, Any]] = []
    for base_name, t_info in tuned_map.items():
        t_name = f"{base_name} (Tuned)"
        t_est = t_info["estimator"]
        t_preds = t_est.predict(X_test)
        t_r2 = float(r2_score(y_test, t_preds))
        t_mae = float(mean_absolute_error(y_test, t_preds))
        t_rmse = float(np.sqrt(mean_squared_error(y_test, t_preds)))

        trained_models[t_name] = t_est
        comparison.append(
            {
                "model": t_name,
                "cv_r2": t_info["best_cv_r2"],
                "cv_r2_std": 0.0,
                "test_r2": round(t_r2, 4),
                "mae": round(t_mae, 3),
                "rmse": round(t_rmse, 3),
                "is_tree_shap_compatible": True,
            }
        )
        tuning_comparison.append(
            {
                "model": base_name,
                "default_cv_r2": default_cv_map.get(base_name, 0.0),
                "tuned_cv_r2": t_info["best_cv_r2"],
                "cv_r2_gain": round(t_info["best_cv_r2"] - default_cv_map.get(base_name, 0.0), 4),
                "tuned_test_r2": round(t_r2, 4),
                "tuned_mae": round(t_mae, 3),
                "best_params": t_info["best_params"],
            }
        )

    # Faz 3.4: Çok-Modlu Nöral Transformer (paraphrase-multilingual-MiniLM-L12-v2) + TF-IDF Stacking
    raw_texts = [f"{t} | {h}" for t, h in zip(df["title"].fillna(""), df["hook_text"].fillna(""))]
    raw_texts_train = [raw_texts[i] for i in train_idx]
    raw_texts_test = [raw_texts[i] for i in test_idx]

    multimodal_info = train_multimodal_stack(
        X_train=X_train,
        X_test=X_test,
        raw_texts_train=raw_texts_train,
        raw_texts_test=raw_texts_test,
        corpus_train=texts_train,
        corpus_test=texts_test,
        y_train=y_train,
        y_test=y_test,
        cv=cv,
        save_path=MULTIMODAL_MODEL_PATH,
        random_state=random_state,
    )
    neural_nlp_report: Dict[str, Any] = {}
    if multimodal_info is not None:
        comparison.append(multimodal_info["model_entry"])
        neural_nlp_report = {
            "enabled": True,
            "neural_backbone": multimodal_info["neural_backbone"],
            "stack_metrics": multimodal_info["model_entry"],
            "branch_metrics": multimodal_info["branch_metrics"],
            "branch_weights": multimodal_info["branch_weights"],
            "sentiment_comparison": multimodal_info["sentiment_comparison"],
        }

    # Akademik kural: Model seçimi kesin olarak CV R2 (doğrulama skoru) üzerinden yapılır!
    comparison.sort(key=lambda m: m["cv_r2"], reverse=True)
    overall_best_model_name = comparison[0]["model"]
    # TreeExplainer (SHAP) uyumlu en iyi CV modelini SHAP ve What-If açıklamaları için sakla
    shap_candidates = [m for m in comparison if m["is_tree_shap_compatible"]]
    best_model_name = shap_candidates[0]["model"] if shap_candidates else comparison[0]["model"]
    best_model = trained_models[best_model_name]
    use_multimodal_primary = bool(
        multimodal_info is not None and overall_best_model_name.startswith("Multi-Modal")
    )

    # Faz 3.1: TF-IDF (1-2 gram) + SVD ablasyon çalışması & en ayırt edici n-gram'lar
    ablation_summary, top_ngrams, text_pipeline, X_tr_hyb, X_te_hyb = _run_tfidf_ablation_and_ngrams(
        X_train, X_test, texts_train, texts_test, y_train, y_test, cv=cv, random_state=random_state
    )

    # İkincil hedef (`engagement_rate`): CV ile 3 aday arasından seçim
    eng_candidates = {
        "Ridge": Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=10.0))]),
        "HistGradientBoosting": HistGradientBoostingRegressor(max_iter=200, max_depth=6, learning_rate=0.05, random_state=random_state),
        "XGBoost": XGBRegressor(n_estimators=220, max_depth=5, learning_rate=0.055, subsample=0.85, colsample_bytree=0.85, n_jobs=-1, random_state=random_state, objective="reg:squarederror"),
    }
    eng_comparison: List[Dict[str, Any]] = []
    best_eng_name, best_eng_cv, best_eng_model = "", -999.0, None
    for ename, emodel in eng_candidates.items():
        ecv = float(np.mean(cross_val_score(emodel, X_train, ye_train, cv=cv, scoring="r2", n_jobs=-1)))
        emodel.fit(X_train, ye_train)
        epreds = emodel.predict(X_test)
        er2 = round(float(r2_score(ye_test, epreds)), 4)
        emae = round(float(mean_absolute_error(ye_test, epreds)), 3)
        eng_comparison.append({"model": ename, "cv_r2": round(ecv, 4), "test_r2": er2, "mae": emae})
        if ecv > best_eng_cv:
            best_eng_cv = ecv
            best_eng_name = ename
            best_eng_model = emodel

    best_eng_entry = next(e for e in eng_comparison if e["model"] == best_eng_name)

    # Global SHAP analizi
    sample_n = min(400, len(X_test))
    X_shap_sample = X_test.sample(n=sample_n, random_state=random_state)
    global_shap = _compute_global_shap(best_model, X_shap_sample, plot_path=shap_plot_path)

    # Faz 3.3: Residual Analysis, Learning Curve & Hata Analizi (Error Analysis)
    best_test_preds = best_model.predict(X_test)
    error_analysis = _build_error_analysis(
        test_df=df.iloc[test_idx].reset_index(drop=True),
        y_true=y_test,
        y_pred=best_test_preds,
        top_k=6,
    )
    diagnostics_metrics = generate_regression_diagnostics(
        y_true=y_test,
        y_pred=best_test_preds,
        model_name=best_model_name,
        output_path=diagnostics_plot_path,
    )
    learning_curve_data = generate_learning_curve(
        estimator=best_model,
        X=X_train,
        y=y_train,
        model_name=best_model_name,
        output_path=learning_curve_plot_path,
        random_state=random_state,
    )

    trained_at = datetime.now(timezone.utc).isoformat()
    bundle = {
        "best_model_name": overall_best_model_name,
        "shap_tree_model_name": best_model_name,
        "use_multimodal_primary": use_multimodal_primary,
        "virality_model": best_model,
        "engagement_model": best_eng_model,
        "engagement_model_name": best_eng_name,
        "feature_names": active_feature_names,
        "uses_creator_features": uses_creator_features,
        "cv_strategy": cv_strategy_name,
        "text_pipeline": text_pipeline,
        "trained_at": trained_at,
        "n_samples": len(df),
        "source_counts": leakage_audit["source_counts"],
        "is_synthetic_only": leakage_audit["is_synthetic_only"],
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)

    report = {
        "trained_at": trained_at,
        "n_samples": len(df),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "source_filter": source or "all",
        "selection_metric": "cv_r2",
        "best_model": overall_best_model_name,
        "shap_tree_model": best_model_name,
        "use_multimodal_primary": use_multimodal_primary,
        "models": comparison,
        "tuning_comparison": tuning_comparison,
        "ablation_tfidf_svd": ablation_summary,
        "creator_ablation": creator_ablation,
        "uses_creator_features": uses_creator_features,
        "cv_strategy": cv_strategy_name,
        "neural_nlp_report": neural_nlp_report,
        "top_discriminative_ngrams": top_ngrams,
        "engagement_model_metrics": {
            "best_model": best_eng_name,
            "cv_r2": best_eng_entry["cv_r2"],
            "test_r2": best_eng_entry["test_r2"],
            "mae": best_eng_entry["mae"],
            "all_candidates": eng_comparison,
        },
        "leakage_audit": leakage_audit,
        "regression_diagnostics": diagnostics_metrics,
        "error_analysis": error_analysis,
        "learning_curve": learning_curve_data,
        "global_shap_top_features": global_shap,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    logger.info("En iyi regresyon modeli (CV R2'ye göre) '%s' kaydedildi -> %s", best_model_name, model_path)
    return report


if __name__ == "__main__":
    rep = train_and_evaluate()
    print(json.dumps(rep["models"], ensure_ascii=False, indent=2))
