"""Sınıflandırma (Classification) Modülü: 3 Sınıflı Viralite + İkili ROC Analizi.

Veri Madenciliği ders kapsamı:
- Çoklu sınıflandırıcı ailesi: LogisticRegression, KNeighborsClassifier, RandomForestClassifier, XGBClassifier
- Sızıntısız Stratified 5-Fold CV; sınıf eşikleri yalnızca eğitim setinden (y_train) öğrenilir.
- Metrikler: Accuracy, Macro/Weighted Precision, Recall, F1-Score, ROC-AUC, Confusion Matrix.
- Yayın kalitesinde Confusion Matrix ve çoklu model ROC Eğrisi grafikleri.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.config import (
    CLASSIFICATION_REPORT_PATH,
    CLASSIFIER_PATH,
    CONFUSION_MATRIX_PLOT_PATH,
    DB_PATH,
    MODELS_DIR,
    ROC_CURVE_PLOT_PATH,
)
from src.database import load_videos_df
from src.nlp.feature_extractor import ALL_FEATURE_NAMES, build_feature_matrix

matplotlib.use("Agg")
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)

CLASS_LABELS = ["Düşük Viralite", "Orta Viralite", "Yüksek Viralite"]


def _build_classifiers(random_state: int = 42, binary: bool = False) -> Dict[str, Any]:
    return {
        "LogisticRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
            ]
        ),
        "KNeighbors (k=15)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier(n_neighbors=15, weights="distance")),
            ]
        ),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=220,
            max_depth=14,
            min_samples_leaf=3,
            n_jobs=-1,
            random_state=random_state,
        ),
        "XGBClassifier": XGBClassifier(
            n_estimators=220,
            max_depth=5,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss" if binary else "mlogloss",
            n_jobs=-1,
            random_state=random_state,
        ),
    }


def _plot_confusion_matrix(cm: np.ndarray, model_name: str, output_path: Path) -> None:
    """Akademik yayın formatında sayı + satır yüzdeli Confusion Matrix grafiği."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(6.8, 5.4), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm, np.maximum(row_sums, 1)) * 100.0
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)"

    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap=sns.light_palette("#2563A6", as_cmap=True),
        xticklabels=CLASS_LABELS,
        yticklabels=CLASS_LABELS,
        linewidths=1.0,
        linecolor="#FFFFFF",
        cbar_kws={"label": "Örneklem Sayısı"},
        annot_kws={"size": 9.5, "weight": "bold"},
        ax=ax,
    )
    ax.set_xlabel("Tahmin Edilen Sınıf", color="#172B4D", fontsize=9.8, labelpad=10)
    ax.set_ylabel("Gerçek Sınıf", color="#172B4D", fontsize=9.8, labelpad=10)
    ax.set_title(
        f"Karmaşıklık Matrisi (Confusion Matrix) — {model_name}",
        color="#172B4D",
        fontsize=11.0,
        fontweight="bold",
        pad=12,
        loc="left",
    )
    ax.tick_params(colors="#1E293B", labelsize=9)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, facecolor="#FFFFFF")
    plt.close(fig)


def _plot_roc_curves(roc_series: Dict[str, Dict[str, Any]], output_path: Path) -> None:
    """İkili Yüksek Viralite (Üst %25) görevi için çoklu model ROC eğrileri."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(7.2, 5.4), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    palette = ["#2563A6", "#16836B", "#C86D1F", "#475569"]
    for idx, (name, info) in enumerate(roc_series.items()):
        color = palette[idx % len(palette)]
        ax.plot(
            info["fpr"],
            info["tpr"],
            color=color,
            linewidth=2.0,
            label=f"{name} (AUC = {info['auc']:.4f})",
        )

    ax.plot([0, 1], [0, 1], linestyle="--", color="#94A3B8", linewidth=1.2, label="Rastgele Sınıflandırıcı (AUC = 0.50)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Yanlış Pozitif Oranı (False Positive Rate)", fontsize=9.5, color="#334155")
    ax.set_ylabel("Doğru Pozitif Oranı (True Positive Rate)", fontsize=9.5, color="#334155")
    ax.set_title(
        "ROC Eğrileri — Yüksek Viralite Tespiti (Üst %25 Eşiği)",
        color="#172B4D",
        fontsize=11.0,
        fontweight="bold",
        loc="left",
        pad=12,
    )
    ax.tick_params(colors="#334155", labelsize=8.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax.spines[sp].set_color("#94A3B8")
    ax.grid(linestyle=":", alpha=0.5, color="#CBD5E1")
    ax.legend(loc="lower right", frameon=True, facecolor="#FAF9F6", edgecolor="#CBD5E1", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, facecolor="#FFFFFF")
    plt.close(fig)


def train_and_evaluate_classifiers(
    source: Optional[str] = None,
    db_path: Path = DB_PATH,
    classifier_path: Path = CLASSIFIER_PATH,
    report_path: Path = CLASSIFICATION_REPORT_PATH,
    cm_plot_path: Path = CONFUSION_MATRIX_PLOT_PATH,
    roc_plot_path: Path = ROC_CURVE_PLOT_PATH,
    random_state: int = 42,
) -> Dict[str, Any]:
    """3 sınıflı viralite sınıflandırıcılarını ve ikili ROC analizini eğitip raporlar."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_videos_df(source=source, verified_only=True, db_path=db_path)
    if len(df) < 60:
        raise ValueError(f"Sınıflandırma için en az 60 doğrulanmış video gerekli; mevcut: {len(df)}")

    X = build_feature_matrix(df)
    y_score = df["virality_score"].astype(float).to_numpy()

    indices = np.arange(len(df))
    train_idx, test_idx = train_test_split(indices, test_size=0.2, random_state=random_state)

    # Sızıntısız sınıf eşikleri: yalnızca y_train çeyrekleri kullanılarak hesaplanır!
    q33, q67 = np.quantile(y_score[train_idx], [1.0 / 3.0, 2.0 / 3.0])
    q75 = float(np.quantile(y_score[train_idx], 0.75))

    def _to_3class(scores: np.ndarray) -> np.ndarray:
        return np.where(scores < q33, 0, np.where(scores < q67, 1, 2))

    y_train_3 = _to_3class(y_score[train_idx])
    y_test_3 = _to_3class(y_score[test_idx])
    y_train_bin = (y_score[train_idx] >= q75).astype(int)
    y_test_bin = (y_score[test_idx] >= q75).astype(int)

    X_train = X.iloc[train_idx].reset_index(drop=True)
    X_test = X.iloc[test_idx].reset_index(drop=True)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    multi_models = _build_classifiers(random_state=random_state, binary=False)

    comparison: List[Dict[str, Any]] = []
    trained_multi: Dict[str, Any] = {}
    test_preds_map: Dict[str, np.ndarray] = {}
    test_proba_map: Dict[str, np.ndarray] = {}

    for name, clf in multi_models.items():
        cv_f1 = cross_val_score(clf, X_train, y_train_3, cv=skf, scoring="f1_macro", n_jobs=-1)
        clf.fit(X_train, y_train_3)
        preds = clf.predict(X_test)
        proba = clf.predict_proba(X_test)

        acc = float(accuracy_score(y_test_3, preds))
        prec_m = float(precision_score(y_test_3, preds, average="macro", zero_division=0))
        rec_m = float(recall_score(y_test_3, preds, average="macro", zero_division=0))
        f1_m = float(f1_score(y_test_3, preds, average="macro", zero_division=0))
        f1_w = float(f1_score(y_test_3, preds, average="weighted", zero_division=0))
        auc_ovr = float(roc_auc_score(y_test_3, proba, multi_class="ovr", average="macro"))

        trained_multi[name] = clf
        test_preds_map[name] = preds
        test_proba_map[name] = proba
        comparison.append(
            {
                "model": name,
                "cv_macro_f1": round(float(np.mean(cv_f1)), 4),
                "cv_macro_f1_std": round(float(np.std(cv_f1)), 4),
                "test_accuracy": round(acc, 4),
                "macro_precision": round(prec_m, 4),
                "macro_recall": round(rec_m, 4),
                "macro_f1": round(f1_m, 4),
                "weighted_f1": round(f1_w, 4),
                "roc_auc_ovr": round(auc_ovr, 4),
            }
        )
        logger.info("Sınıflandırıcı %-22s -> CV Macro-F1=%.4f | Test Acc=%.4f | AUC=%.4f", name, np.mean(cv_f1), acc, auc_ovr)

    # Akademik kural: En iyi sınıflandırıcı CV Macro-F1'e göre seçilir
    comparison.sort(key=lambda m: m["cv_macro_f1"], reverse=True)
    best_name = comparison[0]["model"]
    best_clf = trained_multi[best_name]
    best_preds = test_preds_map[best_name]

    cm = confusion_matrix(y_test_3, best_preds, labels=[0, 1, 2])
    _plot_confusion_matrix(cm, best_name, cm_plot_path)

    per_class_raw = classification_report(
        y_test_3,
        best_preds,
        target_names=CLASS_LABELS,
        output_dict=True,
        zero_division=0,
    )
    per_class_rows = [
        {
            "class_name": lbl,
            "precision": round(float(per_class_raw[lbl]["precision"]), 4),
            "recall": round(float(per_class_raw[lbl]["recall"]), 4),
            "f1_score": round(float(per_class_raw[lbl]["f1-score"]), 4),
            "support": int(per_class_raw[lbl]["support"]),
        }
        for lbl in CLASS_LABELS
    ]

    # İkili Yüksek Viralite (Üst %25) ROC analizi
    bin_models = _build_classifiers(random_state=random_state, binary=True)
    roc_plot_data: Dict[str, Dict[str, Any]] = {}
    binary_summary: List[Dict[str, Any]] = []
    for name, bclf in bin_models.items():
        bclf.fit(X_train, y_train_bin)
        b_proba = bclf.predict_proba(X_test)[:, 1]
        b_pred = (b_proba >= 0.5).astype(int)
        fpr, tpr, _ = roc_curve(y_test_bin, b_proba)
        auc_val = float(roc_auc_score(y_test_bin, b_proba))
        roc_plot_data[name] = {"fpr": fpr, "tpr": tpr, "auc": auc_val}
        binary_summary.append(
            {
                "model": name,
                "binary_auc": round(auc_val, 4),
                "binary_f1": round(float(f1_score(y_test_bin, b_pred, zero_division=0)), 4),
                "binary_accuracy": round(float(accuracy_score(y_test_bin, b_pred)), 4),
            }
        )
    binary_summary.sort(key=lambda r: r["binary_auc"], reverse=True)
    _plot_roc_curves(roc_plot_data, roc_plot_path)

    trained_at = datetime.now(timezone.utc).isoformat()
    bundle = {
        "best_model_name": best_name,
        "classifier": best_clf,
        "class_labels": CLASS_LABELS,
        "thresholds": {"low_med": round(float(q33), 2), "med_high": round(float(q67), 2), "top25_binary": round(float(q75), 2)},
        "feature_names": ALL_FEATURE_NAMES,
        "trained_at": trained_at,
    }
    joblib.dump(bundle, classifier_path)

    report = {
        "trained_at": trained_at,
        "n_samples": len(df),
        "source_filter": source or "all",
        "selection_metric": "cv_macro_f1",
        "best_model": best_name,
        "class_labels": CLASS_LABELS,
        "thresholds": bundle["thresholds"],
        "models": comparison,
        "per_class_metrics": per_class_rows,
        "confusion_matrix": cm.tolist(),
        "binary_high_virality_models": binary_summary,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("En iyi sınıflandırıcı '%s' kaydedildi -> %s", best_name, classifier_path)
    return report


if __name__ == "__main__":
    train_and_evaluate_classifiers()
