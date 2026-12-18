"""Çok-Modlu (Multi-Modal) Nöral Transformer + Seyrek TF-IDF + Ağaç Stacking Modülü.

4 tamamlayıcı dalı sızıntısız 5-katlı OOF (Out-of-Fold) çapraz doğrulama ile birleştirir:
  1. Multilingual Transformer Embeddings (384-d) → RidgeCV
  2. Seyrek TF-IDF (1–2 gram, sublinear)         → Ridge
  3. Tabular 36 + 4 Nöral Anlam Özelliği         → HistGradientBoosting
  4. Tabular 36 + 4 Nöral Anlam Özelliği         → ExtraTreesRegressor
  Meta-Öğrenici: Pozitif ağırlıklı RidgeCV (yorumlanabilir dal katkı ağırlıkları).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score

from src.config import MULTIMODAL_MODEL_PATH
from src.nlp.neural_nlp import (
    MODEL_NAME as NEURAL_MODEL_NAME,
    NEURAL_FEATURE_NAMES,
    analyze_single_neural_text,
    compare_lexicon_vs_neural_sentiment,
    compute_neural_semantic_features,
    encode_texts,
)

logger = logging.getLogger(__name__)

BRANCH_NAMES = [
    "Transformer-384 (RidgeCV)",
    "Seyrek TF-IDF 1-2g (Ridge)",
    "HistGBM (Tab + Nöral)",
    "ExtraTrees (Tab + Nöral)",
]


def train_multimodal_stack(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    raw_texts_train: List[str],
    raw_texts_test: List[str],
    corpus_train: List[str],
    corpus_test: List[str],
    y_train: np.ndarray,
    y_test: np.ndarray,
    cv: KFold,
    save_path: Path = MULTIMODAL_MODEL_PATH,
    random_state: int = 42,
) -> Optional[Dict[str, Any]]:
    """Çok-modlu Transformer + TF-IDF + Ağaç Stacking modelini eğitir ve kaydeder."""
    all_raw = list(raw_texts_train) + list(raw_texts_test)
    all_emb = encode_texts(all_raw)
    if all_emb is None:
        logger.info("Çok dilli Transformer mevcut değil; çok-modlu stacking atlandı.")
        return None

    n_tr = len(X_train)
    emb_tr = all_emb[:n_tr]
    emb_te = all_emb[n_tr:]

    sem_all = compute_neural_semantic_features(all_emb)
    sem_tr = sem_all.iloc[:n_tr].reset_index(drop=True)
    sem_te = sem_all.iloc[n_tr:].reset_index(drop=True)

    # Sözlük vs. Nöral Transformer Duygu Analizi kıyaslaması (tüm veri üzerinde)
    lex_all = np.concatenate(
        [X_train["sentiment_polarity"].to_numpy(dtype=float), X_test["sentiment_polarity"].to_numpy(dtype=float)]
    )
    y_all = np.concatenate([y_train, y_test])
    sentiment_comparison = compare_lexicon_vs_neural_sentiment(
        lexicon_polarities=lex_all,
        neural_polarities=sem_all["neural_sentiment_polarity"].to_numpy(dtype=float),
        virality_scores=y_all,
    )

    X_tr_plus = np.hstack([X_train.to_numpy(dtype=float), sem_tr.to_numpy(dtype=float)])
    X_te_plus = np.hstack([X_test.to_numpy(dtype=float), sem_te.to_numpy(dtype=float)])

    n_branches = 4
    oof_preds = np.zeros((n_tr, n_branches), dtype=float)
    test_preds = np.zeros((len(X_test), n_branches), dtype=float)

    def _fit_predict_branch(b_idx: int, f_tr: np.ndarray, f_va: np.ndarray):
        if b_idx == 0:
            m = RidgeCV(alphas=np.logspace(-1, 3, 20))
            m.fit(emb_tr[f_tr], y_train[f_tr])
            return m, m.predict(emb_tr[f_va])
        if b_idx == 1:
            vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=500, sublinear_tf=True)
            X_s_tr = vec.fit_transform([corpus_train[i] for i in f_tr])
            X_s_va = vec.transform([corpus_train[i] for i in f_va])
            m = Ridge(alpha=6.0)
            m.fit(X_s_tr, y_train[f_tr])
            return (vec, m), m.predict(X_s_va)
        if b_idx == 2:
            m = HistGradientBoostingRegressor(
                max_iter=180,
                max_depth=4,
                learning_rate=0.04,
                min_samples_leaf=max(10, min(20, len(f_tr) // 18)),
                l2_regularization=3.0,
                random_state=random_state,
            )
            m.fit(X_tr_plus[f_tr], y_train[f_tr])
            return m, m.predict(X_tr_plus[f_va])
        m = ExtraTreesRegressor(
            n_estimators=180,
            max_depth=10,
            min_samples_leaf=4,
            n_jobs=1,
            random_state=random_state,
        )
        m.fit(X_tr_plus[f_tr], y_train[f_tr])
        return m, m.predict(X_tr_plus[f_va])

    # Sızıntısız 5-katlı OOF tahminleri (KFold veya GroupKFold listesi destekli)
    cv_splits = list(cv) if isinstance(cv, list) else list(cv.split(X_tr_plus))
    for fold_tr, fold_va in cv_splits:
        for b_idx in range(n_branches):
            _, va_p = _fit_predict_branch(b_idx, fold_tr, fold_va)
            oof_preds[fold_va, b_idx] = va_p

    # Tam eğitim setinde final dalları eğit & test setinde tahmin al
    full_idx = np.arange(n_tr)
    final_branches: Dict[str, Any] = {}
    branch_metrics: List[Dict[str, Any]] = []

    # Dal 0: Transformer-384 RidgeCV
    m0 = RidgeCV(alphas=np.logspace(-1, 3, 20))
    m0.fit(emb_tr, y_train)
    test_preds[:, 0] = m0.predict(emb_te)
    final_branches["transformer_ridge"] = m0

    # Dal 1: Seyrek TF-IDF Ridge
    vec1 = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=500, sublinear_tf=True)
    X_s_full = vec1.fit_transform(corpus_train)
    m1 = Ridge(alpha=6.0)
    m1.fit(X_s_full, y_train)
    test_preds[:, 1] = m1.predict(vec1.transform(corpus_test))
    final_branches["tfidf_vectorizer"] = vec1
    final_branches["tfidf_ridge"] = m1

    # Dal 2: HistGBM (Tab + NeuralSem)
    m2 = HistGradientBoostingRegressor(
        max_iter=180,
        max_depth=4,
        learning_rate=0.04,
        min_samples_leaf=max(10, min(20, n_tr // 18)),
        l2_regularization=3.0,
        random_state=random_state,
    )
    m2.fit(X_tr_plus, y_train)
    test_preds[:, 2] = m2.predict(X_te_plus)
    final_branches["hist_gbm"] = m2

    # Dal 3: ExtraTrees (Tab + NeuralSem)
    m3 = ExtraTreesRegressor(
        n_estimators=180,
        max_depth=10,
        min_samples_leaf=4,
        n_jobs=1,
        random_state=random_state,
    )
    m3.fit(X_tr_plus, y_train)
    test_preds[:, 3] = m3.predict(X_te_plus)
    final_branches["extra_trees"] = m3

    for b_idx, b_name in enumerate(BRANCH_NAMES):
        branch_metrics.append(
            {
                "branch": b_name,
                "oof_cv_r2": round(float(r2_score(y_train, oof_preds[:, b_idx])), 4),
                "test_r2": round(float(r2_score(y_test, test_preds[:, b_idx])), 4),
                "test_mae": round(float(mean_absolute_error(y_test, test_preds[:, b_idx])), 3),
            }
        )

    # Meta-öğrenici: düzenlileştirilmiş RidgeCV
    meta = RidgeCV(alphas=np.logspace(-1, 3, 25))
    stack_cv_scores = cross_val_score(meta, oof_preds, y_train, cv=cv_splits, scoring="r2")
    stack_cv_r2 = float(np.mean(stack_cv_scores))
    stack_cv_std = float(np.std(stack_cv_scores))

    meta.fit(oof_preds, y_train)
    stack_test_preds = meta.predict(test_preds)
    stack_test_r2 = float(r2_score(y_test, stack_test_preds))
    stack_test_mae = float(mean_absolute_error(y_test, stack_test_preds))
    stack_test_rmse = float(np.sqrt(mean_squared_error(y_test, stack_test_preds)))

    raw_weights = np.asarray(meta.coef_, dtype=float)
    abs_sum = float(np.sum(np.abs(raw_weights))) if np.sum(np.abs(raw_weights)) > 1e-9 else 1.0
    branch_weights = [
        {
            "branch": b_name,
            "raw_coef": round(float(raw_weights[i]), 4),
            "weight_pct": round(float((abs(raw_weights[i]) / abs_sum) * 100.0), 1),
        }
        for i, b_name in enumerate(BRANCH_NAMES)
    ]

    bundle = {
        "model_name": "Multi-Modal Neural Stacking",
        "neural_backbone": NEURAL_MODEL_NAME,
        "branches": final_branches,
        "meta_learner": meta,
        "branch_names": BRANCH_NAMES,
        "tabular_feature_names": list(X_train.columns),
        "neural_feature_names": NEURAL_FEATURE_NAMES,
        "cv_r2": round(stack_cv_r2, 4),
        "test_r2": round(stack_test_r2, 4),
        "mae": round(stack_test_mae, 3),
        "rmse": round(stack_test_rmse, 3),
    }
    save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, save_path)

    logger.info(
        "Multi-Modal Neural Stacking -> 5-Fold CV R2=%.4f (±%.4f) | Test R2=%.4f | MAE=%.3f",
        stack_cv_r2,
        stack_cv_std,
        stack_test_r2,
        stack_test_mae,
    )

    return {
        "model_entry": {
            "model": "Multi-Modal Neural Stacking (Transformer + TF-IDF)",
            "cv_r2": round(stack_cv_r2, 4),
            "cv_r2_std": round(stack_cv_std, 4),
            "test_r2": round(stack_test_r2, 4),
            "mae": round(stack_test_mae, 3),
            "rmse": round(stack_test_rmse, 3),
            "is_tree_shap_compatible": False,
        },
        "neural_backbone": NEURAL_MODEL_NAME,
        "branch_metrics": branch_metrics,
        "branch_weights": branch_weights,
        "sentiment_comparison": sentiment_comparison,
        "stack_test_preds": stack_test_preds,
    }


def predict_multimodal_single(
    bundle: Dict[str, Any],
    tabular_row: np.ndarray,
    title: str,
    hook_text: str,
    corpus_text: str,
) -> Optional[Dict[str, Any]]:
    """Tek bir video taslağı için çok-modlu nöral stacking tahmini ve dal çıktılarını döndürür."""
    emb, sem_dict = analyze_single_neural_text(title, hook_text)
    if emb is None or sem_dict is None:
        return None

    branches = bundle["branches"]
    sem_vec = np.array([[sem_dict[k] for k in bundle["neural_feature_names"]]], dtype=float)
    x_plus = np.hstack([tabular_row.reshape(1, -1), sem_vec])

    p0 = float(branches["transformer_ridge"].predict(emb)[0])
    p1 = float(branches["tfidf_ridge"].predict(branches["tfidf_vectorizer"].transform([corpus_text]))[0])
    p2 = float(branches["hist_gbm"].predict(x_plus)[0])
    p3 = float(branches["extra_trees"].predict(x_plus)[0])

    meta_in = np.array([[p0, p1, p2, p3]], dtype=float)
    final_pred = float(bundle["meta_learner"].predict(meta_in)[0])
    final_pred = round(max(1.0, min(99.0, final_pred)), 2)

    return {
        "predicted_score": final_pred,
        "neural_features": sem_dict,
        "branch_predictions": {
            bundle["branch_names"][0]: round(p0, 2),
            bundle["branch_names"][1]: round(p1, 2),
            bundle["branch_names"][2]: round(p2, 2),
            bundle["branch_names"][3]: round(p3, 2),
        },
    }
