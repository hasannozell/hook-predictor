"""Veri Sızıntısı (Data Leakage) ve Veri Bütünlüğü Denetim Modülü.

Akademik değerlendirme gereksinimleri:
1. Yayın sonrası (post-publication) metriklerin öznitelik matrisinde yer almadığını doğrular.
2. Eğitim ve test bölmeleri arasında `video_id` veya birebir aynı `hook_text` çakışmalarını ölçer.
3. Veri kaynağının (`scraped` vs `seed`) şeffaf biçimde raporlanmasını sağlar.
"""

from __future__ import annotations

from typing import Any, Dict, Sequence

import numpy as np
import pandas as pd

POST_PUBLICATION_FORBIDDEN = {
    "views",
    "likes",
    "comments",
    "engagement_rate",
    "virality_score",
    "scraped_at",
}


def audit_data_leakage(
    df: pd.DataFrame,
    feature_df: pd.DataFrame,
    train_indices: Sequence[int],
    test_indices: Sequence[int],
    target_col: str = "virality_score",
) -> Dict[str, Any]:
    """Eğitim/test ayrımı ve öznitelik matrisi üzerinde kapsamlı sızıntı denetimi yapar."""
    warnings_list = []

    # 1. Yasaklı yayın sonrası sütun kontrolü
    leaked_cols = sorted(POST_PUBLICATION_FORBIDDEN.intersection(set(feature_df.columns)))
    if leaked_cols:
        warnings_list.append(f"KRİTİK: Yayın sonrası sütunlar özniteliklerde bulundu: {leaked_cols}")

    # 2. Train/Test indeks ve video_id ayrışıklığı
    train_set = set(train_indices)
    test_set = set(test_indices)
    index_overlap = len(train_set.intersection(test_set))

    train_ids = set(df.iloc[list(train_indices)]["video_id"].astype(str))
    test_ids = set(df.iloc[list(test_indices)]["video_id"].astype(str))
    id_overlap = len(train_ids.intersection(test_ids))
    if index_overlap > 0 or id_overlap > 0:
        warnings_list.append(f"KRİTİK: Train/Test video_id çakışması tespit edildi ({id_overlap} kayıt).")

    # 3. Birebir aynı hook_text çakışma oranı (şablon bazlı veya tekrarlı kazıma tespiti)
    train_hooks = set(df.iloc[list(train_indices)]["hook_text"].astype(str).str.strip().str.lower())
    test_hooks_series = df.iloc[list(test_indices)]["hook_text"].astype(str).str.strip().str.lower()
    exact_hook_overlap_rows = int(test_hooks_series.isin(train_hooks).sum())
    exact_hook_overlap_pct = round((exact_hook_overlap_rows / max(len(test_indices), 1)) * 100.0, 2)
    if exact_hook_overlap_pct > 10.0:
        warnings_list.append(
            f"UYARI: Test setindeki kanca metinlerinin %{exact_hook_overlap_pct}'i eğitim setinde birebir geçiyor; "
            "Grup bazlı bölme veya daha çeşitli gerçek veri önerilir."
        )

    # 4. Hedefle şüpheli aşırı korelasyon (|r| > 0.95) kontrolü
    suspicious_features = []
    y = df[target_col].astype(float).to_numpy()
    for col in feature_df.columns:
        x = feature_df[col].astype(float).to_numpy()
        if np.std(x) < 1e-9 or np.std(y) < 1e-9:
            continue
        corr = float(np.corrcoef(x, y)[0, 1])
        if not np.isnan(corr) and abs(corr) > 0.95:
            suspicious_features.append({"feature": col, "pearson_r": round(corr, 4)})
    if suspicious_features:
        warnings_list.append(f"KRİTİK: Hedefle |r|>0.95 korelasyonlu öznitelikler: {suspicious_features}")

    # 5. Veri kaynağı şeffaflığı
    source_counts = df["source"].value_counts().to_dict() if "source" in df.columns else {}
    scraped_n = int(source_counts.get("scraped", 0))
    seed_n = int(source_counts.get("seed", 0))
    if scraped_n == 0 and seed_n > 0:
        warnings_list.append(
            "BİLGİ (Akademik Şeffaflık): Bu eğitim yalnızca sentetik simülasyon (source='seed') "
            "verisiyle yapılmıştır; gerçek dünya genellemesi için kazınmış (source='scraped') verilerle doğrulanmalıdır."
        )

    hard_fail = bool(leaked_cols or index_overlap > 0 or id_overlap > 0 or suspicious_features)

    return {
        "passed": not hard_fail,
        "leaked_columns": leaked_cols,
        "train_test_id_overlap": id_overlap,
        "exact_hook_overlap_test_rows": exact_hook_overlap_rows,
        "exact_hook_overlap_test_pct": exact_hook_overlap_pct,
        "suspicious_high_corr_features": suspicious_features,
        "model_selection_criterion": "5-Fold CV R2 (Test seti seçimde kullanılmaz)",
        "tfidf_fit_scope": "Yalnızca eğitim bölmesi / CV fold içi",
        "source_counts": {str(k): int(v) for k, v in source_counts.items()},
        "is_synthetic_only": scraped_n == 0 and seed_n > 0,
        "warnings": warnings_list,
    }
