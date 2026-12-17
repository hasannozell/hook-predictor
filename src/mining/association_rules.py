"""Birliktelik Kuralları Madenciliği (Apriori Algoritması — Saf Python/NumPy).

Amaç:
- Kanca özellikleri, hashtag stratejisi, duygu yoğunluğu ve paylaşım saati kombinasyonlarının
  'Yüksek Viralite (Üst %33)' ve 'Düşük Viralite (Alt %33)' ile istatistiksel birlikteliğini çıkarır.
- Harici kütüphane (`mlxtend`) gerektirmeden Apriori sık öğe kümesi (frequent itemset)
  ve kural üretimi (Support, Confidence, Lift, Leverage, Conviction) gerçekleştirir.
"""

from __future__ import annotations

import itertools
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from src.config import ASSOCIATION_RULES_PATH, DB_PATH, MODELS_DIR
from src.database import load_videos_df
from src.nlp.feature_extractor import build_feature_matrix

logger = logging.getLogger(__name__)

TARGET_CONSEQUENTS = {
    "Yüksek Viralite (Üst %33)",
    "Düşük Viralite (Alt %33)",
}


def build_transaction_matrix(df: pd.DataFrame, feat_df: pd.DataFrame) -> Tuple[List[str], np.ndarray]:
    """Video özelliklerini Apriori için ikili (0/1) işlem sepeti matrisine dönüştürür."""
    scores = df["virality_score"].astype(float).to_numpy()
    q33, q67 = np.quantile(scores, [1.0 / 3.0, 2.0 / 3.0])

    items: Dict[str, np.ndarray] = {
        "Soru Kancası": (feat_df["has_question_hook"].to_numpy() >= 1).astype(bool),
        "Sayı/Liste Kancası": (feat_df["has_number_hook"].to_numpy() >= 1).astype(bool),
        "Merak Tetikleyici": (feat_df["trigger_word_count"].to_numpy() >= 1).astype(bool),
        "Aciliyet İfadesi": (feat_df["urgency_word_count"].to_numpy() >= 1).astype(bool),
        "Güçlü Duygu Yoğunluğu": (feat_df["sentiment_intensity"].to_numpy() >= 0.45).astype(bool),
        "İdeal Kanca Uzunluğu (35-95)": (feat_df["hook_length_optimal"].to_numpy() >= 1).astype(bool),
        "İdeal Hashtag (3-5)": (feat_df["hashtag_optimal_band"].to_numpy() >= 1).astype(bool),
        "Aşırı Hashtag (>5)": (feat_df["excess_hashtags"].to_numpy() >= 1).astype(bool),
        "Hashtag Yok (0)": (feat_df["hashtag_count"].to_numpy() == 0).astype(bool),
        "Akşam Prime-Time (18-22)": (feat_df["is_prime_time"].to_numpy() >= 1).astype(bool),
        "Öğle Zirvesi (12-14)": (feat_df["is_lunch_peak"].to_numpy() >= 1).astype(bool),
        "Ölü Saat (02-06)": (feat_df["is_dead_hours"].to_numpy() >= 1).astype(bool),
        "Emoji Kullanımı": (feat_df["emoji_count"].to_numpy() >= 1).astype(bool),
        "İzleyiciye Hitap (Sen)": (feat_df["second_person_hook"].to_numpy() >= 1).astype(bool),
        "Yüksek Viralite (Üst %33)": (scores >= q67).astype(bool),
        "Düşük Viralite (Alt %33)": (scores <= q33).astype(bool),
    }

    item_names = list(items.keys())
    matrix = np.column_stack([items[name] for name in item_names])
    return item_names, matrix


def apriori_frequent_itemsets(
    matrix: np.ndarray,
    min_support: float = 0.05,
    max_len: int = 4,
) -> Dict[FrozenSet[int], float]:
    """Apriori aday üretimi ve budama (pruning) ile sık öğe kümelerini bulur."""
    n_tx, n_items = matrix.shape
    if n_tx == 0:
        return {}

    freq_supports: Dict[FrozenSet[int], float] = {}

    # k = 1 sık öğeler
    current_level: List[FrozenSet[int]] = []
    for i in range(n_items):
        sup = float(np.mean(matrix[:, i]))
        if sup >= min_support:
            iset = frozenset([i])
            freq_supports[iset] = sup
            current_level.append(iset)

    # k = 2 .. max_len
    for k in range(2, max_len + 1):
        if not current_level:
            break
        prev_set: Set[FrozenSet[int]] = set(current_level)
        candidates: Set[FrozenSet[int]] = set()

        # Aday birleştirme (join step)
        level_list = list(current_level)
        for idx_a in range(len(level_list)):
            for idx_b in range(idx_a + 1, len(level_list)):
                union = level_list[idx_a] | level_list[idx_b]
                if len(union) == k:
                    # Apriori budama: tüm (k-1)-alt kümeleri sık olmalı
                    if all(frozenset(sub) in prev_set for sub in itertools.combinations(union, k - 1)):
                        candidates.add(union)

        next_level: List[FrozenSet[int]] = []
        for cand in candidates:
            cols = list(cand)
            sup = float(np.mean(np.all(matrix[:, cols], axis=1)))
            if sup >= min_support:
                freq_supports[cand] = sup
                next_level.append(cand)
        current_level = next_level

    return freq_supports


def generate_association_rules(
    item_names: List[str],
    freq_supports: Dict[FrozenSet[int], float],
    min_confidence: float = 0.50,
    min_lift: float = 1.15,
    target_only: bool = True,
) -> List[Dict[str, Any]]:
    """Sık öğe kümelerinden Support, Confidence, Lift, Leverage ve Conviction metrikli kurallar üretir."""
    target_indices = {i for i, name in enumerate(item_names) if name in TARGET_CONSEQUENTS}
    rules: List[Dict[str, Any]] = []

    for itemset, sup_ab in freq_supports.items():
        if len(itemset) < 2:
            continue

        # Tekil sonuç (consequent) kuralları yorumlanabilirlik için en temizidir
        for cons_idx in itemset:
            if target_only and cons_idx not in target_indices:
                continue
            antecedent = itemset - {cons_idx}
            # Öncül içinde hedef etiketi bulunmasın
            if antecedent.intersection(target_indices):
                continue

            sup_a = freq_supports.get(antecedent, 0.0)
            sup_b = freq_supports.get(frozenset([cons_idx]), 0.0)
            if sup_a <= 0 or sup_b <= 0:
                continue

            confidence = sup_ab / sup_a
            lift = confidence / sup_b
            if confidence < min_confidence or lift < min_lift:
                continue

            leverage = sup_ab - (sup_a * sup_b)
            conviction = (1.0 - sup_b) / (1.0 - confidence) if confidence < 0.9999 else 99.9

            ant_labels = sorted(item_names[i] for i in antecedent)
            cons_label = item_names[cons_idx]

            rules.append(
                {
                    "antecedents": ant_labels,
                    "antecedent_str": " + ".join(ant_labels),
                    "consequent": cons_label,
                    "rule_str": f"{' + '.join(ant_labels)}  ⇒  {cons_label}",
                    "support": round(sup_ab, 4),
                    "confidence": round(confidence, 4),
                    "lift": round(lift, 3),
                    "leverage": round(leverage, 4),
                    "conviction": round(min(conviction, 99.9), 3),
                    "antecedent_len": len(ant_labels),
                }
            )

    rules.sort(key=lambda r: (r["lift"], r["confidence"]), reverse=True)
    return rules


def run_association_mining(
    source: Optional[str] = None,
    min_support: float = 0.05,
    min_confidence: float = 0.50,
    min_lift: float = 1.15,
    db_path: Path = DB_PATH,
    output_path: Path = ASSOCIATION_RULES_PATH,
) -> Dict[str, Any]:
    """SQLite verisinden Apriori birliktelik kurallarını çıkarıp JSON olarak kaydeder."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_videos_df(source=source, verified_only=True, db_path=db_path)
    if len(df) < 30:
        raise ValueError(f"Birliktelik analizi için en az 30 kayıt gerekli; mevcut: {len(df)}")

    feat_df = build_feature_matrix(df)
    item_names, tx_matrix = build_transaction_matrix(df, feat_df)
    freq_itemsets = apriori_frequent_itemsets(tx_matrix, min_support=min_support, max_len=4)
    all_rules = generate_association_rules(
        item_names,
        freq_itemsets,
        min_confidence=min_confidence,
        min_lift=min_lift,
        target_only=True,
    )

    high_rules = [r for r in all_rules if r["consequent"] == "Yüksek Viralite (Üst %33)"][:30]
    low_rules = [r for r in all_rules if r["consequent"] == "Düşük Viralite (Alt %33)"][:30]

    item_supports = [
        {
            "item": item_names[i],
            "support": round(float(np.mean(tx_matrix[:, i])), 4),
            "count": int(np.sum(tx_matrix[:, i])),
        }
        for i in range(len(item_names))
    ]
    item_supports.sort(key=lambda x: x["support"], reverse=True)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_transactions": len(df),
        "source_filter": source or "all",
        "algorithm": "Apriori",
        "params": {
            "min_support": min_support,
            "min_confidence": min_confidence,
            "min_lift": min_lift,
            "max_itemset_len": 4,
        },
        "n_frequent_itemsets": len(freq_itemsets),
        "total_rules_found": len(all_rules),
        "item_supports": item_supports,
        "high_virality_rules": high_rules,
        "low_virality_rules": low_rules,
        "all_rules": all_rules[:60],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(
        "Apriori tamamlandı: %d sık öğe kümesi, %d kural (Yüksek: %d, Düşük: %d) -> %s",
        len(freq_itemsets),
        len(all_rules),
        len(high_rules),
        len(low_rules),
        output_path,
    )
    return report


if __name__ == "__main__":
    run_association_mining()
