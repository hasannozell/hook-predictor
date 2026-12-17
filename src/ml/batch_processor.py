"""Toplu CSV Video Taslağı Analiz (Batch Scoring) Modülü."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd

from src.config import CATEGORIES, PLATFORMS
from src.ml.predictor import get_engine

REQUIRED_COLUMNS = {"title", "hook_text"}


def generate_sample_batch_df() -> pd.DataFrame:
    """Kullanıcının indirip düzenleyebileceği örnek toplu analiz CSV şablonunu döndürür."""
    return pd.DataFrame(
        [
            {
                "title": "ChatGPT Gizli Prompt Taktiği",
                "hook_text": "Sakın bunu yapma! ChatGPT kullanırken %90 kişinin yaptığı 3 gizli hatayı biliyor muydun?",
                "hashtags": "#yapayzeka #chatgpt #shorts #teknoloji",
                "publish_hour": 20,
                "platform": "TikTok",
                "category": "Teknoloji & Yapay Zeka",
            },
            {
                "title": "Yeni Uygulama İncelemesi",
                "hook_text": "Bugün sizlerle birlikte yeni bir uygulama incelemesi yapacağız ve genel notlarımıza bakacağız.",
                "hashtags": "#uygulama #teknoloji #ai #shorts #keşfet #trend #viral #yeni",
                "publish_hour": 4,
                "platform": "YouTube Shorts",
                "category": "Teknoloji & Yapay Zeka",
            },
            {
                "title": "5 Dakikada Fit Kahvaltı",
                "hook_text": "Sabah 5 dakikada hazırlayabileceğin bu 3 malzemeli tarifi denedin mi?",
                "hashtags": "#yemek #tarif #kahvaltı #shorts",
                "publish_hour": 19,
                "platform": "YouTube Shorts",
                "category": "Yemek & Tarif",
            },
            {
                "title": "Freelance Müşteri Bulma",
                "hook_text": "Neden ilk 30 günde hiç müşteri bulamıyorsun? İşte kimsenin söylemediği 4 kural!",
                "hashtags": "#girişimcilik #finans #freelance #shorts",
                "publish_hour": 21,
                "platform": "TikTok",
                "category": "Finans & Girişimcilik",
            },
        ]
    )


def score_batch_dataframe(df: pd.DataFrame, max_rows: int = 200) -> pd.DataFrame:
    """CSV DataFrame'indeki tüm video taslaklarını topluca analiz eder ve zenginleştirir."""
    normalized_cols = {c.strip().lower(): c for c in df.columns}
    missing = REQUIRED_COLUMNS - set(normalized_cols.keys())
    if missing:
        raise ValueError(
            f"CSV dosyasında zorunlu sütunlar eksik: {sorted(missing)}. "
            "Zorunlu sütunlar: 'title', 'hook_text' (opsiyonel: 'hashtags', 'publish_hour', 'platform', 'category')."
        )

    work_df = df.head(max_rows).copy()
    engine = get_engine()
    results: List[Dict[str, Any]] = []

    for idx, row in work_df.iterrows():
        title = str(row.get(normalized_cols["title"], "") or "").strip()
        hook = str(row.get(normalized_cols["hook_text"], "") or "").strip()
        if not title and not hook:
            continue

        hashtags = str(row.get(normalized_cols.get("hashtags", ""), "") or "").strip()
        raw_hour = row.get(normalized_cols.get("publish_hour", ""), 19)
        try:
            publish_hour = int(float(raw_hour)) % 24 if pd.notna(raw_hour) else 19
        except (ValueError, TypeError):
            publish_hour = 19

        platform = str(row.get(normalized_cols.get("platform", ""), PLATFORMS[0]) or PLATFORMS[0]).strip()
        if platform not in PLATFORMS:
            platform = PLATFORMS[0]

        category = str(row.get(normalized_cols.get("category", ""), CATEGORIES[0]) or CATEGORIES[0]).strip()
        if category not in CATEGORIES:
            category = CATEGORIES[0]

        pred = engine.predict(
            title=title or hook[:50],
            hook_text=hook or title,
            hashtags=hashtags,
            publish_hour=publish_hour,
            platform=platform,
            category=category,
            include_what_if=True,
        )

        top_rec = pred["recommendations"][0]["title"] if pred["recommendations"] else "Optimal"
        cls_label = pred["classification"]["predicted_class"] if pred.get("classification") else pred["tier"]["label"]
        persona = pred["cluster_persona"]["persona_name"] if pred.get("cluster_persona") else "-"

        results.append(
            {
                "row_no": int(idx) + 1,
                "platform": platform,
                "category": category,
                "title": title,
                "hook_text": hook,
                "publish_hour": f"{publish_hour:02d}:00",
                "predicted_score": pred["predicted_score"],
                "predicted_engagement_rate": pred["predicted_engagement_rate"],
                "predicted_class": cls_label,
                "cluster_persona": persona,
                "best_hour": pred["best_hour"]["hour_label"],
                "top_recommendation": top_rec,
            }
        )

    out_df = pd.DataFrame(results)
    if not out_df.empty:
        out_df = out_df.sort_values(by="predicted_score", ascending=False).reset_index(drop=True)
    return out_df
