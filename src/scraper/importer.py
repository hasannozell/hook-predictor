"""Gerçek Kazınmış Video Verisi (CSV) İçe Aktarma Modülü.

Ekip üyelerinin farklı bir bilgisayarda veya dış araçla topladığı gerçek
YouTube Shorts / TikTok CSV kayıtlarını doğrulayıp `source='scraped', metrics_verified=1`
etiketiyle SQLite veri tabanına (`videos` tablosu) aktarır.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from src.config import CATEGORIES, DB_PATH, PLATFORMS
from src.database import upsert_videos
from src.scraper.youtube_shorts_scraper import extract_hashtags, extract_hook_from_title

REQUIRED_IMPORT_COLS = {"title", "views", "likes"}


def generate_scraped_import_template_df() -> pd.DataFrame:
    """Gerçek veri içe aktarma için örnek CSV şablonunu döndürür."""
    return pd.DataFrame(
        [
            {
                "video_id": "yt_real_demo01",
                "platform": "YouTube Shorts",
                "category": "Teknoloji & Yapay Zeka",
                "title": "ChatGPT'nin kimsenin bilmediği 3 özelliği! #yapayzeka #shorts",
                "hook_text": "ChatGPT'nin kimsenin bilmediği 3 özelliği!",
                "hashtags": "#yapayzeka #shorts #chatgpt",
                "publish_hour": 20,
                "views": 185400,
                "likes": 11200,
                "comments": 342,
            }
        ]
    )


def import_scraped_csv_df(df: pd.DataFrame, db_path: Path = DB_PATH) -> Dict[str, Any]:
    """Gerçek video metriklerini içeren DataFrame'i doğrulayıp SQLite'a `source='scraped'` olarak yazar."""
    col_map = {c.strip().lower(): c for c in df.columns}
    missing = REQUIRED_IMPORT_COLS - set(col_map.keys())
    if missing:
        raise ValueError(
            f"CSV dosyasında zorunlu sütunlar eksik: {sorted(missing)}. "
            "Zorunlu sütunlar: 'title', 'views', 'likes' (opsiyonel: 'video_id', 'comments', 'hook_text', 'hashtags', 'publish_hour', 'platform', 'category')."
        )

    records: List[Dict[str, Any]] = []
    skipped = 0
    now_iso = datetime.now(timezone.utc).isoformat()

    for idx, row in df.iterrows():
        title = str(row.get(col_map["title"], "") or "").strip()
        if not title:
            skipped += 1
            continue

        try:
            views = int(float(row.get(col_map["views"], 0)))
            likes = int(float(row.get(col_map["likes"], 0)))
            comments = int(float(row.get(col_map.get("comments", ""), 0) or 0))
        except (ValueError, TypeError):
            skipped += 1
            continue

        if views <= 0 or likes < 0 or comments < 0:
            skipped += 1
            continue

        raw_vid = str(row.get(col_map.get("video_id", ""), "") or "").strip()
        if not raw_vid:
            digest = hashlib.md5(f"{title}_{views}_{likes}_{idx}".encode("utf-8")).hexdigest()[:12]
            raw_vid = f"csv_{digest}"

        hook_col = col_map.get("hook_text")
        hook_text = str(row.get(hook_col, "") or "").strip() if hook_col else ""
        if not hook_text:
            hook_text = extract_hook_from_title(title)

        tag_col = col_map.get("hashtags")
        hashtags = str(row.get(tag_col, "") or "").strip() if tag_col else ""
        if not hashtags:
            hashtags = extract_hashtags(title)

        hour_col = col_map.get("publish_hour")
        try:
            publish_hour = int(float(row.get(hour_col, 19))) % 24 if hour_col and pd.notna(row.get(hour_col)) else 19
        except (ValueError, TypeError):
            publish_hour = 19

        plat_col = col_map.get("platform")
        platform = str(row.get(plat_col, PLATFORMS[0]) or PLATFORMS[0]).strip() if plat_col else PLATFORMS[0]
        if platform not in PLATFORMS:
            platform = PLATFORMS[0]

        cat_col = col_map.get("category")
        category = str(row.get(cat_col, CATEGORIES[0]) or CATEGORIES[0]).strip() if cat_col else CATEGORIES[0]
        if category not in CATEGORIES:
            category = CATEGORIES[0]

        records.append(
            {
                "video_id": raw_vid,
                "platform": platform,
                "category": category,
                "title": title,
                "hook_text": hook_text,
                "hashtags": hashtags,
                "publish_hour": publish_hour,
                "views": views,
                "likes": likes,
                "comments": comments,
                "source": "scraped",
                "metrics_verified": 1,
                "data_origin_note": "csv_imported_real",
                "scraped_at": now_iso,
            }
        )

    inserted = upsert_videos(records, db_path=db_path)
    return {
        "inserted": inserted,
        "skipped": skipped,
        "total_processed": len(df),
    }
