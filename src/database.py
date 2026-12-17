"""SQLite veri tabanı katmanı (videos, analysis_history, user_quotas).

İleride PostgreSQL'e geçiş için tüm sorgular standart SQL ile yazılmıştır.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd

from src.config import DATA_DIR, DB_PATH, FREE_DAILY_LIMIT


@contextmanager
def get_connection(db_path: Path = DB_PATH):
    """SQLite bağlantı bağlam yöneticisi."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: Path = DB_PATH) -> None:
    """Veri tabanı tablolarını ve indekslerini oluşturur."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS videos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                video_id TEXT UNIQUE NOT NULL,
                platform TEXT NOT NULL,
                category TEXT NOT NULL,
                title TEXT NOT NULL,
                hook_text TEXT NOT NULL,
                hashtags TEXT DEFAULT '',
                publish_hour INTEGER NOT NULL,
                views INTEGER NOT NULL,
                likes INTEGER NOT NULL,
                comments INTEGER NOT NULL,
                engagement_rate REAL NOT NULL,
                virality_score REAL NOT NULL,
                source TEXT NOT NULL DEFAULT 'scraped',
                metrics_verified INTEGER NOT NULL DEFAULT 1,
                data_origin_note TEXT DEFAULT '',
                scraped_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_videos_platform ON videos(platform);
            CREATE INDEX IF NOT EXISTS idx_videos_category ON videos(category);
            CREATE INDEX IF NOT EXISTS idx_videos_source ON videos(source);

            CREATE TABLE IF NOT EXISTS analysis_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                platform TEXT NOT NULL,
                category TEXT NOT NULL,
                title TEXT NOT NULL,
                hook_text TEXT NOT NULL,
                hashtags TEXT DEFAULT '',
                publish_hour INTEGER NOT NULL,
                predicted_score REAL NOT NULL,
                predicted_engagement_rate REAL NOT NULL,
                recommendations_json TEXT DEFAULT '[]',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS user_quotas (
                user_id TEXT PRIMARY KEY,
                plan TEXT NOT NULL DEFAULT 'free',
                usage_date TEXT NOT NULL,
                daily_count INTEGER NOT NULL DEFAULT 0
            );
            """
        )
        # Mevcut SQLite veri tabanları için geriye dönük uyumlu şema göçü
        existing_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(videos)").fetchall()
        }
        if "metrics_verified" not in existing_cols:
            conn.execute("ALTER TABLE videos ADD COLUMN metrics_verified INTEGER NOT NULL DEFAULT 1")
        if "data_origin_note" not in existing_cols:
            conn.execute("ALTER TABLE videos ADD COLUMN data_origin_note TEXT DEFAULT ''")


def upsert_videos(records: Iterable[Dict[str, Any]], db_path: Path = DB_PATH) -> int:
    """Video kayıtlarını toplu olarak ekler veya günceller."""
    init_db(db_path)
    now_iso = datetime.now(timezone.utc).isoformat()
    rows = []
    for rec in records:
        views = max(int(rec.get("views", 0)), 1)
        likes = max(int(rec.get("likes", 0)), 0)
        comments = max(int(rec.get("comments", 0)), 0)
        engagement_rate = rec.get("engagement_rate")
        if engagement_rate is None:
            engagement_rate = round(((likes + comments * 3.0) / views) * 100.0, 4)

        virality_score = rec.get("virality_score")
        if virality_score is None:
            # İzlenme ölçeği + etkileşim oranının dengeli 0-100 bileşik skoru
            import math

            view_component = min(math.log10(views + 1) / 6.5, 1.0) * 45.0
            eng_component = min(float(engagement_rate) / 14.0, 1.0) * 55.0
            virality_score = round(max(1.0, min(99.0, view_component + eng_component)), 2)

        source_val = str(rec.get("source", "scraped"))
        metrics_verified = int(rec.get("metrics_verified", 1))
        origin_note = str(
            rec.get(
                "data_origin_note",
                "synthetic_simulation" if source_val == "seed" else "scraped_public",
            )
        )

        rows.append(
            (
                str(rec["video_id"]),
                str(rec.get("platform", "YouTube Shorts")),
                str(rec.get("category", "Teknoloji & Yapay Zeka")),
                str(rec["title"]).strip(),
                str(rec.get("hook_text", rec["title"])).strip(),
                str(rec.get("hashtags", "")).strip(),
                int(rec.get("publish_hour", 19)) % 24,
                views,
                likes,
                comments,
                float(engagement_rate),
                float(virality_score),
                source_val,
                metrics_verified,
                origin_note,
                str(rec.get("scraped_at", now_iso)),
            )
        )

    if not rows:
        return 0

    with get_connection(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO videos (
                video_id, platform, category, title, hook_text, hashtags,
                publish_hour, views, likes, comments, engagement_rate,
                virality_score, source, metrics_verified, data_origin_note, scraped_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(video_id) DO UPDATE SET
                views = excluded.views,
                likes = excluded.likes,
                comments = excluded.comments,
                engagement_rate = excluded.engagement_rate,
                virality_score = excluded.virality_score,
                metrics_verified = excluded.metrics_verified,
                data_origin_note = excluded.data_origin_note,
                scraped_at = excluded.scraped_at
            """,
            rows,
        )
    return len(rows)


def load_videos_df(
    source: Optional[str] = None,
    verified_only: bool = True,
    db_path: Path = DB_PATH,
) -> pd.DataFrame:
    """Veri tabanındaki videoları pandas DataFrame olarak döndürür.

    Args:
        source: 'scraped', 'seed' veya tümü için None.
        verified_only: True ise yalnızca doğrulanmış metriklere sahip kayıtları getirir.
    """
    init_db(db_path)
    clauses: List[str] = []
    params: List[Any] = []
    if source and source != "all":
        clauses.append("source = ?")
        params.append(source)
    if verified_only:
        clauses.append("metrics_verified = 1")

    query = "SELECT * FROM videos"
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY id ASC"

    with get_connection(db_path) as conn:
        return pd.read_sql_query(query, conn, params=params)


def get_video_stats(db_path: Path = DB_PATH) -> Dict[str, Any]:
    """Veri seti özet istatistiklerini gerçek (scraped) ve sentetik (seed) ayrımıyla döndürür."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        summary = conn.execute(
            """
            SELECT
                COUNT(*) AS total_videos,
                AVG(views) AS avg_views,
                AVG(engagement_rate) AS avg_engagement_rate,
                AVG(virality_score) AS avg_virality_score,
                SUM(CASE WHEN source = 'scraped' THEN 1 ELSE 0 END) AS scraped_count,
                SUM(CASE WHEN source = 'scraped' AND metrics_verified = 1 THEN 1 ELSE 0 END) AS scraped_verified_count,
                SUM(CASE WHEN source = 'seed' THEN 1 ELSE 0 END) AS seed_count
            FROM videos
            """
        ).fetchone()
        platforms = conn.execute(
            "SELECT platform, COUNT(*) AS count FROM videos GROUP BY platform"
        ).fetchall()
        categories = conn.execute(
            "SELECT category, COUNT(*) AS count, ROUND(AVG(virality_score), 2) AS avg_score "
            "FROM videos GROUP BY category ORDER BY avg_score DESC"
        ).fetchall()
        by_source = conn.execute(
            """
            SELECT
                source,
                COUNT(*) AS count,
                SUM(CASE WHEN metrics_verified = 1 THEN 1 ELSE 0 END) AS verified_count,
                ROUND(AVG(views), 1) AS avg_views,
                ROUND(AVG(engagement_rate), 2) AS avg_engagement_rate,
                ROUND(AVG(virality_score), 2) AS avg_virality_score
            FROM videos
            GROUP BY source
            """
        ).fetchall()

    scraped_count = int(summary["scraped_count"] or 0)
    scraped_verified = int(summary["scraped_verified_count"] or 0)
    seed_count = int(summary["seed_count"] or 0)

    return {
        "total_videos": int(summary["total_videos"] or 0),
        "avg_views": round(float(summary["avg_views"] or 0), 1),
        "avg_engagement_rate": round(float(summary["avg_engagement_rate"] or 0), 2),
        "avg_virality_score": round(float(summary["avg_virality_score"] or 0), 2),
        "scraped_count": scraped_count,
        "scraped_verified_count": scraped_verified,
        "seed_count": seed_count,
        "is_synthetic_only": scraped_verified == 0 and seed_count > 0,
        "by_platform": [dict(r) for r in platforms],
        "by_category": [dict(r) for r in categories],
        "by_source": [dict(r) for r in by_source],
    }


def get_quota_status(user_id: str = "demo_user", db_path: Path = DB_PATH) -> Dict[str, Any]:
    """Kullanıcının Freemium günlük analiz kotasını döndürür."""
    init_db(db_path)
    today_str = date.today().isoformat()
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT user_id, plan, usage_date, daily_count FROM user_quotas WHERE user_id = ?",
            (user_id,),
        ).fetchone()

        if row is None:
            conn.execute(
                "INSERT INTO user_quotas (user_id, plan, usage_date, daily_count) VALUES (?, 'free', ?, 0)",
                (user_id, today_str),
            )
            plan = "free"
            daily_count = 0
        else:
            plan = row["plan"]
            if row["usage_date"] != today_str:
                conn.execute(
                    "UPDATE user_quotas SET usage_date = ?, daily_count = 0 WHERE user_id = ?",
                    (today_str, user_id),
                )
                daily_count = 0
            else:
                daily_count = int(row["daily_count"])

    remaining = None if plan == "pro" else max(0, FREE_DAILY_LIMIT - daily_count)
    allowed = plan == "pro" or daily_count < FREE_DAILY_LIMIT
    return {
        "user_id": user_id,
        "plan": plan,
        "daily_used": daily_count,
        "daily_limit": None if plan == "pro" else FREE_DAILY_LIMIT,
        "remaining": remaining,
        "allowed": allowed,
    }


def consume_quota(user_id: str = "demo_user", db_path: Path = DB_PATH) -> Dict[str, Any]:
    """Kota uygunsa 1 analiz hakkı düşer; güncel durumu döndürür."""
    status = get_quota_status(user_id, db_path)
    if not status["allowed"]:
        return status

    today_str = date.today().isoformat()
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE user_quotas SET usage_date = ?, daily_count = daily_count + 1 WHERE user_id = ?",
            (today_str, user_id),
        )
    return get_quota_status(user_id, db_path)


def set_user_plan(user_id: str = "demo_user", plan: str = "pro", db_path: Path = DB_PATH) -> Dict[str, Any]:
    """Kullanıcı planını ('free' veya 'pro') günceller."""
    if plan not in {"free", "pro"}:
        raise ValueError("Plan 'free' veya 'pro' olmalıdır.")
    get_quota_status(user_id, db_path)
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE user_quotas SET plan = ? WHERE user_id = ?",
            (plan, user_id),
        )
    return get_quota_status(user_id, db_path)


def log_analysis(
    user_id: str,
    platform: str,
    category: str,
    title: str,
    hook_text: str,
    hashtags: str,
    publish_hour: int,
    predicted_score: float,
    predicted_engagement_rate: float,
    recommendations: List[Dict[str, Any]],
    db_path: Path = DB_PATH,
) -> None:
    """Yapılan canlı kanca analizini geçmiş tablosuna kaydeder."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO analysis_history (
                user_id, platform, category, title, hook_text, hashtags,
                publish_hour, predicted_score, predicted_engagement_rate,
                recommendations_json, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                platform,
                category,
                title,
                hook_text,
                hashtags,
                int(publish_hour) % 24,
                float(predicted_score),
                float(predicted_engagement_rate),
                json.dumps(recommendations, ensure_ascii=False),
                datetime.now(timezone.utc).isoformat(),
            ),
        )


def get_recent_analyses(limit: int = 20, db_path: Path = DB_PATH) -> List[Dict[str, Any]]:
    """Son yapılan analizleri döndürür."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM analysis_history ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    result = []
    for r in rows:
        item = dict(r)
        try:
            item["recommendations"] = json.loads(item.pop("recommendations_json", "[]"))
        except json.JSONDecodeError:
            item["recommendations"] = []
        result.append(item)
    return result
