"""Gerçek YouTube Shorts Videoları için Kanal & Geçmiş Performans Zenginleştirici.

Mevcut SQLite veri tabanındaki doğrulanmış gerçek videolar (`source='scraped', metrics_verified=1`)
için şu gerçek kanal metriklerini sızıntısız (leakage-free) olarak toplar:

  1. Aşama 1 (Video Sayfası): `channel_id`, `channel_name`, `subscriber_count` (abone sayısı).
  2. Aşama 2 (Kanal Shorts Geçmişi + DB İçi Leave-One-Out):
     - Her kanalın `/channel/{channel_id}/shorts` sekmesindeki DİĞER kısa videoların izlenmeleri
       toplanır; hedef videonun kendi `video_id`'si kesinlikle hariç tutulur (sıfır veri sızıntısı).
     - Aynı kanaldan DB'de birden fazla video varsa, yine hedef video dışlanarak (Leave-One-Out)
       `channel_avg_engagement` ve yedek `channel_avg_views` hesaplanır.

Çalıştırma (PowerShell):
    python -m src.scraper.creator_enricher --workers 4 --delay 0.35
    python run_pipeline.py --source scraped --retrain-only
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests

from src.config import DB_PATH
from src.database import (
    get_connection,
    get_creator_enrichment_stats,
    init_db,
    update_video_creator_metadata,
)
from src.scraper.youtube_shorts_scraper import (
    DEFAULT_HEADERS,
    _contains_challenge,
    _extract_yt_initial_data,
    _parse_renderer_item,
    _walk_video_renderers,
    parse_detail_page_metadata,
)

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _raw_youtube_id(video_id: str) -> str:
    """'yt_abc123XYZ01' biçimindeki iç ID'den 11 karakterlik YouTube video ID'sini çıkarır."""
    vid = (video_id or "").strip()
    if vid.startswith("yt_"):
        return vid[3:]
    return vid


def parse_channel_shorts_views(html_text: str) -> Dict[str, int]:
    """YouTube kanal `/shorts` sekmesinden {raw_video_id: views} sözlüğü çıkarır."""
    from src.scraper.youtube_shorts_scraper import parse_compact_number

    yt_data = _extract_yt_initial_data(html_text)
    if not yt_data:
        return {}
    found: List[Tuple[str, Dict[str, Any]]] = []
    _walk_video_renderers(yt_data, found)
    out: Dict[str, int] = {}
    for kind, item in found:
        parsed = _parse_renderer_item(kind, item, category="Genel")
        if not parsed or not parsed.get("raw_id"):
            continue
        raw_id = str(parsed["raw_id"])
        views = int(parsed.get("views", 0))
        if views <= 1 and kind == "shorts_vm":
            # Kanal /shorts sekmesindeki overlayMetadata.secondaryText.content alanını kontrol et
            sec_txt = (
                item.get("overlayMetadata", {})
                .get("secondaryText", {})
                .get("content", "")
            )
            acc_txt = str(item.get("accessibilityText", ""))
            views = parse_compact_number(sec_txt) or parse_compact_number(acc_txt)
        if views > 1:
            out[raw_id] = views
    return out


def compute_loo_channel_baselines(db_path: Path = DB_PATH) -> int:
    """Aynı kanaldan DB'de ≥2 video varsa, hedef videoyu hariç tutarak (LOO) kanal ortalamalarını günceller."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT video_id, channel_id, views, engagement_rate, channel_avg_views, channel_avg_engagement
            FROM videos
            WHERE source = 'scraped' AND metrics_verified = 1 AND channel_id != ''
            """
        ).fetchall()

    by_channel: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_channel[str(r["channel_id"])].append(dict(r))

    updates: List[Dict[str, Any]] = []
    for cid, items in by_channel.items():
        if len(items) < 2:
            continue
        for cur in items:
            others = [o for o in items if o["video_id"] != cur["video_id"]]
            if not others:
                continue
            other_views = [float(o["views"]) for o in others if float(o["views"]) > 0]
            other_engs = [float(o["engagement_rate"]) for o in others if float(o["engagement_rate"]) > 0]

            upd: Dict[str, Any] = {"video_id": cur["video_id"], "creator_enriched": 1}
            if float(cur["channel_avg_views"] or 0.0) <= 0.0 and other_views:
                upd["channel_avg_views"] = round(float(np.median(other_views)), 1)
            if other_engs:
                upd["channel_avg_engagement"] = round(float(np.median(other_engs)), 3)
            if "channel_avg_views" in upd or "channel_avg_engagement" in upd:
                updates.append(upd)

    if updates:
        return update_video_creator_metadata(updates, db_path=db_path)
    return 0


def enrich_existing_videos(
    db_path: Path = DB_PATH,
    workers: int = 4,
    delay_seconds: float = 0.35,
    max_videos: Optional[int] = None,
    fetch_channel_tabs: bool = True,
    max_channels: Optional[int] = None,
) -> Dict[str, Any]:
    """SQLite'taki doğrulanmış gerçek YouTube Shorts kayıtlarını kanal/abone geçmişiyle zenginleştirir."""
    init_db(db_path)
    n_workers = max(1, min(int(workers), 6))

    with get_connection(db_path) as conn:
        pending_rows = conn.execute(
            """
            SELECT video_id
            FROM videos
            WHERE source = 'scraped'
              AND metrics_verified = 1
              AND video_id LIKE 'yt_%'
              AND (creator_enriched = 0 OR channel_id = '')
            ORDER BY id ASC
            """
        ).fetchall()

    pending_ids = [str(r["video_id"]) for r in pending_rows]
    if max_videos is not None:
        pending_ids = pending_ids[: int(max_videos)]

    logger.info(
        "Aşama 1 başlıyor: %d video için kanal ID & abone sayısı çekilecek (workers=%d)...",
        len(pending_ids),
        n_workers,
    )

    challenge_event = threading.Event()
    thread_local = threading.local()

    def _get_session() -> requests.Session:
        sess = getattr(thread_local, "session", None)
        if sess is None:
            sess = requests.Session()
            sess.headers.update(DEFAULT_HEADERS)
            sess.cookies.set("PREF", "hl=tr&gl=TR", domain=".youtube.com")
            thread_local.session = sess
        return sess

    def _fetch_video_creator(video_id: str) -> Optional[Dict[str, Any]]:
        if challenge_event.is_set():
            return None
        raw_id = _raw_youtube_id(video_id)
        url = f"https://www.youtube.com/watch?v={raw_id}"
        try:
            resp = _get_session().get(url, timeout=14)
            if resp.status_code == 429 or _contains_challenge(resp.text):
                logger.warning("Rate-limit / doğrulama algılandı (HTTP %d); zenginleştirme nazikçe durduruluyor.", resp.status_code)
                challenge_event.set()
                return None
            time.sleep(max(0.15, delay_seconds))
            if resp.status_code != 200:
                return None
            meta = parse_detail_page_metadata(resp.text)
            if meta.get("channel_id") or meta.get("subscriber_count", 0) > 0:
                return {
                    "video_id": video_id,
                    "channel_id": meta.get("channel_id", ""),
                    "channel_name": meta.get("channel_name", ""),
                    "subscriber_count": int(meta.get("subscriber_count", 0) or 0),
                    "creator_enriched": 1,
                }
        except requests.RequestException as exc:
            logger.debug("Video kanal bilgisi alınamadı (%s): %s", raw_id, exc)
        return None

    stage1_saved = 0
    buffer: List[Dict[str, Any]] = []
    if pending_ids:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_fetch_video_creator, vid) for vid in pending_ids]
            for idx, fut in enumerate(as_completed(futs), start=1):
                res = fut.result()
                if res:
                    buffer.append(res)
                if len(buffer) >= 25:
                    stage1_saved += update_video_creator_metadata(buffer, db_path=db_path)
                    buffer.clear()
                    logger.info("[Aşama 1] İlerleme: %d / %d (güncellenen: %d)", idx, len(pending_ids), stage1_saved)
        if buffer:
            stage1_saved += update_video_creator_metadata(buffer, db_path=db_path)
            buffer.clear()

    # Aşama 2A: Önce kanal `/shorts` sekmelerinden diğer videoların medyan izlenmelerini topla (sıfır sızıntı)
    stage2_updated = 0
    if fetch_channel_tabs and not challenge_event.is_set():
        with get_connection(db_path) as conn:
            ch_rows = conn.execute(
                """
                SELECT video_id, channel_id
                FROM videos
                WHERE source = 'scraped'
                  AND metrics_verified = 1
                  AND channel_id != ''
                  AND channel_avg_views <= 0
                """
            ).fetchall()

        ch_to_vids: Dict[str, List[str]] = defaultdict(list)
        for r in ch_rows:
            ch_to_vids[str(r["channel_id"])].append(str(r["video_id"]))

        unique_cids = list(ch_to_vids.keys())
        if max_channels is not None:
            unique_cids = unique_cids[: int(max_channels)]

        logger.info("Aşama 2 başlıyor: %d benzersiz kanalın Shorts geçmişi taranacak...", len(unique_cids))

        def _fetch_channel_tab(cid: str) -> List[Dict[str, Any]]:
            if challenge_event.is_set():
                return []
            url = f"https://www.youtube.com/channel/{cid}/shorts"
            try:
                resp = _get_session().get(url, timeout=14)
                if resp.status_code == 429 or _contains_challenge(resp.text):
                    logger.warning("Kanal sekmesinde rate-limit (HTTP %d); durduruluyor.", resp.status_code)
                    challenge_event.set()
                    return []
                time.sleep(max(0.2, delay_seconds))
                if resp.status_code != 200:
                    return []
                views_map = parse_channel_shorts_views(resp.text)
                if not views_map:
                    return []

                out_updates: List[Dict[str, Any]] = []
                for vid in ch_to_vids[cid]:
                    raw_target = _raw_youtube_id(vid)
                    # Sızıntı önleme: hedef videonun kendi izlenmesini kesinlikle hariç tut!
                    other_views = [v for rid, v in views_map.items() if rid != raw_target and v > 0]
                    if other_views:
                        out_updates.append(
                            {
                                "video_id": vid,
                                "channel_avg_views": round(float(np.median(other_views)), 1),
                                "creator_enriched": 1,
                            }
                        )
                return out_updates
            except requests.RequestException as exc:
                logger.debug("Kanal sekmesi alınamadı (%s): %s", cid, exc)
                return []

        ch_buf: List[Dict[str, Any]] = []
        if unique_cids:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                futs = [pool.submit(_fetch_channel_tab, cid) for cid in unique_cids]
                for idx, fut in enumerate(as_completed(futs), start=1):
                    items = fut.result()
                    if items:
                        ch_buf.extend(items)
                    if len(ch_buf) >= 30:
                        stage2_updated += update_video_creator_metadata(ch_buf, db_path=db_path)
                        ch_buf.clear()
                        logger.info("[Aşama 2] Kanal ilerlemesi: %d / %d (güncellenen video: %d)", idx, len(unique_cids), stage2_updated)
            if ch_buf:
                stage2_updated += update_video_creator_metadata(ch_buf, db_path=db_path)
                ch_buf.clear()

    # Aşama 2B: Aynı kanaldan DB'de birden fazla video varsa LOO etkileşim & izlenme ortalamalarını doldur
    loo_updated = compute_loo_channel_baselines(db_path=db_path)
    stats = get_creator_enrichment_stats(db_path=db_path)
    summary = {
        "stage1_videos_updated": stage1_saved,
        "stage2_channel_tab_updated": stage2_updated,
        "loo_db_updated": loo_updated,
        "stopped_by_challenge": int(challenge_event.is_set()),
        "db_creator_stats": stats,
    }
    logger.info("Kanal zenginleştirme tamamlandı: %s", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="HookPredictor YouTube Kanal & Abone Zenginleştirici")
    parser.add_argument("--workers", type=int, default=4, help="Eşzamanlı iş parçacığı sayısı (1-6)")
    parser.add_argument("--delay", type=float, default=0.35, help="İstekler arası nazik bekleme (sn)")
    parser.add_argument("--max-videos", type=int, default=None, help="En fazla işlenecek video sayısı")
    parser.add_argument("--max-channels", type=int, default=None, help="En fazla taranacak benzersiz kanal sayısı")
    parser.add_argument("--skip-channel-tabs", action="store_true", help="Kanal /shorts sekme taramasını atla")
    args = parser.parse_args()

    enrich_existing_videos(
        workers=args.workers,
        delay_seconds=args.delay,
        max_videos=args.max_videos,
        fetch_channel_tabs=not args.skip_channel_tabs,
        max_channels=args.max_channels,
    )


if __name__ == "__main__":
    main()
