"""YouTube Shorts herkese açık veri toplama boru hattı (SeleniumBase).

Görev 1 - Veri Mühendisi Modülü:
- Resmi API kullanmadan, herkese açık YouTube Shorts arama sonuçlarından
  video başlığı, hashtag'ler, izlenme, beğeni ve yorum sayılarını toplar.
- Toplanan kayıtları doğrudan SQLite veri tabanına (`videos` tablosu) yazar.
- Rate-limit, doğrulama veya CAPTCHA ile karşılaşılırsa kazımayı nazikçe
  durdurur ve o ana kadar toplanan verileri kaydeder.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
import urllib.parse
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from bs4 import BeautifulSoup

from src.config import CATEGORIES, DEFAULT_SEARCH_QUERIES
from src.database import init_db, upsert_videos

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

CHALLENGE_MARKERS = (
    "unusual traffic",
    "verify you are human",
    "captcha",
    "recaptcha",
    "robot olmadığınızı",
)


def parse_compact_number(text: str) -> int:
    """'1,2 Mn görüntüleme', '45 B', '12.3K views' gibi ifadeleri tam sayıya çevirir."""
    if not text:
        return 0
    cleaned = text.lower().strip()
    cleaned = cleaned.replace("\xa0", " ")

    match = re.search(r"(\d+(?:[.,]\d+)?)\s*(mn|milyon|m|bin|b|k)?", cleaned)
    if not match:
        digits = re.sub(r"[^\d]", "", cleaned)
        return int(digits) if digits else 0

    num_str, suffix = match.group(1), match.group(2)
    # 1.250 gibi binlik ayırıcı mı yoksa 1,2 Mn ondalık mı ayırt et
    if suffix:
        num = float(num_str.replace(",", "."))
        multipliers = {
            "k": 1_000,
            "b": 1_000,
            "bin": 1_000,
            "m": 1_000_000,
            "mn": 1_000_000,
            "milyon": 1_000_000,
        }
        return int(num * multipliers.get(suffix, 1))

    digits = re.sub(r"[^\d]", "", num_str)
    return int(digits) if digits else 0


def extract_hashtags(text: str) -> str:
    """Başlık veya açıklamadan hashtag'leri çıkarır."""
    tags = re.findall(r"#[\wçğıöşüÇĞİÖŞÜ]+", text or "")
    return " ".join(dict.fromkeys(tags))


def extract_hook_from_title(title: str) -> str:
    """Başlıktan hashtag'leri temizleyerek ilk kanca cümlesini üretir."""
    no_tags = re.sub(r"#[\wçğıöşüÇĞİÖŞÜ]+", "", title or "").strip()
    parts = re.split(r"[|\n]+", no_tags)
    hook = parts[0].strip() if parts else no_tags
    return hook or title.strip()


def infer_category(query: str) -> str:
    """Arama sorgusundan en yakın kategoriyi tahmin eder."""
    q = query.lower()
    mapping = {
        "yapay zeka": "Teknoloji & Yapay Zeka",
        "yazılım": "Teknoloji & Yapay Zeka",
        "teknoloji": "Teknoloji & Yapay Zeka",
        "finans": "Finans & Girişimcilik",
        "girişim": "Finans & Girişimcilik",
        "verimlilik": "Eğitim & Verimlilik",
        "eğitim": "Eğitim & Verimlilik",
        "yemek": "Yemek & Tarif",
        "tarif": "Yemek & Tarif",
        "fitness": "Spor & Sağlık",
        "spor": "Spor & Sağlık",
        "oyun": "Oyun & Espor",
        "mizah": "Eğlence & Mizah",
    }
    for kw, cat in mapping.items():
        if kw in q:
            return cat
    return CATEGORIES[0]


def _contains_challenge(page_source: str) -> bool:
    lower = (page_source or "").lower()
    return any(marker in lower for marker in CHALLENGE_MARKERS)


def _extract_yt_initial_data(html: str) -> Optional[Dict[str, Any]]:
    """Sayfa kaynağından ytInitialData JSON nesnesini güvenli biçimde ayıklar."""
    patterns = [
        r"var ytInitialData\s*=\s*(\{.*?\});</script>",
        r"window\[\"ytInitialData\"\]\s*=\s*(\{.*?\});",
    ]
    for pat in patterns:
        match = re.search(pat, html, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                continue
    return None


def _walk_video_renderers(node: Any, results: List[Dict[str, Any]]) -> None:
    """ytInitialData ağacında videoRenderer ve reelItemRenderer düğümlerini toplar."""
    if isinstance(node, dict):
        if "videoRenderer" in node:
            results.append(("video", node["videoRenderer"]))
        elif "reelItemRenderer" in node:
            results.append(("reel", node["reelItemRenderer"]))
        elif "shortsLockupViewModel" in node:
            results.append(("shorts_vm", node["shortsLockupViewModel"]))
        for val in node.values():
            _walk_video_renderers(val, results)
    elif isinstance(node, list):
        for item in node:
            _walk_video_renderers(item, results)


def _parse_publish_hour_from_html(html_text: str) -> Optional[int]:
    """Video detay sayfasındaki ISO tarih bilgisinden gerçek yayın saatini ayıklar."""
    for pat in (
        r'"publishDate"\s*:\s*"(\d{4}-\d{2}-\d{2}T(\d{2}):\d{2}:\d{2})',
        r'"uploadDate"\s*:\s*"(\d{4}-\d{2}-\d{2}T(\d{2}):\d{2}:\d{2})',
        r'itemprop="datePublished"\s+content="(\d{4}-\d{2}-\d{2}T(\d{2}):\d{2}:\d{2})',
    ):
        m = re.search(pat, html_text or "")
        if m:
            return int(m.group(2)) % 24
    return None


def _parse_renderer_item(kind: str, item: Dict[str, Any], category: str) -> Optional[Dict[str, Any]]:
    """YouTube renderer JSON öğesini standart video sözlüğüne dönüştürür.

    Not: Arama listesinde beğeni/yorum/yayın saati bulunmadığı için bu aşamada
    sentetik tahmin atanmaz; kayıt `metrics_verified=0` olarak işaretlenir ve
    yalnızca detay sayfasından gerçek değerler okunduğunda `metrics_verified=1` yapılır.
    """
    video_id = ""
    title = ""
    views_text = ""

    if kind == "video":
        video_id = item.get("videoId", "")
        runs = item.get("title", {}).get("runs", [])
        title = "".join(r.get("text", "") for r in runs).strip()
        views_text = item.get("viewCountText", {}).get("simpleText", "")
    elif kind == "reel":
        video_id = item.get("videoId", "")
        title = item.get("headline", {}).get("simpleText", "").strip()
        views_text = item.get("viewCountText", {}).get("simpleText", "")
    elif kind == "shorts_vm":
        entity_id = item.get("entityId", "")
        video_id = entity_id.replace("shorts-shelf-item-", "")
        overlay = item.get("overlayMetadata", {})
        title = overlay.get("primaryText", {}).get("content", "").strip()
        views_text = overlay.get("secondaryText", {}).get("content", "")

    if not video_id or not title:
        return None

    views = max(parse_compact_number(views_text), 1)

    return {
        "video_id": f"yt_{video_id}",
        "raw_id": video_id,
        "platform": "YouTube Shorts",
        "category": category,
        "title": title,
        "hook_text": extract_hook_from_title(title),
        "hashtags": extract_hashtags(title),
        "publish_hour": 12,
        "views": views,
        "likes": 0,
        "comments": 0,
        "source": "scraped",
        "metrics_verified": 0,
        "data_origin_note": "youtube_search_only_unverified",
        "scraped_at": datetime.now(timezone.utc).isoformat(),
    }


def scrape_youtube_shorts(
    queries: Optional[List[str]] = None,
    max_per_query: int = 30,
    headless: bool = True,
    fetch_details: bool = False,
    delay_seconds: float = 2.0,
) -> int:
    """SeleniumBase ile herkese açık YouTube Shorts sonuçlarını kazır ve SQLite'a yazar.

    Args:
        queries: Arama sorguları listesi.
        max_per_query: Her sorgu başına toplanacak azami video sayısı.
        headless: Tarayıcıyı arka planda (headless) çalıştırır.
        fetch_details: True ise her videonun herkese açık sayfasından beğeni/yorum çeker.
        delay_seconds: Sayfalar arası nazik bekleme süresi (saniye).

    Returns:
        Veri tabanına kaydedilen toplam video sayısı.
    """
    from seleniumbase import SB

    init_db()
    target_queries = queries or DEFAULT_SEARCH_QUERIES
    total_saved = 0

    with SB(headless=headless) as sb:
        for query in target_queries:
            encoded_q = urllib.parse.quote_plus(query)
            # sp=EgIYAQ%3D%3D -> kısa videolar (<4 dk) filtresi
            url = f"https://www.youtube.com/results?search_query={encoded_q}&sp=EgIYAQ%253D%253D"
            logger.info("Sorgu taranıyor: '%s'", query)

            try:
                sb.open(url)
                time.sleep(delay_seconds)
            except Exception as exc:
                logger.warning("Sayfa açılamadı (%s): %s", query, exc)
                continue

            page_source = sb.get_page_source()
            if _contains_challenge(page_source):
                logger.warning(
                    "Doğrulama/CAPTCHA ekranı tespit edildi. Kazıma nazikçe durduruluyor; "
                    "şu ana kadar %d video kaydedildi.",
                    total_saved,
                )
                break

            # Daha fazla sonuç yüklemek için birkaç kez kaydır
            scroll_rounds = max(1, min(6, max_per_query // 12))
            for _ in range(scroll_rounds):
                sb.execute_script("window.scrollBy(0, 1800);")
                time.sleep(max(1.0, delay_seconds * 0.7))

            html = sb.get_page_source()
            yt_data = _extract_yt_initial_data(html)
            category = infer_category(query)
            collected: List[Dict[str, Any]] = []
            seen_ids = set()

            if yt_data:
                raw_nodes: List[Any] = []
                _walk_video_renderers(yt_data, raw_nodes)
                for kind, item in raw_nodes:
                    parsed = _parse_renderer_item(kind, item, category)
                    if parsed and parsed["video_id"] not in seen_ids:
                        seen_ids.add(parsed["video_id"])
                        collected.append(parsed)
                        if len(collected) >= max_per_query:
                            break
            else:
                # Yedek HTML ayrıştırıcı (BeautifulSoup)
                soup = BeautifulSoup(html, "html.parser")
                for anchor in soup.select("a#video-title"):
                    href = anchor.get("href", "")
                    title = anchor.get("title") or anchor.get_text(strip=True)
                    vid_match = re.search(r"(?:v=|/shorts/)([A-Za-z0-9_-]{11})", href)
                    if not vid_match or not title:
                        continue
                    vid = vid_match.group(1)
                    if f"yt_{vid}" in seen_ids:
                        continue
                    seen_ids.add(f"yt_{vid}")
                    collected.append(
                        {
                            "video_id": f"yt_{vid}",
                            "raw_id": vid,
                            "platform": "YouTube Shorts",
                            "category": category,
                            "title": title,
                            "hook_text": extract_hook_from_title(title),
                            "hashtags": extract_hashtags(title),
                            "publish_hour": 12,
                            "views": 1,
                            "likes": 0,
                            "comments": 0,
                            "source": "scraped",
                            "metrics_verified": 0,
                            "data_origin_note": "youtube_search_fallback_unverified",
                            "scraped_at": datetime.now(timezone.utc).isoformat(),
                        }
                    )
                    if len(collected) >= max_per_query:
                        break

            # Video detay sayfasından gerçek beğeni, yorum ve yayın saatini çek
            if fetch_details and collected:
                for rec in collected:
                    detail_url = f"https://www.youtube.com/watch?v={rec['raw_id']}"
                    try:
                        sb.open(detail_url)
                        time.sleep(delay_seconds)
                        d_html = sb.get_page_source()
                        if _contains_challenge(d_html):
                            logger.warning("Detay sayfasında doğrulama tespit edildi; durduruluyor.")
                            break
                        found_likes = False
                        like_match = re.search(r'"label":"([\d.,\s]+[KMBkmb]?)\s*(?:likes|beğeni)"', d_html)
                        if like_match:
                            rec["likes"] = parse_compact_number(like_match.group(1))
                            found_likes = True
                        comm_match = re.search(r'"commentCount":\{"simpleText":"([^"]+)"\}', d_html)
                        if comm_match:
                            rec["comments"] = parse_compact_number(comm_match.group(1))
                        real_hour = _parse_publish_hour_from_html(d_html)
                        if real_hour is not None:
                            rec["publish_hour"] = real_hour
                        if found_likes:
                            rec["metrics_verified"] = 1
                            rec["data_origin_note"] = "youtube_detail_verified"
                    except Exception as exc:
                        logger.debug("Detay alınamadı (%s): %s", rec["raw_id"], exc)

            saved = upsert_videos(collected)
            total_saved += saved
            logger.info("'%s' sorgusundan %d video kaydedildi (Toplam: %d).", query, saved, total_saved)

    return total_saved


def main() -> None:
    parser = argparse.ArgumentParser(description="HookPredictor YouTube Shorts Veri Kazıyıcı")
    parser.add_argument(
        "--queries",
        nargs="+",
        default=DEFAULT_SEARCH_QUERIES,
        help="Aranacak YouTube Shorts sorguları",
    )
    parser.add_argument("--max-per-query", type=int, default=30, help="Sorgu başına video limiti")
    parser.add_argument("--show-browser", action="store_true", help="Tarayıcı penceresini görünür aç")
    parser.add_argument("--fetch-details", action="store_true", help="Video detayından beğeni/yorum çek")
    parser.add_argument("--delay", type=float, default=2.0, help="İstekler arası bekleme süresi (sn)")
    args = parser.parse_args()

    total = scrape_youtube_shorts(
        queries=args.queries,
        max_per_query=args.max_per_query,
        headless=not args.show_browser,
        fetch_details=args.fetch_details,
        delay_seconds=args.delay,
    )
    logger.info("Kazıma tamamlandı. Toplam işlenen kayıt: %d", total)


if __name__ == "__main__":
    main()
