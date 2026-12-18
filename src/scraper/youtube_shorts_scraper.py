"""YouTube Shorts Herkese Açık Veri Toplama Boru Hattı (SeleniumBase + Hızlı HTTP Detay).

Görev 1 - Veri Mühendisi Modülü (Gelişmiş Sürüm):
- Üç çalışma modu destekler:
  1. `http`     : Chromedriver gerektirmeden herkese açık YouTube arama & detay HTML'inden
                  `ytInitialData` ve `ytInitialPlayerResponse` JSON'larını nazik hızla çeker.
  2. `selenium` : SeleniumBase (`SB(headless=True)`) ile tarayıcı kaydırma (scroll) yaparak
                  daha derin Shorts keşfi + detay çekimi yapar.
  3. `hybrid`   : SeleniumBase ile arama/kaydırma keşfi + hızlı HTTP detay metadatası.
- Detay sayfasından kesin `viewCount`, `likeCount`, `commentCount`, gerçek ISO `publishDate`
  yayın saati ve açıklama (description) içindeki hashtag'leri ayıklar.
- Kaldığı yerden devam etme (checkpoint/resume): SQLite'ta zaten `metrics_verified=1` olan
  videoları otomatik atlar.
- CAPTCHA, rate-limit (HTTP 429) veya doğrulama ekranı görürse kazımayı nazikçe durdurur ve
  o ana kadar toplanan tüm verileri saklar.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import logging
import re
import threading
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import requests
from bs4 import BeautifulSoup

from src.config import (
    CATEGORIES,
    DB_PATH,
    DEFAULT_SEARCH_QUERIES,
    EXTENDED_SEARCH_QUERIES,
    MASSIVE_QUERY_SPECS,
)
from src.database import get_connection, init_db, upsert_videos

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

CHALLENGE_MARKERS = (
    "our systems have detected unusual traffic",
    "unusual traffic from your computer network",
    "verify you are human",
    "google.com/sorry",
    "robot olmadığınızı doğrulayın",
    'class="g-recaptcha"',
)

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "tr-TR,tr;q=0.9,en-US;q=0.8,en;q=0.7",
}


def parse_compact_number(text: str) -> int:
    """'1,2 Mn görüntüleme', '45 B', '12.3K views' gibi ifadeleri tam sayıya çevirir."""
    if not text:
        return 0
    cleaned = text.lower().strip().replace("\xa0", " ")

    match = re.search(r"(\d+(?:[.,]\d+)?)\s*(mn|milyon|m|bin|b|k)?", cleaned)
    if not match:
        digits = re.sub(r"[^\d]", "", cleaned)
        return int(digits) if digits else 0

    num_str, suffix = match.group(1), match.group(2)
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
    """Başlık veya açıklamadan benzersiz hashtag'leri çıkarır."""
    tags = re.findall(r"#[\wçğıöşüÇĞİÖŞÜ]+", text or "")
    return " ".join(dict.fromkeys(tags))


def extract_hook_from_title(title: str) -> str:
    """Başlıktan hashtag'leri temizleyerek ilk kanca cümlesini üretir."""
    no_tags = re.sub(r"#[\wçğıöşüÇĞİÖŞÜ]+", "", title or "").strip()
    parts = re.split(r"[|\n]+", no_tags)
    hook = parts[0].strip() if parts else no_tags
    return hook or (title or "").strip()


def infer_category(query: str) -> str:
    """Arama sorgusundan en yakın kategoriyi belirler."""
    q = query.lower()
    mapping = {
        "yapay zeka": "Teknoloji & Yapay Zeka",
        "chatgpt": "Teknoloji & Yapay Zeka",
        "yazılım": "Teknoloji & Yapay Zeka",
        "teknoloji": "Teknoloji & Yapay Zeka",
        "finans": "Finans & Girişimcilik",
        "yatırım": "Finans & Girişimcilik",
        "girişim": "Finans & Girişimcilik",
        "e-ticaret": "Finans & Girişimcilik",
        "verimlilik": "Eğitim & Verimlilik",
        "ders": "Eğitim & Verimlilik",
        "ingilizce": "Eğitim & Verimlilik",
        "eğitim": "Eğitim & Verimlilik",
        "vlog": "Yaşam Tarzı & Vlog",
        "minimalist": "Yaşam Tarzı & Vlog",
        "seyahat": "Yaşam Tarzı & Vlog",
        "yemek": "Yemek & Tarif",
        "tarif": "Yemek & Tarif",
        "kahvaltı": "Yemek & Tarif",
        "airfryer": "Yemek & Tarif",
        "fitness": "Spor & Sağlık",
        "spor": "Spor & Sağlık",
        "beslenme": "Spor & Sağlık",
        "egzersiz": "Spor & Sağlık",
        "oyun": "Oyun & Espor",
        "valorant": "Oyun & Espor",
        "fps": "Oyun & Espor",
        "mizah": "Eğlence & Mizah",
        "komik": "Eğlence & Mizah",
    }
    for kw, cat in mapping.items():
        if kw in q:
            return cat
    return CATEGORIES[0]


def _contains_challenge(page_source: str) -> bool:
    """Gerçek bir doğrulama/CAPTCHA duvarı olup olmadığını kontrol eder.

    Normal YouTube sayfalarının JS konfigürasyonunda geçen 'recaptcha' dizgileri
    yanlış pozitif üretmesin diye, sayfada `ytInitialData` veya `ytInitialPlayerResponse`
    varsa sayfa geçerli kabul edilir.
    """
    if not page_source:
        return False
    if "ytInitialData" in page_source or "ytInitialPlayerResponse" in page_source:
        return False
    lower = page_source.lower()
    return any(marker in lower for marker in CHALLENGE_MARKERS)


def _extract_json_after_markers(html: str, markers: List[str]) -> Optional[Dict[str, Any]]:
    """HTML içinde belirtilen JS değişken atamasından hemen sonraki JSON nesnesini raw_decode ile ayrıştırır.

    Regex `.*?` yerine `json.JSONDecoder().raw_decode` kullanıldığı için büyük ve iç içe
    YouTube `ytInitialData` / `ytInitialPlayerResponse` nesnelerinde kesilme yaşanmaz.
    """
    if not html:
        return None
    decoder = json.JSONDecoder()
    for marker in markers:
        start = 0
        while True:
            pos = html.find(marker, start)
            if pos == -1:
                break
            brace_pos = html.find("{", pos + len(marker))
            if brace_pos == -1 or brace_pos - pos > len(marker) + 40:
                start = pos + len(marker)
                continue
            try:
                obj, _ = decoder.raw_decode(html, brace_pos)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass
            start = brace_pos + 1
    return None


def _extract_yt_initial_data(html: str) -> Optional[Dict[str, Any]]:
    return _extract_json_after_markers(
        html,
        [
            "var ytInitialData =",
            'window["ytInitialData"] =',
            "ytInitialData =",
        ],
    )


def _extract_player_response(html: str) -> Optional[Dict[str, Any]]:
    return _extract_json_after_markers(
        html,
        [
            "var ytInitialPlayerResponse =",
            'window["ytInitialPlayerResponse"] =',
            "ytInitialPlayerResponse =",
        ],
    )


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


def parse_detail_page_metadata(html_text: str) -> Dict[str, Any]:
    """YouTube video detay sayfasından kesin izlenme, beğeni, yorum, yayın saati ve açıklama çıkarır."""
    meta: Dict[str, Any] = {
        "views": None,
        "likes": None,
        "comments": None,
        "publish_hour": None,
        "description": "",
        "title": None,
        "channel_id": "",
        "channel_name": "",
        "subscriber_count": 0,
        "metrics_verified": 0,
    }
    if not html_text:
        return meta

    # 1. ytInitialPlayerResponse -> kesin viewCount, title, shortDescription, publishDate, channelId, author
    player = _extract_player_response(html_text)
    if player:
        vdetails = player.get("videoDetails", {})
        if vdetails.get("viewCount"):
            try:
                meta["views"] = max(int(vdetails["viewCount"]), 1)
            except (ValueError, TypeError):
                pass
        if vdetails.get("title"):
            meta["title"] = str(vdetails["title"]).strip()
        if vdetails.get("shortDescription"):
            meta["description"] = str(vdetails["shortDescription"])
        if vdetails.get("channelId"):
            meta["channel_id"] = str(vdetails["channelId"]).strip()
        if vdetails.get("author"):
            meta["channel_name"] = str(vdetails["author"]).strip()

        micro = player.get("microformat", {}).get("playerMicroformatRenderer", {})
        for d_key in ("publishDate", "uploadDate"):
            d_val = str(micro.get(d_key, ""))
            hm = re.search(r"T(\d{2}):\d{2}:\d{2}", d_val)
            if hm:
                meta["publish_hour"] = int(hm.group(1)) % 24
                break

    if meta["views"] is None:
        vm = re.search(r'"viewCount"\s*:\s*"(\d+)"', html_text)
        if vm:
            meta["views"] = max(int(vm.group(1)), 1)

    if meta["publish_hour"] is None:
        meta["publish_hour"] = _parse_publish_hour_from_html(html_text)

    # 2. Beğeni sayısı (güncel YouTube 2024-2026 JSON kalıpları: tırnaklı/tırnaksız + likeButtonViewModel + TR/EN)
    like_patterns = [
        r'"likeCount"\s*:\s*"?(\d+)"?',
        r'"likeStatusEntity".*?"likeCount"\s*:\s*"?(\d+)"?',
        r'"defaultText":\{"accessibility":\{"accessibilityData":\{"label":"([\d.,\s]+[KMBkmb]?)\s*(?:likes|beğeni)"',
        r'"accessibilityText"\s*:\s*"[^"]*?(\d[\d.,\s]*\s*(?:mn|milyon|bin|b|k|m)?)\s*(?:likes|beğeni|other people|diğer kişi)',
        r'"likeButtonViewModel".*?"defaultButtonViewModel".*?"title"\s*:\s*"([\d.,\s]+(?:mn|milyon|bin|b|k|m)?)"',
        r'"label"\s*:\s*"([\d.,\s]+(?:mn|milyon|bin|b|k|m)?)\s*(?:likes|beğeni)"',
    ]
    for pat in like_patterns:
        lm = re.search(pat, html_text, re.IGNORECASE | re.DOTALL)
        if lm:
            val = parse_compact_number(lm.group(1))
            if val >= 0:
                meta["likes"] = val
                break

    # 3. Yorum sayısı (güncel YouTube JSON kalıpları)
    comment_patterns = [
        r'"commentCount"\s*:\s*\{"simpleText"\s*:\s*"([^"]+)"\}',
        r'"commentCount"\s*:\s*"?(\d+)"?',
        r'"contextualInfo"\s*:\s*\{"runs"\s*:\s*\[\{"text"\s*:\s*"([^"]+)"\}\]\s*\}',
        r'"commentsHeaderRenderer".*?"countText"\s*:\s*\{"runs"\s*:\s*\[\{"text"\s*:\s*"([^"]+)"\}',
    ]
    for pat in comment_patterns:
        cm = re.search(pat, html_text, re.DOTALL)
        if cm:
            meta["comments"] = parse_compact_number(cm.group(1))
            break

    # 4. Kanal ID / adı yedek regex ve Abone Sayısı (subscriberCountText)
    if not meta["channel_id"]:
        cid_m = re.search(r'"channelId"\s*:\s*"(UC[\w-]+)"', html_text)
        if cid_m:
            meta["channel_id"] = cid_m.group(1)
    if not meta["channel_name"]:
        au_m = re.search(r'"ownerChannelName"\s*:\s*"([^"]+)"', html_text)
        if au_m:
            meta["channel_name"] = au_m.group(1).strip()

    sub_patterns = [
        r'"subscriberCountText"\s*:\s*\{[^{}]*"simpleText"\s*:\s*"([^"]+)"',
        r'"subscriberCountText"\s*:\s*\{\s*"accessibility"\s*:\s*\{\s*"accessibilityData"\s*:\s*\{\s*"label"\s*:\s*"([^"]+)"',
        r'"subscriberCountText"\s*:\s*\{\s*"runs"\s*:\s*\[\s*\{\s*"text"\s*:\s*"([^"]+)"',
    ]
    for pat in sub_patterns:
        sm = re.search(pat, html_text)
        if sm:
            sub_val = parse_compact_number(sm.group(1))
            if sub_val > 0:
                meta["subscriber_count"] = sub_val
                break

    # Gerçek izlenme VE beğeni elde edildiyse kayıt eğitim için doğrulanmıştır
    if meta["views"] is not None and meta["likes"] is not None:
        meta["metrics_verified"] = 1
        if meta["comments"] is None:
            meta["comments"] = 0

    return meta


def _walk_video_renderers(node: Any, results: List[Any]) -> None:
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


def _parse_renderer_item(kind: str, item: Dict[str, Any], category: str) -> Optional[Dict[str, Any]]:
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
        tap_vid = (
            item.get("onTap", {})
            .get("innertubeCommand", {})
            .get("reelWatchEndpoint", {})
            .get("videoId", "")
        )
        entity_id = item.get("entityId", "")
        video_id = tap_vid or entity_id.replace("shorts-shelf-item-", "")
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


def _extract_candidates_from_search_html(html: str, category: str, max_per_query: int) -> List[Dict[str, Any]]:
    yt_data = _extract_yt_initial_data(html)
    collected: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()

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

    return collected


def _get_verified_video_ids(db_path: Path = DB_PATH) -> Set[str]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT video_id FROM videos WHERE source = 'scraped' AND metrics_verified = 1"
        ).fetchall()
    return {str(r["video_id"]) for r in rows}


def _enrich_record_with_detail_html(rec: Dict[str, Any], d_html: str) -> None:
    meta = parse_detail_page_metadata(d_html)
    if meta["title"]:
        rec["title"] = meta["title"]
        rec["hook_text"] = extract_hook_from_title(meta["title"])
    if meta["views"] is not None:
        rec["views"] = meta["views"]
    if meta["likes"] is not None:
        rec["likes"] = meta["likes"]
    if meta["comments"] is not None:
        rec["comments"] = meta["comments"]
    if meta["publish_hour"] is not None:
        rec["publish_hour"] = meta["publish_hour"]

    # Başlık + açıklama hashtag'lerini birleştir
    combined_tags = extract_hashtags(f"{rec['title']} {meta.get('description', '')}")
    if combined_tags:
        rec["hashtags"] = combined_tags

    if meta.get("channel_id"):
        rec["channel_id"] = meta["channel_id"]
    if meta.get("channel_name"):
        rec["channel_name"] = meta["channel_name"]
    if meta.get("subscriber_count", 0) > 0:
        rec["subscriber_count"] = int(meta["subscriber_count"])
        rec["creator_enriched"] = 1

    if meta["metrics_verified"] == 1:
        rec["metrics_verified"] = 1
        rec["data_origin_note"] = "youtube_detail_verified"


def scrape_youtube_shorts(
    queries: Optional[Sequence[Union[str, Tuple[str, str]]]] = None,
    max_per_query: int = 30,
    mode: str = "http",
    headless: bool = True,
    fetch_details: bool = True,
    delay_seconds: float = 0.8,
    workers: int = 4,
    target_verified: Optional[int] = None,
    skip_existing: bool = True,
    db_path: Path = DB_PATH,
) -> Dict[str, int]:
    """Herkese açık YouTube Shorts sonuçlarını kazır ve SQLite'a yazar.

    Args:
        queries: Arama sorgusu (`str`) veya `(sorgu, kategori)` demetleri listesi.
        max_per_query: Sorgu başına maksimum aday video sayısı.
        mode: 'http' (hızlı, paralel iş parçacıklı), 'selenium' veya 'hybrid'.
        headless: SeleniumBase modunda arka planda çalıştırır.
        fetch_details: Detay sayfasından kesin beğeni, yorum, yayın saati ve açıklama hashtag'lerini çeker.
        delay_seconds: İş parçacığı başına nazik bekleme süresi (saniye).
        workers: HTTP detay çekiminde eşzamanlı iş parçacığı sayısı (varsayılan: 4, maks: 6).
        target_verified: Belirtilirse SQLite'taki doğrulanmış gerçek video sayısı bu hedefe ulaşınca durur.
        skip_existing: Zaten doğrulanmış olarak kayıtlı video_id'leri tekrar kazımadan atlar.
    """
    init_db(db_path)
    raw_queries = list(queries) if queries is not None else list(DEFAULT_SEARCH_QUERIES)
    query_specs: List[Tuple[str, str]] = [
        (q[0], q[1]) if isinstance(q, tuple) else (str(q), infer_category(str(q)))
        for q in raw_queries
    ]

    existing_verified = _get_verified_video_ids(db_path) if skip_existing else set()
    initial_verified_count = len(existing_verified)
    n_workers = max(1, min(int(workers), 6))

    if target_verified is not None and initial_verified_count >= target_verified:
        logger.info("Hedef zaten karşılandı: DB'de %d/%d doğrulanmış gerçek video var.", initial_verified_count, target_verified)
        return {
            "total_saved": 0,
            "total_verified": 0,
            "db_verified_total": initial_verified_count,
            "stopped_by_challenge": 0,
        }

    session = requests.Session()
    session.headers.update(DEFAULT_HEADERS)
    session.cookies.set("PREF", "hl=tr&gl=TR", domain=".youtube.com")

    total_saved = 0
    total_verified = 0
    stopped_by_challenge = False
    challenge_event = threading.Event()
    thread_local = threading.local()

    def _get_worker_session() -> requests.Session:
        sess = getattr(thread_local, "session", None)
        if sess is None:
            sess = requests.Session()
            sess.headers.update(DEFAULT_HEADERS)
            sess.cookies.set("PREF", "hl=tr&gl=TR", domain=".youtube.com")
            thread_local.session = sess
        return sess

    def _fetch_single_detail(rec: Dict[str, Any]) -> bool:
        if challenge_event.is_set() or rec["video_id"] in existing_verified:
            return False
        detail_url = f"https://www.youtube.com/watch?v={rec['raw_id']}"
        try:
            resp = _get_worker_session().get(detail_url, timeout=14)
            if resp.status_code == 429 or _contains_challenge(resp.text):
                logger.warning("Rate-limit / doğrulama tespit edildi (HTTP %d); kazıma nazikçe durduruluyor.", resp.status_code)
                challenge_event.set()
                return True
            if resp.status_code == 200:
                _enrich_record_with_detail_html(rec, resp.text)
            time.sleep(max(0.25, delay_seconds * 0.5))
        except requests.RequestException as exc:
            logger.debug("HTTP detay alınamadı (%s): %s", rec["raw_id"], exc)
        return False

    def _process_details_http(records: List[Dict[str, Any]]) -> bool:
        if not records:
            return False
        if n_workers == 1 or len(records) <= 2:
            for rec in records:
                if _fetch_single_detail(rec):
                    return True
            return challenge_event.is_set()

        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futures = [pool.submit(_fetch_single_detail, rec) for rec in records]
            for fut in as_completed(futures):
                try:
                    fut.result()
                except Exception as exc:
                    logger.debug("Worker hatası: %s", exc)
        return challenge_event.is_set()

    target_lbl = f" / {target_verified}" if target_verified else ""

    if mode == "http":
        for q_idx, (query, category) in enumerate(query_specs):
            if stopped_by_challenge:
                break
            if target_verified is not None and len(existing_verified) >= target_verified:
                logger.info("Hedef ulaşıldı (%d%s doğrulanmış gerçek video). Kazıma sonlandırılıyor.", len(existing_verified), target_lbl)
                break

            encoded_q = urllib.parse.quote_plus(query)
            url = f"https://www.youtube.com/results?search_query={encoded_q}&sp=EgIYAQ%3D%3D"
            logger.info("[HTTP %d/%d] '%s' (%s)", q_idx + 1, len(query_specs), query, category)
            try:
                resp = session.get(url, timeout=15)
                if "consent.youtube.com" in str(resp.url):
                    logger.warning("YouTube çerez onay sayfasına yönlendirdi; `--mode hybrid --show-browser` deneyin.")
                    stopped_by_challenge = True
                    break
                if resp.status_code == 429 or _contains_challenge(resp.text):
                    logger.warning("Rate-limit / doğrulama tespit edildi (HTTP %d); kazıma durduruluyor.", resp.status_code)
                    stopped_by_challenge = True
                    break
                html = resp.text
            except requests.RequestException as exc:
                logger.warning("Sorgu açılamadı (%s): %s", query, exc)
                continue

            collected = _extract_candidates_from_search_html(html, category, max_per_query)
            if not collected:
                try:
                    resp2 = session.get(f"https://www.youtube.com/results?search_query={encoded_q}", timeout=15)
                    if resp2.status_code == 200 and not _contains_challenge(resp2.text):
                        collected = _extract_candidates_from_search_html(resp2.text, category, max_per_query)
                except requests.RequestException:
                    pass

            fresh = [r for r in collected if r["video_id"] not in existing_verified]
            if target_verified is not None:
                needed = max(0, target_verified - len(existing_verified))
                fresh = fresh[: max(needed + 5, 5)]

            if fetch_details and fresh:
                stopped_by_challenge = _process_details_http(fresh)

            saved = upsert_videos(fresh, db_path=db_path)
            verified_now = sum(1 for r in fresh if r.get("metrics_verified") == 1)
            for r in fresh:
                if r.get("metrics_verified") == 1:
                    existing_verified.add(r["video_id"])
            total_saved += saved
            total_verified += verified_now
            logger.info(
                "  -> +%d doğrulandı (yeni kaydedilen: %d) | DB Toplam Gerçek Video: %d%s",
                verified_now,
                saved,
                len(existing_verified),
                target_lbl,
            )
            time.sleep(max(0.3, delay_seconds * 0.6))
    else:
        from seleniumbase import SB

        with SB(headless=headless) as sb:
            for q_idx, (query, category) in enumerate(query_specs):
                if stopped_by_challenge:
                    break
                if target_verified is not None and len(existing_verified) >= target_verified:
                    logger.info("Hedef ulaşıldı (%d%s doğrulanmış gerçek video).", len(existing_verified), target_lbl)
                    break
                encoded_q = urllib.parse.quote_plus(query)
                url = f"https://www.youtube.com/results?search_query={encoded_q}&sp=EgIYAQ%3D%3D"
                logger.info("[SeleniumBase:%s %d/%d] '%s' (%s)", mode, q_idx + 1, len(query_specs), query, category)
                try:
                    sb.open(url)
                    time.sleep(delay_seconds)
                except Exception as exc:
                    logger.warning("Sayfa açılamadı (%s): %s", query, exc)
                    continue

                if _contains_challenge(sb.get_page_source()):
                    logger.warning("Doğrulama/CAPTCHA ekranı tespit edildi; kazıma nazikçe durduruluyor.")
                    stopped_by_challenge = True
                    break

                scroll_rounds = max(1, min(8, max_per_query // 12))
                for _ in range(scroll_rounds):
                    sb.execute_script("window.scrollBy(0, 1800);")
                    time.sleep(max(0.8, delay_seconds * 0.7))

                collected = _extract_candidates_from_search_html(sb.get_page_source(), category, max_per_query)
                fresh = [r for r in collected if r["video_id"] not in existing_verified]

                if fetch_details and fresh:
                    if mode == "hybrid":
                        stopped_by_challenge = _process_details_http(fresh)
                    else:
                        for rec in fresh:
                            try:
                                sb.open(f"https://www.youtube.com/watch?v={rec['raw_id']}")
                                time.sleep(delay_seconds)
                                d_html = sb.get_page_source()
                                if _contains_challenge(d_html):
                                    logger.warning("Detay sayfasında doğrulama tespit edildi; durduruluyor.")
                                    stopped_by_challenge = True
                                    break
                                _enrich_record_with_detail_html(rec, d_html)
                            except Exception as exc:
                                logger.debug("Detay alınamadı (%s): %s", rec["raw_id"], exc)

                saved = upsert_videos(fresh, db_path=db_path)
                verified_now = sum(1 for r in fresh if r.get("metrics_verified") == 1)
                for r in fresh:
                    if r.get("metrics_verified") == 1:
                        existing_verified.add(r["video_id"])
                total_saved += saved
                total_verified += verified_now
                logger.info(
                    "  -> +%d doğrulandı | DB Toplam Gerçek Video: %d%s",
                    verified_now,
                    len(existing_verified),
                    target_lbl,
                )

    return {
        "total_saved": total_saved,
        "total_verified": total_verified,
        "db_verified_total": len(existing_verified),
        "stopped_by_challenge": int(stopped_by_challenge),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="HookPredictor YouTube Shorts Veri Kazıyıcı")
    parser.add_argument("--queries", nargs="+", default=None, help="Özel YouTube Shorts arama sorguları")
    parser.add_argument("--extended", action="store_true", help="56 sorguluk genişletilmiş havuzu kullan (~1.000 video)")
    parser.add_argument("--massive", action="store_true", help="144 sorguluk 8 kategorili büyük havuzu kullan (2.000-3.000+ video)")
    parser.add_argument(
        "--balance-categories",
        action="store_true",
        help="DB'de az temsil edilen kategorileri (varsayılan <350 video, örn. Yemek & Oyun) otomatik hedefler",
    )
    parser.add_argument(
        "--min-per-category",
        type=int,
        default=350,
        help="--balance-categories modunda kategori başına minimum hedef video sayısı (varsayılan: 350)",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=None,
        help="Yalnızca belirtilen kategorilerin sorgularını çalıştırır (örn. 'Yemek & Tarif' 'Oyun & Espor')",
    )
    parser.add_argument("--max-per-query", type=int, default=28, help="Sorgu başına maksimum aday video sayısı")
    parser.add_argument("--target", type=int, default=None, help="DB'deki doğrulanmış gerçek video hedef sayısı (örn. 2500 veya 3000)")
    parser.add_argument("--workers", type=int, default=4, help="HTTP detay çekimi eşzamanlı iş parçacığı sayısı (1-6, varsayılan: 4)")
    parser.add_argument(
        "--mode",
        choices=["http", "selenium", "hybrid"],
        default="http",
        help="Kazıma modu: http (hızlı), selenium (SeleniumBase), hybrid (SeleniumBase keşif + HTTP detay)",
    )
    parser.add_argument("--show-browser", action="store_true", help="SeleniumBase tarayıcısını görünür aç")
    parser.add_argument("--no-details", action="store_true", help="Detay sayfasını çekme (yalnızca arama keşfi)")
    parser.add_argument("--delay", type=float, default=0.7, help="İş parçacığı başına nazik bekleme süresi (sn)")
    args = parser.parse_args()

    if args.queries:
        selected_queries: Sequence[Union[str, Tuple[str, str]]] = args.queries
    elif args.categories:
        wanted = {c.strip() for c in args.categories}
        selected_queries = [spec for spec in MASSIVE_QUERY_SPECS if spec[1] in wanted]
        logger.info("Seçili kategoriler için %d sorgu yüklendi: %s", len(selected_queries), sorted(wanted))
    elif args.balance_categories:
        init_db(DB_PATH)
        with get_connection(DB_PATH) as conn:
            rows = conn.execute(
                "SELECT category, COUNT(*) AS cnt FROM videos WHERE source = 'scraped' AND metrics_verified = 1 GROUP BY category"
            ).fetchall()
        counts = {str(r["category"]): int(r["cnt"]) for r in rows}
        under_cats = [c for c in CATEGORIES if counts.get(c, 0) < int(args.min_per_category)]
        selected_queries = [spec for spec in MASSIVE_QUERY_SPECS if spec[1] in set(under_cats)]
        logger.info(
            "Kategori dengeleme (<%d video): %s -> %d sorgu taranacak.",
            args.min_per_category,
            {c: counts.get(c, 0) for c in under_cats},
            len(selected_queries),
        )
    elif args.massive:
        selected_queries = MASSIVE_QUERY_SPECS
    elif args.extended:
        selected_queries = EXTENDED_SEARCH_QUERIES
    else:
        selected_queries = DEFAULT_SEARCH_QUERIES

    result = scrape_youtube_shorts(
        queries=selected_queries,
        max_per_query=args.max_per_query,
        mode=args.mode,
        headless=not args.show_browser,
        fetch_details=not args.no_details,
        delay_seconds=args.delay,
        workers=args.workers,
        target_verified=args.target,
    )
    logger.info("Kazıma tamamlandı: %s", result)


if __name__ == "__main__":
    main()
