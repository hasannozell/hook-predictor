"""Gerçekçi sosyal medya kısa video veri seti oluşturucu (Bootstrap / Demo).

Canlı kazıma (scraping) boru hattı çalışırken veya ilk eğitim/demo aşamasında
3.000–5.000 videoluk Türkçe + İngilizce kısa video veri setini SQLite'a yazar.
Kayıtlar `source='seed'` olarak işaretlenir; gerçek kazınan veriler `source='scraped'`
etiketiyle aynı tabloda birleşir.
"""

from __future__ import annotations

import argparse
import math
import random
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List

import numpy as np

from src.config import CATEGORIES, PLATFORMS
from src.database import init_db, upsert_videos

# Kategori bazlı konu kelimeleri ve hashtag havuzları
CATEGORY_TOPICS: Dict[str, Dict[str, List[str]]] = {
    "Teknoloji & Yapay Zeka": {
        "topics": [
            "ChatGPT prompt taktiği",
            "ücretsiz yapay zeka aracı",
            "kod yazma hızını artırma",
            "telefon gizli özelliği",
            "otomasyon kurma yöntemi",
            "yeni AI video aracı",
            "bilgisayar hızlandırma ayarı",
            "uygulama geliştirme adımı",
        ],
        "hashtags": [
            "#yapayzeka", "#teknoloji", "#ai", "#yazılım", "#chatgpt",
            "#shorts", "#tech", "#kodlama", "#otomasyon", "#ipucu",
        ],
    },
    "Finans & Girişimcilik": {
        "topics": [
            "pasif gelir modeli",
            "e-ticaret başlangıç hatası",
            "tasarruf stratejisi",
            "yatırım psikolojisi",
            "freelance müşteri bulma",
            "SaaS fikri doğrulama",
            "bütçe yönetimi kuralı",
            "marka büyütme stratejisi",
        ],
        "hashtags": [
            "#finans", "#girişimcilik", "#yatırım", "#para", "#eticaret",
            "#işfikri", "#shorts", "#kariyer", "#pazarlama", "#saas",
        ],
    },
    "Eğitim & Verimlilik": {
        "topics": [
            "hızlı öğrenme tekniği",
            "odaklanma yöntemi",
            "İngilizce ezberleme metodu",
            "sabah rutini alışkanlığı",
            "sınav çalışma planı",
            "not tutma sistemi",
            "zaman yönetimi kuralı",
            "erteleme alışkanlığını yenme",
        ],
        "hashtags": [
            "#verimlilik", "#eğitim", "#ders", "#kişiselgelişim", "#odaklanma",
            "#ingilizce", "#shorts", "#motivasyon", "#öğrenme", "#taktik",
        ],
    },
    "Yaşam Tarzı & Vlog": {
        "topics": [
            "minimalist yaşam dönüşümü",
            "günlük rutin değişikliği",
            "seyahat bavul hilesi",
            "ev düzenleme fikri",
            "İstanbul gizli kahveci",
            "uyku kalitesini artırma",
            "alışveriş tasarruf tüyosu",
            "hafta sonu kaçamağı",
        ],
        "hashtags": [
            "#vlog", "#günlük", "#yaşam", "#keşfet", "#rutin",
            "#seyahat", "#shorts", "#lifestyle", "#öneri", "#türkiye",
        ],
    },
    "Eğlence & Mizah": {
        "topics": [
            "yazılımcı toplantı anı",
            "Pazartesi sabahı sendromu",
            "arkadaş grubu diyaloğu",
            "beklenti vs gerçek anı",
            "ofis hayatı gerçeği",
            "müşteri revize krizi",
            "anne tepkisi klasiği",
            "üniversite final haftası",
        ],
        "hashtags": [
            "#mizah", "#komik", "#eğlence", "#komedi", "#keşfet",
            "#reels", "#shorts", "#trend", "#gülümse", "#viral",
        ],
    },
    "Spor & Sağlık": {
        "topics": [
            "evde karın kası hareketi",
            "yağ yakımı beslenme kuralı",
            "sırt ağrısı esneme rutini",
            "protein açığını kapatma",
            "koşu dayanıklılık taktiği",
            "duruş bozukluğu düzeltme",
            "sabah esneme egzersizi",
            "kas gelişimi uyku etkisi",
        ],
        "hashtags": [
            "#spor", "#fitness", "#sağlık", "#antrenman", "#egzersiz",
            "#beslenme", "#shorts", "#gym", "#form", "#motivasyon",
        ],
    },
    "Yemek & Tarif": {
        "topics": [
            "5 dakikada fit kahvaltı",
            "ev yapımı çıtır tavuk",
            "şekersiz pratik tatlı",
            "airfryer efsane tarifi",
            "tek tavada makarna sosu",
            "kafe usulü soğuk kahve",
            "öğrenci bütçeli akşam yemeği",
            "hamur yoğurmadan pizza",
        ],
        "hashtags": [
            "#yemek", "#tarif", "#mutfak", "#pratiktarif", "#lezzet",
            "#kahvaltı", "#shorts", "#gurme", "#tatlı", "#food",
        ],
    },
    "Oyun & Espor": {
        "topics": [
            "FPS aim geliştirme ayarı",
            "gizli harita stratejisi",
            "yeni sezon meta karakteri",
            "lag düşürme ağ ayarı",
            "efsane clutch taktiği",
            "ücretsiz oyun önerisi",
            "ekipman gecikme testi",
            "rank atlama altın kuralı",
        ],
        "hashtags": [
            "#oyun", "#gaming", "#espor", "#fps", "#valorant",
            "#oyuncu", "#shorts", "#gamer", "#gameplay", "#klip",
        ],
    },
}

# Kanca şablonları (yapısal çeşitlilik sağlamak için farklı kalıplar)
QUESTION_HOOKS = [
    "{topic} konusunda hala bu hatayı mı yapıyorsun?",
    "Biliyor muydun? {topic} aslında düşündüğünden çok daha kolay!",
    "Neden herkes {topic} için aynı tuzağa düşüyor?",
    "{topic} ile 30 günde sonuç almak mümkün mü?",
    "Sadece {n} dakikada {topic} nasıl yapılır?",
    "Kimse sana {topic} sırrını söylemedi mi?",
]

CURIOSITY_NUMERIC_HOOKS = [
    "Sakın bunu yapma! {topic} için {n} gizli kural",
    "Kimse bilmiyor ama {topic} performansını %{pct} artırıyor!",
    "{topic} konusunda mutlaka bilmen gereken {n} efsane tüyo",
    "Bunu öğrendikten sonra {topic} bakış açın tamamen değişecek!",
    "Dur! {topic} denemeden önce bu {n} hatayı gör",
    "Sonuna kadar izle: {topic} için ücretsiz ve gizli yöntem",
]

STRONG_EMOTION_HOOKS = [
    "İnanılmaz! {topic} sayesinde saatler kazandım",
    "Şok edici gerçek: {topic} düşündüğün gibi çalışmıyor!",
    "Muhteşem sonuç! {topic} denedim ve farka inanamadım",
    "Büyük hata! {topic} yaparken vaktini boşa harcıyorsun",
]

PLAIN_HOOKS = [
    "{topic} hakkında kısa bilgilendirme videosu.",
    "Bugün {topic} konusunu inceledik.",
    "{topic} denemesi ve genel bakış.",
    "Yeni videoda {topic} detaylarını anlattım.",
    "{topic} üzerine düşüncelerim ve günlük notlar.",
    "Merhaba arkadaşlar bugün sizlerle beraber çok uzun uzun {topic} konusunun her detayına tek tek bakacağız ve not alacağız.",
]

TITLE_SUFFIXES = [
    "",
    " | Bölüm {n}",
    " ({year} Güncel)",
    " - Kesin İzle",
    " | Kısa Rehber",
    " 🚀",
    " 🔥",
]


def _hour_effect(hour: int) -> float:
    """Paylaşım saatinin etkileşime gerçekçi etkisi (18-22 prime-time, 02-06 düşük)."""
    if 18 <= hour <= 22:
        return 8.5
    if 12 <= hour <= 14:
        return 4.5
    if 15 <= hour <= 17 or hour == 23:
        return 2.0
    if 8 <= hour <= 11:
        return 0.5
    if 2 <= hour <= 6:
        return -7.5
    return -3.0


def generate_dataset(n_samples: int = 4000, seed: int = 42) -> List[Dict[str, Any]]:
    """Gerçekçi sosyal medya istatistiksel kalıplarıyla video veri seti üretir."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    records: List[Dict[str, Any]] = []
    base_time = datetime.now(timezone.utc)

    for idx in range(n_samples):
        platform = rng.choices(PLATFORMS, weights=[0.58, 0.42])[0]
        category = rng.choice(CATEGORIES)
        cat_info = CATEGORY_TOPICS[category]
        topic = rng.choice(cat_info["topics"])
        n_val = rng.choice([3, 4, 5, 7])
        pct_val = rng.choice([40, 65, 80, 90, 200])

        # Kanca türü seçimi
        archetype = rng.choices(
            ["question", "curiosity_num", "emotion", "plain", "hybrid"],
            weights=[0.24, 0.26, 0.16, 0.22, 0.12],
        )[0]

        if archetype == "question":
            hook = rng.choice(QUESTION_HOOKS).format(topic=topic, n=n_val, pct=pct_val)
        elif archetype == "curiosity_num":
            hook = rng.choice(CURIOSITY_NUMERIC_HOOKS).format(topic=topic, n=n_val, pct=pct_val)
        elif archetype == "emotion":
            hook = rng.choice(STRONG_EMOTION_HOOKS).format(topic=topic, n=n_val, pct=pct_val)
        elif archetype == "hybrid":
            hook = (
                f"Sakın geçme! {topic} için {n_val} gizli taktiği biliyor muydun?"
                if rng.random() < 0.5
                else f"Neden %{pct_val} kişi {topic} yaparken bu {n_val} hataya düşüyor?"
            )
        else:
            hook = rng.choice(PLAIN_HOOKS).format(topic=topic, n=n_val, pct=pct_val)

        # Ara sıra emoji ekle
        if rng.random() < 0.35 and archetype != "plain":
            hook = f"{hook} {rng.choice(['🔥', '🤯', '⚡', '👀', '💡', '🚀'])}"

        # Başlık oluşturma
        suffix = rng.choice(TITLE_SUFFIXES).format(n=rng.randint(1, 5), year=2026)
        if rng.random() < 0.45:
            title = f"{topic.capitalize()}{suffix}"
        else:
            title = f"{hook.split('?')[0][:58]}{suffix}"

        # Hashtag sayısı: 0 ile 10 arası dağılım (3-5 optimal, >5 spama düşüyor)
        tag_count = rng.choices(
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            weights=[0.06, 0.08, 0.12, 0.18, 0.18, 0.12, 0.08, 0.06, 0.05, 0.04, 0.03],
        )[0]
        tag_pool = list(cat_info["hashtags"])
        rng.shuffle(tag_pool)
        hashtags = " ".join(tag_pool[:tag_count])

        # Paylaşım saati
        publish_hour = rng.randint(0, 23)

        # ---- Gerçekçi etkileşim ve viralite skoru simülasyonu ----
        score = 44.0

        # 1. Soru kancası etkisi
        has_question = ("?" in hook) or any(
            w in hook.lower() for w in ("neden", "nasıl", "biliyor muydun", "mü?", "mı?", "mi?")
        )
        if has_question:
            score += 9.5

        # 2. Merak / tetikleyici kelimeler
        triggers = ("sakın", "gizli", "kimse bilmiyor", "şok", "hata", "sır", "ücretsiz", "sonuna kadar", "dur!", "efsane")
        trigger_hits = sum(1 for t in triggers if t in hook.lower())
        score += min(trigger_hits, 3) * 5.2

        # 3. Sayısal / liste kancası
        has_number = any(ch.isdigit() for ch in hook)
        if has_number:
            score += 5.0

        # 4. Duygu / ünlem / emoji yoğunluğu
        if "!" in hook:
            score += 2.5
        if any(em in hook for em in ("🔥", "🤯", "⚡", "👀", "💡", "🚀")):
            score += 2.8

        # 5. Kanca uzunluğu (tatlı nokta: 35-95 karakter)
        hook_len = len(hook)
        if 35 <= hook_len <= 95:
            score += 5.0
        elif hook_len > 120:
            score -= 8.0
        elif hook_len < 24:
            score -= 4.5

        # 6. Hashtag sayısı etkisi (3-5 optimal, >5 düşüş, 0 hafif düşüş)
        if 3 <= tag_count <= 5:
            score += 6.0
        elif tag_count == 0:
            score -= 4.5
        elif tag_count in (1, 2):
            score += 1.5
        elif tag_count > 5:
            score -= (tag_count - 5) * 3.8

        # 7. Paylaşım saati
        score += _hour_effect(publish_hour)

        # 8. Platform ve kategori hafif farklılıkları
        if platform == "TikTok":
            score += 1.8
        cat_bias = {
            "Teknoloji & Yapay Zeka": 2.4,
            "Eğlence & Mizah": 3.0,
            "Yemek & Tarif": 2.2,
            "Finans & Girişimcilik": 1.6,
            "Eğitim & Verimlilik": 1.0,
            "Spor & Sağlık": 0.8,
            "Oyun & Espor": 1.2,
            "Yaşam Tarzı & Vlog": 0.4,
        }
        score += cat_bias.get(category, 0.0)

        # 9. Gerçek hayat gürültüsü (algoritmik varyans)
        noise = float(np_rng.normal(0.0, 6.2))
        virality_score = round(max(5.0, min(98.0, score + noise)), 2)

        # Skorla tutarlı izlenme, beğeni ve yorum sayıları türet
        log_views = 2.6 + (virality_score / 100.0) * 3.5 + float(np_rng.normal(0.0, 0.35))
        views = int(max(250, min(8_500_000, round(10 ** log_views))))
        engagement_rate = round(
            max(0.6, min(18.5, 1.2 + (virality_score / 100.0) * 11.5 + float(np_rng.normal(0.0, 1.1)))),
            3,
        )
        # likes + 3*comments ≈ views * engagement_rate / 100
        total_eng_units = views * (engagement_rate / 100.0)
        comment_share = rng.uniform(0.04, 0.11)
        comments = max(0, int((total_eng_units * comment_share) / 3.0))
        likes = max(1, int(total_eng_units - comments * 3.0))

        scraped_dt = base_time - timedelta(hours=rng.randint(1, 720))

        records.append(
            {
                "video_id": f"seed_{idx + 1:05d}",
                "platform": platform,
                "category": category,
                "title": title,
                "hook_text": hook,
                "hashtags": hashtags,
                "publish_hour": publish_hour,
                "views": views,
                "likes": likes,
                "comments": comments,
                "engagement_rate": engagement_rate,
                "virality_score": virality_score,
                "source": "seed",
                "scraped_at": scraped_dt.isoformat(),
            }
        )

    return records


def seed_database(n_samples: int = 4000, seed: int = 42) -> int:
    """Veri setini üretip SQLite veri tabanına yazar."""
    init_db()
    records = generate_dataset(n_samples=n_samples, seed=seed)
    return upsert_videos(records)


def main() -> None:
    parser = argparse.ArgumentParser(description="HookPredictor Bootstrap Veri Seti Oluşturucu")
    parser.add_argument("--count", type=int, default=4000, help="Üretilecek video sayısı (varsayılan: 4000)")
    parser.add_argument("--seed", type=int, default=42, help="Rastgelelik tohumu")
    args = parser.parse_args()

    inserted = seed_database(n_samples=args.count, seed=args.seed)
    print(f"SQLite veri tabanına {inserted} video kaydı başarıyla yazıldı.")


if __name__ == "__main__":
    main()
