"""Kanca (Hook) NLP Özellik Çıkarıcı.

Görev 2 - NLP & Ön İşleme Modülü:
Başlık, ilk cümle (hook), hashtag'ler, paylaşım saati, platform ve kategori
girdilerinden makine öğrenmesi ve SHAP analizi için yorumlanabilir öznitelik
vektörü üretir.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Tuple

import pandas as pd

from src.config import CATEGORIES
from src.nlp.sentiment import analyze_sentiment
from src.nlp.text_cleaner import (
    clean_text,
    compute_uppercase_ratio,
    count_emojis,
    extract_hashtags_list,
    tokenize,
    turkish_lower,
)

QUESTION_WORDS = (
    "neden", "nasıl", "niçin", "kim", "hangi", "ne kadar", "biliyor muydun",
    "fark ettin mi", "mümkün mü", "mı", "mi", "mu", "mü",
    "why", "how", "what if", "did you know", "do you",
)

TRIGGER_KEYWORDS = (
    "sakın", "gizli", "kimse bilmiyor", "şok", "hata", "sır", "sırrı",
    "ücretsiz", "bedava", "efsane", "sonuna kadar", "dur", "tuzak",
    "mutlaka", "inanılmaz", "değişecek", "gerçek", "kural", "taktik",
    "tüyo", "hile", "hilesi", "secret", "mistake", "never", "stop",
    "free", "hack", "shocking", "nobody tells",
)

URGENCY_KEYWORDS = (
    "sakın", "dur", "hemen", "şimdi", "sonuna kadar", "geçme", "kaçırma",
    "mutlaka", "kesin", "stop", "wait", "watch till", "don't scroll",
)

SECOND_PERSON_MARKERS = (
    "sen", "sana", "senin", "seni", "yapıyorsun", "biliyor muydun",
    "bilmen", "denemeden", "bakış açın", "vaktini", "düşündüğünden",
    "düşündüğün", "you", "your", "yourself",
)

# Tüm ML özelliklerinin sabit sırası (SHAP & eğitim tutarlılığı için)
BASE_FEATURE_NAMES: List[str] = [
    "has_question_hook",
    "question_word_count",
    "trigger_word_count",
    "urgency_word_count",
    "has_number_hook",
    "number_count",
    "has_percentage",
    "hook_char_len",
    "hook_word_count",
    "hook_length_optimal",
    "title_char_len",
    "title_word_count",
    "exclamation_count",
    "emoji_count",
    "uppercase_ratio",
    "hashtag_count",
    "hashtag_optimal_band",
    "excess_hashtags",
    "sentiment_polarity",
    "sentiment_intensity",
    "second_person_hook",
    "publish_hour",
    "hour_sin",
    "hour_cos",
    "is_prime_time",
    "is_lunch_peak",
    "is_dead_hours",
    "is_tiktok",
]

CATEGORY_FEATURE_NAMES: List[str] = [f"cat_{idx}" for idx in range(len(CATEGORIES))]
ALL_FEATURE_NAMES: List[str] = BASE_FEATURE_NAMES + CATEGORY_FEATURE_NAMES
CREATOR_FEATURE_NAMES: List[str] = [
    "has_creator_profile",
    "log_subscribers",
    "log_channel_avg_views",
    "channel_views_per_sub",
    "channel_avg_engagement",
]
FULL_FEATURE_NAMES: List[str] = ALL_FEATURE_NAMES + CREATOR_FEATURE_NAMES
TFIDF_SVD_COMPONENTS: int = 12
SVD_FEATURE_NAMES: List[str] = [f"tfidf_svd_{idx}" for idx in range(TFIDF_SVD_COMPONENTS)]

# SHAP grafikleri ve kullanıcı arayüzü için anlaşılır Türkçe etiketler
FEATURE_LABELS_TR: Dict[str, str] = {
    "has_question_hook": "İlk Cümlede Soru Kancası",
    "question_word_count": "Soru İfadesi Sayısı",
    "trigger_word_count": "Merak / Tetikleyici Kelime Sayısı",
    "urgency_word_count": "Aciliyet / Durdurma İfadesi",
    "has_number_hook": "Sayı / Liste Kancası Varlığı",
    "number_count": "Metindeki Sayı Adedi",
    "has_percentage": "Yüzde (%) İstatistik Kullanımı",
    "hook_char_len": "Kanca Karakter Uzunluğu",
    "hook_word_count": "Kanca Kelime Sayısı",
    "hook_length_optimal": "İdeal Kanca Uzunluğu (35-95 krk)",
    "title_char_len": "Başlık Karakter Uzunluğu",
    "title_word_count": "Başlık Kelime Sayısı",
    "exclamation_count": "Ünlem (!) Kullanımı",
    "emoji_count": "Emoji Sayısı",
    "uppercase_ratio": "Büyük Harf Oranı",
    "hashtag_count": "Hashtag Sayısı",
    "hashtag_optimal_band": "İdeal Hashtag Bandı (3-5)",
    "excess_hashtags": "5 Üzeri Fazla Hashtag",
    "sentiment_polarity": "Duygu Yönü (Pozitif/Negatif)",
    "sentiment_intensity": "Duygusal Yoğunluk",
    "second_person_hook": "İzleyiciye Doğrudan Hitap (Sen)",
    "publish_hour": "Paylaşım Saati",
    "hour_sin": "Saat Döngüsü (Sin)",
    "hour_cos": "Saat Döngüsü (Cos)",
    "is_prime_time": "Akşam Prime-Time (18:00-22:00)",
    "is_lunch_peak": "Öğle Zirve Saati (12:00-14:00)",
    "is_dead_hours": "Düşük Trafik Saati (02:00-06:00)",
    "is_tiktok": "Platform: TikTok",
    "has_creator_profile": "Hesap Geçmişi Mevcut",
    "log_subscribers": "Takipçi / Abone Ölçeği (log10)",
    "log_channel_avg_views": "Kanal Önceki Ort. İzlenme (log10)",
    "channel_views_per_sub": "Kanal İzlenme / Abone Oranı",
    "channel_avg_engagement": "Kanal Önceki Ort. Etkileşim (%)",
}
for _i, _cat in enumerate(CATEGORIES):
    FEATURE_LABELS_TR[f"cat_{_i}"] = f"Kategori: {_cat}"
for _j in range(TFIDF_SVD_COMPONENTS):
    FEATURE_LABELS_TR[f"tfidf_svd_{_j}"] = f"Metin TF-IDF/LSA Bileşeni #{_j + 1}"


def _find_matched_phrases(
    text_lower: str,
    phrases: Tuple[str, ...],
    allow_turkish_suffix: bool = False,
) -> List[str]:
    """Metinde geçen tetikleyici/soru ifadelerini bulur.

    Türkçe sondan eklemeli bir dil olduğundan `allow_turkish_suffix=True` iken
    4+ harfli kökler için ek almış halleri de ('hata' -> 'hatayı', 'hataya') yakalar.
    """
    found: List[str] = []
    for phrase in phrases:
        if " " in phrase:
            if phrase in text_lower:
                found.append(phrase)
        elif allow_turkish_suffix and len(phrase) >= 4:
            if re.search(rf"(?<!\w){re.escape(phrase)}", text_lower):
                found.append(phrase)
        else:
            if re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text_lower):
                found.append(phrase)
    return found


def extract_features_single(
    title: str,
    hook_text: str,
    hashtags: str = "",
    publish_hour: int = 19,
    platform: str = "YouTube Shorts",
    category: str = CATEGORIES[0],
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """Tek bir içerik taslağından ML özellik sözlüğü + açıklayıcı NLP detayları üretir."""
    title = (title or "").strip()
    hook = (hook_text or title).strip()
    hook_lower = turkish_lower(hook)
    combined_text = f"{title} {hook}".strip()

    tags = extract_hashtags_list(hashtags, extra_text=title)
    tag_count = len(tags)

    question_hits = _find_matched_phrases(hook_lower, QUESTION_WORDS)
    has_question = int(("?" in hook) or len(question_hits) > 0)

    trigger_hits = _find_matched_phrases(hook_lower, TRIGGER_KEYWORDS, allow_turkish_suffix=True)
    urgency_hits = _find_matched_phrases(hook_lower, URGENCY_KEYWORDS, allow_turkish_suffix=True)
    second_person_hits = _find_matched_phrases(hook_lower, SECOND_PERSON_MARKERS)

    numbers = re.findall(r"\d+", hook)
    has_number = int(len(numbers) > 0)
    has_percentage = int("%" in hook or "yüzde" in hook_lower)

    hook_tokens = tokenize(hook)
    title_tokens = tokenize(title)
    hook_char_len = len(hook)
    title_char_len = len(title)

    sentiment = analyze_sentiment(hook)
    hour = int(publish_hour) % 24
    hour_rad = 2.0 * math.pi * hour / 24.0

    features: Dict[str, float] = {
        "has_question_hook": float(has_question),
        "question_word_count": float(len(question_hits)),
        "trigger_word_count": float(len(trigger_hits)),
        "urgency_word_count": float(len(urgency_hits)),
        "has_number_hook": float(has_number),
        "number_count": float(len(numbers)),
        "has_percentage": float(has_percentage),
        "hook_char_len": float(hook_char_len),
        "hook_word_count": float(len(hook_tokens)),
        "hook_length_optimal": float(1 if 35 <= hook_char_len <= 95 else 0),
        "title_char_len": float(title_char_len),
        "title_word_count": float(len(title_tokens)),
        "exclamation_count": float(hook.count("!")),
        "emoji_count": float(count_emojis(combined_text)),
        "uppercase_ratio": float(compute_uppercase_ratio(hook)),
        "hashtag_count": float(tag_count),
        "hashtag_optimal_band": float(1 if 3 <= tag_count <= 5 else 0),
        "excess_hashtags": float(max(0, tag_count - 5)),
        "sentiment_polarity": float(sentiment["polarity"]),
        "sentiment_intensity": float(sentiment["intensity"]),
        "second_person_hook": float(1 if len(second_person_hits) > 0 else 0),
        "publish_hour": float(hour),
        "hour_sin": round(math.sin(hour_rad), 6),
        "hour_cos": round(math.cos(hour_rad), 6),
        "is_prime_time": float(1 if 18 <= hour <= 22 else 0),
        "is_lunch_peak": float(1 if 12 <= hour <= 14 else 0),
        "is_dead_hours": float(1 if 2 <= hour <= 6 else 0),
        "is_tiktok": float(1 if turkish_lower(platform) == "tiktok" else 0),
    }

    for idx, cat_name in enumerate(CATEGORIES):
        features[f"cat_{idx}"] = float(1 if category == cat_name else 0)

    details: Dict[str, Any] = {
        "clean_hook": clean_text(hook, remove_stopwords=True),
        "hashtags_parsed": tags,
        "hashtag_count": tag_count,
        "matched_triggers": trigger_hits,
        "matched_questions": question_hits,
        "matched_urgency": urgency_hits,
        "sentiment": sentiment,
        "has_question": bool(has_question),
        "has_number": bool(has_number),
        "emoji_count": int(features["emoji_count"]),
    }
    return features, details


def extract_creator_features_single(
    subscriber_count: float | int | None = 0,
    channel_avg_views: float | int | None = 0.0,
    channel_avg_engagement: float | None = 0.0,
) -> Dict[str, float]:
    """Hesap / kanal geçmişinden sızıntısız ölçeklenmiş öznitelikler üretir."""
    subs = max(float(subscriber_count or 0.0), 0.0)
    avg_views = max(float(channel_avg_views or 0.0), 0.0)
    avg_eng = max(0.0, min(30.0, float(channel_avg_engagement or 0.0)))
    has_profile = 1.0 if (subs > 0.0 or avg_views > 0.0 or avg_eng > 0.0) else 0.0
    views_per_sub = min(avg_views / max(subs, 10.0), 50.0) if (subs > 0.0 and avg_views > 0.0) else 0.0
    return {
        "has_creator_profile": has_profile,
        "log_subscribers": round(math.log10(subs + 1.0), 5) if subs > 0.0 else 0.0,
        "log_channel_avg_views": round(math.log10(avg_views + 1.0), 5) if avg_views > 0.0 else 0.0,
        "channel_views_per_sub": round(views_per_sub, 4),
        "channel_avg_engagement": round(avg_eng, 4),
    }


def build_feature_matrix(df: pd.DataFrame, include_creator: bool = False) -> pd.DataFrame:
    """Video DataFrame'ini ML eğitimine hazır öznitelik matrisine dönüştürür."""
    rows: List[Dict[str, float]] = []
    for rec in df.to_dict(orient="records"):
        feats, _ = extract_features_single(
            title=rec.get("title", ""),
            hook_text=rec.get("hook_text", ""),
            hashtags=rec.get("hashtags", ""),
            publish_hour=int(rec.get("publish_hour", 19)),
            platform=rec.get("platform", "YouTube Shorts"),
            category=rec.get("category", CATEGORIES[0]),
        )
        if include_creator:
            feats.update(
                extract_creator_features_single(
                    subscriber_count=rec.get("subscriber_count", 0),
                    channel_avg_views=rec.get("channel_avg_views", 0.0),
                    channel_avg_engagement=rec.get("channel_avg_engagement", 0.0),
                )
            )
        rows.append(feats)
    cols = FULL_FEATURE_NAMES if include_creator else ALL_FEATURE_NAMES
    return pd.DataFrame(rows, columns=cols)


def build_corpus_text_single(title: str, hook_text: str) -> str:
    """TF-IDF / N-gram vektörleştirme için temizlenmiş birleşik başlık+kanca metni döndürür."""
    combined = f"{title or ''} {hook_text or ''}".strip()
    return clean_text(combined, remove_stopwords=False)


def extract_corpus_texts(df: pd.DataFrame) -> List[str]:
    """DataFrame için TF-IDF / N-gram analizine hazır metin listesi üretir."""
    return [
        build_corpus_text_single(rec.get("title", ""), rec.get("hook_text", ""))
        for rec in df.to_dict(orient="records")
    ]
