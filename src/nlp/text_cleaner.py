"""Metin temizliği, hashtag ayrıştırma ve temel dil istatistikleri."""

from __future__ import annotations

import re
import unicodedata
from typing import List

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
HASHTAG_RE = re.compile(r"#[\wçğıöşüÇĞİÖŞÜ]+")
MENTION_RE = re.compile(r"@[\w.]+")
EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F700-\U0001F77F"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\u2600-\u26FF"
    "\u2700-\u27BF"
    "]+",
    flags=re.UNICODE,
)

TURKISH_STOPWORDS = {
    "ve", "ile", "bir", "bu", "şu", "o", "da", "de", "için", "gibi", "daha",
    "çok", "en", "ama", "fakat", "ancak", "veya", "ya", "hem", "ki", "ise",
    "olarak", "kadar", "sonra", "önce", "üzerine", "hakkında", "ben", "biz",
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
}


def turkish_lower(text: str) -> str:
    """Türkçe büyük I/İ karakterlerini doğru biçimde küçük harfe çevirir."""
    if not text:
        return ""
    return text.replace("İ", "i").replace("I", "ı").lower()


def extract_hashtags_list(hashtags_text: str, extra_text: str = "") -> List[str]:
    """Hashtag metninden benzersiz hashtag listesini çıkarır.

    Hem '#yapayzeka #shorts' hem de 'yapayzeka, shorts' formatlarını destekler.
    """
    tags: List[str] = []
    combined = f"{hashtags_text or ''} {extra_text or ''}".strip()

    # Önce '#' ile başlayanları al
    explicit = HASHTAG_RE.findall(combined)
    for t in explicit:
        norm = turkish_lower(t)
        if norm not in tags:
            tags.append(norm)

    # Eğer kullanıcı hashtags kutusuna '#' koymadan virgül/boşlukla yazdıysa onları da yakala
    if hashtags_text and "#" not in hashtags_text:
        for raw in re.split(r"[,;\s]+", hashtags_text.strip()):
            token = re.sub(r"[^\wçğıöşüÇĞİÖŞÜ]", "", raw)
            if token:
                norm = f"#{turkish_lower(token)}"
                if norm not in tags:
                    tags.append(norm)

    return tags


def count_emojis(text: str) -> int:
    """Metindeki emoji karakter gruplarının sayısını döndürür."""
    if not text:
        return 0
    return sum(len(match) for match in EMOJI_RE.findall(text))


def compute_uppercase_ratio(text: str) -> float:
    """Alfabetik karakterler içindeki büyük harf oranını (0-1) hesaplar."""
    if not text:
        return 0.0
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    uppers = sum(1 for c in letters if c.isupper())
    return round(uppers / len(letters), 4)


def clean_text(text: str, remove_stopwords: bool = False) -> str:
    """URL, mention, hashtag ve fazla noktalama işaretlerini temizler."""
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFC", text)
    cleaned = URL_RE.sub(" ", cleaned)
    cleaned = MENTION_RE.sub(" ", cleaned)
    cleaned = HASHTAG_RE.sub(" ", cleaned)
    cleaned = EMOJI_RE.sub(" ", cleaned)
    cleaned = turkish_lower(cleaned)
    cleaned = re.sub(r"[^\wçğıöşü\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    if remove_stopwords:
        tokens = [tok for tok in cleaned.split() if tok not in TURKISH_STOPWORDS and len(tok) > 1]
        return " ".join(tokens)
    return cleaned


def tokenize(text: str) -> List[str]:
    """Temizlenmiş kelime listesini döndürür."""
    cleaned = clean_text(text, remove_stopwords=False)
    return [tok for tok in cleaned.split() if tok]
