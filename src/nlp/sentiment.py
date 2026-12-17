"""Türkçe ve İngilizce kanca cümleleri için hızlı duygu analizi (Sentiment Analysis).

Sosyal medyada hem güçlü pozitif ('efsane', 'muhteşem', 'ücretsiz') hem de güçlü
uyarı/negatif ('sakın', 'hata', 'tuzak', 'şok') kancalar nötr metinlerden çok daha
yüksek etkileşim üretir. Bu nedenle hem polarity (-1..+1) hem intensity (0..1) hesaplanır.
"""

from __future__ import annotations

from typing import Dict

from src.nlp.text_cleaner import tokenize

POSITIVE_LEXICON: Dict[str, float] = {
    "efsane": 0.9,
    "muhteşem": 0.9,
    "harika": 0.85,
    "inanılmaz": 0.85,
    "süper": 0.8,
    "mükemmel": 0.9,
    "ücretsiz": 0.75,
    "bedava": 0.75,
    "kolay": 0.6,
    "hızlı": 0.6,
    "pratik": 0.6,
    "kazandım": 0.75,
    "kazanç": 0.7,
    "başarı": 0.8,
    "fırsat": 0.7,
    "değişecek": 0.65,
    "artırıyor": 0.65,
    "artır": 0.6,
    "güçlü": 0.65,
    "altın": 0.6,
    "en iyi": 0.8,
    "lezzetli": 0.7,
    "çıtır": 0.5,
    "amazing": 0.85,
    "awesome": 0.85,
    "free": 0.75,
    "best": 0.8,
    "easy": 0.6,
    "fast": 0.6,
    "secret": 0.5,
    "insane": 0.8,
    "love": 0.8,
    "great": 0.75,
}

NEGATIVE_WARNING_LEXICON: Dict[str, float] = {
    "sakın": -0.85,
    "hata": -0.8,
    "hatayı": -0.8,
    "hataya": -0.8,
    "tuzak": -0.85,
    "tuzağa": -0.85,
    "şok": -0.75,
    "tehlike": -0.85,
    "kriz": -0.75,
    "krizi": -0.75,
    "boşa": -0.7,
    "kaybetme": -0.75,
    "zarar": -0.8,
    "yanlış": -0.75,
    "kötü": -0.75,
    "berbat": -0.9,
    "asla": -0.7,
    "dur": -0.55,
    "yasak": -0.7,
    "erteleme": -0.5,
    "ağrısı": -0.6,
    "sendromu": -0.5,
    "stop": -0.6,
    "never": -0.75,
    "mistake": -0.8,
    "worst": -0.9,
    "shocking": -0.75,
    "trap": -0.85,
    "wrong": -0.75,
    "fail": -0.8,
    "scam": -0.9,
}

INTENSIFIERS = {"çok", "aşırı", "kesinlikle", "mutlaka", "tamamen", "gerçekten", "very", "really", "literally"}
NEGATORS = {"değil", "yok", "hiç", "olmadan", "not", "no", "never"}


def analyze_sentiment(text: str) -> Dict[str, object]:
    """Metin için polarity (-1..1), intensity (0..1) ve etiket döndürür."""
    tokens = tokenize(text)
    if not tokens:
        return {
            "polarity": 0.0,
            "intensity": 0.0,
            "label": "Nötr",
        }

    total_score = 0.0
    abs_energy = 0.0
    matched = 0

    for idx, tok in enumerate(tokens):
        weight = 0.0
        if tok in POSITIVE_LEXICON:
            weight = POSITIVE_LEXICON[tok]
        elif tok in NEGATIVE_WARNING_LEXICON:
            weight = NEGATIVE_WARNING_LEXICON[tok]

        if weight == 0.0:
            continue

        matched += 1
        prev_tok = tokens[idx - 1] if idx > 0 else ""
        if prev_tok in INTENSIFIERS:
            weight *= 1.25
        if prev_tok in NEGATORS:
            weight *= -0.6

        total_score += weight
        abs_energy += abs(weight)

    # Ünlem ve soru işareti duygusal yoğunluğu hafif artırır
    exclamations = text.count("!")
    if exclamations > 0:
        abs_energy += min(exclamations, 3) * 0.25

    if matched == 0 and exclamations == 0:
        polarity = 0.0
        intensity = 0.0
    else:
        polarity = max(-1.0, min(1.0, total_score / max(matched, 1)))
        intensity = max(0.0, min(1.0, abs_energy / 2.2))

    if polarity >= 0.2:
        label = "Pozitif / Coşkulu"
    elif polarity <= -0.2:
        label = "Güçlü Uyarı / Merak"
    else:
        label = "Nötr / Bilgilendirici"

    return {
        "polarity": round(polarity, 4),
        "intensity": round(intensity, 4),
        "label": label,
    }
