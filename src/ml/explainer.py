"""SHAP Yerel Açıklama ve Model Tabanlı Somut Öneri Motoru (What-If Analizi).

Her kullanıcı tahmini için:
1. `shap.TreeExplainer` ile hangi özelliğin skoru kaç puan artırdığını/azalttığını hesaplar.
2. Gerçek eğitilmiş ML modeli üzerinde alternatif senaryolar (soru ekleme, hashtag azaltma,
   tetikleyici kelime ekleme, saat değiştirme vb.) simüle ederek somut yüzdelik öneriler üretir.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
import shap

from src.nlp.feature_extractor import (
    ALL_FEATURE_NAMES,
    FEATURE_LABELS_TR,
    extract_features_single,
)


def explain_local_shap(
    explainer: shap.TreeExplainer,
    feature_row: pd.DataFrame,
    top_k: int = 8,
) -> Dict[str, Any]:
    """Tek bir tahmin için yerel SHAP değerlerini ve en etkili pozitif/negatif faktörleri döndürür."""
    raw_shap = explainer.shap_values(feature_row)
    if isinstance(raw_shap, list):
        raw_shap = raw_shap[0]
    shap_vals = np.asarray(raw_shap, dtype=float).reshape(-1)

    base_value = explainer.expected_value
    if isinstance(base_value, (list, np.ndarray)):
        base_value = float(np.asarray(base_value).reshape(-1)[0])
    else:
        base_value = float(base_value)

    contributions: List[Dict[str, Any]] = []
    for feat, val, s_val in zip(ALL_FEATURE_NAMES, feature_row.iloc[0].to_numpy(dtype=float), shap_vals):
        # Kategori one-hot 0 olanları kalabalık etmemek için atla
        if feat.startswith("cat_") and val == 0.0 and abs(s_val) < 0.25:
            continue
        contributions.append(
            {
                "feature": feat,
                "label_tr": FEATURE_LABELS_TR.get(feat, feat),
                "value": round(float(val), 3),
                "shap_value": round(float(s_val), 2),
                "direction": "positive" if s_val >= 0 else "negative",
            }
        )

    contributions.sort(key=lambda item: abs(item["shap_value"]), reverse=True)
    top_positive = [c for c in contributions if c["shap_value"] > 0.3][:5]
    top_negative = [c for c in contributions if c["shap_value"] < -0.3][:5]

    return {
        "base_value": round(base_value, 2),
        "top_contributions": contributions[:top_k],
        "positive_drivers": top_positive,
        "negative_drivers": top_negative,
    }


def _predict_variant_score(
    model: Any,
    title: str,
    hook_text: str,
    hashtags: str,
    publish_hour: int,
    platform: str,
    category: str,
) -> float:
    feats, _ = extract_features_single(
        title=title,
        hook_text=hook_text,
        hashtags=hashtags,
        publish_hour=publish_hour,
        platform=platform,
        category=category,
    )
    df_row = pd.DataFrame([feats], columns=ALL_FEATURE_NAMES)
    pred = float(model.predict(df_row)[0])
    return max(1.0, min(99.0, pred))


def generate_what_if_recommendations(
    model: Any,
    base_score: float,
    title: str,
    hook_text: str,
    hashtags: str,
    publish_hour: int,
    platform: str,
    category: str,
    features: Dict[str, float],
    nlp_details: Dict[str, Any],
) -> Dict[str, Any]:
    """Eğitilmiş ML modeli üzerinde What-If simülasyonları çalıştırıp somut öneriler üretir."""
    recommendations: List[Dict[str, Any]] = []
    safe_base = max(base_score, 10.0)

    def _pct_change(new_score: float) -> float:
        return round(((new_score - base_score) / safe_base) * 100.0, 1)

    # 1. İlk cümlede soru kancası yoksa simüle et
    if features["has_question_hook"] == 0.0:
        sample_q_hook = f"Biliyor muydun? {hook_text.rstrip('.!')} nasıl daha iyi yapılır?"
        alt_score = _predict_variant_score(model, title, sample_q_hook, hashtags, publish_hour, platform, category)
        gain_pts = round(alt_score - base_score, 1)
        gain_pct = _pct_change(alt_score)
        if gain_pts > 1.0:
            recommendations.append(
                {
                    "category": "Kanca Yapısı",
                    "priority": "Yüksek",
                    "title": f"İlk cümleye soru eklersen etkileşim tahmini %{abs(gain_pct):.1f} artabilir",
                    "detail": (
                        "İlk 2 saniyede izleyiciye doğrudan soru sormak ('Neden...?', 'Biliyor muydun?') "
                        "merak boşluğu açarak videoda kalma süresini yükseltir."
                    ),
                    "impact_points": gain_pts,
                    "impact_pct": gain_pct,
                    "example_fix": sample_q_hook,
                }
            )

    # 2. Hashtag sayısı analizi (>5 zarar, <3 eksik keşif)
    tag_count = int(features["hashtag_count"])
    parsed_tags = nlp_details.get("hashtags_parsed", [])
    if tag_count > 5:
        trimmed_tags = " ".join(parsed_tags[:4])
        alt_score = _predict_variant_score(model, title, hook_text, trimmed_tags, publish_hour, platform, category)
        gain_pts = round(alt_score - base_score, 1)
        gain_pct = _pct_change(alt_score)
        if gain_pts > 0.5:
            recommendations.append(
                {
                    "category": "Hashtag Stratejisi",
                    "priority": "Yüksek",
                    "title": f"5'ten fazla hashtag ({tag_count} adet) performansı %{abs(gain_pct):.1f} düşürüyor",
                    "detail": (
                        "Algoritma aşırı hashtag kullanımını spam sinyali olarak değerlendirebilir. "
                        "İçeriğe en alakalı 3–5 niş hashtag seçmek erişimi artırır."
                    ),
                    "impact_points": gain_pts,
                    "impact_pct": gain_pct,
                    "example_fix": trimmed_tags,
                }
            )
    elif tag_count < 3:
        suggested_tags = (hashtags.strip() + " #shorts #keşfet #ipucu #trend").strip()
        # 4 etikete sınırla
        suggested_list = suggested_tags.split()[:4]
        suggested_tags = " ".join(suggested_list)
        alt_score = _predict_variant_score(model, title, hook_text, suggested_tags, publish_hour, platform, category)
        gain_pts = round(alt_score - base_score, 1)
        gain_pct = _pct_change(alt_score)
        if gain_pts > 0.5:
            recommendations.append(
                {
                    "category": "Hashtag Stratejisi",
                    "priority": "Orta",
                    "title": f"3–5 hedefli hashtag eklersen skor %{abs(gain_pct):.1f} yükselebilir",
                    "detail": (
                        f"Şu anda yalnızca {tag_count} hashtag kullanıyorsun. "
                        "3–5 niş etiket algoritmanın doğru kitleyi bulmasını hızlandırır."
                    ),
                    "impact_points": gain_pts,
                    "impact_pct": gain_pct,
                    "example_fix": suggested_tags,
                }
            )

    # 3. Merak / Tetikleyici kelime eksikse simüle et
    if features["trigger_word_count"] == 0.0:
        alt_hook = f"Sakın bu hatayı yapma! {hook_text}"
        alt_score = _predict_variant_score(model, title, alt_hook, hashtags, publish_hour, platform, category)
        gain_pts = round(alt_score - base_score, 1)
        gain_pct = _pct_change(alt_score)
        if gain_pts > 1.0:
            recommendations.append(
                {
                    "category": "Tetikleyici Kelimeler",
                    "priority": "Yüksek",
                    "title": f"Merak/uyarı kelimesi eklersen etkileşim %{abs(gain_pct):.1f} artabilir",
                    "detail": (
                        "Kancada güçlü tetikleyici kelime tespit edilmedi. "
                        "'Sakın', 'Gizli', 'Kimse bilmiyor', 'Hata' veya 'Ücretsiz' gibi kelimeler kaydırmayı durdurur."
                    ),
                    "impact_points": gain_pts,
                    "impact_pct": gain_pct,
                    "example_fix": alt_hook,
                }
            )

    # 4. Sayı / Liste kancası yoksa simüle et
    if features["has_number_hook"] == 0.0:
        alt_hook = f"3 gizli taktik: {hook_text}"
        alt_score = _predict_variant_score(model, title, alt_hook, hashtags, publish_hour, platform, category)
        gain_pts = round(alt_score - base_score, 1)
        gain_pct = _pct_change(alt_score)
        if gain_pts > 1.0:
            recommendations.append(
                {
                    "category": "Somutluk & Liste",
                    "priority": "Orta",
                    "title": f"Kancaya somut sayı/liste eklersen %{abs(gain_pct):.1f} artış bekleniyor",
                    "detail": (
                        "Sayı içeren kancalar ('3 kural', '%80 daha hızlı', '5 dakikada') "
                        "izleyiciye net bir beklenti sunarak izlenme tamamlama oranını yükseltir."
                    ),
                    "impact_points": gain_pts,
                    "impact_pct": gain_pct,
                    "example_fix": alt_hook,
                }
            )

    # 5. 24 saat taraması ile en iyi paylaşım saatini bul
    hourly_curve: List[Dict[str, Any]] = []
    for hr in range(24):
        hr_score = _predict_variant_score(model, title, hook_text, hashtags, hr, platform, category)
        hourly_curve.append({"hour": hr, "hour_label": f"{hr:02d}:00", "predicted_score": round(hr_score, 2)})

    best_hour_entry = max(hourly_curve, key=lambda h: h["predicted_score"])
    if best_hour_entry["hour"] != int(publish_hour) % 24:
        hr_gain_pts = round(best_hour_entry["predicted_score"] - base_score, 1)
        hr_gain_pct = _pct_change(best_hour_entry["predicted_score"])
        if hr_gain_pts >= 2.0:
            recommendations.append(
                {
                    "category": "Paylaşım Zamanlaması",
                    "priority": "Yüksek" if hr_gain_pts >= 5.0 else "Orta",
                    "title": f"Paylaşımı {best_hour_entry['hour_label']} saatine alırsan skor %{abs(hr_gain_pct):.1f} artabilir",
                    "detail": (
                        f"Seçili saat ({int(publish_hour):02d}:00) yerine izleyici yoğunluğunun zirve yaptığı "
                        f"{best_hour_entry['hour_label']} diliminde paylaşım yapmak ilk 1 saatlik ivmeyi güçlendirir."
                    ),
                    "impact_points": hr_gain_pts,
                    "impact_pct": hr_gain_pct,
                    "example_fix": f"Önerilen paylaşım saati: {best_hour_entry['hour_label']}",
                }
            )

    # 6. Kanca uzunluğu kontrolü
    hook_len = int(features["hook_char_len"])
    if hook_len > 110:
        shortened = hook_text[:72].rsplit(" ", 1)[0].rstrip(",;:") + "!"
        alt_score = _predict_variant_score(model, title, shortened, hashtags, publish_hour, platform, category)
        gain_pts = round(alt_score - base_score, 1)
        gain_pct = _pct_change(alt_score)
        if gain_pts > 0.5:
            recommendations.append(
                {
                    "category": "Kanca Uzunluğu",
                    "priority": "Orta",
                    "title": f"İlk cümleyi 35–95 karakter aralığına kısaltırsan %{abs(gain_pct):.1f} kazanç sağlanır",
                    "detail": (
                        f"Mevcut ilk cümlen {hook_len} karakter. İlk 3 saniyede tek nefeste okunabilen "
                        "kısa ve vurucu kancalar daha yüksek tutunma sağlar."
                    ),
                    "impact_points": gain_pts,
                    "impact_pct": gain_pct,
                    "example_fix": shortened,
                }
            )
    elif hook_len < 24:
        expanded = f"{hook_text} - bunu mutlaka görmelisin!"
        alt_score = _predict_variant_score(model, title, expanded, hashtags, publish_hour, platform, category)
        gain_pts = round(alt_score - base_score, 1)
        gain_pct = _pct_change(alt_score)
        if gain_pts > 0.5:
            recommendations.append(
                {
                    "category": "Kanca Uzunluğu",
                    "priority": "Düşük",
                    "title": f"Çok kısa kancayı biraz daha bağlamla güçlendir (+%{abs(gain_pct):.1f})",
                    "detail": (
                        f"İlk cümlen yalnızca {hook_len} karakter. Merak uyandıracak net bir vaat "
                        "ekleyerek 40–85 karakter aralığına çıkabilirsin."
                    ),
                    "impact_points": gain_pts,
                    "impact_pct": gain_pct,
                    "example_fix": expanded,
                }
            )

    # 7. Emoji / vurgu kontrolü
    if features["emoji_count"] == 0.0:
        alt_hook = f"{hook_text} 🔥"
        alt_score = _predict_variant_score(model, title, alt_hook, hashtags, publish_hour, platform, category)
        gain_pts = round(alt_score - base_score, 1)
        gain_pct = _pct_change(alt_score)
        if gain_pts > 0.8:
            recommendations.append(
                {
                    "category": "Görsel Vurgu",
                    "priority": "Düşük",
                    "title": f"1–2 dikkat çekici emoji eklemek skoru %{abs(gain_pct):.1f} destekleyebilir",
                    "detail": "Başlık veya ilk cümlede abartısız 1–2 emoji görsel odaklanma sağlar.",
                    "impact_points": gain_pts,
                    "impact_pct": gain_pct,
                    "example_fix": alt_hook,
                }
            )

    recommendations.sort(key=lambda r: r["impact_points"], reverse=True)

    if not recommendations:
        recommendations.append(
            {
                "category": "Genel Değerlendirme",
                "priority": "Bilgi",
                "title": "Kanca yapın ve paylaşım ayarların oldukça güçlü görünüyor!",
                "detail": (
                    "Soru/tetikleyici dengesi, hashtag sayısı ve paylaşım saati optimal bantta. "
                    "A/B Test sekmesinde küçük kelime varyasyonlarını kıyaslayabilirsin."
                ),
                "impact_points": 0.0,
                "impact_pct": 0.0,
                "example_fix": hook_text,
            }
        )

    return {
        "recommendations": recommendations,
        "hourly_curve": hourly_curve,
        "best_hour": best_hour_entry,
    }
