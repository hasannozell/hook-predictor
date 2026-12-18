"""SHAP Yerel Açıklama ve Model Tabanlı Somut Öneri Motoru (What-If Analizi).

Her kullanıcı tahmini için:
1. `shap.TreeExplainer` ile hangi özelliğin skoru kaç puan artırdığını/azalttığını hesaplar.
2. Gerçek eğitilmiş ML modeli üzerinde alternatif senaryolar (soru ekleme, hashtag azaltma,
   tetikleyici kelime ekleme, saat değiştirme vb.) simüle ederek somut yüzdelik öneriler üretir.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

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
    feat_cols = list(feature_row.columns)
    for feat, val, s_val in zip(feat_cols, feature_row.iloc[0].to_numpy(dtype=float), shap_vals):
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
    feature_names: Optional[List[str]] = None,
    creator_features: Optional[Dict[str, float]] = None,
) -> float:
    feats, _ = extract_features_single(
        title=title,
        hook_text=hook_text,
        hashtags=hashtags,
        publish_hour=publish_hour,
        platform=platform,
        category=category,
    )
    if creator_features:
        feats.update(creator_features)
    cols = feature_names if feature_names is not None else ALL_FEATURE_NAMES
    df_row = pd.DataFrame([{c: feats.get(c, 0.0) for c in cols}], columns=cols)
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
    feature_names: Optional[List[str]] = None,
    creator_features: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Eğitilmiş ML modeli üzerinde What-If simülasyonları çalıştırıp somut öneriler üretir."""
    recommendations: List[Dict[str, Any]] = []
    safe_base = max(base_score, 10.0)

    def _sim(t: str, h: str, tags: str, hr: int) -> float:
        return _predict_variant_score(
            model, t, h, tags, hr, platform, category,
            feature_names=feature_names,
            creator_features=creator_features,
        )

    def _pct_change(new_score: float) -> float:
        return round(((new_score - base_score) / safe_base) * 100.0, 1)

    # 1. İlk cümlede soru kancası yoksa simüle et
    if features["has_question_hook"] == 0.0:
        sample_q_hook = f"Biliyor muydun? {hook_text.rstrip('.!')} nasıl daha iyi yapılır?"
        alt_score = _sim(title, sample_q_hook, hashtags, publish_hour)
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
        alt_score = _sim(title, hook_text, trimmed_tags, publish_hour)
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
        alt_score = _sim(title, hook_text, suggested_tags, publish_hour)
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
        alt_score = _sim(title, alt_hook, hashtags, publish_hour)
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
        alt_score = _sim(title, alt_hook, hashtags, publish_hour)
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
        hr_score = _sim(title, hook_text, hashtags, hr)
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
        alt_score = _sim(title, shortened, hashtags, publish_hour)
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
        alt_score = _sim(title, expanded, hashtags, publish_hour)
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
        alt_score = _sim(title, alt_hook, hashtags, publish_hour)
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

    # 8. Tek Tıkla Otomatik Optimize Edilmiş Taslak (Açgözlü / Model Doğrulamalı)
    opt_title = title
    opt_hook = hook_text
    opt_tags = hashtags
    opt_hour = int(publish_hour) % 24
    opt_score = _sim(opt_title, opt_hook, opt_tags, opt_hour)
    applied_changes: List[str] = []

    # 8a. Hashtag optimizasyonu
    tag_candidates: List[tuple[str, str]] = []
    if tag_count > 5 and parsed_tags:
        tag_candidates.append((" ".join(parsed_tags[:4]), f"Hashtag sayısı {tag_count} → 4'e indirildi"))
        tag_candidates.append((" ".join(parsed_tags[:2]), f"Hashtag sayısı {tag_count} → 2'ye indirildi"))
        tag_candidates.append(("", f"Aşırı hashtag ({tag_count} adet) temizlendi"))
    elif tag_count < 3:
        cand_tags = " ".join(((hashtags.strip() + " #shorts #keşfet #ipucu").strip()).split()[:3])
        tag_candidates.append((cand_tags, "Odaklı hashtag eklendi (3 adet)"))

    best_tag_val, best_tag_lbl, best_tag_sc = opt_tags, "", opt_score
    for cand_t, lbl in tag_candidates:
        sc = _sim(opt_title, opt_hook, cand_t, opt_hour)
        if sc > best_tag_sc + 0.15:
            best_tag_sc = sc
            best_tag_val = cand_t
            best_tag_lbl = lbl
    if best_tag_lbl:
        opt_tags = best_tag_val
        opt_score = best_tag_sc
        applied_changes.append(best_tag_lbl)

    # 8b. En iyi paylaşım saati
    best_hr_sc = opt_score
    best_hr_val = opt_hour
    for hr in range(24):
        sc = _sim(opt_title, opt_hook, opt_tags, hr)
        if sc > best_hr_sc + 0.15:
            best_hr_sc = sc
            best_hr_val = hr
    if best_hr_val != opt_hour:
        applied_changes.append(f"Paylaşım saati {opt_hour:02d}:00 → {best_hr_val:02d}:00 olarak güncellendi")
        opt_hour = best_hr_val
        opt_score = best_hr_sc

    # 8c. İlk cümle (Hook) güçlendirme adayları
    hook_base = opt_hook.strip()
    short_base = hook_base[:68].rsplit(" ", 1)[0].rstrip(",;:") if len(hook_base) > 78 else hook_base.rstrip(".!")
    hook_candidates: List[tuple[str, str]] = []
    if features["hook_char_len"] > 95:
        hook_candidates.append((f"{short_base}!", "Uzun kanca 3 saniyede okunacak şekilde kısaltıldı"))
    if features["trigger_word_count"] == 0.0:
        hook_candidates.append((f"SAKIN BU HATAYI YAPMA! {short_base}?", "Merak/uyarı tetikleyicisi ve soru kancası eklendi"))
    if features["has_question_hook"] == 0.0:
        hook_candidates.append((f"Biliyor muydun? {short_base} nasıl daha iyi yapılır?", "İlk cümleye doğrudan soru kancası eklendi"))
    if features["has_number_hook"] == 0.0:
        hook_candidates.append((f"3 GİZLİ TAKTİK: {short_base} 🔥", "Somut sayı, vurgu ve emoji eklendi"))
    if features["emoji_count"] == 0.0:
        hook_candidates.append((f"{short_base} 🔥", "Dikkat çekici görsel vurgu (emoji) eklendi"))

    best_hk_val, best_hk_lbl, best_hk_sc = opt_hook, "", opt_score
    for cand_h, lbl in hook_candidates:
        sc = _sim(opt_title, cand_h, opt_tags, opt_hour)
        if sc > best_hk_sc + 0.15:
            best_hk_sc = sc
            best_hk_val = cand_h
            best_hk_lbl = lbl
    if best_hk_lbl:
        opt_hook = best_hk_val
        opt_score = best_hk_sc
        applied_changes.append(best_hk_lbl)

    # 8d. Başlık uzunluğu / netliği güçlendirmesi
    title_candidates: List[tuple[str, str]] = []
    if len(opt_title.strip()) < 34:
        title_candidates.append((f"{opt_title.strip()} — 3 Önemli Detay 🔥", "Başlık daha açıklayıcı ve dikkat çekici hâle getirildi"))
        title_candidates.append((f"{opt_title.strip().upper()} | Bilmen Gerekenler", "Başlığa net vurgu eklendi"))
    best_tt_val, best_tt_lbl, best_tt_sc = opt_title, "", opt_score
    for cand_tt, lbl in title_candidates:
        sc = _sim(cand_tt, opt_hook, opt_tags, opt_hour)
        if sc > best_tt_sc + 0.15:
            best_tt_sc = sc
            best_tt_val = cand_tt
            best_tt_lbl = lbl
    if best_tt_lbl:
        opt_title = best_tt_val
        opt_score = best_tt_sc
        applied_changes.append(best_tt_lbl)

    base_sim = _sim(title, hook_text, hashtags, int(publish_hour) % 24)
    delta_sim = round(max(0.0, opt_score - base_sim), 2)
    optimized_draft = {
        "title": opt_title,
        "hook_text": opt_hook,
        "hashtags": opt_tags,
        "publish_hour": opt_hour,
        "before_score": round(base_score, 2),
        "after_score": round(min(99.0, base_score + delta_sim), 2),
        "score_gain": delta_sim,
        "applied_changes": applied_changes,
        "improved": bool(applied_changes and delta_sim >= 0.3),
    }

    return {
        "recommendations": recommendations,
        "hourly_curve": hourly_curve,
        "best_hour": best_hour_entry,
        "optimized_draft": optimized_draft,
    }
