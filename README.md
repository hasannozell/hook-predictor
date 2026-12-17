# ⚡ HookPredictor — Sosyal Medya Kanca & Viralite Tahmin Motoru

İçerik üreticileri ve dijital ajanslar için geliştirilmiş **B2B SaaS Viralite Tahmin ve Kanca Optimizasyon Platformu**.
Kullanıcı videoyu paylaşmadan önce başlığını, ilk cümlesini (**hook**), hashtag'lerini ve paylaşım saatini girer; sistem **NLP + Makine Öğrenmesi + SHAP** boru hattıyla:

- **0–100 Viralite Skoru** ve **Tahmini Etkileşim Oranı (%)** hesaplar,
- **SHAP (SHapley Additive exPlanations)** ile hangi özelliğin skoru kaç puan artırdığını/azalttığını şeffaf biçimde gösterir,
- Eğitilmiş ML modeli üzerinde **What-If simülasyonları** çalıştırarak *"İlk cümleye soru eklersen etkileşim %15 artabilir"*, *"5'ten fazla hashtag performansı düşürüyor"* veya *"Paylaşımı 20:00'ye al"* gibi **somut ve ölçülebilir öneriler** sunar.

---

## 👥 4 Kişilik Ekip Görev Dağılımı & Klasör Mimarisi

| Rol | Sorumlu Modül | Görev Özeti |
|---|---|---|
| **1. Veri Mühendisi (Scraping & DB)** | `src/scraper/`, `src/database.py` | Resmi API kullanmadan SeleniumBase ile herkese açık YouTube Shorts verilerini toplar, SQLite (`data/hookpredictor.db`) veri tabanına yazar. |
| **2. NLP & Ön İşleme Mühendisi** | `src/nlp/` | Metin temizliği, hashtag/emoji ayrıştırma, Türkçe+İngilizce duygu analizi ve 36 yorumlanabilir kanca özelliği çıkarır. |
| **3. ML Mühendisi** | `src/ml/` | Random Forest, XGBoost, HistGradientBoosting (ve kuruluysa LightGBM) modellerini 5-katlı CV ile kıyaslar, `shap.TreeExplainer` ve What-If öneri motorunu üretir. |
| **4. Dashboard & Arayüz Mühendisi** | `src/api/`, `src/dashboard/` | FastAPI REST API + Freemium SaaS kotalı (günde 3 ücretsiz analiz / sınırsız Pro) Streamlit canlı demo panelini sunar. |

```text
viralite_tahmin/
├── run_pipeline.py                  # Tek komutla veri -> NLP -> ML -> SHAP eğitim boru hattı
├── requirements.txt
├── data/hookpredictor.db            # SQLite veri tabanı (videos, analysis_history, user_quotas)
├── models/
│   ├── best_model.joblib            # En iyi eğitilmiş ML modeli
│   ├── model_report.json            # Model karşılaştırma & global SHAP raporu
│   └── shap_summary.png             # Global SHAP görselleştirmesi
├── src/
│   ├── config.py                    # Merkezi ayarlar ve Freemium limitleri
│   ├── database.py                  # SQLite şeması, CRUD ve Freemium kota yönetimi
│   ├── scraper/
│   │   ├── youtube_shorts_scraper.py  # SeleniumBase YouTube Shorts kazıyıcı
│   │   └── dataset_builder.py       # 4.000 videoluk gerçekçi bootstrap veri seti üretici
│   ├── nlp/
│   │   ├── text_cleaner.py          # Metin temizliği, Türkçe küçük harf, hashtag/emoji analizi
│   │   ├── sentiment.py             # Duygu yönü (polarity) ve yoğunluğu (intensity)
│   │   └── feature_extractor.py     # Kanca (hook), tetikleyici kelime, saat & kategori özellikleri
│   ├── ml/
│   │   ├── trainer.py               # Çoklu model eğitimi, CV kıyaslaması ve global SHAP
│   │   ├── explainer.py             # Yerel SHAP açıklaması ve What-If somut öneri motoru
│   │   └── predictor.py             # Canlı tahmin, 24 saat simülasyonu ve A/B test motoru
│   ├── api/main.py                  # FastAPI REST API (/api/v1/predict, /compare, /stats, /quota)
│   └── dashboard/app.py             # Streamlit interaktif B2B SaaS paneli
└── tests/test_pipeline.py           # Pytest uçtan uca doğrulama testleri
```

---

## 🚀 Hızlı Kurulum ve Çalıştırma

### 1. Veri Boru Hattını ve ML Eğitimini Çalıştırın
```bash
python run_pipeline.py
```
Bu komut `data/hookpredictor.db` veri tabanını 4.000 kısa video ile doldurur, NLP özniteliklerini çıkarır, Random Forest / XGBoost / HistGradientBoosting modellerini kıyaslar, en iyi modeli ve global SHAP grafiğini `models/` klasörüne kaydeder.

### 2. Gerçek YouTube Shorts Verisi Kazımak İçin (SeleniumBase)
```bash
python -m src.scraper.youtube_shorts_scraper --max-per-query 40 --delay 2.0
python run_pipeline.py --retrain-only
```
> Kazıyıcı herkese açık arama sonuçlarını nazik bekleme aralıklarıyla toplar ve doğrulama/CAPTCHA ekranı tespit ederse kazımayı güvenli biçimde durdurup mevcut kayıtları kaydeder.

### 3. Streamlit SaaS Panelini Başlatın
```bash
streamlit run src/dashboard/app.py
```

### 4. FastAPI REST API Sunucusunu Başlatın (Opsiyonel)
```bash
uvicorn src.api.main:app --reload --port 8000
```
Swagger dokümantasyonu: `http://127.0.0.1:8000/docs`

### 5. Otomatik Testleri Çalıştırın
```bash
pytest -v
```

---

## 💼 Ticarileşme (Freemium B2B SaaS)

- **Free Plan:** Günde **3 ücretsiz** kanca analizi (SQLite `user_quotas` tablosuyla takip edilir; FastAPI'de 4. istekte `HTTP 429` döner).
- **Pro Plan (Ajans / İçerik Üreticisi):** Aylık abonelik ile sınırsız canlı analiz, A/B kanca testi, 24 saatlik paylaşım optimizasyonu ve analiz geçmişi.
