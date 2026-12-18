# HookPredictor — Sosyal Medya Kanca & Viralite Tahmin Motoru

Üniversite **Veri Madenciliği** dönem projesi kapsamında geliştirilmiş, **3.005 gerçek YouTube Shorts videosu** ile eğitilmiş, açıklanabilir yapay zeka (SHAP) ve çok dilli Transformer NLP destekli akademik araştırma ve B2B SaaS platformu.

---

## Temel Yetenekler

- **Ölçeklenebilir Gerçek YouTube Shorts Kazıyıcı (`src/scraper/`):** Resmi API kullanmadan 8 kategoride 144 sorgu (`--massive`), 4 paralel iş parçacığı (`--workers 4`), hedef durdurma (`--target 3000`), kaldığı yerden devam (checkpoint/resume), SeleniumBase (`--mode selenium/hybrid`) ve CSV içe aktarma destekler.
- **İleri NLP & Çok Dilli Transformer (`src/nlp/`):** 36 yorumlanabilir kanca özniteliği, TF-IDF (1–2 gram), ve yerel `paraphrase-multilingual-MiniLM-L12-v2` (384-d) ile sözlük vs. nöral duygu kıyaslaması.
- **Kapsamlı Veri Madenciliği Boru Hattı (`src/ml/`, `src/mining/`):**
  - **EDA & Veri Kalitesi:** Betimleyici istatistikler, `1.5×IQR` & `|Z|>3` aykırı değer analizi, Pearson/Spearman korelasyonları, VIF ve otomatik **Veri Sızıntısı Denetimi**.
  - **Regresyon (5-Katlı CV Seçimi):** 5 model ailesi + `RandomizedSearchCV` + **4-dallı Çok-Modlu Nöral Stacking (Transformer + TF-IDF + Ağaç)** + Residual Analysis & Learning Curve.
  - **Sınıflandırma (6 Model Ailesi):** `Transformer-384 + Tabular (Hibrit)`, `LogisticRegression`, `RandomForestClassifier`, `XGBClassifier`, `KNeighbors` ve `Transformer-384 (LogReg)` — Confusion Matrix ve ROC-AUC.
  - **Denetimsiz Öğrenme:** K-Means Kümeleme (`Elbow` / `Silhouette` / `2B PCA`) ve saf Python/NumPy **Apriori Birliktelik Kuralları**.
  - **Gerçek vs. Sentetik (Sim-to-Real):** KS & Mann-Whitney U testleri ve 4 deneysel transfer rejimi.
  - **SHAP & Canlı Kıyaslama:** Global Feature Importance, SHAP Beeswarm Summary Plot, yerel SHAP, What-If önerileri ve **3.005 Gerçek Video içinde Yüzdelik Dilim (Percentile)**.
- **Sade 5 Sayfalık Akademik Arayüz & API (`src/dashboard/`, `src/api/`, `src/reporting/`):**
  - `1. Kanca Analizi`, `2. Veri Seti ve İstatistikler`, `3. Model Performansı`, `4. SHAP ve Örüntüler`, `5. Raporlar ve Veri Yönetimi` (tek tıkla A4 yazdırılabilir HTML/PDF rapor + Freemium günlük kota).

---

## Gerçek Veri Deney Özeti (3.005 Doğrulanmış YouTube Shorts)

| Analiz | Bulgu |
|---|---|
| **Veri Kaynağı** | **3.005 doğrulanmış gerçek YouTube Shorts** (8 kategori) + 4.000 sentetik referans |
| **En İyi Regresyon (CV $R^2$)** | **`Multi-Modal Neural Stacking (Transformer + TF-IDF)`**: **CV $R^2 = 0.1817$**, **Test $R^2 = 0.1770$**, **MAE $= 9.084$** (+%34.2 CV artışı) |
| **Stacking Dal Ağırlıkları** | %32.8 Seyrek TF-IDF (1–2g), %30.4 HistGBM, %21.5 Transformer-384, %15.3 ExtraTrees |
| **En İyi Sınıflandırıcı (3 Sınıf)** | **`Transformer-384 + Tabular (Hibrit)`**: **CV Macro-F1 $= 0.4989$**, **OvR ROC-AUC $= 0.6692$** |
| **En İyi İkili ROC-AUC (Üst %25)** | **`Transformer-384 (LogReg)`**: **ROC-AUC $= 0.6951$** (`RandomForest`: `0.6907`) |
| **Sözlük vs. Transformer Duygu** | Sözlük kapsam `%11.5` ($r=0.056$) vs. **MiniLM-L12-v2 kapsam `%89.9` ($r=0.121, p=2.87 \times 10^{-11}$)** |
| **Sim-to-Real Domain Shift** | `Seed → Scraped` MAE $= 20.54$ ($R^2 = -2.80$) vs. `Multi-Modal Real` **MAE $= 9.08$ ($R^2 = 0.177$)** |
| **K-Means & Apriori** | K-Means **`k = 5` (Silhouette $= 0.2227$)**; Apriori `Aşırı Hashtag (>5) ⇒ Düşük Viralite` (`Lift = 1.272`) |

---

## Hızlı Çalıştırma

```powershell
# 1. Streamlit akademik arayüzünü aç (http://localhost:8501):
streamlit run src/dashboard/app.py

# 2. FastAPI REST API sunucusunu aç (Swagger -> http://127.0.0.1:8000/docs):
uvicorn src.api.main:app --reload --port 8000

# 3. 144 sorguluk büyük havuzla gerçek YouTube Shorts kazı (kaldığı yerden devam eder):
python -m src.scraper.youtube_shorts_scraper --mode http --massive --target 3000 --workers 4 --max-per-query 28 --delay 0.7

# 4. Yalnızca gerçek kazınmış verilerle tüm boru hattını yeniden çalıştır:
python run_pipeline.py --source scraped --retrain-only

# 5. Otomatik test paketini çalıştır:
pytest -v
```

## Akademik Dokümanlar
- **Dönem Projesi Teknik Raporu:** [docs/PROJE_RAPORU.md](file:///c:/Users/HP/Desktop/viralite_tahmin/docs/PROJE_RAPORU.md)
- **4 Kişilik Sunum Planı ve Jüri Soru-Cevap:** [docs/SUNUM_PLANI.md](file:///c:/Users/HP/Desktop/viralite_tahmin/docs/SUNUM_PLANI.md)
