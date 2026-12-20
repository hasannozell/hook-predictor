# HookPredictor — Sosyal Medya Kanca & Viralite Tahmin Motoru

Üniversite **Veri Madenciliği** dönem projesi kapsamında geliştirilmiş, **8 kategoride dengelenmiş 3.746 gerçek YouTube Shorts videosu** ile eğitilmiş, açıklanabilir yapay zeka (SHAP), çok dilli Transformer NLP ve sızıntısız kanal profili kalibrasyonu destekli akademik araştırma ve canlı B2B SaaS platformu.

- **Canlı Web Uygulaması:** https://hookpredictor.streamlit.app/
- **GitHub Kaynak Kod Deposu:** https://github.com/hasanozell/hookpredictor
- **Bitirme Tezi Formatında Word Raporu:** [docs/HookPredictor_Bitirme_Tezi_Raporu.docx](docs/HookPredictor_Bitirme_Tezi_Raporu.docx)

---

## Temel Yetenekler

- **Ölçeklenebilir Gerçek YouTube Shorts Kazıyıcı & Kanal Zenginleştirici (`src/scraper/`):** Resmi API kullanmadan 8 kategoride 144 sorgu (`--massive`), 4 paralel iş parçacığı (`--workers 4`), checkpoint/resume, SeleniumBase desteği ve **sızıntısız Leave-One-Out kanal/abone zenginleştirme** (`3.745/3.746` video, `2.892` benzersiz kanal).
- **İleri NLP & Çok Dilli Transformer (`src/nlp/`):** 41 yorumlanabilir öznitelik (`36` kanca/metin/zaman + `5` kanal geçmişi), TF-IDF (1–2 gram), ve yerel `paraphrase-multilingual-MiniLM-L12-v2` (384-d) ile sözlük vs. nöral duygu kıyaslaması.
- **Kapsamlı Veri Madenciliği Boru Hattı (`src/ml/`, `src/mining/`):**
  - **EDA & Veri Kalitesi:** Betimleyici istatistikler, `1.5×IQR` & `|Z|>3` aykırı değer analizi, Pearson/Spearman korelasyonları, VIF ve otomatik **Veri Sızıntısı Denetimi (`GroupKFold` / `channel_id`)**.
  - **Regresyon (Kanal Ablasyonu + 5-Katlı `GroupKFold`):** 8 model kıyaslaması, `RandomizedSearchCV`, **4-dallı Çok-Modlu Nöral Stacking (Transformer + TF-IDF + Ağaç)**, Residual Analysis, Hata Analizi ve Learning Curve.
  - **Sınıflandırma (`StratifiedGroupKFold`, 6 Model Ailesi):** `RandomForestClassifier`, `XGBClassifier`, `LogisticRegression`, `Transformer-384 + Tabular (Hibrit)`, `KNeighbors` ve `Transformer-384` — Confusion Matrix ve 3-sınıf / ikili ROC-AUC.
  - **Denetimsiz Öğrenme:** K-Means Kümeleme (`Elbow` / `Silhouette` / `2B PCA`) ve saf Python/NumPy **Apriori Birliktelik Kuralları**.
  - **Gerçek vs. Sentetik (Sim-to-Real):** KS & Mann-Whitney U testleri ve 4 deneysel transfer rejimi.
  - **SHAP & Karşı-Olgusal İyileştirme:** Global Feature Importance, SHAP Beeswarm Summary Plot, yerel SHAP, **Tek Tıkla Taslağı İyileştir (What-If Optimizer)** ve **Kategori İçi Yüzdelik Dilim**.
- **Çift Modlu Koyu Lacivert SaaS Arayüzü, Auth & Raporlama (`src/dashboard/`, `src/api/`, `src/reporting/`):**
  - **Müşteri SaaS Modu:** `Ana Sayfa` (hızlı giriş destekli), `Kanca Analizi` (SVG Kadran + Hesap Profili + Kazanan Kancalar + Tek Tık İyileştirici), `A/B Kanca Testi`, `Toplu Analiz (Ajans)`, `Geçmiş ve Plan` + `PBKDF2-HMAC-SHA256` kullanıcı kimlik doğrulaması (`demo@hookpredictor.com` / `demo1234`).
  - **Akademik / Jüri Modu:** Sol menü altından tek tıkla açılan 3 tam araştırma sayfası + A4 PDF-ready HTML rapor + Bitirme Tezi `.docx` üreticisi (`python -m src.reporting.thesis_docx_generator`).

---

## Gerçek Veri Deney Özeti (3.746 Dengeli Doğrulanmış YouTube Shorts)

| Analiz | Bulgu |
|---|---|
| **Veri Kaynağı** | **3.746 dengeli gerçek YouTube Shorts** (`417–499`/kategori, `2.892` benzersiz kanal) + 4.000 sentetik referans |
| **Kanal Ablasyonu (`GroupKFold`)** | 36 içerik öz. CV $R^2 = 0.0971$ → **41 içerik+kanal öz. CV $R^2 = 0.3646$** (**+$0.2676$ / 3.75× artış**) |
| **Genel Regresyon Şampiyonu** | **`Multi-Modal Neural Stacking (Transformer + TF-IDF)`**: **CV $R^2 = 0.3901$**, **Test $R^2 = 0.5158$**, **MAE $= 6.160$**, **RMSE $= 8.694$** |
| **SHAP / What-If Ağaç Omurgası** | **`HistGradientBoosting (Tuned)`**: **CV $R^2 = 0.3881$**, **Test $R^2 = 0.5076$**, **MAE $= 6.251$** |
| **Kör Test Hata Analizi ($n=761$)** | Tahminlerin **`%53.2`'si $\pm 5$ puan**, **`%81.6`'sı $\pm 10$ puan** bandında (`MedAE = 4.712`) |
| **3-Sınıflı Sınıflandırma (`StratifiedGroupKFold`)** | **`RandomForestClassifier`**: **CV Macro-F1 $= 0.6195$**, **Test Accuracy $= \%65.57$**, **OvR ROC-AUC $= 0.8353$** |
| **İkili Üst %25 ROC-AUC** | **`XGBClassifier`**: **Binary ROC-AUC $= 0.8660$**, **Doğruluk $= \%82.79$** |
| **Sözlük vs. Transformer Duygu** | Sözlük kapsam `%12.9` ($r=0.065$) vs. **MiniLM-L12-v2 kapsam `%90.5` ($r=0.143, p=1.89 \times 10^{-18}$)** |
| **Sim-to-Real Domain Shift** | `Seed → Scraped` MAE $= 19.519$ ($R^2 = -2.5591$) vs. `Multi-Modal Real` **MAE $= 6.160$ ($R^2 = 0.5158$)** |
| **K-Means & Apriori** | K-Means **`k = 5` (Silhouette $= 0.2349$)**; Apriori `Soru Kancası + İdeal Uzunluk ⇒ Düşük Viralite` (`Lift = 1.366`) |

---

## Hızlı Çalıştırma

```powershell
# 1. Streamlit arayüzünü yerel ortamda aç (http://localhost:8501):
streamlit run src/dashboard/app.py

# 2. FastAPI REST API sunucusunu aç (Swagger -> http://127.0.0.1:8000/docs):
uvicorn src.api.main:app --reload --port 8000

# 3. 144 sorguluk havuzla gerçek YouTube Shorts kazı (kaldığı yerden devam eder):
python -m src.scraper.youtube_shorts_scraper --mode http --massive --target 4000 --workers 4 --max-per-query 28 --delay 0.7

# 4. Yalnızca gerçek kazınmış verilerle tüm veri madenciliği boru hattını yeniden eğit:
python run_pipeline.py --source scraped --retrain-only

# 5. Bitirme tezi formatında Word (.docx) raporunu yeniden üret:
python -m src.reporting.thesis_docx_generator

# 6. Otomatik test paketini çalıştır (10/10):
pytest -v
```

## Akademik Dokümanlar
- **Bitirme Tezi Formatı Word Raporu:** [docs/HookPredictor_Bitirme_Tezi_Raporu.docx](docs/HookPredictor_Bitirme_Tezi_Raporu.docx)
- **Dönem Projesi Markdown Teknik Raporu:** [docs/PROJE_RAPORU.md](docs/PROJE_RAPORU.md)
- **4 Kişilik Sunum Planı ve Jüri Soru-Cevap:** [docs/SUNUM_PLANI.md](docs/SUNUM_PLANI.md)
- **Canlı Web Uygulaması:** https://hookpredictor.streamlit.app/
- **GitHub Deposu:** https://github.com/hasanozell/hookpredictor
