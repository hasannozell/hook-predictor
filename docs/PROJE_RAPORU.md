# HookPredictor: Kısa Video Kanca Yapısı ve Viralite Tahmin Motoru
**Üniversite Veri Madenciliği Dönem Projesi — Akademik Teknik Rapor**

- **Canlı Web Uygulaması:** https://hookpredictor.streamlit.app/
- **Bitirme Tezi Formatında Tam Word (.docx) Raporu:** [docs/HookPredictor_Bitirme_Tezi_Raporu.docx](HookPredictor_Bitirme_Tezi_Raporu.docx)
- **GitHub Kaynak Kod Deposu:** https://github.com/hasanozell/hookpredictor

---

## Özet (Abstract)

Kısa video platformlarında (YouTube Shorts, TikTok) izleyici dikkatinin ilk 3 saniyede şekillenmesi, başlık ve ilk cümle (*hook*) tasarımını içerik performansının kritik belirleyicilerinden biri hâline getirmiştir. Bu çalışmada, resmi platform API'lerine bağımlı kalmadan herkese açık YouTube Shorts verilerini toplayan, kanal/abone geçmişiyle sızıntısız zenginleştiren, Türkçe/İngilizce doğal dil işleme (NLP) öznitelikleri ve çok dilli Transformer (`paraphrase-multilingual-MiniLM-L12-v2`) anlamsal gömmelerini birleştiren, çoklu denetimli ve denetimsiz veri madenciliği yöntemlerini bütünleştiren **HookPredictor** karar destek platformu geliştirilmiştir.

Çalışmada CRISP-DM metodolojisi izlenerek **8 içerik kategorisinde tamamen dengelenmiş 3.746 doğrulanmış gerçek YouTube Shorts videosu** (`417–499` video/kategori) ve kıyaslama amacıyla üretilen **4.000 sentetik referans videosu** üzerinde deneyler yürütülmüştür. İstatistiksel dağılım testleri (Kolmogorov-Smirnov ve Mann-Whitney U) sentetik ve gerçek veriler arasında güçlü bir alan kayması (*domain shift*, $p < 0.001$) bulunduğunu ve sentetik modelin gerçek veriye doğrudan aktarılamadığını ($R^2 = -2.5591$, $\text{MAE} = 19.519$) kanıtlamıştır.

**3.746 gerçek YouTube Shorts videosu** (**2.892 benzersiz YouTube kanalı**, **3.745/3.746 (%99.97)** kanal zenginleştirmesi, **3.694 gerçek abone sayısı** ve **1.341 sızıntısız Leave-One-Out kanal geçmişi**) üzerinde **kanal sızıntısı korumalı `GroupKFold (channel_id)`** doğrulamasıyla elde edilen temel bulgular:
- **Kanal Geçmişi Ablasyon Çalışması (Ana Bilimsel Bulgu):** Aynı `GroupKFold` bölmelerinde yalnızca başlık/kanca/hashtag/saat (36 öznitelik) kullanıldığında CV $R^2 = \mathbf{0.0971}$ (Test MAE $= 8.663$) iken, sızıntısız kanal/abone geçmişi (5 öznitelik, toplam 41) eklendiğinde CV $R^2 = \mathbf{0.3646}$ (Test MAE $= 6.370$) seviyesine yükselmiştir (**+$0.2676$ CV $R^2$ / 3.75× artış**).
- **Nihai Regresyon Başarısı (`GroupShuffleSplit` + 5-Katlı `GroupKFold`, $n_{\text{train}}=2.985$, $n_{\text{test}}=761$):**
  - **Genel Şampiyon (CV + Test):** `Multi-Modal Neural Stacking (Transformer + TF-IDF)` — **GroupKFold CV $R^2 = \mathbf{0.3901}$** ($\pm 0.0430$), **Test $R^2 = \mathbf{0.5158}$**, **MAE $= \mathbf{6.160}$**, **RMSE $= \mathbf{8.694}$**.
  - **Ağaç Tabanlı SHAP & What-If Omurgası:** `HistGradientBoosting (Tuned)` — **GroupKFold CV $R^2 = \mathbf{0.3881}$**, **Test $R^2 = \mathbf{0.5076}$**, **MAE $= \mathbf{6.251}$**.
  - **Hata Analizi:** Kör test setindeki tahminlerin **`%53.2`'si $\pm 5$ puan**, **`%81.6`'sı $\pm 10$ puan** bandında gerçekleşmiştir (Medyan Mutlak Hata $\text{MedAE} = \mathbf{4.712}$).
- **Sınıflandırmada (`StratifiedGroupKFold`, 3 dengeli viralite sınıfı, 6 model ailesi):**
  - **3-Sınıflı Şampiyon:** `RandomForestClassifier` — **CV Macro-F1 $= \mathbf{0.6195}$**, **Test Accuracy $= \mathbf{\%65.57}$**, **Test Macro-F1 $= \mathbf{0.6521}$**, **OvR ROC-AUC $= \mathbf{0.8353}$**.
  - **İkili Üst %25 Yüksek Viralite ROC-AUC Şampiyonu:** `XGBClassifier` — **Binary ROC-AUC $= \mathbf{0.8660}$**, **Doğruluk $= \mathbf{\%82.79}$**.
- **Duygu Analizi:** Sözlük tabanlı yaklaşım `%12.9` kapsam ($r = 0.0651, p = 6.75 \times 10^{-5}$) sunarken, çok dilli Transformer duygu analizi **`%90.5` kapsam** ve viralite ile çok daha güçlü korelasyon (**$r = 0.1425, p = 1.89 \times 10^{-18}$**) sağlamıştır.
- **Global SHAP Açıklanabilirlik:** En güçlü belirleyiciler sırasıyla `Takipçi / Abone Ölçeği (log10)` (`6.08` puan, $r=+0.987$), `Kanal Önceki Ort. İzlenme` (`1.24`), `Hashtag Sayısı` (`0.87`, negatif etki $r=-0.469$) ve `Kanal Önceki Ort. Etkileşim (%)` (`0.70`, $r=+0.723$) olmuştur.
- Sistem; K-Means/PCA kümeleme ($k = 5$, Silhouette $= 0.2349$), Apriori birliktelik kuralları (78 sık öğe kümesi, 5 güçlü kural), SHAP, karşı-olgusal (*what-if*) tek tık optimizasyon, PBKDF2-HMAC-SHA256 kullanıcı kimlik doğrulaması ve **Çift Modlu (Koyu Lacivert Müşteri SaaS + Akademik/Jüri)** canlı arayüz ile tamamlanmıştır.

---

## 1. Giriş ve Problem Tanımı

İçerik üreticileri ve dijital pazarlama ajansları, video yayınlamadan önce başlık, ilk cümle (kanca), hashtag sayısı ve paylaşım saati gibi kararları çoğunlukla sezgisel olarak vermektedir. Resmi sosyal medya API'lerinin kısıtlı kotaları ve erişim engelleri, akademik ölçekte veri toplanmasını güçleştirmektedir.

**HookPredictor** bu problemi dört temel hedef etrafında çözer:
1. Resmi API kullanmadan herkese açık kısa video metadatası ve kanal istatistiklerini toplayan ölçeklenebilir (3.746 dengeli video) ve tekrarlanabilir bir veri madenciliği boru hattı kurmak,
2. Yayın öncesi metin, yapı, çok dilli nöral anlam, zamanlama ve sızıntısız kanal profili sinyallerinden viralite ve etkileşim tahmini yapmak,
3. Tahminleri **SHAP (SHapley Additive exPlanations)**, **karşı-olgusal (What-If) Tek Tık İyileştirici** ve **Kategori Yüzdelik Dilimi (Percentile)** ile şeffaf ve eyleme dönük önerilere dönüştürmek,
4. Regresyon, Sınıflandırma, Kümeleme (K-Means/PCA), Birliktelik Kuralları (Apriori) ve Sim-to-Real analizlerini tek bir canlı SaaS & araştırma platformunda bütünleştirmek.

---

## 2. Veri Toplama ve Gerçek vs. Sentetik Veri Ayrımı

### 2.1 Herkese Açık Veri Toplama ve Kanal Zenginleştirme Boru Hattı
- **Video Kazıyıcı (`src/scraper/youtube_shorts_scraper.py`):** 8 kategoride 144 sorguluk havuz (`MASSIVE_QUERY_SPECS`), 4 paralel iş parçacıklı nazik HTTP JSON ayrıştırıcı (`--mode http --massive --workers 4`) ve SeleniumBase tarayıcı modu (`--mode selenium` / `--mode hybrid`).
- **Kanal Zenginleştirici (`src/scraper/creator_enricher.py`):** Her videonun kanal kimliği (`channel_id`), gerçek abone sayısı (`subscriber_count`) ve önceki video geçmişini (aynı videoyu hariç tutan **Leave-One-Out** yöntemiyle sıfır sızıntılı `channel_avg_views`, `channel_avg_engagement`, `channel_video_count`) toplar.
- **Doğrulama Politikası (`metrics_verified`):** Detay sayfasından kesin `viewCount`, `likeCount`, `commentCount`, ISO-8601 `publishDate` ve açıklama (`shortDescription`) hashtag'leri doğrulanmayan kayıtlar `metrics_verified = 0` işaretlenerek eğitimden dışlanır.

### 2.2 Dengeli Veri Seti Özeti (`data/hookpredictor.db`)
- **Gerçek Doğrulanmış Veri (`source='scraped', metrics_verified=1`):** **3.746 YouTube Shorts videosu** (`3.745 / 3.746` kanal zenginleştirmeli, `2.892` benzersiz kanal, `3.694` gerçek abone sayısı, `1.341` LOO geçmişi).
  - **Tamamen Dengelenmiş 8 Kategori Dağılımı:** Finans & Girişimcilik (`499`), Eğlence & Mizah (`484`), Spor & Sağlık (`483`), Eğitim & Verimlilik (`475`), Yemek & Tarif (`475`), Teknoloji & Yapay Zeka (`461`), Yaşam Tarzı & Vlog (`452`), Oyun & Espor (`417`).
  - **Temel İstatistikler:** Ortalama izlenme `1.702.719` (medyan `6.192`), ortalama beğeni `16.978` (medyan `63.5`), ortalama yorum `169.3` (medyan `2.0`), ortalama etkileşim oranı **`%2.20`** (medyan `%1.17`), ortalama bileşik viralite skoru **`34.63 / 100`** (medyan `34.02`).
- **Sentetik Referans Veri (`source='seed'`):** **4.000 video** (yalnızca Sim-to-Real kıyaslama ve dağılım kayması analizi için tutulur; ana üretim modellerinin eğitimine kesinlikle karıştırılmaz).

---

## 3. Keşifsel Veri Analizi (EDA), Ön İşleme ve Veri Sızıntısı Denetimi

### 3.1 Hedef Değişken Formülasyonu
Yorumlar, beğeniye göre daha yüksek izleyici etkileşim maliyeti taşıdığından ağırlıklı etkileşim oranı ($ER$) aşağıdaki biçimde tanımlanmıştır:

$$ER = \frac{\text{Beğeni} + 3 \times \text{Yorum}}{\max(\text{İzlenme}, 1)} \times 100$$

Bileşik viralite skoru ($V \in [1, 99]$), logaritmik erişim ölçeği (`log10(views + 1)`) ile etkileşim oranının ağırlıklı birleşiminden hesaplanır.

### 3.2 Ön İşleme ve Otomatik Veri Sızıntısı Denetimi (`src/mining/eda.py`, `src/ml/validation.py`)
- **Türkçe Metin Temizliği:** `İ → i` / `I → ı` küçük harf dönüşümü, URL/mention/hashtag/emoji ayrıştırma, Türkçe ek duyarlı tetikleyici kök eşleştirme.
- **Aykırı Değer & VIF:** Tüm sayısal değişkenlerde `1.5×IQR` ve `|Z| > 3` aykırı değer oranları ile VIF çoklu doğrusal bağlantı analizi üretilmiştir.
- **Otomatik Veri Sızıntısı Denetimi (GEÇTİ):**
  - Yayın sonrası metrikler (`views`, `likes`, `comments`, `engagement_rate`, `virality_score`) özniteliklerde **0** adettir.
  - Eğitim ($n=2.985$) ve test ($n=761$) bölmeleri `GroupShuffleSplit(channel_id)` ile ayrılır; hem `video_id` hem `channel_id` çakışması **0**'dır.
  - Tüm TF-IDF, SVD, PCA, `StandardScaler`, OOF Stacking meta-özellikleri ve sınıf eşikleri **yalnızca eğitim bölmesi / CV katmanı içinde** fit edilir; model seçimi kesinlikle **5-katlı `GroupKFold` / `StratifiedGroupKFold`** üzerinden yapılır.

---

## 4. Öznitelik Mühendisliği ve İleri NLP (Sözlük vs. Transformer)

Her videodan **41 yorumlanabilir öznitelik** (`36` metin/kanca/hashtag/zamanlama/kategori + `5` sızıntısız kanal geçmişi) ve yerel `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 boyutlu çok dilli Transformer) gömme vektörleri çıkarılmıştır.

### 4.1 Sözlük vs. Çok Dilli Transformer Duygu Analizi Bulgusu ($n = 3.746$ Gerçek Video)

| Yöntem | Sıfır-Olmayan Kapsam (%) | Gerçek Viralite ile Pearson $r$ | $p$-Değeri | Akademik Değerlendirme |
|---|---:|---:|---:|---|
| Sözlük Tabanlı (65 kök) | `%12.9` | `0.0651` | `6.75 × 10⁻⁵` | Kısa başlıklarda kapsam sınırlı (%87.1 nötr) |
| **Çok Dilli Transformer (MiniLM-L12-v2)** | **`%90.5`** | **`0.1425`** | **`1.89 × 10⁻¹⁸`** | **7.0× daha yüksek kapsam ve çok daha güçlü anlamlılık** |

---

## 5. Veri Madenciliği Modelleri ve Deneysel Sonuçlar ($n = 3.746$ Gerçek Video)

### 5.1 Regresyon, Kanal Ablasyonu ve Çok-Modlu Nöral Stacking (`src/ml/trainer.py`, `src/ml/multimodal.py`)

#### Kanal Geçmişi Ablasyon Tablosu (Aynı `GroupKFold` Bölmeleri)
| Öznitelik Seti | GroupKFold CV $R^2$ | Kör Test MAE | Kazanım |
|---|---:|---:|---|
| Sadece İçerik & Kanca (36 öznitelik) | `0.0971` | `8.663` | Referans (yalnızca metin/saat) |
| **İçerik + Kanal Geçmişi (41 öznitelik)** | **`0.3646`** | **`6.370`** | **+$0.2676$ CV $R^2$ (3.75× artış), -2.29 MAE** |

#### 8 Regresyon Modeli Karşılaştırması (41 Öznitelik · `GroupKFold`)
| Model | GroupKFold CV $R^2$ ★ | Test $R^2$ | Test MAE | Test RMSE | Not |
|---|---:|---:|---:|---:|---|
| **`Multi-Modal Neural Stacking (Transformer + TF-IDF)`** ★ | **`0.3901`** | **`0.5158`** | **`6.160`** | **`8.694`** | **Genel Şampiyon (CV + Test + MAE)** |
| **`HistGradientBoosting (Tuned)`** | `0.3881` | `0.5076` | `6.251` | `8.767` | **SHAP / What-If ağaç omurgası (+0.0443 tuning)** |
| `XGBoost (Tuned)` | `0.3727` | `0.4783` | `6.392` | `9.024` | `RandomizedSearchCV` sonrası (+0.0279) |
| `RandomForest` | `0.3628` | `0.4921` | `6.369` | `8.903` | Dengeli ağaç topluluğu |
| `Ridge (Doğrusal Baz)` | `0.3493` | `0.4917` | `6.353` | `8.907` | Güçlü doğrusal referans |
| `XGBoost (Default)` | `0.3448` | `0.4689` | `6.552` | `9.104` | Varsayılan parametreler |
| `HistGradientBoosting (Default)` | `0.3438` | `0.4789` | `6.524` | `9.019` | Optimizasyon öncesi referans |
| `MLPRegressor (Yapay Sinir Ağı)` | `0.2893` | `0.4147` | `6.851` | `9.558` | Tablo verisinde daha yüksek varyans |

- **Multi-Modal Stacking Meta-Öğrenici Dal Ağırlıkları:** `%47.8` HistGBM (Tab + Nöral), `%27.8` ExtraTrees (Tab + Nöral), `%13.0` Seyrek TF-IDF (1–2g), `%11.3` Transformer-384 (RidgeCV).
- **Hata Analizi ($n_{\text{test}} = 761$):** Tahminlerin **`%53.2`'si $\pm 5$ puan**, **`%81.6`'sı $\pm 10$ puan** aralığında ($\text{MedAE} = 4.712$).

### 5.2 Sınıflandırma: 3 Sınıflı Viralite ve İkili Üst %25 ROC (`src/ml/classifier.py`)
`y_train` üçte birlik dilimleriyle (`27.79` ve `40.30`, sızıntısız) oluşturulan 3 dengeli sınıf (`Düşük`, `Orta`, `Yüksek`) ve ikili Üst %25 (`≥ 43.66`) ROC görevi (`StratifiedGroupKFold`):

| Sınıflandırıcı | CV Macro-F1 ★ | Test Accuracy | Test Macro-F1 | OvR ROC-AUC | İkili ROC-AUC (Üst %25) |
|---|---:|---:|---:|---:|---:|
| **`RandomForestClassifier`** ★ | **`0.6195`** | **`%65.57`** | **`0.6521`** | **`0.8353`** | `0.8616` |
| **`XGBClassifier`** | `0.6177` | `%64.78` | `0.6443` | `0.8267` | **`0.8660`** |
| `LogisticRegression` | `0.6044` | `%64.52` | `0.6380` | `0.8166` | `0.8641` |
| `Transformer-384 + Tabular (Hibrit)` | `0.5941` | `%64.52` | `0.6391` | `0.8117` | `0.8614` |
| `KNeighbors (k=15)` | `0.5163` | `%51.77` | `0.5187` | `0.6986` | `0.7498` |
| `Transformer-384 (LogReg)` | `0.4347` | `%49.15` | `0.4862` | `0.6686` | `0.6808` |

### 5.3 Denetimsiz Öğrenme: K-Means Kümeleme (PCA / Silhouette) ve Apriori
- **K-Means & 2B PCA (`src/mining/clustering.py`):** 3.746 gerçek video üzerinde optimal **`k = 5`** (Silhouette $= \mathbf{0.2349}$, Davies-Bouldin $= 1.3589$, 2B PCA açıklanan varyans $= \%32.45$).
- **Apriori Birliktelik Kuralları (`src/mining/association_rules.py`):** `78` sık öğe kümesi incelenmiş, `5` güçlü risk kuralı çıkarılmıştır:
  - `Soru Kancası + İdeal Kanca Uzunluğu (35–95) ⇒ Düşük Viralite` (`Support = 0.063, Confidence = 0.455, Lift = 1.366`)
  - `Aşırı Hashtag (>5) + İdeal Kanca Uzunluğu (35–95) ⇒ Düşük Viralite` (`Support = 0.132, Confidence = 0.452, Lift = 1.357`)
  - `Aşırı Hashtag (>5) + Sayı/Liste Kancası ⇒ Düşük Viralite` (`Support = 0.055, Confidence = 0.430, Lift = 1.291`)

---

## 6. Açıklanabilirlik (SHAP) ve Karşı-Olgusal (What-If) Öneriler

$$\hat{y}(x) = \phi_0 + \sum_{j=1}^{M} \phi_j(x)$$

3.746 gerçek YouTube Shorts videosu üzerinde `shap.TreeExplainer` ile en baskın faktörler:
1. **Takipçi / Abone Ölçeği (`log10`):** `E[|φ|] = 6.08` puan ($r = +0.987$, Pozitif Etki)
2. **Kanal Önceki Ort. İzlenme (`log10`):** `E[|φ|] = 1.24` puan (Kalibrasyon etkisi)
3. **Hashtag Sayısı:** `E[|φ|] = 0.87` puan ($r = -0.469$, Negatif Etki — 5 üzeri hashtag performansı düşürür)
4. **Kanal Önceki Ort. Etkileşim (%):** `E[|φ|] = 0.70` puan ($r = +0.723$, Pozitif Etki)
5. **Başlık Karakter Uzunluğu:** `E[|φ|] = 0.63` puan ($r = +0.721$, Pozitif Etki)

Canlı tahminde her kullanıcıya ayrıca **Kategori İçi Yüzdelik Dilim (Percentile)**, **Sınıf Olasılık Çubuğu**, **Tek Tıkla Taslağı İyileştir (What-If Optimizer)** ve **Kategorinin Kazanan Kanca Örnekleri** sunulur.

---

## 7. Gerçek vs. Sentetik (Sim-to-Real) Domain Shift Tartışması

| Deneysel Rejim | Eğitim Verisi | Test Verisi | Test $R^2$ | Test MAE | Test RMSE |
|---|---|---|---:|---:|---:|
| `Seed → Seed` | Sentetik (3.200) | Sentetik (800) | `0.7884` | `5.119` | `6.374` |
| `Seed → Scraped` (**Sim-to-Real**) | Sentetik (3.200) | Gerçek (3.746) | `-2.5591` | `19.519` | `23.994` |
| `Hybrid → Scraped` | Birleşik (6.196) | Gerçek (750) | `0.0947` | `9.287` | `12.329` |
| `Scraped → Scraped` (36 öznitelik) | Gerçek (2.996) | Gerçek (750) | `0.2452` | `8.810` | `11.258` |
| **`Scraped → Scraped` (41 öz. Multi-Modal Stacking)** | **Gerçek (2.985)** | **Gerçek (761)** | **`0.5158`** | **`6.160`** | **`8.694`** |

**Bilimsel Sonuç:** Sentetik verideki yüksek $R^2$ (`0.7884`) yalnızca yapay kuralların geri öğrenilmesidir ve gerçek veriye aktarıldığında çöker (`MAE = 19.519`, KS testi tüm 6 değişkende $p < 0.001$). Gerçek 3.746 YouTube Shorts üzerinde sızıntısız kanal geçmişi + çok-modlu nöral stacking birleşimi hatayı **MAE $= 6.160$** ve **Test $R^2 = 0.5158$** seviyesine çekerek gerçek dünya genellemesini kanıtlamıştır.

---

## 8. Sistem Mimarisi, Canlı Yayın ve Kalite Güvencesi

- **4 Kişilik Modüler Mimari:** Veri Mühendisi (`src/scraper/`, `src/database.py`), NLP Mühendisi (`src/nlp/`), ML & XAI Mühendisi (`src/ml/`, `src/mining/`), Dashboard & SaaS Mühendisi (`src/dashboard/`, `src/api/`, `src/reporting/`, `tests/`).
- **Kullanıcı Kimlik Doğrulaması ve SaaS Mimarisi:** `PBKDF2-HMAC-SHA256` (120.000 iterasyon) şifreleme, kayıtlı Hesap Profili kalibrasyonu, kullanıcı bazlı izole geçmiş/kota takibi, Koyu Lacivert SaaS arayüzü + `Akademik / Jüri Modu`.
- **Otomatik Testler:** `pytest -v` (**10/10 geçti**) + `AppTest` Çift Modlu arayüz doğrulaması.

---

## Kaynakça

1. Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions (SHAP)*. NeurIPS, 30.
2. Reimers, N., & Gurevych, I. (2020). *Making Monolingual Sentence Embeddings Multilingual using Knowledge Distillation* (`paraphrase-multilingual-MiniLM-L12-v2`). EMNLP.
3. Agrawal, R., & Srikant, R. (1994). *Fast Algorithms for Mining Association Rules (Apriori)*. VLDB.
4. Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR, 12, 2825–2830.
5. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. ACM SIGKDD.
6. Breiman, L. (2001). *Random Forests*. Machine Learning, 45(1), 5–32.
7. Chapman, P. et al. (2000). *CRISP-DM 1.0: Step-by-step Data Mining Guide*.

---

## Resmi Proje Bağlantıları

- **Canlı Web Uygulaması:** https://hookpredictor.streamlit.app/
- **GitHub Kaynak Kod Deposu:** https://github.com/hasanozell/hookpredictor
