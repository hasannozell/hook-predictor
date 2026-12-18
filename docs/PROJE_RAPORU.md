# HookPredictor: Kısa Video Kanca Yapısı ve Viralite Tahmin Motoru
**Üniversite Veri Madenciliği Dönem Projesi — Akademik Teknik Rapor**

---

## Özet (Abstract)

Kısa video platformlarında (YouTube Shorts, TikTok) izleyici dikkatinin ilk 3 saniyede şekillenmesi, başlık ve ilk cümle (*hook*) tasarımını içerik performansının kritik belirleyicilerinden biri hâline getirmiştir. Bu çalışmada, resmi platform API'lerine bağımlı kalmadan herkese açık YouTube Shorts verilerini toplayan, Türkçe/İngilizce doğal dil işleme (NLP) öznitelikleri ve çok dilli Transformer (`paraphrase-multilingual-MiniLM-L12-v2`) anlamsal gömmeleriyle zenginleştiren, çoklu denetimli ve denetimsiz veri madenciliği yöntemlerini bütünleştiren **HookPredictor** karar destek platformu geliştirilmiştir.

Çalışmada CRISP-DM metodolojisi izlenerek **3.005 doğrulanmış gerçek YouTube Shorts videosu** (8 içerik kategorisi) ve kıyaslama amacıyla üretilen **4.000 sentetik referans videosu** üzerinde deneyler yürütülmüştür. İstatistiksel dağılım testleri (Kolmogorov-Smirnov ve Mann-Whitney U) sentetik ve gerçek veriler arasında güçlü bir alan kayması (*domain shift*, $p < 0.001$) bulunduğunu ve sentetik modelin gerçek veriye doğrudan transfer edilemediğini ($R^2 = -2.80$, $\text{MAE} = 20.54$) kanıtlamıştır.

**3.005 gerçek YouTube Shorts videosu** (ve **2.324 benzersiz kanal** üzerinden zenginleştirilmiş **2.956 gerçek abone sayısı** + **1.081 sızıntısız Leave-One-Out kanal geçmişi**) üzerinde **kanal sızıntısı korumalı `GroupKFold (channel_id)`** doğrulamasıyla elde edilen temel bulgular:
- **Kanal Geçmişi Ablasyon Çalışması (Ana Bilimsel Bulgu):** Aynı `GroupKFold` bölmelerinde yalnızca başlık/kanca/hashtag/saat (36 öznitelik) kullanıldığında CV $R^2 = \mathbf{0.0837}$ (Test MAE $= 8.989$) iken, sızıntısız kanal/abone geçmişi (5 öznitelik, toplam 41) eklendiğinde CV $R^2 = \mathbf{0.3566}$ (Test MAE $= 6.735$) seviyesine yükselmiştir (**+$0.2729$ CV $R^2$ / 4.3× artış**).
- **Nihai Regresyon Başarısı (`GroupKFold`, $n_{\text{train}}=2.380$, $n_{\text{test}}=625$):**
  - **CV $R^2$ Şampiyonu:** `HistGradientBoosting (Tuned)` — **GroupKFold CV $R^2 = \mathbf{0.3901}$**, **Test $R^2 = \mathbf{0.4002}$**, **MAE $= \mathbf{6.554}$**
  - **Test $R^2$ Şampiyonu:** `Multi-Modal Neural Stacking (Transformer + TF-IDF)` — **GroupKFold CV $R^2 = \mathbf{0.3887}$**, **Test $R^2 = \mathbf{0.4164}$**, **MAE $= \mathbf{6.533}$**
- **Sınıflandırmada (3 dengeli viralite sınıfı) en yüksek başarıyı** **`Transformer-384 + Tabular (Hibrit)`** modeli yakalamış (**5-Fold CV Macro-F1 $= 0.4989$**, **OvR ROC-AUC $= 0.6692$**); ikili Üst %25 Yüksek Viralite tespitinde ise saf **`Transformer-384 (LogReg)`** en yüksek ROC-AUC değerine (**`0.6951`**) ulaşmıştır.
- **Duygu analizinde** sözlük tabanlı yaklaşım `%11.5` kapsam ($r = 0.0557, p = 0.0023$) sunarken, çok dilli Transformer duygu analizi **`%89.9` kapsam** ve viralite ile çok daha güçlü korelasyon (**$r = 0.1210, p = 2.87 \times 10^{-11}$**) sağlamıştır.
- **Global SHAP Açıklanabilirlik:** En güçlü belirleyiciler sırasıyla `Takipçi / Abone Ölçeği (log10)` (`5.60` puan, $r=+0.985$), `Kanal Önceki Ort. İzlenme` (`1.08`), `Kanal Önceki Ort. Etkileşim` (`0.79`, $r=+0.659$) ve `Hashtag Sayısı` (`0.72`, negatif etki) olmuştur.
- Sistem; K-Means/PCA kümeleme ($k = 5$, Silhouette $= 0.2227$), Apriori birliktelik kuralları, SHAP, karşı-olgusal (*what-if*) öneriler, **Hesap Profili Kalibrasyonu** ve **Çift Modlu (Müşteri SaaS + Akademik/Jüri)** arayüz ile tamamlanmıştır.

---

## 1. Giriş ve Problem Tanımı

İçerik üreticileri ve dijital pazarlama ajansları, video yayınlamadan önce başlık, ilk cümle (kanca), hashtag sayısı ve paylaşım saati gibi kararları çoğunlukla sezgisel olarak vermektedir. Resmi sosyal medya API'lerinin kısıtlı kotaları ve erişim engelleri, akademik ölçekte veri toplanmasını güçleştirmektedir.

**HookPredictor** bu problemi dört temel hedef etrafında çözer:
1. Resmi API kullanmadan herkese açık kısa video metadatası toplayan ölçeklenebilir (3.000+ video) ve tekrarlanabilir bir veri madenciliği boru hattı kurmak,
2. Yayın öncesi metin, yapı, çok dilli nöral anlam ve zamanlama sinyallerinden viralite ve etkileşim tahmini yapmak,
3. Tahminleri **SHAP (SHapley Additive exPlanations)**, **karşı-olgusal (What-If)** simülasyonlar ve **Yüzdelik Dilim (Percentile)** ile şeffaf ve eyleme dönük önerilere dönüştürmek,
4. Regresyon, Sınıflandırma, Kümeleme (K-Means/PCA) ve Birliktelik Kuralları (Apriori) yöntemlerini tek bir akademik analiz platformunda bütünleştirmek.

---

## 2. Veri Toplama ve Gerçek vs. Sentetik Veri Ayrımı

### 2.1 Herkese Açık Veri Toplama Boru Hattı (`src/scraper/youtube_shorts_scraper.py`)
- **Yöntem:** 8 kategoride 144 sorguluk havuz (`MASSIVE_QUERY_SPECS`), 4 paralel iş parçacıklı nazik HTTP JSON ayrıştırıcı (`--mode http --massive --workers 4`) ve SeleniumBase tarayıcı modu (`--mode selenium` / `--mode hybrid`).
- **Doğrulama Politikası (`metrics_verified`):** Detay sayfasından kesin `viewCount`, `likeCount`, `commentCount`, ISO-8601 `publishDate` (gerçek yayın saati) ve açıklama (`shortDescription`) hashtag'leri doğrulanmayan kayıtlar `metrics_verified = 0` işaretlenerek eğitimden dışlanır.
- **Etik & Hata Dayanıklılığı:** Nazik istek aralığı, SQLite tabanlı kaldığı yerden devam (checkpoint/resume), HTTP 429 veya gerçek doğrulama duvarında anında nazik durma (CAPTCHA aşma girişimi yapılmaz).

### 2.2 Veri Seti Özeti (`data/hookpredictor.db`)
- **Gerçek Doğrulanmış Veri (`source='scraped', metrics_verified=1`):** **3.005 YouTube Shorts videosu** (ek olarak beğenisi gizli/doğrulanamayan 77 video `metrics_verified=0` olarak eğitim dışı bırakılmıştır).
  - Kategori dağılımı: Finans & Girişimcilik (`499`), Eğlence & Mizah (`484`), Spor & Sağlık (`483`), Eğitim & Verimlilik (`475`), Teknoloji & YZ (`461`), Yaşam Tarzı & Vlog (`452`), Yemek & Tarif (`112`), Oyun & Espor (`39`). *(Not: `--target 3000` hedefi 144 sorgunun sıralı ilerleyişinde dolduğundan ilk 6 kategori ~450–500 video, son 2 kategori ise daha az örneklemle temsil edilmiştir.)*
  - Ortalama izlenme: `1.75M`, ortalama beğeni: `15.711`, ortalama yorum: `135.4`, ortalama etkileşim oranı: **`%2.19`**, ortalama bileşik viralite skoru: **`33.45 / 100`**.
- **Sentetik Referans Veri (`source='seed'`):** **4.000 video** (yalnızca Sim-to-Real kıyaslama ve dağılım kayması analizi için tutulur).

---

## 3. Keşifsel Veri Analizi (EDA), Ön İşleme ve Veri Sızıntısı Denetimi

### 3.1 Hedef Değişken Formülasyonu
Yorumlar, beğeniye göre daha yüksek izleyici etkileşim maliyeti taşıdığından ağırlıklı etkileşim oranı ($ER$) aşağıdaki biçimde tanımlanmıştır:

$$ER = \frac{\text{Beğeni} + 3 \times \text{Yorum}}{\max(\text{İzlenme}, 1)} \times 100$$

Bileşik viralite skoru ($V \in [1, 99]$), logaritmik erişim ölçeği (`log10(views)`) ile etkileşim oranının birleşiminden hesaplanır.

### 3.2 Ön İşleme ve Otomatik Veri Sızıntısı Denetimi (`src/mining/eda.py`, `src/ml/validation.py`)
- **Türkçe Metin Temizliği:** `İ → i` / `I → ı` küçük harf dönüşümü, URL/mention/hashtag/emoji ayrıştırma, Türkçe ek duyarlı tetikleyici kök eşleştirme.
- **Aykırı Değer & VIF:** Tüm sayısal değişkenlerde `1.5×IQR` ve `|Z| > 3` aykırı değer oranları ile VIF çoklu doğrusal bağlantı analizi üretilmiştir.
- **Veri Sızıntısı (Data Leakage) Denetimi (GEÇTİ):**
  - Yayın sonrası metrikler (`views`, `likes`, `comments`, `engagement_rate`, `virality_score`) özniteliklerde **0** adettir.
  - Eğitim (%80, $n=2.404$) ve test (%20, $n=601$) bölmeleri arasında `video_id` çakışması **0**'dır.
  - Tüm TF-IDF, SVD, PCA, `StandardScaler` ve sınıf eşikleri **yalnızca eğitim bölmesi / CV katmanı içinde** fit edilir; model seçimi kesinlikle **5-katlı CV** üzerinden yapılır.

---

## 4. Öznitelik Mühendisliği ve İleri NLP (Sözlük vs. Transformer)

Her videodan **36 yorumlanabilir yapısal/sözlüksel öznitelik** ve yerel `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 boyutlu çok dilli Transformer) gömme vektörleri çıkarılmıştır.

### 4.1 Sözlük vs. Çok Dilli Transformer Duygu Analizi Bulgusu ($n = 3.005$ Gerçek Video)

| Yöntem | Sıfır-Olmayan Kapsam (%) | Gerçek Viralite ile Pearson $r$ | $p$-Değeri | Akademik Değerlendirme |
|---|---:|---:|---:|---|
| Sözlük Tabanlı (65 kelime) | `%11.5` | `0.0557` | `2.26 × 10⁻³` | Kısa gerçek başlıklarda kapsam düşük (%88.5 nötr) |
| **Çok Dilli Transformer (MiniLM-L12-v2)** | **`%89.9`** | **`0.1210`** | **`2.87 × 10⁻¹¹`** | **7.8× daha yüksek kapsam ve çok daha güçlü anlamlılık** |

---

## 5. Veri Madenciliği Modelleri ve Deneysel Sonuçlar ($n = 3.005$ Gerçek Video)

### 5.1 Regresyon, Kanal Ablasyonu ve Çok-Modlu Nöral Stacking (`src/ml/trainer.py`, `src/ml/multimodal.py`)
Aynı kanalın videolarının eğitim ve test setlerine sızmasını önlemek için **`GroupShuffleSplit` ($n_{\text{train}}=2.380$, $n_{\text{test}}=625$) + 5-Katlı `GroupKFold (channel_id)`** stratejisi uygulanmıştır (`2.324` benzersiz kanal, `2.956` gerçek abone sayısı, `1.081` sızıntısız Leave-One-Out kanal ortalaması):

#### Kanal Geçmişi Ablasyon Tablosu (Aynı `GroupKFold` Bölmeleri)
| Öznitelik Seti | GroupKFold CV $R^2$ | Test MAE | Kazanım |
|---|---:|---:|---|
| Sadece İçerik & Kanca (36 öznitelik) | `0.0837` | `8.989` | Referans (yalnızca metin/saat) |
| **İçerik + Kanal Geçmişi (41 öznitelik)** | **`0.3566`** | **`6.735`** | **+$0.2729$ CV $R^2$ (4.3× artış), -2.25 MAE** |

#### 8 Regresyon Modeli Karşılaştırması (41 Öznitelik · `GroupKFold`)
| Model | GroupKFold CV $R^2$ ★ | Test $R^2$ | Test MAE | Not |
|---|---:|---:|---:|---|
| **`HistGradientBoosting (Tuned)`** ★ | **`0.3901`** | `0.4002` | `6.554` | **En yüksek CV $R^2$ (birincil + SHAP/What-If omurgası)** |
| **`Multi-Modal Neural Stacking (Transformer + TF-IDF)`** | `0.3887` | **`0.4164`** | **`6.533`** | **En yüksek kör Test $R^2$ ve en düşük Test MAE** |
| `XGBoost (Tuned)` | `0.3679` | `0.3821` | `6.680` | `RandomizedSearchCV` sonrası kazanım |
| `Ridge (Doğrusal Baz)` | `0.3502` | `0.3624` | `6.977` | Güçlü doğrusal referans |
| `XGBoost (Default)` | `0.3481` | `0.3586` | `6.836` | Varsayılan parametreler |
| `RandomForest` | `0.3443` | `0.3712` | `6.800` | Dengeli ağaç topluluğu |
| `HistGradientBoosting (Default)` | `0.3290` | `0.3670` | `6.839` | Optimizasyon öncesi (`+0.0611` tuning kazanımı) |
| `MLPRegressor (Yapay Sinir Ağı)` | `0.3027` | `0.2190` | `7.377` | Tablo verisinde daha yüksek varyans |

### 5.2 Sınıflandırma: 3 Sınıflı Viralite ve İkili Üst %25 ROC (`src/ml/classifier.py`)
`y_train` üçte birlik dilimleriyle (sızıntısız) oluşturulan 3 dengeli sınıf (`Düşük`, `Orta`, `Yüksek`, rastgele şans $= \%33.3$) ve ikili Üst %25 ROC görevi:

| Sınıflandırıcı | 5-Fold CV Macro-F1 ★ | Test Accuracy | Test Macro-F1 | OvR ROC-AUC | İkili ROC-AUC (Üst %25) |
|---|---:|---:|---:|---:|---:|
| **`Transformer-384 + Tabular (Hibrit)`** ★ | **`0.4989`** | `0.4809` | `0.4788` | **`0.6692`** | `0.6775` |
| `LogisticRegression` | `0.4880` | `0.4742` | `0.4700` | `0.6578` | `0.6555` |
| `RandomForestClassifier` | `0.4840` | **`0.4975`** | **`0.4932`** | `0.6603` | `0.6907` |
| `XGBClassifier` | `0.4784` | `0.4792` | `0.4784` | `0.6665` | `0.6753` |
| `KNeighbors (k=15)` | `0.4565` | `0.4060` | `0.4056` | `0.5884` | `0.5734` |
| `Transformer-384 (LogReg)` | `0.4526` | `0.4376` | `0.4383` | `0.6563` | **`0.6951`** |

> **Temel Bulgu:** Örneklem 471'den **3.005 gerçek videoya** büyüdüğünde hem Regresyonda (`Multi-Modal Neural Stacking`) hem 3-Sınıflı Sınıflandırmada (`Transformer-384 + Tabular`) hem de İkili Üst %25 ROC-AUC'de (`Transformer-384`, `0.6951`) **Transformer tabanlı modeller 1. sıraya yerleşmiştir**.

### 5.3 Denetimsiz Öğrenme: K-Means Kümeleme (PCA / Silhouette) ve Apriori
- **K-Means & 2B PCA (`src/mining/clustering.py`):** 3.005 gerçek video üzerinde optimal **`k = 5`** (Silhouette $= 0.2227$, 2B PCA açıklanan varyans $= \%32.67$) bulunmuştur.
- **Apriori Birliktelik Kuralları (`src/mining/association_rules.py`):** 79 sık öğe kümesi incelenmiş; `Aşırı Hashtag (>5) + İdeal Kanca Uzunluğu ⇒ Düşük Viralite` (`Support = 0.132, Confidence = 0.424, Lift = 1.272`) ve `Soru Kancası + İdeal Kanca Uzunluğu ⇒ Düşük Viralite` (`Lift = 1.298`) kuralları gerçek YouTube Shorts verisindeki risk kalıplarını ortaya çıkarmıştır.

---

## 6. Açıklanabilirlik (SHAP) ve Karşı-Olgusal (What-If) Öneriler

$$\hat{y}(x) = \phi_0 + \sum_{j=1}^{M} \phi_j(x)$$

3.005 gerçek YouTube Shorts videosu üzerinde `shap.TreeExplainer` ile en baskın faktörler:
1. **Hashtag Sayısı (`E[|φ|] = 2.93`, Negatif Etki):** Aşırı hashtag kullanımı gerçek veride en güçlü düşüş faktörüdür.
2. **Kategori: Finans & Girişimcilik (`1.55`, Negatif Etki):** Yüksek rekabetli nişlerde ortalama skor daha düşüktür.
3. **Büyük Harf Oranı (`1.19`, Pozitif Etki):** Kontrollü görsel vurgu pozitif katkı sağlamaktadır.
4. **Başlık & Kanca Kelime Sayısı (`0.66` & `0.65`, Negatif Etki):** Kısa, net başlıklar daha iyi performans vermektedir.

Canlı tahminde her kullanıcıya ayrıca **3.005 Gerçek YouTube Shorts içinde Yüzdelik Dilim (Percentile)** ve **Kategori Ortalamasıyla Kıyas** sunulur.

---

## 7. Gerçek vs. Sentetik (Sim-to-Real) Domain Shift Tartışması

| Deneysel Rejim | Eğitim Verisi | Test Verisi | Test $R^2$ | Test MAE |
|---|---|---|---:|---:|
| `Seed → Seed` | Sentetik (3.200) | Sentetik (800) | `0.7884` | `5.12` |
| `Seed → Scraped` (**Sim-to-Real**) | Sentetik (3.200) | Gerçek (3.005) | `-2.7983` | `20.54` |
| `Hybrid → Scraped` | Birleşik (5.604) | Gerçek (601) | `-0.0239` | `10.03` |
| `Scraped → Scraped` (Tekil Ağaç) | Gerçek (2.404) | Gerçek (601) | `0.1212` | `9.39` |
| **`Scraped → Scraped` (Multi-Modal Stacking)** | **Gerçek (2.404)** | **Gerçek (601)** | **`0.1770`** | **`9.08`** |

**Bilimsel Sonuç:** Sentetik verideki yüksek $R^2$ (`0.79`) sentetik kuralları geri öğrenmenin sonucudur ve gerçek veriye aktarılamaz (`MAE = 20.54`). 3.005 gerçek video üzerinde yalnızca yayın öncesi metin ve zamanlama sinyalleriyle (kanal abone sayısı, thumbnail ve video kurgusu olmadan) elde edilen `Multi-Modal Stacking` sonucu (**CV $R^2 = 0.182$, Test $R^2 = 0.177$, MAE $= 9.08$**) gerçek sosyal medya dinamiğini dürüst biçimde yansıtmaktadır.

---

## 8. Sistem Mimarisi, Sınırlılıklar ve Gelecek Çalışmalar

- **4 Kişilik Modüler Mimari:** Veri Mühendisi (`src/scraper/`, `src/database.py`), NLP Mühendisi (`src/nlp/`), ML & XAI Mühendisi (`src/ml/`, `src/mining/`), Dashboard & SaaS Mühendisi (`src/dashboard/`, `src/api/`, `src/reporting/`, `tests/`).
- **Sınırlılıklar:** Yemek (`112`) ve Oyun (`39`) kategorileri diğer 6 kategoriye (`452–499`) göre daha az örneklem içermektedir; ayrıca görsel kapak (thumbnail), video içi ses/kurgu temposu ve kanal abone sayısı yayın öncesi metin modeline dahil değildir.
- **Gelecek Çalışmalar:** Eksik iki kategorinin dengelenmesi, ilk 3 saniyelik video karesinden CLIP/OCR görsel özelliklerinin eklenmesi ve kanal büyüklüğüne göre normalize edilmiş viralite indeksi tanımlanması.

---

## Kaynakça

1. Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions (SHAP)*. NeurIPS.
2. Reimers, N., & Gurevych, I. (2020). *Making Monolingual Sentence Embeddings Multilingual using Knowledge Distillation* (`paraphrase-multilingual-MiniLM-L12-v2`). EMNLP.
3. Agrawal, R., & Srikant, R. (1994). *Fast Algorithms for Mining Association Rules (Apriori)*. VLDB.
4. Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR.
5. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. ACM SIGKDD.
