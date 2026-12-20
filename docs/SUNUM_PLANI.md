# HookPredictor — 4 Kişilik Akademik Sunum Planı (14 Slayt + Jüri Soru-Cevap)

**Tahmini Sunum Süresi:** 12–15 dakika (Kişi başı ~3–3.5 dakika + 90 sn canlı demo)
**Canlı Uygulama:** https://hookpredictor.streamlit.app/ · **GitHub:** https://github.com/hasanozell/hookpredictor

---

## 1. Kişi — Veri Mühendisi (Slayt 1–4 · ~3.5 dk)

### Slayt 1: Kapak ve Proje Özeti
- **Başlık:** HookPredictor — Sosyal Medya Kanca & Viralite Tahmin Motoru
- **Konuşma Notu:** İçerik üreticilerinin videoyu paylaşmadan önce başlık, ilk cümle (kanca), hashtag, paylaşım saati ve kanal profilini veriye dayalı test etmesini sağlayan, **8 kategoride tamamen dengelenmiş 3.746 gerçek YouTube Shorts videosu** üzerinde eğitilmiş bir Veri Madenciliği, XAI ve canlı B2B SaaS platformu geliştirdik.

### Slayt 2: Problem Tanımı, API Kısıtı ve Kanal Zenginleştirme
- **Vurgu:** Resmi TikTok/YouTube API kotaları ve yayın öncesi karar belirsizliği.
- **Konuşma Notu:** Resmi API kullanmadan herkese açık YouTube Shorts sayfalarından `SeleniumBase` + 4 paralel iş parçacıklı `ytInitialData / ytInitialPlayerResponse` JSON ayrıştırması ile 144 sorguluk gerçek veri madenciliği boru hattı kurduk. Ek olarak **3.745 / 3.746 (%99.97)** videoyu **2.892 benzersiz YouTube kanalı** üzerinden gerçek abone sayısı (`3.694`) ve aynı videoyu hariç tutan **sızıntısız Leave-One-Out (`1.341`)** kanal geçmişiyle zenginleştirdik.

### Slayt 3: 3.746 Dengeli Gerçek Video Veri Seti ve Doğrulama Politikası
- **Görsel:** `models/eda_distributions.png`
- **Konuşma Notu:** 8 kategorinin tamamı `417–499` video bandında dengelendi (`metrics_verified=1`, ort. izlenme `1.70M`, ort. beğeni `16.978`, ort. etkileşim `%2.20`, ort. viralite `34.63/100`). Beğenisi gizli/eksik videolar otomatik olarak eğitim dışı bırakıldı.

### Slayt 4: EDA, Aykırı Değerler ve Sızıntı Denetimi (`GroupKFold`)
- **Görsel:** `models/eda_correlation_heatmap.png`
- **Konuşma Notu:** `1.5×IQR` / `|Z|>3` aykırı değer analizi, Pearson/Spearman korelasyonları ve VIF testi uyguladık. Aynı kanalın videolarının eğitim ve test setlerine sızmasını engellemek için **`GroupShuffleSplit (2.985 / 761)` + 5-katlı `GroupKFold (channel_id)`** kullandık; hem `video_id` hem `channel_id` çakışması **0**.

---

## 2. Kişi — NLP & Ön İşleme Mühendisi (Slayt 5–7 · ~3 dk)

### Slayt 5: Türkçe/İngilizce Ön İşleme ve 41 Öznitelik
- **Vurgu:** Türkçe `İ/I` dönüşümü, ek duyarlı tetikleyici kök eşleştirme (`hata → hatayı`), soru/sayı/aciliyet kancaları, hashtag bandı (`3–5` vs `>5`), sin/cos döngüsel saat kodlaması ve 5 sızıntısız kanal geçmişi özniteliği.

### Slayt 6: Sözlük vs. Çok Dilli Transformer Duygu Analizi (Ana NLP Bulgusu · $n=3.746$)
- **Tablo:**
  - Sözlük Tabanlı (65 kök): `%12.9` kapsam, $r = 0.0651$ ($p = 6.75 \times 10^{-5}$)
  - **Çok Dilli Transformer (`paraphrase-multilingual-MiniLM-L12-v2`, 384-d):** **`%90.5` kapsam**, **$r = 0.1425$ ($p = 1.89 \times 10^{-18}$)**
- **Konuşma Notu:** 3.746 gerçek videoda çok dilli Transformer modeli sözlük tabanlı yaklaşıma kıyasla **7.0 kat daha fazla videoda** anlamsal duygu yakaladı ve $p = 1.89 \times 10^{-18}$ ile çok daha güçlü istatistiksel anlamlılık üretti.

### Slayt 7: Seyrek TF-IDF (1–2 Gram) + Transformer Anlam Birleşimi
- **Konuşma Notu:** `Multi-Modal Neural Stacking` meta-öğrenicisi 4 dalı optimal ağırlıklarla birleştirdi: **%47.8 HistGBM**, **%27.8 ExtraTrees**, **%13.0 Seyrek TF-IDF (1–2g)** ve **%11.3 Transformer-384**; böylece tüm tekil ağaç ve doğrusal modelleri geçti.

---

## 3. Kişi — ML & XAI Mühendisi (Slayt 8–11 · ~4 dk)

### Slayt 8: Gerçek (3.746) vs. Sentetik (4.000) Sim-to-Real Domain Shift Bulgusu ★
- **Görsel:** `models/source_comparison.png`
- **Konuşma Notu:** Sentetik 4.000 videoda $R^2 = 0.7884$ kolayca alınsa da bu model 3.746 gerçek YouTube Shorts videosuna aktarıldığında dağılım kayması nedeniyle başarısız oluyor ($R^2 = -2.5591$, MAE $= 19.519$, KS testi $p < 0.001$). Gerçek veride eğitilen **Multi-Modal Neural Stacking** hatayı **MAE $= 6.160$** ve **Test $R^2 = 0.5158$** seviyesine indiriyor.

### Slayt 9: Regresyon, Kanal Ablasyonu ve Hata Analizi ★
- **Görseller:** `models/regression_diagnostics.png` ve `models/learning_curve.png`
- **Vurgu:** 2.892 benzersiz kanal üzerinde kanal sızıntısı korumalı **`GroupKFold`** ile:
  - **Ablasyon:** Sadece İçerik & Kanca (36 öz.) CV $R^2 = \mathbf{0.0971}$ → **İçerik + Kanal Geçmişi (41 öz.) CV $R^2 = \mathbf{0.3646}$** (**+$0.2676$ CV $R^2$ / 3.75× artış!**).
  - **Genel Şampiyon:** `Multi-Modal Neural Stacking` — **CV $R^2 = \mathbf{0.3901}$**, **Test $R^2 = \mathbf{0.5158}$**, **MAE $= \mathbf{6.160}$**, **RMSE $= \mathbf{8.694}$**.
  - **Hata Analizi:** Kör test tahminlerinin **`%53.2`'si $\pm 5$ puan**, **`%81.6`'sı $\pm 10$ puan** bandında (`MedAE = 4.71`).

### Slayt 10: Sınıflandırma (6 Model Ailesi · `StratifiedGroupKFold`) ★
- **Görseller:** `models/confusion_matrix.png` ve `models/roc_curves.png`
- **Vurgu:** 3 dengeli viralite sınıfında **`RandomForestClassifier`** **CV Macro-F1 $= 0.6195$**, **Test Doğruluk $= \%65.57$**, **OvR ROC-AUC $= 0.8353$** ile 1. oldu! İkili Üst %25 Yüksek Viralite ROC-AUC'de **`XGBClassifier`** **`0.8660`** (`Doğruluk %82.79`) ile 1. sırayı aldı.

### Slayt 11: SHAP Açıklanabilirlik, K-Means/PCA ve Apriori
- **Görseller:** `models/shap_beeswarm.png` ve `models/clustering_pca.png`
- **Konuşma Notu:** Global SHAP, viralitede en baskın belirleyicilerin **abone ölçeği (`6.08` puan, $r=+0.987$)**, **kanal geçmiş izlenme (`1.24`)**, **aşırı hashtag cezası (`0.87`, $r=-0.469$)** ve **kanal geçmiş etkileşimi (`0.70`, $r=+0.723$)** olduğunu kanıtladı. K-Means/PCA ile `k = 5` Kanca Personası (Silhouette $= 0.2349$), Apriori ile `Soru Kancası + İdeal Uzunluk ⇒ Düşük Viralite` (`Lift = 1.366`) ve `Aşırı Hashtag (>5) ⇒ Düşük Viralite` (`Lift = 1.357`) kuralları çıkarıldı.

---

## 4. Kişi — Dashboard, API & SaaS Mühendisi (Slayt 12–14 · ~3.5 dk + Canlı Demo)

### Slayt 12: Canlı Bulut Yayını, Çift Modlu SaaS Arayüzü ve Kimlik Doğrulama
- **Vurgu:** Streamlit Community Cloud üzerinde 7/24 canlı (`https://hookpredictor.streamlit.app/`), koyu lacivert modern SaaS tasarımı, `PBKDF2-HMAC-SHA256` kullanıcı girişi ve kayıtlı kanal profili, 5 müşteri sayfası (`Ana Sayfa`, `Kanca Analizi` + Tek Tık İyileştirici + Kazanan Kanca Örnekleri, `A/B Kanca Testi`, `Toplu Analiz`, `Geçmiş ve Plan`) + tek tıkla açılan **`Akademik / Jüri Modu`** (3 tam araştırma sayfası), FastAPI REST API ve **10/10 `pytest`** doğrulaması.

### Slayt 13: Canlı Demo (90 Saniye — `https://hookpredictor.streamlit.app/`)
1. **Ana Sayfa & Giriş:** Karşılama sayfasından tek tıkla `Demo Creator` ile giriş yap → kayıtlı kanal profili otomatik yüklensin.
2. **Müşteri Görünümü (`Kanca Analizi`):** "Zayıf Taslak" analiz et → SVG Skor Kadranı + Kategori Yüzdelik Dilimi + Sınıf Olasılık Barı + **Tek Tıkla Taslağı İyileştir** butonuna basıp puan artışını canlı göster.
3. **Jüri Görünümü (`Akademik / Jüri Modu` anahtarını aç):** `Akademik: Model Performansı` sayfasında **Sim-to-Real**, **Kanal Ablasyonu (`0.0971 → 0.3646`)**, **Test $R^2 = 0.5158$** ve **Hata Analizi (`%81.6` $\pm 10$ puan)** panellerini göster.

### Slayt 14: Sınırlılıklar, Gelecek Çalışmalar ve Kaynak Bağlantıları
- **Konuşma Notu:** 3.746 dengeli gerçek videoya ek olarak gelecekte ilk 3 saniyelik video karesinden CLIP/OCR görsel öznitelikleri ve ses temposu analizi eklenerek çok-modlu tahmin gücü görsel-işitsel boyuta taşınabilir.
- **Bağlantılar:** Canlı Uygulama: https://hookpredictor.streamlit.app/ · GitHub: https://github.com/hasanozell/hookpredictor

---

## Olası Jüri Soruları ve Hazır Akademik Yanıtlar

1. **Soru: Kanal geçmişi eklemek veri sızıntısı (data leakage) oluşturmuyor mu?**
   - **Yanıt:** Hayır, iki katmanlı koruma uyguladık: (1) Her videonun kanal ortalaması hesaplanırken **videonun kendisi tamamen dışlandı (Leave-One-Out)**, (2) Eğitim (`2.985`) ve test (`761`) bölmeleri **`GroupShuffleSplit` ve 5-katlı `GroupKFold (channel_id)`** ile ayrıldı; yani testteki hiçbir kanal eğitimde görülmedi.
2. **Soru: Gerçek veride Test $R^2 = 0.5158$ nasıl değerlendirilmeli?**
   - **Yanıt:** Sosyal medya viralitesi; video kurgusu, görsel kapak, ses ve öneri algoritması gibi metin dışı etkenlerden büyük ölçüde etkilenir. Yalnızca yayın öncesi metin + hashtag + saat + sızıntısız kanal profili ile tahminlerin **`%81.6`'sını $\pm 10$ puan** bandında yakalamak (ve 3 sınıflı OvR ROC-AUC'de **`0.8353`**, ikili Üst %25 ROC-AUC'de **`0.8660`** elde etmek) güçlü ve gerçekçi bir genellemedir.
3. **Soru: Neden sentetik veri yerine yalnızca gerçek veriyi üretime aldınız?**
   - **Yanıt:** `source_comparison.py` ile KS & Mann-Whitney U testleri tüm 6 değişkende $p < 0.001$ fark gösterdi; sentetikle eğitilen model gerçek videolarda $R^2 = -2.5591$ (`MAE = 19.52`) ile çöktü. Bu yüzden 4.000 sentetik kayıt yalnızca Sim-to-Real kanıtı olarak tutuldu, canlı model **%100 gerçek 3.746 YouTube Shorts** ile eğitildi.
