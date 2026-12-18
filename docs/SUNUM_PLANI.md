# HookPredictor — 4 Kişilik Akademik Sunum Planı (14 Slayt + Jüri Soru-Cevap)

**Tahmini Sunum Süresi:** 12–15 dakika (Kişi başı ~3–3.5 dakika + 90 sn canlı demo)

---

## 1. Kişi — Veri Mühendisi (Slayt 1–4 · ~3.5 dk)

### Slayt 1: Kapak ve Proje Özeti
- **Başlık:** HookPredictor — Sosyal Medya Kanca & Viralite Tahmin Motoru
- **Konuşma Notu:** İçerik üreticilerinin videoyu paylaşmadan önce başlık, ilk cümle (kanca), hashtag ve paylaşım saatini veriye dayalı test etmesini sağlayan, **3.005 gerçek YouTube Shorts videosu** üzerinde eğitilmiş bir Veri Madenciliği ve XAI platformu geliştirdik.

### Slayt 2: Problem Tanımı ve API Kısıtı
- **Vurgu:** Resmi TikTok/YouTube API kotaları ve yayın öncesi karar belirsizliği.
- **Konuşma Notu:** Resmi API kullanmadan herkese açık YouTube Shorts sayfalarından `SeleniumBase` + 4 paralel iş parçacıklı `ytInitialData / ytInitialPlayerResponse` JSON ayrıştırması ile 144 sorguluk gerçek veri madenciliği boru hattı kurduk.

### Slayt 3: 3.005 Gerçek Video Veri Seti ve Doğrulama Politikası
- **Görsel:** `models/eda_distributions.png`
- **Konuşma Notu:** 8 kategoride **3.005 doğrulanmış gerçek YouTube Shorts videosu** (`metrics_verified=1`, ort. izlenme `1.75M`, ort. etkileşim `%2.19`) SQLite'a toplandı. Beğenisi gizli 77 video otomatik olarak eğitim dışı bırakıldı.

### Slayt 4: EDA, Aykırı Değerler ve Veri Sızıntısı Denetimi
- **Görsel:** `models/eda_correlation_heatmap.png`
- **Konuşma Notu:** `1.5×IQR` / `|Z|>3` aykırı değer analizi, Pearson/Spearman korelasyonları ve VIF testi uyguladık. Yayın sonrası hiçbir sütun modele girmedi; `Train (2.404) / Test (601)` ID çakışması 0 ve tüm model seçimleri **5-katlı CV** üzerinden yapıldı.

---

## 2. Kişi — NLP & Ön İşleme Mühendisi (Slayt 5–7 · ~3 dk)

### Slayt 5: Türkçe/İngilizce Ön İşleme ve 36 Kanca Özniteliği
- **Vurgu:** Türkçe `İ/I` dönüşümü, ek duyarlı tetikleyici kök eşleştirme (`hata → hatayı`), soru/sayı/aciliyet kancaları, hashtag bandı (3–5 vs >5) ve sin/cos döngüsel saat kodlaması.

### Slayt 6: Sözlük vs. Çok Dilli Transformer Duygu Analizi (Ana NLP Bulgusu · $n=3.005$)
- **Tablo:**
  - Sözlük Tabanlı (65 kelime): `%11.5` kapsam, $r = 0.0557$ ($p = 0.0023$)
  - **Çok Dilli Transformer (`paraphrase-multilingual-MiniLM-L12-v2`, 384-d):** **`%89.9` kapsam**, **$r = 0.1210$ ($p = 2.87 \times 10^{-11}$)**
- **Konuşma Notu:** 3.005 gerçek videoda çok dilli Transformer modeli sözlük tabanlı yaklaşıma kıyasla **7.8 kat daha fazla videoda** anlamsal duygu yakaladı ve $p = 2.87 \times 10^{-11}$ ile çok daha güçlü istatistiksel anlamlılık üretti.

### Slayt 7: Seyrek TF-IDF (1–2 Gram) + Transformer Anlam Birleşimi
- **Konuşma Notu:** 3.005 gerçek videoda hem kelime/kalıp sinyali (`TF-IDF 1–2g`, meta ağırlık **%32.8**) hem de anlamsal gömme (`Transformer-384`, meta ağırlık **%21.5**) yapısal ağaç modelleriyle birleşerek tekil modellerin hepsini geçti.

---

## 3. Kişi — ML & XAI Mühendisi (Slayt 8–11 · ~4 dk)

### Slayt 8: Gerçek (3.005) vs. Sentetik (4.000) Sim-to-Real Domain Shift Bulgusu ★
- **Görsel:** `models/source_comparison.png`
- **Konuşma Notu:** Sentetik 4.000 videoda $R^2 = 0.79$ kolayca alınsa da bu model 3.005 gerçek YouTube Shorts videosuna aktarıldığında dağılım kayması nedeniyle başarısız oluyor ($R^2 = -2.80$, MAE $= 20.54$). Gerçek veriyle eğitilen **Multi-Modal Neural Stacking** hatayı **MAE $= 9.08$**'e düşürüyor.

### Slayt 9: Regresyon, Kanal Ablasyonu ve `GroupKFold` Şampiyonluğu ★
- **Görseller:** `models/regression_diagnostics.png` ve `models/learning_curve.png`
- **Vurgu:** 2.324 benzersiz kanal üzerinde **kanal sızıntısı korumalı `GroupKFold`** ile:
  - **Ablasyon:** Sadece Kanca (36 öznitelik) CV $R^2 = \mathbf{0.0837}$ → **Kanca + Kanal Geçmişi (41 öznitelik) CV $R^2 = \mathbf{0.3566}$** (**4.3× artış!**).
  - **Nihai Modeller:** `HistGradientBoosting (Tuned)` **CV $R^2 = \mathbf{0.3901}$**, **Test $R^2 = \mathbf{0.4002}$**, **MAE $= \mathbf{6.554}$**; `Multi-Modal Neural Stacking (Transformer + TF-IDF)` **Test $R^2 = \mathbf{0.4164}$**, **MAE $= \mathbf{6.533}$**!

### Slayt 10: Sınıflandırma (6 Model Ailesi) — Transformer + Tabular Şampiyonluğu ★
- **Görseller:** `models/confusion_matrix.png` ve `models/roc_curves.png`
- **Vurgu:** 3 dengeli viralite sınıfında **`Transformer-384 + Tabular (Hibrit)`** **CV Macro-F1 $= 0.4989$** ve **OvR ROC-AUC $= 0.6692$** ile 1. oldu! İkili Üst %25 Yüksek Viralite ROC-AUC'de ise **`Transformer-384 (LogReg)`** **`0.6951`** ile 1. sırayı aldı.

### Slayt 11: SHAP Açıklanabilirlik, K-Means/PCA ve Apriori
- **Görseller:** `models/shap_beeswarm.png` ve `models/clustering_pca.png`
- **Konuşma Notu:** Global SHAP, viralitede **en baskın belirleyicinin kanal abone ölçeği (`5.60` puan, $r=+0.985$)**, ardından kanal geçmiş izlenme/etkileşimi (`1.08` / `0.79`) ve içerik tarafında **aşırı hashtag cezasının (`0.72`, negatif etki)** olduğunu kanıtladı. K-Means/PCA ile `k = 5` Kanca Personası (Silhouette $= 0.2227$), Apriori ile `Aşırı Hashtag (>5) ⇒ Düşük Viralite` (`Lift = 1.272`) kuralı çıkarıldı.

---

## 4. Kişi — Dashboard, API & SaaS Mühendisi (Slayt 12–14 · ~3.5 dk + Canlı Demo)

### Slayt 12: Çift Modlu SaaS Arayüzü (Müşteri + Jüri) ve Freemium Model
- **Vurgu:** Müşterinin gördüğü sade 4 sayfalık SaaS görünümü (`Kanca Analizi` + opsiyonel `Hesap Profili`, `A/B Kanca Testi`, `Toplu Analiz`, `Geçmiş ve Plan`) + sol menü altından tek tıkla açılan **`Akademik / Jüri Modu`** (3 araştırma sayfası), FastAPI REST API ve **9/9 `pytest`** doğrulaması.

### Slayt 13: Canlı Demo (90 Saniye)
1. **Müşteri Görünümü (`Kanca Analizi`):** "Güçlü Taslak" seç + **Hesap Profili**'ne örnek takipçi/izlenme gir → Viralite Skoru + **Kendi Ortalamana Göre Beklenen `%` Değişim** + **Kişiselleştirilmiş İzlenme/Beğeni Aralığı** + Somut Öneriler.
2. **Jüri Görünümü (`Akademik / Jüri Modu` anahtarını aç):** `Akademik: Model Performansı` sayfasında **Sim-to-Real** + **Kanal Ablasyonu (`0.0837 → 0.3566`)** + **Test $R^2 = 0.4164$** tablosunu göster.
3. **Akademik Rapor:** `Akademik: SHAP, Kümeler ve Rapor` sayfasından tek tıkla A4 yazdırılabilir **Tam Akademik Raporu** indir.

### Slayt 14: Sınırlılıklar, Gelecek Çalışmalar ve Teşekkür
- **Konuşma Notu:** 3.005 gerçek videoya ek olarak ileride kanal abone sayısı, kapak görseli (CLIP) ve ilk 3 saniye video içi görsel sinyalleri eklenerek çok-modlu tahmin gücü daha da ileri taşınabilir.

---

## Olası Jüri Soruları ve Hazır Akademik Yanıtlar

1. **Soru: Gerçek 3.005 videoda $R^2 = 0.177$ neden sentetikteki $0.79$'dan düşük?**
   - **Yanıt:** Gerçek YouTube Shorts viralitesinin büyük kısmı kanal abone sayısı, kapak görseli, video kurgusu ve algoritma öneri dinamiğinden kaynaklanır. Biz yalnızca **yayın öncesi metin + hashtag + saat** bilgisini kullanıyoruz. Nitekim 471'den 3.005 gerçek videoya çıkıldığında çok-modlu Transformer + TF-IDF Stacking tekil ağaç modellerini +%34.2 CV $R^2$ ile geçerek gerçek metin sinyalini tutarlı biçimde yakaladığını kanıtladı.
2. **Soru: Büyük veriye geçince ne değişti?**
   - **Yanıt:** 471 videoda tekil ağaç/doğrusal modeller öndeyken, **3.005 gerçek videoda hem Regresyonda (`Multi-Modal Neural Stacking`, CV $R^2 = 0.1817$) hem 3-Sınıflı Sınıflandırmada (`Transformer-384 + Tabular`, CV F1 $= 0.4989$) hem de İkili ROC-AUC'de (`Transformer-384`, `0.6951`) Transformer modelleri 1. sıraya yükseldi.**
3. **Soru: Veri sızıntısını (data leakage) nasıl engellediniz?**
   - **Yanıt:** `src/ml/validation.py` ile otomatik denetim yaptık: yayın sonrası sütunlar 0, `Train (2.404) / Test (601)` ID çakışması 0, tüm TF-IDF/PCA/Scaler/OOF tahminleri yalnızca eğitim katmanında fit ediliyor ve model seçimi test setinden değil 5-katlı CV'den yapılıyor.
