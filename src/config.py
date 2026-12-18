"""Merkezi proje yapılandırması, dosya yolları ve sabitler."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

DB_PATH = DATA_DIR / "hookpredictor.db"

# Regresyon & SHAP çıktıları
MODEL_PATH = MODELS_DIR / "best_model.joblib"
MULTIMODAL_MODEL_PATH = MODELS_DIR / "multimodal_stack.joblib"
REPORT_PATH = MODELS_DIR / "model_report.json"
SHAP_PLOT_PATH = MODELS_DIR / "shap_summary.png"
SHAP_BEESWARM_PLOT_PATH = MODELS_DIR / "shap_beeswarm.png"
DIAGNOSTICS_PLOT_PATH = MODELS_DIR / "regression_diagnostics.png"
LEARNING_CURVE_PLOT_PATH = MODELS_DIR / "learning_curve.png"

# EDA & Veri Kalitesi çıktıları
EDA_REPORT_PATH = MODELS_DIR / "eda_report.json"
EDA_CORR_PLOT_PATH = MODELS_DIR / "eda_correlation_heatmap.png"
EDA_DIST_PLOT_PATH = MODELS_DIR / "eda_distributions.png"

# Sınıflandırma çıktıları
CLASSIFIER_PATH = MODELS_DIR / "best_classifier.joblib"
CLASSIFICATION_REPORT_PATH = MODELS_DIR / "classification_report.json"
CONFUSION_MATRIX_PLOT_PATH = MODELS_DIR / "confusion_matrix.png"
ROC_CURVE_PLOT_PATH = MODELS_DIR / "roc_curves.png"

# Denetimsiz öğrenme (Kümeleme & Birliktelik Kuralları) çıktıları
KMEANS_PATH = MODELS_DIR / "kmeans_bundle.joblib"
CLUSTERING_REPORT_PATH = MODELS_DIR / "clustering_report.json"
CLUSTERING_PCA_PLOT_PATH = MODELS_DIR / "clustering_pca.png"
CLUSTERING_ELBOW_PLOT_PATH = MODELS_DIR / "clustering_elbow_silhouette.png"
ASSOCIATION_RULES_PATH = MODELS_DIR / "association_rules.json"

# Gerçek (scraped) vs. Sentetik (seed) kıyaslama çıktıları
SOURCE_COMPARISON_REPORT_PATH = MODELS_DIR / "source_comparison.json"
SOURCE_COMPARISON_PLOT_PATH = MODELS_DIR / "source_comparison.png"

# Freemium SaaS kotaları
FREE_DAILY_LIMIT = 3

PLATFORMS = ["YouTube Shorts", "TikTok"]

CATEGORIES = [
    "Teknoloji & Yapay Zeka",
    "Finans & Girişimcilik",
    "Eğitim & Verimlilik",
    "Yaşam Tarzı & Vlog",
    "Eğlence & Mizah",
    "Spor & Sağlık",
    "Yemek & Tarif",
    "Oyun & Espor",
]

# Varsayılan YouTube Shorts arama sorguları (8 kategoriyi dengeli kapsayan 24 sorgu)
DEFAULT_SEARCH_QUERIES = [
    "yapay zeka tüyoları shorts",
    "chatgpt ipuçları shorts",
    "yazılım öğrenme shorts",
    "girişimcilik tavsiyeleri shorts",
    "kişisel finans yatırım shorts",
    "e-ticaret başlangıç shorts",
    "verimlilik teknikleri shorts",
    "hızlı ders çalışma taktikleri shorts",
    "ingilizce öğrenme shorts",
    "günlük vlog rutin shorts",
    "minimalist yaşam shorts",
    "seyahat ipuçları shorts",
    "komik ofis mizah shorts",
    "yazılımcı mizah shorts",
    "üniversite mizah shorts",
    "evde fitness antrenman shorts",
    "sağlıklı beslenme shorts",
    "duruş bozukluğu egzersiz shorts",
    "pratik yemek tarifleri shorts",
    "5 dakikada kahvaltı tarifi shorts",
    "airfryer tarifleri shorts",
    "valorant fps taktikleri shorts",
    "oyun inceleme shorts",
    "teknoloji inceleme shorts",
]

# Genişletilmiş 56 sorguluk havuz (--extended ile 1.000-1.500+ gerçek video toplamak için)
EXTENDED_SEARCH_QUERIES = DEFAULT_SEARCH_QUERIES + [
    # Teknoloji & Yapay Zeka
    "python programlama ipuçları shorts",
    "telefon gizli özellikleri shorts",
    "ücretsiz yapay zeka araçları shorts",
    "bilgisayar hızlandırma shorts",
    # Finans & Girişimcilik
    "pasif gelir fikirleri shorts",
    "freelance para kazanma shorts",
    "borsa yatırım başlangıç shorts",
    "dijital pazarlama tüyoları shorts",
    # Eğitim & Verimlilik
    "odaklanma teknikleri pomodoro shorts",
    "hızlı kitap okuma taktikleri shorts",
    "sınav çalışma motivasyon shorts",
    "not tutma yöntemleri shorts",
    # Yaşam Tarzı & Vlog
    "sabah rutini verimli gün shorts",
    "ev düzenleme fikirleri shorts",
    "istanbul kahve mekanları shorts",
    "bavul hazırlama hileleri shorts",
    # Eğlence & Mizah
    "günlük hayat komik skeç shorts",
    "beklenti vs gerçek komik shorts",
    "müşteri hizmetleri mizah shorts",
    "öğrenci hayatı komik shorts",
    # Spor & Sağlık
    "evde karın kası egzersizi shorts",
    "yağ yakımı kardiyo shorts",
    "sırt ağrısı esneme shorts",
    "proteinli beslenme ipuçları shorts",
    # Yemek & Tarif
    "şekersiz fit tatlı tarifi shorts",
    "tek tavada makarna tarifi shorts",
    "soğuk kahve yapımı shorts",
    "öğrenci yemeği pratik shorts",
    # Oyun & Espor
    "cs2 aim geliştirme shorts",
    "ücretsiz steam oyunları shorts",
    "minecraft gizli taktikler shorts",
    "oyun performans fps artırma shorts",
]

# 8 kategoride toplam 144 düşük çakışmalı sorgu (--massive ile 2.000-3.000+ gerçek video için)
MASSIVE_QUERY_SPECS = [
    # 1. Teknoloji & Yapay Zeka (18 sorgu)
    ("yapay zeka tüyoları shorts", "Teknoloji & Yapay Zeka"),
    ("chatgpt ipuçları shorts", "Teknoloji & Yapay Zeka"),
    ("yazılım öğrenme shorts", "Teknoloji & Yapay Zeka"),
    ("python programlama ipuçları shorts", "Teknoloji & Yapay Zeka"),
    ("telefon gizli özellikleri shorts", "Teknoloji & Yapay Zeka"),
    ("ücretsiz yapay zeka araçları shorts", "Teknoloji & Yapay Zeka"),
    ("bilgisayar hızlandırma shorts", "Teknoloji & Yapay Zeka"),
    ("teknoloji inceleme shorts", "Teknoloji & Yapay Zeka"),
    ("iphone gizli ayarlar shorts", "Teknoloji & Yapay Zeka"),
    ("android bilinmeyen özellikler shorts", "Teknoloji & Yapay Zeka"),
    ("excel kısayolları shorts", "Teknoloji & Yapay Zeka"),
    ("canva tasarım ipuçları shorts", "Teknoloji & Yapay Zeka"),
    ("yapay zeka video yapma shorts", "Teknoloji & Yapay Zeka"),
    ("siber güvenlik ipuçları shorts", "Teknoloji & Yapay Zeka"),
    ("web geliştirme html css shorts", "Teknoloji & Yapay Zeka"),
    ("veri bilimi makine öğrenmesi shorts", "Teknoloji & Yapay Zeka"),
    ("windows 11 gizli özellikler shorts", "Teknoloji & Yapay Zeka"),
    ("ai tools tips shorts", "Teknoloji & Yapay Zeka"),

    # 2. Finans & Girişimcilik (18 sorgu)
    ("girişimcilik tavsiyeleri shorts", "Finans & Girişimcilik"),
    ("kişisel finans yatırım shorts", "Finans & Girişimcilik"),
    ("e-ticaret başlangıç shorts", "Finans & Girişimcilik"),
    ("pasif gelir fikirleri shorts", "Finans & Girişimcilik"),
    ("freelance para kazanma shorts", "Finans & Girişimcilik"),
    ("borsa yatırım başlangıç shorts", "Finans & Girişimcilik"),
    ("dijital pazarlama tüyoları shorts", "Finans & Girişimcilik"),
    ("para biriktirme yöntemleri shorts", "Finans & Girişimcilik"),
    ("kredi kartı finansal okuryazarlık shorts", "Finans & Girişimcilik"),
    ("sosyal medya pazarlama shorts", "Finans & Girişimcilik"),
    ("satış ikna teknikleri shorts", "Finans & Girişimcilik"),
    ("startup iş fikirleri shorts", "Finans & Girişimcilik"),
    ("dropshipping etsy başlangıç shorts", "Finans & Girişimcilik"),
    ("kariyer mülakat tavsiyeleri shorts", "Finans & Girişimcilik"),
    ("cv hazırlama ipuçları shorts", "Finans & Girişimcilik"),
    ("marka büyütme stratejisi shorts", "Finans & Girişimcilik"),
    ("enflasyon yatırım stratejisi shorts", "Finans & Girişimcilik"),
    ("personal finance tips shorts", "Finans & Girişimcilik"),

    # 3. Eğitim & Verimlilik (18 sorgu)
    ("verimlilik teknikleri shorts", "Eğitim & Verimlilik"),
    ("hızlı ders çalışma taktikleri shorts", "Eğitim & Verimlilik"),
    ("ingilizce öğrenme shorts", "Eğitim & Verimlilik"),
    ("odaklanma teknikleri pomodoro shorts", "Eğitim & Verimlilik"),
    ("hızlı kitap okuma taktikleri shorts", "Eğitim & Verimlilik"),
    ("sınav çalışma motivasyon shorts", "Eğitim & Verimlilik"),
    ("not tutma yöntemleri shorts", "Eğitim & Verimlilik"),
    ("hafıza güçlendirme teknikleri shorts", "Eğitim & Verimlilik"),
    ("erteleme alışkanlığını yenme shorts", "Eğitim & Verimlilik"),
    ("ingilizce kelime ezberleme shorts", "Eğitim & Verimlilik"),
    ("matematik pratik çözümler shorts", "Eğitim & Verimlilik"),
    ("tyt ayt çalışma tüyoları shorts", "Eğitim & Verimlilik"),
    ("zaman yönetimi kuralları shorts", "Eğitim & Verimlilik"),
    ("etkili konuşma diksiyon shorts", "Eğitim & Verimlilik"),
    ("psikoloji ilginç bilgiler shorts", "Eğitim & Verimlilik"),
    ("genel kültür şaşırtıcı bilgiler shorts", "Eğitim & Verimlilik"),
    ("tarih ilginç gerçekler shorts", "Eğitim & Verimlilik"),
    ("study productivity hacks shorts", "Eğitim & Verimlilik"),

    # 4. Yaşam Tarzı & Vlog (18 sorgu)
    ("günlük vlog rutin shorts", "Yaşam Tarzı & Vlog"),
    ("minimalist yaşam shorts", "Yaşam Tarzı & Vlog"),
    ("seyahat ipuçları shorts", "Yaşam Tarzı & Vlog"),
    ("sabah rutini verimli gün shorts", "Yaşam Tarzı & Vlog"),
    ("ev düzenleme fikirleri shorts", "Yaşam Tarzı & Vlog"),
    ("istanbul kahve mekanları shorts", "Yaşam Tarzı & Vlog"),
    ("bavul hazırlama hileleri shorts", "Yaşam Tarzı & Vlog"),
    ("uyku kalitesi artırma shorts", "Yaşam Tarzı & Vlog"),
    ("ucuz uçak bileti seyahat shorts", "Yaşam Tarzı & Vlog"),
    ("küçük ev dekorasyon fikirleri shorts", "Yaşam Tarzı & Vlog"),
    ("alışveriş tasarruf tüyoları shorts", "Yaşam Tarzı & Vlog"),
    ("hafta sonu rota önerisi shorts", "Yaşam Tarzı & Vlog"),
    ("kombin giyim stil ipuçları shorts", "Yaşam Tarzı & Vlog"),
    ("cilt bakımı günlük rutin shorts", "Yaşam Tarzı & Vlog"),
    ("pratik temizlik hileleri shorts", "Yaşam Tarzı & Vlog"),
    ("kendi işini kur vlog shorts", "Yaşam Tarzı & Vlog"),
    ("kamp doğa hayatı shorts", "Yaşam Tarzı & Vlog"),
    ("daily routine lifestyle shorts", "Yaşam Tarzı & Vlog"),

    # 5. Eğlence & Mizah (18 sorgu)
    ("komik ofis mizah shorts", "Eğlence & Mizah"),
    ("yazılımcı mizah shorts", "Eğlence & Mizah"),
    ("üniversite mizah shorts", "Eğlence & Mizah"),
    ("günlük hayat komik skeç shorts", "Eğlence & Mizah"),
    ("beklenti vs gerçek komik shorts", "Eğlence & Mizah"),
    ("müşteri hizmetleri mizah shorts", "Eğlence & Mizah"),
    ("öğrenci hayatı komik shorts", "Eğlence & Mizah"),
    ("anne tepkisi komik skeç shorts", "Eğlence & Mizah"),
    ("arkadaş grubu komik shorts", "Eğlence & Mizah"),
    ("pazartesi sendromu mizah shorts", "Eğlence & Mizah"),
    ("sınav haftası komik shorts", "Eğlence & Mizah"),
    ("kedi köpek komik anlar shorts", "Eğlence & Mizah"),
    ("stand up komik kesit shorts", "Eğlence & Mizah"),
    ("sokak röportajı komik shorts", "Eğlence & Mizah"),
    ("dizi film komik sahneler shorts", "Eğlence & Mizah"),
    ("türk aile yapısı mizah shorts", "Eğlence & Mizah"),
    ("esnaf diyalogları komik shorts", "Eğlence & Mizah"),
    ("funny relatable comedy shorts", "Eğlence & Mizah"),

    # 6. Spor & Sağlık (18 sorgu)
    ("evde fitness antrenman shorts", "Spor & Sağlık"),
    ("sağlıklı beslenme shorts", "Spor & Sağlık"),
    ("duruş bozukluğu egzersiz shorts", "Spor & Sağlık"),
    ("evde karın kası egzersizi shorts", "Spor & Sağlık"),
    ("yağ yakımı kardiyo shorts", "Spor & Sağlık"),
    ("sırt ağrısı esneme shorts", "Spor & Sağlık"),
    ("proteinli beslenme ipuçları shorts", "Spor & Sağlık"),
    ("şınac barfiks form hatası shorts", "Spor & Sağlık"),
    ("boyun düzleşmesi egzersiz shorts", "Spor & Sağlık"),
    ("koşu nefes kontrolü shorts", "Spor & Sağlık"),
    ("kas geliştirme gym ipuçları shorts", "Spor & Sağlık"),
    ("kilo verme metabolizma shorts", "Spor & Sağlık"),
    ("sabah esneme mobilite shorts", "Spor & Sağlık"),
    ("futbol teknik antrenman shorts", "Spor & Sağlık"),
    ("basketbol şut tekniği shorts", "Spor & Sağlık"),
    ("su içmenin faydaları sağlık shorts", "Spor & Sağlık"),
    ("pilates evde hareketler shorts", "Spor & Sağlık"),
    ("home workout fitness tips shorts", "Spor & Sağlık"),

    # 7. Yemek & Tarif (26 sorgu)
    ("pratik yemek tarifleri shorts", "Yemek & Tarif"),
    ("5 dakikada kahvaltı tarifi shorts", "Yemek & Tarif"),
    ("airfryer tarifleri shorts", "Yemek & Tarif"),
    ("şekersiz fit tatlı tarifi shorts", "Yemek & Tarif"),
    ("tek tavada makarna tarifi shorts", "Yemek & Tarif"),
    ("soğuk kahve yapımı shorts", "Yemek & Tarif"),
    ("öğrenci yemeği pratik shorts", "Yemek & Tarif"),
    ("çıtır tavuk tarifi shorts", "Yemek & Tarif"),
    ("ev yapımı pizza tarifi shorts", "Yemek & Tarif"),
    ("fırında patates sosu shorts", "Yemek & Tarif"),
    ("pratik çorba tarifleri shorts", "Yemek & Tarif"),
    ("yulaf lapası fit tarif shorts", "Yemek & Tarif"),
    ("tost sandviç efsane tarif shorts", "Yemek & Tarif"),
    ("çikolatalı pratik tatlı shorts", "Yemek & Tarif"),
    ("sokak lezzetleri inceleme shorts", "Yemek & Tarif"),
    ("mutfak hileleri yemek shorts", "Yemek & Tarif"),
    ("et mühürleme steak tarifi shorts", "Yemek & Tarif"),
    ("easy quick recipe food shorts", "Yemek & Tarif"),
    ("ev yapımı burger tarifi shorts", "Yemek & Tarif"),
    ("tavuklu pilav tarifi shorts", "Yemek & Tarif"),
    ("börek poğaça pratik tarif shorts", "Yemek & Tarif"),
    ("menemen yumurta tarifi shorts", "Yemek & Tarif"),
    ("dondurma sütlü tatlı tarifi shorts", "Yemek & Tarif"),
    ("salata sosu pratik tarif shorts", "Yemek & Tarif"),
    ("waffle pankek tarifi shorts", "Yemek & Tarif"),
    ("akşam yemeği hızlı tarif shorts", "Yemek & Tarif"),

    # 8. Oyun & Espor (26 sorgu)
    ("valorant fps taktikleri shorts", "Oyun & Espor"),
    ("oyun inceleme shorts", "Oyun & Espor"),
    ("cs2 aim geliştirme shorts", "Oyun & Espor"),
    ("ücretsiz steam oyunları shorts", "Oyun & Espor"),
    ("minecraft gizli taktikler shorts", "Oyun & Espor"),
    ("oyun performans fps artırma shorts", "Oyun & Espor"),
    ("league of legends taktik shorts", "Oyun & Espor"),
    ("pubg mobile en iyi ayarlar shorts", "Oyun & Espor"),
    ("gta 5 gizli detaylar shorts", "Oyun & Espor"),
    ("ea fc fifa gol taktikleri shorts", "Oyun & Espor"),
    ("brawl stars kupa kasma shorts", "Oyun & Espor"),
    ("playstation 5 oyun önerisi shorts", "Oyun & Espor"),
    ("mobil oyun önerileri shorts", "Oyun & Espor"),
    ("oyun bilgisayarı toplama shorts", "Oyun & Espor"),
    ("espor refleks geliştirme shorts", "Oyun & Espor"),
    ("korku oyunu komik anlar shorts", "Oyun & Espor"),
    ("elden ring souls taktik shorts", "Oyun & Espor"),
    ("gaming tips tricks shorts", "Oyun & Espor"),
    ("fortnite taktik gameplay shorts", "Oyun & Espor"),
    ("roblox türkçe oyun shorts", "Oyun & Espor"),
    ("red dead redemption 2 detay shorts", "Oyun & Espor"),
    ("clash royale deste taktik shorts", "Oyun & Espor"),
    ("valorant en iyi crosshair shorts", "Oyun & Espor"),
    ("steam indirim oyun önerisi shorts", "Oyun & Espor"),
    ("witcher 3 gizli görev shorts", "Oyun & Espor"),
    ("apex legends cod warzone shorts", "Oyun & Espor"),
]
