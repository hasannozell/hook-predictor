"""Merkezi proje yapılandırması, dosya yolları ve sabitler."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

DB_PATH = DATA_DIR / "hookpredictor.db"

# Regresyon & SHAP çıktıları
MODEL_PATH = MODELS_DIR / "best_model.joblib"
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

# Varsayılan YouTube Shorts arama sorguları (herkese açık veri toplama için)
DEFAULT_SEARCH_QUERIES = [
    "yapay zeka tüyoları shorts",
    "girişimcilik tavsiyeleri shorts",
    "verimlilik teknikleri shorts",
    "yazılım öğrenme shorts",
    "kişisel finans shorts",
    "pratik yemek tarifleri shorts",
    "fitness antrenman shorts",
    "teknoloji inceleme shorts",
]
