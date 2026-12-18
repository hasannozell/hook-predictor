"""HookPredictor — Çift Modlu (Müşteri SaaS + Akademik Jüri) Web Uygulaması (Streamlit).

Varsayılan açılış: Müşteri / İçerik Üreticisi & Ajans görünümü (sade, teknik jargonsuz).
Sol menü altındaki 'Akademik / Jüri Modu' anahtarı açıldığında tüm Veri Madenciliği
(EDA, Regresyon, Sınıflandırma, Sim-to-Real, SHAP, K-Means, Apriori) sayfaları görünür.

Çalıştırma:
    streamlit run src/dashboard/app.py
"""

from __future__ import annotations

from collections import Counter
import html
import importlib
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import src.config as _cfg
if (
    not hasattr(_cfg, "CLUSTERING_ELBOW_PLOT_PATH")
    or not hasattr(_cfg, "SHAP_BEESWARM_PLOT_PATH")
    or not hasattr(_cfg, "SOURCE_COMPARISON_PLOT_PATH")
):
    importlib.reload(_cfg)
for _mod_name, _req_attr in (
    ("src.database", "authenticate_user"),
    ("src.ml.predictor", "HookPredictorEngine"),
    ("src.reporting.report_generator", "build_full_academic_report_html"),
):
    if _mod_name in sys.modules:
        _m = sys.modules[_mod_name]
        if not hasattr(_m, _req_attr) or (
            _mod_name == "src.ml.predictor" and not hasattr(_m.HookPredictorEngine, "get_all_reports")
        ):
            importlib.reload(_m)

from src.config import (
    CATEGORIES,
    CLUSTERING_ELBOW_PLOT_PATH,
    CLUSTERING_PCA_PLOT_PATH,
    CONFUSION_MATRIX_PLOT_PATH,
    DIAGNOSTICS_PLOT_PATH,
    EDA_CORR_PLOT_PATH,
    EDA_DIST_PLOT_PATH,
    LEARNING_CURVE_PLOT_PATH,
    MODEL_PATH,
    PLATFORMS,
    ROC_CURVE_PLOT_PATH,
    SHAP_BEESWARM_PLOT_PATH,
    SHAP_PLOT_PATH,
    SOURCE_COMPARISON_PLOT_PATH,
)
from src.database import (
    authenticate_user,
    consume_quota,
    ensure_demo_user,
    get_connection,
    get_quota_status,
    get_recent_analyses,
    get_video_stats,
    init_db,
    load_videos_df,
    log_analysis,
    register_user,
    set_user_plan,
    update_user_creator_profile,
)
from src.ml.batch_processor import generate_sample_batch_df, score_batch_dataframe
from src.ml.predictor import get_engine
from src.ml.source_comparison import run_source_comparison
from src.nlp.feature_extractor import build_feature_matrix
from src.nlp.sentiment import analyze_sentiment
from src.nlp.text_cleaner import TURKISH_STOPWORDS, clean_text
from src.reporting.report_generator import (
    build_full_academic_report_html,
    build_single_analysis_html,
)
from src.scraper.importer import generate_scraped_import_template_df, import_scraped_csv_df

st.set_page_config(
    page_title="HookPredictor | Kısa Video Viralite ve Kanca Analizi",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Modern Gece Laciverti + Elektrik Mavi / Mor / Zümrüt SaaS Teması (#060B17 / #0D1526 / #3B82F6 / #8B5CF6 / #10B981)
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        color: #E2E8F0;
    }
    .stApp {
        background-color: #060B17;
        background-image:
            radial-gradient(ellipse 65% 45% at 15% -5%, rgba(139, 92, 246, 0.14) 0%, transparent 65%),
            radial-gradient(ellipse 55% 40% at 88% 4%, rgba(59, 130, 246, 0.13) 0%, transparent 60%);
    }
    .block-container {
        padding-top: 3.6rem !important;
        padding-bottom: 2.8rem !important;
        padding-left: 2.2rem !important;
        padding-right: 2.2rem !important;
        max-width: 1240px !important;
    }
    header[data-testid="stHeader"] {
        background: rgba(6, 11, 23, 0.75) !important;
        backdrop-filter: blur(8px);
    }
    /* Streamlit Deploy butonu ve alt marka izlerini gizle (sidebar aç/kapa düğmesi korunur) */
    #MainMenu,
    footer,
    .stDeployButton,
    [data-testid="stAppDeployButton"],
    [data-testid="stStatusWidget"] {
        visibility: hidden !important;
        display: none !important;
    }
    section[data-testid="stSidebar"] {
        background-color: #091020;
        border-right: 1px solid #1B2840;
    }
    h1, h2, h3, h4, h5 {
        color: #F8FAFC !important;
        font-weight: 700 !important;
        letter-spacing: -0.015em;
    }
    p, li, span, label { color: #CBD5E1; }

    /* Sidebar Navigasyon Radio Pill Görünümü */
    section[data-testid="stSidebar"] div[role="radiogroup"] > label {
        padding: 0.54rem 0.78rem !important;
        border-radius: 9px !important;
        margin-bottom: 0.24rem !important;
        border: 1px solid transparent !important;
        transition: all 0.15s ease;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
        background-color: rgba(59, 130, 246, 0.08) !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
        background: linear-gradient(90deg, rgba(139, 92, 246, 0.18) 0%, rgba(59, 130, 246, 0.14) 100%) !important;
        border-color: rgba(139, 92, 246, 0.42) !important;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {
        color: #FFFFFF !important;
        font-weight: 600 !important;
    }

    /* Kartlar ve Formlar (Koyu Lacivert Yüzey + Keskin Çerçeve) */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #0D1526 !important;
        border: 1px solid #1D2C46 !important;
        border-radius: 12px !important;
        padding: 1.1rem 1.3rem !important;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.28) !important;
    }
    div[class*="st-key-card_"] {
        background-color: #0D1526 !important;
        border-radius: 12px !important;
    }
    div[class*="st-key-card_optimizer"] {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.11) 0%, #0D1526 68%) !important;
        border: 1px solid rgba(16, 185, 129, 0.35) !important;
        border-left: 4px solid #10B981 !important;
    }
    div[data-testid="stForm"] {
        background-color: #0D1526 !important;
        border: 1px solid #1D2C46 !important;
        border-radius: 12px !important;
        padding: 1.4rem 1.55rem !important;
        box-shadow: 0 8px 28px rgba(0, 0, 0, 0.32) !important;
    }

    /* Form Elemanlari: Koyu Zemin + Parlak Kontrast */
    [data-testid="stWidgetLabel"] p {
        font-size: 0.83rem !important;
        font-weight: 600 !important;
        color: #E2E8F0 !important;
        margin-bottom: 0.2rem !important;
    }
    div[data-baseweb="input"],
    div[data-baseweb="textarea"] {
        background-color: #070D1A !important;
        border: 1px solid #24344F !important;
        border-radius: 8px !important;
        box-shadow: none !important;
        transition: border-color 0.15s ease, box-shadow 0.15s ease;
    }
    div[data-baseweb="base-input"] {
        background-color: transparent !important;
        border: none !important;
        box-shadow: none !important;
    }
    div[data-baseweb="input"]:hover,
    div[data-baseweb="textarea"]:hover {
        border-color: #3B82F6 !important;
    }
    div[data-baseweb="input"]:focus-within,
    div[data-baseweb="textarea"]:focus-within {
        background-color: #091122 !important;
        border-color: #60A5FA !important;
        box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.22) !important;
    }
    div[data-baseweb="input"] input,
    div[data-baseweb="textarea"] textarea {
        background-color: transparent !important;
        color: #F8FAFC !important;
        font-size: 0.9rem !important;
    }
    div[data-baseweb="select"] > div {
        background-color: #070D1A !important;
        border: 1px solid #24344F !important;
        border-radius: 8px !important;
        color: #F8FAFC !important;
        min-height: 2.55rem !important;
        transition: border-color 0.15s ease, box-shadow 0.15s ease;
    }
    div[data-baseweb="select"] > div:hover {
        border-color: #3B82F6 !important;
    }
    div[data-baseweb="select"] > div:focus-within {
        border-color: #60A5FA !important;
        box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.22) !important;
    }

    /* Expander */
    details[data-testid="stExpander"] {
        background-color: #091020 !important;
        border: 1px solid #1D2C46 !important;
        border-radius: 9px !important;
    }

    /* Butonlar */
    .stButton > button[kind="secondary"],
    .stDownloadButton > button {
        background-color: #111C33 !important;
        color: #E2E8F0 !important;
        border: 1px solid #283B5E !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        font-size: 0.84rem !important;
        transition: all 0.15s ease !important;
    }
    .stButton > button[kind="secondary"]:hover,
    .stDownloadButton > button:hover {
        background-color: #182746 !important;
        border-color: #60A5FA !important;
        color: #FFFFFF !important;
    }
    .stButton > button[kind="primary"],
    .stFormSubmitButton > button {
        background: linear-gradient(135deg, #2563EB 0%, #3B82F6 55%, #6366F1 100%) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        font-size: 0.91rem !important;
        min-height: 2.75rem !important;
        box-shadow: 0 4px 16px rgba(59, 130, 246, 0.35) !important;
        transition: all 0.16s ease !important;
    }
    .stButton > button[kind="primary"]:hover,
    .stFormSubmitButton > button:hover {
        background: linear-gradient(135deg, #3B82F6 0%, #60A5FA 55%, #818CF8 100%) !important;
        box-shadow: 0 6px 22px rgba(59, 130, 246, 0.48) !important;
        transform: translateY(-1px);
    }

    /* Üst Hero Banner (Referans Görsel Stili: Breadcrumb + Mor İkon & Rozet + Büyük Beyaz Başlık) */
    .hero-banner {
        background: linear-gradient(135deg, #0A1123 0%, #0E1933 60%, #131E3E 100%);
        border: 1px solid #1E2E4D;
        border-radius: 14px;
        padding: 1.55rem 1.85rem;
        margin-bottom: 1.15rem;
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.36);
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 1.4rem;
        flex-wrap: wrap;
        position: relative;
        overflow: hidden;
    }
    .hero-banner::before {
        content: "";
        position: absolute;
        top: -55%;
        left: -6%;
        width: 300px;
        height: 300px;
        background: radial-gradient(circle, rgba(139, 92, 246, 0.18) 0%, transparent 68%);
        pointer-events: none;
    }
    .hero-banner::after {
        content: "";
        position: absolute;
        bottom: -55%;
        right: -5%;
        width: 280px;
        height: 280px;
        background: radial-gradient(circle, rgba(59, 130, 246, 0.18) 0%, transparent 68%);
        pointer-events: none;
    }
    .hero-crumb {
        font-size: 0.76rem;
        color: #64748B;
        margin-bottom: 0.7rem;
        letter-spacing: 0.01em;
    }
    .hero-crumb strong { color: #E2E8F0; font-weight: 600; }
    .hero-badge-row {
        display: flex;
        align-items: center;
        gap: 0.6rem;
        margin-bottom: 0.65rem;
    }
    .hero-icon-tile {
        width: 34px;
        height: 34px;
        border-radius: 9px;
        background: rgba(139, 92, 246, 0.16);
        border: 1px solid rgba(139, 92, 246, 0.40);
        display: inline-flex;
        align-items: center;
        justify-content: center;
        box-shadow: 0 0 14px rgba(139, 92, 246, 0.22);
    }
    .hero-tag-pill {
        background: rgba(139, 92, 246, 0.15);
        border: 1px solid rgba(167, 139, 250, 0.38);
        color: #C4B5FD;
        font-size: 0.75rem;
        font-weight: 600;
        padding: 0.24rem 0.72rem;
        border-radius: 999px;
    }
    .hero-title {
        font-size: 1.72rem;
        font-weight: 800;
        color: #FFFFFF;
        margin: 0 0 0.38rem 0;
        line-height: 1.2;
        letter-spacing: -0.025em;
    }
    .hero-desc {
        font-size: 0.9rem;
        color: #94A3B8;
        margin: 0;
        line-height: 1.55;
        max-width: 680px;
    }
    .hero-pills {
        display: flex;
        gap: 0.6rem;
        flex-wrap: wrap;
        z-index: 1;
    }
    .hero-pill {
        background: rgba(15, 23, 42, 0.65);
        border: 1px solid rgba(96, 165, 250, 0.28);
        border-radius: 10px;
        padding: 0.5rem 0.85rem;
        color: #94A3B8;
        font-size: 0.75rem;
        line-height: 1.35;
    }
    .hero-pill strong {
        display: block;
        font-family: 'JetBrains Mono', Consolas, monospace;
        font-size: 0.96rem;
        color: #F8FAFC;
    }

    /* Özellik Önizleme Kartları */
    .feature-preview {
        background: #0D1526;
        border: 1px solid #1D2C46;
        border-radius: 12px;
        padding: 1.2rem 1.25rem;
        height: 100%;
        box-shadow: 0 4px 18px rgba(0, 0, 0, 0.24);
        transition: transform 0.16s ease, border-color 0.16s ease, box-shadow 0.16s ease;
    }
    .feature-preview:hover {
        transform: translateY(-2px);
        border-color: rgba(139, 92, 246, 0.48);
        box-shadow: 0 8px 26px rgba(59, 130, 246, 0.12);
    }
    .icon-badge {
        width: 40px;
        height: 40px;
        border-radius: 10px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        margin-bottom: 0.7rem;
    }
    .feature-preview-title {
        font-size: 0.96rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-bottom: 0.35rem;
    }
    .feature-preview-desc {
        font-size: 0.82rem;
        color: #94A3B8;
        line-height: 1.52;
        margin: 0;
    }
    .form-hint {
        font-size: 0.8rem;
        color: #94A3B8;
        line-height: 1.45;
        padding-top: 0.35rem;
    }

    /* Skor Gösterge (Gauge) & KPI Kartları */
    .gauge-card {
        background: linear-gradient(160deg, #101B33 0%, #0A1122 100%);
        border: 1px solid #223556;
        border-radius: 12px;
        padding: 1.2rem 1.25rem;
        box-shadow: 0 6px 24px rgba(0, 0, 0, 0.32);
        text-align: center;
        height: 100%;
    }
    .tier-pill {
        display: inline-block;
        font-size: 0.75rem;
        font-weight: 700;
        padding: 0.25rem 0.72rem;
        border-radius: 999px;
        margin-top: 0.4rem;
    }
    .metric-box {
        background: #0D1526;
        border: 1px solid #1D2C46;
        border-radius: 11px;
        padding: 0.98rem 1.12rem;
        height: 100%;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.24);
        transition: border-color 0.15s ease;
    }
    .metric-box:hover { border-color: #334E7A; }
    .metric-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.32rem;
    }
    .metric-label {
        font-size: 0.72rem;
        font-weight: 700;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    .metric-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        box-shadow: 0 0 8px currentColor;
    }
    .metric-value {
        font-family: 'JetBrains Mono', Consolas, monospace;
        font-variant-numeric: tabular-nums;
        font-size: 1.46rem;
        font-weight: 700;
        color: #FFFFFF;
        line-height: 1.2;
    }
    .metric-sub {
        font-size: 0.77rem;
        color: #94A3B8;
        margin-top: 0.3rem;
    }

    /* Dilim ve Olasılık Çubukları */
    .bar-wrap {
        background: #0D1526;
        border: 1px solid #1D2C46;
        border-radius: 10px;
        padding: 0.88rem 1.08rem;
        margin-top: 0.6rem;
    }
    .bar-header {
        display: flex;
        justify-content: space-between;
        font-size: 0.79rem;
        color: #CBD5E1;
        margin-bottom: 0.45rem;
    }
    .pct-track {
        position: relative;
        height: 10px;
        border-radius: 999px;
        background: linear-gradient(90deg, #1E293B 0%, #3B82F6 55%, #10B981 100%);
        margin: 0.38rem 0;
    }
    .pct-marker {
        position: absolute;
        top: -4px;
        width: 18px;
        height: 18px;
        border-radius: 50%;
        background: #FFFFFF;
        border: 3px solid #3B82F6;
        box-shadow: 0 0 10px rgba(59, 130, 246, 0.7);
        transform: translateX(-50%);
    }
    .prob-track {
        display: flex;
        height: 10px;
        border-radius: 999px;
        overflow: hidden;
        background: #1E293B;
        margin: 0.38rem 0 0.45rem 0;
    }

    /* Bilgi, Başarı ve Öneri Kartları */
    .info-strip {
        background: rgba(59, 130, 246, 0.09);
        border: 1px solid rgba(59, 130, 246, 0.28);
        border-left: 4px solid #3B82F6;
        border-radius: 9px;
        padding: 0.7rem 1rem;
        margin: 0.55rem 0 0.85rem 0;
        font-size: 0.84rem;
        color: #CBD5E1;
        line-height: 1.5;
    }
    .info-strip strong { color: #FFFFFF; }
    .status-real {
        background: rgba(16, 185, 129, 0.10);
        border: 1px solid rgba(16, 185, 129, 0.32);
        border-left: 4px solid #10B981;
        border-radius: 9px;
        padding: 0.68rem 1rem;
        margin-bottom: 0.9rem;
        font-size: 0.84rem;
        color: #A7F3D0;
        line-height: 1.5;
    }
    .status-real strong { color: #ECFDF5; }
    .status-real code {
        background: rgba(16, 185, 129, 0.18);
        color: #6EE7B7;
        padding: 0.1rem 0.35rem;
        border-radius: 4px;
    }
    .rec-item {
        background: #0D1526;
        border: 1px solid #1D2C46;
        border-left: 4px solid #3B82F6;
        border-radius: 10px;
        padding: 0.88rem 1.05rem;
        margin-bottom: 0.68rem;
        box-shadow: 0 3px 14px rgba(0, 0, 0, 0.22);
        transition: transform 0.14s ease, border-color 0.14s ease;
    }
    .rec-item:hover {
        transform: translateY(-1px);
        border-color: #334E7A;
    }
    .rec-item-high { border-left-color: #F59E0B; }
    .rec-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 0.5rem;
        margin-bottom: 0.3rem;
    }
    .rec-title { font-size: 0.89rem; font-weight: 700; color: #F8FAFC; }
    .rec-badge {
        font-family: 'JetBrains Mono', Consolas, monospace;
        font-size: 0.72rem;
        font-weight: 700;
        color: #6EE7B7;
        background: rgba(16, 185, 129, 0.15);
        border: 1px solid rgba(16, 185, 129, 0.35);
        border-radius: 999px;
        padding: 0.14rem 0.54rem;
        white-space: nowrap;
    }
    .rec-desc { font-size: 0.82rem; color: #94A3B8; margin-bottom: 0.42rem; line-height: 1.5; }
    .rec-fix {
        font-family: 'JetBrains Mono', Consolas, monospace;
        font-size: 0.76rem;
        color: #E2E8F0;
        background: #070D1A;
        border: 1px solid #223452;
        border-radius: 7px;
        padding: 0.38rem 0.65rem;
    }

    /* Kazanan Kancalar Satırı */
    .hook-rank {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 26px;
        height: 26px;
        border-radius: 50%;
        background: rgba(139, 92, 246, 0.18);
        border: 1px solid rgba(139, 92, 246, 0.40);
        color: #C4B5FD;
        font-family: 'JetBrains Mono', Consolas, monospace;
        font-size: 0.75rem;
        font-weight: 700;
        margin-right: 0.5rem;
        flex-shrink: 0;
    }
    .score-pill {
        display: inline-block;
        background: rgba(16, 185, 129, 0.16);
        color: #6EE7B7;
        border: 1px solid rgba(16, 185, 129, 0.38);
        border-radius: 999px;
        padding: 0.14rem 0.54rem;
        font-family: 'JetBrains Mono', Consolas, monospace;
        font-size: 0.75rem;
        font-weight: 700;
    }
    .word-chip {
        display: inline-block;
        background: rgba(139, 92, 246, 0.14);
        border: 1px solid rgba(139, 92, 246, 0.34);
        color: #DDD6FE;
        border-radius: 999px;
        padding: 0.14rem 0.56rem;
        margin: 0.16rem 0.28rem 0.16rem 0;
        font-size: 0.75rem;
        font-weight: 600;
    }

    /* Plan Kartları */
    .plan-card {
        background: #0D1526;
        border: 1px solid #1D2C46;
        border-radius: 12px;
        padding: 1.4rem 1.45rem;
        height: 100%;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.28);
    }
    .plan-card-pro {
        border: 1.5px solid #3B82F6;
        border-top: 4px solid #8B5CF6;
        background: linear-gradient(170deg, #131F3D 0%, #0D1526 55%);
        box-shadow: 0 10px 30px rgba(59, 130, 246, 0.18);
    }
    .plan-tag {
        display: inline-block;
        background: linear-gradient(135deg, #8B5CF6 0%, #3B82F6 100%);
        color: #FFFFFF;
        font-size: 0.69rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        float: right;
    }
    .plan-price {
        font-family: 'JetBrains Mono', Consolas, monospace;
        font-size: 1.7rem;
        font-weight: 700;
        color: #FFFFFF;
        margin: 0.35rem 0 0.75rem 0;
    }

    /* Sidebar Marka Başlığı */
    .brand-box {
        display: flex;
        align-items: center;
        gap: 0.7rem;
        padding: 0.35rem 0.2rem 0.8rem 0.2rem;
        border-bottom: 1px solid #1B2840;
        margin-bottom: 0.8rem;
    }
    .brand-logo {
        width: 38px;
        height: 38px;
        border-radius: 10px;
        background: linear-gradient(135deg, #8B5CF6 0%, #3B82F6 100%);
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
        box-shadow: 0 4px 14px rgba(139, 92, 246, 0.38);
    }
    .nav-brand { font-size: 1.1rem; font-weight: 800; color: #FFFFFF; line-height: 1.15; letter-spacing: -0.02em; }
    .nav-subtitle { font-size: 0.73rem; color: #94A3B8; margin-top: 0.1rem; }
    .side-card {
        background: #0F192E;
        border: 1px solid #1E2E4D;
        border-radius: 9px;
        padding: 0.75rem 0.88rem;
        font-size: 0.8rem;
        color: #CBD5E1;
        line-height: 1.5;
    }
    .side-card strong { color: #FFFFFF; }
    .side-card code {
        background: rgba(59, 130, 246, 0.18);
        color: #93C5FD;
        padding: 0.08rem 0.3rem;
        border-radius: 4px;
    }

    /* Sekmeler */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.35rem;
        border-bottom: 1px solid #1D2C46;
    }
    .stTabs [data-baseweb="tab"] {
        font-size: 0.85rem;
        font-weight: 600;
        color: #94A3B8;
        padding: 0.52rem 1rem;
        border-radius: 8px 8px 0 0;
    }
    .stTabs [aria-selected="true"] {
        color: #FFFFFF !important;
        background: #0D1526 !important;
        border: 1px solid #2A3F66 !important;
        border-bottom: 2px solid #3B82F6 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

COLOR_NAVY = "#8B5CF6"
COLOR_BLUE = "#3B82F6"
COLOR_GREEN = "#10B981"
COLOR_ORANGE = "#F59E0B"
COLOR_SLATE = "#94A3B8"

CUSTOMER_PAGES = [
    "Ana Sayfa",
    "Kanca Analizi",
    "A/B Kanca Testi",
    "Toplu Analiz (Ajans)",
    "Geçmiş ve Plan",
]

ACADEMIC_PAGES = [
    "Akademik: Veri Seti ve NLP",
    "Akademik: Model Performansı",
    "Akademik: SHAP, Kümeler ve Rapor",
]


def _altair_theme(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure(background="#0D1526")
        .configure_view(stroke="#1D2C46", strokeWidth=0.9, fill="#0D1526")
        .configure_axis(
            labelColor="#CBD5E1",
            titleColor="#F8FAFC",
            gridColor="#1E293B",
            gridDash=[2, 2],
            domainColor="#334155",
            tickColor="#475569",
            labelFont="Inter, sans-serif",
            titleFont="Inter, sans-serif",
            labelFontSize=11,
            titleFontSize=11.5,
        )
        .configure_legend(labelColor="#CBD5E1", titleColor="#F8FAFC", labelFont="Inter, sans-serif")
    )


def _go_home_cb() -> None:
    st.session_state["show_auth_view"] = False
    st.session_state["nav_page"] = CUSTOMER_PAGES[0]


def _go_page_cb(page_name: str) -> None:
    st.session_state["show_auth_view"] = False
    st.session_state["nav_page"] = page_name


def _open_register_cb() -> None:
    st.session_state["show_auth_view"] = True


def _page_header(
    title: str,
    desc: str,
    eyebrow: str = "Ücretsiz Araç",
    pills: list[tuple[str, str]] | None = None,
    crumb: str | None = None,
    show_back: bool = True,
) -> None:
    if show_back:
        bc_l, _ = st.columns([0.24, 0.76])
        bc_l.button(
            "← Ana Sayfaya Dön",
            key=f"btn_back_{abs(hash((title, crumb or ''))) % 100000}",
            on_click=_go_home_cb,
            width="stretch",
        )
    pills_html = ""
    if pills:
        inner = "".join(
            f'<div class="hero-pill"><strong>{html.escape(val)}</strong>{html.escape(lbl)}</div>'
            for val, lbl in pills
        )
        pills_html = f'<div class="hero-pills">{inner}</div>'
    crumb_text = crumb or title
    st.markdown(
        f"""
        <div class="hero-banner">
            <div style="z-index:1;">
                <div class="hero-crumb">HookPredictor &nbsp;›&nbsp; <strong>{html.escape(crumb_text)}</strong></div>
                <div class="hero-badge-row">
                    <span class="hero-icon-tile">
                        <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="#C4B5FD" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                            <polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"></polygon>
                        </svg>
                    </span>
                    <span class="hero-tag-pill">{html.escape(eyebrow)}</span>
                </div>
                <div class="hero-title">{html.escape(title)}</div>
                <p class="hero-desc">{html.escape(desc)}</p>
            </div>
            {pills_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _metric_card(col, label: str, value: str, sub: str = "", accent: str = COLOR_BLUE) -> None:
    col.markdown(
        f"""
        <div class="metric-box" style="border-top: 3px solid {accent};">
            <div class="metric-top">
                <span class="metric-label">{html.escape(label)}</span>
                <span class="metric-dot" style="background:{accent};color:{accent};"></span>
            </div>
            <div class="metric-value">{html.escape(str(value))}</div>
            <div class="metric-sub">{html.escape(sub)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _score_gauge_html(score: float, tier_label: str, tier_color: str, sub_text: str) -> str:
    """0-100 arası viralite skoru için koyu tema uyumlu dairesel SVG gösterge (gauge) üretir."""
    pct = max(0.0, min(100.0, float(score)))
    # Koyu zeminde yüksek parlaklık için renk eşlemesi
    bright_color = (
        "#10B981" if score >= 75 else ("#3B82F6" if score >= 55 else ("#F59E0B" if score >= 38 else "#F97316"))
    )
    tint_bg = (
        "rgba(16, 185, 129, 0.16)"
        if score >= 75
        else ("rgba(59, 130, 246, 0.18)" if score >= 55 else "rgba(245, 158, 11, 0.16)")
    )
    radius = 52
    circ = 2.0 * 3.14159265 * radius
    offset = circ * (1.0 - pct / 100.0)
    return f"""
    <div class="gauge-card">
        <div style="font-size:0.72rem;font-weight:700;color:#94A3B8;text-transform:uppercase;letter-spacing:0.06em;margin-bottom:0.35rem;">
            Viralite Skoru
        </div>
        <svg viewBox="0 0 132 132" width="138" height="138" style="display:block;margin:0 auto;">
            <circle cx="66" cy="66" r="{radius}" fill="none" stroke="#1E293B" stroke-width="11" />
            <circle cx="66" cy="66" r="{radius}" fill="none" stroke="{bright_color}" stroke-width="11"
                stroke-linecap="round"
                stroke-dasharray="{circ:.2f}" stroke-dashoffset="{offset:.2f}"
                transform="rotate(-90 66 66)" />
            <text x="66" y="64" text-anchor="middle" font-family="JetBrains Mono, monospace"
                font-size="25" font-weight="700" fill="#FFFFFF">{score:.1f}</text>
            <text x="66" y="83" text-anchor="middle" font-family="Inter, sans-serif"
                font-size="11" font-weight="600" fill="#94A3B8">/ 100 PUAN</text>
        </svg>
        <div class="tier-pill" style="background:{tint_bg};color:{bright_color};border:1px solid {bright_color}55;">
            {html.escape(tier_label)}
        </div>
        <div style="font-size:0.77rem;color:#94A3B8;margin-top:0.45rem;">{html.escape(sub_text)}</div>
    </div>
    """


def _percentile_and_class_bars_html(bench: dict, cls_info: dict | None) -> str:
    """Kategori yüzdelik dilim konum çubuğu ve 3 sınıflı olasılık dağılım çubuğu üretir."""
    blocks = []
    if bench.get("reference_n", 0) > 0:
        pos = max(3.0, min(97.0, float(bench.get("percentile_rank", 50.0))))
        blocks.append(
            f"""
            <div class="bar-wrap">
                <div class="bar-header">
                    <span><strong style="color:#F8FAFC;">Kategori İçi Konumun</strong></span>
                    <span style="font-family:JetBrains Mono,monospace;font-weight:700;color:#60A5FA;">
                        Üst %{bench['top_percent']:.0f} Dilim
                    </span>
                </div>
                <div class="pct-track">
                    <div class="pct-marker" style="left:{pos:.1f}%;"></div>
                </div>
                <div style="display:flex;justify-content:space-between;font-size:0.72rem;color:#94A3B8;">
                    <span>Alt Dilim</span>
                    <span>Kategori Ort: {bench['category_avg_score']:.1f} ({bench['delta_vs_category']:+.1f})</span>
                    <span>Üst %10 Viral</span>
                </div>
            </div>
            """
        )

    if cls_info and cls_info.get("probabilities"):
        probs = cls_info["probabilities"]
        p_low = round(float(probs.get("Düşük Viralite", 0.0)) * 100.0, 1)
        p_mid = round(float(probs.get("Orta Viralite", 0.0)) * 100.0, 1)
        p_hi = round(float(probs.get("Yüksek Viralite", 0.0)) * 100.0, 1)
        blocks.append(
            f"""
            <div class="bar-wrap">
                <div class="bar-header">
                    <span><strong style="color:#F8FAFC;">Performans Sınıfı Olasılıkları</strong></span>
                    <span style="font-family:JetBrains Mono,monospace;font-weight:700;color:#34D399;">
                        {html.escape(str(cls_info['predicted_class']))} (%{cls_info['confidence'] * 100:.0f})
                    </span>
                </div>
                <div class="prob-track">
                    <div style="width:{p_low}%;background:#F59E0B;"></div>
                    <div style="width:{p_mid}%;background:#3B82F6;"></div>
                    <div style="width:{p_hi}%;background:#10B981;"></div>
                </div>
                <div style="display:flex;justify-content:space-between;font-size:0.73rem;color:#CBD5E1;">
                    <span><span style="color:#F59E0B;font-weight:700;">●</span> Düşük %{p_low:.0f}</span>
                    <span><span style="color:#60A5FA;font-weight:700;">●</span> Orta %{p_mid:.0f}</span>
                    <span><span style="color:#34D399;font-weight:700;">●</span> Yüksek %{p_hi:.0f}</span>
                </div>
            </div>
            """
        )
    return "".join(blocks)


def _format_num(n: float | int) -> str:
    n = int(round(n))
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}B"
    return str(n)


def _apply_preset(kind: str) -> None:
    presets = {
        "weak": {
            "draft_title": "Yapay Zeka Aracı İncelemesi",
            "draft_hook": "Bugün sizlerle yeni bir yapay zeka aracını inceleyeceğiz ve genel özelliklerine bakacağız.",
            "draft_hashtags": "#yapayzeka #teknoloji #ai #yazılım #shorts #keşfet #trend #viral",
            "draft_hour": 4,
            "draft_platform": "YouTube Shorts",
            "draft_category": "Teknoloji & Yapay Zeka",
        },
        "medium": {
            "draft_title": "5 Dakikada Odaklanma Rutini",
            "draft_hook": "Ders çalışırken odaklanmakta zorlanıyorsan bu 3 adımı mutlaka dene.",
            "draft_hashtags": "#verimlilik #odaklanma #shorts #eğitim",
            "draft_hour": 14,
            "draft_platform": "YouTube Shorts",
            "draft_category": "Eğitim & Verimlilik",
        },
        "strong": {
            "draft_title": "Pizza Fries Tarifi — 5 Dakikada Hazır",
            "draft_hook": "Sakın bunu yapma! 5 dakikada çıtır tarifi %90 kişi yanlış yapıyor, biliyor muydun?",
            "draft_hashtags": "#yemek #tarif #shorts #pratiktarif",
            "draft_hour": 20,
            "draft_platform": "YouTube Shorts",
            "draft_category": "Yemek & Tarif",
        },
    }
    for k, v in presets[kind].items():
        st.session_state[k] = v


@st.cache_resource
def load_predictor(_cache_version: str = "opt_v3"):
    return get_engine(force_reload=True)


@st.cache_data(ttl=120)
def load_active_dataset(active_source: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    src_arg = None if active_source == "all" else active_source
    raw_df = load_videos_df(source=src_arg, verified_only=True)
    feat_df = build_feature_matrix(raw_df)
    return raw_df, feat_df


@st.cache_data(ttl=180)
def get_category_winning_hooks(category: str, active_source: str) -> dict:
    """Seçili kategoride gerçek veride en yüksek viraliteye ulaşan videoları ve öne çıkan kelimeleri döndürür."""
    src_arg = None if active_source == "all" else active_source
    df = load_videos_df(source=src_arg, verified_only=True)
    cat_df = df[df["category"] == category].copy()
    if cat_df.empty:
        return {"n_cat": 0, "avg_score": 0.0, "top_videos": [], "winning_words": []}

    cat_df = cat_df.sort_values(["virality_score", "views"], ascending=[False, False])
    q75 = float(cat_df["virality_score"].quantile(0.75))
    top_q = cat_df[cat_df["virality_score"] >= q75]
    rest_q = cat_df[cat_df["virality_score"] < q75]

    top_counter: Counter = Counter()
    rest_counter: Counter = Counter()
    for txt in top_q["hook_text"].fillna("").astype(str):
        for tok in set(clean_text(txt, remove_stopwords=True).split()):
            if len(tok) >= 3 and tok not in TURKISH_STOPWORDS and not tok.isdigit():
                top_counter[tok] += 1
    for txt in rest_q["hook_text"].fillna("").astype(str):
        for tok in set(clean_text(txt, remove_stopwords=True).split()):
            if len(tok) >= 3 and tok not in TURKISH_STOPWORDS and not tok.isdigit():
                rest_counter[tok] += 1

    n_top = max(len(top_q), 1)
    n_rest = max(len(rest_q), 1)
    word_lifts: list[tuple[str, float, int]] = []
    for w, cnt in top_counter.items():
        if cnt < 2:
            continue
        p_top = cnt / n_top
        p_rest = (rest_counter.get(w, 0) + 0.5) / (n_rest + 1.0)
        lift = p_top / p_rest
        if lift > 1.15:
            word_lifts.append((w, round(lift, 2), cnt))
    word_lifts.sort(key=lambda x: (x[1] * np.log1p(x[2])), reverse=True)

    top_videos = []
    for rec in cat_df.head(5).to_dict(orient="records"):
        top_videos.append(
            {
                "title": str(rec.get("title", "")).strip(),
                "hook_text": str(rec.get("hook_text", "")).strip(),
                "hashtags": str(rec.get("hashtags", "")).strip(),
                "publish_hour": int(rec.get("publish_hour", 19)),
                "category": str(rec.get("category", category)),
                "views": int(rec.get("views", 0)),
                "engagement_rate": round(float(rec.get("engagement_rate", 0.0)), 2),
                "virality_score": round(float(rec.get("virality_score", 0.0)), 1),
            }
        )

    return {
        "n_cat": int(len(cat_df)),
        "avg_score": round(float(cat_df["virality_score"].mean()), 1),
        "top_videos": top_videos,
        "winning_words": [w for w, _, _ in word_lifts[:8]],
    }


def _apply_inspiration(rec: dict) -> None:
    st.session_state["draft_title"] = rec["title"]
    st.session_state["draft_hook"] = rec["hook_text"]
    st.session_state["draft_hashtags"] = rec["hashtags"]
    st.session_state["draft_hour"] = int(rec["publish_hour"]) % 24
    st.session_state["draft_category"] = rec["category"]
    st.session_state["optimization_diff"] = None


@st.cache_data(ttl=120)
def compute_text_summary(active_source: str) -> dict:
    raw_df, feat_df = load_active_dataset(active_source)
    word_counter: Counter = Counter()
    sent_labels: list[str] = []

    for txt in raw_df["hook_text"].fillna("").astype(str):
        cleaned = clean_text(txt, remove_stopwords=True)
        for tok in cleaned.split():
            if len(tok) > 2 and tok not in TURKISH_STOPWORDS and not tok.isdigit():
                word_counter[tok] += 1
        sent_labels.append(str(analyze_sentiment(txt)["label"]))

    top_words = pd.DataFrame(word_counter.most_common(15), columns=["Kelime", "Frekans"])
    sent_df = pd.DataFrame(
        {
            "Duygu": sent_labels,
            "Viralite": raw_df["virality_score"].astype(float).values,
            "Etkileşim %": raw_df["engagement_rate"].astype(float).values,
        }
    )

    scores = raw_df["virality_score"].astype(float)
    comparisons = [
        ("Soru Kancası", feat_df["has_question_hook"] == 1),
        ("Sayı / Liste", feat_df["has_number_hook"] == 1),
        ("Merak Tetikleyici", feat_df["trigger_word_count"] >= 1),
        ("İdeal Hashtag (3–5)", feat_df["hashtag_optimal_band"] == 1),
        ("Aşırı Hashtag (>5)", feat_df["excess_hashtags"] >= 1),
        ("Akşam Saati (18–22)", feat_df["is_prime_time"] == 1),
    ]
    comp_rows = []
    for label, mask in comparisons:
        m = mask.to_numpy(dtype=bool)
        if m.any() and (~m).any():
            comp_rows.append(
                {
                    "Özellik": label,
                    "Var (n)": int(m.sum()),
                    "Var Ort.": round(float(scores[m].mean()), 2),
                    "Yok Ort.": round(float(scores[~m].mean()), 2),
                    "Fark": round(float(scores[m].mean() - scores[~m].mean()), 2),
                }
            )
    return {"top_words": top_words, "sent_df": sent_df, "hook_comp_df": pd.DataFrame(comp_rows)}


def get_total_analysis_count() -> int:
    with get_connection() as conn:
        row = conn.execute("SELECT COUNT(*) AS c FROM analysis_history").fetchone()
    return int(row["c"] or 0)


def init_session_defaults() -> None:
    defaults = {
        "user_id": "guest_user",
        "auth_user": None,
        "show_auth_view": False,
        "academic_mode": False,
        "draft_title": "Yapay Zeka Aracı İncelemesi",
        "draft_hook": "Bugün sizlerle yeni bir yapay zeka aracını inceleyeceğiz ve genel özelliklerine bakacağız.",
        "draft_hashtags": "#yapayzeka #teknoloji #ai #yazılım #shorts #keşfet #trend #viral",
        "draft_hour": 4,
        "draft_platform": PLATFORMS[0],
        "draft_category": CATEGORIES[0],
        "draft_subscribers": 0,
        "draft_prev_views": 0,
        "draft_prev_likes": 0,
        "inp_subs": 0,
        "inp_prev_views": 0,
        "inp_prev_likes": 0,
        "last_result": None,
        "last_draft": None,
        "optimization_diff": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _login_user(user_dict: dict) -> None:
    st.session_state["auth_user"] = user_dict
    st.session_state["user_id"] = user_dict["email"]
    st.session_state["show_auth_view"] = False
    subs = int(user_dict.get("default_subscribers", 0) or 0)
    views = int(user_dict.get("default_prev_views", 0) or 0)
    likes = int(user_dict.get("default_prev_likes", 0) or 0)
    st.session_state["draft_subscribers"] = subs
    st.session_state["draft_prev_views"] = views
    st.session_state["draft_prev_likes"] = likes
    st.session_state["inp_subs"] = subs
    st.session_state["inp_prev_views"] = views
    st.session_state["inp_prev_likes"] = likes


def _logout_user() -> None:
    st.session_state["auth_user"] = None
    st.session_state["user_id"] = "guest_user"
    st.session_state["show_auth_view"] = False
    st.session_state["draft_subscribers"] = 0
    st.session_state["draft_prev_views"] = 0
    st.session_state["draft_prev_likes"] = 0
    st.session_state["inp_subs"] = 0
    st.session_state["inp_prev_views"] = 0
    st.session_state["inp_prev_likes"] = 0
    st.session_state["last_result"] = None
    st.session_state["optimization_diff"] = None


def _open_auth_cb() -> None:
    st.session_state["show_auth_view"] = True


def _close_auth_cb() -> None:
    st.session_state["show_auth_view"] = False


def _demo_login_cb() -> None:
    _login_user(ensure_demo_user())


def _user_initials(full_name: str) -> str:
    parts = [p for p in (full_name or "").strip().split() if p]
    if not parts:
        return "HP"
    if len(parts) == 1:
        return parts[0][:2].upper()
    return (parts[0][0] + parts[-1][0]).upper()


init_db()
ensure_demo_user()
init_session_defaults()

if not MODEL_PATH.exists():
    st.error("Sistem modeli henüz hazırlanmamış. Terminalde `python run_pipeline.py` komutunu çalıştırın.")
    st.stop()

engine = load_predictor()
if not hasattr(engine, "get_all_reports"):
    load_predictor.clear()
    engine = load_predictor()

all_reports = engine.get_all_reports()
reg_report = all_reports.get("model_report", {})
eda_report = all_reports.get("eda_report", {})
cls_report = all_reports.get("classification_report", {})
clu_report = all_reports.get("clustering_report", {})
assoc_report = all_reports.get("association_rules", {})
source_comp = all_reports.get("source_comparison", {})
db_stats = get_video_stats()
total_analyses = get_total_analysis_count()

active_source = reg_report.get("source_filter", "all")
best_reg = reg_report["models"][0] if reg_report.get("models") else {}
best_cls = cls_report["models"][0] if cls_report.get("models") else {}


def _run_analysis(
    title: str,
    hook_text: str,
    hashtags: str,
    publish_hour: int,
    platform: str,
    category: str,
    subscriber_count: int = 0,
    prev_avg_views: int = 0,
    prev_avg_likes: int = 0,
    consume_user_quota: bool = True,
) -> bool:
    st.session_state["draft_title"] = title
    st.session_state["draft_hook"] = hook_text
    st.session_state["draft_hashtags"] = hashtags
    st.session_state["draft_hour"] = publish_hour
    st.session_state["draft_platform"] = platform
    st.session_state["draft_category"] = category
    st.session_state["draft_subscribers"] = int(subscriber_count or 0)
    st.session_state["draft_prev_views"] = int(prev_avg_views or 0)
    st.session_state["draft_prev_likes"] = int(prev_avg_likes or 0)

    if consume_user_quota:
        q_cur = get_quota_status(st.session_state["user_id"])
        if not q_cur["allowed"]:
            st.error("Günlük 3 ücretsiz analiz hakkınız doldu. Sınırsız kullanım için sol menüden Pro Plana geçebilirsiniz.")
            return False
    if not title.strip() or not hook_text.strip():
        st.warning("Lütfen hem Video Başlığı hem de İlk Cümle (Hook) alanlarını doldurun.")
        return False

    res = engine.predict(
        title=title,
        hook_text=hook_text,
        hashtags=hashtags,
        publish_hour=publish_hour,
        platform=platform,
        category=category,
        subscriber_count=int(subscriber_count) if subscriber_count and subscriber_count > 0 else None,
        prev_avg_views=float(prev_avg_views) if prev_avg_views and prev_avg_views > 0 else None,
        prev_avg_likes=float(prev_avg_likes) if prev_avg_likes and prev_avg_likes > 0 else None,
    )
    if consume_user_quota:
        consume_quota(st.session_state["user_id"])
        st.session_state["optimization_diff"] = None
    log_analysis(
        user_id=st.session_state["user_id"],
        platform=platform,
        category=category,
        title=title,
        hook_text=hook_text,
        hashtags=hashtags,
        publish_hour=publish_hour,
        predicted_score=res["predicted_score"],
        predicted_engagement_rate=res["predicted_engagement_rate"],
        recommendations=res["recommendations"],
    )
    st.session_state["last_result"] = res
    st.session_state["last_draft"] = {
        "title": title,
        "hook_text": hook_text,
        "hashtags": hashtags,
        "publish_hour": publish_hour,
        "platform": platform,
        "category": category,
        "subscriber_count": int(subscriber_count or 0),
        "prev_avg_views": int(prev_avg_views or 0),
        "prev_avg_likes": int(prev_avg_likes or 0),
    }
    return True


# =====================================================================
# SOL MENÜ (VARSAYILAN: TEMİZ MÜŞTERİ MENÜSÜ + ALTTA AKADEMİK ANAHTAR)
# =====================================================================
with st.sidebar:
    st.markdown(
        """
        <div class="brand-box">
            <div class="brand-logo">
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                    <polyline points="22 7 13.5 15.5 8.5 10.5 2 17"></polyline>
                    <polyline points="16 7 22 7 22 13"></polyline>
                </svg>
            </div>
            <div>
                <div class="nav-brand">HookPredictor</div>
                <div class="nav-subtitle">Kısa Video Viralite Stüdyosu</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Kullanıcı Oturumu Kartı (Giriş Yapmış Kullanıcı veya Misafir)
    cur_user = st.session_state.get("auth_user")
    if cur_user is not None:
        initials = _user_initials(cur_user["full_name"])
        handle_txt = cur_user.get("channel_handle") or cur_user["email"]
        st.markdown(
            f"""
            <div class="side-card" style="display:flex;align-items:center;gap:0.65rem;margin-bottom:0.55rem;border-color:rgba(139,92,246,0.38);">
                <div style="width:34px;height:34px;border-radius:50%;background:linear-gradient(135deg,#8B5CF6,#3B82F6);
                    color:#FFFFFF;font-weight:700;font-size:0.8rem;display:flex;align-items:center;justify-content:center;flex-shrink:0;">
                    {html.escape(initials)}
                </div>
                <div style="min-width:0;overflow:hidden;">
                    <div style="font-size:0.84rem;font-weight:700;color:#FFFFFF;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">
                        {html.escape(cur_user['full_name'])}
                    </div>
                    <div style="font-size:0.72rem;color:#94A3B8;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">
                        {html.escape(handle_txt)}
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button("Çıkış Yap", key="btn_sidebar_logout", width="stretch", on_click=_logout_user)
    else:
        st.markdown(
            '<div class="side-card" style="margin-bottom:0.5rem;">'
            '<strong>Misafir Oturumu</strong><br/>'
            '<span style="font-size:0.74rem;color:#94A3B8;">Geçmişini ve kanal profilini kaydetmek için giriş yap.</span>'
            '</div>',
            unsafe_allow_html=True,
        )
        st.button("Giriş Yap / Kayıt Ol", type="primary", key="btn_open_auth", width="stretch", on_click=_open_auth_cb)

    st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)

    available_pages = CUSTOMER_PAGES + (ACADEMIC_PAGES if st.session_state.get("academic_mode", False) else [])
    if st.session_state.get("nav_page") not in available_pages:
        st.session_state["nav_page"] = CUSTOMER_PAGES[0]

    def _on_nav_change() -> None:
        st.session_state["show_auth_view"] = False

    active_page = st.radio(
        "Menü",
        available_pages,
        label_visibility="collapsed",
        key="nav_page",
        on_change=_on_nav_change,
    )

    st.divider()
    quota = get_quota_status(st.session_state["user_id"])
    if quota["plan"] == "pro":
        st.markdown(
            '<div class="side-card" style="border-left:3px solid #16836B;">'
            "<strong>Pro Plan (Aktif)</strong><br/>Sınırsız günlük analiz</div>",
            unsafe_allow_html=True,
        )
        if st.button("Ücretsiz Plana Dön", width="stretch"):
            set_user_plan(st.session_state["user_id"], "free")
            st.rerun()
    else:
        used, limit = quota["daily_used"], quota["daily_limit"]
        st.markdown(
            f'<div class="side-card"><strong>Ücretsiz Plan</strong><br/>'
            f"Günlük kalan hak: <strong>{max(0, limit - used)} / {limit}</strong></div>",
            unsafe_allow_html=True,
        )
        st.progress(min(1.0, used / max(limit, 1)))
        if st.button("Pro Plana Geç (Demo)", type="primary", width="stretch"):
            set_user_plan(st.session_state["user_id"], "pro")
            st.rerun()

    st.divider()
    academic_on = st.toggle(
        "Akademik / Jüri Modu",
        key="academic_mode",
        help="Veri madenciliği metriklerini, EDA grafiklerini, model karşılaştırmalarını, SHAP, K-Means ve Apriori sayfalarını açar.",
    )
    if academic_on:
        st.markdown(
            f"""<div class="side-card" style="margin-top:0.5rem;">
            <strong>Araştırma Özeti</strong><br/>
            Veri: <code>{reg_report.get('n_samples', 0):,} gerçek video</code><br/>
            Model: <code>{engine.best_model_name[:26]}</code><br/>
            CV R²: <code>{best_reg.get('cv_r2', 0):.4f}</code> · F1: <code>{best_cls.get('cv_macro_f1', 0):.3f}</code>
            </div>""",
            unsafe_allow_html=True,
        )


# =====================================================================
# GİRİŞ YAP / KAYIT OL EKRANI (İSTEK ÜZERİNE AÇILAN PROFESYONEL AUTH PANELİ)
# =====================================================================
if st.session_state.get("show_auth_view", False):
    _page_header(
        "Hesabına Giriş Yap veya Ücretsiz Kayıt Ol",
        "Kendi analiz geçmişini sakla, kanal takipçi/izlenme profilini bir kez kaydet ve tüm testlerinde kişiselleştirilmiş tahmin al.",
        eyebrow="Hesap Yönetimi",
        crumb="Hesap  ›  Giriş Yap / Kayıt Ol",
    )

    _, auth_col, _ = st.columns([0.55, 1.9, 0.55])
    with auth_col:
        tab_login, tab_reg = st.tabs(["Giriş Yap", "Ücretsiz Kayıt Ol"])

        with tab_login:
            with st.form("login_form"):
                st.markdown("##### Mevcut Hesabınla Giriş Yap")
                l_email = st.text_input("E-posta Adresi", placeholder="ornek@ajans.com")
                l_pass = st.text_input("Şifre", type="password", placeholder="••••••")
                l_sub = st.form_submit_button("Giriş Yap", type="primary", width="stretch")
            if l_sub:
                u = authenticate_user(l_email, l_pass)
                if u is None:
                    st.error("E-posta veya şifre hatalı. Tekrar deneyin ya da aşağıdan Demo Hesabı ile giriş yapın.")
                else:
                    _login_user(u)
                    st.rerun()

            st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
            dc1, dc2 = st.columns(2, gap="medium")
            dc1.button("Demo Hesabı ile Hızlı Giriş", key="btn_demo_login", width="stretch", on_click=_demo_login_cb)
            dc2.button("Misafir Olarak Devam Et", key="btn_guest_back", width="stretch", on_click=_close_auth_cb)
            st.caption("Demo hesap bilgileri: `demo@hookpredictor.com` · Şifre: `demo1234` (kayıtlı örnek kanal profili içerir)")

        with tab_reg:
            with st.form("register_form"):
                st.markdown("##### Yeni İçerik Üreticisi / Ajans Hesabı")
                r_c1, r_c2 = st.columns(2, gap="medium")
                r_name = r_c1.text_input("Ad Soyad", placeholder="Örn. Ahmet Yılmaz")
                r_email = r_c2.text_input("E-posta Adresi", placeholder="ahmet@kanal.com")
                r_c3, r_c4 = st.columns(2, gap="medium")
                r_pass = r_c3.text_input("Şifre (en az 6 karakter)", type="password")
                r_handle = r_c4.text_input("Kanal / Hesap Adı (Opsiyonel)", placeholder="@kanalim")
                r_c5, r_c6, r_c7 = st.columns(3, gap="medium")
                r_subs = r_c5.number_input("Takipçi Sayısı", min_value=0, max_value=50_000_000, value=0, step=500)
                r_views = r_c6.number_input("Son 10 Video Ort. İzlenme", min_value=0, max_value=50_000_000, value=0, step=500)
                r_likes = r_c7.number_input("Son 10 Video Ort. Beğeni", min_value=0, max_value=5_000_000, value=0, step=50)
                r_sub = st.form_submit_button("Ücretsiz Hesap Oluştur", type="primary", width="stretch")
            if r_sub:
                try:
                    new_u = register_user(
                        email=r_email,
                        full_name=r_name,
                        password=r_pass,
                        channel_handle=r_handle,
                        default_subscribers=int(r_subs),
                        default_prev_views=int(r_views),
                        default_prev_likes=int(r_likes),
                    )
                    _login_user(new_u)
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))


# =====================================================================
# MÜŞTERİ SAYFA 0: ANA SAYFA (KARŞILAMA + HIZLI GİRİŞ + ARAÇ KISAYOLLARI)
# =====================================================================
elif active_page == "Ana Sayfa":
    cur_u = st.session_state.get("auth_user")

    hero_l, hero_r = st.columns([1.48, 1.0], gap="large", vertical_alignment="top")

    with hero_l:
        st.markdown(
            """
            <div class="hero-banner" style="padding:1.85rem 1.95rem;margin-bottom:0.85rem;display:block;">
                <div class="hero-badge-row" style="margin-bottom:0.85rem;">
                    <span class="hero-icon-tile">
                        <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="#C4B5FD" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                            <polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"></polygon>
                        </svg>
                    </span>
                    <span class="hero-tag-pill">Kısa Video Viralite &amp; Kanca Platformu</span>
                </div>
                <div style="font-size:2.05rem;font-weight:800;color:#FFFFFF;line-height:1.16;letter-spacing:-0.03em;margin-bottom:0.65rem;">
                    Videonu Paylaşmadan Önce<br/>
                    <span style="background:linear-gradient(90deg,#60A5FA,#C4B5FD);-webkit-background-clip:text;-webkit-text-fill-color:transparent;">
                        Viral Potansiyelini Ölç
                    </span>
                </div>
                <p style="font-size:0.95rem;color:#94A3B8;line-height:1.6;margin:0 0 1.05rem 0;max-width:560px;">
                    YouTube Shorts ve TikTok videolarının başlığını, ilk 3 saniye kancasını, hashtag stratejisini ve
                    paylaşım saatini saniyeler içinde test et; tek tıkla güçlendirilmiş taslak önerileri al.
                </p>
                <div style="display:flex;gap:1.1rem;flex-wrap:wrap;font-size:0.78rem;color:#CBD5E1;">
                    <span><strong style="color:#34D399;">✓</strong> Günde 3 ücretsiz analiz</span>
                    <span><strong style="color:#60A5FA;">✓</strong> 8 içerik kategorisi</span>
                    <span><strong style="color:#C4B5FD;">✓</strong> Tek tıkla taslak optimizasyonu</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        cta1, cta2 = st.columns([1.25, 1.0], gap="medium")
        cta1.button(
            "Ücretsiz Kanca Analizine Başla →",
            type="primary",
            key="home_cta_start",
            width="stretch",
            on_click=_go_page_cb,
            args=("Kanca Analizi",),
        )
        cta2.button(
            "A/B Kanca Testi Yap",
            key="home_cta_ab",
            width="stretch",
            on_click=_go_page_cb,
            args=("A/B Kanca Testi",),
        )

    with hero_r:
        if cur_u is None:
            with st.container(border=True, key="card_home_login"):
                st.markdown(
                    "<div style='font-size:0.74rem;font-weight:700;color:#C4B5FD;text-transform:uppercase;letter-spacing:0.06em;margin-bottom:0.15rem;'>Hesabına Giriş Yap</div>"
                    "<div style='font-size:1.05rem;font-weight:700;color:#FFFFFF;margin-bottom:0.5rem;'>Kişisel Stüdyona Eriş</div>",
                    unsafe_allow_html=True,
                )
                with st.form("home_login_form", border=False):
                    hl_email = st.text_input("E-posta", placeholder="ornek@ajans.com", key="hl_email")
                    hl_pass = st.text_input("Şifre", type="password", placeholder="••••••", key="hl_pass")
                    hl_sub = st.form_submit_button("Giriş Yap", type="primary", width="stretch")
                if hl_sub:
                    u = authenticate_user(hl_email, hl_pass)
                    if u is None:
                        st.error("E-posta veya şifre hatalı.")
                    else:
                        _login_user(u)
                        st.rerun()

                hb1, hb2 = st.columns(2, gap="small")
                hb1.button("Demo Hesabı", key="home_demo_login", width="stretch", on_click=_demo_login_cb)
                hb2.button("Kayıt Ol", key="home_open_reg", width="stretch", on_click=_open_register_cb)
                st.caption("Demo: `demo@hookpredictor.com` / `demo1234`")
        else:
            initials = _user_initials(cur_u["full_name"])
            handle_txt = cur_u.get("channel_handle") or cur_u["email"]
            plan_txt = "Pro Plan · Sınırsız" if quota["plan"] == "pro" else f"Ücretsiz Plan · {max(0, quota['daily_limit'] - quota['daily_used'])}/{quota['daily_limit']} hak"
            with st.container(border=True, key="card_home_welcome"):
                st.markdown(
                    f"""
                    <div style="display:flex;align-items:center;gap:0.75rem;margin-bottom:0.85rem;">
                        <div style="width:44px;height:44px;border-radius:50%;background:linear-gradient(135deg,#8B5CF6,#3B82F6);
                            color:#FFFFFF;font-weight:800;font-size:0.95rem;display:flex;align-items:center;justify-content:center;flex-shrink:0;">
                            {html.escape(initials)}
                        </div>
                        <div>
                            <div style="font-size:0.74rem;color:#34D399;font-weight:700;text-transform:uppercase;">Hoş Geldin</div>
                            <div style="font-size:1.05rem;font-weight:700;color:#FFFFFF;">{html.escape(cur_u['full_name'])}</div>
                            <div style="font-size:0.78rem;color:#94A3B8;">{html.escape(handle_txt)}</div>
                        </div>
                    </div>
                    <div class="side-card" style="margin-bottom:0.75rem;">
                        <strong>Paket:</strong> {html.escape(plan_txt)}<br/>
                        <strong>Kayıtlı Takipçi:</strong> {int(cur_u.get('default_subscribers', 0)):,}<br/>
                        <strong>Önceki Ort. İzlenme:</strong> {int(cur_u.get('default_prev_views', 0)):,}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                hw1, hw2 = st.columns(2, gap="small")
                hw1.button(
                    "Analize Başla →",
                    type="primary",
                    key="home_logged_start",
                    width="stretch",
                    on_click=_go_page_cb,
                    args=("Kanca Analizi",),
                )
                hw2.button(
                    "Profil & Plan",
                    key="home_logged_plan",
                    width="stretch",
                    on_click=_go_page_cb,
                    args=("Geçmiş ve Plan",),
                )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
    st.markdown("#### Nasıl Çalışır?")
    s1, s2, s3 = st.columns(3, gap="medium")
    s1.markdown(
        """<div class="feature-preview">
            <div class="icon-badge" style="background:rgba(139,92,246,0.16);border:1px solid rgba(139,92,246,0.38);">
                <span style="font-family:JetBrains Mono,monospace;font-weight:800;color:#C4B5FD;font-size:0.88rem;">01</span>
            </div>
            <div class="feature-preview-title">Video Taslağını Gir</div>
            <p class="feature-preview-desc">Başlığını, ilk 3 saniye kancanı, hashtag'lerini, paylaşım saatini ve istersen hesap ortalamalarını yaz.</p>
        </div>""",
        unsafe_allow_html=True,
    )
    s2.markdown(
        """<div class="feature-preview">
            <div class="icon-badge" style="background:rgba(59,130,246,0.16);border:1px solid rgba(59,130,246,0.38);">
                <span style="font-family:JetBrains Mono,monospace;font-weight:800;color:#93C5FD;font-size:0.88rem;">02</span>
            </div>
            <div class="feature-preview-title">Viralite Skorunu Gör</div>
            <p class="feature-preview-desc">0–100 viralite skoru, kategori içi konum çubuğu, performans sınıfı olasılıkları ve 24 saatlik en iyi saat eğrisini anında al.</p>
        </div>""",
        unsafe_allow_html=True,
    )
    s3.markdown(
        """<div class="feature-preview">
            <div class="icon-badge" style="background:rgba(16,185,129,0.16);border:1px solid rgba(16,185,129,0.38);">
                <span style="font-family:JetBrains Mono,monospace;font-weight:800;color:#6EE7B7;font-size:0.88rem;">03</span>
            </div>
            <div class="feature-preview-title">Tek Tıkla Optimize Et</div>
            <p class="feature-preview-desc">Modelin önerdiği en güçlü kanca, hashtag ve saat iyileştirmelerini tek tıkla uygula, skor artışını gör ve rapor indir.</p>
        </div>""",
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)
    st.markdown("#### Platform Araçları")
    t1, t2 = st.columns(2, gap="medium")
    with t1:
        with st.container(border=True, key="card_tool_1"):
            st.markdown(
                "<div style='font-size:0.96rem;font-weight:700;color:#FFFFFF;margin-bottom:0.25rem;'>Canlı Kanca &amp; Viralite Analizi</div>"
                "<p style='font-size:0.83rem;color:#94A3B8;margin-bottom:0.65rem;'>Paylaşım öncesi kanca gücü, kategori içi dilim, kişiselleştirilmiş izlenme beklentisi ve tek tıkla optimize taslak.</p>",
                unsafe_allow_html=True,
            )
            st.button("Kanca Analizine Git →", key="home_go_kanca", width="stretch", on_click=_go_page_cb, args=("Kanca Analizi",))
    with t2:
        with st.container(border=True, key="card_tool_2"):
            st.markdown(
                "<div style='font-size:0.96rem;font-weight:700;color:#FFFFFF;margin-bottom:0.25rem;'>A/B Kanca Karşılaştırma</div>"
                "<p style='font-size:0.83rem;color:#94A3B8;margin-bottom:0.65rem;'>Çekimden önce iki farklı başlık ve ilk cümle fikrini yan yana yarıştır, hangisinin daha yüksek etkileşim getireceğini gör.</p>",
                unsafe_allow_html=True,
            )
            st.button("A/B Kanca Testini Aç →", key="home_go_ab", width="stretch", on_click=_go_page_cb, args=("A/B Kanca Testi",))

    t3, t4 = st.columns(2, gap="medium")
    with t3:
        with st.container(border=True, key="card_tool_3"):
            st.markdown(
                "<div style='font-size:0.96rem;font-weight:700;color:#FFFFFF;margin-bottom:0.25rem;'>Toplu İçerik Analizi (Ajanslar)</div>"
                "<p style='font-size:0.83rem;color:#94A3B8;margin-bottom:0.65rem;'>Haftalık veya aylık içerik takvimini CSV olarak yükle, yüzlerce taslağı tek seferde skorla ve en güçlüden sırala.</p>",
                unsafe_allow_html=True,
            )
            st.button("Toplu Analizi Aç →", key="home_go_batch", width="stretch", on_click=_go_page_cb, args=("Toplu Analiz (Ajans)",))
    with t4:
        with st.container(border=True, key="card_tool_4"):
            st.markdown(
                "<div style='font-size:0.96rem;font-weight:700;color:#FFFFFF;margin-bottom:0.25rem;'>Hesap Profili, Geçmiş &amp; Planlar</div>"
                "<p style='font-size:0.83rem;color:#94A3B8;margin-bottom:0.65rem;'>Kanal takipçi ve ortalama izlenme profilini kaydet, önceki tüm analiz geçmişini incele ve Pro plan avantajlarını gör.</p>",
                unsafe_allow_html=True,
            )
            st.button("Geçmiş ve Planları Gör →", key="home_go_plan", width="stretch", on_click=_go_page_cb, args=("Geçmiş ve Plan",))

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
    au1, au2 = st.columns(2, gap="medium")
    au1.markdown(
        """<div class="plan-card">
            <div style="font-size:0.74rem;font-weight:700;color:#C4B5FD;text-transform:uppercase;letter-spacing:0.06em;">Bireysel Üreticiler</div>
            <div style="font-size:1.05rem;font-weight:700;color:#FFFFFF;margin:0.2rem 0 0.45rem 0;">İçerik Üreticileri İçin</div>
            <p style="font-size:0.83rem;color:#94A3B8;line-height:1.58;margin:0;">
                İlk 3 saniyede izleyici kaybını azaltın, kategorinizde en çok iş yapan kanca kalıplarından ilham alın ve
                videolarınızı günün en verimli saatinde yayınlayın. Günde 3 analiz tamamen ücretsiz.
            </p>
        </div>""",
        unsafe_allow_html=True,
    )
    au2.markdown(
        """<div class="plan-card plan-card-pro">
            <span class="plan-tag">B2B SaaS</span>
            <div style="font-size:0.74rem;font-weight:700;color:#93C5FD;text-transform:uppercase;letter-spacing:0.06em;">Ekipler ve Markalar</div>
            <div style="font-size:1.05rem;font-weight:700;color:#FFFFFF;margin:0.2rem 0 0.45rem 0;">Dijital Pazarlama Ajansları İçin</div>
            <p style="font-size:0.83rem;color:#CBD5E1;line-height:1.58;margin:0;">
                Müşteri kanallarının içerik takvimlerini toplu CSV ile önceliklendirin, A/B kanca testleriyle en güçlü
                senaryoyu seçin ve müşterilerinize tek tıkla indirilebilir analiz raporları sunun.
            </p>
        </div>""",
        unsafe_allow_html=True,
    )


# =====================================================================
# MÜŞTERİ SAYFA 1: KANCA ANALİZİ
# =====================================================================
elif active_page == "Kanca Analizi":
    _page_header(
        "Kısa Video Viral Potansiyel Analizi",
        "Başlığını, ilk 3 saniye kancanı, hashtag'lerini ve paylaşım saatini gir; tahmini viralite skorunu, tek tıkla optimize edilmiş taslağı ve somut önerileri anında gör.",
        eyebrow="Ücretsiz Araç" if quota["plan"] == "free" else "Pro Stüdyo",
        crumb="Araçlar  ›  Kanca & Viralite Analizi",
        show_back=True,
        pills=[
            ("8 Kategori", "Sektör Kıyaslaması"),
            ("Anlık Skor", "Kanca & Zamanlama"),
        ],
    )

    # Hazır Örnek Çubuğu (Tek satır, koyu lacivert kart)
    with st.container(border=True, key="card_presets"):
        pt, p1, p2, p3 = st.columns([1.35, 1.0, 1.0, 1.0], vertical_alignment="center")
        pt.markdown(
            "<div style='font-size:0.88rem;font-weight:700;color:#F8FAFC;'>Hazır Örnek Dene</div>"
            "<div style='font-size:0.76rem;color:#94A3B8;'>Tek tıkla örnek taslak doldur</div>",
            unsafe_allow_html=True,
        )
        p1.button("Zayıf Taslak", width="stretch", on_click=_apply_preset, args=("weak",))
        p2.button("Orta Taslak", width="stretch", on_click=_apply_preset, args=("medium",))
        p3.button("Güçlü Taslak", width="stretch", on_click=_apply_preset, args=("strong",))

    # Tam Genişlikte Ferah Video Taslağı Formu (Hiçbir dropdown veya alan sıkışmaz)
    with st.form("predict_form"):
        st.markdown("##### Video Taslağın")
        r1_c1, r1_c2, r1_c3 = st.columns([1.1, 1.45, 0.85], gap="medium")
        platform = r1_c1.selectbox(
            "Platform",
            PLATFORMS,
            index=PLATFORMS.index(st.session_state["draft_platform"]),
        )
        category = r1_c2.selectbox(
            "Kategori",
            CATEGORIES,
            index=CATEGORIES.index(st.session_state["draft_category"]),
        )
        publish_hour = r1_c3.selectbox(
            "Paylaşım Saati",
            list(range(24)),
            index=int(st.session_state["draft_hour"]) % 24,
            format_func=lambda h: f"{h:02d}:00",
        )

        r2_c1, r2_c2 = st.columns([1.15, 1.0], gap="medium")
        title = r2_c1.text_input("Video Başlığı", value=st.session_state["draft_title"])
        hashtags = r2_c2.text_input("Hashtag'ler", value=st.session_state["draft_hashtags"])

        hook_text = st.text_area(
            "İlk Cümle (İlk 3 Saniye Kancası)",
            value=st.session_state["draft_hook"],
            height=90,
        )

        with st.expander("Hesap Profilin (İsteğe Bağlı — Takipçi ve Önceki Video Ortalamana Göre Tahmin)", expanded=False):
            ac1, ac2, ac3 = st.columns(3, gap="medium")
            sub_count = ac1.number_input(
                "Takipçi / Abone Sayısı",
                min_value=0,
                max_value=50_000_000,
                step=500,
                key="inp_subs",
                help="0 bırakırsan genel kategori ortalaması kullanılır.",
            )
            prev_views = ac2.number_input(
                "Son 10 Video Ort. İzlenme",
                min_value=0,
                max_value=50_000_000,
                step=500,
                key="inp_prev_views",
                help="Önceki paylaşımlarının ortalama izlenme sayısı.",
            )
            prev_likes = ac3.number_input(
                "Son 10 Video Ort. Beğeni",
                min_value=0,
                max_value=5_000_000,
                step=50,
                key="inp_prev_likes",
                help="Önceki paylaşımlarının ortalama beğeni sayısı.",
            )

        f_left, f_right = st.columns([2.0, 1.0], vertical_alignment="center", gap="medium")
        f_left.markdown(
            '<div class="form-hint">İpucu: Hesap profilini girersen tahmini izlenme ve beğeni aralığı kendi kanal ortalamana göre kişiselleştirilir.</div>',
            unsafe_allow_html=True,
        )
        submitted = f_right.form_submit_button("Skoru Hesapla ve Öneri Al", type="primary", width="stretch")

    if submitted:
        if _run_analysis(
            title,
            hook_text,
            hashtags,
            int(publish_hour),
            platform,
            category,
            subscriber_count=int(sub_count),
            prev_avg_views=int(prev_views),
            prev_avg_likes=int(prev_likes),
        ):
            st.rerun()

    st.markdown("<div style='height:0.4rem;'></div>", unsafe_allow_html=True)

    # Sonuç Alanı (Tam Genişlik — Öncesinde Dengeli 3 Adımlı Önizleme, Sonrasında Tam Rapor)
    res = st.session_state.get("last_result")
    if res is None:
        pr1, pr2, pr3 = st.columns(3, gap="medium")
        pr1.markdown(
            """<div class="feature-preview">
                <div class="icon-badge" style="background:rgba(139,92,246,0.16);border:1px solid rgba(139,92,246,0.38);">
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#C4B5FD" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                        <circle cx="12" cy="12" r="10"></circle><path d="M12 6v6l4 2"></path>
                    </svg>
                </div>
                <div class="feature-preview-title">Viralite Skoru ve Kategori Dilimi</div>
                <p class="feature-preview-desc">Videonun 0–100 arası tahmini etkileşim skorunu, dairesel göstergesini ve aynı kategorideki gerçek videolara göre yüzdelik konumunu gör.</p>
            </div>""",
            unsafe_allow_html=True,
        )
        pr2.markdown(
            """<div class="feature-preview">
                <div class="icon-badge" style="background:rgba(16,185,129,0.16);border:1px solid rgba(16,185,129,0.38);">
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#6EE7B7" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M12 20h9"></path><path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4Z"></path>
                    </svg>
                </div>
                <div class="feature-preview-title">Tek Tıkla Taslak Optimizasyonu</div>
                <p class="feature-preview-desc">İlk cümlede, hashtag sayısında veya paylaşım saatinde hangi değişikliğin skoru kaç puan artıracağını gör ve tek tıkla uygula.</p>
            </div>""",
            unsafe_allow_html=True,
        )
        pr3.markdown(
            """<div class="feature-preview">
                <div class="icon-badge" style="background:rgba(59,130,246,0.16);border:1px solid rgba(59,130,246,0.38);">
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#93C5FD" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M3 3v18h18"></path><path d="m19 9-5 5-4-4-3 3"></path>
                    </svg>
                </div>
                <div class="feature-preview-title">24 Saatlik Eğri ve Kişisel Projeksiyon</div>
                <p class="feature-preview-desc">Günün en verimli paylaşım saatini grafik üzerinde incele, kendi hesap ortalamana göre beklenen izlenme aralığını al ve rapor indir.</p>
            </div>""",
            unsafe_allow_html=True,
        )
    else:
        cls_info = res.get("classification")
        bench = res.get("benchmark") or {}
        cproj = res.get("creator_projection")
        opt_diff = st.session_state.get("optimization_diff")

        if opt_diff is not None:
            gain_val = opt_diff["after"] - opt_diff["before"]
            gain_str = f"{gain_val:+.1f} puan"
            changes_str = " · ".join(opt_diff.get("changes", []))
            st.markdown(
                f"""<div class="status-real">
                <strong>Önce → Sonra Optimizasyon Sonucu:</strong>
                Skor <code>{opt_diff['before']:.1f}</code> → <code>{opt_diff['after']:.1f}</code>
                (<strong>{gain_str}</strong>)
                {f"<br/><span style='font-size:0.79rem;'>Uygulananlar: {html.escape(changes_str)}</span>" if changes_str else ""}
                </div>""",
                unsafe_allow_html=True,
            )

        # Görsel Skor Gösterge Paneli: Solda Dairesel SVG Gauge, Sağda 2x2 KPI + Konum/Olasılık Çubukları
        pct_sub = (
            f"Üst %{bench['top_percent']:.0f} dilim · Kat. {bench['delta_vs_category']:+.1f}"
            if bench.get("reference_n", 0) > 0
            else res["tier"]["badge"]
        )
        col_gauge, col_kpis = st.columns([0.95, 1.85], gap="medium")
        col_gauge.markdown(
            _score_gauge_html(
                score=float(res["predicted_score"]),
                tier_label=res["tier"]["label"],
                tier_color=res["tier"]["color"],
                sub_text=pct_sub,
            ),
            unsafe_allow_html=True,
        )
        with col_kpis:
            r1a, r1b = st.columns(2, gap="medium")
            if cproj is not None:
                _metric_card(
                    r1a,
                    "Hesap Bazlı Beklenti",
                    f"{cproj['lift_pct_vs_avg']:+.1f}% vs. ort.",
                    f"İzlenme: {_format_num(cproj['personalized_views_range'][0])}–{_format_num(cproj['personalized_views_range'][1])}",
                    COLOR_BLUE,
                )
            else:
                _metric_card(
                    r1a,
                    "Tahmini İzlenme Aralığı",
                    f"{_format_num(res['estimated_views_range'][0])} – {_format_num(res['estimated_views_range'][1])}",
                    f"Tahmini etkileşim oranı: %{res['predicted_engagement_rate']:.2f}",
                    COLOR_BLUE,
                )
            _metric_card(
                r1b,
                "En Verimli Paylaşım Saati",
                res["best_hour"]["hour_label"],
                f"Sınıf: {cls_info['predicted_class'] if cls_info else res['tier']['label']}",
                COLOR_GREEN,
            )
            st.markdown(_percentile_and_class_bars_html(bench, cls_info), unsafe_allow_html=True)

        if cproj is not None:
            mode_badge = "Kanal+İçerik ML Modeli" if cproj["mode"] == "trained_creator_model" else "Hesap Profili Kalibrasyonu"
            st.markdown(
                f"""<div class="status-real" style="margin-top:0.55rem;margin-bottom:0.45rem;">
                <strong>Senin Hesabına Göre ({mode_badge}):</strong> {html.escape(str(cproj['summary_tr']))}
                </div>""",
                unsafe_allow_html=True,
            )

        # Tek Tıkla Taslağı Optimize Et (Önce -> Sonra)
        opt = res.get("optimized_draft") or {}
        if opt.get("improved"):
            with st.container(border=True, key="card_optimizer"):
                oc1, oc2 = st.columns([2.2, 1.0], vertical_alignment="center", gap="medium")
                changes_html = "".join(f"<li>{html.escape(str(ch))}</li>" for ch in opt.get("applied_changes", []))
                oc1.markdown(
                    f"""
                    <div style="font-size:0.74rem;font-weight:700;color:#34D399;text-transform:uppercase;letter-spacing:0.05em;">
                        Tek Tıkla Taslak Optimizasyonu
                    </div>
                    <div style="font-size:1.02rem;font-weight:700;color:#FFFFFF;margin:0.18rem 0 0.38rem 0;">
                        Tahmini Skor: {opt['before_score']:.1f} → {opt['after_score']:.1f}
                        <span style="color:#34D399;">(+{opt['score_gain']:.1f} puan)</span>
                    </div>
                    <ul style="font-size:0.83rem;color:#CBD5E1;margin:0 0 0.5rem 0;padding-left:1.15rem;line-height:1.55;">
                        {changes_html}
                    </ul>
                    <div class="rec-fix">
                        Önerilen İlk Cümle: {html.escape(str(opt['hook_text']))} · Saat: {int(opt['publish_hour']):02d}:00
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if oc2.button("Optimize Taslağı Uygula ve Tekrar Skorla", type="primary", key="btn_apply_opt", width="stretch"):
                    prev_sc = float(res["predicted_score"])
                    last_d = st.session_state.get("last_draft") or {}
                    ok = _run_analysis(
                        title=str(opt["title"]),
                        hook_text=str(opt["hook_text"]),
                        hashtags=str(opt["hashtags"]),
                        publish_hour=int(opt["publish_hour"]),
                        platform=str(last_d.get("platform", st.session_state["draft_platform"])),
                        category=str(last_d.get("category", st.session_state["draft_category"])),
                        subscriber_count=int(last_d.get("subscriber_count", st.session_state["draft_subscribers"])),
                        prev_avg_views=int(last_d.get("prev_avg_views", st.session_state["draft_prev_views"])),
                        prev_avg_likes=int(last_d.get("prev_avg_likes", st.session_state["draft_prev_likes"])),
                        consume_user_quota=False,
                    )
                    if ok:
                        new_sc = float(st.session_state["last_result"]["predicted_score"])
                        st.session_state["optimization_diff"] = {
                            "before": prev_sc,
                            "after": new_sc,
                            "changes": list(opt.get("applied_changes", [])),
                        }
                        st.rerun()

        # Öneriler (2 sütunlu dengeli grid) + Rapor İndirme
        hdr_l, hdr_r = st.columns([2.2, 1.0], vertical_alignment="center")
        hdr_l.markdown("##### Neyi Değiştirirsen Daha İyi Olur?")
        if st.session_state.get("last_draft"):
            hdr_r.download_button(
                "Analiz Raporunu İndir (HTML / PDF)",
                data=build_single_analysis_html(st.session_state["last_draft"], res).encode("utf-8"),
                file_name="hookpredictor_analiz_raporu.html",
                mime="text/html",
                width="stretch",
            )

        recs = res["recommendations"][:4]
        rc1, rc2 = st.columns(2, gap="medium")
        for idx, rec in enumerate(recs):
            target_col = rc1 if idx % 2 == 0 else rc2
            css_cls = "rec-item rec-item-high" if rec["priority"] == "Yüksek" else "rec-item"
            delta_str = f"+%{abs(rec['impact_pct']):.1f} etki" if rec["impact_points"] > 0 else "İyi durumda"
            target_col.markdown(
                f"""<div class="{css_cls}">
                    <div class="rec-top">
                        <span class="rec-title">{html.escape(str(rec['title']))}</span>
                        <span class="rec-badge">{delta_str}</span>
                    </div>
                    <div class="rec-desc">{html.escape(str(rec['detail']))}</div>
                    <div class="rec-fix">Örnek: {html.escape(str(rec['example_fix']))}</div>
                </div>""",
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)

        # Sade alt grafikler: Skoru ne etkiledi + En iyi paylaşım saati
        g1, g2 = st.columns([1.12, 1.0], gap="medium")
        with g1:
            with st.container(border=True, key="card_shap_local"):
                st.markdown("**Bu Skoru Ne Artırdı, Ne Düşürdü?**")
                shap_df = pd.DataFrame(res["shap"]["top_contributions"])
                if not shap_df.empty:
                    ch = _altair_theme(
                        alt.Chart(shap_df)
                        .mark_bar(cornerRadius=2)
                        .encode(
                            x=alt.X("shap_value:Q", title="Skora Etkisi (Puan)"),
                            y=alt.Y("label_tr:N", sort="-x", title=""),
                            color=alt.condition(alt.datum.shap_value >= 0, alt.value(COLOR_GREEN), alt.value(COLOR_ORANGE)),
                            tooltip=[alt.Tooltip("label_tr:N", title="Faktör"), alt.Tooltip("shap_value:Q", title="Etki (Puan)")],
                        )
                        .properties(height=270)
                    )
                    st.altair_chart(ch, width="stretch")
                st.caption("Yeşil çubuklar videonun skorunu yükselten, turuncu çubuklar skoru aşağı çeken unsurları gösterir.")

        with g2:
            with st.container(border=True, key="card_hour_curve"):
                st.markdown("**Hangi Saatte Paylaşmalısın?**")
                hour_df = pd.DataFrame(res["hourly_curve"])
                h_ch = _altair_theme(
                    alt.Chart(hour_df)
                    .mark_line(point=True, color=COLOR_BLUE, strokeWidth=2.2)
                    .encode(
                        x=alt.X("hour:O", title="Saat (00–23)"),
                        y=alt.Y("predicted_score:Q", title="Tahmini Skor", scale=alt.Scale(zero=False)),
                        tooltip=[alt.Tooltip("hour_label:N", title="Saat"), alt.Tooltip("predicted_score:Q", title="Skor")],
                    )
                    .properties(height=270)
                )
                st.altair_chart(h_ch, width="stretch")
                st.caption(f"Bu video için en yüksek tahmini skor {res['best_hour']['hour_label']} saatinde elde ediliyor.")

    # Veriye Dayalı Kanca İlham Kütüphanesi (Seçili Kategorideki En Başarılı Gerçek Kancalar)
    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
    with st.container(border=True, key="card_winning_hooks"):
        wh_l, wh_r = st.columns([2.0, 1.0], vertical_alignment="center")
        wh_l.markdown(
            "##### Bu Kategoride En Çok İş Yapan Gerçek Kancalar\n"
            "<span style='font-size:0.81rem;color:#94A3B8;'>Gerçek YouTube Shorts performans verisinden en yüksek skorlu örnekler — tek tıkla taslağına aktarabilirsin.</span>",
            unsafe_allow_html=True,
        )
        insp_cat = wh_r.selectbox(
            "Kategori Seç",
            CATEGORIES,
            index=CATEGORIES.index(st.session_state["draft_category"]),
            key="insp_cat_select",
            label_visibility="collapsed",
        )
        win_data = get_category_winning_hooks(insp_cat, active_source)
        if win_data["top_videos"]:
            if win_data["winning_words"]:
                chips = " ".join(
                    f"<span class='word-chip'>{html.escape(w)}</span>"
                    for w in win_data["winning_words"]
                )
                st.markdown(
                    f"<div style='margin:0.3rem 0 0.72rem 0;font-size:0.8rem;color:#CBD5E1;'>"
                    f"<strong style='color:#F8FAFC;'>Öne Çıkan Kelimeler (Kategori Ort. {win_data['avg_score']}):</strong> {chips}</div>",
                    unsafe_allow_html=True,
                )

            for idx, v in enumerate(win_data["top_videos"][:4]):
                vc1, vc2, vc3 = st.columns([2.55, 1.2, 0.75], vertical_alignment="center")
                short_h = v["hook_text"][:102] + ("..." if len(v["hook_text"]) > 102 else "")
                vc1.markdown(
                    f"<div style='display:flex;align-items:center;padding:0.28rem 0;'>"
                    f"<span class='hook-rank'>{idx + 1}</span>"
                    f"<span style='font-size:0.86rem;font-weight:600;color:#F1F5F9;'>{html.escape(short_h)}</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                vc2.markdown(
                    f"<div style='font-family:JetBrains Mono,monospace;font-size:0.75rem;color:#94A3B8;'>"
                    f"<span class='score-pill'>{v['virality_score']:.1f}</span> · "
                    f"{_format_num(v['views'])} · %{v['engagement_rate']:.1f}</div>",
                    unsafe_allow_html=True,
                )
                vc3.button(
                    "Taslağa Aktar",
                    key=f"btn_insp_{insp_cat}_{idx}",
                    width="stretch",
                    on_click=_apply_inspiration,
                    args=(v,),
                )
        else:
            st.info("Bu kategori için henüz referans veri bulunamadı.")


# =====================================================================
# MÜŞTERİ SAYFA 2: A/B KANCA TESTİ
# =====================================================================
elif active_page == "A/B Kanca Testi":
    _page_header(
        "A/B Kanca Karşılaştırma",
        "Çekimden veya paylaşımdan önce iki farklı başlık ve ilk cümle fikrini yan yana test et, hangisinin daha yüksek etkileşim getireceğini gör.",
    )

    ab1, ab2 = st.columns(2, gap="large")
    with ab1:
        with st.container(border=True):
            st.markdown("##### Taslak A")
            a_title = st.text_input("Başlık A", value="Python Öğrenme Rehberi", key="ab_a_title")
            a_hook = st.text_area("İlk Cümle A", value="Bugün Python programlama diline giriş yapıyoruz.", height=85, key="ab_a_hook")
            a_tags = st.text_input("Hashtag A", value="#python #yazılım #kod #ders #shorts #keşfet #trend", key="ab_a_tags")
            a_hour = st.selectbox("Saat A", list(range(24)), index=10, format_func=lambda h: f"{h:02d}:00", key="ab_a_hour")
    with ab2:
        with st.container(border=True):
            st.markdown("##### Taslak B")
            b_title = st.text_input("Başlık B", value="30 Günde Python Öğrenme Stratejisi", key="ab_b_title")
            b_hook = st.text_area("İlk Cümle B", value="Neden %80 kişi Python öğrenirken ilk haftada bırakıyor? Sakın bu 3 hatayı yapma!", height=85, key="ab_b_hook")
            b_tags = st.text_input("Hashtag B", value="#python #yazılım #shorts #kodlama", key="ab_b_tags")
            b_hour = st.selectbox("Saat B", list(range(24)), index=20, format_func=lambda h: f"{h:02d}:00", key="ab_b_hour")

    ac1, ac2 = st.columns(2)
    ab_plat = ac1.selectbox("Platform", PLATFORMS, key="ab_plat")
    ab_cat = ac2.selectbox("Kategori", CATEGORIES, key="ab_cat")

    if st.button("İki Taslağı Karşılaştır", type="primary"):
        q_now = get_quota_status(st.session_state["user_id"])
        if not q_now["allowed"]:
            st.error("Günlük ücretsiz analiz hakkınız doldu. Sol menüden Pro Plana geçebilirsiniz.")
        else:
            comp = engine.compare_hooks(
                draft_a={"title": a_title, "hook_text": a_hook, "hashtags": a_tags, "publish_hour": int(a_hour), "platform": ab_plat, "category": ab_cat},
                draft_b={"title": b_title, "hook_text": b_hook, "hashtags": b_tags, "publish_hour": int(b_hour), "platform": ab_plat, "category": ab_cat},
            )
            consume_quota(st.session_state["user_id"])
            ra, rb = comp["result_a"], comp["result_b"]
            st.success(f"Önerilen Taslak: **{comp['winner']}** (Skor farkı: {comp['score_diff_b_minus_a']:+.2f} puan)")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Taslak": "Taslak A",
                            "Viralite Skoru": ra["predicted_score"],
                            "Üst Dilim": f"%{ra['benchmark']['top_percent']:.0f}",
                            "Etkileşim %": ra["predicted_engagement_rate"],
                            "Seviye": ra["classification"]["predicted_class"] if ra.get("classification") else ra["tier"]["label"],
                            "Hashtag Sayısı": ra["nlp_details"]["hashtag_count"],
                        },
                        {
                            "Taslak": "Taslak B",
                            "Viralite Skoru": rb["predicted_score"],
                            "Üst Dilim": f"%{rb['benchmark']['top_percent']:.0f}",
                            "Etkileşim %": rb["predicted_engagement_rate"],
                            "Seviye": rb["classification"]["predicted_class"] if rb.get("classification") else rb["tier"]["label"],
                            "Hashtag Sayısı": rb["nlp_details"]["hashtag_count"],
                        },
                    ]
                ),
                width="stretch",
                hide_index=True,
            )


# =====================================================================
# MÜŞTERİ SAYFA 3: TOPLU ANALİZ (AJANS)
# =====================================================================
elif active_page == "Toplu Analiz (Ajans)":
    _page_header(
        "Toplu İçerik Takvimi Analizi",
        "Haftalık veya aylık video başlıklarınızı tek bir CSV dosyasıyla yükleyin; tüm içerikleri tahmini performansına göre otomatik sıralayalım.",
    )

    sample_df = generate_sample_batch_df()
    with st.container(border=True):
        bc1, bc2 = st.columns([1.0, 2.0], gap="large")
        with bc1:
            st.markdown("**1. Şablon veya Demo**")
            st.download_button(
                "Örnek Şablonu İndir (CSV)",
                data=sample_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="hookpredictor_icerik_sablonu.csv",
                mime="text/csv",
                width="stretch",
            )
            run_demo = st.button("Örnek 4 Videoyu Hemen Skorla", type="primary", width="stretch")
        with bc2:
            st.markdown("**2. Kendi Listenizi Yükleyin**")
            up_csv = st.file_uploader("CSV Dosyası (`title` ve `hook_text` sütunları zorunlu)", type=["csv"])

    in_df = pd.read_csv(up_csv) if up_csv is not None else (sample_df if run_demo else None)
    if in_df is not None:
        try:
            scored_df = score_batch_dataframe(in_df, max_rows=200)
            st.success(f"{len(scored_df)} video analiz edildi ve en yüksek skordan düşüğe sıralandı.")
            st.dataframe(scored_df, width="stretch", hide_index=True)
            st.download_button(
                "Sıralanmış Sonuçları İndir (CSV)",
                data=scored_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="hookpredictor_toplu_sonuclar.csv",
                mime="text/csv",
            )
        except ValueError as exc:
            st.error(str(exc))


# =====================================================================
# MÜŞTERİ SAYFA 4: GEÇMİŞ VE ABONELİK PLANI
# =====================================================================
elif active_page == "Geçmiş ve Plan":
    _page_header(
        "Abonelik Planları ve Analiz Geçmişi",
        "Mevcut kullanım hakkınızı yönetin ve daha önce test ettiğiniz video kancalarını karşılaştırın.",
    )

    q_cur = get_quota_status(st.session_state["user_id"])
    pc1, pc2 = st.columns(2, gap="large")
    with pc1:
        st.markdown(
            """<div class="plan-card">
                <div style="font-size:0.76rem;font-weight:700;color:#94A3B8;text-transform:uppercase;letter-spacing:0.05em;">Başlangıç</div>
                <div style="font-size:1.15rem;font-weight:700;color:#FFFFFF;margin-top:0.15rem;">Ücretsiz Plan</div>
                <div class="plan-price">₺0 <span style="font-size:0.82rem;font-weight:400;color:#94A3B8;">/ ay</span></div>
                <ul style="font-size:0.84rem;color:#CBD5E1;line-height:1.75;padding-left:1.1rem;">
                    <li>Günde 3 canlı kanca analizi</li>
                    <li>Viralite skoru ve yüzdelik dilim</li>
                    <li>Tek tıkla taslak optimizasyonu</li>
                    <li>24 saatlik en iyi paylaşım saati</li>
                </ul>
            </div>""",
            unsafe_allow_html=True,
        )
        if q_cur["plan"] == "pro":
            if st.button("Ücretsiz Plana Geç", key="btn_plan_free", width="stretch"):
                set_user_plan(st.session_state["user_id"], "free")
                st.rerun()
        else:
            st.caption("Mevcut aktif planınız.")

    with pc2:
        st.markdown(
            """<div class="plan-card plan-card-pro">
                <span class="plan-tag">Önerilen</span>
                <div style="font-size:0.76rem;font-weight:700;color:#93C5FD;text-transform:uppercase;letter-spacing:0.05em;">İçerik Üreticileri ve Ajanslar</div>
                <div style="font-size:1.18rem;font-weight:700;color:#FFFFFF;margin-top:0.15rem;">Pro Plan</div>
                <div class="plan-price">₺499 <span style="font-size:0.82rem;font-weight:400;color:#94A3B8;">/ ay</span></div>
                <ul style="font-size:0.84rem;color:#E2E8F0;line-height:1.75;padding-left:1.1rem;">
                    <li>Sınırsız günlük kanca analizi</li>
                    <li>Sınırsız A/B kanca karşılaştırması</li>
                    <li>Toplu CSV içerik takvimi skorlama</li>
                    <li>Kişiselleştirilmiş kanal projeksiyonu ve HTML/PDF rapor</li>
                </ul>
            </div>""",
            unsafe_allow_html=True,
        )
        if q_cur["plan"] == "free":
            if st.button("Pro Planı Aktifleştir (Demo)", type="primary", key="btn_plan_pro", width="stretch"):
                set_user_plan(st.session_state["user_id"], "pro")
                st.rerun()
        else:
            st.success("Pro Plan aktif.")

    st.divider()
    cur_u = st.session_state.get("auth_user")
    if cur_u is not None:
        st.markdown("##### Kayıtlı Kanal Profilin")
        with st.form("profile_update_form"):
            pf1, pf2, pf3, pf4 = st.columns([1.2, 1.0, 1.0, 1.0], gap="medium")
            p_handle = pf1.text_input("Kanal / Hesap Adı", value=str(cur_u.get("channel_handle", "")))
            p_subs = pf2.number_input("Takipçi / Abone", min_value=0, max_value=50_000_000, value=int(cur_u.get("default_subscribers", 0)), step=500)
            p_views = pf3.number_input("Son 10 Video Ort. İzlenme", min_value=0, max_value=50_000_000, value=int(cur_u.get("default_prev_views", 0)), step=500)
            p_likes = pf4.number_input("Son 10 Video Ort. Beğeni", min_value=0, max_value=5_000_000, value=int(cur_u.get("default_prev_likes", 0)), step=50)
            p_save = st.form_submit_button("Kanal Profilini Güncelle", type="primary")
        if p_save:
            upd = update_user_creator_profile(
                email=cur_u["email"],
                default_subscribers=int(p_subs),
                default_prev_views=int(p_views),
                default_prev_likes=int(p_likes),
                channel_handle=p_handle,
            )
            if upd:
                _login_user(upd)
                st.success("Kanal profilin güncellendi; yeni analizlerde otomatik kullanılacak.")
        st.divider()
    else:
        st.info("Kendi analiz geçmişini ve kanal profilini kalıcı olarak saklamak için sol menüden **Giriş Yap / Kayıt Ol** düğmesini kullanabilirsin.")

    st.markdown("##### Önceki Kanca Analizlerin")
    hist = get_recent_analyses(limit=20, user_id=st.session_state["user_id"])
    if hist:
        h_df = pd.DataFrame(hist)[["created_at", "platform", "category", "hook_text", "publish_hour", "predicted_score", "predicted_engagement_rate"]]
        h_df.columns = ["Tarih (UTC)", "Platform", "Kategori", "İlk Cümle", "Saat", "Skor", "Etkileşim %"]
        st.dataframe(h_df, width="stretch", hide_index=True)
    else:
        st.info("Bu hesapta henüz kayıtlı analiz yok. 'Kanca Analizi' sayfasından ilk testini yapabilirsin.")


# =====================================================================
# AKADEMİK SAYFA 1: VERİ SETİ, EDA VE NLP
# =====================================================================
elif active_page == "Akademik: Veri Seti ve NLP":
    _page_header(
        "Akademik İnceleme — Veri Seti, EDA ve Metin Madenciliği",
        "Toplanan gerçek YouTube Shorts verisinin dağılımları, korelasyonlar, aykırı değerler ve Sözlük vs. Çok Dilli Transformer duygu analizi kıyaslaması.",
    )
    ce = db_stats.get("creator_enrichment", {})
    st.markdown(
        f"""<div class="status-real">
        <strong>Eğitim Verisi:</strong> <code>{reg_report.get('n_samples', 0):,}</code> doğrulanmış gerçek YouTube Shorts videosu
        · <strong>Kanal/Abone Zenginleştirilmiş:</strong> <code>{ce.get('enriched_count', 0):,}</code> video
        (<code>{ce.get('unique_channels', 0):,}</code> benzersiz kanal)
        · <strong>CV Stratejisi:</strong> <code>{html.escape(str(reg_report.get('cv_strategy', '5-Fold KFold')))}</code>
        </div>""",
        unsafe_allow_html=True,
    )

    raw_df, feat_df = load_active_dataset(active_source)
    feat_extra = feat_df.drop(columns=[c for c in feat_df.columns if c in raw_df.columns])
    merged_df = pd.concat([raw_df.reset_index(drop=True), feat_extra.reset_index(drop=True)], axis=1)
    merged_df["log10_views"] = np.log10(merged_df["views"].clip(lower=1).astype(float))

    m1, m2, m3, m4 = st.columns(4)
    _metric_card(m1, "Doğrulanmış Gerçek Video", f"{len(raw_df):,}", f"8 kategori · source={active_source}", COLOR_NAVY)
    _metric_card(m2, "Ortalama İzlenme", _format_num(raw_df["views"].mean()), f"Medyan: {_format_num(raw_df['views'].median())}", COLOR_BLUE)
    _metric_card(m3, "Ortalama Etkileşim", f"%{raw_df['engagement_rate'].mean():.2f}", f"Medyan: %{raw_df['engagement_rate'].median():.2f}", COLOR_GREEN)
    _metric_card(m4, "Ortalama Viralite", f"{raw_df['virality_score'].mean():.2f} / 100", f"Toplam canlı analiz: {total_analyses}", COLOR_ORANGE)

    st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)
    t_dist, t_corr, t_nlp, t_raw = st.tabs(["Dağılımlar", "Korelasyon ve Kutu Grafiği", "NLP ve Transformer Duygu", "Aykırı Değerler ve Ham Veri"])

    with t_dist:
        d1, d2 = st.columns([0.95, 1.25], gap="large")
        with d1:
            cat_grp = raw_df.groupby("category", as_index=False).agg(Video=("video_id", "count"), Ort_Viralite=("virality_score", "mean"))
            cat_grp["Ort_Viralite"] = cat_grp["Ort_Viralite"].round(2)
            cat_ch = _altair_theme(
                alt.Chart(cat_grp)
                .mark_bar(color=COLOR_BLUE)
                .encode(x=alt.X("Ort_Viralite:Q", title="Ortalama Viralite"), y=alt.Y("category:N", sort="-x", title=""), tooltip=["category", "Video", "Ort_Viralite"])
                .properties(height=300)
            )
            st.altair_chart(cat_ch, width="stretch")
        with d2:
            if EDA_DIST_PLOT_PATH.exists():
                st.image(str(EDA_DIST_PLOT_PATH), width="stretch")

    with t_corr:
        c1, c2 = st.columns(2, gap="large")
        with c1:
            if EDA_CORR_PLOT_PATH.exists():
                st.image(str(EDA_CORR_PLOT_PATH), width="stretch")
        with c2:
            box_ch = _altair_theme(
                alt.Chart(merged_df)
                .mark_boxplot(extent=1.5, color=COLOR_BLUE, outliers={"color": COLOR_ORANGE, "size": 14})
                .encode(x=alt.X("virality_score:Q", title="Viralite Skoru"), y=alt.Y("category:N", title=""))
                .properties(height=280)
            )
            st.altair_chart(box_ch, width="stretch")
            sc_x = st.selectbox("Saçılım X Ekseni", ["hashtag_count", "hook_char_len", "publish_hour", "log10_views"])
            sc_ch = _altair_theme(
                alt.Chart(merged_df.sample(n=min(600, len(merged_df)), random_state=42))
                .mark_circle(size=24, opacity=0.45, color=COLOR_GREEN)
                .encode(x=alt.X(f"{sc_x}:Q"), y=alt.Y("virality_score:Q"), tooltip=["category", sc_x, "virality_score"])
                .properties(height=220)
            )
            st.altair_chart(sc_ch, width="stretch")
        with st.expander("Pearson / Spearman Korelasyonları ve VIF Tablosu"):
            if eda_report.get("target_correlations"):
                st.dataframe(pd.DataFrame(eda_report["target_correlations"])[["label_tr", "pearson_r_virality", "spearman_rho_virality", "pearson_p_value"]], width="stretch", hide_index=True)
            if eda_report.get("vif_analysis"):
                st.dataframe(pd.DataFrame(eda_report["vif_analysis"])[["label_tr", "vif", "status"]], width="stretch", hide_index=True)

    with t_nlp:
        cab = reg_report.get("creator_ablation", {})
        if cab.get("enabled"):
            with st.expander("Kanal Geçmişi Ablasyonu (Sadece Kanca vs. Kanca + Kanal Geçmişi)", expanded=True):
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Öznitelik Seti": "Sadece İçerik & Kanca (36 öznitelik)",
                                "CV R²": cab.get("content_only_cv_r2"),
                                "Test MAE": cab.get("content_only_test_mae"),
                            },
                            {
                                "Öznitelik Seti": "İçerik + Kanal Geçmişi (41 öznitelik)",
                                "CV R²": cab.get("content_plus_creator_cv_r2"),
                                "Test MAE": cab.get("content_plus_creator_test_mae"),
                            },
                        ]
                    ),
                    width="stretch",
                    hide_index=True,
                )
                st.caption(
                    f"Doğrulama stratejisi: {cab.get('cv_strategy', 'GroupKFold')} · "
                    f"CV R² kazanımı: {cab.get('cv_r2_gain', 0):+.4f} · "
                    f"Benzersiz kanal: {cab.get('unique_channels', 0):,}"
                )
        nrep = reg_report.get("neural_nlp_report", {})
        sc = nrep.get("sentiment_comparison", {})
        if sc:
            st.markdown("**Sözlük vs. Çok Dilli Transformer (MiniLM-L12-v2) Duygu Kıyaslaması**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Yöntem": "Sözlük Tabanlı (65 kelime)", "Kapsam (%)": sc.get("lexicon_nonzero_pct"), "Viralite r": sc.get("lexicon_vs_virality_r"), "p-Değeri": sc.get("lexicon_vs_virality_p")},
                        {"Yöntem": "Çok Dilli Transformer (384-d)", "Kapsam (%)": sc.get("neural_nonzero_pct"), "Viralite r": sc.get("neural_vs_virality_r"), "p-Değeri": sc.get("neural_vs_virality_p")},
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
        tm = compute_text_summary(active_source)
        n1, n2 = st.columns(2, gap="large")
        with n1:
            st.altair_chart(_altair_theme(alt.Chart(tm["top_words"]).mark_bar(color=COLOR_BLUE).encode(x="Frekans:Q", y=alt.Y("Kelime:N", sort="-x", title="")).properties(height=280)), width="stretch")
        with n2:
            if not tm["hook_comp_df"].empty:
                st.dataframe(tm["hook_comp_df"], width="stretch", hide_index=True)
        with st.expander("En Ayırt Edici TF-IDF (1–2 Gram) İfadeleri"):
            if reg_report.get("top_discriminative_ngrams"):
                st.dataframe(pd.DataFrame(reg_report["top_discriminative_ngrams"])[["ngram", "mean_tfidf", "pearson_r", "direction"]], width="stretch", hide_index=True)

    with t_raw:
        if eda_report.get("outlier_analysis"):
            st.dataframe(pd.DataFrame(eda_report["outlier_analysis"])[["label_tr", "iqr_outlier_count", "iqr_outlier_pct", "z3_outlier_count", "z3_outlier_pct"]], width="stretch", hide_index=True)
        st.dataframe(raw_df.sort_values("views", ascending=False).head(25)[["source", "category", "title", "publish_hour", "views", "likes", "comments", "engagement_rate", "virality_score"]], width="stretch", hide_index=True)


# =====================================================================
# AKADEMİK SAYFA 2: MODEL PERFORMANSI VE SİM-TO-REAL
# =====================================================================
elif active_page == "Akademik: Model Performansı":
    _page_header(
        "Akademik İnceleme — Model Performansı ve Sim-to-Real",
        "8 regresyon modeli (Çok-Modlu Transformer Stacking dahil), 6 sınıflandırıcı ailesi, Residual/Learning Curve teşhisi ve Gerçek vs. Sentetik kıyaslaması.",
    )

    k1, k2, k3, k4 = st.columns(4)
    _metric_card(k1, "En İyi Regresyon (CV)", reg_report.get("best_model", "-")[:24], f"CV R² = {best_reg.get('cv_r2', 0):.4f}", COLOR_NAVY)
    _metric_card(k2, "Test R² / MAE", f"{best_reg.get('test_r2', 0):.4f} / {best_reg.get('mae', 0):.2f}", "Kör test seti", COLOR_BLUE)
    _metric_card(k3, "En İyi Sınıflandırıcı", cls_report.get("best_model", "-")[:24], f"CV F1 = {best_cls.get('cv_macro_f1', 0):.4f}", COLOR_GREEN)
    _metric_card(k4, "Sınıflandırma OvR AUC", f"{best_cls.get('roc_auc_ovr', 0):.4f}", f"Test Acc: %{best_cls.get('test_accuracy', 0) * 100:.1f}", COLOR_ORANGE)

    st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)
    t_sim, t_reg, t_cls = st.tabs(["Gerçek vs. Sentetik (Sim-to-Real)", "Regresyon ve Stacking", "Sınıflandırma ve ROC"])

    with t_sim:
        if source_comp.get("status") == "ready":
            if SOURCE_COMPARISON_PLOT_PATH.exists():
                st.image(str(SOURCE_COMPARISON_PLOT_PATH), width="stretch")
            st.markdown(f'<div class="info-strip"><strong>Sim-to-Real Bulgusu:</strong> {html.escape(str(source_comp.get("scientific_summary", "")))}</div>', unsafe_allow_html=True)
            st.dataframe(pd.DataFrame(source_comp["regime_benchmarks"])[["regime", "train_source", "eval_source", "r2", "mae", "rmse"]], width="stretch", hide_index=True)
            with st.expander("KS ve Mann-Whitney U Dağılım Testleri"):
                st.dataframe(pd.DataFrame(source_comp["distribution_tests"])[["label_tr", "seed_mean", "scraped_mean", "ks_stat", "ks_p_value", "significantly_different"]], width="stretch", hide_index=True)

    with t_reg:
        if reg_report.get("models"):
            m_df = pd.DataFrame(reg_report["models"])[["model", "cv_r2", "test_r2", "mae", "rmse"]]
            m_df.columns = ["Model", "5-Fold CV R² ★", "Test R²", "MAE", "RMSE"]
            st.dataframe(m_df, width="stretch", hide_index=True)
        cab = reg_report.get("creator_ablation", {})
        if cab.get("enabled"):
            with st.expander("Kanal Geçmişi Ablasyonu (Sadece Kanca vs. Kanca + Kanal Geçmişi)", expanded=True):
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Öznitelik Seti": "Sadece İçerik & Kanca (36 öznitelik)",
                                "CV R²": cab.get("content_only_cv_r2"),
                                "Test MAE": cab.get("content_only_test_mae"),
                            },
                            {
                                "Öznitelik Seti": "İçerik + Kanal Geçmişi (41 öznitelik)",
                                "CV R²": cab.get("content_plus_creator_cv_r2"),
                                "Test MAE": cab.get("content_plus_creator_test_mae"),
                            },
                        ]
                    ),
                    width="stretch",
                    hide_index=True,
                )
                st.caption(
                    f"Doğrulama stratejisi: {cab.get('cv_strategy', 'GroupKFold')} · "
                    f"CV R² kazanımı: {cab.get('cv_r2_gain', 0):+.4f} · "
                    f"Benzersiz kanal: {cab.get('unique_channels', 0):,}"
                )
        nrep = reg_report.get("neural_nlp_report", {})
        if nrep.get("branch_metrics") and nrep.get("branch_weights"):
            with st.expander("Çok-Modlu Nöral Stacking Dal Ağırlıkları (%)", expanded=True):
                bw_df = pd.DataFrame(nrep["branch_metrics"]).merge(pd.DataFrame(nrep["branch_weights"]), on="branch")[["branch", "oof_cv_r2", "test_r2", "test_mae", "weight_pct"]]
                bw_df.columns = ["Dal", "OOF CV R²", "Test R²", "Test MAE", "Meta Ağırlık (%)"]
                st.dataframe(bw_df, width="stretch", hide_index=True)
        if DIAGNOSTICS_PLOT_PATH.exists():
            st.image(str(DIAGNOSTICS_PLOT_PATH), width="stretch")
        if LEARNING_CURVE_PLOT_PATH.exists():
            st.image(str(LEARNING_CURVE_PLOT_PATH), width="stretch")

        ea = reg_report.get("error_analysis", {})
        if ea.get("top_under_predicted"):
            with st.expander("Hata Analizi (Error Analysis — Model Nerede Yanılıyor?)", expanded=True):
                st.markdown(
                    f"""<div class="info-strip"><strong>Hata Analizi Bulgusu:</strong> {html.escape(str(ea.get('summary_tr', '')))}</div>""",
                    unsafe_allow_html=True,
                )
                ea1, ea2 = st.columns(2, gap="large")
                with ea1:
                    st.markdown("**Beklenmedik Viral Patlamalar (Gerçek >> Tahmin)**")
                    up_df = pd.DataFrame(ea["top_under_predicted"])[["title", "category", "subscriber_count", "actual_score", "predicted_score", "residual"]]
                    up_df.columns = ["Başlık", "Kategori", "Abone", "Gerçek", "Tahmin", "Sapma"]
                    st.dataframe(up_df, width="stretch", hide_index=True)
                with ea2:
                    st.markdown("**Beklentinin Altında Kalanlar (Gerçek << Tahmin)**")
                    op_df = pd.DataFrame(ea["top_over_predicted"])[["title", "category", "subscriber_count", "actual_score", "predicted_score", "residual"]]
                    op_df.columns = ["Başlık", "Kategori", "Abone", "Gerçek", "Tahmin", "Sapma"]
                    st.dataframe(op_df, width="stretch", hide_index=True)

    with t_cls:
        if cls_report.get("models"):
            c_df = pd.DataFrame(cls_report["models"])[["model", "cv_macro_f1", "test_accuracy", "macro_precision", "macro_recall", "macro_f1", "roc_auc_ovr"]]
            c_df.columns = ["Sınıflandırıcı", "CV Macro-F1 ★", "Accuracy", "Precision", "Recall", "Macro F1", "OvR AUC"]
            st.dataframe(c_df, width="stretch", hide_index=True)
            cm_c, roc_c = st.columns(2, gap="large")
            with cm_c:
                if CONFUSION_MATRIX_PLOT_PATH.exists():
                    st.image(str(CONFUSION_MATRIX_PLOT_PATH), width="stretch")
            with roc_c:
                if ROC_CURVE_PLOT_PATH.exists():
                    st.image(str(ROC_CURVE_PLOT_PATH), width="stretch")


# =====================================================================
# AKADEMİK SAYFA 3: SHAP, KÜMELEME, APRIORI VE AKADEMİK RAPOR
# =====================================================================
elif active_page == "Akademik: SHAP, Kümeler ve Rapor":
    _page_header(
        "Akademik İnceleme — SHAP, K-Means, Apriori ve Tam Rapor",
        "Global SHAP açıklanabilirliği, K-Means/PCA kanca personaları, Apriori birliktelik kuralları, veri sızıntısı denetimi ve yazdırılabilir tam rapor.",
    )

    t_sh, t_km, t_ap, t_rep = st.tabs(["Global SHAP", "K-Means & PCA", "Apriori Kuralları", "Akademik Rapor ve Veri"])

    with t_sh:
        sh1, sh2 = st.columns(2, gap="large")
        with sh1:
            if SHAP_PLOT_PATH.exists():
                st.image(str(SHAP_PLOT_PATH), width="stretch")
        with sh2:
            if SHAP_BEESWARM_PLOT_PATH.exists():
                st.image(str(SHAP_BEESWARM_PLOT_PATH), width="stretch")

    with t_km:
        if clu_report.get("cluster_profiles"):
            if CLUSTERING_PCA_PLOT_PATH.exists():
                st.image(str(CLUSTERING_PCA_PLOT_PATH), width="stretch")
            st.dataframe(pd.DataFrame(clu_report["cluster_profiles"])[["code", "persona_name", "size", "avg_virality_score", "avg_engagement_rate", "avg_hashtags"]], width="stretch", hide_index=True)
            with st.expander("Elbow & Silhouette Grafiği"):
                if CLUSTERING_ELBOW_PLOT_PATH.exists():
                    st.image(str(CLUSTERING_ELBOW_PLOT_PATH), width="stretch")

    with t_ap:
        if assoc_report.get("all_rules"):
            st.dataframe(pd.DataFrame(assoc_report["all_rules"])[["rule_str", "support", "confidence", "lift"]].head(20), width="stretch", hide_index=True)
        else:
            st.info("Bu eşikte Apriori kuralı yok.")

    with t_rep:
        full_html = build_full_academic_report_html(
            db_stats=db_stats,
            model_report=reg_report,
            eda_report=eda_report,
            cls_report=cls_report,
            clu_report=clu_report,
            assoc_report=assoc_report,
        )
        st.download_button(
            "Tam Akademik Deney Raporunu İndir (HTML / PDF-Ready)",
            data=full_html.encode("utf-8"),
            file_name="hookpredictor_akademik_rapor.html",
            mime="text/html",
            type="primary",
        )

        with st.expander("Veri Sızıntısı Denetimi ve Matematiksel Formüller"):
            audit = reg_report.get("leakage_audit", {})
            st.write(f"**Denetim:** {'GEÇTİ' if audit.get('passed') else 'UYARI'} · **Train/Test ID Çakışması:** {audit.get('train_test_id_overlap', 0)}")
            st.latex(r"ER = \frac{\text{Beğeni} + 3 \times \text{Yorum}}{\max(\text{İzlenme}, 1)} \times 100")
            st.latex(r"\hat{y}(x) = \phi_0 + \sum_{j=1}^{M} \phi_j(x)")

        with st.expander("Gerçek Veri CSV İçe Aktarma ve Kazıma Komutları"):
            imp_tmpl = generate_scraped_import_template_df()
            st.download_button("Gerçek Veri Şablonu (CSV)", data=imp_tmpl.to_csv(index=False).encode("utf-8-sig"), file_name="hookpredictor_gercek_veri_sablon.csv", mime="text/csv")
            up_real = st.file_uploader("Gerçek video CSV yükle (`title`, `views`, `likes` zorunlu)", type=["csv"], key="real_csv_up")
            if up_real is not None:
                try:
                    res_imp = import_scraped_csv_df(pd.read_csv(up_real))
                    run_source_comparison()
                    load_predictor.clear()
                    load_active_dataset.clear()
                    st.success(f"{res_imp['inserted']} gerçek video eklendi.")
                except Exception as exc:
                    st.error(str(exc))
            st.code(
                "python -m src.scraper.youtube_shorts_scraper --mode http --massive --target 3000 --workers 4 --delay 0.7\n"
                "python -m src.scraper.creator_enricher --workers 4 --delay 0.35\n"
                "python run_pipeline.py --source scraped --retrain-only",
                language="bash",
            )
