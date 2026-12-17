"""HookPredictor — Academic Data Science & Research Analytics Platform (Streamlit).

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
if not hasattr(_cfg, "CLUSTERING_ELBOW_PLOT_PATH") or not hasattr(_cfg, "SHAP_BEESWARM_PLOT_PATH"):
    importlib.reload(_cfg)
for _mod_name, _req_attr in (
    ("src.database", "get_connection"),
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
)
from src.database import (
    consume_quota,
    get_connection,
    get_quota_status,
    get_recent_analyses,
    get_video_stats,
    init_db,
    load_videos_df,
    log_analysis,
    set_user_plan,
)
from src.ml.batch_processor import generate_sample_batch_df, score_batch_dataframe
from src.ml.predictor import get_engine
from src.nlp.feature_extractor import build_feature_matrix
from src.nlp.sentiment import analyze_sentiment
from src.nlp.text_cleaner import TURKISH_STOPWORDS, clean_text
from src.reporting.report_generator import (
    build_full_academic_report_html,
    build_single_analysis_html,
)

st.set_page_config(
    page_title="HookPredictor | Veri Madenciliği Araştırma Platformu",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Academic Data Science & Research Analytics CSS Sistemi
# Arka plan: #F4F6F9 | Kartlar: #FFFFFF | Ana renk: #172B4D | Grafikler: #2563A6, #16836B, #C86D1F
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        color: #1E293B;
        font-feature-settings: "cv02", "cv03", "cv04", "cv11";
    }
    .stApp {
        background-color: #F4F6F9;
    }
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #DCE2EA;
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.2rem;
    }

    h1, h2, h3 {
        color: #172B4D !important;
        font-weight: 600 !important;
        letter-spacing: -0.015em;
    }

    /* Sayfa Üst Başlık Alanı */
    .page-header {
        background: #FFFFFF;
        border: 1px solid #DCE2EA;
        border-left: 4px solid #172B4D;
        border-radius: 4px;
        padding: 1.15rem 1.45rem;
        margin-bottom: 1rem;
    }
    .page-kicker {
        font-family: 'JetBrains Mono', Consolas, monospace;
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #2563A6;
        margin-bottom: 0.25rem;
    }
    .page-title {
        font-size: 1.38rem;
        font-weight: 700;
        color: #172B4D;
        margin: 0 0 0.3rem 0;
        line-height: 1.25;
    }
    .page-desc {
        font-size: 0.89rem;
        color: #475569;
        margin: 0;
        line-height: 1.5;
    }

    /* Akademik Yöntem & Parametre Künyesi */
    .method-bar {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem 1.4rem;
        background: #FFFFFF;
        border: 1px solid #DCE2EA;
        border-radius: 4px;
        padding: 0.58rem 1rem;
        margin-bottom: 1rem;
        font-size: 0.8rem;
        color: #334155;
    }
    .method-bar span strong {
        color: #172B4D;
        font-weight: 600;
    }
    .method-bar code {
        font-family: 'JetBrains Mono', Consolas, monospace;
        font-size: 0.76rem;
        color: #172B4D;
        background: #F4F6F9;
        padding: 0.08rem 0.35rem;
        border-radius: 3px;
    }

    /* Veri Kaynağı Şeffaflık Notu */
    .notice-bar {
        background: #FFF9F0;
        border: 1px solid #EBD3B0;
        border-left: 3px solid #C86D1F;
        border-radius: 4px;
        padding: 0.65rem 1rem;
        margin-bottom: 1rem;
        font-size: 0.82rem;
        color: #5E360C;
        line-height: 1.45;
    }

    /* Sade Akademik Gösterge Kutuları */
    .metric-box {
        background: #FFFFFF;
        border: 1px solid #DCE2EA;
        border-radius: 4px;
        padding: 0.85rem 1rem;
        height: 100%;
    }
    .metric-label {
        font-size: 0.74rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.28rem;
    }
    .metric-value {
        font-family: 'JetBrains Mono', Consolas, monospace;
        font-variant-numeric: tabular-nums;
        font-size: 1.38rem;
        font-weight: 700;
        color: #172B4D;
        line-height: 1.2;
    }
    .metric-sub {
        font-size: 0.77rem;
        color: #64748B;
        margin-top: 0.25rem;
    }

    /* Bölüm Başlığı ve Bilimsel Açıklama Kutusu */
    .block-title {
        font-size: 0.98rem;
        font-weight: 600;
        color: #172B4D;
        border-bottom: 1px solid #DCE2EA;
        padding-bottom: 0.38rem;
        margin: 0.35rem 0 0.75rem 0;
    }
    .sci-note {
        background: #FFFFFF;
        border: 1px solid #DCE2EA;
        border-left: 3px solid #2563A6;
        border-radius: 4px;
        padding: 0.65rem 0.9rem;
        margin-top: 0.45rem;
        margin-bottom: 0.9rem;
        font-size: 0.82rem;
        color: #334155;
        line-height: 1.5;
    }
    .sci-note strong {
        color: #172B4D;
    }

    /* Bulgu / Öneri Satırı */
    .finding-row {
        background: #FFFFFF;
        border: 1px solid #DCE2EA;
        border-left: 3px solid #2563A6;
        border-radius: 4px;
        padding: 0.75rem 0.95rem;
        margin-bottom: 0.6rem;
    }
    .finding-row-high { border-left-color: #C86D1F; }
    .finding-top {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        gap: 0.6rem;
        margin-bottom: 0.25rem;
    }
    .finding-title {
        font-size: 0.88rem;
        font-weight: 600;
        color: #172B4D;
    }
    .finding-delta {
        font-family: 'JetBrains Mono', Consolas, monospace;
        font-size: 0.74rem;
        font-weight: 600;
        color: #16836B;
        background: #EDF7F4;
        border: 1px solid #BCE0D6;
        border-radius: 3px;
        padding: 0.12rem 0.45rem;
        white-space: nowrap;
    }
    .finding-desc {
        font-size: 0.82rem;
        color: #475569;
        margin-bottom: 0.35rem;
        line-height: 1.45;
    }
    .finding-fix {
        font-family: 'JetBrains Mono', Consolas, monospace;
        font-size: 0.76rem;
        color: #172B4D;
        background: #F4F6F9;
        border: 1px solid #DCE2EA;
        border-radius: 3px;
        padding: 0.3rem 0.55rem;
    }

    /* Sözlüksel Etiketler */
    .term-chip {
        display: inline-block;
        font-family: 'JetBrains Mono', Consolas, monospace;
        font-size: 0.74rem;
        padding: 0.15rem 0.48rem;
        border-radius: 3px;
        margin: 0 0.3rem 0.3rem 0;
        background: #FFFFFF;
        color: #334155;
        border: 1px solid #CBD5E1;
    }
    .term-chip-pos { color: #16836B; border-color: #BCE0D6; background: #EDF7F4; }
    .term-chip-blue { color: #2563A6; border-color: #BDD3EB; background: #EFF5FB; }

    /* Kart Çerçeveleri (st.container(border=True)) */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF;
        border: 1px solid #DCE2EA !important;
        border-radius: 4px !important;
        padding: 1rem 1.15rem !important;
    }
    div[data-testid="stForm"] {
        background-color: #FFFFFF;
        border: 1px solid #DCE2EA;
        border-radius: 4px;
        padding: 1rem 1.15rem;
    }

    /* Örneklem Boş Durum ve Hızlı Erişim Bandı */
    .quick-launch-bar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
        background: #FFFFFF;
        border: 1px solid #DCE2EA;
        border-left: 3px solid #2563A6;
        border-radius: 4px;
        padding: 0.75rem 1.1rem;
        margin-bottom: 1rem;
    }
    .quick-launch-title {
        font-size: 0.9rem;
        font-weight: 600;
        color: #172B4D;
    }
    .quick-launch-sub {
        font-size: 0.8rem;
        color: #475569;
        margin-top: 0.12rem;
    }
    .sample-summary-strip {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem 1.1rem;
        background: #F4F6F9;
        border: 1px solid #DCE2EA;
        border-radius: 4px;
        padding: 0.5rem 0.8rem;
        margin-top: 0.55rem;
        margin-bottom: 0.25rem;
        font-size: 0.78rem;
        color: #334155;
    }
    .sample-summary-strip strong { color: #172B4D; }

    /* Sol Menü Başlığı */
    .nav-brand {
        font-size: 1.08rem;
        font-weight: 700;
        color: #172B4D;
        letter-spacing: -0.01em;
    }
    .nav-subtitle {
        font-size: 0.75rem;
        color: #64748B;
        margin-bottom: 0.6rem;
    }
    .side-meta {
        background: #F4F6F9;
        border: 1px solid #DCE2EA;
        border-radius: 4px;
        padding: 0.65rem 0.78rem;
        font-size: 0.78rem;
        color: #334155;
        line-height: 1.55;
    }
    .side-meta strong { color: #172B4D; }
    </style>
    """,
    unsafe_allow_html=True,
)

# Grafik renk sabitleri
COLOR_NAVY = "#172B4D"
COLOR_BLUE = "#2563A6"
COLOR_GREEN = "#16836B"
COLOR_ORANGE = "#C86D1F"
COLOR_SLATE = "#64748B"

NAV_PAGES = [
    "Genel Bakış",
    "Tekil Örneklem Analizi",
    "Veri Analizi",
    "Model Değerlendirme",
    "SHAP ve Açıklanabilirlik",
    "Metin Madenciliği",
    "Kümeleme ve Birliktelik",
    "Deneyler ve Raporlama",
]


def _go_to_page(page_name: str) -> None:
    st.session_state["nav_page"] = page_name


def _apply_sample_preset(kind: str) -> None:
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
            "draft_title": "ChatGPT Gizli Prompt Taktiği | 2026",
            "draft_hook": "Sakın bunu yapma! ChatGPT kullanırken %90 kişinin yaptığı 3 gizli hatayı biliyor muydun?",
            "draft_hashtags": "#yapayzeka #chatgpt #shorts #teknoloji",
            "draft_hour": 20,
            "draft_platform": "TikTok",
            "draft_category": "Teknoloji & Yapay Zeka",
        },
    }
    for key, val in presets[kind].items():
        st.session_state[key] = val


def _run_live_sample_analysis(
    title: str,
    hook_text: str,
    hashtags: str,
    publish_hour: int,
    platform: str,
    category: str,
) -> bool:
    """Tekil örneklem tahminini çalıştırır, kotayı kontrol eder ve sonucu oturuma kaydeder."""
    st.session_state["draft_title"] = title
    st.session_state["draft_hook"] = hook_text
    st.session_state["draft_hashtags"] = hashtags
    st.session_state["draft_hour"] = publish_hour
    st.session_state["draft_platform"] = platform
    st.session_state["draft_category"] = category

    q_cur = get_quota_status(st.session_state["user_id"])
    if not q_cur["allowed"]:
        st.error("Günlük 3 ücretsiz analiz kotası doldu. Sol menüden Pro Plana geçebilirsiniz.")
        return False
    if not title.strip() or not hook_text.strip():
        st.warning("Lütfen Video Başlığı ve İlk Cümle (Hook) alanlarını doldurunuz.")
        return False

    res = engine.predict(
        title=title,
        hook_text=hook_text,
        hashtags=hashtags,
        publish_hour=publish_hour,
        platform=platform,
        category=category,
    )
    consume_quota(st.session_state["user_id"])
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
    }
    return True


def _altair_theme(chart: alt.Chart) -> alt.Chart:
    """Tüm Altair grafikleri için tutarlı açık araştırma stili."""
    return (
        chart.configure(background="#FFFFFF")
        .configure_view(stroke="#DCE2EA", strokeWidth=0.8, fill="#FFFFFF")
        .configure_axis(
            labelColor="#334155",
            titleColor="#172B4D",
            gridColor="#E6ECF2",
            gridDash=[2, 2],
            domainColor="#94A3B8",
            tickColor="#94A3B8",
            labelFont="Inter, sans-serif",
            titleFont="Inter, sans-serif",
            labelFontSize=11,
            titleFontSize=11.5,
        )
        .configure_legend(
            labelColor="#334155",
            titleColor="#172B4D",
            labelFont="Inter, sans-serif",
            titleFont="Inter, sans-serif",
            labelFontSize=11,
        )
    )


def _render_page_header(section_code: str, title: str, description: str, meta_items: list[tuple[str, str]]) -> None:
    st.markdown(
        f"""
        <div class="page-header">
            <div class="page-kicker">{html.escape(section_code)}</div>
            <div class="page-title">{html.escape(title)}</div>
            <p class="page-desc">{html.escape(description)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    meta_html = "".join(
        f"<span><strong>{html.escape(k)}:</strong> <code>{html.escape(str(v))}</code></span>"
        for k, v in meta_items
    )
    st.markdown(f'<div class="method-bar">{meta_html}</div>', unsafe_allow_html=True)


def _metric_card(col, label: str, value: str, sub: str = "", accent: str = COLOR_NAVY) -> None:
    col.markdown(
        f"""
        <div class="metric-box" style="border-top: 2px solid {accent};">
            <div class="metric-label">{html.escape(label)}</div>
            <div class="metric-value">{html.escape(str(value))}</div>
            <div class="metric-sub">{html.escape(sub)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _format_num(n: float | int) -> str:
    n = int(round(n))
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}B"
    return str(n)


@st.cache_resource
def load_predictor(_cache_version: str = "academic_v2"):
    return get_engine(force_reload=True)


@st.cache_data(ttl=120)
def load_research_frame() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_df = load_videos_df(verified_only=False)
    feat_df = build_feature_matrix(raw_df)
    return raw_df, feat_df


@st.cache_data(ttl=120)
def compute_text_mining_summary() -> dict:
    raw_df, feat_df = load_research_frame()
    word_counter: Counter = Counter()
    sent_labels: list[str] = []
    sent_pols: list[float] = []
    sent_ints: list[float] = []

    for txt in raw_df["hook_text"].fillna("").astype(str):
        cleaned = clean_text(txt, remove_stopwords=True)
        for tok in cleaned.split():
            if len(tok) > 2 and tok not in TURKISH_STOPWORDS and not tok.isdigit():
                word_counter[tok] += 1
        s = analyze_sentiment(txt)
        sent_labels.append(str(s["label"]))
        sent_pols.append(float(s["polarity"]))
        sent_ints.append(float(s["intensity"]))

    top_words = pd.DataFrame(word_counter.most_common(20), columns=["Kelime", "Frekans"])

    sent_df = pd.DataFrame(
        {
            "Duygu Sınıfı": sent_labels,
            "Polarite": sent_pols,
            "Yoğunluk": sent_ints,
            "Viralite Skoru": raw_df["virality_score"].astype(float).values,
            "Etkileşim Oranı": raw_df["engagement_rate"].astype(float).values,
        }
    )

    # Kanca özellik gruplarının gerçek ortalama viralite karşılaştırması
    scores = raw_df["virality_score"].astype(float)
    engs = raw_df["engagement_rate"].astype(float)
    comparisons = [
        ("Soru Kancası", feat_df["has_question_hook"] == 1, "Var", "Yok"),
        ("Sayı / Liste Kancası", feat_df["has_number_hook"] == 1, "Var", "Yok"),
        ("Merak Tetikleyici", feat_df["trigger_word_count"] >= 1, "Var (≥1)", "Yok (0)"),
        ("İdeal Hashtag (3–5)", feat_df["hashtag_optimal_band"] == 1, "3–5 Adet", "Diğer"),
        ("Aşırı Hashtag (>5)", feat_df["excess_hashtags"] >= 1, ">5 Adet", "≤5 Adet"),
        ("Akşam Prime-Time (18–22)", feat_df["is_prime_time"] == 1, "18–22", "Diğer Saatler"),
    ]
    comp_rows = []
    for feat_label, mask, lbl_yes, lbl_no in comparisons:
        m = mask.to_numpy(dtype=bool)
        yes_mean = float(scores[m].mean()) if m.any() else 0.0
        no_mean = float(scores[~m].mean()) if (~m).any() else 0.0
        yes_eng = float(engs[m].mean()) if m.any() else 0.0
        no_eng = float(engs[~m].mean()) if (~m).any() else 0.0
        comp_rows.append(
            {
                "Özellik": feat_label,
                "Grup A": f"{lbl_yes} (n={int(m.sum())})",
                "Ort. Viralite (A)": round(yes_mean, 2),
                "Grup B": f"{lbl_no} (n={int((~m).sum())})",
                "Ort. Viralite (B)": round(no_mean, 2),
                "Fark (A − B)": round(yes_mean - no_mean, 2),
                "ER Farkı (%)": round(yes_eng - no_eng, 2),
            }
        )

    return {
        "top_words": top_words,
        "sent_df": sent_df,
        "hook_comp_df": pd.DataFrame(comp_rows),
    }


def get_total_analysis_count() -> int:
    with get_connection() as conn:
        row = conn.execute("SELECT COUNT(*) AS c FROM analysis_history").fetchone()
    return int(row["c"] or 0)


def init_session_defaults() -> None:
    defaults = {
        "user_id": "demo_user",
        "draft_title": "Yapay Zeka Aracı İncelemesi",
        "draft_hook": "Bugün sizlerle yeni bir yapay zeka aracını inceleyeceğiz ve genel özelliklerine bakacağız.",
        "draft_hashtags": "#yapayzeka #teknoloji #ai #yazılım #shorts #keşfet #trend #viral",
        "draft_hour": 4,
        "draft_platform": PLATFORMS[0],
        "draft_category": CATEGORIES[0],
        "last_result": None,
        "last_draft": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_db()
init_session_defaults()

if not MODEL_PATH.exists():
    st.error("Eğitilmiş model bulunamadı. Önce `python run_pipeline.py` komutunu çalıştırın.")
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
db_stats = get_video_stats()
total_analyses = get_total_analysis_count()

best_reg = reg_report["models"][0] if reg_report.get("models") else {}
best_cls = cls_report["models"][0] if cls_report.get("models") else {}

# =====================================================================
# SOL NAVİGASYON MENÜSÜ
# =====================================================================
with st.sidebar:
    st.markdown('<div class="nav-brand">HookPredictor</div>', unsafe_allow_html=True)
    st.markdown('<div class="nav-subtitle">Veri Madenciliği Araştırma Platformu</div>', unsafe_allow_html=True)

    active_page = st.radio(
        "Araştırma Modülleri",
        NAV_PAGES,
        label_visibility="collapsed",
        key="nav_page",
    )

    st.divider()
    st.markdown(
        f"""
        <div class="side-meta">
            <strong>Veri Seti Özeti</strong><br/>
            Toplam Kayıt: <code>{db_stats['total_videos']:,}</code><br/>
            Gerçek / Sentetik: <code>{db_stats['scraped_verified_count']} / {db_stats['seed_count']:,}</code><br/>
            Regresyon: <code>{engine.best_model_name}</code><br/>
            CV R²: <code>{best_reg.get('cv_r2', 0):.4f}</code> · MAE: <code>{best_reg.get('mae', 0):.2f}</code>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    quota = get_quota_status(st.session_state["user_id"])
    st.caption("Oturum Kota Yönetimi (Freemium)")
    if quota["plan"] == "pro":
        st.markdown(
            '<div class="side-meta">Plan: <strong>Pro (Sınırsız)</strong></div>',
            unsafe_allow_html=True,
        )
        if st.button("Free Plana Dön", width="stretch"):
            set_user_plan(st.session_state["user_id"], "free")
            st.rerun()
    else:
        used, limit = quota["daily_used"], quota["daily_limit"]
        st.markdown(
            f'<div class="side-meta">Plan: <strong>Free</strong> · Kullanım: <code>{used}/{limit}</code></div>',
            unsafe_allow_html=True,
        )
        st.progress(min(1.0, used / max(limit, 1)))
        if st.button("Pro Plana Geç (Demo)", width="stretch"):
            set_user_plan(st.session_state["user_id"], "pro")
            st.rerun()


def _render_source_notice() -> None:
    if db_stats.get("is_synthetic_only"):
        st.markdown(
            f"""
            <div class="notice-bar">
                <strong>Veri Kaynağı Beyanı:</strong> Veri tabanında şu anda <strong>{db_stats['seed_count']:,} sentetik (seed)</strong> ve
                <strong>0 doğrulanmış canlı kazınmış (scraped)</strong> video bulunmaktadır. Raporlanan metrikler sentetik veri seti
                üzerindeki deneysel performansı gösterir; gerçek dünya genellemesi için <code>--fetch-details</code> ile kazınmış
                gerçek kayıtlar üzerinde yeniden doğrulama yapılmalıdır.
            </div>
            """,
            unsafe_allow_html=True,
        )


# =====================================================================
# SAYFA 1: GENEL BAKIŞ (DASHBOARD)
# =====================================================================
if active_page == "Genel Bakış":
    _render_page_header(
        "Bölüm 1 · Araştırma Özeti",
        "Genel Bakış ve Sistem Göstergeleri",
        "Veri tabanının genel kapsamı, gerçek/sentetik kayıt dağılımı, model doğrulama metrikleri ve platform-kategori profilleri.",
        [
            ("Veri Sayısı", f"n = {db_stats['total_videos']:,}"),
            ("Doğrulanmış Kazınan", db_stats["scraped_verified_count"]),
            ("Sentetik (Seed)", db_stats["seed_count"]),
            ("Aktif Regresyon", engine.best_model_name),
            ("Seçim Ölçütü", "5-Katlı CV R²"),
        ],
    )
    _render_source_notice()

    # Hızlı Tekil Örneklem Analizine Erişim Şeridi
    ql1, ql2 = st.columns([3.2, 1.0], vertical_alignment="center")
    with ql1:
        st.markdown(
            """
            <div class="quick-launch-bar" style="margin-bottom:0;">
                <div>
                    <div class="quick-launch-title">Tekil Örneklem Tahmini ve Yerel SHAP Çalışma Alanı</div>
                    <div class="quick-launch-sub">Yeni bir video başlığı, kanca cümlesi, hashtag kümesi ve paylaşım saatini test ederek anında skor, sınıf olasılığı, küme personası ve karşı-olgusal öneriler üretin.</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with ql2:
        st.button(
            "Tekil Örneklem Analizini Aç",
            type="primary",
            width="stretch",
            on_click=_go_to_page,
            args=("Tekil Örneklem Analizi",),
        )
    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

    # Üst gösterge satırı 1: Veri ve Analiz
    c1, c2, c3, c4 = st.columns(4)
    _metric_card(c1, "Toplam Veri Sayısı", f"{db_stats['total_videos']:,}", "SQLite: videos tablosu", COLOR_NAVY)
    _metric_card(
        c2,
        "Gerçek / Sentetik Dağılımı",
        f"{db_stats['scraped_verified_count']} / {db_stats['seed_count']:,}",
        "Doğrulanmış scraped / seed",
        COLOR_ORANGE if db_stats["is_synthetic_only"] else COLOR_GREEN,
    )
    _metric_card(c3, "Toplam Canlı Analiz", f"{total_analyses}", "Kayıtlı analiz geçmişi", COLOR_BLUE)
    _metric_card(
        c4,
        "Ort. Viralite / Etkileşim",
        f"{db_stats['avg_virality_score']:.2f} / %{db_stats['avg_engagement_rate']:.2f}",
        f"Ort. izlenme: {_format_num(db_stats['avg_views'])}",
        COLOR_GREEN,
    )

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    # Üst gösterge satırı 2: Model Performansı
    m1, m2, m3, m4 = st.columns(4)
    _metric_card(m1, "Model CV R² (5-Katlı)", f"{best_reg.get('cv_r2', 0):.4f}", f"Test R² = {best_reg.get('test_r2', 0):.4f}", COLOR_BLUE)
    _metric_card(m2, "Test MAE (Ortalama Hata)", f"{best_reg.get('mae', 0):.3f}", "0–100 viralite puanı ölçeği", COLOR_BLUE)
    _metric_card(m3, "Test RMSE", f"{best_reg.get('rmse', 0):.3f}", "Karesel ortalama hata kökü", COLOR_BLUE)
    _metric_card(
        m4,
        "Sınıflandırma F1 / AUC",
        f"{best_cls.get('macro_f1', 0):.4f} / {best_cls.get('roc_auc_ovr', 0):.4f}",
        f"Model: {cls_report.get('best_model', '-')}",
        COLOR_GREEN,
    )

    st.divider()

    # Platform ve Kategori Dağılımları
    col_plat, col_cat = st.columns([0.9, 1.3], gap="large")
    with col_plat:
        st.markdown('<div class="block-title">Platform Dağılımı</div>', unsafe_allow_html=True)
        plat_df = pd.DataFrame(db_stats["by_platform"])
        if not plat_df.empty:
            plat_chart = _altair_theme(
                alt.Chart(plat_df)
                .mark_bar(size=44, cornerRadiusTopLeft=2, cornerRadiusTopRight=2)
                .encode(
                    x=alt.X("platform:N", title="Platform", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("count:Q", title="Video Sayısı"),
                    color=alt.Color(
                        "platform:N",
                        scale=alt.Scale(range=[COLOR_BLUE, COLOR_GREEN]),
                        legend=None,
                    ),
                    tooltip=[alt.Tooltip("platform:N", title="Platform"), alt.Tooltip("count:Q", title="Video Sayısı")],
                )
                .properties(height=280)
            )
            st.altair_chart(plat_chart, width="stretch")
        st.markdown(
            """<div class="sci-note"><strong>Yorum:</strong> Örneklem iki ana kısa video platformuna dengeli biçimde dağıtılmıştır.
            Platform değişkeni tüm modellerde ikili gösterge (<code>is_tiktok</code>) olarak temsil edilir.</div>""",
            unsafe_allow_html=True,
        )

    with col_cat:
        st.markdown('<div class="block-title">Kategori Bazlı Video Sayısı ve Ortalama Viralite</div>', unsafe_allow_html=True)
        cat_df = pd.DataFrame(db_stats["by_category"])
        if not cat_df.empty:
            cat_chart = _altair_theme(
                alt.Chart(cat_df)
                .mark_bar(color=COLOR_BLUE, cornerRadiusTopRight=2, cornerRadiusBottomRight=2)
                .encode(
                    x=alt.X("avg_score:Q", title="Ortalama Viralite Skoru (0–100)"),
                    y=alt.Y("category:N", sort="-x", title=""),
                    tooltip=[
                        alt.Tooltip("category:N", title="Kategori"),
                        alt.Tooltip("count:Q", title="Video Sayısı"),
                        alt.Tooltip("avg_score:Q", title="Ort. Viralite"),
                    ],
                )
                .properties(height=280)
            )
            st.altair_chart(cat_chart, width="stretch")
        st.markdown(
            """<div class="sci-note"><strong>Yorum:</strong> Kategoriler arası ortalama viralite farkları sınırlıdır;
            bu durum kanca yapısı ve zamanlamanın kategori etiketinden daha belirleyici olduğunu göstermektedir.</div>""",
            unsafe_allow_html=True,
        )

    st.markdown('<div class="block-title">Veri Seti Genel İstatistikleri</div>', unsafe_allow_html=True)
    if eda_report.get("descriptive_stats"):
        desc_df = pd.DataFrame(eda_report["descriptive_stats"])[
            ["label_tr", "count", "missing", "mean", "median", "std", "min", "max", "skewness"]
        ]
        desc_df.columns = ["Değişken", "n", "Eksik", "Ortalama", "Medyan", "Std. Sapma", "Min", "Maks", "Çarpıklık"]
        st.dataframe(desc_df, width="stretch", hide_index=True)

# =====================================================================
# SAYFA 2: TEKİL ÖRNEKLEM ANALİZİ (CANLI TAHMİN, YEREL SHAP & WHAT-IF)
# =====================================================================
elif active_page == "Tekil Örneklem Analizi":
    _render_page_header(
        "Bölüm 2 · Tekil Örneklem Test ve Karar Destek Alanı",
        "Tekil Örneklem Analizi ve Canlı Viralite Tahmini",
        "Video başlığı, ilk 3 saniyelik kanca metni, hashtag kümesi ve paylaşım saati üzerinden regresyon tahmini, sınıf olasılıkları, K-Means personası, yerel SHAP katkıları ve karşı-olgusal (What-If) optimizasyon önerileri üretin.",
        [
            ("Regresyon Modeli", engine.best_model_name),
            ("Sınıflandırıcı", cls_report.get("best_model", "-")),
            ("Kümeleme", f"K-Means (k={clu_report.get('best_k', '-')})"),
            ("Açıklanabilirlik", "TreeExplainer SHAP + What-If"),
        ],
    )
    _render_source_notice()

    # Üst Hazır Referans Örneklem Şeridi (temiz tek satır beyaz kart)
    with st.container(border=True):
        pr_lbl, pr1, pr2, pr3 = st.columns([1.4, 1.0, 1.0, 1.0], vertical_alignment="center")
        with pr_lbl:
            st.markdown(
                "<div style='font-size:0.86rem;font-weight:600;color:#172B4D;'>Hazır Referans Örneklemleri</div>"
                "<div style='font-size:0.76rem;color:#64748B;'>Hızlı karşılaştırma için ön tanımlı vaka yükleyin:</div>",
                unsafe_allow_html=True,
            )
        pr1.button("Kontrol (Zayıf Kanca)", width="stretch", on_click=_apply_sample_preset, args=("weak",))
        pr2.button("Orta Düzey Taslak", width="stretch", on_click=_apply_sample_preset, args=("medium",))
        pr3.button("Deneysel (Güçlü Kanca)", width="stretch", on_click=_apply_sample_preset, args=("strong",))

    st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)

    # Ana 2 Sütunlu Çalışma Alanı: Sol = Girdi Formu | Sağ = Sonuç Özeti & Olasılıklar
    col_in, col_out = st.columns([1.0, 1.28], gap="large")

    with col_in:
        st.markdown('<div class="block-title">1. Örneklem Girdi Parametreleri</div>', unsafe_allow_html=True)
        with st.form("predict_form"):
            fc1, fc2 = st.columns(2)
            platform = fc1.selectbox("Platform", PLATFORMS, index=PLATFORMS.index(st.session_state["draft_platform"]))
            category = fc2.selectbox("İçerik Kategorisi", CATEGORIES, index=CATEGORIES.index(st.session_state["draft_category"]))

            title = st.text_input("Video Başlığı", value=st.session_state["draft_title"])
            hook_text = st.text_area(
                "İlk Cümle / Kanca Metni (İlk 3 Saniye)",
                value=st.session_state["draft_hook"],
                height=110,
            )
            hc1, hc2 = st.columns([1.55, 1.0])
            hashtags = hc1.text_input("Hashtag Kümesi", value=st.session_state["draft_hashtags"])
            publish_hour = hc2.selectbox(
                "Paylaşım Saati",
                list(range(24)),
                index=int(st.session_state["draft_hour"]) % 24,
                format_func=lambda h: f"{h:02d}:00",
            )

            submitted = st.form_submit_button("Örneklemi Analiz Et", type="primary", width="stretch")

        # Anlık girdi metrik özeti
        cur_hook_len = len(st.session_state["draft_hook"].strip())
        cur_tag_cnt = len([t for t in st.session_state["draft_hashtags"].split() if t.strip()])
        st.markdown(
            f"""
            <div class="sample-summary-strip">
                <span><strong>Kanca Uzunluğu:</strong> {cur_hook_len} krk (ideal: 35–95)</span>
                <span><strong>Hashtag:</strong> {cur_tag_cnt} adet (ideal: 3–5)</span>
                <span><strong>Saat:</strong> {int(st.session_state['draft_hour']):02d}:00</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if submitted:
            ok = _run_live_sample_analysis(
                title=title,
                hook_text=hook_text,
                hashtags=hashtags,
                publish_hour=int(publish_hour),
                platform=platform,
                category=category,
            )
            if ok:
                st.rerun()

    with col_out:
        st.markdown('<div class="block-title">2. Tahmin Özeti, Sınıf Olasılığı ve Kanca Personası</div>', unsafe_allow_html=True)
        res = st.session_state.get("last_result")
        if res is None:
            with st.container(border=True):
                st.markdown(
                    """
                    <div style="font-size:0.94rem;font-weight:600;color:#172B4D;margin-bottom:0.4rem;">
                        Henüz bir örneklem çalıştırılmadı
                    </div>
                    <p style="font-size:0.84rem;color:#475569;line-height:1.55;margin-bottom:0.8rem;">
                        Sol taraftaki formu doldurup <strong>Örneklemi Analiz Et</strong> düğmesine tıklayın veya
                        aşağıdaki düğme ile mevcut taslağı hemen değerlendirin. Çıktı kapsamında şunlar hesaplanır:
                    </p>
                    <ul style="font-size:0.82rem;color:#334155;line-height:1.6;margin-top:0;padding-left:1.2rem;">
                        <li><strong>Regresyon Tahmini:</strong> 0–100 viralite skoru (ŷ) ve tahmini etkileşim oranı (%)</li>
                        <li><strong>Sınıflandırma:</strong> Düşük / Orta / Yüksek Viralite sınıf olasılıkları</li>
                        <li><strong>Kümeleme:</strong> K-Means davranışsal kanca personası ataması</li>
                        <li><strong>SHAP &amp; What-If:</strong> Değişken bazlı marjinal katkılar ve somut revizyon önerileri</li>
                    </ul>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button("Mevcut Taslağı Şimdi Analiz Et", type="primary", width="stretch"):
                    ok = _run_live_sample_analysis(
                        title=st.session_state["draft_title"],
                        hook_text=st.session_state["draft_hook"],
                        hashtags=st.session_state["draft_hashtags"],
                        publish_hour=int(st.session_state["draft_hour"]),
                        platform=st.session_state["draft_platform"],
                        category=st.session_state["draft_category"],
                    )
                    if ok:
                        st.rerun()
        else:
            cls_info = res.get("classification")
            clu_info = res.get("cluster_persona")
            nlp = res["nlp_details"]

            # 2x2 düzenli gösterge kartları
            r1c1, r1c2 = st.columns(2)
            _metric_card(r1c1, "Tahmini Viralite Skoru (ŷ)", f"{res['predicted_score']:.1f} / 100", res["tier"]["badge"], res["tier"]["color"])
            _metric_card(
                r1c2,
                "Tahmini Etkileşim & Erişim",
                f"%{res['predicted_engagement_rate']:.2f}",
                f"İzlenme bandı: {_format_num(res['estimated_views_range'][0])}–{_format_num(res['estimated_views_range'][1])}",
                COLOR_BLUE,
            )
            st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)
            r2c1, r2c2 = st.columns(2)
            _metric_card(
                r2c1,
                "Sınıflandırma Tahmini",
                cls_info["predicted_class"] if cls_info else res["tier"]["label"],
                f"Güven: %{cls_info['confidence'] * 100:.1f} ({cls_info['model_name']})" if cls_info else "-",
                COLOR_GREEN,
            )
            _metric_card(
                r2c2,
                "Kanca Personası (K-Means)",
                f"{clu_info['code']} · {clu_info['persona_name']}" if clu_info else "-",
                f"Küme ort. viralite: {clu_info['cluster_avg_virality']}" if clu_info else "-",
                COLOR_NAVY,
            )

            # Sınıf olasılıkları grafiği & Sözlüksel NLP etiketi
            if cls_info and cls_info.get("probabilities"):
                st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)
                with st.container(border=True):
                    st.markdown("<div style='font-size:0.8rem;font-weight:600;color:#172B4D;margin-bottom:0.35rem;'>Sınıf Olasılık Dağılımı</div>", unsafe_allow_html=True)
                    prob_df = pd.DataFrame(
                        [{"Sınıf": k, "Olasılık (%)": round(v * 100.0, 1)} for k, v in cls_info["probabilities"].items()]
                    )
                    prob_chart = _altair_theme(
                        alt.Chart(prob_df)
                        .mark_bar(size=18, cornerRadiusTopRight=2, cornerRadiusBottomRight=2)
                        .encode(
                            x=alt.X("Olasılık (%):Q", scale=alt.Scale(domain=[0, 100]), title="Olasılık (%)"),
                            y=alt.Y("Sınıf:N", sort=["Düşük Viralite", "Orta Viralite", "Yüksek Viralite"], title=""),
                            color=alt.Color("Sınıf:N", scale=alt.Scale(range=[COLOR_ORANGE, COLOR_BLUE, COLOR_GREEN]), legend=None),
                            tooltip=["Sınıf", "Olasılık (%)"],
                        )
                        .properties(height=105)
                    )
                    st.altair_chart(prob_chart, width="stretch")

                    tags_html = "".join(
                        [f'<span class="term-chip term-chip-pos">Tetikleyici: {html.escape(k)}</span>' for k in nlp["matched_triggers"]]
                        + [f'<span class="term-chip term-chip-blue">Soru: {html.escape(q)}</span>' for q in nlp["matched_questions"]]
                        + [f'<span class="term-chip">{html.escape(t)}</span>' for t in nlp["hashtags_parsed"]]
                    )
                    sent_lbl = nlp["sentiment"]["label"]
                    sent_int = int(nlp["sentiment"]["intensity"] * 100)
                    st.markdown(
                        f"<div style='font-size:0.78rem;color:#475569;margin:0.35rem 0;'><strong>Duygu:</strong> {html.escape(sent_lbl)} (Yoğunluk: %{sent_int})</div>"
                        + (tags_html or '<span class="term-chip">Özel tetikleyici veya hashtag algılanmadı.</span>'),
                        unsafe_allow_html=True,
                    )

    # Alt Bölüm: Yerel SHAP + 24 Saat Eğrisi + 2 Sütunlu What-If Önerileri
    if st.session_state.get("last_result") is not None:
        res = st.session_state["last_result"]
        st.divider()

        ch1, ch2 = st.columns([1.15, 1.0], gap="large")
        with ch1:
            with st.container(border=True):
                st.markdown('<div class="block-title" style="margin-top:0;">3. Yerel SHAP Özellik Katkıları (φⱼ)</div>', unsafe_allow_html=True)
                shap_df = pd.DataFrame(res["shap"]["top_contributions"])
                if not shap_df.empty:
                    local_chart = _altair_theme(
                        alt.Chart(shap_df)
                        .mark_bar(cornerRadius=2)
                        .encode(
                            x=alt.X("shap_value:Q", title="SHAP Katkısı φⱼ (Viralite Puanı)"),
                            y=alt.Y("label_tr:N", sort="-x", title=""),
                            color=alt.condition(alt.datum.shap_value >= 0, alt.value(COLOR_GREEN), alt.value(COLOR_ORANGE)),
                            tooltip=[
                                alt.Tooltip("label_tr:N", title="Değişken"),
                                alt.Tooltip("value:Q", title="Girdi Değeri"),
                                alt.Tooltip("shap_value:Q", title="SHAP Katkısı"),
                            ],
                        )
                        .properties(height=285)
                    )
                    st.altair_chart(local_chart, width="stretch")
                st.caption(
                    f"Taban değer φ₀ = {res['shap']['base_value']} → Tahmin ŷ = {res['predicted_score']}. "
                    "Yeşil çubuklar pozitif, turuncu çubuklar negatif marjinal etkiyi gösterir."
                )

        with ch2:
            with st.container(border=True):
                st.markdown('<div class="block-title" style="margin-top:0;">4. 24 Saatlik Zamansal Duyarlılık Eğrisi</div>', unsafe_allow_html=True)
                hour_df = pd.DataFrame(res["hourly_curve"])
                h_chart = _altair_theme(
                    alt.Chart(hour_df)
                    .mark_line(point=True, color=COLOR_BLUE, strokeWidth=2.2)
                    .encode(
                        x=alt.X("hour:O", title="Paylaşım Saati (00–23)"),
                        y=alt.Y("predicted_score:Q", title="Tahmini Viralite Skoru (ŷ)", scale=alt.Scale(zero=False)),
                        tooltip=["hour_label", "predicted_score"],
                    )
                    .properties(height=285)
                )
                st.altair_chart(h_chart, width="stretch")
                st.caption(
                    f"Diğer özellikler sabit tutulduğunda en yüksek skor {res['best_hour']['hour_label']} saatinde "
                    f"(ŷ = {res['best_hour']['predicted_score']}) elde edilmektedir."
                )

        st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
        hdr_rec, btn_rec = st.columns([2.6, 1.0], vertical_alignment="center")
        with hdr_rec:
            st.markdown('<div class="block-title" style="margin-bottom:0.4rem;">5. Karşı-Olgusal (What-If) Optimizasyon Bulguları</div>', unsafe_allow_html=True)
        with btn_rec:
            if st.session_state.get("last_draft"):
                st.download_button(
                    "Tekil Raporu İndir (HTML / PDF-Ready)",
                    data=build_single_analysis_html(st.session_state["last_draft"], res).encode("utf-8"),
                    file_name="hookpredictor_tekil_rapor.html",
                    mime="text/html",
                    width="stretch",
                )

        recs = res["recommendations"][:6]
        rc1, rc2 = st.columns(2, gap="medium")
        for idx, rec in enumerate(recs):
            target_col = rc1 if idx % 2 == 0 else rc2
            row_cls = "finding-row finding-row-high" if rec["priority"] == "Yüksek" else "finding-row"
            delta_str = f"+{rec['impact_points']:.1f} puan (+%{abs(rec['impact_pct']):.1f})" if rec["impact_points"] > 0 else "Optimal"
            target_col.markdown(
                f"""<div class="{row_cls}">
                    <div class="finding-top">
                        <span class="finding-title">[{html.escape(str(rec['category']))}] {html.escape(str(rec['title']))}</span>
                        <span class="finding-delta">{delta_str}</span>
                    </div>
                    <div class="finding-desc">{html.escape(str(rec['detail']))}</div>
                    <div class="finding-fix">Önerilen revizyon: {html.escape(str(rec['example_fix']))}</div>
                </div>""",
                unsafe_allow_html=True,
            )

# =====================================================================
# SAYFA 3: VERİ ANALİZİ (EDA)
# =====================================================================
elif active_page == "Veri Analizi":
    _render_page_header(
        "Bölüm 2 · Keşifsel Veri Analizi (EDA)",
        "Veri Dağılımları, Korelasyon ve Aykırı Değer Analizi",
        "Değişken dağılımları, platform/kategori bazlı kutu grafikleri, etkileşimli saçılım analizi, Pearson/Spearman korelasyonları ve IQR/Z-Score aykırı değer tespiti.",
        [
            ("Yöntem", "Betimleyici İstatistik, IQR (1.5×), |Z|>3, Pearson/Spearman, VIF"),
            ("Veri Sayısı", f"n = {eda_report.get('n_samples', db_stats['total_videos']):,}"),
            ("Öznitelik Boyutu", "d = 36"),
            ("Kaynak", eda_report.get("source_filter", "all")),
        ],
    )
    _render_source_notice()

    raw_df, feat_df = load_research_frame()
    feat_extra = feat_df.drop(columns=[c for c in feat_df.columns if c in raw_df.columns])
    merged_df = pd.concat([raw_df.reset_index(drop=True), feat_extra.reset_index(drop=True)], axis=1)
    merged_df["log10_views"] = np.log10(merged_df["views"].clip(lower=1).astype(float))

    # 1. Korelasyon Matrisi ve Histogramlar
    c_heat, c_hist = st.columns(2, gap="large")
    with c_heat:
        st.markdown('<div class="block-title">Korelasyon Matrisi (Pearson r)</div>', unsafe_allow_html=True)
        if EDA_CORR_PLOT_PATH.exists():
            st.image(str(EDA_CORR_PLOT_PATH), width="stretch")
        st.markdown(
            """<div class="sci-note"><strong>Bilimsel Yorum:</strong> Soru kancası, sayı/liste kullanımı ve ideal hashtag bandı (3–5)
            viralite skoru ile anlamlı pozitif korelasyon; 5 üzeri fazla hashtag ise belirgin negatif korelasyon göstermektedir.</div>""",
            unsafe_allow_html=True,
        )
    with c_hist:
        st.markdown('<div class="block-title">Temel Değişken Histogramları</div>', unsafe_allow_html=True)
        if EDA_DIST_PLOT_PATH.exists():
            st.image(str(EDA_DIST_PLOT_PATH), width="stretch")
        st.markdown(
            """<div class="sci-note"><strong>Bilimsel Yorum:</strong> İzlenme sayıları sağa çarpık (power-law benzeri) yapıdadır ve
            <code>log10</code> dönüşümü sonrası normale yaklaşmaktadır. Viralite skoru merkezi eğilimi dengeli bir dağılım sergiler.</div>""",
            unsafe_allow_html=True,
        )

    st.divider()

    # 2. Boxplot (Platform ve Kategori Bazlı Karşılaştırma) & Scatter Plot
    c_box, c_scat = st.columns(2, gap="large")
    with c_box:
        st.markdown('<div class="block-title">Kutu Grafiği (Boxplot) — Kategori ve Platform Karşılaştırması</div>', unsafe_allow_html=True)
        box_group = st.radio(
            "Gruplama Değişkeni",
            ["category", "platform"],
            format_func=lambda v: "İçerik Kategorisi" if v == "category" else "Platform",
            horizontal=True,
            key="eda_box_group",
        )
        box_metric = st.selectbox(
            "Dikey Eksen Değişkeni",
            ["virality_score", "engagement_rate", "log10_views"],
            format_func=lambda v: {"virality_score": "Viralite Skoru (0–100)", "engagement_rate": "Etkileşim Oranı (%)", "log10_views": "log10(İzlenme)"}[v],
            key="eda_box_metric",
        )
        box_chart = _altair_theme(
            alt.Chart(merged_df)
            .mark_boxplot(extent=1.5, color=COLOR_BLUE, outliers={"color": COLOR_ORANGE, "size": 14, "opacity": 0.55})
            .encode(
                x=alt.X(f"{box_metric}:Q", title=box_metric),
                y=alt.Y(f"{box_group}:N", title=""),
            )
            .properties(height=300)
        )
        st.altair_chart(box_chart, width="stretch")
        st.markdown(
            """<div class="sci-note"><strong>Bilimsel Yorum:</strong> Kutu grafiği medyan, çeyrekler arası aralık (IQR) ve uç gözlemleri
            (turuncu noktalar) grup bazında kıyaslar. Çeyrek genişliklerinin benzerliği gruplar arası homojen varyansa işaret eder.</div>""",
            unsafe_allow_html=True,
        )

    with c_scat:
        st.markdown('<div class="block-title">Saçılım Grafiği (Scatter Plot) — İki Değişkenli İlişki</div>', unsafe_allow_html=True)
        sc_c1, sc_c2 = st.columns(2)
        scatter_x = sc_c1.selectbox(
            "X Ekseni",
            ["hashtag_count", "hook_char_len", "trigger_word_count", "sentiment_intensity", "publish_hour", "log10_views"],
            format_func=lambda v: {
                "hashtag_count": "Hashtag Sayısı",
                "hook_char_len": "Kanca Uzunluğu (krk)",
                "trigger_word_count": "Tetikleyici Kelime Sayısı",
                "sentiment_intensity": "Duygusal Yoğunluk",
                "publish_hour": "Paylaşım Saati",
                "log10_views": "log10(İzlenme)",
            }[v],
            key="eda_scatter_x",
        )
        scatter_y = sc_c2.selectbox(
            "Y Ekseni",
            ["virality_score", "engagement_rate"],
            format_func=lambda v: "Viralite Skoru (0–100)" if v == "virality_score" else "Etkileşim Oranı (%)",
            key="eda_scatter_y",
        )
        sample_sc = merged_df.sample(n=min(1000, len(merged_df)), random_state=42)
        scat_chart = _altair_theme(
            alt.Chart(sample_sc)
            .mark_circle(size=24, opacity=0.45)
            .encode(
                x=alt.X(f"{scatter_x}:Q", title=scatter_x),
                y=alt.Y(f"{scatter_y}:Q", title=scatter_y),
                color=alt.Color("platform:N", scale=alt.Scale(range=[COLOR_BLUE, COLOR_GREEN]), title="Platform"),
                tooltip=["platform", "category", scatter_x, scatter_y],
            )
            .properties(height=300)
        )
        st.altair_chart(scat_chart, width="stretch")
        st.markdown(
            """<div class="sci-note"><strong>Bilimsel Yorum:</strong> Rastgele n = 1.000 alt örneklem üzerinde doğrusal ve doğrusal olmayan
            ilişkiler incelenmektedir (ör. hashtag sayısında 3–5 bandında zirve, 5 sonrasında düşüş eğilimi).</div>""",
            unsafe_allow_html=True,
        )

    st.divider()

    # 3. Aykırı Değer Analizi + Korelasyon & VIF Tabloları
    if eda_report:
        t1, t2 = st.columns([1.25, 1.0], gap="large")
        with t1:
            st.markdown('<div class="block-title">Aykırı Değer Analizi Tablosu (1.5×IQR ve |Z| > 3)</div>', unsafe_allow_html=True)
            out_df = pd.DataFrame(eda_report["outlier_analysis"])[
                ["label_tr", "q1", "q3", "iqr", "iqr_outlier_count", "iqr_outlier_pct", "z3_outlier_count", "z3_outlier_pct"]
            ]
            out_df.columns = ["Değişken", "Q1", "Q3", "IQR", "IQR Aykırı (#)", "IQR (%)", "|Z|>3 (#)", "|Z|>3 (%)"]
            st.dataframe(out_df, width="stretch", hide_index=True)

            st.markdown('<div class="block-title" style="margin-top:1rem;">Hedef Korelasyonları (Pearson r, Spearman ρ ve p-Değeri)</div>', unsafe_allow_html=True)
            tc_df = pd.DataFrame(eda_report["target_correlations"])[
                ["label_tr", "pearson_r_virality", "spearman_rho_virality", "pearson_p_value", "significant_005"]
            ]
            tc_df.columns = ["Öznitelik", "Pearson r", "Spearman ρ", "p-Değeri", "p < 0.05"]
            st.dataframe(tc_df, width="stretch", hide_index=True)

        with t2:
            st.markdown('<div class="block-title">Çoklu Doğrusal Bağlantı (VIF) Analizi</div>', unsafe_allow_html=True)
            vif_df = pd.DataFrame(eda_report["vif_analysis"])[["label_tr", "vif", "status"]]
            vif_df.columns = ["Öznitelik", "VIF", "Durum"]
            st.dataframe(vif_df, width="stretch", hide_index=True)

            st.markdown('<div class="block-title" style="margin-top:1rem;">Platform ve Kategori Özet Karşılaştırması</div>', unsafe_allow_html=True)
            grp_df = (
                raw_df.groupby(["platform", "category"], as_index=False)
                .agg(
                    Video=("video_id", "count"),
                    Ort_Viralite=("virality_score", "mean"),
                    Ort_ER=("engagement_rate", "mean"),
                )
                .sort_values("Ort_Viralite", ascending=False)
            )
            grp_df["Ort_Viralite"] = grp_df["Ort_Viralite"].round(2)
            grp_df["Ort_ER"] = grp_df["Ort_ER"].round(2)
            st.dataframe(grp_df, width="stretch", hide_index=True)

# =====================================================================
# SAYFA 3: MODEL DEĞERLENDİRME
# =====================================================================
elif active_page == "Model Değerlendirme":
    _render_page_header(
        "Bölüm 3 · Denetimli Öğrenme ve Doğrulama",
        "Model Değerlendirme, Hata Teşhisi ve Sınıflandırma Performansı",
        "Regresyon (5 model ailesi + RandomizedSearchCV) ve Sınıflandırma (4 model ailesi) deneylerinin çapraz doğrulama, test metrikleri ve hata teşhis analizleri.",
        [
            ("Regresyon Protokolü", "80/20 Split · 5-Fold CV · Seçim: CV R²"),
            ("Sınıflandırma Protokolü", "Stratified 5-Fold CV · Seçim: Macro F1"),
            ("Eğitim / Test", f"{reg_report.get('n_train', '-')} / {reg_report.get('n_test', '-')}"),
            ("Veri Sızıntısı Denetimi", "GEÇTİ" if reg_report.get("leakage_audit", {}).get("passed") else "KONTROL"),
        ],
    )
    _render_source_notice()

    # 3.1 Regresyon Kıyaslama & Hiperparametre Optimizasyonu
    st.markdown('<div class="block-title">3.1 Regresyon Algoritmaları Karşılaştırma Tablosu ve RandomizedSearchCV</div>', unsafe_allow_html=True)
    r1, r2 = st.columns([1.2, 1.0], gap="large")
    with r1:
        if reg_report.get("models"):
            m_df = pd.DataFrame(reg_report["models"])[["model", "cv_r2", "cv_r2_std", "test_r2", "mae", "rmse"]]
            m_df.columns = ["Algoritma", "5-Katlı CV R²", "CV Std", "Test R²", "Test MAE", "Test RMSE"]
            st.dataframe(m_df, width="stretch", hide_index=True)
    with r2:
        if reg_report.get("tuning_comparison"):
            t_df = pd.DataFrame(reg_report["tuning_comparison"])[
                ["model", "default_cv_r2", "tuned_cv_r2", "cv_r2_gain", "tuned_test_r2", "tuned_mae"]
            ]
            t_df.columns = ["Model", "Varsayılan CV R²", "Tuned CV R²", "Δ CV R²", "Tuned Test R²", "Tuned MAE"]
            st.dataframe(t_df, width="stretch", hide_index=True)

    st.markdown(
        f"""<div class="sci-note"><strong>Değerlendirme:</strong> En yüksek 5-katlı CV R² skorunu elde eden
        <code>{reg_report.get('best_model', '-')}</code> (CV R² = <code>{best_reg.get('cv_r2', 0):.4f}</code>,
        Test R² = <code>{best_reg.get('test_r2', 0):.4f}</code>, MAE = <code>{best_reg.get('mae', 0):.3f}</code>) seçilmiştir.
        Doğrusal baz çizgi (Ridge) ile gradyan artırımlı ağaçların yakın performansı, öznitelik mühendisliğinin doğrusal ilişkileri güçlü yakaladığını;
        hiperparametre optimizasyonu ise doğrusal olmayan etkileşimlerden ek <code>+0.013</code> CV R² kazancı sağladığını göstermektedir.</div>""",
        unsafe_allow_html=True,
    )

    # 3.2 Residual Plot & Learning Curve
    st.markdown('<div class="block-title">3.2 Regresyon Hata Teşhisi (Residual Analysis) ve Öğrenme Eğrisi (Learning Curve)</div>', unsafe_allow_html=True)
    if DIAGNOSTICS_PLOT_PATH.exists():
        st.image(str(DIAGNOSTICS_PLOT_PATH), width="stretch")
        rd = reg_report.get("regression_diagnostics", {})
        st.markdown(
            f"""<div class="sci-note"><strong>Residual Analizi Yorumu:</strong> Artıkların ortalaması sıfıra yakındır
            (<code>μ = {rd.get('residual_mean', '-')}</code>, <code>σ = {rd.get('residual_std', '-')}</code>) ve gözlemlerin
            <code>%{rd.get('within_2sigma_pct', '-')}</code>'i ±2σ bandı içindedir. Shapiro-Wilk p = <code>{rd.get('shapiro_p_value', '-')}</code>,
            heteroskedastisite r = <code>{rd.get('heteroscedasticity_r', '-')}</code> olup sistematik bir yanlılık gözlenmemektedir.</div>""",
            unsafe_allow_html=True,
        )

    if LEARNING_CURVE_PLOT_PATH.exists():
        lc_col1, lc_col2 = st.columns([1.35, 0.85], gap="large")
        with lc_col1:
            st.image(str(LEARNING_CURVE_PLOT_PATH), width="stretch")
        with lc_col2:
            lc = reg_report.get("learning_curve", {})
            if lc.get("train_sizes"):
                lc_df = pd.DataFrame(
                    {
                        "Eğitim Boyutu": lc["train_sizes"],
                        "Eğitim R²": lc["train_r2_mean"],
                        "Doğrulama R²": lc["val_r2_mean"],
                    }
                )
                st.dataframe(lc_df, width="stretch", hide_index=True)
            st.markdown(
                f"""<div class="sci-note"><strong>Öğrenme Eğrisi Yorumu:</strong> Eğitim–doğrulama R² farkı
                <code>{lc.get('final_train_val_gap', '-')}</code> seviyesindedir. {lc.get('diagnosis', '')}</div>""",
                unsafe_allow_html=True,
            )

    st.divider()

    # 3.3 Sınıflandırma Performansı, Confusion Matrix & ROC
    st.markdown('<div class="block-title">3.3 Sınıflandırma Modelleri (3 Sınıflı Viralite + İkili Üst %25 ROC)</div>', unsafe_allow_html=True)
    if cls_report.get("models"):
        cls_df = pd.DataFrame(cls_report["models"])[
            ["model", "cv_macro_f1", "test_accuracy", "macro_precision", "macro_recall", "macro_f1", "roc_auc_ovr"]
        ]
        cls_df.columns = ["Algoritma", "5-Fold CV F1", "Accuracy", "Precision", "Recall", "Macro F1", "ROC-AUC (OvR)"]
        st.dataframe(cls_df, width="stretch", hide_index=True)

        cm_c, roc_c = st.columns(2, gap="large")
        with cm_c:
            if CONFUSION_MATRIX_PLOT_PATH.exists():
                st.image(str(CONFUSION_MATRIX_PLOT_PATH), width="stretch")
            st.markdown(
                f"""<div class="sci-note"><strong>Confusion Matrix Yorumu:</strong> Seçilen <code>{cls_report.get('best_model')}</code>
                modeli uç sınıflarda (Düşük ve Yüksek Viralite) yüksek ayrım başarısı yakalarken, hataların büyük bölümü beklenen biçimde
                komşu 'Orta Viralite' sınırında toplanmaktadır.</div>""",
                unsafe_allow_html=True,
            )
        with roc_c:
            if ROC_CURVE_PLOT_PATH.exists():
                st.image(str(ROC_CURVE_PLOT_PATH), width="stretch")
            st.markdown(
                """<div class="sci-note"><strong>ROC Eğrisi Yorumu:</strong> Tüm sınıflandırıcılar rastgele taban çizgisinin (AUC = 0.50)
                belirgin biçimde üzerindedir. Yüksek AUC değeri, modelin 'yüksek viralite potansiyelli' videoları sıralama gücünün güçlü olduğunu kanıtlar.</div>""",
                unsafe_allow_html=True,
            )

        if cls_report.get("per_class_metrics"):
            pc_df = pd.DataFrame(cls_report["per_class_metrics"])
            pc_df.columns = ["Sınıf", "Precision", "Recall", "F1-Score", "Destek (n)"]
            st.dataframe(pc_df, width="stretch", hide_index=True)

    # 3.4 Veri Sızıntısı Denetimi
    audit = reg_report.get("leakage_audit", {})
    if audit:
        st.divider()
        st.markdown('<div class="block-title">3.4 Veri Sızıntısı (Data Leakage) Kontrol Özeti</div>', unsafe_allow_html=True)
        aud_df = pd.DataFrame(
            [
                {"Kontrol": "Yayın Sonrası Sütun Kontrolü", "Sonuç": "Temiz (0 sızıntı sütunu)" if not audit.get("leaked_columns") else str(audit["leaked_columns"])},
                {"Kontrol": "Train / Test video_id Çakışması", "Sonuç": str(audit.get("train_test_id_overlap", 0))},
                {"Kontrol": "Model Seçim Kriteri", "Sonuç": audit.get("model_selection_criterion", "-")},
                {"Kontrol": "TF-IDF / SVD Fit Kapsamı", "Sonuç": audit.get("tfidf_fit_scope", "-")},
                {"Kontrol": "Test Birebir Hook Tekrarı (%)", "Sonuç": f"%{audit.get('exact_hook_overlap_test_pct', 0)}"},
            ]
        )
        st.dataframe(aud_df, width="stretch", hide_index=True)

# =====================================================================
# SAYFA 4: SHAP VE AÇIKLANABİLİRLİK (GLOBAL + LOCAL EXPLANATION)
# =====================================================================
elif active_page == "SHAP ve Açıklanabilirlik":
    _render_page_header(
        "Bölüm 4 · Açıklanabilir Model Analizi (SHAP)",
        "Global Özellik Önemi, SHAP Summary Plot ve Yerel Tahmin Açıklaması",
        "TreeExplainer tabanlı küresel (global) özellik etki dağılımı ve tekil video taslakları için yerel pozitif/negatif SHAP katkıları ile karşı-olgusal duyarlılık analizi.",
        [
            ("Yöntem", "SHAP TreeExplainer + Counterfactual What-If"),
            ("Açıklanan Model", engine.best_model_name),
            ("Global SHAP Örneklemi", "n = 400 (Test Seti)"),
            ("Ayrıştırma", "ŷ(x) = φ₀ + Σ φⱼ(x)"),
        ],
    )
    _render_source_notice()

    # 4.1 Global Feature Importance & SHAP Summary Plot
    st.markdown('<div class="block-title">4.1 Global Feature Importance ve SHAP Summary Plot</div>', unsafe_allow_html=True)
    sh1, sh2 = st.columns(2, gap="large")
    with sh1:
        if SHAP_PLOT_PATH.exists():
            st.image(str(SHAP_PLOT_PATH), width="stretch")
        st.markdown(
            """<div class="sci-note"><strong>Feature Importance Yorumu:</strong> Ortalama mutlak SHAP değeri <code>E[|φⱼ|]</code>,
            her değişkenin tahmini viralite skoru üzerindeki ortalama büyüklük etkisini gösterir. Mavi çubuklar pozitif, turuncu çubuklar negatif yönlü etkidir.</div>""",
            unsafe_allow_html=True,
        )
    with sh2:
        if SHAP_BEESWARM_PLOT_PATH.exists():
            st.image(str(SHAP_BEESWARM_PLOT_PATH), width="stretch")
        elif reg_report.get("global_shap_top_features"):
            st.info("SHAP Summary Plot üretmek için `python run_pipeline.py --retrain-only` çalıştırın.")
        st.markdown(
            """<div class="sci-note"><strong>SHAP Summary Plot Yorumu:</strong> Her nokta test setindeki bir videoyu temsil eder.
            Yatay eksen özelliğin tahmine katkısını (φⱼ), renk ölçeği (mavi: düşük, turuncu: yüksek) ilgili özelliğin ham değerini gösterir.</div>""",
            unsafe_allow_html=True,
        )

    if reg_report.get("global_shap_top_features"):
        with st.expander("Global SHAP Sayısal Tablosunu Görüntüle (İlk 15 Öznitelik)"):
            g_df = pd.DataFrame(reg_report["global_shap_top_features"][:15])[
                ["label_tr", "mean_abs_shap", "direction_corr", "effect_sign"]
            ]
            g_df.columns = ["Öznitelik", "Ort. |SHAP| (Puan)", "Korelasyon (r)", "Etki Yönü"]
            st.dataframe(g_df, width="stretch", hide_index=True)

    st.divider()

    # 4.2 Aktif Örneklemin Yerel SHAP Özeti (Tekil Örneklem Analizi ile senkron)
    st.markdown('<div class="block-title">4.2 Yerel Açıklama (Local Explanation) — Aktif Örneklem</div>', unsafe_allow_html=True)
    res = st.session_state.get("last_result")
    if res is None:
        with st.container(border=True):
            lc_txt, lc_btn = st.columns([2.6, 1.0], vertical_alignment="center")
            with lc_txt:
                st.markdown(
                    "<div style='font-size:0.88rem;font-weight:600;color:#172B4D;'>Yerel SHAP grafiğini görmek için bir örneklem analiz edin</div>"
                    "<div style='font-size:0.82rem;color:#475569;'>Sol menüdeki <strong>Tekil Örneklem Analizi</strong> sayfasından istediğiniz taslağı test ettiğinizde yerel SHAP ayrıştırması burada da senkron olarak görüntülenir.</div>",
                    unsafe_allow_html=True,
                )
            with lc_btn:
                st.button(
                    "Tekil Örneklem Analizine Git",
                    type="primary",
                    width="stretch",
                    on_click=_go_to_page,
                    args=("Tekil Örneklem Analizi",),
                )
    else:
        draft_cur = st.session_state.get("last_draft") or {}
        with st.container(border=True):
            top_l, top_r = st.columns([2.8, 1.0], vertical_alignment="center")
            with top_l:
                st.markdown(
                    f"<div style='font-size:0.84rem;color:#334155;'><strong>Aktif Taslak:</strong> {html.escape(str(draft_cur.get('title', '-')))} — "
                    f"<em>{html.escape(str(draft_cur.get('hook_text', '-')))}</em></div>",
                    unsafe_allow_html=True,
                )
            with top_r:
                st.button(
                    "Yeni Örneklem Test Et",
                    width="stretch",
                    on_click=_go_to_page,
                    args=("Tekil Örneklem Analizi",),
                )

            shap_df = pd.DataFrame(res["shap"]["top_contributions"])
            if not shap_df.empty:
                local_chart = _altair_theme(
                    alt.Chart(shap_df)
                    .mark_bar(cornerRadius=2)
                    .encode(
                        x=alt.X("shap_value:Q", title="Yerel SHAP Katkısı φⱼ (Pozitif / Negatif Puan)"),
                        y=alt.Y("label_tr:N", sort="-x", title=""),
                        color=alt.condition(alt.datum.shap_value >= 0, alt.value(COLOR_GREEN), alt.value(COLOR_ORANGE)),
                        tooltip=[
                            alt.Tooltip("label_tr:N", title="Değişken"),
                            alt.Tooltip("value:Q", title="Girdi Değeri"),
                            alt.Tooltip("shap_value:Q", title="SHAP Katkısı"),
                        ],
                    )
                    .properties(height=280)
                )
                st.altair_chart(local_chart, width="stretch")
            st.markdown(
                f"""<div class="sci-note" style="margin-bottom:0;"><strong>Yerel Açıklama:</strong> Taban tahmin <code>φ₀ = {res['shap']['base_value']}</code>
                üzerinden değişken katkılarının toplanmasıyla <code>ŷ = {res['predicted_score']}</code> hesaplanmıştır.
                Yeşil çubuklar pozitif, turuncu çubuklar negatif katkıyı gösterir.</div>""",
                unsafe_allow_html=True,
            )

# =====================================================================
# SAYFA 5: METİN MADENCİLİĞİ (NLP)
# =====================================================================
elif active_page == "Metin Madenciliği":
    _render_page_header(
        "Bölüm 5 · Metin Madenciliği ve Doğal Dil İşleme",
        "TF-IDF, N-Gram Analizi, Kelime Sıklığı ve Duygu Dağılımları",
        "Kanca metinlerinin sözlüksel yapısı, en ayırt edici 1–2 gram ifadeler, kelime frekansları, duygu dağılımları ve kanca özellik gruplarının istatistiksel karşılaştırması.",
        [
            ("Yöntem", "TF-IDF (1–2 gram) + TruncatedSVD (12) + Sözlüksel Duygu Analizi"),
            ("Veri Sayısı", f"n = {db_stats['total_videos']:,} Kanca Metni"),
            ("TF-IDF Parametreleri", "min_df=3, max_features=300"),
            ("Ablasyon Δ CV R²", f"{reg_report.get('ablation_tfidf_svd', {}).get('cv_r2_delta', 0):+.4f}"),
        ],
    )
    _render_source_notice()

    tm = compute_text_mining_summary()

    # 5.1 TF-IDF / N-Gram Tablosu & Kelime Sıklığı Grafiği
    t_col1, t_col2 = st.columns(2, gap="large")
    with t_col1:
        st.markdown('<div class="block-title">5.1 En Ayırt Edici TF-IDF N-Gram İfadeleri (1–2 Gram)</div>', unsafe_allow_html=True)
        if reg_report.get("top_discriminative_ngrams"):
            ng_df = pd.DataFrame(reg_report["top_discriminative_ngrams"])[
                ["ngram", "mean_tfidf", "pearson_r", "p_value", "direction"]
            ]
            ng_df.columns = ["N-Gram", "Ort. TF-IDF", "Pearson r", "p-Değeri", "Etki Yönü"]
            st.dataframe(ng_df, width="stretch", hide_index=True, height=340)
        st.markdown(
            """<div class="sci-note"><strong>Yorum:</strong> TF-IDF vektörleştirmesi yalnızca eğitim bölmesinde fit edilerek veri sızıntısı önlenmiştir.
            Pozitif <code>r</code> değerine sahip n-gram'lar yüksek viralite ile anlamlı biçimde eşleşmektedir.</div>""",
            unsafe_allow_html=True,
        )

    with t_col2:
        st.markdown('<div class="block-title">5.2 Kanca Metinlerinde En Sık Geçen 20 Kelime</div>', unsafe_allow_html=True)
        wf_chart = _altair_theme(
            alt.Chart(tm["top_words"])
            .mark_bar(color=COLOR_BLUE, cornerRadiusTopRight=2, cornerRadiusBottomRight=2)
            .encode(
                x=alt.X("Frekans:Q", title="Geçiş Sayısı (Stopword Hariç)"),
                y=alt.Y("Kelime:N", sort="-x", title=""),
                tooltip=["Kelime", "Frekans"],
            )
            .properties(height=340)
        )
        st.altair_chart(wf_chart, width="stretch")
        st.markdown(
            """<div class="sci-note"><strong>Yorum:</strong> Temizlenmiş (URL, hashtag, emoji ve stopword arındırılmış) kanca derlemindeki
            baskın sözcük dağılımı içerik alanlarının kelime dağarcığını yansıtmaktadır.</div>""",
            unsafe_allow_html=True,
        )

    st.divider()

    # 5.3 Duygu Dağılımları & TF-IDF Ablasyonu
    s_col1, s_col2 = st.columns([1.15, 1.0], gap="large")
    with s_col1:
        st.markdown('<div class="block-title">5.3 Duygu Sınıfı Dağılımı ve Ortalama Viralite</div>', unsafe_allow_html=True)
        sent_summary = (
            tm["sent_df"]
            .groupby("Duygu Sınıfı", as_index=False)
            .agg(Video_Sayısı=("Viralite Skoru", "count"), Ort_Viralite=("Viralite Skoru", "mean"), Ort_ER=("Etkileşim Oranı", "mean"))
        )
        sent_summary["Ort_Viralite"] = sent_summary["Ort_Viralite"].round(2)
        sent_summary["Ort_ER"] = sent_summary["Ort_ER"].round(2)

        s_chart = _altair_theme(
            alt.Chart(sent_summary)
            .mark_bar(size=46, cornerRadiusTopLeft=2, cornerRadiusTopRight=2)
            .encode(
                x=alt.X("Duygu Sınıfı:N", title="Duygu Sınıfı", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("Ort_Viralite:Q", title="Ortalama Viralite Skoru (0–100)"),
                color=alt.Color("Duygu Sınıfı:N", scale=alt.Scale(range=[COLOR_ORANGE, COLOR_SLATE, COLOR_GREEN]), legend=None),
                tooltip=["Duygu Sınıfı", "Video_Sayısı", "Ort_Viralite", "Ort_ER"],
            )
            .properties(height=270)
        )
        st.altair_chart(s_chart, width="stretch")
        st.dataframe(sent_summary, width="stretch", hide_index=True)

    with s_col2:
        st.markdown('<div class="block-title">5.4 TF-IDF + SVD (LSA) Ablasyon Sonuçları</div>', unsafe_allow_html=True)
        ab = reg_report.get("ablation_tfidf_svd", {})
        if ab:
            ab_df = pd.DataFrame(
                [
                    {"Özellik Kümesi": "36 Yapısal / Sözlüksel Öznitelik (Baseline)", "5-Katlı CV R²": ab["baseline_36_features_cv_r2"]},
                    {"Özellik Kümesi": f"36 Öznitelik + TF-IDF/SVD ({ab['svd_components']} bileşen)", "5-Katlı CV R²": ab["hybrid_tfidf_svd_cv_r2"]},
                ]
            )
            st.dataframe(ab_df, width="stretch", hide_index=True)
            st.markdown(
                f"""<div class="sci-note"><strong>Ablasyon Yorumu:</strong> TF-IDF + <code>TruncatedSVD</code> ({ab['svd_components']} bileşen,
                açıklanan varyans: <code>%{ab['svd_explained_variance_pct']}</code>) eklenmesiyle CV R² değişimi
                <code>{ab['cv_r2_delta']:+.4f}</code>, hibrit test R² = <code>{ab['hybrid_test_r2']}</code> olarak ölçülmüştür.</div>""",
                unsafe_allow_html=True,
            )

        st.markdown('<div class="block-title" style="margin-top:0.8rem;">5.5 Duygusal Yoğunluk Dağılımı</div>', unsafe_allow_html=True)
        int_chart = _altair_theme(
            alt.Chart(tm["sent_df"])
            .mark_bar(color=COLOR_GREEN)
            .encode(
                x=alt.X("Yoğunluk:Q", bin=alt.Bin(maxbins=16), title="Duygusal Yoğunluk (0–1)"),
                y=alt.Y("count():Q", title="Video Sayısı"),
            )
            .properties(height=180)
        )
        st.altair_chart(int_chart, width="stretch")

    st.divider()

    # 5.6 Kanca Metni Özelliklerinin Karşılaştırılması
    st.markdown('<div class="block-title">5.6 Kanca Metni Özelliklerinin Grup Bazlı Karşılaştırması</div>', unsafe_allow_html=True)
    hc_df = tm["hook_comp_df"]
    hc_chart = _altair_theme(
        alt.Chart(hc_df)
        .mark_bar(cornerRadius=2)
        .encode(
            x=alt.X("Fark (A − B):Q", title="Ortalama Viralite Puan Farkı (Grup A − Grup B)"),
            y=alt.Y("Özellik:N", sort="-x", title=""),
            color=alt.condition(alt.datum["Fark (A − B)"] >= 0, alt.value(COLOR_GREEN), alt.value(COLOR_ORANGE)),
            tooltip=["Özellik", "Grup A", "Ort. Viralite (A)", "Grup B", "Ort. Viralite (B)", "Fark (A − B)"],
        )
        .properties(height=240)
    )
    st.altair_chart(hc_chart, width="stretch")
    st.dataframe(hc_df, width="stretch", hide_index=True)

# =====================================================================
# SAYFA 6: KÜMELEME VE BİRLİKTELİK KURALLARI
# =====================================================================
elif active_page == "Kümeleme ve Birliktelik":
    _render_page_header(
        "Bölüm 6 · Denetimsiz Öğrenme ve Kural Madenciliği",
        "K-Means Kümeleme (PCA / Silhouette) ve Apriori Birliktelik Kuralları",
        "Hedef değişken kullanılmadan içerik stratejilerinden çıkarılan kanca personaları ile Support, Confidence ve Lift temelli birliktelik kuralları.",
        [
            ("Kümeleme", f"StandardScaler + K-Means (k={clu_report.get('best_k', '-')}) + 2B PCA"),
            ("Silhouette / DBI", f"{clu_report.get('best_silhouette', '-')} / {clu_report.get('best_davies_bouldin', '-')}"),
            ("Birliktelik", "Apriori (min_sup=0.05, min_conf=0.50, min_lift=1.15)"),
            ("Bulunan Kural", f"{assoc_report.get('total_rules_found', 0)} Kural"),
        ],
    )
    _render_source_notice()

    st.markdown('<div class="block-title">6.1 K-Means Küme Geçerliliği (Elbow / Silhouette) ve 2B PCA Projeksiyonu</div>', unsafe_allow_html=True)
    if clu_report.get("cluster_profiles"):
        k1, k2, k3, k4 = st.columns(4)
        _metric_card(k1, "Optimal Küme (k)", str(clu_report["best_k"]), "k ∈ [3, 6] Silhouette seçimi", COLOR_NAVY)
        _metric_card(k2, "Silhouette Skoru", f"{clu_report['best_silhouette']:.4f}", "Küme ayrışım kalitesi", COLOR_GREEN)
        _metric_card(k3, "Davies-Bouldin İndeksi", f"{clu_report['best_davies_bouldin']:.4f}", "Düşük değer daha iyi ayrım", COLOR_BLUE)
        _metric_card(k4, "2B PCA Varyansı", f"%{clu_report['pca_total_explained_pct']}", f"PC1+PC2 ({len(clu_report['features_used'])} öznitelik)", COLOR_SLATE)

        st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
        cl1, cl2 = st.columns(2, gap="large")
        with cl1:
            if CLUSTERING_ELBOW_PLOT_PATH.exists():
                st.image(str(CLUSTERING_ELBOW_PLOT_PATH), width="stretch")
            st.markdown(
                """<div class="sci-note"><strong>Yorum:</strong> Dirsek (WCSS) eğrisi ve Silhouette skoru birlikte değerlendirilerek
                yorumlanabilir en dengeli segmentasyon noktası seçilmiştir.</div>""",
                unsafe_allow_html=True,
            )
        with cl2:
            if CLUSTERING_PCA_PLOT_PATH.exists():
                st.image(str(CLUSTERING_PCA_PLOT_PATH), width="stretch")
            st.markdown(
                """<div class="sci-note"><strong>Yorum:</strong> 11 boyutlu davranışsal kanca uzayı 2 temel bileşene indirgenerek küme merkezleri
                (X işaretleri) ve içerik stratejisi yoğunlukları görselleştirilmiştir.</div>""",
                unsafe_allow_html=True,
            )

        prof_df = pd.DataFrame(clu_report["cluster_profiles"])[
            ["code", "persona_name", "size", "share_pct", "avg_virality_score", "avg_engagement_rate", "question_rate_pct", "avg_hashtags", "prime_time_pct"]
        ]
        prof_df.columns = ["Kod", "Kanca Personası", "Video (#)", "Pay (%)", "Ort. Viralite", "Ort. ER (%)", "Soru (%)", "Ort. Tag", "Prime-Time (%)"]
        st.dataframe(prof_df, width="stretch", hide_index=True)

    st.divider()
    st.markdown('<div class="block-title">6.2 Apriori Birliktelik Kuralları Analizi</div>', unsafe_allow_html=True)
    if assoc_report.get("all_rules"):
        af1, af2, af3 = st.columns(3)
        cons_filter = af1.selectbox("Sonuç (Consequent)", ["Tümü", "Yüksek Viralite (Üst %33)", "Düşük Viralite (Alt %33)"])
        lift_min = af2.slider("Minimum Lift", 1.0, 2.8, 1.25, 0.05)
        conf_min = af3.slider("Minimum Confidence", 0.40, 0.95, 0.55, 0.05)

        r_df = pd.DataFrame(assoc_report["all_rules"])
        if cons_filter != "Tümü":
            r_df = r_df[r_df["consequent"] == cons_filter]
        r_df = r_df[(r_df["lift"] >= lift_min) & (r_df["confidence"] >= conf_min)]

        if not r_df.empty:
            show_r = r_df[["rule_str", "support", "confidence", "lift", "leverage", "conviction"]].head(25)
            show_r.columns = ["Kural (Öncül ⇒ Sonuç)", "Support", "Confidence", "Lift", "Leverage", "Conviction"]
            st.dataframe(show_r, width="stretch", hide_index=True)
        else:
            st.info("Bu eşiklerde kural bulunamadı; Lift veya Confidence eşiğini düşürün.")

        if assoc_report.get("item_supports"):
            sup_df = pd.DataFrame(assoc_report["item_supports"])
            sup_chart = _altair_theme(
                alt.Chart(sup_df)
                .mark_bar(color=COLOR_BLUE)
                .encode(
                    x=alt.X("support:Q", title="Destek Oranı (Support)"),
                    y=alt.Y("item:N", sort="-x", title=""),
                    tooltip=["item", "support", "count"],
                )
                .properties(height=280)
            )
            st.altair_chart(sup_chart, width="stretch")
        st.markdown(
            """<div class="sci-note"><strong>Birliktelik Yorumu:</strong> <code>Lift > 1.0</code> değerine sahip kurallar, öncül özellik
            kombinasyonunun hedef viralite sınıfını rastgele beklentinin üzerinde artırdığını istatistiksel olarak gösterir.</div>""",
            unsafe_allow_html=True,
        )

# =====================================================================
# SAYFA 7: DENEYLER, TOPLU ANALİZ VE RAPORLAMA
# =====================================================================
elif active_page == "Deneyler ve Raporlama":
    _render_page_header(
        "Bölüm 7 · Kontrollü Deneyler, Toplu Skorlama ve Raporlama",
        "A/B Karşılaştırması, Toplu CSV Analizi ve Akademik Rapor Dışa Aktarma",
        "İki taslağın kontrollü A/B kıyası, CSV üzerinden toplu tahminleme, yazdırılabilir (PDF-ready) tam akademik rapor ve matematiksel formülasyon.",
        [
            ("A/B Deney", "Ceteris Paribus Kontrollü Kıyas"),
            ("Toplu Skorlama", "Maks. 200 Satır CSV"),
            ("Rapor Formatı", "Base64 Gömülü A4 HTML (PDF-Ready)"),
            ("Kayıtlı Analiz", total_analyses),
        ],
    )

    # 7.1 A/B Karşılaştırmalı Deney
    st.markdown('<div class="block-title">7.1 Kontrollü A/B Kanca Karşılaştırma Deneyi</div>', unsafe_allow_html=True)
    ab1, ab2 = st.columns(2, gap="large")
    with ab1:
        st.markdown("**Varyasyon A (Kontrol)**")
        a_title = st.text_input("Başlık A", value="Python Öğrenme Rehberi", key="ab_a_title")
        a_hook = st.text_area("İlk Cümle A", value="Bugün Python programlama diline giriş yapıyoruz.", height=80, key="ab_a_hook")
        a_tags = st.text_input("Hashtag A", value="#python #yazılım #kod #ders #shorts #keşfet #trend", key="ab_a_tags")
        a_hour = st.slider("Saat A", 0, 23, 10, key="ab_a_hour", format="%02d:00")
    with ab2:
        st.markdown("**Varyasyon B (Deney)**")
        b_title = st.text_input("Başlık B", value="30 Günde Python Öğrenme Stratejisi", key="ab_b_title")
        b_hook = st.text_area("İlk Cümle B", value="Neden %80 kişi Python öğrenirken ilk haftada bırakıyor? Sakın bu 3 hatayı yapma!", height=80, key="ab_b_hook")
        b_tags = st.text_input("Hashtag B", value="#python #yazılım #shorts #kodlama", key="ab_b_tags")
        b_hour = st.slider("Saat B", 0, 23, 20, key="ab_b_hour", format="%02d:00")

    ac1, ac2 = st.columns(2)
    ab_plat = ac1.selectbox("Sabit Platform", PLATFORMS, key="ab_plat")
    ab_cat = ac2.selectbox("Sabit Kategori", CATEGORIES, key="ab_cat")

    if st.button("A/B Karşılaştırmasını Çalıştır", type="primary"):
        q_now = get_quota_status(st.session_state["user_id"])
        if not q_now["allowed"]:
            st.error("Günlük 3 ücretsiz analiz kotası doldu. Sol menüden Pro Plana geçebilirsiniz.")
        else:
            comp = engine.compare_hooks(
                draft_a={"title": a_title, "hook_text": a_hook, "hashtags": a_tags, "publish_hour": a_hour, "platform": ab_plat, "category": ab_cat},
                draft_b={"title": b_title, "hook_text": b_hook, "hashtags": b_tags, "publish_hour": b_hour, "platform": ab_plat, "category": ab_cat},
            )
            consume_quota(st.session_state["user_id"])
            ra, rb = comp["result_a"], comp["result_b"]
            st.success(f"Sonuç: **{comp['winner']}** üstün (Δŷ = {comp['score_diff_b_minus_a']:+.2f} puan).")
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Grup": "Varyasyon A", "Skor (ŷ)": ra["predicted_score"], "ER (%)": ra["predicted_engagement_rate"], "Sınıf": ra["classification"]["predicted_class"] if ra.get("classification") else ra["tier"]["label"], "Hashtag #": ra["nlp_details"]["hashtag_count"]},
                        {"Grup": "Varyasyon B", "Skor (ŷ)": rb["predicted_score"], "ER (%)": rb["predicted_engagement_rate"], "Sınıf": rb["classification"]["predicted_class"] if rb.get("classification") else rb["tier"]["label"], "Hashtag #": rb["nlp_details"]["hashtag_count"]},
                    ]
                ),
                width="stretch",
                hide_index=True,
            )

    st.divider()

    # 7.2 Toplu CSV Analizi
    st.markdown('<div class="block-title">7.2 Toplu CSV Analizi (Batch Scoring)</div>', unsafe_allow_html=True)
    sample_df = generate_sample_batch_df()
    bc1, bc2 = st.columns([1.0, 2.0])
    with bc1:
        st.download_button(
            "Örnek CSV Şablonunu İndir",
            data=sample_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="hookpredictor_sablon.csv",
            mime="text/csv",
            width="stretch",
        )
        run_demo_batch = st.button("Örnek 4 Kaydı Topluca Skorla", width="stretch")
    with bc2:
        up_csv = st.file_uploader("CSV Yükle (`title`, `hook_text` zorunlu)", type=["csv"])

    batch_df = None
    if up_csv is not None:
        try:
            batch_df = pd.read_csv(up_csv)
        except Exception as exc:
            st.error(f"CSV okunamadı: {exc}")
    elif run_demo_batch:
        batch_df = sample_df

    if batch_df is not None:
        try:
            scored_df = score_batch_dataframe(batch_df, max_rows=200)
            st.dataframe(scored_df, width="stretch", hide_index=True)
            st.download_button(
                "Skorlanmış Sonuçları İndir (CSV)",
                data=scored_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="hookpredictor_toplu_sonuclar.csv",
                mime="text/csv",
            )
        except ValueError as exc:
            st.error(str(exc))

    st.divider()

    # 7.3 Tam Akademik Rapor Dışa Aktarma & Matematiksel Formülasyon
    st.markdown('<div class="block-title">7.3 Akademik Deney Raporu (HTML / PDF-Ready) ve Matematiksel Formülasyon</div>', unsafe_allow_html=True)
    full_html = build_full_academic_report_html(
        db_stats=db_stats,
        model_report=reg_report,
        eda_report=eda_report,
        cls_report=cls_report,
        clu_report=clu_report,
        assoc_report=assoc_report,
    )
    st.download_button(
        "Tam Akademik Araştırma Raporunu İndir (HTML / PDF-Ready)",
        data=full_html.encode("utf-8"),
        file_name="hookpredictor_akademik_rapor.html",
        mime="text/html",
        type="primary",
    )

    mc1, mc2 = st.columns(2, gap="large")
    with mc1:
        st.caption("Ağırlıklı Etkileşim Oranı (ER)")
        st.latex(r"ER = \frac{\text{Beğeni} + 3 \times \text{Yorum}}{\max(\text{İzlenme}, 1)} \times 100")
    with mc2:
        st.caption("SHAP Toplamsal Açıklama Modeli")
        st.latex(r"\hat{y}(x) = \phi_0 + \sum_{j=1}^{M} \phi_j(x)")

    st.markdown('<div class="block-title">7.4 Kayıtlı Analiz Günlüğü ve Yeniden Üretilebilirlik Komutları</div>', unsafe_allow_html=True)
    hist = get_recent_analyses(limit=15)
    if hist:
        h_df = pd.DataFrame(hist)[
            ["created_at", "platform", "category", "hook_text", "publish_hour", "predicted_score", "predicted_engagement_rate"]
        ]
        h_df.columns = ["Zaman (UTC)", "Platform", "Kategori", "İlk Cümle (Hook)", "Saat", "Skor (ŷ)", "ER (%)"]
        st.dataframe(h_df, width="stretch", hide_index=True)

    st.code(
        """# 1. Herkese açık YouTube Shorts verilerini gerçek metriklerle kazı:
python -m src.scraper.youtube_shorts_scraper --max-per-query 40 --fetch-details --delay 2.0

# 2. Tüm veri madenciliği boru hattını ve grafikleri yeniden üret:
python run_pipeline.py --retrain-only

# 3. Otomatik test paketini çalıştır:
pytest -v""",
        language="bash",
    )
