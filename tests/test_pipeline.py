"""HookPredictor uçtan uca birim ve entegrasyon testleri (Faz 1–6 tam kapsam)."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from src.api.main import app
from src.config import (
    ASSOCIATION_RULES_PATH,
    CLASSIFICATION_REPORT_PATH,
    CLUSTERING_REPORT_PATH,
    EDA_REPORT_PATH,
    REPORT_PATH,
)
from src.database import consume_quota, get_quota_status, get_video_stats, init_db, set_user_plan
from src.ml.batch_processor import generate_sample_batch_df, score_batch_dataframe
from src.ml.predictor import get_engine
from src.nlp.feature_extractor import ALL_FEATURE_NAMES, extract_features_single
from src.nlp.sentiment import analyze_sentiment
from src.nlp.text_cleaner import extract_hashtags_list, turkish_lower
from src.reporting.report_generator import (
    build_full_academic_report_html,
    build_single_analysis_html,
)
from src.scraper.youtube_shorts_scraper import (
    _parse_publish_hour_from_html,
    extract_hook_from_title,
    parse_compact_number,
)


def test_scraper_parsers():
    assert parse_compact_number("1,2 Mn görüntüleme") == 1_200_000
    assert parse_compact_number("45 B görüntüleme") == 45_000
    assert parse_compact_number("12.5K views") == 12_500
    assert parse_compact_number("980 görüntüleme") == 980
    assert extract_hook_from_title("Neden herkes bunu yapıyor? #shorts #viral") == "Neden herkes bunu yapıyor?"
    assert _parse_publish_hour_from_html('"publishDate":"2026-05-12T19:45:00-07:00"') == 19


def test_nlp_preprocessing_and_features():
    assert turkish_lower("İSTANBUL IŞIK") == "istanbul ışık"
    tags = extract_hashtags_list("#yapayzeka #shorts #ai #yazılım #tech #viral #trend")
    assert len(tags) == 7

    sent_pos = analyze_sentiment("Muhteşem ve ücretsiz yapay zeka aracı!")
    sent_warn = analyze_sentiment("Sakın bu büyük hatayı yapma, tuzağa düşme!")
    assert sent_pos["polarity"] > 0
    assert sent_warn["polarity"] < 0
    assert sent_warn["intensity"] > 0.3

    feats, details = extract_features_single(
        title="ChatGPT Gizli Taktik",
        hook_text="Sakın bunu yapma! ChatGPT kullanırken %90 kişinin yaptığı 3 hatayı biliyor muydun? 🔥",
        hashtags="#yapayzeka #chatgpt #shorts #teknoloji",
        publish_hour=20,
        platform="TikTok",
        category="Teknoloji & Yapay Zeka",
    )
    assert list(feats.keys()) == ALL_FEATURE_NAMES
    assert feats["has_question_hook"] == 1.0
    assert feats["has_number_hook"] == 1.0
    assert feats["has_percentage"] == 1.0
    assert feats["hashtag_optimal_band"] == 1.0
    assert feats["excess_hashtags"] == 0.0
    assert feats["is_prime_time"] == 1.0
    assert details["has_question"] is True
    assert len(details["matched_triggers"]) >= 2


def test_freemium_quota_lifecycle(tmp_path: Path):
    test_db = tmp_path / "quota_test.db"
    init_db(test_db)

    uid = "test_creator_1"
    for expected_used in range(1, 4):
        status = consume_quota(uid, db_path=test_db)
        assert status["daily_used"] == expected_used

    blocked = get_quota_status(uid, db_path=test_db)
    assert blocked["allowed"] is False
    assert blocked["remaining"] == 0

    upgraded = set_user_plan(uid, "pro", db_path=test_db)
    assert upgraded["plan"] == "pro"
    assert upgraded["allowed"] is True


def test_ml_prediction_shap_classification_and_clustering():
    engine = get_engine(force_reload=True)

    weak = engine.predict(
        title="Yeni Video",
        hook_text="Bugün yeni bir konu hakkında genel düşüncelerimi ve günlük notlarımı paylaşıyorum arkadaşlar.",
        hashtags="#a #b #c #d #e #f #g #h",
        publish_hour=4,
        platform="YouTube Shorts",
        category="Teknoloji & Yapay Zeka",
    )
    strong = engine.predict(
        title="ChatGPT Gizli Prompt Taktiği 🔥",
        hook_text="Sakın bunu yapma! ChatGPT kullanırken %90 kişinin yaptığı 3 gizli hatayı biliyor muydun? 🔥",
        hashtags="#yapayzeka #chatgpt #shorts #teknoloji",
        publish_hour=20,
        platform="TikTok",
        category="Teknoloji & Yapay Zeka",
    )

    assert strong["predicted_score"] > weak["predicted_score"] + 15.0
    assert len(weak["shap"]["top_contributions"]) > 0
    assert len(weak["hourly_curve"]) == 24
    assert strong["classification"] is not None
    assert sum(strong["classification"]["probabilities"].values()) > 0.99
    assert strong["cluster_persona"] is not None

    rec_categories = {r["category"] for r in weak["recommendations"]}
    assert "Kanca Yapısı" in rec_categories or "Tetikleyici Kelimeler" in rec_categories
    assert "Hashtag Stratejisi" in rec_categories
    assert "Paylaşım Zamanlaması" in rec_categories


def test_all_data_mining_reports_and_leakage_audit():
    for path in (
        REPORT_PATH,
        EDA_REPORT_PATH,
        CLASSIFICATION_REPORT_PATH,
        CLUSTERING_REPORT_PATH,
        ASSOCIATION_RULES_PATH,
    ):
        assert path.exists(), f"Eksik rapor dosyası: {path}"

    reg_rep = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    assert reg_rep["selection_metric"] == "cv_r2"
    assert reg_rep["leakage_audit"]["passed"] is True
    assert reg_rep["leakage_audit"]["train_test_id_overlap"] == 0
    assert len(reg_rep["tuning_comparison"]) >= 2
    assert "ablation_tfidf_svd" in reg_rep
    assert "learning_curve" in reg_rep

    eda_rep = json.loads(EDA_REPORT_PATH.read_text(encoding="utf-8"))
    assert len(eda_rep["outlier_analysis"]) >= 6
    assert len(eda_rep["vif_analysis"]) >= 8

    cls_rep = json.loads(CLASSIFICATION_REPORT_PATH.read_text(encoding="utf-8"))
    assert cls_rep["selection_metric"] == "cv_macro_f1"
    assert len(cls_rep["confusion_matrix"]) == 3
    assert len(cls_rep["binary_high_virality_models"]) >= 4

    clu_rep = json.loads(CLUSTERING_REPORT_PATH.read_text(encoding="utf-8"))
    assert 3 <= clu_rep["best_k"] <= 6
    assert clu_rep["best_silhouette"] > 0.0

    assoc_rep = json.loads(ASSOCIATION_RULES_PATH.read_text(encoding="utf-8"))
    assert assoc_rep["algorithm"] == "Apriori"
    assert assoc_rep["total_rules_found"] > 0


def test_batch_csv_and_academic_html_reports():
    sample_df = generate_sample_batch_df()
    scored = score_batch_dataframe(sample_df)
    assert len(scored) == len(sample_df)
    assert scored["predicted_score"].iloc[0] >= scored["predicted_score"].iloc[-1]

    engine = get_engine()
    draft = sample_df.iloc[0].to_dict()
    pred = engine.predict(**draft)
    single_html = build_single_analysis_html(draft, pred)
    assert "Tekil Video Kancası" in single_html
    assert "SHAP" in single_html

    reports = engine.get_all_reports()
    full_html = build_full_academic_report_html(
        db_stats=get_video_stats(),
        model_report=reports["model_report"],
        eda_report=reports["eda_report"],
        cls_report=reports["classification_report"],
        clu_report=reports["clustering_report"],
        assoc_report=reports["association_rules"],
    )
    assert "Apriori Birliktelik Kuralları" in full_html
    assert "data:image/png;base64," in full_html


def test_fastapi_endpoints():
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["model_loaded"] is True

    test_user = "pytest_api_user"
    client.post(f"/api/v1/quota/{test_user}/plan", json={"plan": "pro"})

    resp = client.post(
        "/api/v1/predict",
        json={
            "title": "Python 3 Gizli İpucu",
            "hook_text": "Neden herkes Python öğrenirken bu 3 hatayı yapıyor?",
            "hashtags": "#python #yazılım #shorts #kodlama",
            "publish_hour": 20,
            "platform": "YouTube Shorts",
            "category": "Teknoloji & Yapay Zeka",
            "user_id": test_user,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert 1 <= body["predicted_score"] <= 99
    assert "shap" in body
    assert "classification" in body
    assert "cluster_persona" in body

    batch_resp = client.post(
        "/api/v1/batch-predict",
        json={
            "user_id": test_user,
            "items": [
                {
                    "title": "Hızlı Test 1",
                    "hook_text": "Biliyor muydun? 3 dakikada bunu öğrenebilirsin!",
                    "hashtags": "#shorts #ipucu #yapayzeka",
                    "publish_hour": 20,
                }
            ],
        },
    )
    assert batch_resp.status_code == 200
    assert batch_resp.json()["count"] == 1

    mining_resp = client.get("/api/v1/mining-reports")
    assert mining_resp.status_code == 200
    assert "eda_report" in mining_resp.json()["reports"]

    stats_resp = client.get("/api/v1/stats")
    assert stats_resp.status_code == 200
    assert stats_resp.json()["dataset"]["total_videos"] >= 4000
