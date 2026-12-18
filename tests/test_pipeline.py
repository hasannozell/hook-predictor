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
from src.scraper.importer import generate_scraped_import_template_df, import_scraped_csv_df
from src.scraper.youtube_shorts_scraper import (
    _parse_publish_hour_from_html,
    extract_hook_from_title,
    parse_compact_number,
    parse_detail_page_metadata,
)


def test_scraper_parsers():
    assert parse_compact_number("1,2 Mn görüntüleme") == 1_200_000
    assert parse_compact_number("45 B görüntüleme") == 45_000
    assert parse_compact_number("12.5K views") == 12_500
    assert parse_compact_number("980 görüntüleme") == 980
    assert extract_hook_from_title("Neden herkes bunu yapıyor? #shorts #viral") == "Neden herkes bunu yapıyor?"
    assert _parse_publish_hour_from_html('"publishDate":"2026-05-12T19:45:00-07:00"') == 19

    sample_detail_html = (
        '<script>var ytInitialPlayerResponse = {"videoDetails":{"title":"Neden 3 kural şart? #shorts",'
        '"viewCount":"125400","shortDescription":"Detaylar burada #yapayzeka #ipucu"},'
        '"microformat":{"playerMicroformatRenderer":{"publishDate":"2026-05-12T20:15:00-07:00"}}};</script>'
        '<script>"likeCount":8450,"commentCount":{"simpleText":"215"}</script>'
    )
    meta = parse_detail_page_metadata(sample_detail_html)
    assert meta["views"] == 125400
    assert meta["likes"] == 8450
    assert meta["comments"] == 215
    assert meta["publish_hour"] == 20
    assert meta["metrics_verified"] == 1


def test_real_csv_importer_and_source_comparison(tmp_path: Path):
    import pandas as pd
    from src.ml.source_comparison import run_source_comparison

    test_db = tmp_path / "sim_to_real.db"
    # İzole test DB'ye 120 seed + 40 gerçek (scraped) kayıt yükle
    from src.database import upsert_videos
    from src.scraper.dataset_builder import generate_dataset

    upsert_videos(generate_dataset(n_samples=120, seed=7), db_path=test_db)

    real_rows = []
    for i in range(40):
        real_rows.append(
            {
                "video_id": f"yt_real_{i:03d}",
                "platform": "YouTube Shorts",
                "category": "Teknoloji & Yapay Zeka",
                "title": f"Neden {i + 2} kuralı bilmiyorsun? #yapayzeka #shorts" if i % 2 == 0 else f"Kısa teknoloji özeti {i}",
                "views": 10_000 + i * 3500,
                "likes": 600 + i * 240,
                "comments": 25 + i * 8,
                "publish_hour": 20 if i % 2 == 0 else 5,
            }
        )
    imp = import_scraped_csv_df(pd.DataFrame(real_rows), db_path=test_db)
    assert imp["inserted"] == 40

    comp = run_source_comparison(
        min_scraped=30,
        db_path=test_db,
        report_path=tmp_path / "comp.json",
        plot_path=tmp_path / "comp.png",
    )
    assert comp["status"] == "ready"
    assert comp["scraped_verified_count"] == 40
    assert len(comp["distribution_tests"]) == 6
    assert len(comp["regime_benchmarks"]) == 4
    assert (tmp_path / "comp.png").exists()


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

    assert 1.0 <= weak["predicted_score"] <= 99.0
    assert 1.0 <= strong["predicted_score"] <= 99.0
    if engine.get_report().get("source_filter") == "seed":
        assert strong["predicted_score"] > weak["predicted_score"] + 15.0
    assert len(weak["shap"]["top_contributions"]) > 0
    assert len(weak["hourly_curve"]) == 24
    assert len(weak["recommendations"]) >= 1
    assert strong["classification"] is not None
    assert sum(strong["classification"]["probabilities"].values()) > 0.99
    assert strong["cluster_persona"] is not None
    assert strong["benchmark"] is not None
    assert 1.0 <= strong["benchmark"]["percentile_rank"] <= 99.0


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
    assert "neural_nlp_report" in reg_rep
    assert reg_rep["neural_nlp_report"].get("enabled") is True
    assert "learning_curve" in reg_rep

    eda_rep = json.loads(EDA_REPORT_PATH.read_text(encoding="utf-8"))
    assert len(eda_rep["outlier_analysis"]) >= 6
    assert len(eda_rep["vif_analysis"]) >= 8

    cls_rep = json.loads(CLASSIFICATION_REPORT_PATH.read_text(encoding="utf-8"))
    assert cls_rep["selection_metric"] == "cv_macro_f1"
    assert len(cls_rep["models"]) >= 6
    assert len(cls_rep["confusion_matrix"]) == 3
    assert len(cls_rep["binary_high_virality_models"]) >= 6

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


def test_creator_profile_projection_and_enricher_parsers(tmp_path):
    from src.database import init_db, load_videos_df, upsert_videos
    from src.scraper.creator_enricher import compute_loo_channel_baselines
    from src.scraper.youtube_shorts_scraper import parse_detail_page_metadata

    # 1. HTML ayrıştırıcı: channel_id, channel_name, subscriberCountText (TR)
    fake_html = (
        'var ytInitialPlayerResponse = {"videoDetails":{"viewCount":"15400","title":"Test Hook",'
        '"shortDescription":"#shorts #test","channelId":"UC_TEST_CH_001","author":"TestKanal"},'
        '"microformat":{"playerMicroformatRenderer":{"publishDate":"2025-05-01T19:00:00Z"}}};'
        '"likeCount":"820","commentCount":"45",'
        '"subscriberCountText":{"simpleText":"125 B abone"}'
    )
    meta = parse_detail_page_metadata(fake_html)
    assert meta["channel_id"] == "UC_TEST_CH_001"
    assert meta["channel_name"] == "TestKanal"
    assert meta["subscriber_count"] == 125_000
    assert meta["metrics_verified"] == 1

    # 2. Sızıntısız Leave-One-Out (LOO) kanal ortalaması testi
    tmp_db = tmp_path / "creator_loo.db"
    init_db(tmp_db)
    upsert_videos(
        [
            {
                "video_id": "yt_v1",
                "platform": "YouTube Shorts",
                "category": "Teknoloji & Yapay Zeka",
                "title": "Video 1",
                "hook_text": "Kanca 1",
                "views": 10_000,
                "likes": 500,
                "comments": 20,
                "source": "scraped",
                "metrics_verified": 1,
                "channel_id": "UC_CH_A",
                "subscriber_count": 50_000,
            },
            {
                "video_id": "yt_v2",
                "platform": "YouTube Shorts",
                "category": "Teknoloji & Yapay Zeka",
                "title": "Video 2",
                "hook_text": "Kanca 2",
                "views": 30_000,
                "likes": 1_500,
                "comments": 60,
                "source": "scraped",
                "metrics_verified": 1,
                "channel_id": "UC_CH_A",
                "subscriber_count": 50_000,
            },
        ],
        db_path=tmp_db,
    )
    updated = compute_loo_channel_baselines(db_path=tmp_db)
    assert updated == 2
    df_loo = load_videos_df(source="scraped", db_path=tmp_db).set_index("video_id")
    # yt_v1'in kanal ortalaması sadece yt_v2 (30.000), yt_v2'nin sadece yt_v1 (10.000) olmalı!
    assert df_loo.loc["yt_v1", "channel_avg_views"] == 30_000.0
    assert df_loo.loc["yt_v2", "channel_avg_views"] == 10_000.0

    # 3. Canlı tahmin motoru + FastAPI Hesap Profili projeksiyonu
    engine = get_engine(force_reload=True)
    pred = engine.predict(
        title="5 Dakikada Pratik Tarif",
        hook_text="Sakın bunu yapma! 3 adımda çıtır tarifin sırrını biliyor muydun?",
        hashtags="#yemek #tarif #shorts #pratik",
        publish_hour=20,
        platform="YouTube Shorts",
        category="Yemek & Tarif",
        subscriber_count=25_000,
        prev_avg_views=12_000,
        prev_avg_likes=720,
    )
    cp = pred["creator_projection"]
    assert cp is not None
    assert cp["subscriber_count"] == 25_000
    assert cp["prev_avg_views"] == 12_000.0
    assert cp["personalized_views_range"][0] < cp["personalized_views_range"][1]
    assert cp["personalized_likes_range"][0] < cp["personalized_likes_range"][1]
    assert pred["estimated_views_range"] == cp["personalized_views_range"]

    client = TestClient(app)
    client.post("/api/v1/quota/pytest_creator_user/plan", json={"plan": "pro"})
    api_resp = client.post(
        "/api/v1/predict",
        json={
            "title": "Python 3 İpucu",
            "hook_text": "Neden herkes bu 3 hatayı yapıyor?",
            "hashtags": "#python #shorts #yazılım",
            "publish_hour": 20,
            "subscriber_count": 15_000,
            "prev_avg_views": 8_000,
            "prev_avg_likes": 450,
            "user_id": "pytest_creator_user",
        },
    )
    assert api_resp.status_code == 200
    assert api_resp.json()["creator_projection"] is not None


def test_user_auth_and_profile_persistence(tmp_path):
    import pytest as _pytest

    from src.database import (
        authenticate_user,
        ensure_demo_user,
        get_recent_analyses,
        log_analysis,
        register_user,
        update_user_creator_profile,
    )

    tmp_db = tmp_path / "auth_test.db"
    demo = ensure_demo_user(db_path=tmp_db)
    assert demo["email"] == "demo@hookpredictor.com"
    assert "password_hash" not in demo
    assert authenticate_user("demo@hookpredictor.com", "demo1234", db_path=tmp_db) is not None
    assert authenticate_user("demo@hookpredictor.com", "yanlis_sifre", db_path=tmp_db) is None

    u = register_user(
        email="ayse@ajans.com",
        full_name="Ayşe Kaya",
        password="gizli123",
        channel_handle="@ayse_shorts",
        default_subscribers=12_000,
        default_prev_views=6_000,
        default_prev_likes=320,
        db_path=tmp_db,
    )
    assert u["email"] == "ayse@ajans.com"
    assert u["default_subscribers"] == 12_000

    with _pytest.raises(ValueError):
        register_user(email="ayse@ajans.com", full_name="Kopya", password="gizli123", db_path=tmp_db)

    upd = update_user_creator_profile(
        email="ayse@ajans.com",
        default_subscribers=25_000,
        default_prev_views=14_000,
        default_prev_likes=850,
        db_path=tmp_db,
    )
    assert upd is not None and upd["default_subscribers"] == 25_000

    log_analysis("ayse@ajans.com", "YouTube Shorts", "Eğitim & Verimlilik", "T1", "H1", "#a", 20, 62.0, 5.1, [], db_path=tmp_db)
    log_analysis("demo@hookpredictor.com", "YouTube Shorts", "Eğitim & Verimlilik", "T2", "H2", "#b", 20, 48.0, 3.2, [], db_path=tmp_db)
    ayse_hist = get_recent_analyses(limit=10, user_id="ayse@ajans.com", db_path=tmp_db)
    assert len(ayse_hist) == 1 and ayse_hist[0]["title"] == "T1"


