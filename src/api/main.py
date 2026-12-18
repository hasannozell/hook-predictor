"""HookPredictor FastAPI REST API.

Çalıştırma:
    uvicorn src.api.main:app --reload --port 8000
Swagger Dokümantasyonu:
    http://127.0.0.1:8000/docs
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, Dict, List, Literal, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.config import CATEGORIES, PLATFORMS
from src.database import (
    consume_quota,
    get_quota_status,
    get_recent_analyses,
    get_video_stats,
    init_db,
    log_analysis,
    set_user_plan,
)
from src.ml.batch_processor import score_batch_dataframe
from src.ml.predictor import get_engine


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="HookPredictor API",
    description="Sosyal Medya Kanca & Viralite Tahmin Motoru (ML + SHAP + Freemium SaaS)",
    version="1.0.0",
    lifespan=_lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class DraftInput(BaseModel):
    title: str = Field(..., min_length=2, max_length=250, description="Video başlığı")
    hook_text: str = Field(..., min_length=2, max_length=400, description="İlk cümle (kanca / hook)")
    hashtags: str = Field(default="", max_length=300, description="Hashtag listesi (#etiket1 #etiket2)")
    publish_hour: int = Field(default=19, ge=0, le=23, description="Paylaşım saati (0-23)")
    platform: str = Field(default=PLATFORMS[0], description="YouTube Shorts veya TikTok")
    category: str = Field(default=CATEGORIES[0], description="İçerik kategorisi")
    subscriber_count: Optional[int] = Field(default=None, ge=0, description="Opsiyonel: Kanal takipçi / abone sayısı")
    prev_avg_views: Optional[float] = Field(default=None, ge=0, description="Opsiyonel: Önceki videoların ortalama izlenme sayısı")
    prev_avg_likes: Optional[float] = Field(default=None, ge=0, description="Opsiyonel: Önceki videoların ortalama beğeni sayısı")
    user_id: str = Field(default="demo_user", description="Freemium kota takibi için kullanıcı kimliği")


class CompareRequest(BaseModel):
    draft_a: DraftInput
    draft_b: DraftInput
    user_id: str = Field(default="demo_user")


class PlanUpdateRequest(BaseModel):
    plan: Literal["free", "pro"]


class BatchPredictRequest(BaseModel):
    items: List[DraftInput] = Field(..., min_length=1, max_length=100)
    user_id: str = Field(default="demo_user")


@app.get("/health")
def health_check() -> Dict[str, Any]:
    """API ve model sağlık kontrolü."""
    try:
        engine = get_engine()
        return {"status": "ok", "model_loaded": True, "best_model": engine.best_model_name}
    except FileNotFoundError as exc:
        return {"status": "degraded", "model_loaded": False, "detail": str(exc)}


@app.post("/api/v1/predict")
def predict_hook(payload: DraftInput) -> Dict[str, Any]:
    """Video başlığı, kanca, hashtag ve saat girdisiyle canlı viralite tahmini yapar."""
    quota = get_quota_status(payload.user_id)
    if not quota["allowed"]:
        raise HTTPException(
            status_code=429,
            detail={
                "message": "Günlük ücretsiz analiz limitiniz (3/3) doldu. Sınırsız analiz için Pro plana geçin.",
                "quota": quota,
            },
        )

    try:
        engine = get_engine()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    result = engine.predict(
        title=payload.title,
        hook_text=payload.hook_text,
        hashtags=payload.hashtags,
        publish_hour=payload.publish_hour,
        platform=payload.platform,
        category=payload.category,
        subscriber_count=payload.subscriber_count,
        prev_avg_views=payload.prev_avg_views,
        prev_avg_likes=payload.prev_avg_likes,
    )

    updated_quota = consume_quota(payload.user_id)
    log_analysis(
        user_id=payload.user_id,
        platform=payload.platform,
        category=payload.category,
        title=payload.title,
        hook_text=payload.hook_text,
        hashtags=payload.hashtags,
        publish_hour=payload.publish_hour,
        predicted_score=result["predicted_score"],
        predicted_engagement_rate=result["predicted_engagement_rate"],
        recommendations=result["recommendations"],
    )
    result["quota"] = updated_quota
    return result


@app.post("/api/v1/compare")
def compare_hooks(payload: CompareRequest) -> Dict[str, Any]:
    """İki kanca taslağını A/B testi olarak kıyaslar."""
    quota = get_quota_status(payload.user_id)
    if not quota["allowed"]:
        raise HTTPException(
            status_code=429,
            detail={"message": "Günlük ücretsiz analiz limitiniz doldu.", "quota": quota},
        )

    engine = get_engine()
    comparison = engine.compare_hooks(
        draft_a=payload.draft_a.model_dump(exclude={"user_id"}),
        draft_b=payload.draft_b.model_dump(exclude={"user_id"}),
    )
    comparison["quota"] = consume_quota(payload.user_id)
    return comparison


@app.get("/api/v1/quota/{user_id}")
def read_quota(user_id: str) -> Dict[str, Any]:
    return get_quota_status(user_id)


@app.post("/api/v1/quota/{user_id}/plan")
def update_plan(user_id: str, req: PlanUpdateRequest) -> Dict[str, Any]:
    return set_user_plan(user_id, req.plan)


@app.get("/api/v1/stats")
def read_stats() -> Dict[str, Any]:
    """Veri seti özetini ve ML model karşılaştırma/SHAP raporunu döndürür."""
    stats = get_video_stats()
    try:
        report = get_engine().get_report()
    except FileNotFoundError:
        report = {}
    return {"dataset": stats, "model_report": report}


@app.post("/api/v1/batch-predict")
def batch_predict(payload: BatchPredictRequest) -> Dict[str, Any]:
    """Birden fazla video taslağını toplu olarak skorlar."""
    quota = get_quota_status(payload.user_id)
    if not quota["allowed"]:
        raise HTTPException(
            status_code=429,
            detail={"message": "Günlük ücretsiz analiz limitiniz doldu.", "quota": quota},
        )
    df_in = pd.DataFrame([item.model_dump(exclude={"user_id"}) for item in payload.items])
    out_df = score_batch_dataframe(df_in, max_rows=100)
    return {
        "count": len(out_df),
        "results": out_df.to_dict(orient="records"),
        "quota": consume_quota(payload.user_id),
    }


@app.get("/api/v1/mining-reports")
def read_mining_reports() -> Dict[str, Any]:
    """EDA, Regresyon, Sınıflandırma, K-Means Kümeleme ve Apriori raporlarını döndürür."""
    return {
        "dataset": get_video_stats(),
        "reports": get_engine().get_all_reports(),
    }


@app.get("/api/v1/history")
def read_history(limit: int = 20) -> Dict[str, Any]:
    return {"items": get_recent_analyses(limit=min(max(limit, 1), 100))}
