"""Canlı Viralite Tahmin, Sınıflandırma Olasılığı, Küme Personası, 24 Saat Zamanlama ve A/B Motoru."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import pandas as pd
import shap

from src.config import (
    ASSOCIATION_RULES_PATH,
    CATEGORIES,
    CLASSIFICATION_REPORT_PATH,
    CLASSIFIER_PATH,
    CLUSTERING_REPORT_PATH,
    EDA_REPORT_PATH,
    KMEANS_PATH,
    MODEL_PATH,
    REPORT_PATH,
)
from src.ml.explainer import explain_local_shap, generate_what_if_recommendations
from src.nlp.feature_extractor import ALL_FEATURE_NAMES, extract_features_single


def _score_tier(score: float) -> Dict[str, str]:
    if score >= 80:
        return {"label": "Yüksek Viral Potansiyel", "badge": "Sınıf A · Yüksek Potansiyel", "color": "#16836B"}
    if score >= 65:
        return {"label": "Güçlü Etkileşim", "badge": "Sınıf B · Güçlü Kanca", "color": "#2563A6"}
    if score >= 48:
        return {"label": "Orta Performans", "badge": "Sınıf C · Geliştirilebilir", "color": "#C86D1F"}
    return {"label": "Düşük Etkileşim Riski", "badge": "Sınıf D · Revizyon Gerekli", "color": "#B54708"}


def _load_json_safe(path: Path) -> Dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


class HookPredictorEngine:
    """Eğitilmiş regresyon, sınıflandırma, kümeleme ve SHAP modellerini bellekte tutan tahmin motoru."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        report_path: Path = REPORT_PATH,
        classifier_path: Path = CLASSIFIER_PATH,
        kmeans_path: Path = KMEANS_PATH,
    ):
        self.model_path = model_path
        self.report_path = report_path
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Eğitilmiş model bulunamadı: {self.model_path}. "
                "Önce `python run_pipeline.py` komutunu çalıştırın."
            )
        self.bundle = joblib.load(self.model_path)
        self.virality_model = self.bundle["virality_model"]
        self.engagement_model = self.bundle["engagement_model"]
        self.best_model_name = self.bundle["best_model_name"]
        self.explainer = shap.TreeExplainer(self.virality_model)

        # Opsiyonel Sınıflandırma (Faz 4) ve K-Means Kümeleme (Faz 5) modelleri
        self.classifier_bundle = joblib.load(classifier_path) if classifier_path.exists() else None
        self.kmeans_bundle = joblib.load(kmeans_path) if kmeans_path.exists() else None

    def get_report(self) -> Dict[str, Any]:
        return _load_json_safe(self.report_path)

    def get_all_reports(self) -> Dict[str, Any]:
        return {
            "model_report": _load_json_safe(REPORT_PATH),
            "eda_report": _load_json_safe(EDA_REPORT_PATH),
            "classification_report": _load_json_safe(CLASSIFICATION_REPORT_PATH),
            "clustering_report": _load_json_safe(CLUSTERING_REPORT_PATH),
            "association_rules": _load_json_safe(ASSOCIATION_RULES_PATH),
        }

    def predict(
        self,
        title: str,
        hook_text: str,
        hashtags: str = "",
        publish_hour: int = 19,
        platform: str = "YouTube Shorts",
        category: str = CATEGORIES[0],
        include_what_if: bool = True,
    ) -> Dict[str, Any]:
        """Tek bir içerik taslağı için skor, sınıf olasılıkları, küme personası, SHAP ve öneriler üretir."""
        features, nlp_details = extract_features_single(
            title=title,
            hook_text=hook_text,
            hashtags=hashtags,
            publish_hour=publish_hour,
            platform=platform,
            category=category,
        )
        row_df = pd.DataFrame([features], columns=ALL_FEATURE_NAMES)

        raw_score = float(self.virality_model.predict(row_df)[0])
        predicted_score = round(max(1.0, min(99.0, raw_score)), 2)

        raw_eng = float(self.engagement_model.predict(row_df)[0])
        predicted_engagement = round(max(0.5, min(25.0, raw_eng)), 2)

        est_views_low = int(round(10 ** (2.5 + (predicted_score / 100.0) * 3.1), -2))
        est_views_high = int(round(est_views_low * 2.8, -2))

        # Sınıflandırma olasılıkları (varsa)
        classification_info: Optional[Dict[str, Any]] = None
        if self.classifier_bundle is not None:
            clf = self.classifier_bundle["classifier"]
            labels = self.classifier_bundle["class_labels"]
            probs = clf.predict_proba(row_df)[0]
            best_cls_idx = int(probs.argmax())
            classification_info = {
                "model_name": self.classifier_bundle["best_model_name"],
                "predicted_class": labels[best_cls_idx],
                "confidence": round(float(probs[best_cls_idx]), 4),
                "probabilities": {lbl: round(float(p), 4) for lbl, p in zip(labels, probs)},
            }

        # K-Means Kanca Personası (varsa)
        cluster_info: Optional[Dict[str, Any]] = None
        if self.kmeans_bundle is not None:
            c_feats = self.kmeans_bundle["feature_names"]
            c_row = pd.DataFrame([[features[f] for f in c_feats]], columns=c_feats)
            c_scaled = self.kmeans_bundle["scaler"].transform(c_row)
            cid = int(self.kmeans_bundle["kmeans"].predict(c_scaled)[0])
            pca_pt = self.kmeans_bundle["pca"].transform(c_scaled)[0]
            prof = self.kmeans_bundle["cluster_profiles"].get(cid, {})
            cluster_info = {
                "cluster_id": cid,
                "code": prof.get("code", f"C{cid + 1}"),
                "persona_name": self.kmeans_bundle["cluster_names"].get(cid, f"Küme {cid + 1}"),
                "cluster_avg_virality": prof.get("avg_virality_score"),
                "cluster_share_pct": prof.get("share_pct"),
                "pca_coords": [round(float(pca_pt[0]), 3), round(float(pca_pt[1]), 3)],
            }

        shap_explanation = explain_local_shap(self.explainer, row_df, top_k=10)
        if include_what_if:
            what_if = generate_what_if_recommendations(
                model=self.virality_model,
                base_score=predicted_score,
                title=title,
                hook_text=hook_text,
                hashtags=hashtags,
                publish_hour=publish_hour,
                platform=platform,
                category=category,
                features=features,
                nlp_details=nlp_details,
            )
            recommendations = what_if["recommendations"]
            hourly_curve = what_if["hourly_curve"]
            best_hour = what_if["best_hour"]
        else:
            recommendations = []
            hourly_curve = []
            best_hour = {"hour": int(publish_hour) % 24, "hour_label": f"{int(publish_hour) % 24:02d}:00", "predicted_score": predicted_score}

        return {
            "predicted_score": predicted_score,
            "predicted_engagement_rate": predicted_engagement,
            "estimated_views_range": [est_views_low, est_views_high],
            "tier": _score_tier(predicted_score),
            "model_used": self.best_model_name,
            "classification": classification_info,
            "cluster_persona": cluster_info,
            "nlp_details": nlp_details,
            "features": features,
            "shap": shap_explanation,
            "recommendations": recommendations,
            "hourly_curve": hourly_curve,
            "best_hour": best_hour,
        }

    def compare_hooks(
        self,
        draft_a: Dict[str, Any],
        draft_b: Dict[str, Any],
    ) -> Dict[str, Any]:
        """İki farklı kanca/başlık taslağını A/B testi olarak karşılaştırır."""
        res_a = self.predict(**draft_a)
        res_b = self.predict(**draft_b)
        diff = round(res_b["predicted_score"] - res_a["predicted_score"], 2)

        if abs(diff) < 1.0:
            winner = "Berabere"
        elif diff > 0:
            winner = "Varyasyon B"
        else:
            winner = "Varyasyon A"

        return {
            "winner": winner,
            "score_diff_b_minus_a": diff,
            "result_a": res_a,
            "result_b": res_b,
        }


_ENGINE_CACHE: Optional[HookPredictorEngine] = None


def get_engine(force_reload: bool = False) -> HookPredictorEngine:
    """Önbellekli HookPredictorEngine örneğini döndürür."""
    global _ENGINE_CACHE
    if _ENGINE_CACHE is None or force_reload:
        _ENGINE_CACHE = HookPredictorEngine()
    return _ENGINE_CACHE
