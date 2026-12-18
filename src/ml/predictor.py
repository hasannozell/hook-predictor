"""Canlı Viralite Tahmin, Sınıflandırma Olasılığı, Küme Personası, 24 Saat Zamanlama ve A/B Motoru."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
import pandas as pd
import shap

from src.config import (
    ASSOCIATION_RULES_PATH,
    CATEGORIES,
    CLASSIFICATION_REPORT_PATH,
    CLASSIFIER_PATH,
    CLUSTERING_REPORT_PATH,
    DB_PATH,
    EDA_REPORT_PATH,
    KMEANS_PATH,
    MODEL_PATH,
    MULTIMODAL_MODEL_PATH,
    REPORT_PATH,
    SOURCE_COMPARISON_REPORT_PATH,
)
from src.database import load_videos_df
from src.ml.explainer import explain_local_shap, generate_what_if_recommendations
from src.ml.multimodal import predict_multimodal_single
from src.nlp.feature_extractor import (
    ALL_FEATURE_NAMES,
    build_corpus_text_single,
    extract_creator_features_single,
    extract_features_single,
)
from src.nlp.neural_nlp import analyze_single_neural_text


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
        self.use_multimodal_primary = bool(self.bundle.get("use_multimodal_primary", False))
        self.feature_names = list(self.bundle.get("feature_names", ALL_FEATURE_NAMES))
        self.uses_creator_features = bool(self.bundle.get("uses_creator_features", False))
        self.explainer = shap.TreeExplainer(self.virality_model)

        # Opsiyonel Çok-Modlu Nöral Stacking, Sınıflandırma ve K-Means modelleri
        def _safe_load(p: Path):
            if not p.exists():
                return None
            try:
                return joblib.load(p)
            except Exception:
                return None

        self.multimodal_bundle = _safe_load(MULTIMODAL_MODEL_PATH)
        self.classifier_bundle = _safe_load(classifier_path)
        self.kmeans_bundle = _safe_load(kmeans_path)

        # Yüzdelik dilim (Percentile) ve kategori kıyaslaması için referans dağılımını yükle
        rep = self.get_report()
        self.active_source = rep.get("source_filter", "all")
        self._load_reference_distribution()

    def _load_reference_distribution(self) -> None:
        src_arg = None if self.active_source == "all" else self.active_source
        try:
            ref_df = load_videos_df(source=src_arg, verified_only=True, db_path=DB_PATH)
        except Exception:
            ref_df = pd.DataFrame()

        if ref_df.empty:
            self.ref_scores = np.array([50.0], dtype=float)
            self.ref_overall_mean = 50.0
            self.ref_cat_means: Dict[str, float] = {}
            self.ref_n = 0
            self.ref_median_subs = 1_500.0
            self.ref_median_ch_views = 0.0
            self.ref_median_ch_eng = 0.0
        else:
            self.ref_scores = np.sort(ref_df["virality_score"].astype(float).to_numpy())
            self.ref_overall_mean = round(float(np.mean(self.ref_scores)), 2)
            self.ref_cat_means = {
                str(cat): round(float(val), 2)
                for cat, val in ref_df.groupby("category")["virality_score"].mean().items()
            }
            self.ref_n = int(len(ref_df))
            if "subscriber_count" in ref_df.columns and (ref_df["subscriber_count"] > 0).any():
                self.ref_median_subs = float(ref_df.loc[ref_df["subscriber_count"] > 0, "subscriber_count"].median())
            else:
                self.ref_median_subs = 1_500.0
            if "channel_avg_views" in ref_df.columns and (ref_df["channel_avg_views"] > 1).any():
                self.ref_median_ch_views = float(ref_df.loc[ref_df["channel_avg_views"] > 1, "channel_avg_views"].median())
            else:
                self.ref_median_ch_views = 0.0
            if "channel_avg_engagement" in ref_df.columns and (ref_df["channel_avg_engagement"] > 0).any():
                self.ref_median_ch_eng = float(ref_df.loc[ref_df["channel_avg_engagement"] > 0, "channel_avg_engagement"].median())
            else:
                self.ref_median_ch_eng = 0.0

        self.ref_label = (
            f"{self.ref_n} Gerçek YouTube Shorts"
            if self.active_source == "scraped"
            else f"{self.ref_n} Video ({self.active_source})"
        )

    def _compute_benchmark(self, score: float, category: str) -> Dict[str, Any]:
        if self.ref_n == 0:
            return {
                "percentile_rank": 50.0,
                "top_percent": 50.0,
                "overall_avg_score": 50.0,
                "category_avg_score": 50.0,
                "delta_vs_category": 0.0,
                "reference_n": 0,
                "reference_label": self.ref_label,
                "summary_tr": "Referans dağılımı bulunamadı.",
            }
        pct = float(np.mean(self.ref_scores <= score) * 100.0)
        pct = round(max(1.0, min(99.0, pct)), 1)
        top_pct = round(max(1.0, min(99.0, 100.0 - pct)), 1)
        cat_avg = self.ref_cat_means.get(category, self.ref_overall_mean)
        delta_cat = round(score - cat_avg, 2)
        sign_txt = "üzerinde" if delta_cat >= 0 else "altında"
        return {
            "percentile_rank": pct,
            "top_percent": top_pct,
            "overall_avg_score": self.ref_overall_mean,
            "category_avg_score": cat_avg,
            "delta_vs_category": delta_cat,
            "reference_n": self.ref_n,
            "reference_label": self.ref_label,
            "summary_tr": (
                f"{self.ref_label} içinde üst %{top_pct:.0f} dilimde "
                f"(kategori ort. {cat_avg:.1f} puanın {abs(delta_cat):.1f} puan {sign_txt})."
            ),
        }

    def get_report(self) -> Dict[str, Any]:
        return _load_json_safe(self.report_path)

    def get_all_reports(self) -> Dict[str, Any]:
        return {
            "model_report": _load_json_safe(REPORT_PATH),
            "eda_report": _load_json_safe(EDA_REPORT_PATH),
            "classification_report": _load_json_safe(CLASSIFICATION_REPORT_PATH),
            "clustering_report": _load_json_safe(CLUSTERING_REPORT_PATH),
            "association_rules": _load_json_safe(ASSOCIATION_RULES_PATH),
            "source_comparison": _load_json_safe(SOURCE_COMPARISON_REPORT_PATH),
        }

    def _compute_creator_projection(
        self,
        predicted_score: float,
        predicted_engagement: float,
        benchmark_info: Dict[str, Any],
        subscriber_count: Optional[int],
        prev_avg_views: Optional[float],
        prev_avg_likes: Optional[float],
    ) -> Optional[Dict[str, Any]]:
        """Kullanıcının kendi takipçi ve geçmiş performansına göre kişiselleştirilmiş erişim projeksiyonu üretir."""
        subs = max(int(subscriber_count or 0), 0)
        avg_v = max(float(prev_avg_views or 0.0), 0.0)
        avg_l = max(float(prev_avg_likes or 0.0), 0.0)
        if subs <= 0 and avg_v <= 0.0:
            return None

        cat_avg = float(benchmark_info.get("category_avg_score", 50.0) or 50.0)
        delta_cat = predicted_score - cat_avg
        # Kanca puanının kategori ortalamasına göre farkından beklenen göreli performans artışı/düşüşü
        lift_pct = round(max(-45.0, min(85.0, (delta_cat / max(cat_avg, 25.0)) * 60.0)), 1)

        base_views = avg_v if avg_v > 0.0 else max(150.0, subs * 0.30)
        center_views = max(50.0, base_views * (1.0 + lift_pct / 100.0))
        v_low = max(50, int(round(center_views * 0.72, -1)))
        v_high = max(v_low + 50, int(round(center_views * 1.38, -1)))

        prev_eng_pct = round((avg_l / avg_v) * 100.0, 2) if (avg_v > 0.0 and avg_l > 0.0) else None
        eff_eng_pct = (
            round(0.65 * prev_eng_pct + 0.35 * predicted_engagement, 2)
            if prev_eng_pct is not None
            else predicted_engagement
        )
        eff_eng_pct = max(0.5, min(28.0, eff_eng_pct))
        l_low = max(5, int(round(v_low * (eff_eng_pct / 100.0))))
        l_high = max(l_low + 5, int(round(v_high * (eff_eng_pct / 100.0))))

        mode = "trained_creator_model" if self.uses_creator_features else "account_baseline_calibration"
        sign_lbl = f"+%{abs(lift_pct):.1f} daha yüksek" if lift_pct >= 0 else f"%{abs(lift_pct):.1f} daha düşük"
        anchor_txt = (
            f"önceki ortalaman ({int(round(avg_v)):,} izlenme)"
            if avg_v > 0
            else f"{subs:,} takipçi ölçeğin"
        )
        summary_tr = (
            f"Senin {anchor_txt} ve bu kancanın kategori kıyasına göre "
            f"kendi ortalamandan yaklaşık {sign_lbl} performans bekleniyor "
            f"({v_low:,} – {v_high:,} izlenme, {l_low:,} – {l_high:,} beğeni)."
        )

        return {
            "mode": mode,
            "subscriber_count": subs,
            "prev_avg_views": round(avg_v, 1),
            "prev_avg_likes": round(avg_l, 1),
            "prev_avg_engagement_rate": prev_eng_pct,
            "effective_engagement_rate": eff_eng_pct,
            "lift_pct_vs_avg": lift_pct,
            "personalized_views_range": [v_low, v_high],
            "personalized_likes_range": [l_low, l_high],
            "summary_tr": summary_tr,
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
        subscriber_count: Optional[int] = None,
        prev_avg_views: Optional[float] = None,
        prev_avg_likes: Optional[float] = None,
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
        user_provided_creator = bool(
            (subscriber_count and subscriber_count > 0)
            or (prev_avg_views and prev_avg_views > 0)
        )
        prev_eng = (
            (float(prev_avg_likes) / float(prev_avg_views)) * 100.0
            if (prev_avg_views and prev_avg_views > 0 and prev_avg_likes and prev_avg_likes > 0)
            else 0.0
        )
        # Kullanıcı hesap profilini boş bıraktıysa, içerik değerlendirmesinin 0 abone cezası
        # almaması için eğitim veri setindeki medyan kanal profili referans alınır.
        eff_subs = int(subscriber_count) if (subscriber_count and subscriber_count > 0) else (
            int(round(self.ref_median_subs)) if not user_provided_creator else 0
        )
        eff_ch_views = float(prev_avg_views) if (prev_avg_views and prev_avg_views > 0) else (
            float(self.ref_median_ch_views) if not user_provided_creator else 0.0
        )
        eff_ch_eng = prev_eng if prev_eng > 0 else (
            float(self.ref_median_ch_eng) if not user_provided_creator else 0.0
        )
        creator_feats = extract_creator_features_single(
            subscriber_count=eff_subs,
            channel_avg_views=eff_ch_views,
            channel_avg_engagement=eff_ch_eng,
        )
        if self.uses_creator_features:
            features.update(creator_feats)

        row_df = pd.DataFrame([{c: features.get(c, 0.0) for c in self.feature_names}], columns=self.feature_names)
        content_row_df = pd.DataFrame([{c: features.get(c, 0.0) for c in ALL_FEATURE_NAMES}], columns=ALL_FEATURE_NAMES)

        raw_score = float(self.virality_model.predict(row_df)[0])
        tree_score = round(max(1.0, min(99.0, raw_score)), 2)

        # Çok-Modlu Nöral Transformer + TF-IDF Stacking (etkinse ve mevcutsa)
        neural_info: Optional[Dict[str, Any]] = None
        if self.multimodal_bundle is not None:
            mm_cols = self.multimodal_bundle.get("tabular_feature_names", self.feature_names)
            mm_row = np.array([features.get(c, 0.0) for c in mm_cols], dtype=float)
            corpus_txt = build_corpus_text_single(title, hook_text)
            neural_info = predict_multimodal_single(
                bundle=self.multimodal_bundle,
                tabular_row=mm_row,
                title=title,
                hook_text=hook_text,
                corpus_text=corpus_txt,
            )

        if self.use_multimodal_primary and neural_info is not None:
            predicted_score = neural_info["predicted_score"]
        else:
            predicted_score = tree_score

        raw_eng = float(self.engagement_model.predict(row_df)[0])
        predicted_engagement = round(max(0.5, min(25.0, raw_eng)), 2)

        est_views_low = int(round(10 ** (2.5 + (predicted_score / 100.0) * 3.1), -2))
        est_views_high = int(round(est_views_low * 2.8, -2))

        # Sınıflandırma olasılıkları (Tabular veya Çok Dilli Transformer hibrit — 36 veya 41 öznitelik)
        classification_info: Optional[Dict[str, Any]] = None
        if self.classifier_bundle is not None:
            clf = self.classifier_bundle["classifier"]
            labels = self.classifier_bundle["class_labels"]
            needs_emb = bool(self.classifier_bundle.get("requires_embeddings", False))
            clf_cols = list(self.classifier_bundle.get("feature_names", ALL_FEATURE_NAMES))
            clf_row_df = pd.DataFrame([{c: features.get(c, 0.0) for c in clf_cols}], columns=clf_cols)
            if needs_emb:
                emb_vec, _ = analyze_single_neural_text(title, hook_text)
                if emb_vec is not None:
                    clf_in = np.hstack([clf_row_df.to_numpy(dtype=float), emb_vec])
                    probs = clf.predict_proba(clf_in)[0]
                else:
                    probs = None
            else:
                probs = clf.predict_proba(clf_row_df)[0]

            if probs is not None:
                best_cls_idx = int(probs.argmax())
                classification_info = {
                    "model_name": self.classifier_bundle["best_model_name"],
                    "predicted_class": labels[best_cls_idx],
                    "confidence": round(float(probs[best_cls_idx]), 4),
                    "probabilities": {lbl: round(float(p), 4) for lbl, p in zip(labels, probs)},
                }

        benchmark_info = self._compute_benchmark(predicted_score, category)
        creator_projection = self._compute_creator_projection(
            predicted_score=predicted_score,
            predicted_engagement=predicted_engagement,
            benchmark_info=benchmark_info,
            subscriber_count=subscriber_count,
            prev_avg_views=prev_avg_views,
            prev_avg_likes=prev_avg_likes,
        )
        if creator_projection is not None:
            est_views_low, est_views_high = creator_projection["personalized_views_range"]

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
                feature_names=self.feature_names,
                creator_features=creator_feats if self.uses_creator_features else None,
            )
            recommendations = what_if["recommendations"]
            hourly_curve = what_if["hourly_curve"]
            best_hour = what_if["best_hour"]
            optimized_draft = what_if.get("optimized_draft")
        else:
            recommendations = []
            hourly_curve = []
            best_hour = {"hour": int(publish_hour) % 24, "hour_label": f"{int(publish_hour) % 24:02d}:00", "predicted_score": predicted_score}
            optimized_draft = None

        return {
            "predicted_score": predicted_score,
            "tree_score": tree_score,
            "benchmark": benchmark_info,
            "creator_projection": creator_projection,
            "uses_creator_features": self.uses_creator_features,
            "predicted_engagement_rate": predicted_engagement,
            "estimated_views_range": [est_views_low, est_views_high],
            "tier": _score_tier(predicted_score),
            "model_used": self.best_model_name,
            "neural_nlp": neural_info,
            "classification": classification_info,
            "cluster_persona": cluster_info,
            "nlp_details": nlp_details,
            "features": features,
            "shap": shap_explanation,
            "recommendations": recommendations,
            "optimized_draft": optimized_draft,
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
