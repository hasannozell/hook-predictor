"""Denetimsiz Öğrenme: K-Means Kümeleme, PCA Projeksiyonu ve Silhouette Analizi.

Amaç:
- Hedef değişkeni (virality_score) kümelemeye DAHİL ETMEDEN yalnızca içerik/kanca
  stratejisi özelliklerinden gizli 'Kanca Personaları' (strateji kümeleri) keşfeder.
- k=2..7 aralığında Elbow (Inertia/WCSS), Silhouette Skoru ve Davies-Bouldin İndeksi hesaplar.
- 2B PCA projeksiyonu ile kümeleri görselleştirir ve her kümenin ortalama viralite performansını profiller.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import (
    CLUSTERING_ELBOW_PLOT_PATH,
    CLUSTERING_PCA_PLOT_PATH,
    CLUSTERING_REPORT_PATH,
    DB_PATH,
    KMEANS_PATH,
    MODELS_DIR,
)
from src.database import load_videos_df
from src.nlp.feature_extractor import build_feature_matrix

matplotlib.use("Agg")
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)

# Kümelemede kullanılacak davranışsal kanca & yayın stratejisi özellikleri (hedef hariç!)
CLUSTER_FEATURES = [
    "has_question_hook",
    "trigger_word_count",
    "urgency_word_count",
    "has_number_hook",
    "hook_char_len",
    "hashtag_count",
    "excess_hashtags",
    "sentiment_intensity",
    "emoji_count",
    "is_prime_time",
    "is_dead_hours",
]


def _name_cluster_persona(profile: Dict[str, float], used_names: set) -> str:
    """Küme merkez ortalamalarına göre açıklayıcı akademik Türkçe persona etiketi üretir."""
    tags: List[str] = []
    if profile["excess_hashtags"] >= 0.9 or profile["hashtag_count"] >= 6.0:
        tags.append("Aşırı Hashtag'li")
    elif 2.8 <= profile["hashtag_count"] <= 5.2:
        tags.append("Dengeli Hashtag'li")

    if profile["has_question_hook"] >= 0.55:
        tags.append("Soru Kancalı")
    elif profile["trigger_word_count"] >= 1.1 or profile["urgency_word_count"] >= 0.5:
        tags.append("Merak & Aciliyet Odaklı")
    elif profile["has_number_hook"] >= 0.55:
        tags.append("Sayısal/Liste Kancalı")
    elif profile["hook_char_len"] >= 85:
        tags.append("Uzun Açıklayıcı")
    else:
        tags.append("Sade Bilgilendirici")

    if profile["is_prime_time"] >= 0.45:
        tags.append("(Prime-Time)")
    elif profile["is_dead_hours"] >= 0.40:
        tags.append("(Düşük Trafik Saati)")

    base_name = " ".join(tags) if tags else "Genel İçerik Profili"
    candidate = base_name
    suffix = 2
    while candidate in used_names:
        candidate = f"{base_name} #{suffix}"
        suffix += 1
    used_names.add(candidate)
    return candidate


def _plot_elbow_silhouette(k_metrics: List[Dict[str, Any]], best_k: int, output_path: Path) -> None:
    """Elbow (WCSS) ve Silhouette Skoru çift panelli akademik grafik."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")

    ks = [m["k"] for m in k_metrics]
    inertias = [m["inertia"] for m in k_metrics]
    sils = [m["silhouette"] for m in k_metrics]

    # Elbow
    ax = axes[0]
    ax.set_facecolor("#FFFFFF")
    ax.plot(ks, inertias, "o-", color="#2563A6", linewidth=2.0, markersize=6)
    ax.axvline(best_k, color="#C86D1F", linestyle="--", linewidth=1.3, label=f"Seçilen k = {best_k}")
    ax.set_title("Dirsek Yöntemi (Elbow / WCSS)", color="#172B4D", fontsize=10.5, fontweight="bold", loc="left")
    ax.set_xlabel("Küme Sayısı (k)", fontsize=9.5, color="#334155")
    ax.set_ylabel("Küme İçi Kareler Toplamı (Inertia)", fontsize=9.5, color="#334155")
    ax.legend(frameon=True, facecolor="#F4F6F9", edgecolor="#CBD5E1", fontsize=8.5)

    # Silhouette
    ax = axes[1]
    ax.set_facecolor("#FFFFFF")
    ax.plot(ks, sils, "s-", color="#16836B", linewidth=2.0, markersize=6)
    ax.axvline(best_k, color="#C86D1F", linestyle="--", linewidth=1.3, label=f"Seçilen k = {best_k}")
    ax.set_title("Silhouette Geçerlilik Analizi", color="#172B4D", fontsize=10.5, fontweight="bold", loc="left")
    ax.set_xlabel("Küme Sayısı (k)", fontsize=9.5, color="#334155")
    ax.set_ylabel("Ortalama Silhouette Skoru", fontsize=9.5, color="#334155")
    ax.legend(frameon=True, facecolor="#F4F6F9", edgecolor="#CBD5E1", fontsize=8.5)

    for a in axes:
        a.set_xticks(ks)
        a.tick_params(colors="#334155", labelsize=8.8)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        for sp in ("bottom", "left"):
            a.spines[sp].set_color("#94A3B8")
        a.grid(linestyle=":", alpha=0.5, color="#CBD5E1")

    plt.tight_layout(pad=1.5)
    fig.savefig(output_path, dpi=150, facecolor="#FFFFFF")
    plt.close(fig)


def _plot_pca_clusters(
    coords: np.ndarray,
    labels: np.ndarray,
    centroids_2d: np.ndarray,
    cluster_names: Dict[int, str],
    explained_var: np.ndarray,
    output_path: Path,
) -> None:
    """2B PCA uzayında K-Means kanca personaları saçılım grafiği."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(9.2, 5.6), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    palette = ["#2563A6", "#16836B", "#C86D1F", "#475569", "#172B4D", "#64748B"]
    unique_labels = sorted(cluster_names.keys())

    # Kalabalık grafik olmaması için en fazla 1500 nokta çiz (merkezler tam veriden)
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(coords), size=min(1500, len(coords)), replace=False)

    for cid in unique_labels:
        mask = labels[sample_idx] == cid
        pts = coords[sample_idx][mask]
        color = palette[cid % len(palette)]
        ax.scatter(
            pts[:, 0],
            pts[:, 1],
            s=18,
            alpha=0.48,
            color=color,
            edgecolors="none",
            label=f"C{cid + 1}: {cluster_names[cid]}",
        )
        ax.scatter(
            centroids_2d[cid, 0],
            centroids_2d[cid, 1],
            s=170,
            marker="X",
            color=color,
            edgecolors="#0F2942",
            linewidths=1.2,
            zorder=5,
        )

    ax.set_xlabel(f"Birinci Temel Bileşen — PC1 (%{explained_var[0] * 100:.1f} varyans)", fontsize=9.5, color="#334155")
    ax.set_ylabel(f"İkinci Temel Bileşen — PC2 (%{explained_var[1] * 100:.1f} varyans)", fontsize=9.5, color="#334155")
    ax.set_title(
        "K-Means Kanca Personaları — 2B PCA Projeksiyonu",
        color="#0F2942",
        fontsize=11.5,
        fontweight="bold",
        loc="left",
        pad=12,
    )
    ax.tick_params(colors="#334155", labelsize=8.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax.spines[sp].set_color("#94A3B8")
    ax.grid(linestyle=":", alpha=0.5, color="#CBD5E1")
    ax.legend(
        loc="best",
        frameon=True,
        facecolor="#FAF9F6",
        edgecolor="#CBD5E1",
        fontsize=8.2,
    )

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, facecolor="#FFFFFF")
    plt.close(fig)


def run_clustering_analysis(
    source: Optional[str] = None,
    db_path: Path = DB_PATH,
    kmeans_path: Path = KMEANS_PATH,
    report_path: Path = CLUSTERING_REPORT_PATH,
    elbow_plot_path: Path = CLUSTERING_ELBOW_PLOT_PATH,
    pca_plot_path: Path = CLUSTERING_PCA_PLOT_PATH,
    random_state: int = 42,
) -> Dict[str, Any]:
    """K-Means + PCA + Silhouette kümeleme boru hattını çalıştırır ve kaydeder."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_videos_df(source=source, verified_only=True, db_path=db_path)
    if len(df) < 50:
        raise ValueError(f"Kümeleme için en az 50 doğrulanmış kayıt gerekli; mevcut: {len(df)}")

    feat_df = build_feature_matrix(df)
    X_raw = feat_df[CLUSTER_FEATURES].copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    # k = 2..7 değerlendirmesi (Silhouette hızı için >2500 satırda sabit 2000 örneklemle hesaplanır)
    sil_sample = min(2000, len(X_scaled))
    k_metrics: List[Dict[str, Any]] = []
    models_by_k: Dict[int, KMeans] = {}

    for k in range(2, 8):
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        lbls = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, lbls, sample_size=sil_sample, random_state=random_state))
        dbi = float(davies_bouldin_score(X_scaled, lbls))
        models_by_k[k] = km
        k_metrics.append(
            {
                "k": k,
                "inertia": round(float(km.inertia_), 2),
                "silhouette": round(sil, 4),
                "davies_bouldin": round(dbi, 4),
            }
        )

    # Anlamlı segmentasyon için k ∈ [3, 6] arasından en yüksek Silhouette skorlu k seçilir
    candidate_k = [m for m in k_metrics if 3 <= m["k"] <= 6]
    best_entry = max(candidate_k, key=lambda m: m["silhouette"])
    best_k = int(best_entry["k"])
    best_km = models_by_k[best_k]
    final_labels = best_km.predict(X_scaled)

    # 2B PCA projeksiyonu
    pca = PCA(n_components=2, random_state=random_state)
    coords_2d = pca.fit_transform(X_scaled)
    centroids_2d = pca.transform(best_km.cluster_centers_)

    # Küme profilleri & persona isimlendirmesi
    prof_df = X_raw.copy()
    prof_df["cluster"] = final_labels
    prof_df["virality_score"] = df["virality_score"].astype(float).values
    prof_df["engagement_rate"] = df["engagement_rate"].astype(float).values

    used_names: set = set()
    cluster_names: Dict[int, str] = {}
    profiles: List[Dict[str, Any]] = []

    for cid in range(best_k):
        sub = prof_df[prof_df["cluster"] == cid]
        means = {col: float(sub[col].mean()) for col in CLUSTER_FEATURES}
        persona = _name_cluster_persona(means, used_names)
        cluster_names[cid] = persona
        profiles.append(
            {
                "cluster_id": cid,
                "code": f"C{cid + 1}",
                "persona_name": persona,
                "size": int(len(sub)),
                "share_pct": round((len(sub) / len(prof_df)) * 100.0, 2),
                "avg_virality_score": round(float(sub["virality_score"].mean()), 2),
                "avg_engagement_rate": round(float(sub["engagement_rate"].mean()), 2),
                "question_rate_pct": round(means["has_question_hook"] * 100.0, 1),
                "avg_triggers": round(means["trigger_word_count"], 2),
                "avg_hashtags": round(means["hashtag_count"], 2),
                "prime_time_pct": round(means["is_prime_time"] * 100.0, 1),
                "avg_hook_len": round(means["hook_char_len"], 1),
            }
        )

    profiles.sort(key=lambda p: p["avg_virality_score"], reverse=True)

    _plot_elbow_silhouette(k_metrics, best_k, elbow_plot_path)
    _plot_pca_clusters(
        coords=coords_2d,
        labels=final_labels,
        centroids_2d=centroids_2d,
        cluster_names=cluster_names,
        explained_var=pca.explained_variance_ratio_,
        output_path=pca_plot_path,
    )

    trained_at = datetime.now(timezone.utc).isoformat()
    bundle = {
        "scaler": scaler,
        "kmeans": best_km,
        "pca": pca,
        "feature_names": CLUSTER_FEATURES,
        "cluster_names": cluster_names,
        "cluster_profiles": {p["cluster_id"]: p for p in profiles},
        "best_k": best_k,
        "trained_at": trained_at,
    }
    joblib.dump(bundle, kmeans_path)

    report = {
        "trained_at": trained_at,
        "n_samples": len(df),
        "source_filter": source or "all",
        "features_used": CLUSTER_FEATURES,
        "best_k": best_k,
        "best_silhouette": best_entry["silhouette"],
        "best_davies_bouldin": best_entry["davies_bouldin"],
        "pca_explained_variance_pct": [round(float(v * 100.0), 2) for v in pca.explained_variance_ratio_],
        "pca_total_explained_pct": round(float(np.sum(pca.explained_variance_ratio_) * 100.0), 2),
        "k_evaluation": k_metrics,
        "cluster_profiles": profiles,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("K-Means kümeleme (k=%d, Silhouette=%.4f) kaydedildi -> %s", best_k, best_entry["silhouette"], report_path)
    return report


if __name__ == "__main__":
    run_clustering_analysis()
