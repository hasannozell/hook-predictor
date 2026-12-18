"""HookPredictor Tek Komutluk Uçtan Uca Veri Madenciliği & ML Boru Hattı.

Kullanım:
    python run_pipeline.py                      # Veri -> EDA -> Regresyon/SHAP -> Sınıflandırma -> Kümeleme -> Apriori
    python run_pipeline.py --source scraped     # Yalnızca gerçek kazınmış doğrulanmış verilerle çalıştır
    python run_pipeline.py --scrape             # Önce SeleniumBase ile canlı YouTube Shorts kazı, sonra eğit
    python run_pipeline.py --retrain-only       # Mevcut SQLite verisiyle tüm analiz/modelleri yeniden üret
"""

from __future__ import annotations

import argparse
import logging

from src.database import get_video_stats, init_db
from src.mining.association_rules import run_association_mining
from src.mining.clustering import run_clustering_analysis
from src.mining.eda import run_eda_analysis
from src.ml.classifier import train_and_evaluate_classifiers
from src.ml.source_comparison import run_source_comparison
from src.ml.trainer import train_and_evaluate
from src.scraper.dataset_builder import seed_database

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="HookPredictor Uçtan Uca Veri Madenciliği Boru Hattı")
    parser.add_argument("--seed-count", type=int, default=4000, help="Bootstrap sentetik veri seti boyutu")
    parser.add_argument(
        "--source",
        choices=["all", "scraped", "seed"],
        default="all",
        help="Eğitimde kullanılacak veri kaynağı filtresi (all / scraped / seed)",
    )
    parser.add_argument("--scrape", action="store_true", help="Canlı YouTube Shorts kazımayı çalıştır")
    parser.add_argument("--scrape-mode", choices=["http", "selenium", "hybrid"], default="http", help="Kazıma modu")
    parser.add_argument("--max-per-query", type=int, default=25, help="Canlı kazımada sorgu başına video limiti")
    parser.add_argument("--fetch-details", action="store_true", default=True, help="Detay sayfasından gerçek beğeni/yorum çek")
    parser.add_argument("--retrain-only", action="store_true", help="Yeni veri üretmeden mevcut DB ile boru hattını çalıştır")
    args = parser.parse_args()

    init_db()

    if args.scrape:
        from src.scraper.youtube_shorts_scraper import scrape_youtube_shorts

        logger.info("Faz 1: Herkese açık YouTube Shorts kazıma başlatılıyor (mod=%s)...", args.scrape_mode)
        scrape_res = scrape_youtube_shorts(
            max_per_query=args.max_per_query,
            mode=args.scrape_mode,
            fetch_details=args.fetch_details,
        )
        logger.info("Canlı kazıma özeti: %s", scrape_res)

    if not args.retrain_only and args.source != "scraped":
        stats = get_video_stats()
        if stats["total_videos"] < args.seed_count:
            logger.info("Faz 1: %d videoluk sentetik bootstrap veri seti SQLite'a yazılıyor...", args.seed_count)
            inserted = seed_database(n_samples=args.seed_count)
            logger.info("SQLite'a %d video kaydı işlendi.", inserted)

    source_arg = None if args.source == "all" else args.source

    logger.info("Faz 2/5: EDA, Korelasyon, Aykırı Değer (IQR/Z-Score) ve VIF analizi...")
    eda_rep = run_eda_analysis(source=source_arg)

    logger.info("Faz 3/5: Regresyon (5 model ailesi + TF-IDF/SVD + RandomizedSearchCV + SHAP + Teşhis)...")
    reg_rep = train_and_evaluate(source=source_arg)

    logger.info("Faz 4/5: Sınıflandırma (4 model ailesi + Confusion Matrix + ROC-AUC)...")
    cls_rep = train_and_evaluate_classifiers(source=source_arg)

    logger.info("Faz 5/6: K-Means Kümeleme (PCA/Silhouette) ve Apriori Birliktelik Kuralları...")
    clu_rep = run_clustering_analysis(source=source_arg)
    assoc_rep = run_association_mining(source=source_arg)

    logger.info("Faz 6/6: Gerçek (scraped) vs. Sentetik (seed) Kıyaslama ve Sim-to-Real Analizi...")
    comp_rep = run_source_comparison()
    logger.info("Kaynak kıyaslama durumu: %s (scraped=%d, seed=%d)", comp_rep["status"], comp_rep["scraped_verified_count"], comp_rep["seed_count"])

    logger.info("=== VERİ MADENCİLİĞİ BORU HATTI TAMAMLANDI ===")
    logger.info("Toplam video: %d | Veri kaynakları: %s", reg_rep["n_samples"], eda_rep["source_counts"])
    logger.info(
        "Regresyon (CV R2 seçimi): %s | CV R2=%.4f | Test R2=%.4f | MAE=%.3f",
        reg_rep["best_model"],
        reg_rep["models"][0]["cv_r2"],
        reg_rep["models"][0]["test_r2"],
        reg_rep["models"][0]["mae"],
    )
    logger.info(
        "Sınıflandırma (CV F1 seçimi): %s | CV Macro-F1=%.4f | Test Acc=%.4f | AUC=%.4f",
        cls_rep["best_model"],
        cls_rep["models"][0]["cv_macro_f1"],
        cls_rep["models"][0]["test_accuracy"],
        cls_rep["models"][0]["roc_auc_ovr"],
    )
    logger.info(
        "Kümeleme: k=%d | Silhouette=%.4f | PCA Açıklanan Varyans=%%%.1f",
        clu_rep["best_k"],
        clu_rep["best_silhouette"],
        clu_rep["pca_total_explained_pct"],
    )
    logger.info("Apriori: %d sık öğe kümesi, %d kural çıkarıldı.", assoc_rep["n_frequent_itemsets"], assoc_rep["total_rules_found"])


if __name__ == "__main__":
    main()
