"""Jinja2 Tabanlı Akademik HTML (PDF-Ready / @media print) Rapor Oluşturucu.

Harici PDF motoru (WeasyPrint/GTK) bağımlılığı olmadan, tüm grafiklerin Base64
gömülü olduğu, tarayıcıdan 'Yazdır -> PDF Olarak Kaydet' ile doğrudan A4 akademik
rapor çıktısı veren kendi kendine yeten HTML belgeleri üretir.
"""

from __future__ import annotations

import base64
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from jinja2 import Template

from src.config import (
    CLUSTERING_ELBOW_PLOT_PATH,
    CLUSTERING_PCA_PLOT_PATH,
    CONFUSION_MATRIX_PLOT_PATH,
    DIAGNOSTICS_PLOT_PATH,
    EDA_CORR_PLOT_PATH,
    EDA_DIST_PLOT_PATH,
    LEARNING_CURVE_PLOT_PATH,
    ROC_CURVE_PLOT_PATH,
    SHAP_PLOT_PATH,
)

BASE_ACADEMIC_CSS = """
  @page { size: A4; margin: 16mm; }
  body {
      font-family: 'Inter', 'Segoe UI', Arial, sans-serif;
      color: #1E293B;
      background: #F4F6F9;
      margin: 0;
      padding: 24px;
      line-height: 1.55;
  }
  .page {
      max-width: 960px;
      margin: 0 auto;
      background: #FFFFFF;
      border: 1px solid #DCE2EA;
      border-top: 4px solid #172B4D;
      padding: 32px 40px;
  }
  .eyebrow {
      font-family: Consolas, monospace;
      font-size: 11px;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      color: #2563A6;
      margin-bottom: 6px;
  }
  h1 { color: #172B4D; font-size: 22px; margin: 0 0 8px 0; }
  h2 {
      color: #172B4D;
      font-size: 15px;
      border-bottom: 1px solid #DCE2EA;
      padding-bottom: 5px;
      margin-top: 24px;
  }
  p, li { font-size: 13px; color: #334155; }
  .banner-warn {
      background: #FFF8EB;
      border: 1px solid #F0D2A4;
      border-left: 3px solid #C86D1F;
      padding: 10px 14px;
      margin: 14px 0;
      font-size: 12.5px;
      color: #69380B;
  }
  .kpi-grid {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 12px;
      margin: 16px 0;
  }
  .kpi {
      border: 1px solid #DCE2EA;
      border-top: 2px solid #172B4D;
      padding: 10px 12px;
      background: #FFFFFF;
  }
  .kpi-lbl { font-size: 10.5px; text-transform: uppercase; color: #64748B; }
  .kpi-val { font-family: Consolas, monospace; font-size: 17px; font-weight: 700; color: #172B4D; margin-top: 4px; }
  table {
      width: 100%;
      border-collapse: collapse;
      margin: 12px 0 18px 0;
      font-size: 12px;
  }
  th {
      background: #172B4D;
      color: #FFFFFF;
      text-align: left;
      padding: 7px 9px;
      font-weight: 600;
  }
  td { border-bottom: 1px solid #E2E8F0; padding: 6px 9px; color: #1E293B; }
  tr:nth-child(even) td { background: #F8FAFC; }
  .fig { margin: 16px 0; text-align: center; page-break-inside: avoid; }
  .fig img { max-width: 100%; border: 1px solid #DCE2EA; }
  .fig-cap { font-size: 11.5px; color: #475569; margin-top: 5px; text-align: left; }
  .rec-box {
      border: 1px solid #DCE2EA;
      border-left: 3px solid #2563A6;
      padding: 9px 12px;
      margin-bottom: 8px;
      font-size: 12.5px;
      page-break-inside: avoid;
  }
  .mono { font-family: Consolas, monospace; font-size: 11.5px; color: #172B4D; }
  @media print {
      body { background: #FFFFFF; padding: 0; }
      .page { border: none; padding: 0; }
  }
"""


def _encode_image_b64(path: Path) -> Optional[str]:
    if not path.exists():
        return None
    raw = path.read_bytes()
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


SINGLE_REPORT_TEMPLATE = Template(
    """<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8"/>
<title>HookPredictor — Tekil Kanca Analiz Raporu</title>
<style>{{ css }}</style>
</head>
<body>
<div class="page">
  <div class="eyebrow">HookPredictor · XAI Karar Destek Çıktısı · {{ generated_at }}</div>
  <h1>Tekil Video Kancası Viralite ve SHAP Analiz Raporu</h1>
  <p><strong>Platform:</strong> {{ draft.platform }} &nbsp;|&nbsp; <strong>Kategori:</strong> {{ draft.category }} &nbsp;|&nbsp; <strong>Planlanan Saat:</strong> {{ "%02d:00"|format(draft.publish_hour) }}</p>
  <p><strong>Başlık:</strong> {{ draft.title }}<br/>
     <strong>İlk Cümle (Hook):</strong> {{ draft.hook_text }}<br/>
     <strong>Hashtag'ler:</strong> {{ draft.hashtags or "Yok" }}</p>

  <div class="kpi-grid">
    <div class="kpi"><div class="kpi-lbl">Viralite Skoru (ŷ)</div><div class="kpi-val">{{ result.predicted_score }}/100</div></div>
    <div class="kpi"><div class="kpi-lbl">Yüzdelik Dilim</div><div class="kpi-val">{% if result.benchmark %}Üst %{{ "%.0f"|format(result.benchmark.top_percent) }}{% else %}-{% endif %}</div></div>
    <div class="kpi"><div class="kpi-lbl">Etkileşim Oranı</div><div class="kpi-val">%{{ result.predicted_engagement_rate }}</div></div>
    <div class="kpi"><div class="kpi-lbl">Sınıf / Persona</div><div class="kpi-val" style="font-size:12.5px;">{{ cls_label }}</div></div>
  </div>
  {% if result.benchmark and result.benchmark.summary_tr %}<p><strong>Referans Kıyaslaması:</strong> {{ result.benchmark.summary_tr }}</p>{% endif %}

  <h2>1. Karşı-Olgusal (What-If) Optimizasyon Önerileri</h2>
  {% for rec in result.recommendations %}
  <div class="rec-box">
    <strong>[{{ rec.category }}] {{ rec.title }}</strong>
    {% if rec.impact_points > 0 %}<span class="mono"> (Δ +{{ rec.impact_points }} puan / +%{{ rec.impact_pct }})</span>{% endif %}<br/>
    <span>{{ rec.detail }}</span><br/>
    <span class="mono">Önerilen revizyon: {{ rec.example_fix }}</span>
  </div>
  {% endfor %}

  <h2>2. Yerel SHAP Özellik Katkıları (Taban Değer φ₀ = {{ result.shap.base_value }})</h2>
  <table>
    <thead><tr><th>Öznitelik</th><th>Girdi Değeri</th><th>SHAP Katkısı (φⱼ)</th><th>Yön</th></tr></thead>
    <tbody>
      {% for item in result.shap.top_contributions %}
      <tr>
        <td>{{ item.label_tr }}</td>
        <td class="mono">{{ item.value }}</td>
        <td class="mono">{{ "%+.2f"|format(item.shap_value) }}</td>
        <td>{{ "Pozitif" if item.shap_value >= 0 else "Negatif" }}</td>
      </tr>
      {% endfor %}
    </tbody>
  </table>

  <h2>3. Zamansal Öneri</h2>
  <p>Bu taslak için en yüksek skoru üreten paylaşım saati: <strong>{{ result.best_hour.hour_label }}</strong> (Tahmini Skor: <strong>{{ result.best_hour.predicted_score }}</strong>).</p>
</div>
</body>
</html>
"""
)


FULL_REPORT_TEMPLATE = Template(
    """<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8"/>
<title>HookPredictor — Akademik Veri Madenciliği Deney Raporu</title>
<style>{{ css }}</style>
</head>
<body>
<div class="page">
  <div class="eyebrow">Üniversite Veri Madenciliği Dönem Projesi · Otomatik Deneysel Rapor · {{ generated_at }}</div>
  <h1>HookPredictor: Sosyal Medya Kanca Yapısı ve Viralite Tahmin Motoru</h1>
  <p>Bu rapor; veri ön işleme (EDA, aykırı değer ve VIF), çoklu regresyon &amp; hiperparametre optimizasyonu, TF-IDF/N-gram ablasyonu, sınıflandırma, K-Means kümeleme ve Apriori birliktelik kuralları sonuçlarını tek belgede özetler.</p>

  {% if db_stats.is_synthetic_only %}
  <div class="banner-warn">
    <strong>Akademik Veri Kaynağı Beyanı:</strong> Mevcut veri tabanında <strong>{{ db_stats.seed_count }} sentetik (seed)</strong> ve <strong>{{ db_stats.scraped_verified_count }} doğrulanmış canlı kazınmış (scraped)</strong> kayıt bulunmaktadır. Aşağıdaki metrikler sentetik simülasyon verisi üzerindeki doğrulama performansını yansıtmakta olup, gerçek dünya genellemesi için kazınmış veriyle yeniden doğrulama gerektirir.
  </div>
  {% endif %}

  <div class="kpi-grid">
    <div class="kpi"><div class="kpi-lbl">Toplam Örneklem (N)</div><div class="kpi-val">{{ db_stats.total_videos }}</div></div>
    <div class="kpi"><div class="kpi-lbl">En İyi Regresyon (CV R²)</div><div class="kpi-val">{{ best_reg_cv }}</div></div>
    <div class="kpi"><div class="kpi-lbl">En İyi Sınıflandırıcı (F1)</div><div class="kpi-val">{{ best_cls_f1 }}</div></div>
    <div class="kpi"><div class="kpi-lbl">Küme / Apriori Kuralı</div><div class="kpi-val">k={{ clu_k }} / {{ assoc_cnt }}</div></div>
  </div>

  <h2>1. Veri Kalitesi, EDA ve Aykırı Değer Özeti (IQR &amp; Z-Score)</h2>
  {% if eda.outlier_analysis %}
  <table>
    <thead><tr><th>Değişken</th><th>Q1</th><th>Q3</th><th>IQR</th><th>IQR Aykırı (# / %)</th><th>|Z|&gt;3 Aykırı (# / %)</th></tr></thead>
    <tbody>
      {% for r in eda.outlier_analysis[:8] %}
      <tr>
        <td>{{ r.label_tr }}</td><td>{{ r.q1 }}</td><td>{{ r.q3 }}</td><td>{{ r.iqr }}</td>
        <td>{{ r.iqr_outlier_count }} (%{{ r.iqr_outlier_pct }})</td>
        <td>{{ r.z3_outlier_count }} (%{{ r.z3_outlier_pct }})</td>
      </tr>
      {% endfor %}
    </tbody>
  </table>
  {% endif %}
  {% if imgs.eda_corr %}<div class="fig"><img src="{{ imgs.eda_corr }}"/><div class="fig-cap"><strong>Şekil 1.</strong> Öznitelikler ve hedef değişkenler arası Pearson korelasyon ısı haritası.</div></div>{% endif %}

  <h2>2. Regresyon Karşılaştırması, RandomizedSearchCV ve TF-IDF Ablasyonu</h2>
  <p>Model seçimi veri sızıntısını önlemek için <strong>yalnızca 5-katlı CV R²</strong> skoruna göre yapılmıştır. Seçilen model: <strong>{{ reg.best_model }}</strong>.</p>
  {% if reg.models %}
  <table>
    <thead><tr><th>Model</th><th>5-Katlı CV R²</th><th>Test R²</th><th>MAE</th><th>RMSE</th></tr></thead>
    <tbody>
      {% for m in reg.models %}
      <tr><td>{{ m.model }}</td><td class="mono">{{ m.cv_r2 }}</td><td class="mono">{{ m.test_r2 }}</td><td class="mono">{{ m.mae }}</td><td class="mono">{{ m.rmse }}</td></tr>
      {% endfor %}
    </tbody>
  </table>
  {% endif %}
  {% if reg.ablation_tfidf_svd %}
  <p><strong>TF-IDF (1–2 gram) + SVD Ablasyonu:</strong> 36 Öznitelik CV R² = <span class="mono">{{ reg.ablation_tfidf_svd.baseline_36_features_cv_r2 }}</span> → Hibrit (+TF-IDF/SVD) CV R² = <span class="mono">{{ reg.ablation_tfidf_svd.hybrid_tfidf_svd_cv_r2 }}</span> (Δ = <span class="mono">{{ "%+.4f"|format(reg.ablation_tfidf_svd.cv_r2_delta) }}</span>).</p>
  {% endif %}
  {% if imgs.shap %}<div class="fig"><img src="{{ imgs.shap }}"/><div class="fig-cap"><strong>Şekil 2.</strong> En iyi regresyon modeli için global SHAP özellik önemi dağılımı.</div></div>{% endif %}
  {% if imgs.diag %}<div class="fig"><img src="{{ imgs.diag }}"/><div class="fig-cap"><strong>Şekil 3.</strong> Regresyon hata teşhisi (Actual vs Predicted, Residuals vs Predicted, Normallik).</div></div>{% endif %}
  {% if imgs.lc %}<div class="fig"><img src="{{ imgs.lc }}"/><div class="fig-cap"><strong>Şekil 4.</strong> 5-katlı öğrenme eğrisi (Bias–Variance analizi). {{ reg.learning_curve.diagnosis if reg.learning_curve else "" }}</div></div>{% endif %}

  <h2>3. Sınıflandırma Performansı (3 Sınıflı Viralite + İkili ROC)</h2>
  {% if cls.models %}
  <table>
    <thead><tr><th>Model</th><th>CV Macro-F1</th><th>Test Accuracy</th><th>Macro Precision</th><th>Macro Recall</th><th>Macro F1</th><th>ROC-AUC (OvR)</th></tr></thead>
    <tbody>
      {% for m in cls.models %}
      <tr>
        <td>{{ m.model }}</td><td class="mono">{{ m.cv_macro_f1 }}</td><td class="mono">{{ m.test_accuracy }}</td>
        <td class="mono">{{ m.macro_precision }}</td><td class="mono">{{ m.macro_recall }}</td>
        <td class="mono">{{ m.macro_f1 }}</td><td class="mono">{{ m.roc_auc_ovr }}</td>
      </tr>
      {% endfor %}
    </tbody>
  </table>
  {% endif %}
  {% if imgs.cm %}<div class="fig"><img src="{{ imgs.cm }}"/><div class="fig-cap"><strong>Şekil 5.</strong> En iyi sınıflandırıcı ({{ cls.best_model }}) Karmaşıklık Matrisi.</div></div>{% endif %}
  {% if imgs.roc %}<div class="fig"><img src="{{ imgs.roc }}"/><div class="fig-cap"><strong>Şekil 6.</strong> İkili Yüksek Viralite (Üst %25) görevi için çoklu model ROC eğrileri.</div></div>{% endif %}

  <h2>4. Denetimsiz Öğrenme: K-Means Kümeleme (PCA &amp; Silhouette)</h2>
  {% if clu.cluster_profiles %}
  <p>Optimal küme sayısı <strong>k = {{ clu.best_k }}</strong> (Silhouette = <span class="mono">{{ clu.best_silhouette }}</span>, Davies-Bouldin = <span class="mono">{{ clu.best_davies_bouldin }}</span>, 2B PCA açıklanan varyans = %{{ clu.pca_total_explained_pct }}).</p>
  <table>
    <thead><tr><th>Kod</th><th>Kanca Personası</th><th>Video (# / %)</th><th>Ort. Viralite</th><th>Soru %</th><th>Ort. Hashtag</th><th>Prime-Time %</th></tr></thead>
    <tbody>
      {% for p in clu.cluster_profiles %}
      <tr>
        <td>{{ p.code }}</td><td>{{ p.persona_name }}</td><td>{{ p.size }} (%{{ p.share_pct }})</td>
        <td class="mono">{{ p.avg_virality_score }}</td><td>%{{ p.question_rate_pct }}</td>
        <td>{{ p.avg_hashtags }}</td><td>%{{ p.prime_time_pct }}</td>
      </tr>
      {% endfor %}
    </tbody>
  </table>
  {% endif %}
  {% if imgs.pca %}<div class="fig"><img src="{{ imgs.pca }}"/><div class="fig-cap"><strong>Şekil 7.</strong> K-Means kanca personalarının 2B PCA uzayındaki dağılımı.</div></div>{% endif %}

  <h2>5. Apriori Birliktelik Kuralları (En Güçlü 12 Kural)</h2>
  {% if assoc.all_rules %}
  <table>
    <thead><tr><th>Kural (Öncül ⇒ Sonuç)</th><th>Support</th><th>Confidence</th><th>Lift</th><th>Conviction</th></tr></thead>
    <tbody>
      {% for r in assoc.all_rules[:12] %}
      <tr>
        <td>{{ r.rule_str }}</td><td class="mono">{{ r.support }}</td><td class="mono">{{ r.confidence }}</td>
        <td class="mono">{{ r.lift }}</td><td class="mono">{{ r.conviction }}</td>
      </tr>
      {% endfor %}
    </tbody>
  </table>
  {% endif %}

  <h2>6. Veri Sızıntısı (Data Leakage) Denetimi ve Kanal Ablasyonu</h2>
  {% if reg.creator_ablation and reg.creator_ablation.enabled %}
  <p><strong>Kanal Geçmişi Ablasyonu ({{ reg.creator_ablation.cv_strategy }}):</strong> Sadece İçerik (36 öz.) CV R² = <span class="mono">{{ reg.creator_ablation.content_only_cv_r2 }}</span> (MAE {{ reg.creator_ablation.content_only_test_mae }}) → İçerik + Kanal Geçmişi (41 öz.) CV R² = <span class="mono">{{ reg.creator_ablation.content_plus_creator_cv_r2 }}</span> (MAE {{ reg.creator_ablation.content_plus_creator_test_mae }}, <strong>+{{ reg.creator_ablation.cv_r2_gain }} CV R²</strong>).</p>
  {% endif %}
  {% if reg.error_analysis %}
  <p><strong>Kör Test Hata Analizi (n={{ reg.error_analysis.n_test }}):</strong> Tahminlerin <strong>%{{ reg.error_analysis.within_5_pts_pct }}</strong>'i ±5 puan, <strong>%{{ reg.error_analysis.within_10_pts_pct }}</strong>'i ±10 puan bandında (MedAE = <span class="mono">{{ reg.error_analysis.median_abs_error }}</span>).</p>
  {% endif %}
  {% if reg.leakage_audit %}
  <p>Denetim Sonucu: <strong>{{ "GEÇTİ" if reg.leakage_audit.passed else "BAŞARISIZ" }}</strong> · Seçim Kriteri: {{ reg.leakage_audit.model_selection_criterion }} · Train/Test ID Çakışması: {{ reg.leakage_audit.train_test_id_overlap }}.</p>
  {% endif %}

  <h2>7. Proje Bağlantıları</h2>
  <p><strong>Canlı Web Uygulaması:</strong> <a href="https://hookpredictor.streamlit.app/">https://hookpredictor.streamlit.app/</a><br/>
  <strong>GitHub Kaynak Kod Deposu:</strong> <a href="https://github.com/hasanozell/hookpredictor">https://github.com/hasanozell/hookpredictor</a></p>
</div>
</body>
</html>
"""
)


def build_single_analysis_html(draft: Dict[str, Any], result: Dict[str, Any]) -> str:
    """Tek bir kanca analizi için yazdırılabilir (PDF-ready) HTML raporu üretir."""
    cls_label = result["classification"]["predicted_class"] if result.get("classification") else result["tier"]["label"]
    persona_label = result["cluster_persona"]["persona_name"] if result.get("cluster_persona") else "-"
    return SINGLE_REPORT_TEMPLATE.render(
        css=BASE_ACADEMIC_CSS,
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        draft=draft,
        result=result,
        cls_label=cls_label,
        persona_label=persona_label,
    )


def build_full_academic_report_html(
    db_stats: Dict[str, Any],
    model_report: Dict[str, Any],
    eda_report: Dict[str, Any],
    cls_report: Dict[str, Any],
    clu_report: Dict[str, Any],
    assoc_report: Dict[str, Any],
) -> str:
    """Tüm veri madenciliği fazlarını ve Base64 grafikleri içeren tam akademik HTML raporu üretir."""
    imgs = {
        "eda_corr": _encode_image_b64(EDA_CORR_PLOT_PATH),
        "eda_dist": _encode_image_b64(EDA_DIST_PLOT_PATH),
        "shap": _encode_image_b64(SHAP_PLOT_PATH),
        "diag": _encode_image_b64(DIAGNOSTICS_PLOT_PATH),
        "lc": _encode_image_b64(LEARNING_CURVE_PLOT_PATH),
        "cm": _encode_image_b64(CONFUSION_MATRIX_PLOT_PATH),
        "roc": _encode_image_b64(ROC_CURVE_PLOT_PATH),
        "elbow": _encode_image_b64(CLUSTERING_ELBOW_PLOT_PATH),
        "pca": _encode_image_b64(CLUSTERING_PCA_PLOT_PATH),
    }
    best_reg_cv = model_report["models"][0]["cv_r2"] if model_report.get("models") else "-"
    best_cls_f1 = cls_report["models"][0]["macro_f1"] if cls_report.get("models") else "-"
    return FULL_REPORT_TEMPLATE.render(
        css=BASE_ACADEMIC_CSS,
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        db_stats=db_stats,
        reg=model_report,
        eda=eda_report,
        cls=cls_report,
        clu=clu_report,
        assoc=assoc_report,
        imgs=imgs,
        best_reg_cv=best_reg_cv,
        best_cls_f1=best_cls_f1,
        clu_k=clu_report.get("best_k", "-"),
        assoc_cnt=assoc_report.get("total_rules_found", 0),
    )
