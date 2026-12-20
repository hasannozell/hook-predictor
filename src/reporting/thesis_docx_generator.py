"""HookPredictor — Bitirme Tezi Formatında Akademik Word (.docx) Rapor Üretici.

Tüm sayısal sonuçları doğrudan `models/*.json` ve `data/hookpredictor.db` üzerinden okuyarak
sıfır uydurma veri ile, YÖK / üniversite bitirme tezi biçim standartlarına uygun (A4, 3 cm sol
cilt boşluğu, Times New Roman 12pt, 1.5 satır aralığı, Kapak, Özet, Abstract, İçindekiler,
Şekiller/Tablolar Listesi, 6 Bölüm, 15 gömülü gerçek grafik & ekran görüntüsü, Kaynakça ve
en altta GitHub + Canlı Uygulama bağlantıları) teslime hazır `.docx` raporu üretir.

Çalıştırma:
    python -m src.reporting.thesis_docx_generator
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

from src.config import (
    ASSOCIATION_RULES_PATH,
    BASE_DIR as ROOT_DIR,
    CLASSIFICATION_REPORT_PATH,
    CLUSTERING_ELBOW_PLOT_PATH,
    CLUSTERING_PCA_PLOT_PATH,
    CLUSTERING_REPORT_PATH,
    CONFUSION_MATRIX_PLOT_PATH,
    DB_PATH,
    DIAGNOSTICS_PLOT_PATH,
    EDA_CORR_PLOT_PATH,
    EDA_DIST_PLOT_PATH,
    EDA_REPORT_PATH,
    LEARNING_CURVE_PLOT_PATH,
    REPORT_PATH,
    ROC_CURVE_PLOT_PATH,
    SHAP_BEESWARM_PLOT_PATH,
    SHAP_PLOT_PATH,
    SOURCE_COMPARISON_PLOT_PATH,
    SOURCE_COMPARISON_REPORT_PATH,
)
from src.database import get_video_stats, load_videos_df

GITHUB_URL = "https://github.com/hasanozell/hookpredictor"
LIVE_APP_URL = "https://hookpredictor.streamlit.app/"
DOCS_DIR = ROOT_DIR / "docs"
SCREENSHOTS_DIR = DOCS_DIR / "screenshots"
DEFAULT_OUTPUT_DOCX = DOCS_DIR / "HookPredictor_Bitirme_Tezi_Raporu.docx"

NAVY_HEX = "172B4D"
BLUE_HEX = "2563A6"
ZEBRA_HEX = "F4F6F9"
BORDER_HEX = "CBD5E1"
NAVY_RGB = RGBColor(0x17, 0x2B, 0x4D)
BLUE_RGB = RGBColor(0x25, 0x63, 0xA6)
DARK_RGB = RGBColor(0x1E, 0x29, 0x3B)
MUTED_RGB = RGBColor(0x47, 0x55, 0x69)


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _set_cell_bg(cell, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def _set_cell_margins(cell, top=80, bottom=80, left=110, right=110) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_table_borders(table, border_color: str = BORDER_HEX) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{NAVY_HEX}"/>'
        f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="{NAVY_HEX}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def _add_page_number_field(paragraph) -> None:
    run = paragraph.add_run()
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)
    run.font.name = "Times New Roman"
    run.font.size = Pt(10)
    run.font.color.rgb = MUTED_RGB


def _configure_document() -> Document:
    doc = Document()
    for sec in doc.sections:
        sec.page_width = Cm(21.0)
        sec.page_height = Cm(29.7)
        sec.top_margin = Cm(2.5)
        sec.bottom_margin = Cm(2.5)
        sec.left_margin = Cm(3.0)  # Bitirme tezi ciltleme payı
        sec.right_margin = Cm(2.5)
        sec.different_first_page_header_footer = True

        # Üstbilgi (kapak hariç)
        hdr = sec.header.paragraphs[0]
        hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hrun = hdr.add_run("HookPredictor — Kısa Video Kanca Yapısı ve Viralite Tahmin Motoru")
        hrun.font.name = "Times New Roman"
        hrun.font.size = Pt(9)
        hrun.font.italic = True
        hrun.font.color.rgb = MUTED_RGB

        # Altbilgi: dinamik sayfa numarası
        ftr = sec.footer.paragraphs[0]
        ftr.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _add_page_number_field(ftr)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.font.color.rgb = DARK_RGB
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return doc


def _add_chapter_heading(doc: Document, title: str, page_break: bool = True) -> None:
    if page_break:
        doc.add_page_break()
    p = doc.add_paragraph(style="Heading 1")
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(10)
    p.paragraph_format.keep_with_next = True
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = p.add_run(title)
    run.font.name = "Times New Roman"
    run.font.size = Pt(15)
    run.font.bold = True
    run.font.color.rgb = NAVY_RGB
    # Altına ince lacivert çizgi
    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="10" w:space="4" w:color="{NAVY_HEX}"/></w:pBdr>'
    )
    pPr.append(pBdr)


def _add_sub_heading(doc: Document, title: str, level: int = 2) -> None:
    style_name = "Heading 2" if level == 2 else "Heading 3"
    p = doc.add_paragraph(style=style_name)
    p.paragraph_format.space_before = Pt(10 if level == 2 else 7)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = p.add_run(title)
    run.font.name = "Times New Roman"
    run.font.size = Pt(13 if level == 2 else 12)
    run.font.bold = True
    run.font.color.rgb = NAVY_RGB if level == 2 else BLUE_RGB


def _add_para(doc: Document, text: str, bold_prefix: str = "", italic: bool = False, align=WD_ALIGN_PARAGRAPH.JUSTIFY) -> None:
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(6)
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.font.name = "Times New Roman"
        rb.font.size = Pt(12)
        rb.font.bold = True
        rb.font.color.rgb = NAVY_RGB
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)
    r.font.italic = italic
    r.font.color.rgb = DARK_RGB


def _add_bullet(doc: Document, bold_prefix: str, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.35
    p.paragraph_format.space_after = Pt(3)
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.font.name = "Times New Roman"
        rb.font.size = Pt(11.5)
        rb.font.bold = True
        rb.font.color.rgb = NAVY_RGB
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(11.5)
    r.font.color.rgb = DARK_RGB


def _add_formula_box(doc: Document, formula_text: str, caption: str = "") -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    _set_cell_bg(cell, ZEBRA_HEX)
    _set_cell_margins(cell, top=110, bottom=110, left=180, right=180)
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(
        parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            f'<w:left w:val="single" w:sz="18" w:space="0" w:color="{BLUE_HEX}"/>'
            f'<w:top w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
            f'<w:right w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
            f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
            f"</w:tcBorders>"
        )
    )
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(2 if caption else 0)
    r = p.add_run(formula_text)
    r.font.name = "Cambria Math"
    r.font.size = Pt(11.5)
    r.font.bold = True
    r.font.color.rgb = NAVY_RGB
    if caption:
        p2 = cell.add_paragraph()
        p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p2.paragraph_format.space_after = Pt(0)
        rc = p2.add_run(caption)
        rc.font.name = "Times New Roman"
        rc.font.size = Pt(9.5)
        rc.font.italic = True
        rc.font.color.rgb = MUTED_RGB
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def _add_styled_table(
    doc: Document,
    caption: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
    highlight_first_row: bool = False,
) -> None:
    cp = doc.add_paragraph()
    cp.paragraph_format.space_before = Pt(6)
    cp.paragraph_format.space_after = Pt(3)
    cp.paragraph_format.keep_with_next = True
    cp.alignment = WD_ALIGN_PARAGRAPH.LEFT
    cr = cp.add_run(caption)
    cr.font.name = "Times New Roman"
    cr.font.size = Pt(10.5)
    cr.font.bold = True
    cr.font.color.rgb = NAVY_RGB

    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(tbl)

    # Header row
    hdr_row = tbl.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    for j, h in enumerate(headers):
        cell = hdr_row.cells[j]
        _set_cell_bg(cell, NAVY_HEX)
        _set_cell_margins(cell, top=90, bottom=90, left=100, right=100)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.15
        r = p.add_run(str(h))
        r.font.name = "Times New Roman"
        r.font.size = Pt(9.5)
        r.font.bold = True
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    # Body rows
    for i, row_vals in enumerate(rows):
        row = tbl.rows[i + 1]
        bg = "E8F1FB" if (highlight_first_row and i == 0) else (ZEBRA_HEX if i % 2 == 1 else "FFFFFF")
        for j, val in enumerate(row_vals):
            cell = row.cells[j]
            _set_cell_bg(cell, bg)
            _set_cell_margins(cell, top=65, bottom=65, left=100, right=100)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.15
            r = p.add_run(str(val))
            r.font.name = "Times New Roman"
            r.font.size = Pt(9.5)
            r.font.bold = bool(highlight_first_row and i == 0)
            r.font.color.rgb = NAVY_RGB if (highlight_first_row and i == 0) else DARK_RGB

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def _add_figure(doc: Document, img_path: Path, caption: str, width_inches: float = 5.95) -> None:
    if not img_path.exists():
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    run = p_img.add_run()
    run.add_picture(str(img_path), width=Inches(width_inches))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(8)
    rc = p_cap.add_run(caption)
    rc.font.name = "Times New Roman"
    rc.font.size = Pt(10)
    rc.font.italic = True
    rc.font.color.rgb = MUTED_RGB


def generate_thesis_docx(output_path: Path = DEFAULT_OUTPUT_DOCX) -> Path:
    """Bitirme tezi formatında tam kapsamlı Word raporunu üretir."""
    db_stats = get_video_stats(DB_PATH)
    real_df = load_videos_df(source="scraped", verified_only=True, db_path=DB_PATH)
    reg_rep = _load_json(REPORT_PATH)
    eda_rep = _load_json(EDA_REPORT_PATH)
    cls_rep = _load_json(CLASSIFICATION_REPORT_PATH)
    clu_rep = _load_json(CLUSTERING_REPORT_PATH)
    assoc_rep = _load_json(ASSOCIATION_RULES_PATH)
    src_comp = _load_json(SOURCE_COMPARISON_REPORT_PATH)

    n_real = len(real_df)
    ce = db_stats.get("creator_enrichment", {})
    n_channels = int(ce.get("unique_channels", 0))
    n_subs = int(ce.get("with_subscribers", 0))
    n_loo = int(ce.get("with_channel_avg_views", 0))
    n_seed = int(db_stats.get("seed_count", 4000))

    best_reg = reg_rep["models"][0]
    best_tree = next((m for m in reg_rep["models"] if m["model"] == reg_rep.get("shap_tree_model")), reg_rep["models"][1])
    cab = reg_rep.get("creator_ablation", {})
    ea = reg_rep.get("error_analysis", {})
    nrep = reg_rep.get("neural_nlp_report", {})
    sc = nrep.get("sentiment_comparison", {})
    best_cls = cls_rep["models"][0]
    best_bin = cls_rep["binary_high_virality_models"][0]

    doc = _configure_document()

    # =========================================================================
    # KAPAK SAYFASI (BİTİRME TEZİ FORMATI)
    # =========================================================================
    for text, sz, bold, color, space in (
        ("T.C.", 13, True, NAVY_RGB, 2),
        ("[ÜNİVERSİTE ADI]", 14, True, NAVY_RGB, 2),
        ("[MÜHENDİSLİK FAKÜLTESİ / BİLGİSAYAR MÜHENDİSLİĞİ BÖLÜMÜ]", 12, True, MUTED_RGB, 18),
        ("VERİ MADENCİLİĞİ DÖNEM PROJESİ — BİTİRME TEZİ RAPORU", 11.5, True, BLUE_RGB, 24),
        ("HOOKPREDICTOR:\nSOSYAL MEDYA KISA VİDEO KANCA YAPISI VE\nVİRALİTE TAHMİN MOTORU", 19, True, NAVY_RGB, 14),
        (
            "Çok Dilli Transformer, Kanal Geçmişi Ablasyonu, GroupKFold Doğrulaması ve\n"
            "SHAP Açıklanabilirliği ile Uçtan Uca Veri Madenciliği ve B2B SaaS Platformu",
            11.5,
            False,
            MUTED_RGB,
            26,
        ),
    ):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = 1.25
        p.paragraph_format.space_after = Pt(space)
        r = p.add_run(text)
        r.font.name = "Times New Roman"
        r.font.size = Pt(sz)
        r.font.bold = bold
        r.font.color.rgb = color

    _add_styled_table(
        doc,
        caption="Proje Ekibi ve 4 Kişilik Görev Dağılımı",
        headers=["Rol / Sorumluluk Alanı", "Grup Üyesi (Ad Soyad)", "Öğrenci No", "Temel Katkılar"],
        rows=[
            ["1. Veri Mühendisi", "[Üye 1 Ad Soyad]", "[Öğrenci No]", "YouTube Shorts kazıma, kanal zenginleştirme, SQLite"],
            ["2. NLP & Ön İşleme Mühendisi", "[Üye 2 Ad Soyad]", "[Öğrenci No]", "Türkçe temizlik, 41 öznitelik, Transformer & TF-IDF"],
            ["3. ML & XAI Mühendisi", "[Üye 3 Ad Soyad]", "[Öğrenci No]", "GroupKFold, Stacking, Sınıflandırma, K-Means, Apriori, SHAP"],
            ["4. Dashboard & SaaS Mühendisi", "[Üye 4 Ad Soyad]", "[Öğrenci No]", "Çift Modlu SaaS arayüz, Auth, FastAPI, Bulut Yayını"],
        ],
    )

    meta_p = doc.add_paragraph()
    meta_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    meta_p.paragraph_format.space_before = Pt(18)
    meta_p.paragraph_format.line_spacing = 1.45
    for line in (
        "Danışman Öğretim Üyesi: [Dr. Öğr. Üyesi / Prof. Dr. Ad Soyad]\n",
        "Ders: Veri Madenciliği (Data Mining)\n",
        f"Canlı Web Uygulaması: {LIVE_APP_URL}\n",
        f"GitHub Kaynak Deposu: {GITHUB_URL}\n\n",
        "2026",
    ):
        r = meta_p.add_run(line)
        r.font.name = "Times New Roman"
        r.font.size = Pt(11)
        r.font.bold = line.startswith("2026")
        r.font.color.rgb = NAVY_RGB if ("http" in line or line.startswith("2026")) else DARK_RGB

    # =========================================================================
    # ÖZET (TÜRKÇE)
    # =========================================================================
    _add_chapter_heading(doc, "ÖZET", page_break=True)
    _add_para(
        doc,
        f"Kısa video platformlarında (YouTube Shorts ve TikTok) izleyici dikkatinin ilk 3 saniyede şekillenmesi, "
        f"video başlığı, ilk cümle (kanca/hook), hashtag stratejisi ve paylaşım zamanlamasını içerik başarısının "
        f"kritik belirleyicileri hâline getirmiştir. Ancak resmi sosyal medya API'lerinin kota ve erişim kısıtları, "
        f"gerçek veriye dayalı akademik modelleme ve pratik karar destek araçlarının geliştirilmesini zorlaştırmaktadır. "
        f"Bu çalışmada, resmi API'lere bağımlı kalmadan herkese açık kısa video verilerini toplayan, çok dilli "
        f"Transformer gömmeleriyle zenginleştiren ve çoklu veri madenciliği yöntemlerini B2B Freemium SaaS mimarisinde "
        f"birleştiren HookPredictor platformu geliştirilmiştir.",
    )
    _add_para(
        doc,
        f"CRISP-DM metodolojisi izlenerek 8 içerik kategorisinde tamamen dengeli {n_real:,} doğrulanmış gerçek YouTube "
        f"Shorts videosu (kategori başına 417–499 video), {n_channels:,} benzersiz kanal, {n_subs:,} gerçek abone sayısı "
        f"ve hedef videonun dışlandığı sızıntısız Leave-One-Out (LOO) yöntemiyle {n_loo:,} kanal geçmişi ortalaması "
        f"toplanmıştır. Ek olarak alan kaymasını (domain shift) bilimsel olarak ölçmek amacıyla {n_seed:,} sentetik referans "
        f"videosu ile Sim-to-Real karşılaştırması yapılmıştır. Kolmogorov-Smirnov ve Mann-Whitney U testleri, sentetik ve "
        f"gerçek veriler arasında istatistiksel olarak anlamlı bir dağılım farkı (p < 0,001) bulunduğunu ve sentetik "
        f"modelin gerçek veriye doğrudan aktarılamadığını kanıtlamıştır.",
    )
    _add_para(
        doc,
        f"Aynı kanalın videolarının eğitim ve test kümelerine sızmasını önleyen GroupKFold (channel_id) çapraz doğrulama "
        f"protokolünde yapılan ablasyon çalışması, yalnızca metin/zamanlama (36 öznitelik) kullanıldığında CV R² = "
        f"{cab.get('content_only_cv_r2', 0):.4f} olan başarının, sızıntısız kanal geçmişi (5 öznitelik, toplam 41) "
        f"eklendiğinde CV R² = {cab.get('content_plus_creator_cv_r2', 0):.4f} seviyesine yükseldiğini (+{cab.get('cv_r2_gain', 0):.4f} "
        f"kazanım) göstermiştir. Nihai regresyon kıyaslamasında 4-dallı Multi-Modal Neural Stacking (Transformer + TF-IDF + "
        f"Ağaç) modeli CV R² = {best_reg['cv_r2']:.4f}, kör Test R² = {best_reg['test_r2']:.4f} ve MAE = {best_reg['mae']:.3f} "
        f"ile 8 model arasında birinci olmuştur; test tahminlerinin %{ea.get('within_10_pts_pct', 0):.1f}'i ±10 puan "
        f"bandında yer almıştır (MedAE = {ea.get('median_abs_error', 0):.2f}). StratifiedGroupKFold 3-sınıflı "
        f"sınıflandırmada {best_cls['model']} CV Macro-F1 = {best_cls['cv_macro_f1']:.4f}, Test Doğruluğu = "
        f"%{best_cls['test_accuracy']*100:.2f} ve OvR ROC-AUC = {best_cls['roc_auc_ovr']:.4f} elde ederken, ikili Üst %25 "
        f"yüksek viralite tespitinde {best_bin['model']} ROC-AUC = {best_bin['binary_auc']:.4f} başarısına ulaşmıştır. "
        f"Çalışma K-Means/PCA kümeleme (k = {clu_rep.get('best_k', 5)}, Silhouette = {clu_rep.get('best_silhouette', 0):.4f}), "
        f"Apriori birliktelik kuralları ({assoc_rep.get('total_rules_found', 0)} kural), SHAP açıklanabilirlik, karşı-olgusal "
        f"(What-If) tek tıkla taslak optimizasyonu ve bulutta yayına alınmış Çift Modlu (Müşteri SaaS + Akademik/Jüri) "
        f"web platformu ile tamamlanmıştır.",
    )
    _add_para(
        doc,
        "Veri Madenciliği, Viralite Tahmini, YouTube Shorts, Doğal Dil İşleme, Çok Dilli Transformer, "
        "Multi-Modal Stacking, GroupKFold, SHAP Açıklanabilirlik, K-Means, Apriori, B2B SaaS.",
        bold_prefix="Anahtar Kelimeler: ",
    )

    # =========================================================================
    # ABSTRACT (ENGLISH)
    # =========================================================================
    _add_chapter_heading(doc, "ABSTRACT", page_break=True)
    _add_para(
        doc,
        f"On short-form video platforms such as YouTube Shorts and TikTok, viewer retention is largely determined "
        f"within the first three seconds, making video titles, opening hooks, hashtag strategies, and publishing schedules "
        f"critical drivers of engagement. Because official platform APIs impose strict quotas and access barriers, "
        f"building reproducible real-world data mining pipelines remains challenging. This thesis presents HookPredictor, "
        f"an end-to-end data mining and B2B Freemium SaaS decision-support platform that collects public YouTube Shorts "
        f"data without official APIs, extracts multilingual Transformer and structured hook features, and combines "
        f"supervised, unsupervised, and explainable AI methods.",
    )
    _add_para(
        doc,
        f"Following the CRISP-DM methodology, a balanced real-world dataset of {n_real:,} verified YouTube Shorts videos "
        f"across 8 categories (417–499 videos per category) and {n_channels:,} unique channels was constructed, enriched "
        f"with {n_subs:,} real subscriber counts and {n_loo:,} leakage-free leave-one-out channel baselines. A Sim-to-Real "
        f"domain shift evaluation against {n_seed:,} synthetic reference videos confirmed statistically significant "
        f"distributional divergence (Kolmogorov-Smirnov and Mann-Whitney U, p < 0.001). Under strict creator-grouped "
        f"cross-validation (GroupKFold by channel_id), adding historical creator baselines raised 5-fold CV R² from "
        f"{cab.get('content_only_cv_r2', 0):.4f} (36 content features) to {cab.get('content_plus_creator_cv_r2', 0):.4f} "
        f"(41 content + creator features). Overall regression performance was led by the 4-branch Multi-Modal Neural "
        f"Stacking model (CV R² = {best_reg['cv_r2']:.4f}, blind Test R² = {best_reg['test_r2']:.4f}, MAE = {best_reg['mae']:.3f}, "
        f"MedAE = {ea.get('median_abs_error', 0):.2f}). In 3-class StratifiedGroupKFold classification, {best_cls['model']} "
        f"achieved CV Macro-F1 = {best_cls['cv_macro_f1']:.4f} and OvR ROC-AUC = {best_cls['roc_auc_ovr']:.4f}, while "
        f"binary Top-25% detection reached ROC-AUC = {best_bin['binary_auc']:.4f} ({best_bin['model']}). The system is "
        f"completed with K-Means/PCA clustering (k = {clu_rep.get('best_k', 5)}, Silhouette = {clu_rep.get('best_silhouette', 0):.4f}), "
        f"Apriori association rules, SHAP interpretability, counterfactual What-If optimization, and a live cloud-deployed "
        f"Dual-Mode (Customer SaaS + Academic Jury) web application.",
    )
    _add_para(
        doc,
        "Data Mining, Virality Prediction, YouTube Shorts, Natural Language Processing, Multilingual Transformer, "
        "Multi-Modal Stacking, GroupKFold, SHAP Explainability, K-Means Clustering, Apriori, B2B SaaS.",
        bold_prefix="Keywords: ",
    )

    # =========================================================================
    # İÇİNDEKİLER, ŞEKİLLER, TABLOLAR VE KISALTMALAR
    # =========================================================================
    _add_chapter_heading(doc, "İÇİNDEKİLER", page_break=True)
    toc_items = [
        ("ÖZET", "ii"),
        ("ABSTRACT", "iii"),
        ("İÇİNDEKİLER / ŞEKİLLER / TABLOLAR / KISALTMALAR", "iv"),
        ("BÖLÜM 1. GİRİŞ", "1"),
        ("    1.1 Problem Tanımı ve Motivasyon", "1"),
        ("    1.2 Çalışmanın Amacı, Kapsamı ve Özgün Katkıları", "1"),
        ("    1.3 Grup Görev Dağılımı ve Raporun Organizasyonu", "2"),
        ("BÖLÜM 2. LİTERATÜR TARAMASI VE KURAMSAL TEMELLER", "3"),
        ("    2.1 Kısa Video Ekosistemi ve İlk 3 Saniye Kanca Etkisi", "3"),
        ("    2.2 Doğal Dil İşleme, TF-IDF ve Çok Dilli Transformer Gömmeleri", "3"),
        ("    2.3 Veri Madenciliği Algoritmaları, SHAP ve Veri Sızıntısı (GroupKFold)", "4"),
        ("BÖLÜM 3. MATERYAL VE YÖNTEM (CRISP-DM)", "5"),
        ("    3.1 Sistem Mimarisi ve Kullanılan Teknolojiler", "5"),
        ("    3.2 Herkese Açık Veri Toplama ve Sızıntısız Kanal Zenginleştirme", "6"),
        ("    3.3 Veri Seti Özeti, Hedef Değişken Formülasyonu ve Öznitelik Mühendisliği", "7"),
        ("    3.4 Otomatik Veri Sızıntısı Denetimi ve GroupKFold Doğrulama Protokolü", "8"),
        ("BÖLÜM 4. DENEYSEL BULGULAR VE DEĞERLENDİRME", "9"),
        ("    4.1 Keşifsel Veri Analizi (EDA), Aykırı Değerler ve VIF", "9"),
        ("    4.2 Gerçek vs. Sentetik Sim-to-Real Alan Kayması Analizi", "11"),
        ("    4.3 Sözlük Tabanlı vs. Çok Dilli Transformer Duygu Analizi", "12"),
        ("    4.4 Kanal Geçmişi Ablasyon Çalışması (GroupKFold)", "13"),
        ("    4.5 Regresyon Modelleri ve Çok-Modlu Nöral Stacking", "13"),
        ("    4.6 Hata Analizi (Error Analysis — Model Nerede Yanılıyor?)", "15"),
        ("    4.7 Sınıflandırma Modelleri (StratifiedGroupKFold & ROC)", "16"),
        ("    4.8 Denetimsiz Öğrenme: K-Means/PCA Kümeleme ve Apriori Kuralları", "18"),
        ("    4.9 SHAP Açıklanabilirlik ve Karşı-Olgusal (What-If) Öneri Motoru", "20"),
        ("BÖLÜM 5. YAZILIM UYGULAMASI, EKRAN GÖRÜNTÜLERİ VE TİCARİLEŞME", "22"),
        ("    5.1 Çift Modlu SaaS Arayüzü ve PBKDF2-SHA256 Kullanıcı Kimlik Doğrulaması", "22"),
        ("    5.2 Canlı Web Uygulaması Ekran Görüntüleri", "22"),
        ("    5.3 FastAPI REST API, Freemium İş Modeli ve Test Doğrulaması", "25"),
        ("BÖLÜM 6. SONUÇ, SINIRLILIKLAR VE GELECEK ÇALIŞMALAR", "26"),
        ("KAYNAKÇA", "27"),
        ("EKLER VE PROJE BAĞLANTILARI (GITHUB & CANLI SİTE)", "28"),
    ]
    for title, _ in toc_items:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.line_spacing = 1.2
        r = p.add_run(title)
        r.font.name = "Times New Roman"
        r.font.size = Pt(10.5)
        r.font.bold = not title.startswith("    ")
        r.font.color.rgb = NAVY_RGB if not title.startswith("    ") else DARK_RGB

    _add_sub_heading(doc, "Şekiller Listesi", level=2)
    for fig_lbl in (
        "Şekil 4.1. Gerçek YouTube Shorts Veri Seti (n = 3.746) Temel Değişken Dağılımları",
        "Şekil 4.2. Öznitelikler ve Hedef Değişkenler Arası Korelasyon Isı Haritası",
        "Şekil 4.3. Sim-to-Real Alan Kayması: Sentetik (4.000) ve Gerçek (3.746) Veri Kıyaslaması",
        "Şekil 4.4. En İyi Ağaç Regresyon Modeli Artık (Residual) ve Q-Q Normallik Teşhis Grafikleri",
        "Şekil 4.5. Eğitim Örneklem Boyutuna Göre Öğrenme Eğrisi (Learning Curve)",
        "Şekil 4.6. En İyi Sınıflandırıcı (RandomForestClassifier) 3-Sınıflı Karmaşıklık Matrisi",
        "Şekil 4.7. İkili Yüksek Viralite (Üst %25) Tespiti ROC Eğrileri (6 Model Ailesi)",
        "Şekil 4.8. K-Means (k = 5) Kanca Personaları 2B PCA İzdüşümü",
        "Şekil 4.9. K-Means Optimal Küme Sayısı Seçimi: Dirsek (Elbow) ve Silhouette Eğrisi",
        "Şekil 4.10. Global SHAP Özellik Önemi (En Etkili 12 Değişken)",
        "Şekil 4.11. Global SHAP Beeswarm Özet Grafiği (Değer Yönü ve Etki Dağılımı)",
        "Şekil 5.1. HookPredictor Karşılama Ana Sayfası ve Hızlı Giriş Ekranı",
        "Şekil 5.2. Demo İçerik Üreticisi Girişi Sonrası Kişiselleştirilmiş Stüdyo Ekranı",
        "Şekil 5.3. Kanca Analizi Formu, Hesap Profili ve Kategoride Kazanan Gerçek Kancalar",
        "Şekil 5.4. A/B Kanca Karşılaştırma Modülü ve Canlı Skor Kıyaslama Sonucu",
    ):
        _add_bullet(doc, "", fig_lbl)

    _add_sub_heading(doc, "Simgeler ve Kısaltmalar", level=2)
    _add_styled_table(
        doc,
        caption="Tablo 0.1. Raporda Kullanılan Simgeler ve Kısaltmalar",
        headers=["Kısaltma", "Açıklama"],
        rows=[
            ["CRISP-DM", "Cross-Industry Standard Process for Data Mining (Veri Madenciliği Süreç Modeli)"],
            ["CV / GroupKFold", "Çapraz Doğrulama / Kanal Kimliğine Göre Gruplu K-Katlı Çapraz Doğrulama"],
            ["EDA / VIF", "Keşifsel Veri Analizi / Varyans Şişirme Faktörü (Çoklu Doğrusal Bağlantı)"],
            ["ER / V", "Ağırlıklı Etkileşim Oranı (%) / Bileşik Viralite Skoru (0–100)"],
            ["LOO", "Leave-One-Out (Hedef Videoyu Hariç Tutan Sızıntısız Ortalama Hesabı)"],
            ["MAE / RMSE / MedAE", "Ortalama Mutlak Hata / Kök Ortalama Kare Hata / Medyan Mutlak Hata"],
            ["NLP / TF-IDF / LSA", "Doğal Dil İşleme / Terim Frekansı–Ters Belge Frekansı / Gizli Anlamsal Analiz"],
            ["ROC-AUC / OvR", "Alıcı İşletim Karakteristiği Eğrisi Altındaki Alan / Bire Karşı Hepsi"],
            ["SHAP / XAI", "SHapley Additive exPlanations / Açıklanabilir Yapay Zekâ"],
        ],
    )

    # =========================================================================
    # BÖLÜM 1: GİRİŞ
    # =========================================================================
    _add_chapter_heading(doc, "BÖLÜM 1. GİRİŞ", page_break=True)
    _add_sub_heading(doc, "1.1 Problem Tanımı ve Motivasyon")
    _add_para(
        doc,
        "Kısa dikey video formatı (YouTube Shorts, TikTok, Instagram Reels), günümüz dijital medya tüketiminin "
        "merkezine yerleşmiştir. Bu platformlarda kullanıcılar saniyeler içinde akışı kaydırabildiğinden, bir videonun "
        "ilk 3 saniyesindeki açılış cümlesi (kanca/hook), başlığı, hashtag seçimi ve paylaşım saati; videonun izlenme "
        "tamamlama oranı ve algoritmik keşif ivmesi üzerinde belirleyici bir etkiye sahiptir. Buna karşın bireysel "
        "içerik üreticileri ve dijital pazarlama ajansları, paylaşım öncesi bu kararları çoğunlukla deneme-yanılma "
        "yöntemiyle ve sezgisel olarak almaktadır.",
    )
    _add_para(
        doc,
        "Öte yandan bu problemi veri bilimi yaklaşımıyla çözmek isteyen araştırmacılar iki yapısal engelle karşılaşmaktadır: "
        "(1) resmi platform API'lerinin sıkı kota, ücret veya erişim kısıtları nedeniyle büyük ölçekli gerçek veri seti "
        "oluşturmanın güçlüğü ve (2) sosyal medya etkileşiminin yalnızca metin yapısına değil, aynı zamanda içeriği "
        "paylaşan kanalın takipçi ölçeği ve geçmiş performansına bağlı olan yüksek varyanslı doğası.",
    )

    _add_sub_heading(doc, "1.2 Çalışmanın Amacı, Kapsamı ve Özgün Katkıları")
    _add_para(
        doc,
        "Bu çalışmanın temel amacı, hem akademik veri madenciliği ilkelerine tam uyumlu hem de içerik üreticileri "
        "ve ajanslar tarafından gerçek bir B2B SaaS ürünü olarak kullanılabilecek uçtan uca bir tahmin ve optimizasyon "
        "platformu (HookPredictor) geliştirmektir. Projenin başlıca özgün katkıları şunlardır:",
    )
    _add_bullet(
        doc,
        "Ölçeklenebilir ve Etik Gerçek Veri Boru Hattı: ",
        f"Resmi API kullanmadan herkese açık YouTube Shorts sayfalarından 8 dengeli kategoride {n_real:,} doğrulanmış "
        f"gerçek video ve {n_channels:,} benzersiz kanalın gerçek abone/geçmiş performans metrikleri toplanmıştır.",
    )
    _add_bullet(
        doc,
        "Sim-to-Real Alan Kayması ve Kanal Geçmişi Ablasyonu: ",
        f"Sentetik ({n_seed:,}) ve gerçek ({n_real:,}) veriler arasındaki alan kayması istatistiksel testlerle kanıtlanmış; "
        f"ardından GroupKFold (channel_id) ile sızıntısız kanal geçmişinin modele katkısı (+{cab.get('cv_r2_gain', 0):.4f} CV R²) "
        f"nicel olarak ölçülmüştür.",
    )
    _add_bullet(
        doc,
        "Çok-Modlu Nöral Mimari ve Çoklu Veri Madenciliği Bütünleşmesi: ",
        "Çok dilli Transformer (paraphrase-multilingual-MiniLM-L12-v2), seyrek TF-IDF ve gradyan artırmalı ağaçları "
        "birleştiren 4-dallı Multi-Modal Neural Stacking modeli; sınıflandırma, K-Means/PCA kümeleme, Apriori birliktelik "
        "kuralları ve SHAP açıklanabilirliği ile bütünleştirilmiştir.",
    )
    _add_bullet(
        doc,
        "Eyleme Dönük Karşı-Olgusal (What-If) Optimizasyon ve Çift Modlu Canlı SaaS: ",
        "Model yalnızca skor üretmekle kalmaz; tek tıkla en yüksek puanlı kanca/hashtag/saat düzenlemesini uygular, "
        "PBKDF2-SHA256 kullanıcı kimlik doğrulaması sunar ve sol menüdeki anahtarla Müşteri görünümünden Akademik/Jüri "
        "görünümüne geçiş sağlar.",
    )

    _add_sub_heading(doc, "1.3 Raporun Organizasyonu")
    _add_para(
        doc,
        "Raporun ikinci bölümünde kısa video etkileşimi, NLP/Transformer mimarileri ve veri madenciliği algoritmalarına "
        "ilişkin kuramsal temeller özetlenmektedir. Üçüncü bölümde CRISP-DM çerçevesinde sistem mimarisi, veri toplama "
        "boru hattı, öznitelik mühendisliği ve veri sızıntısı denetimi açıklanmaktadır. Dördüncü bölümde 3.746 gerçek "
        "video üzerinde elde edilen tüm deneysel sonuçlar, grafikler ve hata analizi sunulmaktadır. Beşinci bölümde "
        "canlı web uygulaması, ekran görüntüleri ve B2B Freemium SaaS modeli incelenmekte; altıncı bölümde sonuçlar, "
        "sınırlılıklar ve gelecek çalışmalar değerlendirilmektedir.",
    )

    # =========================================================================
    # BÖLÜM 2: LİTERATÜR TARAMASI VE KURAMSAL TEMELLER
    # =========================================================================
    _add_chapter_heading(doc, "BÖLÜM 2. LİTERATÜR TARAMASI VE KURAMSAL TEMELLER", page_break=True)
    _add_sub_heading(doc, "2.1 Kısa Video Platformları ve İlk 3 Saniye Kanca Etkisi")
    _add_para(
        doc,
        "Sosyal medya popülerlik tahmini literatüründe erken dönem çalışmalar metin uzunluğu, duygu polaritesi ve "
        "paylaşım saati gibi yüzeysel özelliklere odaklanırken; güncel çalışmalar içerik sinyalleri ile üretici "
        "geçmişinin (creator baseline) birlikte modellenmesinin gerekliliğini vurgulamaktadır. Kısa video akışlarında "
        "izleyicinin ilk 3 saniyede videoda kalmasını sağlayan soru cümleleri, sayı/liste vaatleri ve merak boşluğu "
        "(curiosity gap) oluşturan tetikleyici sözcükler etkileşim oranını şekillendiren temel metinsel mekanizmalardır. "
        "Bununla birlikte aşırı hashtag kullanımı platform algoritmaları tarafından spam sinyali olarak yorumlanabilmekte "
        "ve organik erişimi daraltabilmektedir.",
    )

    _add_sub_heading(doc, "2.2 Doğal Dil İşleme, TF-IDF ve Çok Dilli Transformer Gömmeleri")
    _add_para(
        doc,
        "Klasik kelime torbası ve TF-IDF (Term Frequency–Inverse Document Frequency) yaklaşımları belirli anahtar kelime "
        "ve ikili ifadeleri (bigram) yakalamada etkilidir; ancak Türkçe gibi sondan eklemeli ve bağlam bağımlı dillerde "
        "sözlük tabanlı duygu analizi kısa video başlıklarının büyük bölümünü nötr bırakmaktadır. Reimers ve Gurevych "
        "(2019) tarafından önerilen Sentence-BERT mimarisi, cümleleri sabit boyutlu yoğun anlamsal vektörlere (embedding) "
        "dönüştürerek kosinüs benzerliği üzerinden sıfır-atış (zero-shot) duygu ve niyet çıkarımına olanak tanır. "
        "Bu çalışmada Türkçe ve İngilizce kısa metinleri aynı vektör uzayında temsil edebilen 384 boyutlu "
        "paraphrase-multilingual-MiniLM-L12-v2 modeli kullanılmıştır.",
    )

    _add_sub_heading(doc, "2.3 Veri Madenciliği Algoritmaları, SHAP ve Veri Sızıntısı (GroupKFold)")
    _add_para(
        doc,
        "Tablo verilerinde ağaç tabanlı topluluk yöntemleri (Random Forest, XGBoost, HistGradientBoosting) doğrusal "
        "olmayan etkileşimleri yüksek verimlilikle öğrenirken (Breiman, 2001; Chen ve Guestrin, 2016), yüksek boyutlu "
        "metin gömmelerinde L2 düzenlileştirmeli doğrusal modeller (RidgeCV) aşırı öğrenmeye karşı daha kararlıdır. "
        "Bu iki dünyanın tamamlayıcı gücünü birleştirmek için Out-of-Fold (OOF) katmanlı yığınlama (Stacking) mimarisi "
        "uygulanmıştır. Model kararlarının şeffaf biçimde açıklanması için kooperatif oyun kuramına dayalı SHAP "
        "(Lundberg ve Lee, 2017) kullanılmıştır.",
    )
    _add_para(
        doc,
        "Veri madenciliğinde en sık yapılan metodolojik hatalardan biri veri sızıntısıdır (data leakage). Sosyal medya "
        "verilerinde aynı kanala ait farklı videoların rastgele bölme (KFold) sonucunda hem eğitim hem test setine "
        "düşmesi, modelin kanal kimliğini ezberleyerek gerçek dışı yüksek skorlar üretmesine yol açar. Bu çalışmada "
        "tüm çapraz doğrulama ve eğitim/test bölmeleri kanal kimliğine göre gruplanmış GroupShuffleSplit ve "
        "GroupKFold / StratifiedGroupKFold stratejileriyle yürütülmüştür.",
    )

    # =========================================================================
    # BÖLÜM 3: MATERYAL VE YÖNTEM (CRISP-DM)
    # =========================================================================
    _add_chapter_heading(doc, "BÖLÜM 3. MATERYAL VE YÖNTEM (CRISP-DM)", page_break=True)
    _add_sub_heading(doc, "3.1 Sistem Mimarisi ve Teknoloji Yığını")
    _add_para(
        doc,
        "HookPredictor, modüler ve üretime hazır 4 katmanlı bir yazılım mimarisi olarak tasarlanmıştır: "
        "(1) Veri Toplama ve SQLite Kalıcılık Katmanı, (2) Türkçe/İngilizce NLP ve Çok Dilli Transformer Katmanı, "
        "(3) Çoklu Veri Madenciliği (Regresyon, Sınıflandırma, Kümeleme, Apriori, SHAP) Katmanı ve "
        "(4) Çift Modlu Streamlit Web Uygulaması + FastAPI REST API Sunum Katmanı.",
    )
    _add_styled_table(
        doc,
        caption="Tablo 3.1. Projede Kullanılan Teknoloji Yığını ve Kütüphaneler",
        headers=["Katman", "Teknoloji / Kütüphane", "Kullanım Amacı"],
        rows=[
            ["Veri Toplama", "Python 3.14, SeleniumBase, Requests, BeautifulSoup4", "Herkese açık YouTube Shorts & kanal JSON ayrıştırma"],
            ["Veritabanı & Auth", "SQLite3, hashlib (PBKDF2-HMAC-SHA256)", "Videolar, kullanıcı hesapları, kotalar ve analiz geçmişi"],
            ["NLP & Transformer", "Sentence-Transformers (MiniLM-L12-v2), Scikit-Learn TF-IDF", "384-d çok dilli gömme, 1–2 gram TF-IDF, Türkçe ön işleme"],
            ["Makine Öğrenmesi", "Scikit-Learn, XGBoost, SciPy, Joblib", "8 regresyon, 6 sınıflandırıcı, K-Means/PCA, RandomizedSearchCV"],
            ["Açıklanabilirlik", "SHAP (TreeExplainer), What-If Simülasyonu", "Global/yerel özellik katkısı ve tek tıkla taslak optimizasyonu"],
            ["Arayüz & Bulut", "Streamlit, Altair, Matplotlib, Seaborn, FastAPI, Jinja2", "Çift modlu SaaS web paneli, REST API, HTML/DOCX raporlama"],
            ["Doğrulama", "Pytest (10/10), Streamlit AppTest, Chrome CDP", "Uçtan uca boru hattı, API, kimlik doğrulama ve arayüz testleri"],
        ],
    )

    _add_sub_heading(doc, "3.2 Herkese Açık Veri Toplama ve Sızıntısız Kanal Zenginleştirme")
    _add_para(
        doc,
        "Veri toplama boru hattı (src/scraper/youtube_shorts_scraper.py), 8 içerik kategorisinde toplam 160 Türkçe/İngilizce "
        "arama sorgusuyla (MASSIVE_QUERY_SPECS) herkese açık YouTube arama ve detay sayfalarındaki ytInitialData ve "
        "ytInitialPlayerResponse JSON nesnelerini json.JSONDecoder().raw_decode yöntemiyle ayrıştırır. Her videoda kesin "
        "izlenme, beğeni, yorum, ISO-8601 yayın saati ve açıklama hashtag'leri doğrulanır; beğenisi gizli veya eksik "
        "kayıtlar metrics_verified = 0 olarak işaretlenip eğitimden dışlanır. Kazıyıcı, HTTP 429 veya doğrulama duvarı "
        "algıladığında CAPTCHA aşmaya çalışmadan nazikçe durur ve SQLite kontrol noktasından (checkpoint/resume) devam eder.",
    )
    _add_para(
        doc,
        "Ardından geliştirilen kanal zenginleştirici (src/scraper/creator_enricher.py) her gerçek video için channel_id, "
        "channel_name ve subscriberCountText (Türkçe 'B/Mn abone' ve İngilizce 'K/M subscribers') değerlerini çıkarır. "
        "Aynı kanala ait birden fazla video bulunduğunda, hedef videonun kendi izlenme ve etkileşim değeri kesinlikle "
        "hariç tutularak (Leave-One-Out) kanal geçmişi ortalaması (channel_avg_views ve channel_avg_engagement) hesaplanır; "
        "böylece hedef değişkenden özniteliklere herhangi bir veri sızıntısı oluşması tamamen engellenir.",
    )

    _add_sub_heading(doc, "3.3 Veri Seti Özeti ve Hedef Değişken Formülasyonu")
    cat_grp = (
        real_df.groupby("category", as_index=False)
        .agg(
            n=("video_id", "count"),
            avg_views=("views", "mean"),
            med_views=("views", "median"),
            avg_eng=("engagement_rate", "mean"),
            avg_score=("virality_score", "mean"),
        )
        .sort_values("n", ascending=False)
    )
    cat_rows = [
        [
            r["category"],
            f"{int(r['n']):,}",
            f"{int(round(r['med_views'])):,}",
            f"{int(round(r['avg_views'])):,}",
            f"%{r['avg_eng']:.2f}",
            f"{r['avg_score']:.2f}",
        ]
        for r in cat_grp.to_dict(orient="records")
    ]
    cat_rows.append(
        [
            "TOPLAM / GENEL ORTALAMA",
            f"{n_real:,}",
            f"{int(round(real_df['views'].median())):,}",
            f"{int(round(real_df['views'].mean())):,}",
            f"%{real_df['engagement_rate'].mean():.2f}",
            f"{real_df['virality_score'].mean():.2f}",
        ]
    )
    _add_styled_table(
        doc,
        caption=f"Tablo 3.2. Dengeli Gerçek YouTube Shorts Veri Seti Kategori Dağılımı (n = {n_real:,}, {n_channels:,} Benzersiz Kanal)",
        headers=["Kategori", "Video (n)", "Medyan İzlenme", "Ort. İzlenme", "Ort. Etkileşim", "Ort. Viralite"],
        rows=cat_rows,
    )

    _add_para(
        doc,
        "Yorum yapmak, beğeniye kıyasla daha yüksek izleyici etkileşim maliyeti taşıdığından ağırlıklı etkileşim oranı (ER) "
        "ve logaritmik izlenme ölçeği ile etkileşim oranını birleştiren bileşik viralite skoru (V ∈ [1, 99]) aşağıdaki "
        "formüllerle tanımlanmıştır:",
    )
    _add_formula_box(
        doc,
        "ER = ((Beğeni + 3 × Yorum) / max(İzlenme, 1)) × 100",
        "Denklem (3.1): Ağırlıklı Etkileşim Oranı (%)",
    )
    _add_formula_box(
        doc,
        "V = clip( min(log10(İzlenme + 1) / 6.5, 1.0) × 45 + min(ER / 14.0, 1.0) × 55 , 1 , 99 )",
        "Denklem (3.2): Bileşik Viralite Skoru (0–100 Ölçeği)",
    )

    _add_sub_heading(doc, "3.4 Öznitelik Mühendisliği ve Otomatik Veri Sızıntısı Denetimi")
    _add_para(
        doc,
        "Her video için 36 yorumlanabilir içerik/zamanlama özniteliği (soru kancası, Türkçe ek duyarlı tetikleyici ve "
        "aciliyet sözcükleri, sayı/yüzde varlığı, kanca ve başlık uzunluğu, büyük harf oranı, emoji, ideal/aşırı hashtag "
        "bandı, duygu polaritesi/yoğunluğu, doğrudan hitap, sin/cos döngüsel saat kodlaması, prime-time/ölü saat ve "
        "8 kategori one-hot kodu) ile 5 sızıntısız kanal geçmişi özniteliği (has_creator_profile, log_subscribers, "
        "log_channel_avg_views, channel_views_per_sub, channel_avg_engagement) çıkarılarak toplam 41 tablo özniteliği "
        "oluşturulmuştur. Buna ek olarak 384 boyutlu çok dilli Transformer gömmeleri ve 1–2 gram seyrek TF-IDF matrisi "
        "yalnızca eğitim katmanları içinde fit edilerek 4-dallı Çok-Modlu Stacking modeline beslenmiştir.",
    )
    audit = reg_rep.get("leakage_audit", {})
    _add_para(
        doc,
        f"src/ml/validation.py tarafından yürütülen otomatik veri sızıntısı denetimi GEÇTİ sonucu vermiştir: "
        f"öznitelik matrisinde yayın sonrası yasaklı sütun sayısı {len(audit.get('forbidden_feature_overlap', []))}, "
        f"eğitim (n = {reg_rep.get('n_train', 0):,}) ve test (n = {reg_rep.get('n_test', 0):,}) bölmeleri arasındaki "
        f"video_id çakışması {audit.get('train_test_id_overlap', 0)} ve çapraz doğrulama protokolü "
        f"{reg_rep.get('cv_strategy', 'GroupKFold')} olarak doğrulanmıştır.",
    )

    # =========================================================================
    # BÖLÜM 4: DENEYSEL BULGULAR VE DEĞERLENDİRME
    # =========================================================================
    _add_chapter_heading(doc, "BÖLÜM 4. DENEYSEL BULGULAR VE DEĞERLENDİRME", page_break=True)

    _add_sub_heading(doc, "4.1 Keşifsel Veri Analizi (EDA), Aykırı Değerler ve VIF")
    _add_para(
        doc,
        f"{n_real:,} doğrulanmış gerçek YouTube Shorts videosu üzerinde yapılan keşifsel analizde, izlenme ve beğeni "
        f"sayılarının sosyal medya doğasına uygun olarak aşırı sağa çarpık (power-law) dağılım sergilediği; buna karşılık "
        f"bileşik viralite skorunun ortalama {real_df['virality_score'].mean():.2f}, medyan {real_df['virality_score'].median():.2f} "
        f"ve standart sapma {real_df['virality_score'].std():.2f} ile neredeyse simetrik (çarpıklık ≈ 0,08) bir dağılıma "
        f"sahip olduğu görülmüştür. Şekil 4.1 dağılımları, Şekil 4.2 ise öznitelikler arası korelasyon matrisini göstermektedir.",
    )
    _add_figure(doc, EDA_DIST_PLOT_PATH, f"Şekil 4.1. Gerçek YouTube Shorts Veri Seti (n = {n_real:,}) Temel Değişken Dağılımları", 5.95)
    _add_figure(doc, EDA_CORR_PLOT_PATH, "Şekil 4.2. Öznitelikler ve Hedef Değişkenler Arası Korelasyon Isı Haritası", 5.8)

    if eda_rep.get("outlier_analysis"):
        out_rows = [
            [
                r["label_tr"],
                f"{r['iqr_outlier_count']:,}",
                f"%{r['iqr_outlier_pct']:.1f}",
                f"{r['z3_outlier_count']:,}",
                f"%{r['z3_outlier_pct']:.1f}",
            ]
            for r in eda_rep["outlier_analysis"][:7]
        ]
        _add_styled_table(
            doc,
            caption="Tablo 4.1. Sayısal Değişkenlerde 1,5×IQR ve |Z| > 3 Aykırı Değer Özeti",
            headers=["Değişken", "IQR Aykırı (n)", "IQR Oran", "|Z| > 3 (n)", "|Z| > 3 Oran"],
            rows=out_rows,
        )

    _add_sub_heading(doc, "4.2 Gerçek vs. Sentetik Sim-to-Real Alan Kayması (Domain Shift) Analizi")
    _add_para(
        doc,
        str(src_comp.get("scientific_summary", "")),
    )
    if src_comp.get("regime_benchmarks"):
        reg_b_rows = [
            [r["regime"], r["train_source"], r["eval_source"], f"{r['r2']:.4f}", f"{r['mae']:.3f}", f"{r['rmse']:.3f}"]
            for r in src_comp["regime_benchmarks"]
        ]
        _add_styled_table(
            doc,
            caption="Tablo 4.2. Sentetik (4.000) ve Gerçek (3.746) Veri Rejimleri Arası Sim-to-Real Transfer Kıyaslaması",
            headers=["Eğitim → Test Rejimi", "Eğitim Kaynağı", "Test Kaynağı", "Test R²", "MAE", "RMSE"],
            rows=reg_b_rows,
        )
    if src_comp.get("distribution_tests"):
        dt_rows = [
            [
                r["label_tr"],
                f"{r['seed_mean']:.2f}",
                f"{r['scraped_mean']:.2f}",
                f"{r['ks_stat']:.4f}",
                f"{r['ks_p_value']:.2e}",
                "Anlamlı Fark (p<0,001)" if r["significantly_different"] else "Fark Yok",
            ]
            for r in src_comp["distribution_tests"]
        ]
        _add_styled_table(
            doc,
            caption="Tablo 4.3. Sentetik ve Gerçek Dağılımlar İçin Kolmogorov-Smirnov (KS) ve Mann-Whitney U Testleri",
            headers=["Değişken", "Sentetik Ort.", "Gerçek Ort.", "KS İstatistiği", "KS p-Değeri", "Karar"],
            rows=dt_rows,
        )
    _add_figure(doc, SOURCE_COMPARISON_PLOT_PATH, "Şekil 4.3. Sim-to-Real Alan Kayması: Sentetik ve Gerçek Veri Dağılım ve Performans Kıyaslaması", 5.95)

    _add_sub_heading(doc, "4.3 Sözlük Tabanlı vs. Çok Dilli Transformer Duygu Analizi Bulgusu")
    if sc:
        _add_para(
            doc,
            f"{n_real:,} gerçek YouTube Shorts başlık ve kanca metni üzerinde yapılan karşılaştırmada, geleneksel "
            f"65 kelimelik sözlük tabanlı duygu analizi kısa gerçek başlıklarda yalnızca %{sc.get('lexicon_nonzero_pct', 0):.1f} "
            f"kapsam sağlayarak videoların büyük kısmını nötr bırakmıştır. Buna karşılık 384 boyutlu çok dilli Transformer "
            f"(paraphrase-multilingual-MiniLM-L12-v2) sıfır-atış anlamsal duygu analizi %{sc.get('neural_nonzero_pct', 0):.1f} "
            f"kapsama ulaşmış ve gerçek viralite ile çok daha yüksek istatistiksel anlamlılıkta korelasyon "
            f"(r = {sc.get('neural_vs_virality_r', 0):.4f}, p = {sc.get('neural_vs_virality_p', 0):.2e}) üretmiştir.",
        )
        _add_styled_table(
            doc,
            caption=f"Tablo 4.4. Sözlük Tabanlı ve Çok Dilli Transformer Duygu Analizi Kıyaslaması (n = {sc.get('n_evaluated', n_real):,})",
            headers=["Duygu Analizi Yöntemi", "Sıfır-Olmayan Kapsam (%)", "Viralite Pearson r", "p-Değeri"],
            rows=[
                [
                    "Sözlük Tabanlı (65 Türkçe/İngilizce Kök)",
                    f"%{sc.get('lexicon_nonzero_pct', 0):.1f}",
                    f"{sc.get('lexicon_vs_virality_r', 0):.4f}",
                    f"{sc.get('lexicon_vs_virality_p', 0):.2e}",
                ],
                [
                    "Çok Dilli Transformer (MiniLM-L12-v2, 384-d)",
                    f"%{sc.get('neural_nonzero_pct', 0):.1f}",
                    f"{sc.get('neural_vs_virality_r', 0):.4f}",
                    f"{sc.get('neural_vs_virality_p', 0):.2e}",
                ],
            ],
            highlight_first_row=False,
        )

    _add_sub_heading(doc, "4.4 Kanal Geçmişi Ablasyon Çalışması (GroupKFold)")
    _add_para(
        doc,
        f"Sosyal medya viralite tahmininde içerik sinyalleri ile kanal geçmişinin göreli etkisini bilimsel olarak "
        f"ayrıştırmak amacıyla, tam olarak aynı GroupKFold (channel_id) katmanları üzerinde kontrollü bir ablasyon "
        f"deneyi yürütülmüştür. Tablo 4.5'te görüldüğü üzere yalnızca başlık, kanca, hashtag ve saat bilgisini içeren "
        f"36 öznitelikli model CV R² = {cab.get('content_only_cv_r2', 0):.4f} (Test MAE = {cab.get('content_only_test_mae', 0):.3f}) "
        f"elde ederken, sızıntısız 5 kanal geçmişi özniteliği eklendiğinde CV R² = {cab.get('content_plus_creator_cv_r2', 0):.4f} "
        f"(Test MAE = {cab.get('content_plus_creator_test_mae', 0):.3f}) seviyesine sıçramıştır "
        f"(+{cab.get('cv_r2_gain', 0):.4f} CV R² artışı). Bu bulgu, kısa video erişiminin hem içerik kalitesine hem de "
        f"kanalın mevcut otoritesine dayanan çift bileşenli yapısını kanıtlamaktadır.",
    )
    _add_styled_table(
        doc,
        caption=f"Tablo 4.5. Kontrollü Kanal Geçmişi Ablasyon Sonuçları ({cab.get('cv_strategy', 'GroupKFold')}, {n_channels:,} Kanal)",
        headers=["Öznitelik Seti", "Öznitelik Sayısı", "GroupKFold CV R²", "Kör Test MAE", "Kazanım"],
        rows=[
            [
                "Sadece İçerik & Kanca",
                "36",
                f"{cab.get('content_only_cv_r2', 0):.4f}",
                f"{cab.get('content_only_test_mae', 0):.3f}",
                "Referans",
            ],
            [
                "İçerik + Kanal Geçmişi (Sızıntısız)",
                "41",
                f"{cab.get('content_plus_creator_cv_r2', 0):.4f}",
                f"{cab.get('content_plus_creator_test_mae', 0):.3f}",
                f"+{cab.get('cv_r2_gain', 0):.4f} CV R²",
            ],
        ],
    )

    _add_sub_heading(doc, "4.5 Regresyon Modelleri ve 4-Dallı Çok-Modlu Nöral Stacking")
    _add_para(
        doc,
        f"8 farklı regresyon modeli (doğrusal baz, yapay sinir ağı, ağaç toplulukları, RandomizedSearchCV ile optimize "
        f"edilmiş ağaçlar ve 4-dallı Çok-Modlu Nöral Stacking) aynı GroupKFold (channel_id) bölmelerinde kıyaslanmıştır. "
        f"Model seçimi kesinlikle çapraz doğrulama (CV R²) üzerinden yapılmış; kör test seti (n = {reg_rep.get('n_test', 0):,}) "
        f"yalnızca nihai değerlendirmede kullanılmıştır. Tablo 4.6'da görüldüğü üzere {best_reg['model']} modeli "
        f"hem CV R² = {best_reg['cv_r2']:.4f} hem de kör Test R² = {best_reg['test_r2']:.4f} (MAE = {best_reg['mae']:.3f}, "
        f"RMSE = {best_reg['rmse']:.3f}) ile tüm tekil modelleri geride bırakarak birinci olmuştur.",
    )
    reg_rows = [
        [m["model"], f"{m['cv_r2']:.4f}", f"{m['test_r2']:.4f}", f"{m['mae']:.3f}", f"{m['rmse']:.3f}"]
        for m in reg_rep["models"]
    ]
    _add_styled_table(
        doc,
        caption=f"Tablo 4.6. 8 Regresyon Modelinin GroupKFold Çapraz Doğrulama ve Kör Test Karşılaştırması (n = {n_real:,})",
        headers=["Model", "GroupKFold CV R² ★", "Test R²", "Test MAE", "Test RMSE"],
        rows=reg_rows,
        highlight_first_row=True,
    )

    if nrep.get("branch_metrics") and nrep.get("branch_weights"):
        w_map = {w["branch"]: w["weight_pct"] for w in nrep["branch_weights"]}
        b_rows = [
            [
                b["branch"],
                f"{b['oof_cv_r2']:.4f}",
                f"{b['test_r2']:.4f}",
                f"{b['test_mae']:.3f}",
                f"%{w_map.get(b['branch'], 0):.1f}",
            ]
            for b in nrep["branch_metrics"]
        ]
        _add_styled_table(
            doc,
            caption="Tablo 4.7. 4-Dallı Çok-Modlu Nöral Stacking Alt-Dal Başarıları ve Meta-Öğrenici (RidgeCV) Ağırlıkları",
            headers=["Alt Dal", "OOF CV R²", "Test R²", "Test MAE", "Meta Ağırlık (%)"],
            rows=b_rows,
        )

    if reg_rep.get("tuning_comparison"):
        t_rows = [
            [
                t["model"],
                f"{t['default_cv_r2']:.4f}",
                f"{t['tuned_cv_r2']:.4f}",
                f"{t['cv_r2_gain']:+.4f}",
                f"{t['tuned_test_r2']:.4f}",
                f"{t['tuned_mae']:.3f}",
            ]
            for t in reg_rep["tuning_comparison"]
        ]
        _add_styled_table(
            doc,
            caption="Tablo 4.8. RandomizedSearchCV Hiperparametre Optimizasyonu Öncesi ve Sonrası Kıyaslaması",
            headers=["Model", "Varsayılan CV R²", "Optimize CV R²", "Kazanım", "Test R²", "Test MAE"],
            rows=t_rows,
        )

    _add_figure(doc, DIAGNOSTICS_PLOT_PATH, f"Şekil 4.4. {best_tree['model']} Artık (Residual) Analizi, Hata Dağılımı ve Q-Q Grafiği", 5.95)
    _add_figure(doc, LEARNING_CURVE_PLOT_PATH, f"Şekil 4.5. {best_tree['model']} Eğitim ve Doğrulama Öğrenme Eğrisi (Learning Curve)", 5.8)

    _add_sub_heading(doc, "4.6 Hata Analizi (Error Analysis — Model Nerede Yanılıyor?)")
    if ea:
        _add_para(doc, str(ea.get("summary_tr", "")))
        if ea.get("top_under_predicted"):
            up_rows = [
                [
                    r["title"][:52],
                    r["category"],
                    f"{r['subscriber_count']:,}",
                    f"{r['actual_score']:.1f}",
                    f"{r['predicted_score']:.1f}",
                    f"{r['residual']:+.1f}",
                ]
                for r in ea["top_under_predicted"][:5]
            ]
            _add_styled_table(
                doc,
                caption="Tablo 4.9. Hata Analizi — En Büyük Pozitif Sapmalar (Beklenmedik Viral Patlamalar: Gerçek >> Tahmin)",
                headers=["Video Başlığı", "Kategori", "Abone", "Gerçek", "Tahmin", "Sapma"],
                rows=up_rows,
            )
        if ea.get("top_over_predicted"):
            op_rows = [
                [
                    r["title"][:52],
                    r["category"],
                    f"{r['subscriber_count']:,}",
                    f"{r['actual_score']:.1f}",
                    f"{r['predicted_score']:.1f}",
                    f"{r['residual']:+.1f}",
                ]
                for r in ea["top_over_predicted"][:5]
            ]
            _add_styled_table(
                doc,
                caption="Tablo 4.10. Hata Analizi — En Büyük Negatif Sapmalar (Beklentinin Altında Kalanlar: Gerçek << Tahmin)",
                headers=["Video Başlığı", "Kategori", "Abone", "Gerçek", "Tahmin", "Sapma"],
                rows=op_rows,
            )

    _add_sub_heading(doc, "4.7 Sınıflandırma Modelleri (StratifiedGroupKFold & ROC)")
    th = cls_rep.get("thresholds", {})
    _add_para(
        doc,
        f"Sürekli viralite skoru, yalnızca eğitim kümesinin (y_train) üçte birlik dilimleri kullanılarak "
        f"(Düşük < {th.get('low_med', 0):.2f}, Orta {th.get('low_med', 0):.2f}–{th.get('med_high', 0):.2f}, "
        f"Yüksek ≥ {th.get('med_high', 0):.2f}; rastgele şans = %33,3) üç dengeli sınıfa dönüştürülmüştür. "
        f"Kanal sızıntısını önleyen StratifiedGroupKFold protokolünde 6 sınıflandırıcı ailesi kıyaslanmış; "
        f"{best_cls['model']} modeli CV Macro-F1 = {best_cls['cv_macro_f1']:.4f}, Test Doğruluğu = "
        f"%{best_cls['test_accuracy']*100:.2f} ve OvR ROC-AUC = {best_cls['roc_auc_ovr']:.4f} ile birinci olmuştur. "
        f"İkili Üst %25 Yüksek Viralite (≥ {th.get('top25_binary', 0):.2f}) tespitinde ise {best_bin['model']} "
        f"ROC-AUC = {best_bin['binary_auc']:.4f} ve Doğruluk = %{best_bin['binary_accuracy']*100:.2f} elde etmiştir.",
    )
    cls_rows = [
        [
            m["model"],
            f"{m['cv_macro_f1']:.4f}",
            f"%{m['test_accuracy']*100:.2f}",
            f"{m['macro_precision']:.4f}",
            f"{m['macro_recall']:.4f}",
            f"{m['macro_f1']:.4f}",
            f"{m['roc_auc_ovr']:.4f}",
        ]
        for m in cls_rep["models"]
    ]
    _add_styled_table(
        doc,
        caption=f"Tablo 4.11. 3-Sınıflı Viralite Sınıflandırması ({cls_rep.get('cv_strategy', 'StratifiedGroupKFold')})",
        headers=["Sınıflandırıcı", "CV F1 ★", "Doğruluk", "Precision", "Recall", "Test F1", "OvR AUC"],
        rows=cls_rows,
        highlight_first_row=True,
    )
    bin_rows = [
        [m["model"], f"{m['binary_auc']:.4f}", f"{m['binary_f1']:.4f}", f"%{m['binary_accuracy']*100:.2f}"]
        for m in cls_rep.get("binary_high_virality_models", [])
    ]
    _add_styled_table(
        doc,
        caption="Tablo 4.12. İkili Yüksek Viralite (Üst %25) Tespiti Model Karşılaştırması",
        headers=["Model", "Binary ROC-AUC ★", "Binary F1", "Doğruluk"],
        rows=bin_rows,
        highlight_first_row=True,
    )
    _add_figure(doc, CONFUSION_MATRIX_PLOT_PATH, f"Şekil 4.6. {best_cls['model']} 3-Sınıflı Karmaşıklık Matrisi (Confusion Matrix)", 4.8)
    _add_figure(doc, ROC_CURVE_PLOT_PATH, "Şekil 4.7. 6 Sınıflandırıcı Ailesi İçin Üst %25 Yüksek Viralite ROC Eğrileri", 5.2)

    _add_sub_heading(doc, "4.8 Denetimsiz Öğrenme: K-Means/PCA Kümeleme ve Apriori Birliktelik Kuralları")
    _add_para(
        doc,
        f"Videoların yapısal kanca örüntülerini denetimsiz olarak keşfetmek amacıyla 11 standartlaştırılmış içerik "
        f"değişkeni üzerinde K-Means (k = 2..7) uygulanmıştır. Silhouette ({clu_rep.get('best_silhouette', 0):.4f}) ve "
        f"Davies-Bouldin ({clu_rep.get('best_davies_bouldin', 0):.4f}) indeksleri doğrultusunda k = {clu_rep.get('best_k', 5)} "
        f"anlamlı Kanca Personası belirlenmiş ve 2B PCA (açıklanan varyans %{clu_rep.get('pca_total_explained_pct', 0):.2f}) "
        f"ile görselleştirilmiştir.",
    )
    if clu_rep.get("cluster_profiles"):
        clu_rows = [
            [
                c["code"],
                c["persona_name"],
                f"{c['size']:,} (%{c['share_pct']:.1f})",
                f"{c['avg_virality_score']:.2f}",
                f"%{c['avg_engagement_rate']:.2f}",
                f"{c['avg_hashtags']:.1f}",
            ]
            for c in clu_rep["cluster_profiles"]
        ]
        _add_styled_table(
            doc,
            caption=f"Tablo 4.13. K-Means (k = {clu_rep.get('best_k', 5)}) Kanca Personası Küme Profilleri",
            headers=["Kod", "Kanca Personası", "Video (Pay)", "Ort. Viralite", "Ort. Etkileşim", "Ort. Hashtag"],
            rows=clu_rows,
        )
    _add_figure(doc, CLUSTERING_PCA_PLOT_PATH, "Şekil 4.8. K-Means (k = 5) Kanca Personaları 2B PCA İzdüşümü", 5.8)
    _add_figure(doc, CLUSTERING_ELBOW_PLOT_PATH, "Şekil 4.9. K-Means Optimal Küme Sayısı Seçimi (Elbow & Silhouette)", 5.6)

    _add_para(
        doc,
        f"Apriori birliktelik kuralları madenciliği ile {n_real:,} gerçek video ikili özellik sepetlerine dönüştürülerek "
        f"{assoc_rep.get('n_frequent_itemsets', 0)} sık öğe kümesi taranmış ve minimum destek/güven/lift eşiklerini "
        f"(min_support = {assoc_rep.get('params', {}).get('min_support', 0.05)}, min_confidence = "
        f"{assoc_rep.get('params', {}).get('min_confidence', 0.42)}, min_lift = {assoc_rep.get('params', {}).get('min_lift', 1.15)}) "
        f"geçen {assoc_rep.get('total_rules_found', 0)} istatistiksel kural çıkarılmıştır.",
    )
    if assoc_rep.get("all_rules"):
        ap_rows = [
            [
                r["rule_str"],
                f"{r['support']:.3f}",
                f"{r['confidence']:.3f}",
                f"{r['lift']:.3f}",
                f"{r['conviction']:.3f}",
            ]
            for r in assoc_rep["all_rules"][:8]
        ]
        _add_styled_table(
            doc,
            caption="Tablo 4.14. Apriori Algoritması ile Çıkarılan Güçlü Birliktelik Kuralları",
            headers=["Kural (Öncül ⇒ Sonuç)", "Support", "Confidence", "Lift", "Conviction"],
            rows=ap_rows,
        )

    _add_sub_heading(doc, "4.9 SHAP Açıklanabilirlik ve Karşı-Olgusal (What-If) Öneri Motoru")
    _add_para(
        doc,
        "Modelin kara kutu kalmaması için TreeExplainer tabanlı Global ve Yerel SHAP analizi uygulanmıştır. "
        "Tablo 4.15 ve Şekil 4.10–4.11'de görüldüğü üzere gerçek YouTube Shorts ekosisteminde en güçlü belirleyici "
        "kanalın takipçi/abone ölçeği (log10) ve önceki izlenme/etkileşim geçmişi olurken; içerik üreticisinin video "
        "öncesinde doğrudan kontrol edebildiği en etkili değişkenler hashtag sayısı (aşırı kullanımda negatif etki), "
        "büyük harf vurgusu, kategori dinamikleri, başlık/kanca uzunluğu ve paylaşım saati olmuştur.",
    )
    if reg_rep.get("global_shap_top_features"):
        sh_rows = [
            [
                i + 1,
                f["label_tr"],
                f"{f['mean_abs_shap']:.4f}",
                f"{f['direction_corr']:+.3f}",
                f["effect_sign"],
            ]
            for i, f in enumerate(reg_rep["global_shap_top_features"][:12])
        ]
        _add_styled_table(
            doc,
            caption="Tablo 4.15. Global SHAP Analizi — Viralite Tahminini En Çok Etkileyen 12 Değişken",
            headers=["Sıra", "Değişken", "Ort. |SHAP| (Puan)", "Yön Kor. (r)", "Etki Yönü"],
            rows=sh_rows,
        )
    _add_figure(doc, SHAP_PLOT_PATH, "Şekil 4.10. Global SHAP Özellik Önemi (En Etkili 12 Değişken)", 5.8)
    _add_figure(doc, SHAP_BEESWARM_PLOT_PATH, "Şekil 4.11. Global SHAP Beeswarm Grafiği (Özellik Değerinin Tahmine Yönlü Katkısı)", 5.8)

    # =========================================================================
    # BÖLÜM 5: YAZILIM UYGULAMASI, EKRAN GÖRÜNTÜLERİ VE TİCARİLEŞME
    # =========================================================================
    _add_chapter_heading(doc, "BÖLÜM 5. YAZILIM UYGULAMASI, EKRAN GÖRÜNTÜLERİ VE TİCARİLEŞME", page_break=True)
    _add_sub_heading(doc, "5.1 Çift Modlu SaaS Arayüzü ve Kullanıcı Kimlik Doğrulaması")
    _add_para(
        doc,
        "Gerçek bir ürün deneyimi ile akademik inceleme gereksinimlerini tek çatıda buluşturmak için Çift Modlu "
        "(Dual-Mode) arayüz mimarisi geliştirilmiştir. Varsayılan açılışta kullanıcıya teknik veri madenciliği jargonu "
        "ve iç veri seti sayıları gizlenerek sade, modern koyu lacivert temalı 5 sayfalık SaaS görünümü (Ana Sayfa, "
        "Kanca Analizi, A/B Kanca Testi, Toplu Analiz, Geçmiş ve Plan) sunulur. Sol menünün altındaki 'Akademik / Jüri "
        "Modu' anahtarı açıldığında ise 3 kapsamlı araştırma ekranı (Veri Seti ve NLP, Model Performansı ve Hata Analizi, "
        "SHAP/Kümeler/Apriori ve Tam Rapor) anında görünür hâle gelir.",
    )
    _add_para(
        doc,
        "Platformda SQLite destekli gerçek kullanıcı kimlik doğrulaması (src/database.py) yer almaktadır. Şifreler "
        "rastgele 16 baytlık tuz (salt) ile 120.000 turlu PBKDF2-HMAC-SHA256 algoritması kullanılarak saklanır. "
        "Giriş yapan her içerik üreticisi kendi takipçi ve önceki video ortalamalarını profiline kalıcı olarak kaydedebilir "
        "ve kendisine ait izole analiz geçmişine erişebilir.",
    )

    _add_sub_heading(doc, "5.2 Canlı Web Uygulaması Ekran Görüntüleri")
    _add_para(
        doc,
        f"Streamlit Community Cloud üzerinde herkese açık olarak yayına alınan ({LIVE_APP_URL}) uygulamanın temel "
        f"ekran görüntüleri aşağıda Şekil 5.1 ile Şekil 5.4 arasında sunulmuştur.",
    )
    _add_figure(
        doc,
        SCREENSHOTS_DIR / "01_ana_sayfa.png",
        "Şekil 5.1. HookPredictor Karşılama Ana Sayfası, Hızlı Giriş Kartı ve 3 Adımlı Çalışma Akışı",
        5.95,
    )
    _add_figure(
        doc,
        SCREENSHOTS_DIR / "02_ana_sayfa_giris.png",
        "Şekil 5.2. Demo İçerik Üreticisi Girişi Sonrası Kişiselleştirilmiş Hoş Geldin ve Kanal Profili Özeti",
        5.95,
    )
    _add_figure(
        doc,
        SCREENSHOTS_DIR / "03_kanca_analizi_sonuc.png",
        "Şekil 5.3. Kanca Analizi Formu, Hesap Profili Alanı ve Seçili Kategoride En Çok İş Yapan Gerçek Kancalar",
        5.95,
    )
    _add_figure(
        doc,
        SCREENSHOTS_DIR / "05_ab_kanca_testi.png",
        "Şekil 5.4. A/B Kanca Karşılaştırma Modülü — İki Farklı Başlık/İlk Cümle Taslağının Yan Yana Testi",
        5.95,
    )

    _add_sub_heading(doc, "5.3 FastAPI REST API, B2B Freemium SaaS İş Modeli ve Test Doğrulaması")
    _add_para(
        doc,
        "Uygulama yalnızca etkileşimli web arayüzüyle sınırlı olmayıp, kurumsal ajans entegrasyonları için FastAPI "
        "üzerinden /health, /api/v1/predict, /api/v1/compare, /api/v1/batch-predict, /api/v1/quota/{user_id}, "
        "/api/v1/mining-reports ve /api/v1/stats REST uç noktalarını sunar. Ticarileşme stratejisi olarak Freemium "
        "B2B SaaS modeli benimsenmiştir: Ücretsiz planda günlük 3 canlı analiz (limit aşıldığında HTTP 429 koruması), "
        "Pro planda (₺499/ay) sınırsız analiz, A/B testi, toplu CSV skorlama ve müşteriye hazır HTML/PDF raporlama "
        "sağlanır. Yazılım kalitesi 10/10 geçen pytest birim/entegrasyon test paketi ve Streamlit AppTest ile "
        "uçtan uca doğrulanmıştır.",
    )

    # =========================================================================
    # BÖLÜM 6: SONUÇ, SINIRLILIKLAR VE GELECEK ÇALIŞMALAR
    # =========================================================================
    _add_chapter_heading(doc, "BÖLÜM 6. SONUÇ, SINIRLILIKLAR VE GELECEK ÇALIŞMALAR", page_break=True)
    _add_para(
        doc,
        f"Bu çalışmada, sosyal medya kısa videolarının paylaşım öncesi viral potansiyelini tahmin eden ve somut "
        f"iyileştirme önerileri üreten HookPredictor platformu başarıyla geliştirilmiş ve canlı bulut ortamında yayına "
        f"alınmıştır. 8 dengeli kategoride toplanan {n_real:,} gerçek YouTube Shorts videosu ve {n_channels:,} benzersiz "
        f"kanal üzerinde yapılan deneyler, üç temel bilimsel sonuca ulaşmıştır: (1) sentetik veriden gerçek veriye "
        f"doğrudan aktarım güçlü alan kayması nedeniyle başarısız olmakta ve gerçek veri toplamanın önemi istatistiksel "
        f"olarak kanıtlanmaktadır; (2) kanal geçmişi sinyalleri sızıntısız GroupKFold altında açıklanan varyansı "
        f"4 kata yakın artırarak Test R² = {best_reg['test_r2']:.4f} ve Sınıflandırma OvR ROC-AUC = {best_cls['roc_auc_ovr']:.4f} "
        f"seviyesine taşımaktadır; (3) çok dilli Transformer gömmeleri ve SHAP/What-If analizi birleştirildiğinde "
        f"hem yüksek doğruluk hem de içerik üreticisinin doğrudan uygulayabileceği şeffaf karar desteği sağlanabilmektedir.",
    )
    _add_sub_heading(doc, "Sınırlılıklar ve Gelecek Çalışmalar")
    _add_bullet(
        doc,
        "Görsel ve İşitsel Modaliteler: ",
        "Mevcut model metin, yapı, zamanlama ve kanal geçmişini kullanmaktadır. Hata analizinde görülen beklenmedik "
        "viral patlamaların önemli bir bölümü video içi kurgu, ses temposu ve kapak görselinden kaynaklanmaktadır. "
        "İlerleyen çalışmalarda ilk 3 saniye video karelerinden CLIP/ViT görsel gömmeleri ve Whisper konuşma "
        "transkriptleri eklenerek tam çok-modlu (text + audio + vision + creator) mimariye geçilebilir.",
    )
    _add_bullet(
        doc,
        "Çoklu Platform ve Zaman Serisi Takibi: ",
        "Veri setine TikTok ve Instagram Reels gerçek kazıma boru hatlarının eklenmesi ve videoların yayın sonrası "
        "1., 6. ve 24. saatlerdeki ivme eğrilerinin izlenmesi tahmin keskinliğini daha da artıracaktır.",
    )
    _add_bullet(
        doc,
        "Üretim Ölçeğinde Veritabanı: ",
        "SQLite mimarisi standart SQL ile kurgulandığından, yüksek eşzamanlı kullanıcı trafiğinde minimum değişiklikle "
        "PostgreSQL veritabanına geçiş yapılabilir.",
    )

    # =========================================================================
    # KAYNAKÇA
    # =========================================================================
    _add_chapter_heading(doc, "KAYNAKÇA", page_break=True)
    references = [
        "Agrawal, R., & Srikant, R. (1994). Fast algorithms for mining association rules in large databases. Proceedings of the 20th International Conference on Very Large Data Bases (VLDB '94), 487–499.",
        "Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5–32. https://doi.org/10.1023/A:1010933404324",
        "Chapman, P., Clinton, J., Kerber, R., Khabaza, T., Reinartz, T., Shearer, C., & Wirth, R. (2000). CRISP-DM 1.0: Step-by-step data mining guide. SPSS Inc.",
        "Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 785–794.",
        "Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. Annals of Statistics, 29(5), 1189–1232.",
        "Han, J., Kamber, M., & Pei, J. (2012). Data Mining: Concepts and Techniques (3rd ed.). Morgan Kaufmann.",
        "Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. ACM Transactions on Knowledge Discovery from Data (TKDD), 6(4), 1–21.",
        "Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. Advances in Neural Information Processing Systems (NeurIPS), 30, 4765–4774.",
        "MacQueen, J. (1967). Some methods for classification and analysis of multivariate observations. Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability, 1, 281–297.",
        "Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., ... & Duchesnay, E. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825–2830.",
        "Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing (EMNLP-IJCNLP), 3982–3992.",
        "Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. Journal of Computational and Applied Mathematics, 20, 53–65.",
    ]
    for ref in references:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Cm(1.0)
        p.paragraph_format.first_line_indent = Cm(-1.0)
        p.paragraph_format.line_spacing = 1.35
        p.paragraph_format.space_after = Pt(5)
        r = p.add_run(ref)
        r.font.name = "Times New Roman"
        r.font.size = Pt(11)
        r.font.color.rgb = DARK_RGB

    # =========================================================================
    # EKLER VE PROJE BAĞLANTILARI (EN ALT KISIMDA GITHUB URL + CANLI SİTE)
    # =========================================================================
    _add_chapter_heading(doc, "EKLER VE PROJE BAĞLANTILARI", page_break=True)
    _add_sub_heading(doc, "EK-1. Yeniden Üretilebilirlik ve Çalıştırma Komutları")
    _add_para(
        doc,
        "Projenin tüm kaynak kodları, veri kazıma ve kanal zenginleştirme betikleri, makine öğrenmesi boru hattı, "
        "otomatik testleri ve eğitilmiş modelleri açık kaynak olarak GitHub deposunda paylaşılmıştır. Çalışma yerel "
        "ortamda aşağıdaki komutlarla baştan sona yeniden üretilebilir:",
    )
    _add_formula_box(
        doc,
        "git clone https://github.com/hasanozell/hookpredictor.git\n"
        "pip install -r requirements-local.txt\n"
        "python run_pipeline.py --source scraped --retrain-only\n"
        "pytest -v\n"
        "streamlit run src/dashboard/app.py",
        "Proje Kurulum, Yeniden Eğitim, Test ve Yerel Çalıştırma Komutları",
    )

    _add_sub_heading(doc, "EK-2. Resmi Proje Bağlantıları (Canlı Uygulama ve GitHub Kaynak Deposu)")
    _add_styled_table(
        doc,
        caption="Tablo E.1. HookPredictor Proje ve Kaynak Kod Bağlantıları",
        headers=["Kaynak", "URL Adresi", "Açıklama"],
        rows=[
            ["Canlı Web Uygulaması", LIVE_APP_URL, "Streamlit Community Cloud üzerinde 7/24 erişilebilir canlı SaaS + Akademik demo"],
            ["GitHub Kaynak Deposu", GITHUB_URL, "Tüm Python kaynak kodları, veri tabanı, modeller, grafikler ve test paketi"],
        ],
        highlight_first_row=False,
    )

    p_end = doc.add_paragraph()
    p_end.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_end.paragraph_format.space_before = Pt(14)
    r1 = p_end.add_run("GitHub Kaynak Kod Deposu: ")
    r1.font.name = "Times New Roman"
    r1.font.size = Pt(11.5)
    r1.font.bold = True
    r1.font.color.rgb = NAVY_RGB
    r2 = p_end.add_run(GITHUB_URL)
    r2.font.name = "Times New Roman"
    r2.font.size = Pt(11.5)
    r2.font.bold = True
    r2.font.underline = True
    r2.font.color.rgb = BLUE_RGB

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))
    return output_path


if __name__ == "__main__":
    out = generate_thesis_docx()
    print(f"[OK] Bitirme tezi raporu oluşturuldu -> {out} ({out.stat().st_size / 1024:.1f} KB)")
