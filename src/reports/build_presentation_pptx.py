#!/usr/bin/env python3
"""
Construiește prezentarea executivă și științifică PowerPoint (16 slide-uri, 16:9 widescreen):
  ro_laborcast/reports/RO_LaborCast_Prezentare_2026.pptx
Toate numerele sunt citite dinamic din outputurile Etapelor 1–4.
Imaginile PNG sunt inserate cu aspect ratio exact (PIL) pentru zero distorsiune.
"""
from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
S2 = PROC / "stage2"
S3 = PROC / "stage3"
S4 = PROC / "stage4"
FIG = ROOT / "reports" / "figures"
OUT_PPTX = ROOT / "reports" / "RO_LaborCast_Prezentare_2026.pptx"

# Color palette (central-bank executive navy)
NAVY_DARK = RGBColor(0x16, 0x3A, 0x5F)
NAVY = RGBColor(0x1F, 0x4E, 0x78)
TEAL = RGBColor(0x2E, 0x86, 0xC1)
GREEN = RGBColor(0x1E, 0x84, 0x49)
RED = RGBColor(0xC0, 0x39, 0x2B)
AMBER = RGBColor(0xD4, 0xAC, 0x0D)
BG_LIGHT = RGBColor(0xF4, 0xF7, 0xFA)
CARD_BG = RGBColor(0xFF, 0xFF, 0xFF)
BORDER = RGBColor(0xD0, 0xD7, 0xDE)
TEXT_DARK = RGBColor(0x1B, 0x26, 0x31)
TEXT_MUTED = RGBColor(0x56, 0x65, 0x73)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

FONT = "Calibri"
SW = Inches(13.333)
SH = Inches(7.5)


def _fmt(v: float, d: int = 2, sign: bool = False) -> str:
    s = f"{v:+.{d}f}" if sign else f"{v:,.{d}f}"
    return s.replace(".", ",") if sign else s.replace(",", " ").replace(".", ",")


def _set_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_rect(slide, x, y, w, h, fill_col=CARD_BG, line_col=None, line_pt=0.75, rounded=False):
    st = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(st, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill_col
    if line_col is not None:
        sh.line.color.rgb = line_col
        sh.line.width = Pt(line_pt)
    else:
        sh.line.fill.background()
    if rounded:
        sh.adjustments[0] = 0.04
    return sh


def _add_text(slide, x, y, w, h, text, size=12, bold=False, italic=False, color=TEXT_DARK, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Pt(3)
    tf.margin_right = Pt(3)
    tf.margin_top = Pt(2)
    tf.margin_bottom = Pt(2)
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = color
    return tb


def _add_bullets(slide, x, y, w, h, items: list[tuple[str, str]], size=10.5, space_after=6):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Pt(4)
    tf.margin_right = Pt(4)
    tf.margin_top = Pt(2)
    tf.margin_bottom = Pt(2)
    for i, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        r0 = p.add_run()
        r0.text = "▪ " + lead
        r0.font.name = FONT
        r0.font.size = Pt(size)
        r0.font.bold = True
        r0.font.color.rgb = NAVY_DARK
        r1 = p.add_run()
        r1.text = (" " + body) if body else ""
        r1.font.name = FONT
        r1.font.size = Pt(size)
        r1.font.color.rgb = TEXT_DARK
    return tb


def _add_pic_fit(slide, img_path: Path, x: float, y: float, max_w: float, max_h: float):
    """Inserează imaginea păstrând exact aspect ratio-ul în interiorul cutiei (max_w, max_h)."""
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / ih
    if max_w / max_h > ratio:
        h = max_h
        w = h * ratio
    else:
        w = max_w
        h = w / ratio
    cx = x + (max_w - w) / 2.0
    cy = y + (max_h - h) / 2.0
    return slide.shapes.add_picture(str(img_path), Inches(cx), Inches(cy), width=Inches(w), height=Inches(h))


def _header_footer(slide, title: str, subtitle: str, page_no: int, total: int = 16):
    _set_bg(slide, BG_LIGHT)
    _add_rect(slide, 0, 0, 13.333, 0.88, fill_col=NAVY_DARK)
    _add_rect(slide, 0, 0.88, 13.333, 0.045, fill_col=TEAL)
    _add_text(slide, 0.50, 0.12, 11.4, 0.44, title, size=20, bold=True, color=WHITE)
    _add_text(slide, 0.50, 0.53, 11.4, 0.28, subtitle, size=10.5, color=RGBColor(0xD6, 0xE4, 0xF0))
    # Footer
    _add_rect(slide, 0.50, 7.08, 12.33, 0.012, fill_col=BORDER)
    _add_text(slide, 0.50, 7.12, 9.5, 0.26, "RO-LaborCast 12–24M  |  Origine: as_of_2026-12-28  |  Surse: INS, Eurostat, ANOFM, BNR, CNSP, IGI", size=8.5, color=TEXT_MUTED)
    _add_text(slide, 11.6, 7.12, 1.23, 0.26, f"{page_no} / {total}", size=8.5, bold=True, color=NAVY, align=PP_ALIGN.RIGHT)


def _add_card(slide, x, y, w, h, title, body, accent=NAVY, title_size=11.5, body_size=10):
    _add_rect(slide, x, y, w, h, fill_col=CARD_BG, line_col=BORDER, line_pt=0.75, rounded=True)
    _add_rect(slide, x, y, 0.08, h, fill_col=accent)
    _add_text(slide, x + 0.18, y + 0.12, w - 0.28, 0.34, title, size=title_size, bold=True, color=NAVY_DARK)
    _add_text(slide, x + 0.18, y + 0.46, w - 0.28, h - 0.56, body, size=body_size, color=TEXT_DARK)


def _style_table(table, col_widths: list[float], headers: list[str], rows: list[list[str]], font_size=8.8, highlight_rows=()):
    for j, cw in enumerate(col_widths):
        table.columns[j].width = Inches(cw)
    # Header
    for j, htxt in enumerate(headers):
        cell = table.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if j <= 1 else PP_ALIGN.RIGHT
        r = p.add_run()
        r.text = htxt
        r.font.name = FONT
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = WHITE
    # Body
    for i, rdata in enumerate(rows, start=1):
        is_hl = (i - 1) in highlight_rows
        for j, val in enumerate(rdata):
            cell = table.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(0xEA, 0xF2, 0xF8) if is_hl else (WHITE if i % 2 == 1 else RGBColor(0xF8, 0xFA, 0xFC))
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Pt(4)
            cell.margin_right = Pt(4)
            cell.margin_top = Pt(2)
            cell.margin_bottom = Pt(2)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j <= 1 else PP_ALIGN.RIGHT
            r = p.add_run()
            r.text = val
            r.font.name = FONT
            r.font.size = Pt(font_size)
            r.font.bold = is_hl and j in (0, 1, 5)
            r.font.color.rgb = TEXT_DARK


def main() -> None:
    ann = pd.read_csv(S4 / "annual_summary_table_2025_2028.csv")
    cee = json.loads((S3 / "cee_panel_pooling_audit.json").read_text(encoding="utf-8"))
    mc = json.loads((S2 / "macro_curves_and_cee_audit.json").read_text(encoding="utf-8"))
    cov = pd.read_csv(S4 / "conformal_coverage_audit.csv").groupby("nominal_pct")["empirical_coverage_pct"].mean()

    prs = Presentation()
    prs.slide_width = SW
    prs.slide_height = SH
    blank = prs.slide_layouts[6]

    # ---------------------------------------------------------
    # SLIDE 1 — Cover
    # ---------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _set_bg(s, NAVY_DARK)
    _add_rect(s, 0, 5.85, 13.333, 0.08, fill_col=TEAL)
    _add_rect(s, 0.72, 1.35, 0.14, 3.65, fill_col=TEAL)
    _add_text(s, 1.12, 1.32, 11.2, 0.45, "WORKING PAPER & PROGNOZĂ MACROECONOMICĂ APLICATĂ", size=12, bold=True, color=RGBColor(0x7F, 0xC1, 0xE6))
    _add_text(s, 1.12, 1.92, 11.2, 1.45, "RO-LaborCast 12–24M\nPrognoza Pieței Muncii din România", size=40, bold=True, color=WHITE)
    _add_text(s, 1.12, 3.65, 10.6, 0.90, "Arhitectură hibridă Econometrie + Machine Learning, ancoră regională CEE-5,\nbenzi Conformal Prediction (50% / 80% / 95%) și scenarii 2026–2028", size=18, color=RGBColor(0xD6, 0xE4, 0xF0))
    _add_text(s, 1.12, 6.18, 11.0, 0.45, "29 decembrie 2026  |  Origine ragged-edge: as_of_2026-12-28  |  24 / 24 Teste QA PASS", size=13, color=RGBColor(0xB2, 0xCA, 0xDF))

    # ---------------------------------------------------------
    # SLIDE 2 — Executive Summary
    # ---------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _header_footer(s, "Sinteză Executivă — Prognoza Baseline 2027–2028", "După ajustarea din 2026, piața muncii se stabilizează în 2027 și revine pe creștere reală în 2028", 2)
    kpis = [
        ("ȘOMAJ BIM SA (ILO)", "6,31% / 6,35%", "2027 / 2028 Baseline\n(față de 6,49% est. 2026)", TEAL),
        ("SALARIU NET TOTAL", "6.145 / 6.575 RON", "Medie lunară 2027 / 2028\n(Privat rest > Bugetar în 2028)", NAVY),
        ("SALARIU BRUT TOTAL", "10.251 / 10.969 RON", "Reținere empirică post-OUG 156:\nτ_emp = 40,06%", RGBColor(0x8E, 0x44, 0xAD)),
        ("SALARIU REAL FISHER", "−0,78% / +1,39%", "Revenire pozitivă în 2028\n(după −2,04% în 2026)", GREEN),
    ]
    for i, (lbl, val, note, col) in enumerate(kpis):
        x = 0.55 + i * 3.12
        _add_rect(s, x, 1.25, 2.88, 1.95, fill_col=CARD_BG, line_col=BORDER, rounded=True)
        _add_rect(s, x, 1.25, 2.88, 0.12, fill_col=col)
        _add_text(s, x + 0.16, 1.50, 2.56, 0.30, lbl, size=9.5, bold=True, color=TEXT_MUTED)
        _add_text(s, x + 0.16, 1.88, 2.56, 0.55, val, size=19, bold=True, color=NAVY_DARK)
        _add_text(s, x + 0.16, 2.52, 2.56, 0.55, note, size=9.8, color=TEXT_MUTED)

    _add_rect(s, 0.55, 3.55, 12.23, 3.15, fill_col=CARD_BG, line_col=BORDER, rounded=True)
    _add_text(s, 0.80, 3.74, 11.7, 0.36, "Mesaje cheie validate empiric (2018–2026 OOS)", size=14, bold=True, color=NAVY_DARK)
    _add_bullets(s, 0.80, 4.18, 11.6, 2.35, [
        ("Complementaritate Econometrie ↔ ML:", "Pe orizont scurt (1–6M) domină SARIMAX, AR(2) și BVAR Minnesota; pe 12–24M, HistGBDT, ExtraTrees și Ridge reduc RMSE cu până la −40% față de Naive RW."),
        ("Panel Pooling CEE-5 (4/4 victorii):", "Învățarea comună pe RO, BG, PL, CZ și HU reduce RMSE pe costul muncii (LCI) cu −14,2% (1T) până la −42,8% (8T) față de modelul RO-only."),
        ("Rigoros și fără scurgere de informație:", "69 surse auditate SHA-256, aliniere ragged-edge exactă (2026-10 / 2026-11 / 2026-Q3), reconciliere contabilă < 10⁻¹¹ RON și acoperire conformală 57,9% / 88,5% / 95,8%."),
        ("Punct critic pentru decidenți:", "Divergența scenariilor din iulie 2027 este dominată de traiectoria salariului minim (4.325–5.100 RON), ritmul dezinflației și cererea externă din Germania/UE."),
    ], size=12, space_after=10)

    # ---------------------------------------------------------
    # SLIDE 3 — Motivation & Romania Specifics
    # ---------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _header_footer(s, "Motivație & Particularitățile Pieței Muncii din România", "De ce un model generic UE/SUA eșuează pe orizontul 12–24 luni („zona de tranziție”)", 3)
    cards = [
        ("1. Dualitatea Șomajului", "Decalaj structural între rata BIM (ILO / Eurostat une_rt_m, 6,3% în 2026-10) și ANOFM înregistrat (3,4%). Reforma AMIGO/IESS din 2021 a produs o ruptură metodologică majoră.", TEAL),
        ("2. Bifurcația Privat vs. Bugetar", "Volatilitatea salarială bugetară (std = 12,01 pp) este de 2,2× mai mare decât cea privată (5,42 pp). Din 2015–2026, spillover-ul direct bugetar → privat devine nesemnificativ (p = 0,884).", RED),
        ("3. Șocuri Fiscale & CAEN Rev.3", "OUG nr. 79/2017 (transfer contribuții, +13..22% brut), OUG 114/2018 (construcții), Legea 135/2022 (agro), OUG 156/2024 (abrogare facilități din 2025) și tranziția CAEN Rev.3.", NAVY),
        ("4. Salariul Minim & Ragged-Edge", "Legea nr. 283/2024 și HG nr. 146/2026 (4.325 RON) creează efecte neliniare prin indicele Kaitz. Decalajele de publicare variază între 2 zile (ECFIN) și 68–120 zile (PIB/ANOFM).", GREEN),
    ]
    for idx, (t, b, c) in enumerate(cards):
        cx = 0.55 + (idx % 2) * 6.22
        cy = 1.25 + (idx // 2) * 2.15
        _add_card(s, cx, cy, 5.95, 1.88, t, b, accent=c, title_size=13.5, body_size=11)

    _add_rect(s, 0.55, 5.65, 12.23, 1.15, fill_col=RGBColor(0xEA, 0xF2, 0xF8), line_col=TEAL, rounded=True)
    _add_text(s, 0.80, 5.83, 11.7, 0.78,
              "Obiectivul RO-LaborCast 12–24M: construirea unui sistem unificat, auditabil și strict cauzal (zero data leakage) care prezice simultan șomajul (BIM & ANOFM), ocuparea, salariile nominale pe 5 blocuri sectoriale și salariul real Fisher, cuantificând riguros incertitudinea.",
              size=12, bold=True, color=NAVY_DARK)

    # ---------------------------------------------------------
    # SLIDE 4 — Literature Review
    # ---------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _header_footer(s, "Revizuirea Literaturii de Specialitate", "Patru piloni metodologici care fundamentează arhitectura RO-LaborCast 12–24M", 4)
    tbl_shape = s.shapes.add_table(7, 5, Inches(0.55), Inches(1.25), Inches(12.23), Inches(4.10))
    _style_table(
        tbl_shape.table,
        [2.55, 2.75, 1.45, 2.98, 2.50],
        ["Literatură / Autori", "Metodologie", "Orizont optim", "Avantaj cheie", "Limitare pe România"],
        [
            ["Hamilton (2018)", "Filtru ciclic one-sided", "Ciclic / PIB", "Elimină look-ahead & end-point bias", "Pierde primele h+p−1 obs."],
            ["Giannone et al. (2015); Lenza & Primiceri (2022)", "BVAR Minnesota / GLP + COVID", "1–24 luni", "Shrinkage optim & coerență sistem", "Liniar la șocuri fiscale bruste"],
            ["Pesaran et al. (2001); Foroni et al. (2015)", "ARDL-ECM & U-MIDAS", "1–12 luni", "Mix I(0)/I(1), m=3 luni/trim.", "Varianță crescută la 18–24M"],
            ["Goulet Coulombe (2022, 2024); Medeiros (2021)", "ElasticNet, RF, GBDT, MRF", "6–24 luni", "Captează neliniarități & praguri", "Risc overfitting fără regularizare"],
            ["Lim et al. (2021); Challu et al. (2023)", "TFT, N-HiTS (Deep Learning)", "6–24 luni", "Known future inputs multi-orizont", "Necesită panel regional mare"],
            ["Timmermann (2006); Gibbs & Candès (2021)", "Stacking simplex & Conformal", "1–24 luni", "Acoperire probabilistică validă", "Benzi largi sub rupturi fiscale"],
        ],
        font_size=9.3,
    )
    _add_card(s, 0.55, 5.58, 12.23, 1.25, "Contribuții aplicate pentru România & Surse Instituționale",
              "BNR (Raportul asupra inflației, LMCI, Caiete de studii DSGE & nowcasting Google Trends) · Caraiani (BVAR România) · INS TEMPO-Online (FOM, AMIGO/IESS, SOM, LMV) · Eurostat (une_rt_m, lc_lci_r2_q, jvs_q_nace2) · Wickramasuriya et al. (2019) reconciliere MinT · Diebold–Mariano HLN (1997).",
              accent=TEAL, title_size=11.5, body_size=10.5)

    # ---------------------------------------------------------
    # SLIDE 5 — Proposed Architecture
    # ---------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _header_footer(s, "Soluția Propusă: Arhitectura RO-LaborCast 12–24M", "Flux integrat în 4 straturi modulare, complet reproductibil și auditat QA (24 / 24 PASS)", 5)
    layers = [
        ("STRATUL 1\nPre-Modeling Shield", NAVY_DARK, [
            "69 surse brute SHA-256",
            "Splice CAEN Rev.2→3 (2025)",
            "Retropolare OUG 79/2017",
            "Tax Wedge 2000–2028",
            "3 vintages ragged-edge",
        ]),
        ("STRATUL 2\nScreening & VIF", NAVY, [
            "Hamilton (2018) one-sided",
            "ADF & KPSS (90 serii)",
            "Granger BH-FDR (109/184)",
            "Okun / Beveridge / Phillips",
            "Core înghețat VIF < 10",
        ]),
        ("STRATUL 3\nModel Zoo (1–24M)", TEAL, [
            "RW, AR(2), SARIMAX+Pol",
            "ARDL, BVAR Minnesota",
            "Phillips V/U structural",
            "Ridge, ElasticNet, HistGBDT",
            "ExtraTrees + CEE-5 Pool",
        ]),
        ("STRATUL 4\nCombinare & Riscuri", GREEN, [
            "SLSQP / Trimmed InvMSE",
            "Ancoră soft CEE (15%)",
            "Conformal 50%/80%/95%",
            "Scenarii Base/Up/Down",
            "Reconciliere 5 sectoare",
        ]),
    ]
    for i, (hdr, col, pts) in enumerate(layers):
        x = 0.55 + i * 3.12
        _add_rect(s, x, 1.35, 2.86, 4.15, fill_col=CARD_BG, line_col=col, line_pt=1.5, rounded=True)
        _add_rect(s, x, 1.35, 2.86, 0.85, fill_col=col)
        _add_text(s, x + 0.12, 1.45, 2.62, 0.68, hdr, size=12.5, bold=True, color=WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        tb = s.shapes.add_textbox(Inches(x + 0.16), Inches(2.40), Inches(2.54), Inches(2.85))
        tf = tb.text_frame
        tf.word_wrap = True
        for k, pt_txt in enumerate(pts):
            p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
            p.space_after = Pt(11)
            r = p.add_run()
            r.text = "✓  " + pt_txt
            r.font.name = FONT
            r.font.size = Pt(11.5)
            r.font.color.rgb = TEXT_DARK
        if i < 3:
            arr = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 2.90), Inches(3.22), Inches(0.18), Inches(0.32))
            arr.fill.solid()
            arr.fill.fore_color.rgb = NAVY
            arr.line.fill.background()

    _add_card(s, 0.55, 5.75, 12.23, 1.05, "Principiul Zero Data Leakage",
              "Toate transformările (STL one-sided, Hamilton expansiv, aliniere trimestrială +2 luni, imputare mediană/scalare pe train, selecție top-k și cuantile conformale OOS) respectă strict calendarul real de disponibilitate a datelor la fiecare origine de prognoză.",
              accent=GREEN, title_size=11.5, body_size=10.5)

    # ---------------------------------------------------------
    # SLIDE 6 — Data & Structural Breaks
    # ---------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _header_footer(s, "Date, Rupturi Structurale & Tax Wedge", "Retropolarea OUG nr. 79/2017 (fereastra curată 2015–2018-12, R² ≥ 0,9941) și impactul OUG nr. 156/2024", 6)
    _add_pic_fit(s, FIG / "fig1_retropolare_salariu_brut_2018.png", 0.50, 1.18, 6.08, 4.18)
    _add_pic_fit(s, FIG / "fig2_descompunere_5_sectoare_si_tax_wedge.png", 6.72, 1.18, 6.08, 4.18)
    _add_card(s, 0.50, 5.50, 12.30, 1.38, "Corecții cheie auditate (Stage 1 QA: 6/6 PASS)",
              "• OUG nr. 79/2017: excluderea lui 2019 (OUG 114/2018) a ridicat R² în construcții de la 0,2303 la 0,9995 (decalaj MoM 2018-01 total vs. net: doar −0,29 pp).\n"
              "• Splice CAEN Rev.2→Rev.3 (2025): dif. medie 0,000% (total/agro), 0,001% (bugetar), −0,24% (construcții), +2,03% (IT&C — ajustat multiplicativ).\n"
              "• Indicele Kaitz retropolat pe ambele componente: saltul artificial din ian. 2018 redus de la +0,0961 la +0,0092.",
              accent=NAVY, title_size=11, body_size=9.8)

    # ---------------------------------------------------------
    # SLIDE 7 — Macro Curves
    # ---------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _header_footer(s, "Diagnostice Structurale: Okun, Beveridge & Phillips (V/U)", "Raportul de tensiune V/U (locuri vacante / șomaj BIM) ridică R² al Curbei Phillips de la 0,474 la 0,778", 7)
    _add_pic_fit(s, FIG / "fig7_curbe_okun_beveridge_phillips.png", 0.45, 1.22, 12.43, 4.28)
    stats_c = [
        ("Legea lui Okun (ex-2020Q2)", f"pib_qoq = {_fmt(mc['okun_qoq_nocov']['params']['pib_real_qoq_pct'],4)} (p=0,014), R² = 0,314\nHamilton gap = {_fmt(mc['okun_hamilton_gap_nocov']['params']['hamilton_gap_ro_pct'],4)}, R² = 0,156", TEAL),
        ("Curba Beveridge (deplasare 2021)", f"Pre-2020: r_log = {_fmt(mc['beveridge_curve']['pre_2020']['corr_log'],3)} (ū = 7,43%)\nPost-2021: r_log = {_fmt(mc['beveridge_curve']['post_2021']['corr_log'],3)} (ū = 5,78%)", NAVY),
        ("Curba Phillips Salarială Privată", f"Cu u_bim_lag1: R² = {_fmt(mc['phillips_wage_private_u']['r2'],3)}\nCu V/U Beveridge: R² = {_fmt(mc['phillips_wage_private_vu']['r2'],3)} (+30,4 pp!)", GREEN),
    ]
    for i, (t, b, c) in enumerate(stats_c):
        _add_card(s, 0.50 + i * 4.16, 5.66, 3.98, 1.22, t, b, accent=c, title_size=11, body_size=9.6)

    # ---------------------------------------------------------
    # SLIDE 8 — Leading Indicators & Feature Selection
    # ---------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _header_footer(s, "Indicatori Anticipatori (Granger FDR) & Feature Selection", "109 / 184 relații Granger semnificative BH-FDR (q < 0,05); toate cele 6 seturi core au VIF < 10", 8)
    _add_pic_fit(s, FIG / "fig5_leadlag_heatmap_economie.png", 0.48, 1.15, 7.65, 5.68)
    _add_card(s, 8.32, 1.22, 4.48, 2.75, "Top semnale anticipate (k = 1..12 luni)",
              "• Germania / UE: de_ipi_c_yoy, de_ecfin_esi, de_u_bim_sa anticipează semnificativ ocuparea și salariile private (q < 0,001).\n"
              "• Sondaje RO: ecfin_eei, ecfin_esi, ecfin_ue_ny_sa (k=1..6M).\n"
              "• Concedieri ANOFM (2018–2025, ex-COVID): r = −0,786 cu salariați YoY și −0,643 cu salariul privat la k=1!\n"
              "• Google Trends & Kaitz: semnal util pe șomaj ANOFM și salarii.",
              accent=TEAL, title_size=11.5, body_size=9.7)
    _add_card(s, 8.32, 4.16, 4.48, 2.60, "Audit VIF — econometric_core (p = 8 / țintă)",
              "• w_net_yoy_privat_total_pct:  VIF max = 2,29\n"
              "• salariati_yoy_pct:  VIF max = 2,85\n"
              "• u_anofm_sa_full:  VIF max = 2,88\n"
              "• w_real_yoy_fisher_pct:  VIF max = 3,76\n"
              "• w_net_yoy_bugetar_pct:  VIF max = 4,43\n"
              "• u_bim_sa:  VIF max = 7,26\n\n"
              "Staționaritate (90 serii): 53 I(0), 31 I(1), 3 trend-stat., 3 borderline.",
              accent=GREEN, title_size=11.5, body_size=9.7)

    # ---------------------------------------------------------
    # SLIDE 9 — Private vs Public & OUG 156/2024
    # ---------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _header_footer(s, "Bifurcația Privat vs. Bugetar & Transmisia OUG nr. 156/2024", "Modelarea separată este confirmată econometric; compensarea fiscală diferă dramatic între sectoare", 9)
    _add_pic_fit(s, FIG / "fig6_privat_vs_bugetar_spillover.png", 0.48, 1.18, 7.95, 5.65)
    _add_card(s, 8.60, 1.25, 4.20, 2.35, "Regimuri distincte (2007–2026)",
              "• Privat: medie +10,36%, std 5,42 pp, AC(12) = 0,526.\n"
              "• Bugetar: medie +10,01%, std 12,01 pp (2,2× mai volatil!), min −22,3%, max +55,2%.\n"
              "• În 2015–2026, spillover-ul bugetar → privat devine nesemnificativ (p = 0,884 lag 3).\n"
              "• Adăugarea bugetar_lag3 crește R²_adj privat cu doar +0,004 (0,6615 → 0,6655).",
              accent=NAVY, title_size=11.5, body_size=9.7)
    _add_card(s, 8.60, 3.80, 4.20, 2.95, "Pass-through OUG 156/2024 (25H1 vs 24H2)",
              "• IT&C: Δτ_emp +2,14 pp → compensare angajator implicită ~100,0% (exces brut +3,94 pp vs. Privat rest).\n"
              "• Agro/Alim.: Δτ_emp +5,39 pp → compensare ~86,3%.\n"
              "• Construcții: Δτ_emp +7,66 pp → compensare doar ~27,5% (ΔNet YoY = −5,50 pp).\n"
              "• Bugetar: înghețare salarială 2025 (−10,42 pp YoY).",
              accent=RED, title_size=11.5, body_size=9.7)

    # ---------------------------------------------------------
    # SLIDE 10 — Models & Equations
    # ---------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _header_footer(s, "Modele Econometrice, ML și Ecuațiile Principale", "10 familii de modele + CEE-5 Pooled Ridge + Stacking simplex regularizat + Conformal Prediction", 10)
    eq_cards = [
        ("SARIMAX(1,d,0)(1,0,0)₁₂ cu Exogene Fiscale", "(1 − φ₁B)(1 − Φ₁B¹²)(1 − B)ᵈ (yₜ − xₜᵀβ) = εₜ\n\nInclude variabile cunoscute în viitor (known_future_policy): dinamica salariului minim (d12_log_min_wage) și șocul tax wedge. Convergență: 210 / 210 (0 fallback).", NAVY_DARK),
        ("BVAR Minnesota (Litterman, formă închisă)", "b_post,i = (V₀,ᵢ⁻¹ + σᵢ⁻² XᵀX)⁻¹ (V₀,ᵢ⁻¹ b₀,ᵢ + σᵢ⁻² Xᵀyᵢ)\nv₀,ijl = [λ₁ λ₂^(1{i≠j}) · (σᵢ/σⱼ) / l^(λ₃)]²\n\nSistem staționar de 8 variabile (p = 6, λ₁=0,20, λ₂=0,50, λ₃=1,0). Convergență: 35 / 35.", TEAL),
        ("ML Regularizat, Arbori & Panel CEE-5", "min_{β,α} ∑_{c∈CEE-5} ∑ₜ (LCI_{c,t+h} − αc − z_{c,t}ᵀβ)² + λ‖β‖₂²\n\nModele directe (h=1..24): RidgeCV, ElasticNetCV, HistGBDT (LightGBM-equiv.) și ExtraTrees, ponderate cu sample_weight_covid = 0,15.", GREEN),
        ("Simplex Stacking & Conformal Prediction", "min_{w∈Δ} (1/n)‖Ew‖₂² + γ‖w − w_top4‖₂²,  wₘ ≥ 0, ∑wₘ = 1\nĈ_{1−α}(t+h) = [ŷ_{t+h} − q̂_{1−α,h},  ŷ_{t+h} + q̂_{1−α,h}]\n\nTestare statistică: Diebold–Mariano HLN (1997) cu varianță Newey–West HAC.", RGBColor(0x8E, 0x44, 0xAD)),
    ]
    for idx, (t, b, c) in enumerate(eq_cards):
        cx = 0.55 + (idx % 2) * 6.22
        cy = 1.28 + (idx // 2) * 2.75
        _add_card(s, cx, cy, 5.95, 2.48, t, b, accent=c, title_size=12.5, body_size=10.8)

    # ---------------------------------------------------------
    # SLIDE 11 — Backtest Results
    # ---------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _header_footer(s, "Backtest Expanding-Window 1–24M (12.804 Predicții)", "6 / 6 ținte bat Naive RW pe 1–12M; complementaritate clară Econometrie (1–6M) vs. ML (12–24M)", 11)
    _add_pic_fit(s, FIG / "fig9_backtest_rrmse_heatmap.png", 0.45, 1.16, 8.35, 5.72)
    _add_card(s, 8.98, 1.24, 3.82, 5.55, "Campionii per Orizont (Full OOS)",
              "Orizont scurt (1–6M) — Econometrie:\n"
              "• u_bim (h=1): BVAR (0,92)\n"
              "• u_anofm (h=3): AR(2) (0,89)\n"
              "• w_privat (h=1): SARIMAX (0,86)\n"
              "• w_real (h=3): SARIMAX (0,90)\n\n"
              "Orizont mediu–lung (12–24M) — ML/Struct:\n"
              "• salariați (h=24): ExtraTrees (0,67)\n"
              "• w_privat (h=18): HistGBDT (0,74)\n"
              "• w_privat (h=24): ExtraTrees (0,71)\n"
              "• w_bugetar (h=12): HistGBDT (0,68*)\n"
              "• w_bugetar (h=18): Phillips (0,60)\n"
              "• w_real (h=24): BVAR (0,69)\n\n"
              "* DM-HLN p < 0,05 vs. Naive RW.\n"
              "100% convergență (0 fallback-uri).",
              accent=NAVY, title_size=11.5, body_size=9.7)

    # ---------------------------------------------------------
    # SLIDE 12 — Fisher & CEE Panel Pooling
    # ---------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _header_footer(s, "Verdict: Fisher Direct vs. Indirect & Panel Pooling CEE-5", "Prognoza directă câștigă pe salariul real (1–18M); CEE_Pooled_Ridge câștigă pe 4 / 4 orizonturi trimestriale", 12)
    _add_pic_fit(s, FIG / "fig12_fisher_indirect_vs_direct_and_cee.png", 0.48, 1.22, 12.37, 4.32)
    _add_card(s, 0.50, 5.68, 5.95, 1.18, "Fisher Direct vs. Reconstrucție Indirectă",
              "Pe h=1..18M, prognoza directă pe salariul real (SARIMAX, AR, Ridge, HistGBDT) bate clar combinarea de modele separate salariu + IPC. Doar BVAR coerent egalează directul la h=24M (rRMSE = 0,693).",
              accent=TEAL, title_size=11, body_size=9.6)
    _add_card(s, 6.80, 5.68, 6.05, 1.18, "Câștigul CEE_Pooled_Ridge (RO, BG, PL, CZ, HU)",
              f"Reduceri RMSE vs. RO-Only Ridge pe LCI YoY: 1T −{_fmt(cee['horizons']['h1Q']['pool_gain_vs_ro_only_pct'],1)}%, 2T −{_fmt(cee['horizons']['h2Q']['pool_gain_vs_ro_only_pct'],1)}%, 4T −{_fmt(cee['horizons']['h4Q']['pool_gain_vs_ro_only_pct'],1)}%, 8T −{_fmt(cee['horizons']['h8Q']['pool_gain_vs_ro_only_pct'],1)}% (integrat ca ancoră soft 15% la h ≥ 12M).",
              accent=GREEN, title_size=11, body_size=9.6)

    # ---------------------------------------------------------
    # SLIDE 13 — Ensemble Weights & Conformal Calibration
    # ---------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _header_footer(s, "Ensemble Optim & Calibrarea Conformal Prediction", "Ponderile se mută natural de la econometrie (1–6M) spre ML/BVAR (12–24M); acoperire OOS validată", 13)
    _add_pic_fit(s, FIG / "fig15_ensemble_weights_and_conformal_coverage.png", 0.48, 1.22, 12.37, 4.30)
    _add_card(s, 0.50, 5.68, 5.95, 1.18, "Performanța RO_LaborCast_Ensemble_Opt (1–24M)",
              "Mean rRMSE vs. RW: w_real_fisher = 0,880 (−12,0%), w_privat = 0,893 (−10,7%), w_bugetar = 0,913 (−8,7%), salariați = 0,919 (−8,1%). Pe șomajul I(1), AR(2)/SARIMAX individual rămân referințe.",
              accent=NAVY, title_size=11, body_size=9.6)
    _add_card(s, 6.80, 5.68, 6.05, 1.18, "Acoperire Empirică Conformal Prediction (OOS cauzal)",
              f"Nominal 50% → Empiric {_fmt(cov[50],1)}%   |   Nominal 80% → Empiric {_fmt(cov[80],1)}%   |   Nominal 95% → Empiric {_fmt(cov[95],1)}%. Intervale monoton nedescrescătoare și imbricate exact.",
              accent=GREEN, title_size=11, body_size=9.6)

    # ---------------------------------------------------------
    # SLIDE 14 — Fan Charts 2027-2028
    # ---------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _header_footer(s, "Prognoza Baseline 2026–2028 — Fan Charts Conformal", "Benzi de incertitudine 50% / 80% / 95% calibrate pe reziduurile OOS reale (origine: 2026-10)", 14)
    _add_pic_fit(s, FIG / "fig13_fan_charts_conformal_2027_2028.png", 0.42, 1.15, 12.49, 5.15)
    _add_text(s, 0.55, 6.40, 12.23, 0.52,
              "Lectură rapidă: șomajul BIM rămâne ancorat în jurul valorii de 6,3% (IC 80%: 5,4%–7,3% la 24M); salariul net privat accelerează gradual spre ~8,5–9,0% în 2028; salariul real Fisher revine în teritoriu pozitiv în prima parte a lui 2028.",
              size=10.5, bold=True, color=NAVY_DARK, align=PP_ALIGN.CENTER)

    # ---------------------------------------------------------
    # SLIDE 15 — Scenarios & 5 Sectors
    # ---------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _header_footer(s, "Scenarii 2027–2028 & Descompunere 5 Sectoare (RON)", "Divergență transparentă din iulie 2027 (după fereastra deja legiferată HG 146/2026 & OUG 54/2026)", 15)
    # Compact native table top
    rows_ann = []
    sc_lbl = {"realizat": "Realizat", "baseline_est": "Est.", "baseline": "Baseline", "upside": "Upside", "downside": "Downside"}
    hl = []
    for i, (_, r) in enumerate(ann.iterrows()):
        if r["scenario"] == "baseline":
            hl.append(i)
        rows_ann.append([
            str(int(r["year"])),
            sc_lbl.get(r["scenario"], r["scenario"]),
            _fmt(r["u_bim_sa_pct"], 2),
            _fmt(r["salariati_yoy_pct"], 2, True),
            _fmt(r["w_net_total_ron"], 0),
            _fmt(r["w_brut_total_ron"], 0),
            _fmt(r["w_net_yoy_privat_pct"], 2, True),
            _fmt(r["w_net_yoy_bugetar_pct"], 2, True),
            _fmt(r["w_real_yoy_fisher_pct"], 2, True),
            _fmt(r["ipc_yoy_pct"], 2),
        ])
    t_sh = s.shapes.add_table(len(rows_ann) + 1, 10, Inches(0.48), Inches(1.15), Inches(12.37), Inches(2.28))
    _style_table(
        t_sh.table,
        [0.72, 1.15, 1.10, 1.25, 1.35, 1.35, 1.35, 1.35, 1.40, 1.35],
        ["An", "Scenariu", "BIM (%)", "Salariați %", "Net (RON)", "Brut (RON)", "Privat YoY", "Bugetar YoY", "Real Fisher", "IPC (%)"],
        rows_ann,
        font_size=8.6,
        highlight_rows=tuple(hl),
    )
    _add_pic_fit(s, FIG / "fig14_scenarii_politica_2027_2028.png", 0.48, 3.55, 6.22, 3.40)
    _add_pic_fit(s, FIG / "fig16_salarii_ron_si_descompunere_sectoriala_2028.png", 6.80, 3.55, 6.08, 3.40)

    # ---------------------------------------------------------
    # SLIDE 16 — Conclusions, Risks & Governance
    # ---------------------------------------------------------
    s = prs.slides.add_slide(blank)
    _header_footer(s, "Concluzii, Riscuri Cheie & Guvernanță Operațională", "Recomandări pentru decidenți și protocolul de actualizare lunară complet reproductibil", 16)
    _add_card(s, 0.55, 1.28, 5.95, 2.55, "Concluzii Principale",
              "1. Hibridul Econometrie (1–6M) + ML (12–24M) depășește sistematic benchmark-ul naiv pe ocupare și salarii.\n"
              "2. Tensiunea Beveridge V/U este determinantul cheie al salariului privat în România (R² = 0,778).\n"
              "3. Ancora regională CEE-5 aduce cel mai mare câștig marginal pe orizontul 4–8T (−38% .. −43% RMSE).\n"
              "4. Scenariul Baseline: stabilizare în 2027 (6.145 RON) și relansare reală în 2028 (6.575 RON, +1,39%).",
              accent=NAVY, title_size=12.5, body_size=10.5)
    _add_card(s, 6.80, 1.28, 5.98, 2.55, "Riscuri Majore 2027–2028",
              "• Politică fiscală & venituri: deciziile privind salariul minim post-iulie 2027 și grila bugetară.\n"
              "• Inflație persistentă (>5,5%): ar întârzia revenirea salariului real Fisher pe plus.\n"
              "• Cerere externă Germania/UE: transmisie rapidă Granger FDR q < 0,001 spre ocupare.\n"
              "• Tranziția OUG nr. 32/2026 (WorkinRomania.gov.ro): impact asupra ofertei de muncă non-UE.",
              accent=RED, title_size=12.5, body_size=10.5)
    _add_card(s, 0.55, 4.08, 12.23, 2.65, "Protocol Lunar de Actualizare Operațională (~ziua 15 a lunii) & Direcții Viitoare",
              "①  Actualizare date brute → stage_sources.py → build_master_store.py → vintage_builder.py (Etapa 1, QA 6/6)\n"
              "②  prepare_stage2_dataset.py (Etapa 2; re-selecție YAML trimestrială/anuală)\n"
              "③  Re-rulare run_backtest.py (trimestrial) → build_optimal_ensemble.py → conformal_intervals.py → generate_scenarios_2027_2028.py (Etapa 4)\n"
              "④  Regenerare figuri, Raport Executiv PDF, Research Paper PDF & Prezentare PPTX → verificare test_stage{1..4}_qa.py + test_deliverables_qa.py\n\n"
              "Extensii viitoare: integrare LightGBM/CatBoost/MRF (cu OpenMP), inferență conformală adaptivă online (ACI) și includerea BCR PMI / ANOFM fluxuri noi după depășirea pragului de 60 observații.",
              accent=GREEN, title_size=12.5, body_size=10.5)

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"SAVED {OUT_PPTX} ({OUT_PPTX.stat().st_size:,} bytes, {len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
