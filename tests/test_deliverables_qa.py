#!/usr/bin/env python3
"""
QA automat pentru livrabilele finale de cercetare și prezentare:
  - RO_LaborCast_Research_Paper_2026.{md,html,pdf}
  - RO_LaborCast_Prezentare_2026.pptx
"""
from __future__ import annotations

import json
from pathlib import Path
from pptx import Presentation

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
MD = REP / "RO_LaborCast_Research_Paper_2026.md"
HTML = REP / "RO_LaborCast_Research_Paper_2026.html"
PDF = REP / "RO_LaborCast_Research_Paper_2026.pdf"
PPTX = REP / "RO_LaborCast_Prezentare_2026.pptx"


def main() -> None:
    res = {}

    # 1. Markdown paper
    assert MD.exists() and MD.stat().st_size > 4_000, f"Invalid MD: {MD}"
    res["research_paper_md"] = {"status": "PASS", "bytes": int(MD.stat().st_size)}

    # 2. HTML paper (verify zero raw LaTeX leaks!)
    html_txt = HTML.read_text(encoding="utf-8")
    assert "$$" not in html_txt, "Raw $$ LaTeX delimiter leaked into HTML!"
    assert "\\frac" not in html_txt, "Raw \\frac LaTeX command leaked into HTML!"
    assert "\\sum" not in html_txt, "Raw \\sum LaTeX command leaked into HTML!"
    res["research_paper_html_no_latex_leak"] = {"status": "PASS", "bytes": int(HTML.stat().st_size)}

    # 3. PDF paper
    assert PDF.exists() and PDF.stat().st_size > 1_000_000, f"Invalid PDF: {PDF}"
    assert PDF.read_bytes()[:4] == b"%PDF", "PDF header invalid"
    res["research_paper_pdf"] = {"status": "PASS", "bytes": int(PDF.stat().st_size)}

    # 4. PPTX presentation
    assert PPTX.exists() and PPTX.stat().st_size > 1_000_000, f"Invalid PPTX: {PPTX}"
    prs = Presentation(str(PPTX))
    assert len(prs.slides) == 16, f"Expected 16 slides, got {len(prs.slides)}"
    empty_slides = [i + 1 for i, sl in enumerate(prs.slides) if len(sl.shapes) < 2]
    assert not empty_slides, f"Empty slides detected: {empty_slides}"
    n_pics = sum(1 for sl in prs.slides for sh in sl.shapes if sh.shape_type == 13)  # PICTURE
    assert n_pics >= 8, f"Too few embedded figures in PPTX: {n_pics}"
    res["presentation_pptx"] = {
        "status": "PASS",
        "bytes": int(PPTX.stat().st_size),
        "n_slides": int(len(prs.slides)),
        "n_embedded_pictures": int(n_pics),
    }

    print("ALL DELIVERABLES QA PASSED:", json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
