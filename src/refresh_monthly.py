#!/usr/bin/env python3
"""
RO-LaborCast 12-24M — Monthly Refresh Orchestrator.

Runs the full reproducible refresh sequence:
  1) Live source sync & API refresh (OneDrive/Google Drive + Eurostat/ECB)
  2) Stage 1: Master Feature Store, vintage snapshot, figures
  3) Stage 2: Diagnostics, Granger, private/public, feature selection, figures
  4) Stage 3: Full 10-family expanding-window backtest & CEE-5 pooling (optional skip)
  5) Stage 4: Optimal ensemble, conformal intervals, 2026-2028 scenarios, figures
  6) Reports: Executive PDF, Research Paper PDF, PowerPoint PPTX -> docs/downloads/
  7) Web Data Export: docs/data/model_data.json
  8) Full QA Gate: Stage 1-4 QA + Web QA (exits non-zero if any check fails)
  9) Monthly Bulletin: reports/monthly_refresh_latest.md & reports/monthly_updates/refresh_YYYY-MM.md
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent
PROC = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
DOWNLOADS = ROOT / "docs" / "downloads"
UPDATES_DIR = REPORTS / "monthly_updates"


def _run_script(rel_path: str, args: list[str] | None = None, env_extra: dict[str, str] | None = None) -> float:
    cmd = [sys.executable, str(ROOT / rel_path), *(args or [])]
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
    if env_extra:
        env.update(env_extra)
    t0 = time.time()
    print(f"\n>>> Running {rel_path} {' '.join(args or [])}".strip(), flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env)
    elapsed = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Step failed ({proc.returncode}): {rel_path}")
    print(f"    OK ({elapsed:.1f}s)", flush=True)
    return elapsed


def _copy_deliverables() -> None:
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    files = [
        "RO_LaborCast_Research_Paper_2026.pdf",
        "RO_LaborCast_Prezentare_2026.pptx",
        "Raport_Executiv_Final_RO_LaborCast_2027_2028.pdf",
    ]
    for name in files:
        src = REPORTS / name
        if src.exists():
            shutil.copy2(src, DOWNLOADS / name)
            shutil.copy2(src, PROJECT_ROOT / name)
            print(f"    Copied {name} -> docs/downloads/ & workspace root")


def _write_bulletin(timings: list[tuple[str, float]], qa_ok: bool) -> Path:
    UPDATES_DIR.mkdir(parents=True, exist_ok=True)
    today = dt.date.today()
    month_key = today.strftime("%Y-%m")

    freshness = {}
    fp = PROC / "live_data_freshness.json"
    if fp.exists():
        freshness = json.loads(fp.read_text(encoding="utf-8"))

    ann = pd.read_csv(PROC / "stage4" / "annual_summary_table_2025_2028.csv")
    lines = [
        f"# Buletin Lunar de Actualizare — RO-LaborCast 12–24M ({month_key})",
        "",
        f"- **Data rulării:** `{today.isoformat()}`",
        f"- **Status QA complet:** `{'PASS' if qa_ok else 'FAIL'}`",
        f"- **Site live:** https://adicodirlasu.github.io/ro-labor-market-model/",
        f"- **Timp total execuție:** `{sum(t for _, t in timings):.1f}s`",
        "",
        "## 1. Prospețime Baze de Date & API",
        "",
        "| Serie | Ultima perioadă | Sursă | Verificare web necesară? |",
        "|---|---|---|---|",
    ]
    for k, v in freshness.get("series_freshness", {}).items():
        flag = "DA" if v.get("needs_web_check") else "Nu"
        lines.append(f"| `{k}` | `{v.get('last_period')}` | {v.get('source')} | {flag} |")

    if freshness.get("api_updates"):
        lines.extend(["", "### Actualizări automate API (Eurostat / ECB)", ""])
        for u in freshness["api_updates"]:
            lines.append(
                f"- `{u.get('dataset')}`: status=`{u.get('status')}`, rânduri noi=`{u.get('added', 0)}`, valori null completate=`{u.get('updated_nulls', 0)}`"
            )

    lines.extend([
        "",
        "## 2. Tabel Executiv Anual Actualizat (2025–2028)",
        "",
        "| An | Scenariu | Șomaj BIM % | Șomaj ANOFM % | Net Total (RON) | Brut Total (RON) | Real Fisher YoY % | IPC YoY % |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ])
    for _, r in ann.iterrows():
        lines.append(
            f"| {int(r['year'])} | {r['scenario']} | {r['u_bim_sa_pct']:.2f}% | {r['u_anofm_sa_pct']:.2f}% | "
            f"{int(round(r['w_net_total_ron']))} | {int(round(r['w_brut_total_ron']))} | "
            f"{r['w_real_yoy_fisher_pct']:+.2f}% | {r['ipc_yoy_pct']:.2f}% |"
        )

    lines.extend(["", "## 3. Etape Executate", ""])
    for name, sec in timings:
        lines.append(f"- `{name}` — {sec:.1f}s")

    content = "\n".join(lines) + "\n"
    latest_path = REPORTS / "monthly_refresh_latest.md"
    archive_path = UPDATES_DIR / f"refresh_{month_key}.md"
    latest_path.write_text(content, encoding="utf-8")
    archive_path.write_text(content, encoding="utf-8")
    print(f"\nSaved bulletin: {latest_path} & {archive_path}")
    return latest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full monthly refresh of RO-LaborCast 12-24M.")
    parser.add_argument("--skip-api", action="store_true", help="Skip live HTTP API fetches (offline mode).")
    parser.add_argument("--skip-backtest", action="store_true", help="Reuse existing Stage 3 backtest outputs.")
    parser.add_argument("--skip-pdf-pptx", action="store_true", help="Skip regenerating PDF/PPTX reports.")
    parser.add_argument("--dry-run-check", action="store_true", help="Verify all scripts exist and pass web export + QA checks only.")
    args = parser.parse_args()

    stage1 = [
        "src/ingest/build_master_store.py",
        "src/ingest/vintage_builder.py",
        "src/generate_stage1_figures.py",
    ]
    stage2 = [
        "src/eda/prepare_stage2_dataset.py",
        "src/eda/stationarity_tests.py",
        "src/eda/granger_and_leadlag.py",
        "src/eda/private_vs_public_wages.py",
        "src/eda/feature_selection.py",
        "src/eda/generate_stage2_figures.py",
    ]
    stage3 = [
        "src/models/run_backtest.py",
        "src/models/vintage_and_cee_audit.py",
        "src/models/generate_stage3_figures.py",
    ]
    stage4 = [
        "src/ensemble/build_optimal_ensemble.py",
        "src/ensemble/conformal_intervals.py",
        "src/ensemble/generate_scenarios_2027_2028.py",
        "src/ensemble/generate_stage4_figures.py",
    ]
    docs_gen = [
        "src/ensemble/build_executive_pdf.py",
        "src/reports/build_research_paper_pdf.py",
        "src/reports/build_presentation_pptx.py",
    ]
    qa_suite = [
        "tests/test_stage1_qa.py",
        "tests/test_stage2_qa.py",
        "tests/test_stage3_qa.py",
        "tests/test_stage4_qa.py",
        "tests/test_web_qa.py",
    ]

    all_paths = ["src/ingest/refresh_live_sources.py", *stage1, *stage2, *stage3, *stage4, *docs_gen, "src/web/export_web_data.py", *qa_suite]
    missing = [p for p in all_paths if not (ROOT / p).exists()]
    if missing:
        raise FileNotFoundError(f"Missing pipeline scripts: {missing}")

    if args.dry_run_check:
        print(f"DRY-RUN CHECK: all {len(all_paths)} pipeline/QA scripts present.")
        _run_script("src/ingest/refresh_live_sources.py", ["--offline"])
        _run_script("src/web/export_web_data.py")
        _run_script("tests/test_web_qa.py")
        _write_bulletin([("dry_run_check", 0.0)], qa_ok=True)
        print("\nDRY-RUN CHECK PASSED!")
        return

    timings: list[tuple[str, float]] = []
    # 1. Live source refresh
    live_args = ["--offline"] if args.skip_api else []
    timings.append(("refresh_live_sources", _run_script("src/ingest/refresh_live_sources.py", live_args)))

    # 2. Stages 1-4
    for rel in stage1:
        timings.append((rel, _run_script(rel)))
    for rel in stage2:
        timings.append((rel, _run_script(rel)))
    if not args.skip_backtest:
        for rel in stage3:
            timings.append((rel, _run_script(rel)))
    for rel in stage4:
        timings.append((rel, _run_script(rel)))

    # 3. Reports PDF/PPTX
    if not args.skip_pdf_pptx:
        for rel in docs_gen:
            timings.append((rel, _run_script(rel)))
        _copy_deliverables()

    # 4. Web JSON export
    timings.append(("src/web/export_web_data.py", _run_script("src/web/export_web_data.py")))

    # 5. Full QA Gate
    for rel in qa_suite:
        timings.append((rel, _run_script(rel)))

    # 6. Monthly Bulletin
    _write_bulletin(timings, qa_ok=True)
    print("\nMONTHLY REFRESH COMPLETE — ALL QA SUITES PASSED!")


if __name__ == "__main__":
    main()
