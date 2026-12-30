"""Automated QA checks for RO-LaborCast 12-24M static web dashboard."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "docs"


def assert_finite(obj, path="root"):
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            assert_finite(v, f"{path}[{i}]")


def main() -> None:
    # 1. File existence & size (GitHub Pages layout under docs/)
    required = [
        WEB / "index.html",
        WEB / "styles.css",
        WEB / "app.js",
        WEB / "data" / "model_data.json",
        WEB / "downloads" / "RO_LaborCast_Research_Paper_2026.pdf",
        WEB / "downloads" / "RO_LaborCast_Prezentare_2026.pptx",
        WEB / "downloads" / "Raport_Executiv_Final_RO_LaborCast_2027_2028.pdf",
        ROOT / ".github" / "workflows" / "pages.yml",
        ROOT / ".gitignore",
        ROOT / "README.md",
    ]
    for fp in required:
        assert fp.exists() and fp.stat().st_size > 100, f"Missing or too small: {fp}"
    assert (WEB / ".nojekyll").exists(), "docs/.nojekyll missing"
    assert not (WEB / "vercel.json").exists(), "vercel.json must not be present!"
    assert not (ROOT / "web").exists(), "Old web/ directory must be removed!"
    print("[PASS] 1. All GitHub Pages files, downloads, workflow & .nojekyll exist; zero Vercel config.")

    # 2. Pages workflow check
    wf = (ROOT / ".github" / "workflows" / "pages.yml").read_text(encoding="utf-8")
    assert 'path: "./docs"' in wf and "deploy-pages@v4" in wf, "Invalid pages.yml workflow!"
    print("[PASS] 2. GitHub Pages workflow (.github/workflows/pages.yml) is valid.")

    # 3. model_data.json integrity & no NaN/Infinity
    raw = (WEB / "data" / "model_data.json").read_text(encoding="utf-8")
    assert "NaN" not in raw and "Infinity" not in raw, "Found NaN/Infinity literal in model_data.json"
    data = json.loads(raw)
    assert_finite(data)
    size_kb = (WEB / "data" / "model_data.json").stat().st_size / 1024
    print(f"[PASS] 3. model_data.json is valid, finite, and {size_kb:.1f} KB.")

    # 4. Forecast rows & conformal band monotonicity (baseline) + scenario ordering
    targets = data["targets"]
    assert len(targets) == 6, f"Expected 6 targets, got {len(targets)}"
    total_fc_rows = 0
    for scen in ("baseline", "upside", "downside"):
        rows = data["forecasts"][scen]
        assert len(rows) == 24, f"{scen} expected 24 months, got {len(rows)}"
        total_fc_rows += len(rows)
        for r in rows:
            for t in targets:
                assert isinstance(r[t], (int, float)), f"Missing point forecast {scen} {r['month']} {t}"
                if scen == "baseline":
                    vals = [
                        r[f"{t}_lo95"],
                        r[f"{t}_lo80"],
                        r[f"{t}_lo50"],
                        r[t],
                        r[f"{t}_hi50"],
                        r[f"{t}_hi80"],
                        r[f"{t}_hi95"],
                    ]
                    for i in range(len(vals) - 1):
                        assert vals[i] is not None and vals[i + 1] is not None
                        assert vals[i] <= vals[i + 1] + 1e-6, f"Non-monotone band for {scen} {r['month']} {t}: {vals}"
    last_u = {s: data["forecasts"][s][-1]["u_bim_sa"] for s in ("upside", "baseline", "downside")}
    assert last_u["upside"] <= last_u["baseline"] <= last_u["downside"], f"Scenario ordering violated: {last_u}"
    assert total_fc_rows == 72
    print(f"[PASS] 4. All 72 forecast rows valid; baseline conformal bands monotone; ordering OK ({last_u}).")

    # 5. 5-sector accounting identity (within JSON 1-decimal rounding tolerance)
    sh = data["meta"]["shares"]
    assert abs(sum([sh["itc"], sh["constructii"], sh["agro_alim"], sh["privat_rest"], sh["bugetar"]]) - 1.0) < 1e-3
    max_err = 0.0
    for scen in ("baseline", "upside", "downside"):
        for r in data["forecasts"][scen]:
            rebuilt = (
                sh["itc"] * r["w_net_itc_ron"]
                + sh["constructii"] * r["w_net_constructii_ron"]
                + sh["agro_alim"] * r["w_net_agro_alim_ron"]
                + sh["privat_rest"] * r["w_net_privat_rest_ron"]
                + sh["bugetar"] * r["w_net_bugetar_ron"]
            )
            max_err = max(max_err, abs(r["w_net_total_ron"] - rebuilt))
    assert max_err < 1.5, f"Sector reconciliation error too large: {max_err:.3f} RON"
    print(f"[PASS] 5. 5-sector accounting reconciliation holds (max rounding diff = {max_err:.2f} RON).")

    # 6. Annual summary, backtest, weights, structural checks
    assert len(data["annual_summary"]) == 8, f"Expected 8 annual summary rows, got {len(data['annual_summary'])}"
    assert len(data["history_monthly"]) >= 90
    assert len(data["backtest"]["metrics_table"]["rows"]) >= 700
    assert len(data["backtest"]["weights"]) >= 50
    assert len(data["structural"]["quarterly_scatter"]) >= 70
    assert len(data["structural"]["passthrough_oug156"]) == 5
    assert len(data["structural"]["oug79_retropolation"]) == 7
    assert all(r["vif"] < 10.0 for r in data["structural"]["vif_summary"]), "VIF >= 10 detected!"
    print("[PASS] 6. Annual, backtest, ensemble weights, structural curves, and VIF < 10 verified.")

    # 7. HTML <-> JS DOM ID cross-check & asset refs
    html = (WEB / "index.html").read_text(encoding="utf-8")
    js = (WEB / "app.js").read_text(encoding="utf-8")
    for ref in ("./styles.css", "./app.js", "chart.umd.min.js"):
        assert ref in html, f"index.html missing asset ref: {ref}"

    html_ids = set(re.findall(r'id="([^"]+)"', html))
    js_ids = set(re.findall(r'getElementById\("([^"]+)"\)', js))
    # Remove dynamic IDs generated inside template strings if any
    missing_ids = sorted(js_ids - html_ids)
    assert not missing_ids, f"IDs referenced in app.js missing from index.html: {missing_ids}"

    canvas_ids_js = set(re.findall(r'setChart\("[^"]+",\s*"([^"]+)"', js))
    missing_canvases = sorted(canvas_ids_js - html_ids)
    assert not missing_canvases, f"Canvas IDs missing from index.html: {missing_canvases}"

    # Check balanced braces/parens roughly in app.js
    assert js.count("{") == js.count("}"), f"Unbalanced braces in app.js: {js.count('{')} vs {js.count('}')}"
    assert js.count("(") == js.count(")"), f"Unbalanced parens in app.js: {js.count('(')} vs {js.count(')')}"
    print(f"[PASS] 7. HTML/JS cross-check passed ({len(js_ids)} DOM IDs, {len(canvas_ids_js)} charts, balanced syntax).")

    # 8. Bilingual RO / EN i18n parity check
    assert "./i18n.js" in html, "index.html must load ./i18n.js"
    i18n_path = WEB / "i18n.js"
    assert i18n_path.exists(), "docs/i18n.js missing"
    i18n_txt = i18n_path.read_text(encoding="utf-8").strip()
    assert i18n_txt.startswith("window.I18N = ") and i18n_txt.endswith(";"), "i18n.js must wrap pure JSON"
    i18n_data = json.loads(i18n_txt[len("window.I18N = "):-1])
    assert set(i18n_data.keys()) == {"ro", "en"}, f"Unexpected i18n languages: {i18n_data.keys()}"
    ro_keys = set(i18n_data["ro"].keys())
    en_keys = set(i18n_data["en"].keys())
    assert ro_keys == en_keys, f"Key mismatch RO-EN={ro_keys - en_keys}, EN-RO={en_keys - ro_keys}"
    for lang in ("ro", "en"):
        empties = [k for k, v in i18n_data[lang].items() if not isinstance(v, str) or not v.strip()]
        assert not empties, f"Empty i18n values in {lang}: {empties}"
    html_i18n_keys = set(re.findall(r'data-i18n(?:-html)?="([^"]+)"', html))
    missing_i18n = sorted(html_i18n_keys - ro_keys)
    assert not missing_i18n, f"data-i18n keys missing from i18n.js: {missing_i18n}"
    print(f"[PASS] 8. Bilingual RO/EN i18n parity verified ({len(ro_keys)} keys, {len(html_i18n_keys)} HTML bindings, 0 gaps).")

    print("\nALL 8/8 WEB QA TESTS PASSED!")


if __name__ == "__main__":
    main()
