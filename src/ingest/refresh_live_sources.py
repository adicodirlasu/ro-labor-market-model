#!/usr/bin/env python3
"""
RO-LaborCast 12-24M — Live Source Synchronization & Freshness Audit.

1) Synchronizes newer local CSVs from OneDrive (Codex/Date macro) and Google Drive
   (AI/Data/Piata muncii) if mounted and strictly newer.
2) Queries official Eurostat JSON-stat & ECB Data CSV APIs (unless --offline) to append
   newly released months/quarters without overwriting historical values:
     - Eurostat une_rt_m      -> 36_lunar_cee_COMPLETAT.csv (UNE_RT_SA_TOTAL)
     - Eurostat prc_hicp_manr -> 13_IPC_HICP_lunar_deflator_salarii_reale_RO_2000_2026.csv
     - Eurostat lc_lci_r2_q   -> panel_trimestrial_cee.csv (LCI_B-S_D1_D4_MD5_PCH_SM_SCA)
     - ECB EXR & FM API       -> Date_macro_financiare.csv (EURRON, EURIBOR_3M)
3) Writes data/processed/live_data_freshness.json flagging lagging Romanian series
   (INSSE wages/employment, ANOFM, BCR PMI, BNR) that need web search verification.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import json
import shutil
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STAGED = ROOT / "data" / "raw_staged"
PROC = ROOT / "data" / "processed"
OUT_FRESHNESS = PROC / "live_data_freshness.json"

LOCAL_ONEDRIVE_CANDIDATES = [
    Path("/Users/adicodirlasu/Library/CloudStorage/OneDrive-Personal/My Work/Professional/AI/Codex/Date macro"),
    Path("/Users/adicodirlasu/Library/CloudStorage/OneDrive-Personal/My Work/Professional/AI/Codex/Date Macro"),
]
LOCAL_GDRIVE_PIATA = Path(
    "/Users/adicodirlasu/Library/CloudStorage/GoogleDrive-adicodirlasu@gmail.com/My Drive/AI/Data/Piata muncii"
)

EUROSTAT_BASE = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data"
ECB_BASE = "https://data-api.ecb.europa.eu/service/data"
TIMEOUT_S = 20
HEADERS = {"User-Agent": "RO-LaborCast-MonthlyRefresh/1.0 (https://github.com/adicodirlasu/ro-labor-market-model)"}


def _http_get(url: str) -> bytes:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
        return resp.read()


def _parse_jsonstat(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Minimal JSON-stat 2.0 flattener for Eurostat dissemination responses."""
    ids = payload.get("id", [])
    sizes = payload.get("size", [])
    dims = payload.get("dimension", {})
    values = payload.get("value", {})
    if not ids or not sizes or not values:
        return []

    # Build ordered category codes for each dimension
    dim_codes: list[list[str]] = []
    for d in ids:
        idx_map = dims[d]["category"]["index"]
        ordered = [k for k, _ in sorted(idx_map.items(), key=lambda kv: kv[1])]
        dim_codes.append(ordered)

    # Strides for flat index decoding
    strides = [1] * len(sizes)
    for i in range(len(sizes) - 2, -1, -1):
        strides[i] = strides[i + 1] * sizes[i + 1]

    rows: list[dict[str, Any]] = []
    for flat_key, val in values.items():
        if val is None:
            continue
        rem = int(flat_key)
        rec: dict[str, Any] = {}
        for i, d in enumerate(ids):
            pos, rem = divmod(rem, strides[i])
            rec[d] = dim_codes[i][pos]
        rec["value"] = float(val)
        rows.append(rec)
    return rows


def _months_lag(ym: str | None, today: dt.date) -> int | None:
    if not ym or len(ym) < 7 or "-" not in ym:
        return None
    try:
        y, m = int(ym[:4]), int(ym[5:7])
        return (today.year - y) * 12 + (today.month - m)
    except Exception:
        return None


def _last_nonnull_period(df: pd.DataFrame, period_col: str, value_col: str, geo_filter: str | None = None) -> str | None:
    sub = df
    if geo_filter is not None and "geo" in sub.columns:
        sub = sub[sub["geo"].astype(str).str.strip() == geo_filter]
    if value_col not in sub.columns:
        return None
    valid = sub[pd.to_numeric(sub[value_col], errors="coerce").notna()][period_col].astype(str).str.strip()
    return str(valid.max()) if len(valid) else None


def sync_local_sources() -> list[dict[str, Any]]:
    """Copy strictly newer CSVs from mounted OneDrive/Google Drive folders."""
    events: list[dict[str, Any]] = []
    ext_dir = STAGED / "external"
    ext_dir.mkdir(parents=True, exist_ok=True)

    # 1. OneDrive Codex/Date macro -> Date_macro_financiare.csv
    for cand in LOCAL_ONEDRIVE_CANDIDATES:
        src = cand / "Date_macro_financiare.csv"
        dst = ext_dir / "Date_macro_financiare.csv"
        if src.exists():
            try:
                if (not dst.exists()) or (src.stat().st_mtime > dst.stat().st_mtime + 2):
                    shutil.copy2(src, dst)
                    events.append({"source": str(src), "target": str(dst.relative_to(STAGED)), "action": "copied_newer"})
                else:
                    events.append({"source": str(src), "target": str(dst.relative_to(STAGED)), "action": "up_to_date"})
            except Exception as exc:
                events.append({"source": str(src), "target": str(dst.relative_to(STAGED)), "action": "error", "detail": str(exc)})
            break

    # 2. Google Drive AI/Data/Piata muncii -> external CSVs
    if LOCAL_GDRIVE_PIATA.exists():
        for fname in [
            "FOM105G.csv",
            "FOM106D.csv",
            "FOM106G.csv",
            "FOM107D.csv",
            "FOM107G.csv",
            "Somaj_inregistrat_lunar_RO.csv",
            "baze_salariale_lunare_model.csv",
            "panel_trimestrial_cee.csv",
        ]:
            matches = list(LOCAL_GDRIVE_PIATA.rglob(fname))
            if not matches:
                continue
            src = max(matches, key=lambda p: p.stat().st_mtime)
            dst = ext_dir / fname
            try:
                if (not dst.exists()) or (src.stat().st_mtime > dst.stat().st_mtime + 2):
                    shutil.copy2(src, dst)
                    events.append({"source": str(src), "target": str(dst.relative_to(STAGED)), "action": "copied_newer"})
                else:
                    events.append({"source": str(src), "target": str(dst.relative_to(STAGED)), "action": "up_to_date"})
            except Exception as exc:
                events.append({"source": str(src), "target": str(dst.relative_to(STAGED)), "action": "error", "detail": str(exc)})
    else:
        events.append({"source": str(LOCAL_GDRIVE_PIATA), "action": "not_mounted_or_inaccessible"})
    return events


def refresh_eurostat_une_rt_m(path: Path, since_ym: str) -> dict[str, Any]:
    res = {"dataset": "une_rt_m", "target": str(path.relative_to(STAGED)), "added": 0, "status": "ok"}
    url = (
        f"{EUROSTAT_BASE}/une_rt_m?format=JSON&lang=en&sex=T&age=TOTAL&unit=PC_ACT&s_adj=SA"
        f"&sinceTimePeriod={since_ym}&geo=RO&geo=BG&geo=PL&geo=CZ&geo=HU&geo=SK&geo=DE&geo=EA20"
    )
    rows = _parse_jsonstat(json.loads(_http_get(url).decode("utf-8")))
    if not rows:
        res["status"] = "empty"
        return res

    df = pd.read_csv(path, dtype={"month": str, "geo": str}, low_memory=False)
    df["month"] = df["month"].astype(str).str.strip()
    df["geo"] = df["geo"].astype(str).str.strip()
    existing_keys = set(zip(df["month"], df["geo"]))
    added_rows = []
    updated = 0
    for r in rows:
        m = str(r.get("time", "")).strip()
        g = str(r.get("geo", "")).strip()
        if not m or not g or len(m) != 7:
            continue
        if (m, g) in existing_keys:
            mask = (df["month"] == m) & (df["geo"] == g)
            if "UNE_RT_SA_TOTAL" in df.columns and df.loc[mask, "UNE_RT_SA_TOTAL"].isna().all():
                df.loc[mask, "UNE_RT_SA_TOTAL"] = round(r["value"], 2)
                updated += 1
        else:
            new_rec = {c: "" for c in df.columns}
            new_rec["month"] = m
            new_rec["geo"] = g
            if "UNE_RT_SA_TOTAL" in new_rec:
                new_rec["UNE_RT_SA_TOTAL"] = round(r["value"], 2)
            added_rows.append(new_rec)
            existing_keys.add((m, g))

    if added_rows or updated:
        if added_rows:
            df = pd.concat([df, pd.DataFrame(added_rows)], ignore_index=True)
        df = df.sort_values(["month", "geo"]).reset_index(drop=True)
        df.to_csv(path, index=False)
    res["added"] = len(added_rows)
    res["updated_nulls"] = updated
    return res


def refresh_eurostat_hicp(path: Path, since_ym: str) -> dict[str, Any]:
    res = {"dataset": "prc_hicp_manr", "target": str(path.relative_to(STAGED)), "added": 0, "status": "ok"}
    url = f"{EUROSTAT_BASE}/prc_hicp_manr?format=JSON&lang=en&coicop=CP00&geo=RO&sinceTimePeriod={since_ym}"
    rows = _parse_jsonstat(json.loads(_http_get(url).decode("utf-8")))
    if not rows:
        res["status"] = "empty"
        return res

    df = pd.read_csv(path, dtype={"month": str})
    df["month"] = df["month"].astype(str).str.strip()
    added = 0
    updated = 0
    for r in rows:
        m = str(r.get("time", "")).strip()
        if len(m) != 7:
            continue
        val = round(r["value"], 2)
        if m in set(df["month"]):
            mask = df["month"] == m
            if "hicp_yoy_pct" in df.columns and pd.to_numeric(df.loc[mask, "hicp_yoy_pct"], errors="coerce").isna().all():
                df.loc[mask, "hicp_yoy_pct"] = val
                if "sursa_hicp" in df.columns:
                    df.loc[mask, "sursa_hicp"] = "Eurostat prc_hicp_manr (auto)"
                updated += 1
        else:
            rec = {c: "" for c in df.columns}
            rec["month"] = m
            if "hicp_yoy_pct" in rec:
                rec["hicp_yoy_pct"] = val
            if "sursa_hicp" in rec:
                rec["sursa_hicp"] = "Eurostat prc_hicp_manr (auto)"
            df = pd.concat([df, pd.DataFrame([rec])], ignore_index=True)
            added += 1

    if added or updated:
        df = df.sort_values("month").reset_index(drop=True)
        df.to_csv(path, index=False)
    res["added"] = added
    res["updated_nulls"] = updated
    return res


def refresh_eurostat_lci(path: Path, since_q: str) -> dict[str, Any]:
    res = {"dataset": "lc_lci_r2_q", "target": str(path.relative_to(STAGED)), "added": 0, "status": "ok"}
    url = (
        f"{EUROSTAT_BASE}/lc_lci_r2_q?format=JSON&lang=en&s_adj=SCA&lcstruct=D1_D4_MD5"
        f"&nace_r2=B-S&unit=PCH_SM&sinceTimePeriod={since_q}"
        f"&geo=RO&geo=BG&geo=PL&geo=CZ&geo=HU&geo=DE&geo=EA20"
    )
    rows = _parse_jsonstat(json.loads(_http_get(url).decode("utf-8")))
    if not rows:
        res["status"] = "empty"
        return res

    df = pd.read_csv(path, dtype={"quarter": str, "geo": str}, low_memory=False)
    df["quarter"] = df["quarter"].astype(str).str.strip()
    df["geo"] = df["geo"].astype(str).str.strip()
    col = "LCI_B-S_D1_D4_MD5_PCH_SM_SCA"
    existing = set(zip(df["quarter"], df["geo"]))
    added = 0
    updated = 0
    new_rows = []
    for r in rows:
        q = str(r.get("time", "")).strip()
        g = str(r.get("geo", "")).strip()
        if not q or not g:
            continue
        if (q, g) in existing:
            mask = (df["quarter"] == q) & (df["geo"] == g)
            if col in df.columns and pd.to_numeric(df.loc[mask, col], errors="coerce").isna().all():
                df.loc[mask, col] = round(r["value"], 2)
                updated += 1
        else:
            rec = {c: "" for c in df.columns}
            rec["quarter"] = q
            rec["geo"] = g
            if col in rec:
                rec[col] = round(r["value"], 2)
            new_rows.append(rec)
            existing.add((q, g))

    if new_rows or updated:
        if new_rows:
            df = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)
        df = df.sort_values(["quarter", "geo"]).reset_index(drop=True)
        df.to_csv(path, index=False)
    res["added"] = len(new_rows)
    res["updated_nulls"] = updated
    return res


def refresh_ecb_series(path: Path, since_ym: str) -> dict[str, Any]:
    """Fetch EUR/RON & EURIBOR 3M monthly observations from ECB Data API."""
    res = {"dataset": "ecb_exr_fm", "target": str(path.relative_to(STAGED)), "added": 0, "updated_nulls": 0, "status": "ok"}
    series_map = {
        "EURRON": f"{ECB_BASE}/EXR/M.RON.EUR.SP00.A?startPeriod={since_ym}&format=csvdata",
        "EURIBOR_3M": f"{ECB_BASE}/FM/M.U2.EUR.RT.MM.EURIBOR3MD_.HSTA?startPeriod={since_ym}&format=csvdata",
    }
    updates: dict[str, dict[str, float]] = {}
    for col, url in series_map.items():
        text = _http_get(url).decode("utf-8", errors="replace")
        rdr = csv.DictReader(io.StringIO(text))
        for row in rdr:
            tp = str(row.get("TIME_PERIOD", "")).strip()
            ov = row.get("OBS_VALUE", "")
            if len(tp) == 7 and ov not in ("", None):
                updates.setdefault(tp, {})[col] = round(float(ov), 4)

    if not updates:
        res["status"] = "empty"
        return res

    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    lcol = df.columns[0]  # "Luna"
    df[lcol] = df[lcol].str.strip()
    idx_map = {m: i for i, m in enumerate(df[lcol])}
    added = 0
    updated = 0
    for m in sorted(updates.keys()):
        vals = updates[m]
        if m in idx_map:
            i = idx_map[m]
            for col, val in vals.items():
                if col in df.columns and df.at[i, col].strip() == "":
                    df.at[i, col] = str(val)
                    updated += 1
        else:
            rec = {c: "" for c in df.columns}
            rec[lcol] = m
            for col, val in vals.items():
                if col in rec:
                    rec[col] = str(val)
            df = pd.concat([df, pd.DataFrame([rec])], ignore_index=True)
            idx_map[m] = len(df) - 1
            added += 1

    if added or updated:
        df = df.sort_values(lcol).reset_index(drop=True)
        df.to_csv(path, index=False, encoding="utf-8-sig")
    res["added"] = added
    res["updated_nulls"] = updated
    return res


def inspect_freshness(today: dt.date) -> dict[str, Any]:
    """Summarize last available month/quarter for every key labor market series."""
    checks: dict[str, Any] = {}

    # 1. Eurostat unemployment (RO)
    p36 = STAGED / "date_suplimentare" / "36_lunar_cee_COMPLETAT.csv"
    df36 = pd.read_csv(p36, dtype={"month": str, "geo": str}, low_memory=False)
    last_u_bim = _last_nonnull_period(df36, "month", "UNE_RT_SA_TOTAL", geo_filter="RO")
    lag_u = _months_lag(last_u_bim, today)
    checks["u_bim_sa_ro"] = {"last_period": last_u_bim, "lag_months": lag_u, "needs_web_check": (lag_u or 99) > 2, "source": "Eurostat une_rt_m"}

    # 2. ANOFM registered unemployment
    pan = STAGED / "external" / "Somaj_inregistrat_lunar_RO.csv"
    dfan = pd.read_csv(pan, encoding="utf-8-sig", dtype={"period": str})
    last_an = _last_nonnull_period(dfan, "period", "rata_procente")
    lag_an = _months_lag(last_an, today)
    checks["u_anofm_ro"] = {"last_period": last_an, "lag_months": lag_an, "needs_web_check": (lag_an or 99) > 2, "source": "ANOFM / INS SOM101A"}

    # 3. INSSE Wages FOM106G
    pfom = STAGED / "external" / "FOM106G.csv"
    dffom = pd.read_csv(pfom, encoding="utf-8-sig")
    # Parse month names conservatively
    month_map = {
        "ianuarie": "01", "februarie": "02", "martie": "03", "aprilie": "04",
        "mai": "05", "iunie": "06", "iulie": "07", "august": "08",
        "septembrie": "09", "octombrie": "10", "noiembrie": "11", "decembrie": "12",
    }
    parsed_m = []
    for s in dffom["Luni"].astype(str):
        parts = s.lower().split()
        if len(parts) >= 3 and parts[1] in month_map and parts[2].isdigit():
            parsed_m.append(f"{parts[2]}-{month_map[parts[1]]}")
    last_w = max(parsed_m) if parsed_m else None
    lag_w = _months_lag(last_w, today)
    checks["w_net_insse_ro"] = {"last_period": last_w, "lag_months": lag_w, "needs_web_check": (lag_w or 99) > 2, "source": "INSSE FOM106G/FOM107G"}

    # 4. IPC / HICP
    pipc = STAGED / "date_ramase" / "13_Benchmarkuri_CNSP_CE_si_IPC" / "13_IPC_HICP_lunar_deflator_salarii_reale_RO_2000_2026.csv"
    dfipc = pd.read_csv(pipc, dtype={"month": str})
    last_ipc = _last_nonnull_period(dfipc, "month", "inflatie_ipc_12l_pct_panel")
    last_hicp = _last_nonnull_period(dfipc, "month", "hicp_yoy_pct")
    lag_ipc = _months_lag(last_ipc, today)
    checks["ipc_yoy_ro"] = {"last_period": last_ipc, "last_hicp_period": last_hicp, "lag_months": lag_ipc, "needs_web_check": (lag_ipc or 99) > 1, "source": "INSSE IPC / Eurostat prc_hicp_manr"}

    # 5. Markets (EURRON / EURIBOR)
    pmac = STAGED / "external" / "Date_macro_financiare.csv"
    dfmac = pd.read_csv(pmac, encoding="utf-8-sig", low_memory=False)
    lcol = dfmac.columns[0]
    last_fx = _last_nonnull_period(dfmac, lcol, "EURRON")
    lag_fx = _months_lag(last_fx, today)
    checks["eurron_ecb"] = {"last_period": last_fx, "lag_months": lag_fx, "needs_web_check": (lag_fx or 99) > 1, "source": "ECB EXR API / BNR"}

    # 6. BCR PMI
    ppmi = STAGED / "date_ramase" / "08_BCR_PMI" / "08_BCR_PMI_public_headline_si_subindici_2023_2026.csv"
    dfpmi = pd.read_csv(ppmi, dtype={"month": str})
    last_pmi = _last_nonnull_period(dfpmi, "month", "bcr_pmi_headline_sa")
    lag_pmi = _months_lag(last_pmi, today)
    checks["bcr_pmi_ro"] = {"last_period": last_pmi, "lag_months": lag_pmi, "needs_web_check": (lag_pmi or 99) > 1, "source": "S&P Global / BCR Romania PMI"}

    # 7. Quarterly CEE panel (LCI)
    pq = STAGED / "external" / "panel_trimestrial_cee.csv"
    dfq = pd.read_csv(pq, dtype={"quarter": str, "geo": str}, low_memory=False)
    last_lci = _last_nonnull_period(dfq, "quarter", "LCI_B-S_D1_D4_MD5_PCH_SM_SCA", geo_filter="RO")
    checks["cee_lci_q_ro"] = {"last_period": last_lci, "lag_months": None, "needs_web_check": False, "source": "Eurostat lc_lci_r2_q"}

    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description="Refresh live sources for RO-LaborCast 12-24M.")
    parser.add_argument("--offline", action="store_true", help="Skip live HTTP API calls (local sync + freshness audit only).")
    args = parser.parse_args()

    today = dt.date.today()
    PROC.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "as_of_date": today.isoformat(),
        "run_timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "offline_mode": bool(args.offline),
        "local_sync": sync_local_sources(),
        "api_updates": [],
    }

    if not args.offline:
        p36 = STAGED / "date_suplimentare" / "36_lunar_cee_COMPLETAT.csv"
        pipc = STAGED / "date_ramase" / "13_Benchmarkuri_CNSP_CE_si_IPC" / "13_IPC_HICP_lunar_deflator_salarii_reale_RO_2000_2026.csv"
        pq = STAGED / "external" / "panel_trimestrial_cee.csv"
        pmac = STAGED / "external" / "Date_macro_financiare.csv"

        for fn, fargs in [
            (refresh_eurostat_une_rt_m, (p36, "2026-06")),
            (refresh_eurostat_hicp, (pipc, "2026-06")),
            (refresh_eurostat_lci, (pq, "2026-Q1")),
            (refresh_ecb_series, (pmac, "2026-06")),
        ]:
            try:
                report["api_updates"].append(fn(*fargs))
            except Exception as exc:
                report["api_updates"].append({"dataset": fn.__name__, "status": "error", "detail": str(exc)})

    report["series_freshness"] = inspect_freshness(today)
    report["needs_web_check"] = [k for k, v in report["series_freshness"].items() if v.get("needs_web_check")]

    OUT_FRESHNESS.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved freshness report: {OUT_FRESHNESS}")
    for k, v in report["series_freshness"].items():
        flag = " [NEEDS WEB CHECK]" if v.get("needs_web_check") else ""
        print(f"  - {k}: last={v.get('last_period')} ({v.get('source')}){flag}")
    if report["api_updates"]:
        print("API updates:")
        for u in report["api_updates"]:
            print(f"  - {u.get('dataset')}: status={u.get('status')} added={u.get('added', 0)} updated_nulls={u.get('updated_nulls', 0)}")


if __name__ == "__main__":
    main()
