#!/usr/bin/env python3
"""
Stage all raw sources into ro_laborcast/data/raw_staged/ so the pipeline is 100%
self-contained and reproducible (no dependency on /tmp).
"""
import csv
import hashlib
import os
import re
import shutil
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # ro_laborcast/
PROJECT_ROOT = ROOT.parent
STAGED = ROOT / "data" / "raw_staged"
OUT_SUPL = STAGED / "date_suplimentare"
OUT_RAMASE = STAGED / "date_ramase"
OUT_EXT = STAGED / "external"

SUPL_XLSX = Path("/tmp/piata_muncii_inspect/RO_LaborCast_date_suplimentare.xlsx")
RAMASE_DIR = PROJECT_ROOT / "date_ramase_completare_2026-12-27"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_")


def extract_xlsx_sheets(xlsx_path: Path, out_dir: Path) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(xlsx_path) as z:
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        sst = []
        if "xl/sharedStrings.xml" in z.namelist():
            sr = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in sr.findall(".//m:si", ns):
                sst.append("".join(t.text or "" for t in si.findall(".//m:t", ns)))
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        rmap = {r.attrib["Id"]: r.attrib["Target"] for r in rels}

        def cell_val(c):
            t = c.attrib.get("t", "")
            if t == "inlineStr":
                return "".join(x.text or "" for x in c.findall(".//m:t", ns))
            v = c.find("m:v", ns)
            if v is None or v.text is None:
                return ""
            if t == "s":
                return sst[int(v.text)]
            return v.text

        def col_idx(ref: str) -> int:
            letters = "".join(ch for ch in ref if ch.isalpha())
            idx = 0
            for ch in letters:
                idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
            return idx - 1

        for s in wb.findall(".//m:sheet", ns):
            sname = s.attrib["name"]
            rid = s.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
            tgt = rmap[rid].lstrip("/")
            if not tgt.startswith("xl/"):
                tgt = "xl/" + tgt
            wr = ET.fromstring(z.read(tgt))
            row_elems = wr.findall(".//m:row", ns)
            parsed_rows = []
            max_cols = 0
            for r_el in row_elems:
                cells = {}
                for c in r_el.findall("m:c", ns):
                    ref = c.attrib.get("r", "")
                    if not ref:
                        continue
                    ci = col_idx(ref)
                    cells[ci] = cell_val(c)
                    if ci + 1 > max_cols:
                        max_cols = ci + 1
                parsed_rows.append(cells)

            csv_path = out_dir / f"{safe_name(sname)}.csv"
            with open(csv_path, "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                for cells in parsed_rows:
                    w.writerow([cells.get(ci, "") for ci in range(max_cols)])
            records.append({
                "group": "date_suplimentare",
                "file": csv_path.name,
                "relpath": str(csv_path.relative_to(STAGED)),
                "rows_total": len(parsed_rows),
                "cols": max_cols,
                "bytes": csv_path.stat().st_size,
                "sha256": sha256_file(csv_path),
            })
    return records


def copy_date_ramase(src_dir: Path, out_dir: Path) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for p in sorted(src_dir.rglob("*.csv")):
        rel = p.relative_to(src_dir)
        dest = out_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
        with open(dest, encoding="utf-8", errors="replace") as f:
            n_rows = sum(1 for _ in f)
        records.append({
            "group": "date_ramase",
            "file": p.name,
            "relpath": str(dest.relative_to(STAGED)),
            "rows_total": n_rows,
            "cols": "",
            "bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
        })
    return records


def inventory_external(ext_dir: Path) -> list[dict]:
    records = []
    for p in sorted(ext_dir.glob("*.csv")):
        with open(p, encoding="utf-8", errors="replace") as f:
            n_rows = sum(1 for _ in f)
        records.append({
            "group": "external",
            "file": p.name,
            "relpath": str(p.relative_to(STAGED)),
            "rows_total": n_rows,
            "cols": "",
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        })
    return records


def main():
    manifest = []
    if not SUPL_XLSX.exists():
        raise FileNotFoundError(f"Missing {SUPL_XLSX}")
    print(f"Extracting sheets from {SUPL_XLSX} ...")
    manifest.extend(extract_xlsx_sheets(SUPL_XLSX, OUT_SUPL))
    print(f"  Extracted {sum(1 for r in manifest if r['group']=='date_suplimentare')} sheets")

    print(f"Copying CSVs from {RAMASE_DIR} ...")
    manifest.extend(copy_date_ramase(RAMASE_DIR, OUT_RAMASE))
    print(f"  Copied {sum(1 for r in manifest if r['group']=='date_ramase')} CSVs")

    print(f"Inventorying external CSVs in {OUT_EXT} ...")
    ext_recs = inventory_external(OUT_EXT)
    manifest.extend(ext_recs)
    print(f"  Found {len(ext_recs)} external CSVs")

    mpath = STAGED / "MANIFEST_SHA256.csv"
    with open(mpath, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["group", "file", "relpath", "rows_total", "cols", "bytes", "sha256"])
        w.writeheader()
        w.writerows(manifest)
    print(f"Wrote {mpath} ({len(manifest)} total entries)")


if __name__ == "__main__":
    main()
