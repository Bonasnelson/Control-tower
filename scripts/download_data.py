"""Download the raw public datasets into data/raw/.

    python scripts/download_data.py            # Philadelphia + Chicago
    python scripts/download_data.py --city philadelphia
    python scripts/download_data.py --elliptic  # Elliptic, from the public PyG mirror

Philadelphia: City Payments FY2017 (OpenDataPhilly / Carto), 238,894 rows.
Chicago: City of Chicago "Payments" (Socrata s4vu-giwb), rows with a department.
Elliptic: the three Kaggle CSVs ("ellipticco/elliptic-data-set") are also served without a login
by PyTorch Geometric (``torch_geometric.datasets.EllipticBitcoinDataset``) at
https://data.pyg.org/datasets/elliptic. ``--elliptic`` downloads and unzips them into
data/elliptic/ and checks 203,769 transactions over 49 time steps.
"""
from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
PHILA_COLS = ("fy,fm,check_date,document_no,dept,department_title,char_,character_title,sub_obj,"
              "sub_obj_title,vendor_name,doc_ref_no_prefix,doc_ref_no_prefix_definition,"
              "contract_number,contract_description,transaction_amount")
SOURCES = {
    "philadelphia": (
        "philadelphia_city_payments_fy2017.csv",
        "https://phl.carto.com/api/v2/sql",
        {"q": f"SELECT {PHILA_COLS} FROM city_payments_fy2017", "format": "csv"},
    ),
    "chicago": (
        "chicago_payments.csv",
        "https://data.cityofchicago.org/resource/s4vu-giwb.csv",
        {"$where": "department_name IS NOT NULL", "$limit": "1000000"},
    ),
}


def download(city: str, force: bool = False) -> Path:
    name, url, params = SOURCES[city]
    out = ROOT / "data" / "raw" / name
    if out.exists() and not force:
        print(f"[skip] {out} exists")
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"[get ] {city} -> {out}")
    with requests.get(url, params=params, stream=True, timeout=600) as r:
        r.raise_for_status()
        tmp = out.with_suffix(".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        tmp.replace(out)
    with open(out, encoding="utf-8") as f:
        rows = sum(1 for _ in f) - 1
    print(f"[done] {rows:,} rows")
    return out


ELLIPTIC_URL = "https://data.pyg.org/datasets/elliptic"
ELLIPTIC_FILES = ("elliptic_txs_features.csv", "elliptic_txs_classes.csv", "elliptic_txs_edgelist.csv")
ELLIPTIC_TX, ELLIPTIC_STEPS = 203_769, 49


def download_elliptic(force: bool = False) -> Path:
    out_dir = ROOT / "data" / "elliptic"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ELLIPTIC_FILES:
        out = out_dir / name
        if out.exists() and not force:
            print(f"[skip] {out} exists")
            continue
        url = f"{ELLIPTIC_URL}/{name}.zip"
        print(f"[get ] {url}", flush=True)
        r = requests.get(url, timeout=1200)
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            member = next(m for m in z.namelist() if m.endswith(name))
            tmp = out.with_suffix(".part")
            tmp.write_bytes(z.read(member))
            tmp.replace(out)
    import pandas as pd  # local import: only needed for the check
    feat = pd.read_csv(out_dir / ELLIPTIC_FILES[0], header=None, usecols=[0, 1])
    n_tx, n_steps = len(feat), feat[1].nunique()
    print(f"[done] {n_tx:,} transactions, {n_steps} time steps")
    if (n_tx, n_steps) != (ELLIPTIC_TX, ELLIPTIC_STEPS):
        raise SystemExit(f"unexpected Elliptic size: {n_tx} rows / {n_steps} steps "
                         f"(expected {ELLIPTIC_TX} / {ELLIPTIC_STEPS})")
    return out_dir


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", choices=list(SOURCES), nargs="*", default=list(SOURCES))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--elliptic", action="store_true", help="download Elliptic (PyG mirror) instead of the cities")
    a = ap.parse_args()
    if a.elliptic:
        download_elliptic(a.force)
        raise SystemExit(0)
    for c in a.city:
        download(c, a.force)
