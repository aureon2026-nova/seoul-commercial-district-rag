from __future__ import annotations

import zipfile

import pandas as pd

from src.config import SETTINGS

KEYS = ["기준_년분기_코드", "행정동_코드", "서비스_업종_코드"]


def _read_zip_csv(path):
    with zipfile.ZipFile(path) as archive:
        names = [n for n in archive.namelist() if n.lower().endswith(".csv")]
        if len(names) != 1:
            raise ValueError(f"Expected one CSV in {path}, found {len(names)}")
        with archive.open(names[0]) as raw:
            frame = pd.read_csv(raw, encoding="cp949", dtype={k: "string" for k in KEYS})
    for col in KEYS:
        if col not in frame:
            raise ValueError(f"Required key column missing: {col}")
        frame[col] = frame[col].astype("string")
    return frame


def load_sources():
    sales = _read_zip_csv(SETTINGS.path("sales_zip"))
    stores = _read_zip_csv(SETTINGS.path("stores_zip"))
    return sales, stores
