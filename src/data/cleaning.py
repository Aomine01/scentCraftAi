import re
import unicodedata
from typing import List, Dict, Tuple

import numpy as np
import pandas as pd


# Python re doesn't support \p{P} - use alternative pattern
_punct_re = re.compile(r"[^\w\s]", flags=re.UNICODE)


def normalize_text(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFC", s)
    s = s.strip().lower()
    # remove most punctuation/symbols except ampersands and slashes that can separate
    s = re.sub(r"[\t\n\r]", " ", s)
    s = re.sub(r"[\u2018\u2019\u201C\u201D]", "'", s)
    s = re.sub(r"[^a-z0-9\s&/+-]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def split_list_field(val: str) -> List[str]:
    if not isinstance(val, str) or not val:
        return []
    # Try JSON-ish lists first
    v = val.strip()
    if v.startswith("[") and v.endswith("]"):
        # remove quotes and split by comma
        try:
            arr = pd.read_json(pd.io.common.StringIO(v), typ="series").tolist()
            return [normalize_text(x) for x in arr if isinstance(x, str) and normalize_text(x)]
        except Exception:
            pass
    # Fallback: comma-separated
    parts = [normalize_text(x) for x in v.split(",")]
    return [p for p in parts if p]


def split_accords_field(val: str) -> List[str]:
    # accords may arrive as a JSON mapping or list; normalize to flat list of strings
    if not isinstance(val, str) or not val:
        return []
    v = val.strip()
    # Try JSON object
    try:
        obj = pd.read_json(pd.io.common.StringIO(v), typ="series")
        if isinstance(obj, pd.Series):
            keys = list(obj.index)
            return [normalize_text(k) for k in keys if normalize_text(k)]
    except Exception:
        pass
    # Try JSON array
    try:
        ser = pd.read_json(pd.io.common.StringIO(v), typ="series")
        if isinstance(ser, pd.Series):
            return [normalize_text(x) for x in ser.tolist() if isinstance(x, str) and normalize_text(x)]
    except Exception:
        pass
    # Fallback: comma-separated
    return split_list_field(v)


def apply_synonyms(items: List[str], synonym_map: Dict[str, str]) -> List[str]:
    mapped = [synonym_map.get(x, x) for x in items]
    # deduplicate while preserving order
    seen = set()
    out: List[str] = []
    for x in mapped:
        if x and x not in seen:
            seen.add(x)
            out.append(x)
    return out


def infer_gender_tag(row: pd.Series) -> str:
    male = row.get("user_votes_male", np.nan)
    female = row.get("user_votes_female", np.nan)
    try:
        m = float(male) if pd.notna(male) else 0.0
        f = float(female) if pd.notna(female) else 0.0
    except Exception:
        m, f = 0.0, 0.0
    total = m + f
    if total <= 0:
        return "U"
    if m / total >= 0.7:
        return "M"
    if f / total >= 0.7:
        return "F"
    return "U"


def load_synonym_map(path: str) -> Dict[str, str]:
    df = pd.read_csv(path)
    df["from"] = df["from"].astype(str).map(normalize_text)
    df["to"] = df["to"].astype(str).map(normalize_text)
    return dict(zip(df["from"], df["to"]))


def clean_perfumes(df: pd.DataFrame, synonym_map: Dict[str, str]) -> pd.DataFrame:
    df = df.copy()
    # Normalize key fields
    for col in ["brand", "name"]:
        if col in df.columns:
            df[col] = df[col].astype(str).map(normalize_text)
    if "launch_year" in df.columns:
        df["launch_year"] = pd.to_numeric(df["launch_year"], errors="coerce").astype("Int64")
    # Drop duplicates
    subset = [c for c in ["brand", "name", "launch_year"] if c in df.columns]
    if subset:
        df = df.drop_duplicates(subset=subset).reset_index(drop=True)
    # Split notes & accords
    if "notes" in df.columns:
        df["notes_list"] = df["notes"].apply(split_list_field)
        df["notes_list"] = df["notes_list"].apply(lambda xs: apply_synonyms(xs, synonym_map))
    if "accords" in df.columns:
        df["accords_list"] = df["accords"].apply(split_accords_field)
    # Gender inference
    df["gender_tag"] = df.apply(infer_gender_tag, axis=1)
    return df


