import json
import os
from pathlib import Path
import pyrfume as pyr

import pandas as pd


RAW_DIR = Path("data/raw")


def print_header(title: str):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def safe_read_csv(path: Path, nrows: int = 10):
    if not path.exists():
        print(f"[MISSING] {path} not found. Please place it under data/raw/")
        return
    try:
        df = pd.read_csv(path)
        print(df.head(nrows).to_string(index=False))
        print(f"\n[INFO] Rows: {len(df):,}, Columns: {len(df.columns)} -> {list(df.columns)[:12]}...")
    except Exception as e:
        print(f"[ERROR] Failed reading {path}: {e}")


def safe_read_json_lines_or_array(path: Path, nrows: int = 10):
    if not path.exists():
        print(f"[MISSING] {path} not found. Please place it under data/raw/")
        return
    try:
        # Try JSON array first
        with open(path, "r", encoding="utf-8") as f:
            content = f.read().strip()
            if content.startswith("["):
                data = json.loads(content)
            else:
                # Fallback: JSON Lines
                data = [json.loads(line) for line in content.splitlines() if line.strip()]

        # Normalize to DataFrame if list of dicts
        if isinstance(data, list) and (len(data) == 0 or isinstance(data[0], dict)):
            df = pd.DataFrame(data)
            print(df.head(nrows).to_string(index=False))
            print(f"\n[INFO] Records: {len(df):,}, Columns: {len(df.columns)} -> {list(df.columns)[:12]}...")
        else:
            # Not a list of dicts; just show a preview length and first item
            print(f"[INFO] JSON loaded. Type: {type(data).__name__}")
            try:
                preview = data[:nrows]
            except Exception:
                preview = data
            print(preview if isinstance(preview, (list, dict)) else str(preview)[:1000])
    except Exception as e:
        print(f"[ERROR] Failed reading {path}: {e}")


def load_pyrfume_data(source: str, nrows: int = 10):
    try:
        df = pyr.load_data(source)
        if df is not None and not df.empty:
            print(df.head(nrows).to_string(index=False))
            print(f"\n[INFO] Rows: {len(df):,}, Columns: {len(df.columns)} -> {list(df.columns)[:12]}...")
        else:
            print(f"[WARNING] pyrfume.load_data('{source}') returned empty or None")
    except Exception as e:
        print(f"[ERROR] Failed loading from pyrfume '{source}': {e}")


def main():
    print_header("Milestone 0: Verify raw data availability and preview first 10 rows")
    print(f"Working directory: {os.getcwd()}")
    print(f"Expecting raw files under: {RAW_DIR.resolve()}")

    # Check pyrfume package data sources
    print_header("pyrfume package data sources")
    print("Checking pyrfume fragrances...")
    load_pyrfume_data("fragrances/fragrances.csv", nrows=10)
    
    print("\nChecking pyrfume molecules...")
    load_pyrfume_data("molecules/molecules.csv", nrows=10)
    
    print("\nChecking leffingwell odor data...")
    load_pyrfume_data("leffingwell/leffingwell_odor_data.csv", nrows=10)

    # 1) fragrantica_perfumes.csv (CSV file - not in pyrfume)
    print_header("fragrantica_perfumes.csv (CSV - from Fragrantica dataset)")
    safe_read_csv(RAW_DIR / "fragrantica_perfumes.csv", nrows=10)

    # 2) fragrantica_user_collections.csv
    print_header("fragrantica_user_collections.csv (CSV - from Fragrantica dataset)")
    safe_read_csv(RAW_DIR / "fragrantica_user_collections.csv", nrows=10)

    print("\nDone. Using pyrfume package for fragrance/molecule data.")
    print("Fragrantica CSV files (if present) will be used as primary source for perfumes.")


if __name__ == "__main__":
    main()


