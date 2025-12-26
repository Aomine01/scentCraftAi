"""
Combine Fragrantica perfume data with pyrfume molecular data for enhanced features.
"""
import sys
from pathlib import Path
from typing import Dict, List, Any
import pickle

import numpy as np
import pandas as pd
import pyrfume as pyr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.cleaning import load_synonym_map, clean_perfumes

RAW_DIR = PROJECT_ROOT / "data/raw"
MODEL_DIR = PROJECT_ROOT / "model"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

PERFUMES_CSV = PROJECT_ROOT / "fra_cleaned.csv"
COMBINED_OUTPUT = PROJECT_ROOT / "data/combined_perfumes.csv"
ENHANCED_VECTORS_PATH = MODEL_DIR / "perfume_vectors_enhanced.pkl"


def load_fragrantica_data() -> pd.DataFrame:
    """Load Fragrantica perfume data."""
    if not PERFUMES_CSV.exists():
        raise FileNotFoundError(f"Fragrantica data not found at {PERFUMES_CSV}")
    
    for encoding in ["utf-8", "latin-1", "cp1252", "iso-8859-1"]:
        try:
            df = pd.read_csv(PERFUMES_CSV, sep=";", encoding=encoding)
            print(f"Loaded Fragrantica data with {encoding} encoding: {len(df)} perfumes")
            return df
        except UnicodeDecodeError:
            continue
    
    raise ValueError("Could not decode Fragrantica CSV file")


def load_pyrfume_data() -> Dict[str, pd.DataFrame]:
    """Load pyrfume molecular data."""
    data = {}
    
    # Load molecules
    try:
        molecules_df = pyr.load_data("molecules/molecules.csv")
        if molecules_df is not None and not molecules_df.empty:
            data["molecules"] = molecules_df
            print(f"Loaded {len(molecules_df)} molecules from pyrfume")
    except Exception as e:
        print(f"Could not load molecules: {e}")
    
    # Load fragrances (if available locally)
    try:
        fragrances_df = pyr.load_data("fragrances/fragrances.csv")
        if fragrances_df is not None and not fragrances_df.empty:
            data["fragrances"] = fragrances_df
            print(f"Loaded {len(fragrances_df)} fragrances from pyrfume")
    except Exception as e:
        print(f"Could not load fragrances: {e}")
    
    # Try loading from local files if remote fails
    if "fragrances" not in data:
        candidates = [
            RAW_DIR / "pyrfume_fragrances.csv",
            RAW_DIR / "fragrances.csv",
        ]
        for p in candidates:
            if p.exists():
                try:
                    data["fragrances"] = pd.read_csv(p)
                    print(f"Loaded {len(data['fragrances'])} fragrances from {p}")
                    break
                except Exception as e:
                    print(f"Could not load {p}: {e}")
    
    return data


def match_perfumes_by_name(fragrantica_df: pd.DataFrame, pyrfume_fragrances: pd.DataFrame) -> pd.DataFrame:
    """Match Fragrantica perfumes with pyrfume fragrances by name/brand."""
    # Normalize names for matching
    def normalize_name(s):
        if pd.isna(s):
            return ""
        return str(s).lower().strip().replace("-", " ").replace("_", " ")
    
    fragrantica_df["name_normalized"] = fragrantica_df.get("Perfume", fragrantica_df.get("name", "")).apply(normalize_name)
    fragrantica_df["brand_normalized"] = fragrantica_df.get("Brand", fragrantica_df.get("brand", "")).apply(normalize_name)
    
    if "fragrances" in pyrfume_fragrances.columns:
        pyrfume_fragrances["name_normalized"] = pyrfume_fragrances["fragrances"].apply(normalize_name)
    elif "Name" in pyrfume_fragrances.columns:
        pyrfume_fragrances["name_normalized"] = pyrfume_fragrances["Name"].apply(normalize_name)
    
    # Merge on normalized name
    merged = fragrantica_df.merge(
        pyrfume_fragrances,
        left_on="name_normalized",
        right_on="name_normalized",
        how="left",
        suffixes=("_fragrantica", "_pyrfume")
    )
    
    print(f"Matched {merged['name_normalized'].notna().sum()} perfumes with pyrfume data")
    return merged


def extract_molecular_features(perfume_row: pd.Series, molecules_df: pd.DataFrame) -> Dict[str, Any]:
    """Extract molecular features for a perfume."""
    features = {
        "avg_molecular_weight": np.nan,
        "num_molecules": 0,
        "unique_smiles": [],
    }
    
    # If perfume has CAS numbers or molecule IDs, look them up
    cas_cols = [c for c in perfume_row.index if "cas" in c.lower() or "molecule" in c.lower()]
    
    if cas_cols and molecules_df is not None:
        cas_values = []
        for col in cas_cols:
            val = perfume_row.get(col)
            if pd.notna(val):
                cas_values.append(str(val))
        
        if cas_values:
            # Match by CAS number
            matched = molecules_df[molecules_df.get("CAS", "").isin(cas_values)]
            if not matched.empty:
                features["num_molecules"] = len(matched)
                if "MolecularWeight" in matched.columns:
                    features["avg_molecular_weight"] = matched["MolecularWeight"].mean()
                if "IsomericSMILES" in matched.columns:
                    features["unique_smiles"] = matched["IsomericSMILES"].dropna().unique().tolist()
    
    return features


def enhance_perfume_vectors(
    perfume_vectors: Dict[str, np.ndarray],
    fragrantica_df: pd.DataFrame,
    pyrfume_data: Dict[str, pd.DataFrame],
) -> Dict[str, np.ndarray]:
    """Enhance perfume vectors with molecular features."""
    molecules_df = pyrfume_data.get("molecules")
    
    enhanced_vectors = {}
    
    for pid, vec in perfume_vectors.items():
        # Extract index from perfume ID (format: "p:123")
        try:
            idx = int(pid.split(":")[1])
            if idx < len(fragrantica_df):
                perfume_row = fragrantica_df.iloc[idx]
                
                # Get molecular features
                mol_features = extract_molecular_features(perfume_row, molecules_df)
                
                # Create additional features from molecular data
                additional_features = np.array([
                    mol_features["avg_molecular_weight"] if not np.isnan(mol_features["avg_molecular_weight"]) else 0.0,
                    float(mol_features["num_molecules"]),
                ], dtype=np.float32)
                
                # Normalize molecular weight (typical range: 50-500)
                if additional_features[0] > 0:
                    additional_features[0] = (additional_features[0] - 50) / 450.0  # Normalize to 0-1
                
                # Normalize number of molecules (typical range: 0-100)
                additional_features[1] = min(additional_features[1] / 100.0, 1.0)
                
                # Pad to 8 features for molecular enrichment
                if len(additional_features) < 8:
                    additional_features = np.pad(additional_features, (0, 8 - len(additional_features)))
                else:
                    additional_features = additional_features[:8]
                
                # Combine: original 64-D + 8-D molecular = 72-D
                enhanced_vec = np.concatenate([vec, additional_features])
                enhanced_vectors[pid] = enhanced_vec.astype(np.float32)
            else:
                # Keep original if no match
                enhanced_vectors[pid] = vec
        except Exception as e:
            print(f"Error enhancing {pid}: {e}, keeping original vector")
            enhanced_vectors[pid] = vec
    
    return enhanced_vectors


def main():
    print("=" * 80)
    print("Combining Fragrantica and pyrfume datasets")
    print("=" * 80)
    
    # Load Fragrantica data
    print("\n1. Loading Fragrantica data...")
    fragrantica_df = load_fragrantica_data()
    
    # Load pyrfume data
    print("\n2. Loading pyrfume data...")
    pyrfume_data = load_pyrfume_data()
    
    # Match perfumes
    print("\n3. Matching perfumes...")
    if "fragrances" in pyrfume_data:
        combined_df = match_perfumes_by_name(fragrantica_df, pyrfume_data["fragrances"])
    else:
        combined_df = fragrantica_df
        print("No pyrfume fragrances available, using Fragrantica data only")
    
    # Save combined dataset
    print("\n4. Saving combined dataset...")
    combined_df.to_csv(COMBINED_OUTPUT, index=False, encoding="utf-8")
    print(f"Saved combined dataset to {COMBINED_OUTPUT}")
    
    # Enhance perfume vectors with molecular features
    print("\n5. Enhancing perfume vectors with molecular features...")
    with open(MODEL_DIR / "perfume_vectors.pkl", "rb") as f:
        perfume_vectors = pickle.load(f)
    
    enhanced_vectors = enhance_perfume_vectors(perfume_vectors, fragrantica_df, pyrfume_data)
    
    # Save enhanced vectors
    with open(ENHANCED_VECTORS_PATH, "wb") as f:
        pickle.dump(enhanced_vectors, f)
    
    print(f"Saved enhanced perfume vectors to {ENHANCED_VECTORS_PATH}")
    print(f"Original vector dimension: 64-D")
    print(f"Enhanced vector dimension: {list(enhanced_vectors.values())[0].shape[0]}-D")
    
    print("\n" + "=" * 80)
    print("Dataset combination complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()






