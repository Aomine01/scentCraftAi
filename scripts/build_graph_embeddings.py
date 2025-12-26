import pickle
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np
import pandas as pd
from node2vec import Node2Vec
import pyrfume as pyr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.cleaning import load_synonym_map, clean_perfumes
RAW_DIR = PROJECT_ROOT / "data/raw"
MODEL_DIR = PROJECT_ROOT / "model"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

SYN_PATH = PROJECT_ROOT / "data/synonym_map.csv"
NOTE2VEC_PATH = MODEL_DIR / "note2vec.pkl"
PERFUME_VEC_PATH = MODEL_DIR / "perfume_vectors.pkl"


def load_raw_perfumes() -> pd.DataFrame:
    # Check for cleaned Fragrantica file first (fra_cleaned.csv in project root)
    cleaned_path = PROJECT_ROOT / "fra_cleaned.csv"
    if cleaned_path.exists():
        print(f"Found fra_cleaned.csv with Fragrantica data")
        # Try different encodings
        for encoding in ["utf-8", "latin-1", "cp1252", "iso-8859-1"]:
            try:
                df = pd.read_csv(cleaned_path, sep=";", encoding=encoding)
                print(f"Successfully loaded with {encoding} encoding")
                break
            except UnicodeDecodeError:
                continue
        else:
            raise ValueError("Could not decode CSV file with any encoding")
        # Map columns to expected format
        # Combine Top, Middle, Base into notes
        df["notes"] = df.apply(
            lambda row: ", ".join(
                filter(
                    pd.notna,
                    [
                        str(row.get("Top", "")),
                        str(row.get("Middle", "")),
                        str(row.get("Base", "")),
                    ],
                )
            ),
            axis=1,
        )
        # Combine mainaccord1-5 into accords
        accord_cols = [f"mainaccord{i}" for i in range(1, 6)]
        df["accords"] = df.apply(
            lambda row: ", ".join(
                filter(
                    pd.notna,
                    [str(row.get(col, "")) for col in accord_cols if pd.notna(row.get(col, ""))],
                )
            ),
            axis=1,
        )
        # Rename columns to match expected format
        df = df.rename(
            columns={
                "Perfume": "name",
                "Brand": "brand",
                "Year": "launch_year",
                "Gender": "gender",
            }
        )
        # Add dummy user_votes columns if missing (for gender inference)
        if "user_votes_male" not in df.columns:
            df["user_votes_male"] = 0
        if "user_votes_female" not in df.columns:
            df["user_votes_female"] = 0
        print(f"Loaded {len(df)} perfumes from fra_cleaned.csv")
        return df
    
    # Try pyrfume package
    try:
        fragrances_df = pyr.load_data("fragrances/fragrances.csv")
        if fragrances_df is not None and not fragrances_df.empty:
            print(f"Loaded {len(fragrances_df)} fragrances from pyrfume")
    except Exception as e:
        print(f"Could not load from pyrfume: {e}, trying CSV files...")
        fragrances_df = None
    
    # Fallback to CSV files in data/raw
    candidates = [
        RAW_DIR / "fragrantica_perfumes.csv",
        RAW_DIR / "perfumes.csv",
        RAW_DIR / "fragrantica_perfumes_merged.csv",
    ]
    for p in candidates:
        if p.exists():
            csv_df = pd.read_csv(p)
            print(f"Using Fragrantica CSV as primary data source")
            return csv_df
    
    # If pyrfume loaded but no CSV, use pyrfume
    if fragrances_df is not None and not fragrances_df.empty:
        return fragrances_df
    
    raise FileNotFoundError("Could not find perfumes data. Please ensure fra_cleaned.csv exists or pyrfume is installed.")


def build_bipartite(df: pd.DataFrame) -> Tuple[nx.Graph, Dict[str, List[str]]]:
    # Bipartite: perfume nodes (p:ID) — note nodes (n:note) — and odour descriptors (d:accord)
    G = nx.Graph()
    perfume_to_notes: Dict[str, List[str]] = {}
    for idx, row in df.iterrows():
        pid = f"p:{idx}"
        G.add_node(pid, type="perfume")
        notes = row.get("notes_list", []) or []
        accords = row.get("accords_list", []) or []
        # Merge notes + accords as features for vectorization, but keep tags for future use
        all_notes = [f"note:{n}" for n in notes]
        all_desc = [f"desc:{a}" for a in accords]
        perfume_to_notes[pid] = [n.replace("note:", "") for n in all_notes]
        for n in all_notes:
            G.add_node(n, type="note")
            G.add_edge(pid, n)
        for a in all_desc:
            G.add_node(a, type="descriptor")
            G.add_edge(pid, a)
    return G, perfume_to_notes


def project_note_graph(G: nx.Graph) -> nx.Graph:
    # Build homogeneous note-note graph via co-occurrence in perfumes
    note_nodes = [n for n, d in G.nodes(data=True) if d.get("type") == "note"]
    perfumes = [n for n, d in G.nodes(data=True) if d.get("type") == "perfume"]
    H = nx.Graph()
    H.add_nodes_from(note_nodes)
    # For efficiency, gather perfume -> notes mapping from G
    for p in perfumes:
        linked = [n for n in G.neighbors(p) if G.nodes[n].get("type") == "note"]
        for i in range(len(linked)):
            for j in range(i + 1, len(linked)):
                u, v = linked[i], linked[j]
                if H.has_edge(u, v):
                    H[u][v]["weight"] += 1.0
                else:
                    H.add_edge(u, v, weight=1.0)
    return H


def train_node2vec(H: nx.Graph, dimensions: int = 64, walk_length: int = 10, window: int = 5, workers: int = 2):
    n2v = Node2Vec(H, dimensions=dimensions, walk_length=walk_length, num_walks=20, workers=workers, weight_key="weight")
    model = n2v.fit(window=window, min_count=1, batch_words=1024)
    return model


def top_k_notes_per_perfume(perfume_to_notes: Dict[str, List[str]], k: int = 10) -> Dict[str, List[str]]:
    # Already limited by list order; just cap to k
    return {p: (ns[:k] if len(ns) > k else ns) for p, ns in perfume_to_notes.items()}


def compute_perfume_vectors(model, perfume_to_notes_topk: Dict[str, List[str]], dimensions: int = 64) -> Dict[str, np.ndarray]:
    vectors: Dict[str, np.ndarray] = {}
    for pid, notes in perfume_to_notes_topk.items():
        emb_list = []
        for n in notes:
            key = f"note:{n}"
            if key in model.wv:
                emb_list.append(model.wv[key])
        if emb_list:
            vec = np.mean(emb_list, axis=0)
        else:
            vec = np.zeros(dimensions, dtype=np.float32)
        vectors[pid] = vec.astype(np.float32)
    return vectors


def main():
    syn = load_synonym_map(str(SYN_PATH))
    raw_df = load_raw_perfumes()
    clean_df = clean_perfumes(raw_df, syn)

    G, perfume_to_notes = build_bipartite(clean_df)
    H = project_note_graph(G)
    print(f"Notes in graph: {H.number_of_nodes()}, edges: {H.number_of_edges()}")

    model = train_node2vec(H, dimensions=64, walk_length=10, window=5)

    with open(NOTE2VEC_PATH, "wb") as f:
        pickle.dump({
            "embeddings": {k: model.wv[k] for k in model.wv.index_to_key},
            "dimensions": 64,
        }, f)
    print(f"Saved note2vec to {NOTE2VEC_PATH}")

    topk = top_k_notes_per_perfume(perfume_to_notes, k=10)
    perfume_vecs = compute_perfume_vectors(model, topk, dimensions=64)
    with open(PERFUME_VEC_PATH, "wb") as f:
        pickle.dump(perfume_vecs, f)
    print(f"Saved perfume vectors to {PERFUME_VEC_PATH}")


if __name__ == "__main__":
    main()


