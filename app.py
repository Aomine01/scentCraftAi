import json
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Any

import numpy as np
import pandas as pd
import streamlit as st
import lightgbm as lgb
from PIL import Image
import requests

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.features.answers import answers_to_36d_vector, transform_36d_to_pca28, load_questions

MODEL_DIR = PROJECT_ROOT / "model"
QUESTIONS_PATH = PROJECT_ROOT / "data/questions.json"
PERFUME_VEC_PATH = MODEL_DIR / "perfume_vectors.pkl"
ENHANCED_VEC_PATH = MODEL_DIR / "perfume_vectors_enhanced.pkl"
RANKER_PATH = MODEL_DIR / "lightgbm_ranker.txt"
THRESHOLD_PATH = MODEL_DIR / "threshold.json"
PERFUMES_CSV = PROJECT_ROOT / "fra_cleaned.csv"


@st.cache_data
def load_models():
    """Load all models and data at startup."""
    questions = load_questions()
    
    # Load perfume vectors (prefer enhanced if available)
    if ENHANCED_VEC_PATH.exists():
        with open(ENHANCED_VEC_PATH, "rb") as f:
            perfume_vectors = pickle.load(f)
    else:
        with open(PERFUME_VEC_PATH, "rb") as f:
            perfume_vectors = pickle.load(f)
    
    # Load ranker model
    model = lgb.Booster(model_file=str(RANKER_PATH))
    
    # Load threshold
    with open(THRESHOLD_PATH, "r") as f:
        threshold_data = json.load(f)
    threshold = threshold_data["threshold"]
    
    # Load perfume metadata
    perfumes_df = None
    if PERFUMES_CSV.exists():
        for encoding in ["utf-8", "latin-1", "cp1252", "iso-8859-1"]:
            try:
                perfumes_df = pd.read_csv(PERFUMES_CSV, sep=";", encoding=encoding)
                break
            except UnicodeDecodeError:
                continue
    
    return questions, perfume_vectors, model, threshold, perfumes_df


def get_perfume_metadata(perfume_id: str, perfumes_df: pd.DataFrame) -> Dict[str, Any]:
    """Get metadata for a perfume by ID."""
    if perfumes_df is None:
        return {"name": perfume_id, "brand": "Unknown", "accords": []}
    
    # Extract index from perfume ID (format: "p:123")
    try:
        idx = int(perfume_id.split(":")[1])
        if idx < len(perfumes_df):
            row = perfumes_df.iloc[idx]
            accords = []
            for col in ["mainaccord1", "mainaccord2", "mainaccord3", "mainaccord4", "mainaccord5"]:
                if col in row and pd.notna(row[col]):
                    accords.append(str(row[col]))
            return {
                "name": str(row.get("Perfume", perfume_id)),
                "brand": str(row.get("Brand", "Unknown")),
                "accords": accords,
                "url": str(row.get("url", "")),
            }
    except Exception:
        pass
    
    return {"name": perfume_id, "brand": "Unknown", "accords": []}


def create_cross_features(user_vec: np.ndarray, perfume_vec: np.ndarray) -> np.ndarray:
    """Create 20 cross-features between user and perfume vectors."""
    # Handle variable perfume vector dimensions (64-D original or 72-D enhanced)
    perfume_base = perfume_vec[:64]  # Use first 64 dimensions for compatibility
    
    dot = np.dot(user_vec, perfume_base[:len(user_vec)])
    cos_sim = dot / (np.linalg.norm(user_vec) * np.linalg.norm(perfume_base[:len(user_vec)]) + 1e-8)
    
    top_user = user_vec[:10] if len(user_vec) >= 10 else np.pad(user_vec, (0, 10 - len(user_vec)))
    top_perfume = perfume_base[:10] if len(perfume_base) >= 10 else np.pad(perfume_base, (0, 10 - len(perfume_base)))
    elem_prod = top_user * top_perfume
    
    combined = np.concatenate([user_vec, perfume_base[:len(user_vec)]])
    stats = np.array([
        np.mean(combined),
        np.std(combined),
        np.min(combined),
        np.max(combined),
    ])
    
    # If enhanced vectors (72-D), add molecular feature interactions
    if len(perfume_vec) > 64:
        mol_features = perfume_vec[64:]  # Last 8 dimensions are molecular
        mol_interactions = np.array([
            np.mean(user_vec) * np.mean(mol_features),
            np.std(user_vec) * np.std(mol_features),
        ])
    else:
        mol_interactions = np.zeros(2)
    
    cross = np.concatenate([
        np.array([dot, cos_sim]),
        elem_prod,
        stats,
        mol_interactions,
    ])
    
    if len(cross) > 20:
        return cross[:20]
    elif len(cross) < 20:
        return np.pad(cross, (0, 20 - len(cross)))
    return cross


def score_perfumes(user_vec_28d: np.ndarray, perfume_vectors: Dict[str, np.ndarray], model: lgb.Booster) -> List[tuple]:
    """Score all perfumes for a user and return top matches."""
    scores = []
    for pid, perfume_vec in perfume_vectors.items():
        cross_feat = create_cross_features(user_vec_28d, perfume_vec)
        feat = np.concatenate([user_vec_28d, perfume_vec, cross_feat])
        
        # Handle variable dimensions (92-D for 64-D perfume, 100-D for 72-D enhanced)
        target_dim = 100 if len(list(perfume_vectors.values())[0]) > 64 else 92
        if len(feat) > target_dim:
            feat = feat[:target_dim]
        elif len(feat) < target_dim:
            feat = np.pad(feat, (0, target_dim - len(feat)))
        
        score = model.predict(feat.reshape(1, -1))[0]
        # Platt scaling
        prob = 1 / (1 + np.exp(-score))
        scores.append((pid, prob))
    
    return sorted(scores, key=lambda x: x[1], reverse=True)


def main():
    st.set_page_config(
        page_title="ScentCraft - Find Your Perfect Scent",
        page_icon="🌸",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    
    # Theme toggle
    with st.sidebar:
        st.title("🌸 ScentCraft")
        theme = st.selectbox("Theme", ["Light", "Dark"], index=0)
        if theme == "Dark":
            st.markdown("""
            <style>
            .stApp {
                background-color: #1e1e1e;
                color: #ffffff;
            }
            </style>
            """, unsafe_allow_html=True)
    
    st.title("Find Your Perfect Scent")
    st.markdown("Answer 18 questions to discover your top 3 perfume matches!")
    
    # Load models
    try:
        questions, perfume_vectors, model, threshold, perfumes_df = load_models()
    except Exception as e:
        st.error(f"Error loading models: {e}")
        st.stop()
    
    # Initialize session state
    if "answers" not in st.session_state:
        st.session_state.answers = {}
    
    # Render questions in two columns
    col1, col2 = st.columns(2)
    
    for i, q in enumerate(questions):
        col = col1 if i % 2 == 0 else col2
        
        with col:
            qid = q["id"]
            qtext = q["text"]
            qtype = q["type"]
            choices = q.get("choices", [])
            
            if qid not in st.session_state.answers:
                if qtype == "likert_1_5":
                    st.session_state.answers[qid] = 3
                elif qtype == "single_choice":
                    st.session_state.answers[qid] = choices[0] if choices else None
                elif qtype == "multi_select":
                    st.session_state.answers[qid] = []
            
            if qtype == "likert_1_5":
                st.session_state.answers[qid] = st.slider(
                    qtext,
                    min_value=1,
                    max_value=5,
                    value=st.session_state.answers[qid],
                    key=qid,
                )
            elif qtype == "single_choice":
                st.session_state.answers[qid] = st.radio(
                    qtext,
                    options=choices,
                    index=choices.index(st.session_state.answers[qid]) if st.session_state.answers[qid] in choices else 0,
                    key=qid,
                )
            elif qtype == "multi_select":
                st.session_state.answers[qid] = st.multiselect(
                    qtext,
                    options=choices,
                    default=st.session_state.answers[qid],
                    key=qid,
                )
    
    # Find my scent button
    st.markdown("---")
    col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 2])
    
    with col_btn1:
        if st.button("🔍 Find My Scent", type="primary", use_container_width=True):
            try:
                # Convert answers to 28-D vector
                vec36 = answers_to_36d_vector(st.session_state.answers)
                vec28 = transform_36d_to_pca28(vec36)
                
                # Score all perfumes
                scores = score_perfumes(vec28, perfume_vectors, model)
                
                # Get top 3
                top_3 = scores[:3]
                
                # Store in session state
                st.session_state.results = top_3
                st.session_state.user_vec = vec28
                
                st.success("Found your top 3 matches!")
                st.rerun()
            except Exception as e:
                st.error(f"Error finding scents: {e}")
    
    with col_btn2:
        if st.button("🎲 Shuffle", use_container_width=True):
            # Randomize answers
            rng = np.random.default_rng()
            for q in questions:
                qid = q["id"]
                qtype = q["type"]
                choices = q.get("choices", [])
                
                if qtype == "likert_1_5":
                    st.session_state.answers[qid] = rng.integers(1, 6)
                elif qtype == "single_choice":
                    st.session_state.answers[qid] = rng.choice(choices)
                elif qtype == "multi_select":
                    k = rng.integers(0, min(3, len(choices)) + 1)
                    st.session_state.answers[qid] = list(rng.choice(choices, size=k, replace=False))
            st.rerun()
    
    # Display results
    if "results" in st.session_state and st.session_state.results:
        st.markdown("---")
        st.header("Your Top 3 Matches")
        
        cols = st.columns(3)
        for idx, (pid, prob) in enumerate(st.session_state.results):
            with cols[idx]:
                metadata = get_perfume_metadata(pid, perfumes_df)
                match_pct = int(prob * 100)
                
                st.subheader(f"{idx + 1}. {metadata['name']}")
                st.caption(f"by {metadata['brand']}")
                st.metric("Match", f"{match_pct}%")
                
                if metadata["accords"]:
                    st.write("**Key Accords:**")
                    st.write(", ".join(metadata["accords"][:3]))
                
                # Why blurb
                st.write("**Why this scent?**")
                if match_pct > 80:
                    st.write("Excellent match! This fragrance aligns perfectly with your preferences.")
                elif match_pct > 60:
                    st.write("Great match! This scent complements your personality and lifestyle.")
                else:
                    st.write("Good match! This fragrance offers a unique blend for you to explore.")
                
                # Image placeholder (Fragrantica CDN would go here)
                if metadata.get("url"):
                    st.write(f"[View on Fragrantica]({metadata['url']})")


if __name__ == "__main__":
    main()

