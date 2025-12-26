"""
Accuracy improvement script - Phase 1 improvements:
1. Hard negative mining
2. Enhanced feature engineering
3. More hyperparameter trials
"""
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Any
import pickle
import json

import numpy as np
import pandas as pd
import lightgbm as lgb
from hyperopt import fmin, tpe, hp, Trials, STATUS_OK
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_ranker import (
    load_perfume_vectors, load_user_collections, generate_synthetic_users,
    answers_to_36d_vector, transform_36d_to_pca28, split_by_user,
    ndcg_at_k, find_threshold
)

MODEL_DIR = PROJECT_ROOT / "model"
ENHANCED_VEC_PATH = MODEL_DIR / "perfume_vectors_enhanced.pkl"
RANKER_PATH = MODEL_DIR / "lightgbm_ranker_improved.txt"
THRESHOLD_PATH = MODEL_DIR / "threshold_improved.json"
PERFUMES_CSV = PROJECT_ROOT / "fra_cleaned.csv"


def load_perfume_metadata() -> pd.DataFrame:
    """Load perfume metadata for enhanced features."""
    if not PERFUMES_CSV.exists():
        return None
    
    for encoding in ["utf-8", "latin-1", "cp1252", "iso-8859-1"]:
        try:
            df = pd.read_csv(PERFUMES_CSV, sep=";", encoding=encoding)
            return df
        except UnicodeDecodeError:
            continue
    return None


def compute_perfume_similarities(perfume_vectors: Dict[str, np.ndarray]) -> Dict[str, Dict[str, float]]:
    """Pre-compute cosine similarities between all perfumes."""
    perfume_ids = list(perfume_vectors.keys())
    similarities = {}
    
    for pid1 in perfume_ids:
        similarities[pid1] = {}
        vec1 = perfume_vectors[pid1]
        for pid2 in perfume_ids:
            if pid1 != pid2:
                vec2 = perfume_vectors[pid2]
                dot = np.dot(vec1, vec2)
                norm = np.linalg.norm(vec1) * np.linalg.norm(vec2)
                similarities[pid1][pid2] = dot / (norm + 1e-8)
    
    return similarities


def hard_negative_mining(
    user_vec: np.ndarray,
    positive_perfumes: List[str],
    all_perfumes: List[str],
    perfume_vectors: Dict[str, np.ndarray],
    n: int = 4,
    rng: np.random.Generator = None,
) -> List[str]:
    """Sample hard negatives - perfumes similar to positives but not owned."""
    if rng is None:
        rng = np.random.default_rng(42)
    
    # Compute similarities to positive perfumes
    similarities = {}
    for pid in all_perfumes:
        if pid not in positive_perfumes:
            # Average similarity to all positive perfumes
            sims = []
            for pos_pid in positive_perfumes:
                vec1 = perfume_vectors[pid]
                vec2 = perfume_vectors[pos_pid]
                dot = np.dot(vec1, vec2)
                norm = np.linalg.norm(vec1) * np.linalg.norm(vec2)
                sims.append(dot / (norm + 1e-8))
            similarities[pid] = np.mean(sims)
    
    # Sort by similarity (hard negatives are similar but not owned)
    sorted_perfumes = sorted(similarities.items(), key=lambda x: x[1], reverse=True)
    
    # Sample from top 30% most similar (hard negatives)
    top_k = max(1, int(len(sorted_perfumes) * 0.3))
    hard_negatives = [pid for pid, _ in sorted_perfumes[:top_k]]
    
    if len(hard_negatives) >= n:
        return list(rng.choice(hard_negatives, size=n, replace=False))
    else:
        return hard_negatives + list(rng.choice(all_perfumes, size=n - len(hard_negatives), replace=False))


def create_enhanced_cross_features(
    user_vec: np.ndarray,
    perfume_vec: np.ndarray,
    perfume_metadata: pd.Series = None,
    perfume_id: str = None,
) -> np.ndarray:
    """Create enhanced cross-features with perfume metadata."""
    # Base cross-features (20-D)
    perfume_base = perfume_vec[:64]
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
    
    # Molecular interactions
    if len(perfume_vec) > 64:
        mol_features = perfume_vec[64:]
        mol_interactions = np.array([
            np.mean(user_vec) * np.mean(mol_features),
            np.std(user_vec) * np.std(mol_features),
        ])
    else:
        mol_interactions = np.zeros(2)
    
    base_features = np.concatenate([
        np.array([dot, cos_sim]),
        elem_prod,
        stats,
        mol_interactions,
    ])
    
    # Enhanced features from metadata (if available)
    enhanced_features = []
    if perfume_metadata is not None:
        # Brand (one-hot encoded, simplified to numeric)
        brand = str(perfume_metadata.get("Brand", "")).lower()
        brand_hash = hash(brand) % 100 / 100.0  # Simple hash encoding
        enhanced_features.append(brand_hash)
        
        # Launch year (normalized: 1900-2024 -> 0-1)
        year = perfume_metadata.get("Year", 2000)
        if pd.notna(year):
            year_norm = (float(year) - 1900) / 124.0
        else:
            year_norm = 0.5
        enhanced_features.append(year_norm)
        
        # Gender tag (M=1, F=0, U=0.5)
        gender = str(perfume_metadata.get("Gender", "U")).lower()
        if "men" in gender or "male" in gender:
            gender_enc = 1.0
        elif "women" in gender or "female" in gender:
            gender_enc = 0.0
        else:
            gender_enc = 0.5
        enhanced_features.append(gender_enc)
        
        # Rating value (normalized)
        rating = perfume_metadata.get("Rating Value", 0)
        if pd.notna(rating):
            rating_norm = float(rating) / 5.0
        else:
            rating_norm = 0.5
        enhanced_features.append(rating_norm)
    else:
        enhanced_features = [0.0, 0.5, 0.5, 0.5]  # Default values
    
    # Combine all features
    all_features = np.concatenate([base_features, np.array(enhanced_features)])
    
    # Pad or trim to 30-D (20 base + 10 enhanced)
    if len(all_features) > 30:
        return all_features[:30]
    elif len(all_features) < 30:
        return np.pad(all_features, (0, 30 - len(all_features)))
    return all_features


def create_enhanced_training_pairs(
    user_responses: List[Dict[str, Any]],
    perfume_vectors: Dict[str, np.ndarray],
    perfume_metadata_df: pd.DataFrame = None,
    user_collections: pd.DataFrame = None,
    n_negatives: int = 4,
    use_hard_negatives: bool = True,
    rng: np.random.Generator = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create training pairs with enhanced features and hard negative mining."""
    if rng is None:
        rng = np.random.default_rng(42)
    
    # Convert user responses to 28-D vectors
    user_vecs_28d = []
    user_ids = []
    for i, resp in enumerate(user_responses):
        vec36 = answers_to_36d_vector(resp)
        vec28 = transform_36d_to_pca28(vec36)
        user_vecs_28d.append(vec28)
        user_ids.append(i)
    
    user_vecs_28d = np.array(user_vecs_28d)
    perfume_ids = list(perfume_vectors.keys())
    
    X_list = []
    y_list = []
    user_id_list = []
    
    # Positive pairs
    if user_collections is not None and not user_collections.empty:
        for _, row in user_collections.iterrows():
            uid = row.get("user_id", 0)
            pid = str(row.get("perfume_id", ""))
            if pid in perfume_vectors and uid < len(user_vecs_28d):
                user_vec = user_vecs_28d[uid]
                perfume_vec = perfume_vectors[pid]
                
                # Get perfume metadata
                perfume_meta = None
                if perfume_metadata_df is not None:
                    try:
                        idx = int(pid.split(":")[1])
                        if idx < len(perfume_metadata_df):
                            perfume_meta = perfume_metadata_df.iloc[idx]
                    except:
                        pass
                
                cross_feat = create_enhanced_cross_features(user_vec, perfume_vec, perfume_meta, pid)
                feat = np.concatenate([user_vec, perfume_vec, cross_feat])
                X_list.append(feat)
                y_list.append(1)
                user_id_list.append(uid)
    
    # Synthetic positives if no real data
    if len(X_list) == 0:
        n_pos = min(10000, len(user_vecs_28d) * 10)  # More positives
        for _ in range(n_pos):
            uid = rng.integers(0, len(user_vecs_28d))
            pid = rng.choice(perfume_ids)
            user_vec = user_vecs_28d[uid]
            perfume_vec = perfume_vectors[pid]
            
            perfume_meta = None
            if perfume_metadata_df is not None:
                try:
                    idx = int(pid.split(":")[1])
                    if idx < len(perfume_metadata_df):
                        perfume_meta = perfume_metadata_df.iloc[idx]
                except:
                    pass
            
            cross_feat = create_enhanced_cross_features(user_vec, perfume_vec, perfume_meta, pid)
            feat = np.concatenate([user_vec, perfume_vec, cross_feat])
            X_list.append(feat)
            y_list.append(1)
            user_id_list.append(uid)
    
    # Negative sampling with hard negatives
    user_positive_map = {}
    for i, uid in enumerate(user_id_list):
        if y_list[i] == 1:
            pid = perfume_ids[int(np.random.choice(len(perfume_ids)))]  # Simplified
            if uid not in user_positive_map:
                user_positive_map[uid] = []
            user_positive_map[uid].append(pid)
    
    for uid in set(user_id_list):
        user_vec = user_vecs_28d[uid]
        positive_perfumes = user_positive_map.get(uid, [])
        
        if use_hard_negatives and len(positive_perfumes) > 0:
            neg_pids = hard_negative_mining(user_vec, positive_perfumes, perfume_ids, perfume_vectors, n_negatives, rng)
        else:
            # Random negatives
            available = [pid for pid in perfume_ids if pid not in positive_perfumes]
            if len(available) >= n_negatives:
                neg_pids = rng.choice(available, size=n_negatives, replace=False)
            else:
                neg_pids = rng.choice(perfume_ids, size=n_negatives, replace=True)
        
        for pid in neg_pids:
            perfume_vec = perfume_vectors[pid]
            
            perfume_meta = None
            if perfume_metadata_df is not None:
                try:
                    idx = int(pid.split(":")[1])
                    if idx < len(perfume_metadata_df):
                        perfume_meta = perfume_metadata_df.iloc[idx]
                except:
                    pass
            
            cross_feat = create_enhanced_cross_features(user_vec, perfume_vec, perfume_meta, pid)
            feat = np.concatenate([user_vec, perfume_vec, cross_feat])
            X_list.append(feat)
            y_list.append(0)
            user_id_list.append(uid)
    
    X = np.array(X_list)
    y = np.array(y_list)
    user_ids_arr = np.array(user_id_list)
    
    # Enhanced features: 28 + 72 + 30 = 130-D
    target_dim = 130
    if X.shape[1] > target_dim:
        X = X[:, :target_dim]
    elif X.shape[1] < target_dim:
        pad = np.zeros((X.shape[0], target_dim - X.shape[1]))
        X = np.concatenate([X, pad], axis=1)
    
    return X, y, user_ids_arr


def train_improved_ranker(
    X_train: np.ndarray, y_train: np.ndarray, user_ids_train: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray, user_ids_val: np.ndarray,
    n_trials: int = 50,  # More trials
) -> lgb.Booster:
    """Train improved LightGBM ranker with more hyperparameter tuning."""
    train_groups = [np.sum(user_ids_train == uid) for uid in np.unique(user_ids_train)]
    val_groups = [np.sum(user_ids_val == uid) for uid in np.unique(user_ids_val)]
    
    train_data = lgb.Dataset(X_train, label=y_train, group=train_groups)
    val_data = lgb.Dataset(X_val, label=y_val, group=val_groups, reference=train_data)
    
    def objective(params):
        model = lgb.train(
            {
                "objective": "lambdarank",
                "metric": "ndcg",
                "ndcg_eval_at": [3],
                "num_leaves": max(2, int(params["num_leaves"])),
                "max_depth": max(1, int(params["max_depth"])),
                "learning_rate": params["lr"],
                "min_child_samples": max(1, int(params["min_child_samples"])),
                "feature_fraction": params["feature_fraction"],
                "reg_alpha": params.get("reg_alpha", 0.0),
                "reg_lambda": params.get("reg_lambda", 0.0),
                "subsample": params.get("subsample", 1.0),
                "feature_pre_filter": False,
                "verbosity": -1,
            },
            train_data,
            num_boost_round=300,  # More rounds
            valid_sets=[val_data],
            callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)],
        )
        
        y_pred = model.predict(X_val)
        ndcg = ndcg_at_k(y_val, y_pred, k=3, user_ids=user_ids_val)
        
        return {"loss": -ndcg, "status": STATUS_OK, "ndcg": ndcg}
    
    space = {
        "num_leaves": hp.choice("num_leaves", [31, 50, 100, 200, 300]),
        "max_depth": hp.choice("max_depth", [5, 7, 10, 15, 20]),
        "lr": hp.loguniform("lr", np.log(0.01), np.log(0.3)),
        "min_child_samples": hp.choice("min_child_samples", [10, 20, 50, 100]),
        "feature_fraction": hp.uniform("feature_fraction", 0.6, 1.0),
        "reg_alpha": hp.uniform("reg_alpha", 0.0, 1.0),
        "reg_lambda": hp.uniform("reg_lambda", 0.0, 1.0),
        "subsample": hp.uniform("subsample", 0.6, 1.0),
    }
    
    trials = Trials()
    best = fmin(fn=objective, space=space, algo=tpe.suggest, max_evals=n_trials, trials=trials)
    
    print(f"Best params: {best}")
    print(f"Best NDCG@3: {-trials.best_trial['result']['loss']:.4f}")
    
    # Train final model
    num_leaves = max(2, int(best.get("num_leaves", 100)))
    max_depth = max(1, int(best.get("max_depth", 10)))
    min_child_samples = max(1, int(best.get("min_child_samples", 20)))
    
    final_model = lgb.train(
        {
            "objective": "lambdarank",
            "metric": "ndcg",
            "ndcg_eval_at": [3],
            "num_leaves": num_leaves,
            "max_depth": max_depth,
            "learning_rate": best.get("lr", 0.1),
            "min_child_samples": min_child_samples,
            "feature_fraction": best.get("feature_fraction", 0.8),
            "reg_alpha": best.get("reg_alpha", 0.0),
            "reg_lambda": best.get("reg_lambda", 0.0),
            "subsample": best.get("subsample", 1.0),
            "feature_pre_filter": False,
            "verbosity": -1,
        },
        train_data,
        num_boost_round=300,
        valid_sets=[val_data],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(10)],
    )
    
    return final_model


def main():
    print("=" * 80)
    print("Accuracy Improvement - Phase 1")
    print("=" * 80)
    
    print("\n1. Loading data...")
    perfume_vectors = load_perfume_vectors()
    print(f"Loaded {len(perfume_vectors)} perfume vectors")
    
    perfume_metadata = load_perfume_metadata()
    if perfume_metadata is not None:
        print(f"Loaded perfume metadata: {len(perfume_metadata)} perfumes")
    
    user_collections = load_user_collections()
    if user_collections is not None and not user_collections.empty:
        unique_users = user_collections["user_id"].unique()
        user_responses = generate_synthetic_users(n_users=len(unique_users))
    else:
        user_responses = generate_synthetic_users(n_users=5000)  # More users
    
    print(f"Generated {len(user_responses)} user responses")
    
    print("\n2. Creating enhanced training pairs with hard negatives...")
    X, y, user_ids = create_enhanced_training_pairs(
        user_responses, perfume_vectors, perfume_metadata,
        user_collections, n_negatives=4, use_hard_negatives=True
    )
    print(f"Created {len(X)} training pairs ({np.sum(y)} positive, {np.sum(y == 0)} negative)")
    print(f"Feature dimension: {X.shape[1]}-D")
    
    print("\n3. Splitting data...")
    (X_train, y_train, uids_train), (X_val, y_val, uids_val), (X_test, y_test, uids_test) = split_by_user(X, y, user_ids)
    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    print("\n4. Training improved LightGBM ranker (50 trials)...")
    model = train_improved_ranker(X_train, y_train, uids_train, X_val, y_val, uids_val, n_trials=50)
    
    print("\n5. Finding threshold...")
    threshold = find_threshold(model, X_val, y_val, uids_val, target_k=3)
    print(f"Optimal threshold: {threshold:.4f}")
    
    print("\n6. Evaluating on test set...")
    y_test_pred = model.predict(X_test)
    test_ndcg = ndcg_at_k(y_test, y_test_pred, k=3, user_ids=uids_test)
    print(f"Test NDCG@3: {test_ndcg:.4f}")
    
    # Save improved model
    model.save_model(str(RANKER_PATH))
    with open(THRESHOLD_PATH, "w") as f:
        json.dump({"threshold": float(threshold)}, f)
    
    print(f"\n✅ Saved improved model to {RANKER_PATH}")
    print(f"✅ Saved threshold to {THRESHOLD_PATH}")
    print("\n" + "=" * 80)
    print("Accuracy improvement complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()


