import json
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
import lightgbm as lgb
from hyperopt import fmin, tpe, hp, Trials, STATUS_OK
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.features.answers import answers_to_36d_vector, transform_36d_to_pca28
from src.data.cleaning import load_synonym_map, clean_perfumes

MODEL_DIR = PROJECT_ROOT / "model"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

PCA_PATH = MODEL_DIR / "pca_28.pkl"
PERFUME_VEC_PATH = MODEL_DIR / "perfume_vectors.pkl"
ENHANCED_VEC_PATH = MODEL_DIR / "perfume_vectors_enhanced.pkl"
RANKER_PATH = MODEL_DIR / "lightgbm_ranker.txt"
THRESHOLD_PATH = MODEL_DIR / "threshold.json"
RAW_DIR = PROJECT_ROOT / "data/raw"


def load_perfume_vectors() -> Dict[str, np.ndarray]:
    # Try enhanced vectors first, fallback to original
    if ENHANCED_VEC_PATH.exists():
        print(f"Loading enhanced perfume vectors from {ENHANCED_VEC_PATH}")
        with open(ENHANCED_VEC_PATH, "rb") as f:
            return pickle.load(f)
    else:
        print(f"Loading original perfume vectors from {PERFUME_VEC_PATH}")
        with open(PERFUME_VEC_PATH, "rb") as f:
            return pickle.load(f)


def load_user_collections() -> pd.DataFrame:
    """Load user collection data (owned/wishlist)."""
    candidates = [
        RAW_DIR / "fragrantica_users.csv",
        RAW_DIR / "users.csv",
        RAW_DIR / "fragrantica_user_collections.csv",
    ]
    for p in candidates:
        if p.exists():
            df = pd.read_csv(p)
            # Normalize column names
            if "perfume_id" not in df.columns:
                if "perfume" in df.columns.lower():
                    df = df.rename(columns={c: "perfume_id" for c in df.columns if "perfume" in c.lower()})
            if "user_id" not in df.columns:
                if "user" in df.columns.lower():
                    df = df.rename(columns={c: "user_id" for c in df.columns if "user" in c.lower()})
            return df
    return None


def generate_synthetic_users(n_users: int = 1000, rng: np.random.Generator = None) -> List[Dict[str, Any]]:
    """Generate synthetic user responses for training."""
    if rng is None:
        rng = np.random.default_rng(42)
    
    from scripts.build_pca_from_synthetic import gen_synthetic_responses
    return gen_synthetic_responses(n_users, rng)


def create_training_pairs(
    user_responses: List[Dict[str, Any]],
    perfume_vectors: Dict[str, np.ndarray],
    user_collections: pd.DataFrame = None,
    n_negatives: int = 4,
    rng: np.random.Generator = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Create training pairs: (user_vector, perfume_vector, label).
    Returns: (X: (n_samples, 92-100), y: (n_samples,), user_ids: (n_samples,))
    """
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
    
    user_vecs_28d = np.array(user_vecs_28d)  # (n_users, 28)
    perfume_ids = list(perfume_vectors.keys())
    perfume_vecs_64d = np.array([perfume_vectors[pid] for pid in perfume_ids])  # (n_perfumes, 64)
    
    X_list = []
    y_list = []
    user_id_list = []
    
    # Positive pairs from user collections (if available)
    if user_collections is not None and not user_collections.empty:
        for _, row in user_collections.iterrows():
            uid = row.get("user_id", 0)
            pid = str(row.get("perfume_id", ""))
            if pid in perfume_vectors and uid < len(user_vecs_28d):
                user_vec = user_vecs_28d[uid]
                perfume_vec = perfume_vectors[pid]
                # Create cross-features (20-D)
                cross_feat = create_cross_features(user_vec, perfume_vec)
                # Concatenate: 28 + 64 + 20 = 112 (but we'll use 92 as specified)
                feat = np.concatenate([user_vec, perfume_vec, cross_feat])
                X_list.append(feat)
                y_list.append(1)
                user_id_list.append(uid)
    
    # If no user collections, create synthetic positive pairs
    if len(X_list) == 0:
        n_pos = min(5000, len(user_vecs_28d) * 3)
        for _ in range(n_pos):
            uid = rng.integers(0, len(user_vecs_28d))
            pid = rng.choice(perfume_ids)
            user_vec = user_vecs_28d[uid]
            perfume_vec = perfume_vectors[pid]
            cross_feat = create_cross_features(user_vec, perfume_vec)
            feat = np.concatenate([user_vec, perfume_vec, cross_feat])
            X_list.append(feat)
            y_list.append(1)
            user_id_list.append(uid)
    
    # Negative sampling: 4 random non-owned perfumes per user
    for uid in set(user_id_list):
        user_vec = user_vecs_28d[uid]
        # Get owned perfumes for this user (if available)
        owned = set()
        if user_collections is not None and not user_collections.empty:
            user_rows = user_collections[user_collections.get("user_id", -1) == uid]
            owned = set(str(p) for p in user_rows.get("perfume_id", []))
        
        # Sample negatives
        available = [pid for pid in perfume_ids if pid not in owned]
        if len(available) >= n_negatives:
            neg_pids = rng.choice(available, size=n_negatives, replace=False)
        else:
            neg_pids = rng.choice(perfume_ids, size=n_negatives, replace=True)
        
        for pid in neg_pids:
            perfume_vec = perfume_vectors[pid]
            cross_feat = create_cross_features(user_vec, perfume_vec)
            feat = np.concatenate([user_vec, perfume_vec, cross_feat])
            X_list.append(feat)
            y_list.append(0)
            user_id_list.append(uid)
    
    X = np.array(X_list)
    y = np.array(y_list)
    user_ids_arr = np.array(user_id_list)
    
    # Handle variable dimensions (92-D for 64-D perfume, 100-D for 72-D enhanced)
    # 28-D user + 64-D perfume + 20 cross = 112 (but we use 92 as base)
    # 28-D user + 72-D enhanced + 20 cross = 120 (but we use 100 as enhanced)
    target_dim = 100 if len(list(perfume_vectors.values())[0]) > 64 else 92
    
    if X.shape[1] > target_dim:
        X = X[:, :target_dim]
    elif X.shape[1] < target_dim:
        # Pad with zeros
        pad = np.zeros((X.shape[0], target_dim - X.shape[1]))
        X = np.concatenate([X, pad], axis=1)
    
    return X, y, user_ids_arr


def create_cross_features(user_vec: np.ndarray, perfume_vec: np.ndarray) -> np.ndarray:
    """Create 20 cross-features between user and perfume vectors."""
    # Handle variable perfume vector dimensions (64-D original or 72-D enhanced)
    perfume_base = perfume_vec[:64]  # Use first 64 dimensions for compatibility
    
    # Dot product, cosine similarity, element-wise products, etc.
    dot = np.dot(user_vec, perfume_base[:len(user_vec)])
    cos_sim = dot / (np.linalg.norm(user_vec) * np.linalg.norm(perfume_base[:len(user_vec)]) + 1e-8)
    
    # Element-wise products (top 10 from user, top 10 from perfume)
    top_user = user_vec[:10] if len(user_vec) >= 10 else np.pad(user_vec, (0, 10 - len(user_vec)))
    top_perfume = perfume_base[:10] if len(perfume_base) >= 10 else np.pad(perfume_base, (0, 10 - len(perfume_base)))
    elem_prod = top_user * top_perfume
    
    # Mean, std, min, max of combined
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
        # Add molecular feature interactions with user traits
        mol_interactions = np.array([
            np.mean(user_vec) * np.mean(mol_features),
            np.std(user_vec) * np.std(mol_features),
        ])
    else:
        mol_interactions = np.zeros(2)
    
    # Combine to 20-D
    cross = np.concatenate([
        np.array([dot, cos_sim]),
        elem_prod,
        stats,
        mol_interactions,
    ])
    
    # Pad or trim to exactly 20
    if len(cross) > 20:
        return cross[:20]
    elif len(cross) < 20:
        return np.pad(cross, (0, 20 - len(cross)))
    return cross


def split_by_user(X: np.ndarray, y: np.ndarray, user_ids: np.ndarray, train_ratio: float = 0.8, val_ratio: float = 0.1):
    """Split data by user ID (80/10/10)."""
    unique_users = np.unique(user_ids)
    n_users = len(unique_users)
    
    n_train = int(n_users * train_ratio)
    n_val = int(n_users * val_ratio)
    
    rng = np.random.default_rng(42)
    shuffled = rng.permutation(unique_users)
    
    train_users = set(shuffled[:n_train])
    val_users = set(shuffled[n_train:n_train + n_val])
    test_users = set(shuffled[n_train + n_val:])
    
    train_mask = np.array([uid in train_users for uid in user_ids])
    val_mask = np.array([uid in val_users for uid in user_ids])
    test_mask = np.array([uid in test_users for uid in user_ids])
    
    return (
        (X[train_mask], y[train_mask], user_ids[train_mask]),
        (X[val_mask], y[val_mask], user_ids[val_mask]),
        (X[test_mask], y[test_mask], user_ids[test_mask]),
    )


def ndcg_at_k(y_true: np.ndarray, y_pred: np.ndarray, k: int = 3, user_ids: np.ndarray = None) -> float:
    """Compute NDCG@k."""
    if user_ids is None:
        # Single query
        top_k = np.argsort(y_pred)[-k:][::-1]
        dcg = sum((2 ** y_true[i] - 1) / np.log2(i + 2) for i, idx in enumerate(top_k))
        ideal = sorted(y_true, reverse=True)[:k]
        idcg = sum((2 ** y - 1) / np.log2(i + 2) for i, y in enumerate(ideal))
        return dcg / (idcg + 1e-8)
    
    # Group by user
    ndcg_sum = 0.0
    n_users = 0
    for uid in np.unique(user_ids):
        mask = user_ids == uid
        if mask.sum() == 0:
            continue
        u_y_true = y_true[mask]
        u_y_pred = y_pred[mask]
        ndcg_sum += ndcg_at_k(u_y_true, u_y_pred, k)
        n_users += 1
    return ndcg_sum / n_users if n_users > 0 else 0.0


def train_lightgbm_ranker(
    X_train: np.ndarray, y_train: np.ndarray, user_ids_train: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray, user_ids_val: np.ndarray,
    n_trials: int = 50,
) -> lgb.Booster:
    """Train LightGBM ranker with Hyperopt tuning."""
    
    # Group by user for ranking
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
                "num_leaves": max(2, int(params["num_leaves"])),  # Ensure >= 2
                "max_depth": max(1, int(params["max_depth"])),  # Ensure >= 1
                "learning_rate": params["lr"],
                "min_child_samples": max(1, int(params["min_child_samples"])),  # Ensure >= 1
                "feature_fraction": params["feature_fraction"],
                "feature_pre_filter": False,  # Required for dynamic min_child_samples
                "verbosity": -1,
            },
            train_data,
            num_boost_round=200,
            valid_sets=[val_data],
            callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)],
        )
        
        y_pred = model.predict(X_val)
        ndcg = ndcg_at_k(y_val, y_pred, k=3, user_ids=user_ids_val)
        
        return {"loss": -ndcg, "status": STATUS_OK, "ndcg": ndcg}
    
    space = {
        "num_leaves": hp.choice("num_leaves", [31, 50, 100, 200]),
        "max_depth": hp.choice("max_depth", [5, 7, 10, 15]),
        "lr": hp.loguniform("lr", np.log(0.01), np.log(0.3)),
        "min_child_samples": hp.choice("min_child_samples", [10, 20, 50, 100]),
        "feature_fraction": hp.uniform("feature_fraction", 0.6, 1.0),
    }
    
    # Ensure num_leaves is valid in best params
    def fix_params(params):
        if "num_leaves" in params:
            params["num_leaves"] = max(2, int(params["num_leaves"]))
        if "min_child_samples" in params:
            params["min_child_samples"] = max(1, int(params["min_child_samples"]))
        return params
    
    trials = Trials()
    best = fmin(fn=objective, space=space, algo=tpe.suggest, max_evals=n_trials, trials=trials)
    
    print(f"Best params: {best}")
    print(f"Best NDCG@3: {-trials.best_trial['result']['loss']:.4f}")
    
    # Fix and validate best params
    best = fix_params(best)
    num_leaves = max(2, int(best.get("num_leaves", 100)))
    max_depth = max(1, int(best.get("max_depth", 10)))
    min_child_samples = max(1, int(best.get("min_child_samples", 20)))
    
    # Train final model with best params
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
            "feature_pre_filter": False,  # Required for dynamic min_child_samples
            "verbosity": -1,
        },
        train_data,
        num_boost_round=200,
        valid_sets=[val_data],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(10)],
    )
    
    return final_model


def find_threshold(model: lgb.Booster, X_val: np.ndarray, y_val: np.ndarray, user_ids_val: np.ndarray, target_k: int = 3) -> float:
    """Find probability threshold that returns exactly target_k perfumes per user."""
    y_pred = model.predict(X_val)
    
    # Platt scaling (simple sigmoid)
    probs = 1 / (1 + np.exp(-y_pred))
    
    # Find threshold that gives ~target_k per user on average
    thresholds = np.linspace(0.1, 0.9, 100)
    best_thresh = 0.5
    best_diff = float("inf")
    
    for thresh in thresholds:
        avg_k = 0.0
        n_users = 0
        for uid in np.unique(user_ids_val):
            mask = user_ids_val == uid
            n_selected = np.sum(probs[mask] >= thresh)
            avg_k += n_selected
            n_users += 1
        avg_k /= n_users if n_users > 0 else 1
        
        diff = abs(avg_k - target_k)
        if diff < best_diff:
            best_diff = diff
            best_thresh = thresh
    
    return best_thresh


def main():
    print("Loading perfume vectors...")
    perfume_vectors = load_perfume_vectors()
    print(f"Loaded {len(perfume_vectors)} perfume vectors")
    
    print("Loading user collections...")
    user_collections = load_user_collections()
    if user_collections is not None and not user_collections.empty:
        print(f"Loaded {len(user_collections)} user collection records")
        # Extract unique user IDs and generate responses for them
        unique_users = user_collections["user_id"].unique()
        user_responses = generate_synthetic_users(n_users=len(unique_users))
        print(f"Generated {len(user_responses)} user responses for {len(unique_users)} unique users")
    else:
        print("No user collections found, generating synthetic users...")
        user_responses = generate_synthetic_users(n_users=1000)
        print(f"Generated {len(user_responses)} synthetic users")
    
    print("Creating training pairs...")
    X, y, user_ids = create_training_pairs(user_responses, perfume_vectors, user_collections, n_negatives=4)
    print(f"Created {len(X)} training pairs ({np.sum(y)} positive, {np.sum(y == 0)} negative)")
    
    print("Splitting data by user...")
    (X_train, y_train, uids_train), (X_val, y_val, uids_val), (X_test, y_test, uids_test) = split_by_user(X, y, user_ids)
    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    print("Training LightGBM ranker...")
    model = train_lightgbm_ranker(X_train, y_train, uids_train, X_val, y_val, uids_val, n_trials=10)  # Reduced for faster testing
    
    print("Finding threshold...")
    threshold = find_threshold(model, X_val, y_val, uids_val, target_k=3)
    print(f"Optimal threshold: {threshold:.4f}")
    
    # Evaluate on test set
    y_test_pred = model.predict(X_test)
    test_ndcg = ndcg_at_k(y_test, y_test_pred, k=3, user_ids=uids_test)
    print(f"Test NDCG@3: {test_ndcg:.4f}")
    
    # Save model and threshold
    model.save_model(str(RANKER_PATH))
    with open(THRESHOLD_PATH, "w") as f:
        json.dump({"threshold": float(threshold)}, f)
    
    print(f"Saved model to {RANKER_PATH}")
    print(f"Saved threshold to {THRESHOLD_PATH}")


if __name__ == "__main__":
    main()

