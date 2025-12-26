import json
import pickle
from pathlib import Path
from typing import List, Dict, Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
QUESTIONS_PATH = PROJECT_ROOT / "data/questions.json"
MODEL_DIR = PROJECT_ROOT / "model"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
PCA_PATH = MODEL_DIR / "pca_28.pkl"


def load_questions() -> List[Dict[str, Any]]:
    with open(QUESTIONS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def gen_synthetic_responses(n_users: int, rng: np.random.Generator) -> List[Dict[str, Any]]:
    q = load_questions()
    responses: List[Dict[str, Any]] = []

    # Priors for demographics to produce realistic marginal distributions
    gender_choices = ["Female", "Male", "Non-binary", "Prefer not to say"]
    gender_probs = np.array([0.45, 0.45, 0.05, 0.05])
    age_choices = ["<18", "18-24", "25-34", "35-44", "45-54", "55+"]
    age_probs = np.array([0.05, 0.18, 0.32, 0.22, 0.15, 0.08])
    climate_choices = ["Tropical", "Dry", "Temperate", "Cold"]
    climate_probs = np.array([0.18, 0.12, 0.5, 0.2])
    day_choices = ["Office/indoors", "Outdoor/field", "Mixed"]
    day_probs = np.array([0.5, 0.15, 0.35])
    ex_choices = ["Never", "1-2×/wk", "3-4×/wk", "5+×/wk"]
    ex_probs = np.array([0.2, 0.35, 0.3, 0.15])
    eve_choices = ["Netflix & chill", "Social events", "Gym/sports", "Reading"]
    eve_probs = np.array([0.35, 0.25, 0.2, 0.2])
    style_choices = ["Minimal/classic", "Bold/trendy", "Vintage", "Comfort/casual"]
    style_probs = np.array([0.35, 0.25, 0.15, 0.25])
    mem_choices = ["mother’s perfume", "father’s aftershave", "bakery", "nature", "none"]

    for _ in range(n_users):
        resp: Dict[str, Any] = {}
        # Likert items with weak correlations
        # Base latent factors: introversion, openness, conscientiousness, sensitivity
        lat_intr = rng.normal(0, 1)
        lat_open = rng.normal(0, 1)
        lat_cons = rng.normal(0, 1)
        lat_sens = rng.normal(0, 1)

        def likert_from_latent(lat: float) -> int:
            z = (lat + rng.normal(0, 0.6))  # add noise
            # map z to 1..5 roughly
            p = 1 / (1 + np.exp(-z))
            return int(np.clip(np.round(1 + 4 * p), 1, 5))

        resp["q1_introvert"] = likert_from_latent(lat_intr)
        resp["q2_novelty"] = likert_from_latent(lat_open)
        resp["q3_rules"] = likert_from_latent(lat_cons)
        resp["q4_sensitive_art"] = likert_from_latent(lat_sens)
        resp["q5_crowds"] = likert_from_latent(-lat_intr)
        resp["q6_daydream"] = likert_from_latent(lat_open + 0.4 * lat_sens)
        resp["q7_cosy_home"] = likert_from_latent(lat_intr)
        resp["q8_decision_speed"] = likert_from_latent(-0.3 * lat_cons + 0.2 * lat_open)
        resp["q9_spicy_food"] = likert_from_latent(lat_open)
        resp["q10_notice_changes"] = likert_from_latent(lat_sens + 0.2 * lat_cons)

        # Demographics/lifestyle
        resp["q11_gender"] = rng.choice(gender_choices, p=gender_probs)
        resp["q12_age"] = rng.choice(age_choices, p=age_probs)
        resp["q13_climate"] = rng.choice(climate_choices, p=climate_probs)
        resp["q14_day_setting"] = rng.choice(day_choices, p=day_probs)
        resp["q15_exercise"] = rng.choice(ex_choices, p=ex_probs)
        resp["q16_evening"] = rng.choice(eve_choices, p=eve_probs)
        resp["q17_style"] = rng.choice(style_choices, p=style_probs)

        # Multi-select memories (0-2 selections, with prior pref for none)
        k = rng.choice([0, 1, 2], p=[0.35, 0.45, 0.20])
        if k == 0:
            selected = ["none"] if rng.random() < 0.6 else []
        else:
            selected = list(rng.choice(mem_choices[:-1], size=k, replace=False))
        resp["q18_memory"] = selected

        responses.append(resp)

    return responses


def answers_to_36d_vector(answers: Dict[str, Any], questions: List[Dict[str, Any]]) -> np.ndarray:
    vec: List[float] = []
    for q in questions:
        qid = q["id"]
        qtype = q["type"]
        rule = q["mapping_rule"]
        choices = q.get("choices", [])
        val = answers[qid]

        if qtype == "likert_1_5":
            x = int(val)
            if rule == "scale_0_1":
                vec.append((x - 1.0) / 4.0)
            elif rule == "one_minus_scale_0_1":
                vec.append(1.0 - (x - 1.0) / 4.0)
            else:
                raise ValueError(rule)
        elif qtype == "single_choice":
            idx = choices.index(val)
            if rule.startswith("one_hot_"):
                size = int(rule.split("_")[-1])
                one = [0.0] * size
                one[idx] = 1.0
                vec.extend(one)
            elif rule == "ordinal_0_1":
                vec.append(idx / (len(choices) - 1))
            else:
                raise ValueError(rule)
        elif qtype == "multi_select":
            size = int(rule.split("_")[-1])
            mh = [0.0] * size
            for s in val:
                mh[choices.index(s)] = 1.0
            vec.extend(mh)
        else:
            raise ValueError(qtype)

    out = np.asarray(vec, dtype=np.float32)
    assert out.shape[0] == 36
    return out


def pca_fit_transform(X: np.ndarray, variance_threshold: float = 0.95, max_components: int = 28) -> Dict[str, Any]:
    # Center
    mean = X.mean(axis=0, keepdims=True)
    Xc = X - mean
    # SVD
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    explained_variance = (S ** 2) / (X.shape[0] - 1)
    total_var = explained_variance.sum()
    explained_ratio = explained_variance / total_var
    cum = np.cumsum(explained_ratio)
    k = int(np.searchsorted(cum, variance_threshold) + 1)
    k = min(k, max_components)
    components = Vt[:k, :]
    return {
        "mean": mean.ravel().astype(np.float32),
        "components": components.astype(np.float32),
        "explained_variance_ratio": explained_ratio[:k].astype(np.float32),
        "n_components": k,
    }


def main():
    rng = np.random.default_rng(42)
    questions = load_questions()
    # Generate synthetic users
    responses = gen_synthetic_responses(5000, rng)
    X = np.vstack([answers_to_36d_vector(r, questions) for r in responses])
    pca = pca_fit_transform(X, variance_threshold=0.95, max_components=28)
    with open(PCA_PATH, "wb") as f:
        pickle.dump(pca, f)
    print(f"Saved PCA to {PCA_PATH}")
    print(f"n_components: {pca['n_components']}")
    print(f"explained_variance_ratio_sum: {float(pca['explained_variance_ratio'].sum()):.4f}")


if __name__ == "__main__":
    main()


