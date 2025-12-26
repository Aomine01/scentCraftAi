import json
import pickle
from pathlib import Path
from typing import Dict, List, Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
QUESTIONS_PATH = PROJECT_ROOT / "data/questions.json"
MODEL_DIR = PROJECT_ROOT / "model"
PCA_PATH = MODEL_DIR / "pca_28.pkl"


def load_questions() -> List[Dict[str, Any]]:
    with open(QUESTIONS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _scale_0_1_from_likert(x: int) -> float:
    return (float(x) - 1.0) / 4.0


def _one_minus_scale_0_1_from_likert(x: int) -> float:
    return 1.0 - _scale_0_1_from_likert(x)


def _one_hot(index: int, size: int) -> List[float]:
    vec = [0.0] * size
    if 0 <= index < size:
        vec[index] = 1.0
    return vec


def _ordinal_0_1(index: int, size: int) -> float:
    if size <= 1:
        return 0.0
    return float(index) / float(size - 1)


def _multi_hot(indices: List[int], size: int) -> List[float]:
    vec = [0.0] * size
    for i in indices:
        if 0 <= i < size:
            vec[i] = 1.0
    return vec


def answers_to_36d_vector(answers: Dict[str, Any]) -> np.ndarray:
    questions = load_questions()
    vec: List[float] = []

    for q in questions:
        qid = q["id"]
        qtype = q["type"]
        rule = q["mapping_rule"]
        choices = q.get("choices", [])

        val = answers.get(qid)
        if qtype == "likert_1_5":
            x = int(val)
            if rule == "scale_0_1":
                vec.append(_scale_0_1_from_likert(x))
            elif rule == "one_minus_scale_0_1":
                vec.append(_one_minus_scale_0_1_from_likert(x))
            else:
                raise ValueError(f"Unknown mapping_rule for {qid}: {rule}")
        elif qtype == "single_choice":
            idx = choices.index(val)
            if rule.startswith("one_hot_"):
                size = int(rule.split("_")[-1])
                vec.extend(_one_hot(idx, size))
            elif rule == "ordinal_0_1":
                vec.append(_ordinal_0_1(idx, len(choices)))
            else:
                raise ValueError(f"Unknown mapping_rule for {qid}: {rule}")
        elif qtype == "multi_select":
            # Expect val as list of selected strings
            selected = val or []
            idxs = [choices.index(v) for v in selected]
            size = int(rule.split("_")[-1])
            vec.extend(_multi_hot(idxs, size))
        else:
            raise ValueError(f"Unknown type for {qid}: {qtype}")

    out = np.array(vec, dtype=np.float32)
    if out.shape[0] != 36:
        raise AssertionError(f"Expected 36-D vector, got {out.shape[0]} dims")
    return out


def load_pca_model() -> Dict[str, Any]:
    with open(PCA_PATH, "rb") as f:
        return pickle.load(f)


def transform_36d_to_pca28(vec36: np.ndarray) -> np.ndarray:
    pca = load_pca_model()
    mean = pca["mean"]  # (36,)
    components = pca["components"]  # (k, 36)
    # Center then project
    centered = vec36 - mean
    return components @ centered


