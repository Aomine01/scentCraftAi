"""Test inference consistency."""
import sys
from pathlib import Path
import pickle

import numpy as np
import lightgbm as lgb

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.features.answers import answers_to_36d_vector, transform_36d_to_pca28, load_questions
from app import load_models, score_perfumes, create_cross_features


def test_inference_consistency():
    """Test that inference produces consistent results."""
    questions, perfume_vectors, model, threshold, perfumes_df = load_models()
    
    # Create fixed answers
    answers = {}
    for q in questions:
        qid = q["id"]
        qtype = q["type"]
        choices = q.get("choices", [])
        
        if qtype == "likert_1_5":
            answers[qid] = 3
        elif qtype == "single_choice":
            answers[qid] = choices[0] if choices else None
        elif qtype == "multi_select":
            answers[qid] = choices[:2] if len(choices) >= 2 else choices
    
    vec36 = answers_to_36d_vector(answers)
    vec28 = transform_36d_to_pca28(vec36)
    
    # Run inference twice
    scores1 = score_perfumes(vec28, perfume_vectors, model)
    scores2 = score_perfumes(vec28, perfume_vectors, model)
    
    # Check top 3 are the same
    top3_1 = [pid for pid, _ in scores1[:3]]
    top3_2 = [pid for pid, _ in scores2[:3]]
    
    assert top3_1 == top3_2, "Top 3 should be consistent across runs"
    
    # Check scores are close (within numerical precision)
    for (pid1, score1), (pid2, score2) in zip(scores1[:10], scores2[:10]):
        assert pid1 == pid2, "Perfume IDs should match"
        assert abs(score1 - score2) < 1e-6, f"Scores should match: {score1} vs {score2}"


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])



