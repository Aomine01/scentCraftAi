"""Test the Streamlit app functionality."""
import sys
from pathlib import Path
import time

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.features.answers import answers_to_36d_vector, transform_36d_to_pca28, load_questions
from app import load_models, score_perfumes, create_cross_features


def test_load_models():
    """Test that all models load successfully."""
    questions, perfume_vectors, model, threshold, perfumes_df = load_models()
    
    assert questions is not None
    assert len(questions) == 18
    assert perfume_vectors is not None
    assert len(perfume_vectors) > 0
    assert model is not None
    assert threshold is not None
    assert isinstance(threshold, (int, float))


def test_answer_conversion():
    """Test that answers convert to 28-D vector correctly."""
    questions = load_questions()
    
    # Create sample answers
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
    assert vec36.shape == (36,)
    
    vec28 = transform_36d_to_pca28(vec36)
    assert vec28.shape == (28,) or vec28.shape[0] <= 28


def test_scoring():
    """Test that scoring returns top 3 results."""
    questions, perfume_vectors, model, threshold, perfumes_df = load_models()
    
    # Create sample user vector
    sample_answers = {}
    for q in questions:
        qid = q["id"]
        qtype = q["type"]
        choices = q.get("choices", [])
        
        if qtype == "likert_1_5":
            sample_answers[qid] = 3
        elif qtype == "single_choice":
            sample_answers[qid] = choices[0] if choices else None
        elif qtype == "multi_select":
            sample_answers[qid] = choices[:2] if len(choices) >= 2 else choices
    
    vec36 = answers_to_36d_vector(sample_answers)
    vec28 = transform_36d_to_pca28(vec36)
    
    # Score perfumes
    start_time = time.time()
    scores = score_perfumes(vec28, perfume_vectors, model)
    elapsed = time.time() - start_time
    
    # Assertions
    assert len(scores) > 0
    assert len(scores) >= 3, "Should have at least 3 results"
    assert elapsed < 0.2, f"Scoring took {elapsed:.3f}s, should be < 200ms"
    
    # Check top 3
    top_3 = scores[:3]
    assert len(top_3) == 3, "Should return exactly 3 results"
    
    # Check scores are sorted descending
    for i in range(len(top_3) - 1):
        assert top_3[i][1] >= top_3[i + 1][1], "Scores should be sorted descending"


def test_cross_features():
    """Test cross-feature creation."""
    user_vec = np.random.randn(28)
    perfume_vec = np.random.randn(64)
    
    cross = create_cross_features(user_vec, perfume_vec)
    assert cross.shape == (20,), f"Cross features should be 20-D, got {cross.shape}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])






