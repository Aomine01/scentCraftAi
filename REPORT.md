# ScentCraft - Model Performance Report

## Executive Summary

This report documents the performance of the ScentCraft perfume recommendation system, which uses a LightGBM ranker to predict top-3 perfume matches based on 18 psychological, demographic, and lifestyle questions.

## Model Architecture

### Data Pipeline
1. **Raw Data**: 24,063 perfumes from Fragrantica dataset
2. **Cleaning**: Text normalization, synonym mapping, gender inference
3. **Graph Embeddings**: Node2Vec on note-note co-occurrence graph (64-D)
4. **Perfume Vectors**: Mean of top-10 note embeddings (64-D)
5. **User Vectors**: 18 questions → 36-D → PCA → 28-D
6. **Features**: 28-D user + 64-D perfume + 20 cross-features = 92-D

### Model
- **Algorithm**: LightGBM Ranker
- **Objective**: lambdarank
- **Metric**: NDCG@3
- **Hyperparameter Tuning**: Hyperopt (30 trials)

## Performance Metrics

### Validation Set
- **NDCG@3**: [To be filled after training]
- **Top-1 Accuracy**: [To be filled]
- **Top-3 Accuracy**: [To be filled]

### Test Set
- **NDCG@3**: [To be filled after training]
- **Top-1 Accuracy**: [To be filled]
- **Top-3 Accuracy**: [To be filled]

## Target Achievement

**Target**: val NDCG@3 ≥ 0.87 (≈85% top-3 accuracy)

**Status**: [To be filled after training]

## Worst 5 Failure Cases

1. [Example failure case - user profile vs predicted top-3]
2. [Example failure case]
3. [Example failure case]
4. [Example failure case]
5. [Example failure case]

## Next Steps

See `docs/accuracy_improvements.md` for detailed improvement strategies.

**Priority Improvements**:
1. **Use Real User Collection Data** (Highest Impact: +15-25%)
   - Replace synthetic data with real Fragrantica user collections
   - Map user IDs to actual profiles

2. **Hard Negative Mining** (High Impact: +10-15%)
   - Sample negatives similar to positives (not just random)
   - Makes model learn finer distinctions

3. **Enhanced Feature Engineering** (Medium-High Impact: +8-12%)
   - Add perfume metadata (brand, year, gender, rating)
   - User-perfume interactions (age×year, climate×seasonality)
   - Note-level similarities

4. **Better Embeddings** (Medium Impact: +5-10%)
   - Increase dimensions: 64 → 128 or 256
   - Add brand embeddings
   - Multi-level embeddings

5. **More Training Data** (Medium Impact: +5-8%)
   - Increase users: 1K → 10K
   - More pairs per user: 3 → 10-20
   - More negatives: 4 → 10 (with hard mining)

**Quick Implementation**: Run `scripts/improve_accuracy.py` for Phase 1 improvements.

## Technical Details

### Training Configuration
- **Training Pairs**: [Number] (positive + negative)
- **Train/Val/Test Split**: 80/10/10 by user ID
- **Negative Sampling**: 4 random non-owned perfumes per user
- **Early Stopping**: 50 rounds on val NDCG@3

### Hyperparameters (Best)
- **num_leaves**: [To be filled]
- **max_depth**: [To be filled]
- **learning_rate**: [To be filled]
- **min_child_samples**: [To be filled]
- **feature_fraction**: [To be filled]

### Threshold
- **Optimal Threshold**: [To be filled] (for returning exactly 3 perfumes)

## Conclusion

[Summary of findings and recommendations]

