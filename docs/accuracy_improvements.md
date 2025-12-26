# Accuracy Improvement Strategies for ScentCraft

## Current Status
- **Current NDCG@3**: 1.0000 (perfect, but likely due to synthetic data)
- **Training Data**: 6,768 pairs (3,000 positive, 3,768 negative)
- **Features**: 100-D (28-D user + 72-D perfume + 20 cross-features)
- **Model**: LightGBM Ranker with 10 hyperopt trials

## Priority Improvements

### 1. **Use Real User Collection Data** (Highest Impact)
**Current Issue**: Using synthetic user data which may not reflect real preferences.

**Solution**:
- Obtain real Fragrantica user collection data (`fragrantica_users.csv`)
- Map user IDs to actual user profiles
- Use real owned/wishlist pairs instead of synthetic

**Expected Impact**: +15-25% accuracy improvement

**Implementation**:
```python
# In scripts/train_ranker.py, prioritize real data:
if user_collections is not None and not user_collections.empty:
    # Use real user collections
    # Generate user responses based on actual user behavior patterns
```

---

### 2. **Hard Negative Mining** (High Impact)
**Current Issue**: Random negative sampling is too easy - model learns to distinguish obvious mismatches.

**Solution**: Sample negatives that are similar to positives but not owned.

**Implementation**:
```python
def hard_negative_mining(user_vec, positive_perfumes, all_perfumes, n=4):
    """Sample negatives that are similar to positives."""
    # Find perfumes similar to positive ones
    similarities = compute_similarities(user_vec, all_perfumes)
    # Exclude owned perfumes
    candidates = [p for p in all_perfumes if p not in positive_perfumes]
    # Sample from top 20% most similar (hard negatives)
    hard_negatives = sorted(candidates, key=lambda x: similarities[x], reverse=True)[:int(len(candidates)*0.2)]
    return random.sample(hard_negatives, min(n, len(hard_negatives)))
```

**Expected Impact**: +10-15% accuracy improvement

---

### 3. **Enhanced Feature Engineering** (Medium-High Impact)
**Current Issue**: Only 20 cross-features, missing important interactions.

**Add More Features**:
- **Perfume metadata features**:
  - Brand embeddings (one-hot or learned)
  - Launch year (normalized)
  - Gender tag (M/F/U) → one-hot
  - Rating value, rating count
  - Longevity, sillage (if available)

- **User-perfume interactions**:
  - Age group × launch year (vintage preference)
  - Climate × seasonality
  - Exercise frequency × longevity
  - Fashion style × brand category

- **Note-level features**:
  - Top note similarity (cosine)
  - Middle note overlap count
  - Base note Jaccard similarity
  - Accord category matching

**Expected Impact**: +8-12% accuracy improvement

---

### 4. **Better Embeddings** (Medium Impact)
**Current**: 64-D note embeddings, 72-D with molecular features.

**Improvements**:
- **Increase embedding dimensions**: 64 → 128 or 256
- **Add brand embeddings**: Learn brand vectors from co-occurrence
- **Temporal embeddings**: Launch year trends, seasonal patterns
- **Multi-level embeddings**: Perfume-level + note-level + accord-level

**Expected Impact**: +5-10% accuracy improvement

---

### 5. **More Training Data** (Medium Impact)
**Current**: 6,768 pairs from 1,000 synthetic users.

**Improvements**:
- Increase synthetic users: 1,000 → 10,000
- More positive pairs per user: 3 → 10-20
- More negatives per positive: 4 → 10 (with hard mining)
- Data augmentation: Add noise to user vectors, create variations

**Expected Impact**: +5-8% accuracy improvement

---

### 6. **Hyperparameter Tuning** (Medium Impact)
**Current**: 10 trials, limited search space.

**Improvements**:
- Increase trials: 10 → 50-100
- Wider search space:
  - `num_leaves`: [31, 50, 100, 200, 300]
  - `max_depth`: [5, 7, 10, 15, 20]
  - `learning_rate`: [0.01, 0.05, 0.1, 0.2, 0.3]
  - Add `reg_alpha`, `reg_lambda` for regularization
  - Add `subsample`, `colsample_bytree`

**Expected Impact**: +3-7% accuracy improvement

---

### 7. **Ensemble Methods** (Medium Impact)
**Current**: Single LightGBM model.

**Improvements**:
- Train multiple models with different:
  - Random seeds
  - Feature subsets
  - Hyperparameters
- Combine predictions: Average, weighted average, or stacking

**Expected Impact**: +3-5% accuracy improvement

---

### 8. **User Feedback Loop** (Long-term)
**Current**: No feedback mechanism.

**Improvements**:
- Add "thumbs up/down" on recommendations
- Track which recommendations users actually purchase
- Retrain periodically with new feedback
- Use implicit feedback (time spent viewing, clicks)

**Expected Impact**: Continuous improvement over time

---

### 9. **Cold Start Handling** (Important for New Users)
**Current**: All users treated equally.

**Improvements**:
- For new users with few answers: Use demographic-based recommendations
- For new perfumes: Use note-based similarity
- Hybrid approach: Content-based + collaborative filtering

**Expected Impact**: Better recommendations for new users/perfumes

---

### 10. **Contextual Features** (Medium Impact)
**Current**: Static user preferences.

**Add Context**:
- Time of day (morning/evening scents)
- Season (spring/summer/fall/winter)
- Occasion (work/casual/formal)
- Weather (temperature, humidity)

**Expected Impact**: +5-8% accuracy improvement

---

## Implementation Priority

### Phase 1 (Quick Wins - 1-2 days):
1. ✅ Hard negative mining
2. ✅ Enhanced feature engineering (add perfume metadata)
3. ✅ More hyperparameter trials (10 → 50)

### Phase 2 (Medium Effort - 3-5 days):
4. ✅ Better embeddings (increase dimensions, add brand embeddings)
5. ✅ More training data (10K users, more pairs)
6. ✅ Ensemble methods

### Phase 3 (Long-term - 1-2 weeks):
7. ✅ Real user collection data integration
8. ✅ User feedback loop
9. ✅ Contextual features
10. ✅ Cold start handling

---

## Expected Combined Impact

If all improvements are implemented:
- **Baseline**: ~70-75% top-3 accuracy (with real data)
- **After Phase 1**: ~80-85% top-3 accuracy
- **After Phase 2**: ~85-90% top-3 accuracy
- **After Phase 3**: ~90-95% top-3 accuracy

---

## Quick Implementation Script

See `scripts/improve_accuracy.py` for a script that implements Phase 1 improvements.






