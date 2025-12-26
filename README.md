ScentCraft – Data to Scent Recommendations

### Quickstart (local)

From the repo root:

```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
pip install -r requirements.txt
python scripts/build_pca_from_synthetic.py
python scripts/build_graph_embeddings.py
python scripts/combine_datasets.py
python scripts/train_ranker.py
streamlit run app.py
```

Then open `http://localhost:8501`.

### Overview

**ScentCraft** is an end‑to‑end pipeline that turns a short personality and lifestyle questionnaire into **personalized perfume recommendations**.  
It combines questionnaire‑based latent factors (via PCA), perfume note embeddings (Note2Vec), and molecular features, and ranks perfumes with a **LightGBM learning‑to‑rank model**, exposed via a **Streamlit web app**.

### Setup

- **Create and activate a virtual environment** (recommended):

```bash
python -m venv .venv
.venv\Scripts\activate  # on Windows
# source .venv/bin/activate  # on macOS / Linux
```

- **Install dependencies**:

```bash
pip install -r requirements.txt
```

- **Python version**:
  - Docker uses **Python 3.11** (`Dockerfile`), so for best compatibility use **Python 3.11+** locally.

- **Project layout (high‑level)**:
  - **`data/raw/`**: place raw CSV/JSON datasets here.
  - **`data/`**: processed data (e.g. `combined_perfumes.csv`, `questions.json`).
  - **`model/`**: saved models and embeddings (`pca_28.pkl`, `note2vec.pkl`, `perfume_vectors*.pkl`, `lightgbm_ranker.txt`, `threshold.json`).
  - **`scripts/`**: data preparation, feature building, and training scripts.
  - **`src/`**: reusable feature and data‑cleaning utilities.
  - **`app.py`**: Streamlit app entrypoint.

### What the app needs (runtime requirements)

To run `streamlit run app.py`, you need these files:

- **Required**:
  - `model/lightgbm_ranker.txt`
  - `model/threshold.json`
  - `data/questions.json`
  - One of:
    - `model/perfume_vectors_enhanced.pkl` (preferred), or
    - `model/perfume_vectors.pkl` (fallback)

- **Optional (better UI/metadata)**:
  - `fra_cleaned.csv` (used to display name, brand, accords, and Fragrantica URL)

### Milestone 0 – Verify Raw Data Loads

- **Place the following files under `data/raw/`:**
  - `fragrantica_perfumes.csv`
  - `fragrantica_user_collections.csv`
  - `pyrfume_molecules.json`
  - `leffingwell_odor_atlas.csv`

- **Verify raw data**:

```bash
python scripts/verify_raw_data.py
```

- **What it does**:
  - Prints the first 10 rows of each raw file to confirm schema and encoding.
  - Also tries to load pyrfume datasets via `pyrfume.load_data(...)` (so you can rely on pyrfume even if you don’t have local pyrfume CSVs).

### Milestone 1 – Questions + PCA (no external deps)

- **Question bank**:
  - Lives at `data/questions.json` (18 questions).

- **Build PCA from 5,000 synthetic users and save `model/pca_28.pkl`:**

```bash
python scripts/build_pca_from_synthetic.py
```

- **Output artifacts**:
  - `model/pca_28.pkl`

- **Programmatic usage: convert answers → 36‑D → PCA‑28**

```python
from src.features.answers import answers_to_36d_vector, transform_36d_to_pca28

answers = {
    "q1_introvert": 3,
    "q2_novelty": 4,
    "q3_rules": 2,
    "q4_sensitive_art": 5,
    "q5_crowds": 2,
    "q6_daydream": 4,
    "q7_cosy_home": 5,
    "q8_decision_speed": 3,
    "q9_spicy_food": 4,
    "q10_notice_changes": 5,
    "q11_gender": "Male",
    "q12_age": "25-34",
    "q13_climate": "Temperate",
    "q14_day_setting": "Mixed",
    "q15_exercise": "3-4×/wk",
    "q16_evening": "Reading",
    "q17_style": "Minimal/classic",
    "q18_memory": ["mother’s perfume", "nature"],
}

vec36 = answers_to_36d_vector(answers)
vec28 = transform_36d_to_pca28(vec36)
```

### Milestone 2 – Cleaning + Graph + Embeddings

- **Data sources**
  - The embedding script prefers `fra_cleaned.csv` (if present in the repo root).
  - Otherwise it will try `data/raw/fragrantica_perfumes.csv` (or other fallback filenames) or pyrfume datasets.

- **Confirm the files exist**:

```bash
ls data/raw/*.csv
```

- **Build Note2Vec embeddings and perfume vectors (saves to `model/`):**

```bash
python scripts/build_graph_embeddings.py
```

- **Outputs:**
  - `model/note2vec.pkl` – note embeddings (64‑D).
  - `model/perfume_vectors.pkl` – perfume vectors (64‑D; mean of top‑k note embeddings, k=10).
  - `data/synonym_map.csv` – applied during cleaning.

### Milestone 3 – Combine Datasets + Training Pairs + LightGBM Ranker

- **First, combine Fragrantica and pyrfume datasets** (enhances perfume vectors with molecular features):

```bash
python scripts/combine_datasets.py
```

- **This creates:**
  - `data/combined_perfumes.csv` – merged dataset.
  - `model/perfume_vectors_enhanced.pkl` – 72‑D vectors (64‑D note embeddings + 8‑D molecular features).

- **Then train the ranker model:**

```bash
python scripts/train_ranker.py
```

- **Outputs:**
  - `model/lightgbm_ranker.txt` – trained LightGBM ranker.
  - `model/threshold.json` – probability threshold for top‑3 selection.

- **Training notes**
  - If `data/raw/fragrantica_user_collections.csv` exists, training will use it for positive pairs when possible.
  - If user collections are missing, the script generates synthetic users + synthetic positives.
  - Feature vectors are “fixed width”:
    - **92‑D** when using 64‑D perfume vectors
    - **100‑D** when using 72‑D enhanced perfume vectors
  - The script also computes a validation‑driven probability threshold designed to select ~3 perfumes per user on average.

### Milestone 4 – Streamlit Web App ✅

- **Run the app locally**:

```bash
streamlit run app.py
```

- **Or with Docker**:

```bash
docker-compose up
```

- Then open `http://localhost:8501` in your browser.

### Docker (details)

The container runs Streamlit and mounts your local `model/` and `data/` folders into `/app`:

```bash
docker-compose up --build
```

- **Port**: `8501:8501`
- **Mounted volumes**:
  - `./model -> /app/model`
  - `./data -> /app/data`
  - `./fra_cleaned.csv -> /app/fra_cleaned.csv`

### Milestone 5 – Testing & Reporting ✅

- **Run tests**:

```bash
pytest test_app.py test_inference.py -v
```

- **Analysis & reporting**:
  - See `notebooks/eda_and_training.ipynb` for EDA and training exploration.
  - See `REPORT.md` for performance metrics and model insights.

### Troubleshooting

- **`streamlit run app.py` fails with “Error loading models”**
  - Ensure you trained the ranker and generated vectors:
    - `python scripts/build_graph_embeddings.py`
    - `python scripts/combine_datasets.py` (optional but recommended)
    - `python scripts/train_ranker.py`
  - Check required files exist:
    - `model/lightgbm_ranker.txt`
    - `model/threshold.json`
    - `model/perfume_vectors_enhanced.pkl` or `model/perfume_vectors.pkl`

- **CSV decoding errors**
  - `fra_cleaned.csv` is read with fallback encodings (`utf-8`, `latin-1`, `cp1252`, `iso-8859-1`) in both `app.py` and embedding scripts.
  - If you still hit decode issues, re‑export `fra_cleaned.csv` as UTF‑8 (or keep `;` separator consistent).

- **`pyrfume` data not found / cannot download**
  - `scripts/verify_raw_data.py` prints what it can load via `pyrfume.load_data(...)`.
  - If network access is blocked, place pyrfume CSVs in `data/raw/` (`pyrfume_fragrances.csv`, etc.) and re-run.



