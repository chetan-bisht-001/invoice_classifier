# Invoice Expense Classifier

A production-ready ML system that classifies invoice or expense text into the correct expense category using Machine Learning. Features an interactive **Streamlit dashboard** for predictions, model training, and performance analytics.

---

## Supported Categories

| Category | Example |
|---|---|
| **Logistics** | "Blue Dart courier charges for warehouse delivery" |
| **Office Supplies** | "Printer paper and stationery items" |
| **Cloud/Software** | "AWS monthly cloud hosting bill" |
| **Utilities** | "Monthly electricity bill office" |
| **Travel** | "Flight tickets Mumbai to Delhi" |
| **Inventory** | "Raw material purchase from supplier" |

---

## Project Structure

```
invoice-classifier/
|
├── app/
│   ├── __init__.py          # Package marker
│   ├── main.py              # FastAPI app & route definitions
│   ├── model_loader.py      # Loads .pkl files; exposes predict()
│   ├── schemas.py           # Pydantic request/response models
│   ├── preprocess.py        # Text cleaning & normalization
│   └── streamlit_app.py     # Streamlit dashboard UI
│
├── models/
│   ├── model.pkl            # Best trained classifier (generated)
│   ├── vectorizer.pkl       # Fitted FeatureUnion vectorizer (generated)
│   └── metrics.json         # Training metrics report (generated)
│
├── data/
│   ├── invoice_expense_classification_dataset_1000.csv
│   └── generate_data.py     # Script to recreate the dataset if missing
│
├── training/
│   └── train.py             # Optimized end-to-end training pipeline
│
├── tests/
│   └── test_api.py          # Pytest test suite
│
├── requirements.txt         # Python dependencies
├── .gitignore
└── README.md
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| **Dashboard** | Streamlit + Plotly |
| **API Framework** | FastAPI 0.115 |
| **Server** | Uvicorn |
| **ML** | scikit-learn (TF-IDF FeatureUnion + best-of-4 classifiers) |
| **Data** | pandas, numpy |
| **Serialization** | joblib |
| **Validation** | Pydantic v2 |
| **Testing** | pytest + httpx |

---

## Installation & Setup

### Prerequisites

- Python 3.10 or higher
- pip

### 1. Clone the repository

```bash
git clone https://github.com/your-username/invoice-classifier.git
cd invoice-classifier
```

### 2. Create a virtual environment

```bash
python -m venv .venv

# Linux / macOS
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Train the Model

> **Note:** You must train the model before using the app. Training saves
> `models/vectorizer.pkl`, `models/model.pkl`, and `models/metrics.json`.

```bash
python training/train.py
```

The optimized pipeline will:
1. Load and preprocess the dataset
2. Build Word + Character TF-IDF features via FeatureUnion
3. Evaluate 4 classifiers (Logistic Regression, LinearSVC, Random Forest, Gradient Boosting) with 5-fold cross-validation
4. Run GridSearchCV on the best candidate
5. Report accuracy and save all artefacts

If the CSV dataset is missing, regenerate it first:

```bash
python data/generate_data.py
```

---

## Launch the Streamlit Dashboard

```bash
streamlit run app/streamlit_app.py
```

The dashboard provides three panels:

- **Predict Invoice** — Classify single or batch invoice texts in real-time
- **Performance & Metrics** — Visualize accuracy, confusion matrix, per-class scores
- **Model Training Panel** — Re-train the model with one click from the UI

---

## Run the FastAPI Server (optional)

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

- **Swagger UI:** http://127.0.0.1:8000/docs
- **ReDoc docs:** http://127.0.0.1:8000/redoc

---

## API Reference

### `POST /predict`

```json
{ "text": "AWS monthly cloud hosting bill" }
```

Response:

```json
{ "category": "Cloud/Software", "confidence": 0.97 }
```

### `GET /health`

```json
{ "status": "ok", "model_loaded": true }
```

---

## Run Unit Tests

```bash
pytest tests/test_api.py -v
```

---

## ML Model Details

| Component | Choice | Rationale |
|---|---|---|
| **Vectorizer** | FeatureUnion (Word TF-IDF trigrams + Char TF-IDF 3-5grams) | Captures phrase-level patterns and handles typos/morphological variants |
| **Classifier** | Auto-selected best of LR, LinearSVC, RF, GB | GridSearchCV picks the strongest model with optimal hyperparameters |
| **Train/Test split** | 80% / 20% stratified | Ensures balanced class representation in both splits |
| **Cross-Validation** | 5-Fold Stratified | Robust accuracy estimate across all training folds |

---

## License

MIT License -- free to use, modify, and distribute.
 