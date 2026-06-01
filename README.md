# Telco Customer Churn Prediction & Retention API

A machine learning project that segments telecom customers and predicts churn risk,
with a deployed REST API for real-time scoring and retention recommendations.

---

## Project Overview

**Problem:** Customer churn directly impacts revenue. Identifying at-risk customers
early enables targeted retention before they leave.

**Solution:** A segmentation + churn prediction pipeline that:
- Groups customers into 4 behavioral segments
- Predicts churn probability per customer
- Ranks customers by revenue at risk
- Recommends retention actions per segment

---

## Project Structure

```text
├── app/                  # FastAPI application
│   ├── main.py           # API endpoints
│   ├── model.py          # Pipeline loader and scoring logic
│   └── schemas.py        # Input and output data models
├── src/                  # Reusable ML classes
│   ├── features.py       # TelcoFeatureEngineer transformer
│   └── segmentation.py   # KMeansSegmenter transformer
├── models/               # Saved pipeline
├── notebooks/            # Full analysis notebook
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Model Performance

| Metric | Score |
|---|---|
| ROC-AUC | 0.850 |
| Recall | 0.914 |
| Precision | 0.518 |
| F1 | 0.634 |

**Model:** Logistic Regression with custom feature engineering and KMeans segmentation

---

## Customer Segments

| Cluster | Segment | Churn Rate | Retention Action |
|---|---|---|---|
| 0 | New Struggling | 71% | Onboarding call + first month discount |
| 1 | Loyal Premium | 22% | Contract renewal incentive + VIP reward |
| 2 | Established At-Risk | 65% | Proactive outreach + contract upgrade |
| 3 | Stable Budget | 13% | Periodic check-in + upsell |

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Check API status |
| POST | `/predict` | Score single customer |
| POST | `/predict/batch` | Score multiple customers via JSON |
| POST | `/predict/csv` | Score customers from CSV upload |

> Live API will be added after deployment

---

## Run Locally

**1. Clone the repo**

```bash
git clone https://github.com/prasita-dabral/telco-churn-retention.git
cd telco-churn-retention
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Download dataset**

Download from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
and place in `data/`.

**4. Run the notebook**

Open `notebooks/Churn_pred.ipynb` and run all cells to generate
`models/churn_pipeline_final.pkl`.

**5. Start the API**
```bash
python -m uvicorn app.main:app --reload
```

**6. Open docs**
http://127.0.0.1:8000/docs


## Tech Stack

- **ML:** scikit-learn, XGBoost, pandas, numpy, Logistic Regression, Random Forest
- **API:** FastAPI, Uvicorn, Pydantic
- **Deployment:** Render
- **Version Control:** GitHub

---

## Key Design Decisions

- **Logistic Regression over XGBoost** — feature engineering was strong enough
  that LR matched XGBoost on ROC-AUC and outperformed on recall across 5-fold CV
- **KMeans inside pipeline** — segmentation is CV-safe, no data leakage
- **class_weight="balanced"** — handles 26.5% churn imbalance without SMOTE
- **Threshold at 0.50** — confirmed optimal after systematic sweep;
  class_weight already adjusted the decision boundary during training
