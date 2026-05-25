import sys
from pathlib import Path

# Ensure project root is in path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from src.features import TelcoFeatureEngineer

# ── Constants ──────────────────────────────────────────────────
PIPELINE_PATH   = Path(__file__).resolve().parent.parent / "models" / "churn_pipeline_final.pkl"
FINAL_THRESHOLD = 0.50

SEGMENT_LABELS = {
    0: "New Struggling",
    1: "Loyal Premium",
    2: "Established At-Risk",
    3: "Stable Budget"
}

RETENTION_ACTIONS = {
    0: "Onboarding call within 7 days + first month discount + service trial",
    1: "Annual contract renewal incentive + VIP loyalty reward",
    2: "Proactive outreach + contract upgrade offer + service bundle discount",
    3: "Periodic check-in + gradual upsell to additional services"
}


# ── Model class ────────────────────────────────────────────────
class ChurnModel:
    def __init__(self):
        self.pipeline  = None
        self.threshold = FINAL_THRESHOLD

    def load(self):
        if not PIPELINE_PATH.exists():
            raise FileNotFoundError(
                f"Pipeline not found at {PIPELINE_PATH}. "
                f"Run notebook and save model first."
            )
        self.pipeline = joblib.load(PIPELINE_PATH)
        print(f"Pipeline loaded from {PIPELINE_PATH}")

    def _get_cluster(self, df: pd.DataFrame) -> pd.Series:
        fitted_segmenter = self.pipeline.named_steps["segmentation"]
        fe_pipe          = Pipeline([("fe", TelcoFeatureEngineer())])
        X_fe             = fe_pipe.fit(df).transform(df)
        return fitted_segmenter.transform(X_fe)["cluster"]

    def predict_single(self, customer: dict) -> dict:
        df                = pd.DataFrame([customer])
        churn_probability = self.pipeline.predict_proba(df)[:, 1][0]
        churn_predicted   = int(churn_probability >= self.threshold)
        priority_score    = round(churn_probability * customer["MonthlyCharges"], 4)
        cluster           = int(self._get_cluster(df).iloc[0])

        return {
            "churn_probability": round(churn_probability, 4),
            "churn_predicted":   churn_predicted,
            "priority_score":    priority_score,
            "cluster":           cluster,
            "segment":           SEGMENT_LABELS.get(cluster, "Unknown"),
            "retention_action":  RETENTION_ACTIONS.get(cluster, "No action defined")
        }

    def predict_batch(self, customers: list[dict]) -> dict:
        df                  = pd.DataFrame(customers)
        churn_probabilities = self.pipeline.predict_proba(df)[:, 1]
        churn_predicted     = (churn_probabilities >= self.threshold).astype(int)
        priority_scores     = churn_probabilities * df["MonthlyCharges"].values
        clusters            = self._get_cluster(df).values

        predictions = []
        for i in range(len(df)):
            cluster = int(clusters[i])
            predictions.append({
                "churn_probability": round(float(churn_probabilities[i]), 4),
                "churn_predicted":   int(churn_predicted[i]),
                "priority_score":    round(float(priority_scores[i]), 4),
                "cluster":           cluster,
                "segment":           SEGMENT_LABELS.get(cluster, "Unknown"),
                "retention_action":  RETENTION_ACTIONS.get(cluster, "No action defined")
            })

        predictions.sort(key=lambda x: x["priority_score"], reverse=True)

        return {
            "total_customers":       len(df),
            "predicted_churners":    int(churn_predicted.sum()),
            "total_revenue_at_risk": round(float(
                (churn_probabilities * df["MonthlyCharges"].values).sum()
            ), 2),
            "predictions":           predictions
        }


# ── Singleton ──────────────────────────────────────────────────
churn_model = ChurnModel()