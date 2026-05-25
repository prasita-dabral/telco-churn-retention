import joblib
import pandas as pd

FINAL_THRESHOLD = 0.50

# Segment labels — programmatically assigned during training
# Update if cluster profiles shift on retraining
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


def load_pipeline(path: str = "models/churn_pipeline_final.pkl"):
    return joblib.load(path)


def score(df: pd.DataFrame, pipeline, threshold: float = FINAL_THRESHOLD) -> pd.DataFrame:
    """
    Score a dataframe of customers.
    Returns original df with churn_probability, churn_predicted,
    priority_score, cluster, segment, and retention_action columns.
    """
    results                     = df.copy()
    results["churn_probability"] = pipeline.predict_proba(df)[:, 1]
    results["churn_predicted"]   = (results["churn_probability"] >= threshold).astype(int)
    results["priority_score"]    = results["churn_probability"] * df["MonthlyCharges"]

    # Extract cluster from pipeline
    from sklearn.pipeline import Pipeline
    from src.features import TelcoFeatureEngineer

    fitted_segmenter             = pipeline.named_steps["segmentation"]
    fe_pipe                      = Pipeline([("fe", TelcoFeatureEngineer())])
    X_fe                         = fe_pipe.fit(df).transform(df)
    results["cluster"]           = fitted_segmenter.transform(X_fe)["cluster"]
    results["segment"]           = results["cluster"].map(SEGMENT_LABELS)
    results["retention_action"]  = results["cluster"].map(RETENTION_ACTIONS)

    return results.sort_values("priority_score", ascending=False)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python src/predict.py <path_to_csv>")
        sys.exit(1)

    pipeline = load_pipeline()
    df       = pd.read_csv(sys.argv[1])

    # Drop customerID if present
    if "customerID" in df.columns:
        df.drop("customerID", axis=1, inplace=True)

    scored = score(df, pipeline)

    print(f"\nTotal customers scored: {len(scored)}")
    print(f"Predicted churners:     {scored['churn_predicted'].sum()}")
    print(f"\nTop 10 priority customers:\n")
    print(scored[[
        "churn_probability", "priority_score",
        "segment", "retention_action"
    ]].head(10))

    scored.to_csv("retention_priority_list.csv", index=False)
    print("\nSaved: retention_priority_list.csv")