import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class TelcoFeatureEngineer(BaseEstimator, TransformerMixin):

    def __init__(self):
        self.service_cols = [
            "PhoneService", "MultipleLines",
            "OnlineSecurity", "OnlineBackup", "DeviceProtection",
            "TechSupport", "StreamingTV", "StreamingMovies"
        ]

    def fit(self, X, y=None):
        # Learn ONLY from training data (prevents leakage)
        self.median_monthly_charge_ = X["MonthlyCharges"].median()

        return self

    def transform(self, X):
        df = X.copy()

        # =====================================================
        # 🔹 DEPENDENCY HANDLING
        # =====================================================
        df["has_internet"] = (df["InternetService"] != "No").astype(int)
        df["has_phone"] = (df["PhoneService"] == "Yes").astype(int)

        dependent_cols = [
            "OnlineSecurity", "OnlineBackup", "DeviceProtection",
            "TechSupport", "StreamingTV", "StreamingMovies",
            "MultipleLines"
        ]

        for col in dependent_cols:
            df[col] = df[col].replace({
                "No internet service": "No",
                "No phone service": "No"
            })
        
            
        # =====================================================
        # 🔹 LIFECYCLE FEATURES
        # =====================================================
        df["tenure_stage"] = pd.cut(
            df["tenure"],
            bins=[-1, 12, 24, 48, 72],
            labels=["New", "Early", "Mid", "Loyal"]
        )

        # +1 prevents division by zero for tenure=0 (new customers)
        df["tenure_risk"] = 1 / (df["tenure"] + 1)

        # =====================================================
        # 🔹 ENGAGEMENT FEATURES
        # =====================================================
        df["num_services"] = (df[self.service_cols] == "Yes").sum(axis=1)

        df["engagement_level"] = pd.cut(
            df["num_services"],
            bins=[-1, 2, 5, 8],
            labels=["Low", "Medium", "High"]
        )

        # =====================================================
        # 🔹 RISK FEATURES
        # =====================================================
        df["is_monthly_contract"] = (df["Contract"] == "Month-to-month").astype(int)

        df["is_electronic_payment"] = (
            df["PaymentMethod"] == "Electronic check"
        ).astype(int)

        df["has_support"] = (
            (df["OnlineSecurity"] == "Yes") |
            (df["TechSupport"] == "Yes")
        ).astype(int)

        # =====================================================
        # 🔹 VALUE FEATURES
        # =====================================================
        df["avg_monthly_value"] = np.where(df["tenure"] == 0, df["MonthlyCharges"], df["TotalCharges"] / df["tenure"])

        df["value_segment"] = np.where(
            df["MonthlyCharges"] > self.median_monthly_charge_,
            "High",
            "Low"
        )

        # =====================================================
        # 🔹 INTERACTION FEATURES
        # =====================================================
        high_value = df["MonthlyCharges"] > self.median_monthly_charge_

        df["high_value_risk"] = (
            high_value & (df["is_monthly_contract"] == 1)
        ).astype(int)

        df["new_monthly_user"] = (
            (df["tenure_stage"] == "New") &
            (df["is_monthly_contract"] == 1)
        ).astype(int)

        df["low_engagement_risk"] = (
            (df["engagement_level"] == "Low") &
            (df["tenure"] > 12)
        ).astype(int)

        return df