from pydantic import BaseModel, Field
from typing import Optional


# ── Input — single customer ────────────────────────────────────
class CustomerInput(BaseModel):
    tenure:               int     = Field(..., ge=0,  description="Months with company")
    MonthlyCharges:       float   = Field(..., gt=0,  description="Current monthly bill")
    TotalCharges:         float   = Field(..., ge=0,  description="Total spend to date")
    Contract:             str     = Field(..., description="Month-to-month / One year / Two year")
    PaymentMethod:        str     = Field(..., description="Payment method used")
    InternetService:      str     = Field(..., description="DSL / Fiber optic / No")
    PhoneService:         str     = Field(..., description="Yes / No")
    MultipleLines:        str     = Field(..., description="Yes / No / No phone service")
    OnlineSecurity:       str     = Field(..., description="Yes / No / No internet service")
    OnlineBackup:         str     = Field(..., description="Yes / No / No internet service")
    DeviceProtection:     str     = Field(..., description="Yes / No / No internet service")
    TechSupport:          str     = Field(..., description="Yes / No / No internet service")
    StreamingTV:          str     = Field(..., description="Yes / No / No internet service")
    StreamingMovies:      str     = Field(..., description="Yes / No / No internet service")
    gender:               str     = Field(..., description="Male / Female")
    SeniorCitizen:        int     = Field(..., ge=0, le=1, description="0 or 1")
    Partner:              str     = Field(..., description="Yes / No")
    Dependents:           str     = Field(..., description="Yes / No")
    PaperlessBilling:     str     = Field(..., description="Yes / No")

    class Config:
        json_schema_extra = {
            "example": {
                "tenure":            12,
                "MonthlyCharges":    79.99,
                "TotalCharges":      959.88,
                "Contract":          "Month-to-month",
                "PaymentMethod":     "Electronic check",
                "InternetService":   "Fiber optic",
                "PhoneService":      "Yes",
                "MultipleLines":     "No",
                "OnlineSecurity":    "No",
                "OnlineBackup":      "No",
                "DeviceProtection":  "No",
                "TechSupport":       "No",
                "StreamingTV":       "Yes",
                "StreamingMovies":   "Yes",
                "gender":            "Male",
                "SeniorCitizen":     0,
                "Partner":           "No",
                "Dependents":        "No",
                "PaperlessBilling":  "Yes"
            }
        }


# ── Input — batch (CSV upload) ─────────────────────────────────
class BatchInput(BaseModel):
    customers: list[CustomerInput]


# ── Output — single prediction ─────────────────────────────────
class PredictionOutput(BaseModel):
    churn_probability:  float
    churn_predicted:    int
    priority_score:     float
    cluster:            int
    segment:            str
    retention_action:   str


# ── Output — batch prediction ──────────────────────────────────
class BatchOutput(BaseModel):
    total_customers:        int
    predicted_churners:     int
    total_revenue_at_risk:  float
    predictions:            list[PredictionOutput]


# ── Health check ───────────────────────────────────────────────
class HealthResponse(BaseModel):
    status:  str
    model:   str
    version: str = "1.0.0"