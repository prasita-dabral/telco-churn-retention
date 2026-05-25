from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, UploadFile, File
from app.schemas import CustomerInput, BatchInput, PredictionOutput, BatchOutput, HealthResponse
from app.model import churn_model
import pandas as pd
import io


# ── Load pipeline on startup ───────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    churn_model.load()
    yield


# ── App ────────────────────────────────────────────────────────
app = FastAPI(
    title="Telco Churn Prediction API",
    description="Predicts customer churn and recommends retention actions",
    version="1.0.0",
    lifespan=lifespan
)


# ── Health check ───────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse)
def health():
    return {
        "status": "ok",
        "model":  "Logistic Regression — Telco Churn"
    }


# ── Single customer ────────────────────────────────────────────
@app.post("/predict", response_model=PredictionOutput)
def predict(customer: CustomerInput):
    try:
        return churn_model.predict_single(customer.model_dump())
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Batch — JSON ───────────────────────────────────────────────
@app.post("/predict/batch", response_model=BatchOutput)
def predict_batch(batch: BatchInput):
    try:
        return churn_model.predict_batch([c.model_dump() for c in batch.customers])
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/")
def root():
    return {"message": "Telco Churn API is running. Visit /docs for documentation."}

# ── Batch — CSV upload ─────────────────────────────────────────
@app.post("/predict/csv", response_model=BatchOutput)
async def predict_csv(file: UploadFile = File(...)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="File must be a CSV")
    try:
        contents = await file.read()
        df       = pd.read_csv(io.BytesIO(contents))
        if "customerID" in df.columns:
            df.drop("customerID", axis=1, inplace=True)
        return churn_model.predict_batch(df.to_dict(orient="records"))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))