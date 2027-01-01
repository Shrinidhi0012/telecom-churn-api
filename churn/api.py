"""REST API serving churn predictions with per-customer SHAP explanations."""
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ConfigDict, Field, create_model

from churn.data import CATEGORIES, EXAMPLE, FEATURES
from churn.model import explain, make_explainer

Customer = create_model(
    "Customer",
    __config__=ConfigDict(extra="forbid", json_schema_extra={"example": EXAMPLE}),
    SeniorCitizen=(Literal[0, 1], ...),
    tenure=(int, Field(ge=0, le=120)),
    MonthlyCharges=(float, Field(ge=0, le=10_000)),
    TotalCharges=(float, Field(ge=0, le=1_000_000)),
    **{name: (Literal[values], ...) for name, values in CATEGORIES.items()},
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = Path(os.getenv("MODEL_PATH", "models/model.joblib"))
    app.state.bundle = None
    if path.exists():
        bundle = joblib.load(path)
        bundle["explainer"], bundle["units"] = make_explainer(
            bundle["pipeline"], bundle["background"])
        app.state.bundle = bundle
    yield


app = FastAPI(title="Telecom Customer Churn API", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def invalid_input(request, exc):
    errors = [{"loc": e["loc"], "msg": e["msg"]} for e in exc.errors()]
    return JSONResponse({"detail": errors}, status_code=422)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": app.state.bundle is not None}


@app.post("/predict")
def predict(customer: Customer, top_n: int = Query(5, ge=1, le=len(FEATURES))):
    bundle = app.state.bundle
    if bundle is None:
        raise HTTPException(503, "Model not loaded. Run: python -m churn.train")
    data = customer.model_dump()
    probability = float(bundle["pipeline"].predict_proba(pd.DataFrame([data])[FEATURES])[0, 1])
    return {
        "churn_probability": round(probability, 4),
        "will_churn": probability >= 0.5,
        "model": bundle["model_name"],
        "explanation_units": bundle["units"],
        "top_factors": explain(bundle["pipeline"], bundle["explainer"], data, top_n),
    }
