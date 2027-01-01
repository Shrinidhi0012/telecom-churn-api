"""Candidate models, preprocessing and SHAP explanations."""
from collections import defaultdict

import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from churn.data import CATEGORICAL, FEATURES, NUMERIC


def candidates():
    return {
        "logistic_regression": LogisticRegression(max_iter=2000),
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, random_state=42),
        "xgboost": XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, random_state=42),
    }


def make_pipeline(estimator):
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    return Pipeline([("prep", prep), ("model", estimator)])


def make_explainer(pipeline, background):
    model = pipeline.named_steps["model"]
    if isinstance(model, LogisticRegression):
        return shap.LinearExplainer(model, background), "log-odds"
    units = "log-odds" if isinstance(model, XGBClassifier) else "probability"
    return shap.TreeExplainer(model), units


def explain(pipeline, explainer, customer: dict, top_n: int):
    prep = pipeline.named_steps["prep"]
    row = pd.DataFrame([customer])[FEATURES]
    values = np.asarray(explainer.shap_values(prep.transform(row)))
    if values.ndim == 3:  # random forest: (rows, columns, classes)
        values = values[:, :, 1]
    # Add the one-hot columns back together under their original feature.
    categories = prep.named_transformers_["cat"].categories_
    owners = NUMERIC + [n for n, c in zip(CATEGORICAL, categories) for _ in c]
    totals = defaultdict(float)
    for name, value in zip(owners, values[0]):
        totals[name] += float(value)
    top = sorted(totals.items(), key=lambda item: -abs(item[1]))[:top_n]
    return [{"feature": n, "value": customer[n], "impact": round(v, 4)} for n, v in top]
