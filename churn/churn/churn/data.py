"""Download and clean the IBM Telco Customer Churn dataset."""
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
       "master/data/Telco-Customer-Churn.csv")
CSV = Path("data/telco_churn.csv")

YN = ("Yes", "No")
NET = ("Yes", "No", "No internet service")
CATEGORIES = {
    "gender": ("Female", "Male"),
    "Partner": YN,
    "Dependents": YN,
    "PhoneService": YN,
    "MultipleLines": ("Yes", "No", "No phone service"),
    "InternetService": ("DSL", "Fiber optic", "No"),
    "OnlineSecurity": NET,
    "OnlineBackup": NET,
    "DeviceProtection": NET,
    "TechSupport": NET,
    "StreamingTV": NET,
    "StreamingMovies": NET,
    "Contract": ("Month-to-month", "One year", "Two year"),
    "PaperlessBilling": YN,
    "PaymentMethod": ("Electronic check", "Mailed check",
                      "Bank transfer (automatic)", "Credit card (automatic)"),
}
NUMERIC = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = list(CATEGORIES)
FEATURES = NUMERIC + CATEGORICAL

EXAMPLE = {name: values[0] for name, values in CATEGORIES.items()}
EXAMPLE.update(SeniorCitizen=0, tenure=2, MonthlyCharges=85.5, TotalCharges=171.0,
               InternetService="Fiber optic", OnlineSecurity="No", TechSupport="No",
               PaymentMethod="Electronic check")


def load(path: Path = CSV):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(URL, path)
    df = pd.read_csv(path)
    # New customers (tenure 0) have a blank TotalCharges.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    return df[FEATURES], (df["Churn"] == "Yes").astype(int)
