# Telecom Customer Churn Prediction API

Predicts whether a telecom customer will churn and explains each prediction with SHAP.
Built with scikit-learn, XGBoost, MLflow, FastAPI, Docker, pytest and GitHub Actions.

## Results

Data: [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d) (7,043 customers), 80/20 stratified split.

| Model | 5-fold CV ROC-AUC |
|---|---|
| XGBoost (selected) | 0.849 |
| Logistic regression | 0.846 |
| Random forest | 0.845 |

Held-out test set: ROC-AUC 0.848, precision 0.68, recall 0.54, F1 0.60 (threshold 0.5).

## Run it (Python 3.12)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python -m churn.train            # downloads data, trains, saves models/model.joblib
pytest -q
uvicorn churn.api:app --reload   # open http://localhost:8000/docs
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

macOS also needs `brew install libomp` for XGBoost.

## Docker

```bash
docker build -t churn-api .      # trains the model during the build
docker run -p 8000:8000 churn-api
```

## API

- `GET /health` reports whether the model is loaded.
- `POST /predict?top_n=5` returns the churn probability and the features that moved it most.
  A positive `impact` pushes towards churn, a negative one away from it.
  Try it with the pre-filled example at `/docs`.

## How it works

1. `churn/data.py` cleans the data (blank `TotalCharges` for new customers becomes 0).
2. `churn/model.py` scales numbers, one-hot encodes categories, and maps SHAP values back to the original features.
3. `churn/train.py` compares three models by cross-validation, logs them to MLflow, and evaluates the winner on the test set.
4. `churn/api.py` validates input with Pydantic and serves predictions.

## Limitations

The three models score very close together, and recall at the default threshold is modest.
A retention team would likely lower the threshold to catch more churners.
