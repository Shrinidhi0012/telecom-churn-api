"""Compare models with cross-validation, track them in MLflow, save the best."""
import json
from pathlib import Path

import joblib
import mlflow
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

from churn.data import load
from churn.model import candidates, make_pipeline

SCORING = ["roc_auc", "f1", "precision", "recall"]
MODEL_PATH = Path("models/model.joblib")


def main():
    X, y = load()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("telco-churn")
    cv = StratifiedKFold(5, shuffle=True, random_state=42)

    results = {}
    for name, estimator in candidates().items():
        scores = cross_validate(make_pipeline(estimator), X_train, y_train,
                                cv=cv, scoring=SCORING)
        results[name] = {f"cv_{m}": float(scores[f"test_{m}"].mean()) for m in SCORING}
        with mlflow.start_run(run_name=name):
            mlflow.log_params(estimator.get_params())
            mlflow.log_metrics(results[name])

    # Pick on cross-validation only; the test set is used once, afterwards.
    best = max(results, key=lambda n: results[n]["cv_roc_auc"])
    pipeline = make_pipeline(candidates()[best]).fit(X_train, y_train)
    proba = pipeline.predict_proba(X_test)[:, 1]
    pred = proba >= 0.5
    test = {
        "test_roc_auc": float(roc_auc_score(y_test, proba)),
        "test_f1": float(f1_score(y_test, pred)),
        "test_precision": float(precision_score(y_test, pred)),
        "test_recall": float(recall_score(y_test, pred)),
    }

    MODEL_PATH.parent.mkdir(exist_ok=True)
    background = pipeline.named_steps["prep"].transform(X_train.sample(200, random_state=42))
    joblib.dump({"pipeline": pipeline, "background": background, "model_name": best},
                MODEL_PATH)
    with mlflow.start_run(run_name=f"best-{best}"):
        mlflow.log_param("model", best)
        mlflow.log_metrics(test)
        mlflow.log_artifact(str(MODEL_PATH))

    report = {"best_model": best, "cross_validation": results, "test": test}
    Path("models/metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
