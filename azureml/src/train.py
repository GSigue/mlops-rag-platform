"""Training job (committed reference copy).

Run as an Azure ML command job. Logs params + metrics, writes a pickle the
endpoint serves. Uses autolog for version-safe model logging; falls back to the
raw pickle (outputs/model.pkl) which is what gets registered.
"""
import argparse
import pickle
from pathlib import Path

import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n_estimators", type=int, default=100)
    p.add_argument("--max_depth", type=int, default=5)
    args = p.parse_args()

    mlflow.sklearn.autolog(log_models=True)

    with mlflow.start_run():
        X, y = load_iris(return_X_y=True)
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

        model = RandomForestClassifier(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            random_state=42,
        )
        model.fit(Xtr, ytr)

        preds = model.predict(Xte)
        acc = accuracy_score(yte, preds)
        f1 = f1_score(yte, preds, average="macro")
        mlflow.log_metrics({"eval_accuracy": acc, "eval_f1_macro": f1})
        print(f"accuracy={acc:.4f} f1_macro={f1:.4f}")

        out = Path("outputs")
        out.mkdir(exist_ok=True)
        with open(out / "model.pkl", "wb") as f:
            pickle.dump(model, f)


if __name__ == "__main__":
    main()
