from finspector.ml.paysim import load_paysim, split_paysim

import numpy as np
import argparse
import json
import pickle
from pathlib import Path
from sklearn.metrics import average_precision_score
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


def build_type_only_model() -> Pipeline:
    return make_pipeline(
        OneHotEncoder(handle_unknown="ignore"),
        LogisticRegression(max_iter=300),
    )


def build_type_and_amount_model() -> Pipeline:
    amount_preprocessing = make_pipeline(
        FunctionTransformer(np.log1p),
        StandardScaler(),
    )
    preprocessing = ColumnTransformer(
        [
            ("type", OneHotEncoder(handle_unknown="ignore"), ["type"]),
            ("amount", amount_preprocessing, ["amount"]),
        ]
    )
    return make_pipeline(preprocessing, LogisticRegression(max_iter=300))


def evaluate_scores(transactions, scores, alert_budget=1_000):
    ranked = transactions.assign(score=scores).sort_values(
        "score", ascending=False, kind="stable"
    )
    return {
        "average_precision": average_precision_score(
            transactions["isFraud"], scores
        ),
        "fraud_in_top_alerts": int(
            ranked.head(alert_budget)["isFraud"].sum()
        ),
    }

def run_experiment(csv_path: str | Path, *, model_out: Path | None = None) -> dict:
    # load transactions and split them chronologically by simulated hour
    splits = split_paysim(load_paysim(csv_path))
    train = splits["train"]
    validation = splits["validation"]
    test = splits["test"]

    # learn fraud rates by type from training and keep the overall rate for unseen types
    train_labels = train["isFraud"]
    type_fraud_rates = train.groupby("type")["isFraud"].mean()
    overall_fraud_rate = train_labels.mean()

    # define which inputs each model can use to score a transaction
    type_features = ["type"]
    full_features = ["type", "amount"]

    # fit both models and their preprocessing on the training split
    type_only_model = build_type_only_model()
    type_only_model.fit(train[type_features], train_labels)

    type_and_amount_model = build_type_and_amount_model()
    type_and_amount_model.fit(train[full_features], train_labels)

    # compare the type rule and the model that uses amount on both later splits
    results = {}
    for split_name, rows in [("validation", validation), ("test", test)]:
        rule_scores = rows["type"].map(type_fraud_rates).fillna(overall_fraud_rate)
        full_scores = type_and_amount_model.predict_proba(rows[full_features])[:, 1]

        # record average precision and fraud caught within the alert budget
        results[split_name] = {
            "type_only_rule": evaluate_scores(rows, rule_scores),
            "logistic_type_and_amount": evaluate_scores(rows, full_scores),
        }

    # score the type-only model on validation to measure what adding amount contributes
    type_only_scores = type_only_model.predict_proba(validation[type_features])[:, 1]
    results["validation"]["logistic_type_only"] = evaluate_scores(
        validation, type_only_scores
    )

    if model_out is not None:
        model_out.parent.mkdir(parents=True, exist_ok=True)
        with model_out.open("wb") as model_file:
            pickle.dump(type_and_amount_model, model_file)

    return results

def main():
    parser = argparse.ArgumentParser(description="Train and evaluate PaySim baselines.")
    parser.add_argument("csv_path", type=Path)
    parser.add_argument(
        "--model-out",
        type=Path,
        help="path to save the fitted type-and-amount pipelione",
    )
    args = parser.parse_args()

    results = run_experiment(args.csv_path, model_out=args.model_out)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
