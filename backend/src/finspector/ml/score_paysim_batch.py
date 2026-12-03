import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline


def score_transactions(model: Pipeline, transactions: pd.DataFrame) -> pd.DataFrame:
    missing = {"type", "amount"} - set(transactions.columns)
    if missing:
        raise ValueError(f"missing required columns: {', '.join(sorted(missing))}")
    if "fraud_score" in transactions.columns:
        raise ValueError("input already contains a fraud_score column")

    types = transactions["type"].astype("string").str.strip()
    amounts = pd.to_numeric(transactions["amount"], errors="coerce")

    if types.isna().any() or types.eq("").any():
        raise ValueError("transaction types must not be blank")
    if not (amounts.notna() & np.isfinite(amounts) & amounts.ge(0)).all():
        raise ValueError("amounts must be finite nonnegative numbers")

    if transactions.empty:
        return transactions.assign(fraud_score=pd.Series(dtype=float))

    features = pd.DataFrame({"type": types, "amount": amounts})
    scores = model.predict_proba(features)[:, 1]
    return transactions.assign(fraud_score=scores)

def rank_transactions(scored: pd.DataFrame, limit: int) -> pd.DataFrame:
    return scored.sort_values("fraud_score", ascending=False, kind="stable").head(limit)

def main():
    parser = argparse.ArgumentParser(description="Score a CSV of PaySim transactions.")
    parser.add_argument("model_path", type=Path)
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("output_csv", type=Path)
    parser.add_argument(
        "--top",
        type=int,
        metavar="N",
        help="write only the N highest-scored transactions",
    )
    args = parser.parse_args()

    if args.top is not None and args.top < 1:
        parser.error("--top must be a positive integer")

    if args.input_csv.resolve() == args.output_csv.resolve():
        parser.error("output_csv must be different from input_csv")

    try:
        transactions = pd.read_csv(args.input_csv, dtype=str, keep_default_na=False)
        with args.model_path.open("rb") as model_file:
            model = pickle.load(model_file)
        scored = score_transactions(model, transactions)

        if args.top is not None:
            scored = rank_transactions(scored, args.top)

        scored.to_csv(args.output_csv, index=False)
    except (OSError, EOFError, pickle.UnpicklingError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()