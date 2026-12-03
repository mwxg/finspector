import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline


def score_transactions(model: Pipeline, transactions: pd.DataFrame) -> pd.DataFrame:
    # check that the model inputs are present and the score column is available
    missing = {"type", "amount"} - set(transactions.columns)
    if missing:
        raise ValueError(f"missing required columns: {', '.join(sorted(missing))}")
    if "fraud_score" in transactions.columns:
        raise ValueError("input already contains a fraud_score column")

    # clean the model inputs separately to preserve the original field values
    types = transactions["type"].astype("string").str.strip()
    amounts = pd.to_numeric(transactions["amount"], errors="coerce")

    if types.isna().any() or types.eq("").any():
        raise ValueError("transaction types must not be blank")
    if not (amounts.notna() & np.isfinite(amounts) & amounts.ge(0)).all():
        raise ValueError("amounts must be finite nonnegative numbers")

    # return the output columns even when the input has no rows
    if transactions.empty:
        return transactions.assign(fraud_score=pd.Series(dtype=float))

    # score the batch at once and append the fraud probability for each row
    features = pd.DataFrame({"type": types, "amount": amounts})
    scores = model.predict_proba(features)[:, 1]
    return transactions.assign(fraud_score=scores)

def rank_transactions(scored: pd.DataFrame, limit: int) -> pd.DataFrame:
    # rank by fraud score and keep tied rows in input order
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

    # prevent the output from overwriting the input csv
    if args.input_csv.resolve() == args.output_csv.resolve():
        parser.error("output_csv must be different from input_csv")

    try:
        # read the original fields as text to preserve values like leading zeros
        transactions = pd.read_csv(args.input_csv, dtype=str, keep_default_na=False)
        with args.model_path.open("rb") as model_file:
            model = pickle.load(model_file)
        scored = score_transactions(model, transactions)

        # preserve input order unless the caller requests a review limit
        if args.top is not None:
            scored = rank_transactions(scored, args.top)

        scored.to_csv(args.output_csv, index=False)
    except (OSError, EOFError, pickle.UnpicklingError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
