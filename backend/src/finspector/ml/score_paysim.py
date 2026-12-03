import argparse
import json
import math
import pickle
from pathlib import Path

import pandas as pd
from sklearn.pipeline import Pipeline


def score_transaction(model: Pipeline, transaction_type: str, amount: float) -> float:
    """Return the fitted PaySim model's estimated fraud probability for one transaction.

    Raises ValueError if the transaction type is blank or the amount is negative
    or non-finite.
    """

    transaction_type = transaction_type.strip()
    if not transaction_type:
        raise ValueError("transaction type must not be blank")
    if not math.isfinite(amount) or amount < 0:
        raise ValueError("amount must be a finite nonnegative number")

    transaction = pd.DataFrame([{"type": transaction_type, "amount": amount}])
    return float(model.predict_proba(transaction)[0, 1])

def main():
    parser = argparse.ArgumentParser(description="Score one PaySim transaction.")
    parser.add_argument("model_path", type=Path)
    parser.add_argument("--type", dest="transaction_type", required=True)
    parser.add_argument("--amount", type=float, required=True)
    args = parser.parse_args()

    try:
        with args.model_path.open("rb") as model_file:
            model = pickle.load(model_file)
        score = score_transaction(model, args.transaction_type, args.amount)
    except (OSError, EOFError, pickle.UnpicklingError, ValueError) as error:
        parser.error(str(error))

    print(json.dumps({"fraud_score": score}))


if __name__ == "__main__":
    main()