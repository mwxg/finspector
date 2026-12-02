from pathlib import Path
import pandas as pd
import numpy as np
from finspector.ml.settings import (
    PAYSIM_TEST_PERCENT,
    PAYSIM_TRAIN_PERCENT,
    PAYSIM_VALIDATION_PERCENT,
)

REQUIRED_COLUMNS = ("type", "amount", "isFraud", "step")


def load_paysim(path: str | Path) -> pd.DataFrame:
    header = pd.read_csv(path, nrows=0)
    missing = [column for column in REQUIRED_COLUMNS if column not in header.columns]

    if missing:
        raise ValueError(f"Missing required PaySim columns: {', '.join(missing)}")

    transactions = pd.read_csv(path, usecols=list(REQUIRED_COLUMNS))
    _validate_paysim(transactions)

    return transactions.loc[:, list(REQUIRED_COLUMNS)]


def _validate_paysim(transactions: pd.DataFrame) -> None:
    if transactions.empty:
        raise ValueError("PaySim CSV must contain at least one transaction")

    for column in REQUIRED_COLUMNS:
        if transactions[column].isna().any():
            raise ValueError(f"{column} must not contain missing values")

    if transactions["type"].str.strip().eq("").any():
        raise ValueError("type must contain nonblank transaction types")

    amount = pd.to_numeric(transactions["amount"], errors="coerce")
    if not (np.isfinite(amount) & amount.ge(0)).all():
        raise ValueError("amount must contain finite nonnegative numbers")

    labels = pd.to_numeric(transactions["isFraud"], errors="coerce")
    if not labels.isin([0, 1]).all():
        raise ValueError("isFraud must contain only 0 or 1")

    step = pd.to_numeric(transactions["step"], errors="coerce")
    if not (np.isfinite(step) & step.ge(1) & step.mod(1).eq(0)).all():
        raise ValueError("step must contain positive integers")

    transactions["amount"] = amount
    transactions["isFraud"] = labels.astype("int64")
    transactions["step"] = step.astype("int64")

def summarize_paysim(transactions: pd.DataFrame) -> dict[str, int | float]:
    transaction_count = len(transactions)
    fraud_count = int(transactions["isFraud"].sum())

    return {
        "transaction_count": transaction_count,
        "fraud_count": fraud_count,
        "fraud_rate": fraud_count / transaction_count,
        "min_step": int(transactions["step"].min()),
        "max_step": int(transactions["step"].max()),
    }

def split_paysim(transactions: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split validated PaySim transactions by observed hour."""
    steps = pd.Index(transactions["step"].unique()).sort_values()
    train_stop = len(steps) * PAYSIM_TRAIN_PERCENT // 100
    validation_stop = len(steps) * (PAYSIM_TRAIN_PERCENT + PAYSIM_VALIDATION_PERCENT) // 100

    if not 0 < train_stop < validation_stop < len(steps):
        raise ValueError(f"Too few distinct PaySim steps for {PAYSIM_TRAIN_PERCENT}/{PAYSIM_VALIDATION_PERCENT}/{PAYSIM_TEST_PERCENT} split")

    train_end = steps[train_stop - 1]
    validation_end = steps[validation_stop - 1]
    step = transactions["step"]

    return {
        "train": transactions.loc[step <= train_end],
        "validation": transactions.loc[(step > train_end) & (step <= validation_end)],
        "test": transactions.loc[step > validation_end],
    }