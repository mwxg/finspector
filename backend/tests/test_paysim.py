import pytest
import pandas as pd

from finspector.ml.paysim import load_paysim, summarize_paysim, split_paysim

from finspector.ml.settings import (
    PAYSIM_TEST_PERCENT,
    PAYSIM_TRAIN_PERCENT,
    PAYSIM_VALIDATION_PERCENT
)


def test_load_and_summarize_paysim(tmp_path):
    path = tmp_path / "paysim.csv"
    path.write_text(
        "step,type,amount,isFraud\n"
        "3,CASH_OUT,12,0\n"
        "1,TRANSFER,20,1\n"
        "3,PAYMENT,2,0\n"
        "2,PAYMENT,4,0\n",
        encoding="utf-8",
    )

    transactions = load_paysim(path)

    assert transactions["step"].tolist() == [3, 1, 3, 2]
    assert transactions["isFraud"].tolist() == [0, 1, 0, 0]
    assert summarize_paysim(transactions) == {
        "transaction_count": 4,
        "fraud_count": 1,
        "fraud_rate": 0.25,
        "min_step": 1,
        "max_step": 3,
    }


@pytest.mark.parametrize(
    "csv_text",
    [
        "step,type,amount\n1,TRANSFER,20\n",
        "step,type,amount,isFraud\n1,TRANSFER,20,2\n",
    ],
    ids=["missing-label-column", "invalid-label"],
)

def test_load_paysim_rejects_invalid_labels(tmp_path, csv_text):
    path = tmp_path / "paysim.csv"
    path.write_text(csv_text, encoding="utf-8")

    with pytest.raises(ValueError, match="isFraud"):
        load_paysim(path)

def test_default_paysim_split_percentages_sum_to_100():
    total = PAYSIM_TRAIN_PERCENT + PAYSIM_VALIDATION_PERCENT + PAYSIM_TEST_PERCENT

    assert total == 100, f"PaySim split percentages add up to {total}, expected 100"

def test_split_paysim_keeps_observed_hours_together_in_order():
    transactions = pd.DataFrame({"step": [90, 7, 1, 21, 10, 5, 30, 9, 20, 7, 2, 10]})

    splits = split_paysim(transactions)

    assert set(splits) == {"train", "validation", "test"}
    assert set(splits["train"]["step"]) == {1, 2, 5, 7, 9, 10}
    assert set(splits["validation"]["step"]) == {20, 21}
    assert set(splits["test"]["step"]) == {30, 90}

    split_indices = [
        index for partition in splits.values() for index in partition.index
    ]
    assert sorted(split_indices) == transactions.index.tolist()