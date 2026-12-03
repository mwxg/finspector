# Finspector

Finspector is an end-to-end financial fraud detection platform combining cybersecurity, finance, and machine learning to identify fraudulent transactions and suspicious behavioral patterns. Built with a Next.js frontend and Python backend, the application will compare multiple fraud detection models, visualize financial risk, and provide interactive transaction investigation capabilities. Currently under development, with future plans for real-time transaction monitoring, explainable AI, and security event correlation.

## Backend setup

With uv installed, run this command from the repository root to install the backend and its development dependencies from the lockfile.

```powershell
uv run --project backend --locked --extra dev pytest backend/tests
```

## Train the PaySim baseline

Follow the [PaySim data setup instructions](data/README.md#setup) to save the CSV as `data/raw/paysim.csv`. Then run this command from the repository root:

```powershell
uv run --project backend --locked python -m finspector.ml.train_paysim data/raw/paysim.csv --model-out artifacts/paysim_logistic.pkl
```

The command prints the validation and test metrics as JSON. The optional `--model-out` flag saves the fitted type-and-amount logistic regression pipeline, including its preprocessing. Git ignores the `artifacts/` directory.

## Score a PaySim transaction

From the repository root, use the model exported by the training command to score a transaction by its type and amount.

```powershell
uv run --project backend --locked python -m finspector.ml.score_paysim artifacts/paysim_logistic.pkl --type TRANSFER --amount 500
```
The command prints a JSON object with `fraud_score`, the model's estimated fraud probability between 0 and 1. With the baseline model, the example returns approximately `{"fraud_score": 0.00006229}`.

## Score a PaySim CSV

From the repository root, use the model exported by the training command to score a CSV of transactions.

```powershell
uv run --project backend --locked python -m finspector.ml.score_paysim_batch artifacts/paysim_logistic.pkl artifacts/sample_transactions.csv artifacts/scored_transactions.csv
```
The input CSV must contain `type` and `amount` columns. The command writes a new CSV with the original fields and row order preserved, plus a `fraud_score` column.

Add `--top 1000` to write up to 1,000 transactions in descending fraud score order. Rows with equal scores keep their input order. Omit `--top` to score every row and keep the original order.
