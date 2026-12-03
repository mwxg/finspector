import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field, field_validator

from finspector.ml.score_paysim_batch import rank_transactions, score_transactions

MODEL_PATH = Path("artifacts/paysim_logistic.pkl")


class Transaction(BaseModel):
    transaction_id: str
    type: str
    amount: float = Field(ge=0, allow_inf_nan=False)

    @field_validator("type")
    @classmethod
    def validate_type(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("transaction type must not be blank")
        return value


class ReviewQueueRequest(BaseModel):
    transactions: list[Transaction] = Field(min_length=1)
    limit: int = Field(gt=0)


@asynccontextmanager
async def lifespan(app: FastAPI):
    with MODEL_PATH.open("rb") as model_file:
        app.state.model = pickle.load(model_file)
    yield


app = FastAPI(lifespan=lifespan)


@app.post("/review-queue")
def review_queue(payload: ReviewQueueRequest, request: Request):
    transactions = pd.DataFrame(
        [transaction.model_dump() for transaction in payload.transactions]
    )
    scored = score_transactions(request.app.state.model, transactions)
    ranked = rank_transactions(scored, payload.limit)
    return {"transactions": ranked.to_dict(orient="records")}