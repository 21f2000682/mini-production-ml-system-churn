"""Typed request and response contracts for the customer churn API."""
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customer_id: str = Field(min_length=1, max_length=128)
    features: dict[str, Any]


class PredictionResponse(BaseModel):
    customer_id: str
    churn_probability: float = Field(ge=0, le=1)
    decision: Literal["RETENTION_OUTREACH", "STANDARD_MONITORING"]
    threshold: float = Field(ge=0, le=1)
