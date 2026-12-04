"""Request schema checks for the customer churn inference endpoint."""
import pytest
from pydantic import ValidationError

from serving.schemas import PredictionRequest, PredictionResponse


def test_prediction_request_accepts_customer_and_feature_payload():
    request = PredictionRequest(customer_id="cust-001", features={"tenure": 12})
    assert request.customer_id == "cust-001"
    assert request.features["tenure"] == 12


def test_prediction_request_rejects_unexpected_top_level_fields():
    with pytest.raises(ValidationError):
        PredictionRequest(customer_id="cust-001", features={}, debug=True)


def test_prediction_response_requires_valid_probability_range():
    with pytest.raises(ValidationError):
        PredictionResponse(customer_id="cust-001", churn_probability=1.2,
                           decision="RETENTION_OUTREACH", threshold=0.5)
