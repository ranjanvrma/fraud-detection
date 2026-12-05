from fastapi.testclient import TestClient

from api.main import app

TRANSFER_DRAIN = {
    "step": 37,
    "type": "TRANSFER",
    "amount": 9850,
    "sender_balance": 10000,
    "receiver_balance": 0,
}
PAYMENT_OK = {
    "step": 120,
    "type": "PAYMENT",
    "amount": 100,
    "sender_balance": 20000,
    "receiver_balance": 5000,
}


def test_health():
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_returns_expected_shape():
    with TestClient(app) as client:
        response = client.post("/predict", json=TRANSFER_DRAIN)

    assert response.status_code == 200
    body = response.json()

    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert 0.0 <= body["risk_score"] <= 100.0
    assert body["risk_level"] in {"LOW RISK", "MEDIUM RISK", "HIGH RISK"}
    assert isinstance(body["reasons"], list) and len(body["reasons"]) > 0
    assert body["features"]["newbalanceOrig"] == 150


def test_predict_rejects_invalid_type():
    payload = {**TRANSFER_DRAIN, "type": "NOT_A_TYPE"}

    with TestClient(app) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_predict_batch_scores_every_row_in_order():
    with TestClient(app) as client:
        response = client.post(
            "/predict/batch", json={"transactions": [PAYMENT_OK, TRANSFER_DRAIN]}
        )

    assert response.status_code == 200
    results = response.json()["results"]

    assert len(results) == 2
    assert results[0]["risk_level"] == "LOW RISK"
    assert results[1]["risk_score"] > results[0]["risk_score"]


def test_predict_batch_rejects_empty_list():
    with TestClient(app) as client:
        response = client.post("/predict/batch", json={"transactions": []})

    assert response.status_code == 422


def test_model_info_exposes_importances():
    with TestClient(app) as client:
        response = client.get("/model-info")

    assert response.status_code == 200
    body = response.json()
    assert len(body["feature_importances"]) == 12
    assert "amount_to_balance_ratio" in body["feature_importances"]
