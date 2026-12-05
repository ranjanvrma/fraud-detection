import pytest

from fraud_detection.client import FraudBackend

TX = {
    "step": 37,
    "type": "TRANSFER",
    "amount": 9850,
    "sender_balance": 10000,
    "receiver_balance": 0,
}


def test_local_mode_without_api_url():
    backend = FraudBackend(api_url=None)

    result, latency = backend.predict(TX)

    assert backend.last_mode == "local"
    assert result["risk_level"] in {"LOW RISK", "MEDIUM RISK", "HIGH RISK"}
    assert latency >= 0


def test_falls_back_to_local_when_api_unreachable():
    # Port 9 (discard) is closed, so the connection fails immediately.
    backend = FraudBackend(api_url="http://127.0.0.1:9", timeout=1.0)

    assert backend.check() == "local"
    result, _ = backend.predict(TX)

    assert backend.last_mode == "local"
    assert backend.last_error is not None
    assert result["risk_score"] >= 0


def test_batch_and_model_info_local():
    backend = FraudBackend(api_url=None)

    results, _ = backend.predict_batch([TX, TX])
    info = backend.model_info()

    assert len(results) == 2
    assert info["feature_importances"]


@pytest.mark.parametrize("amount, expected", [(100, "LOW RISK")])
def test_small_payment_is_low_risk(amount, expected):
    backend = FraudBackend(api_url=None)
    tx = {**TX, "type": "PAYMENT", "amount": amount, "sender_balance": 20000, "receiver_balance": 5000}

    result, _ = backend.predict(tx)

    assert result["risk_level"] == expected
