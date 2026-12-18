from fastapi.testclient import TestClient

from api.main import app


def build_sample_transaction() -> dict:
    payload = {f"V{i}": 0.0 for i in range(1, 29)}
    payload["Time"] = 1000.0
    payload["Amount"] = 149.62
    return payload


def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_predict_valid_transaction():
    with TestClient(app) as client:
        response = client.post("/predict", json=build_sample_transaction())
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert isinstance(body["is_fraud"], bool)
    assert body["decision"] in {"APPROVE", "REVIEW", "BLOCK"}
    assert len(body["top_risk_factors"]) == 3


def test_predict_rejects_negative_amount():
    payload = build_sample_transaction()
    payload["Amount"] = -50.0
    with TestClient(app) as client:
        response = client.post("/predict", json=payload)
    assert response.status_code == 422
