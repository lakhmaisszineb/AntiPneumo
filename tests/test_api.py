from fastapi.testclient import TestClient
from antipneumo.api.main import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_model_info():
    response = client.get("/api/model/info")
    assert response.status_code == 200
    assert response.json()["classes"] == ["NORMAL", "PNEUMONIA"]

def test_prediction_rejects_text_upload():
    response = client.post("/api/predict", files={"file": ("note.txt", b"hello", "text/plain")})
    assert response.status_code == 400

def test_cors_allows_uncommon_frontend_port():
    response = client.options("/api/predict", headers={
        "Origin": "http://127.0.0.1:18473",
        "Access-Control-Request-Method": "POST",
    })
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://127.0.0.1:18473"
