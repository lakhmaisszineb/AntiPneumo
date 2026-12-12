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
