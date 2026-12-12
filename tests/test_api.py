import io
import pytest
from PIL import Image
from fastapi.testclient import TestClient
from antipneumo.api.main import app
from antipneumo.experiments import registry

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


@pytest.fixture
def isolated_registries(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "REGISTRY_ROOT", tmp_path / "registry")
    monkeypatch.setattr(registry, "CLIENTS_FILE", tmp_path / "registry" / "clients.json")
    monkeypatch.setattr(registry, "DATASETS_ROOT", tmp_path / "datasets")


def test_architecture_configuration_is_validated_by_backend():
    response = client.get("/api/config/architecture/default")
    assert response.status_code == 200
    assert response.json()["architecture"]["conv_blocks"][0]["filters"] == 16
    invalid = client.post("/api/config/architecture/validate", json={"image_size": 32, "conv_blocks": []})
    assert invalid.status_code == 422


def test_clients_can_be_added_configured_and_removed(isolated_registries):
    created = client.post("/api/clients", json={"client_id": "hospital_4", "name": "Hospital 4"})
    assert created.status_code == 201
    updated = client.patch("/api/clients/hospital_4", json={"active": False, "local_epochs": 3})
    assert updated.status_code == 200
    assert updated.json()["active"] is False
    assert updated.json()["local_epochs"] == 3
    assert client.delete("/api/clients/hospital_4").status_code == 200


def test_dataset_upload_keeps_split_and_label_and_delete_requires_confirmation(isolated_registries):
    image = io.BytesIO()
    Image.new("RGB", (40, 32), "red").save(image, format="PNG")
    uploaded = client.post("/api/datasets/upload?dataset_id=api-study&split=validation&label=PNEUMONIA",
                           files=[("files", ("chest.png", image.getvalue(), "image/png"))])
    assert uploaded.status_code == 201
    data = uploaded.json()
    assert data["split_counts"]["validation"]["PNEUMONIA"] == 1
    assert data["images"][0]["split"] == "validation"
    assert data["images"][0]["label"] == "PNEUMONIA"
    assert client.delete("/api/datasets/api-study/v1").status_code == 400
    assert client.delete("/api/datasets/api-study/v1?confirmed=true").status_code == 200


def test_dataset_reassignment_creates_a_new_version(isolated_registries):
    image = io.BytesIO()
    Image.new("RGB", (40, 32), "blue").save(image, format="PNG")
    response = client.post("/api/datasets/upload?dataset_id=assignment-study&split=train&label=NORMAL&client_id=client_1",
                           files=[("files", ("sample.png", image.getvalue(), "image/png"))])
    assert response.status_code == 201
    reassigned = client.post("/api/datasets/assignment-study/v1/reassign",
                             json={"assignments": {"client_1": "client_2"}})
    assert reassigned.status_code == 200
    assert reassigned.json()["version"] == "v2"
    assert reassigned.json()["client_distribution"]["client_2"]["NORMAL"] == 1


def test_partition_preview_reports_real_split_counts(isolated_registries):
    for index, label in enumerate(("NORMAL", "PNEUMONIA", "NORMAL", "PNEUMONIA", "NORMAL", "PNEUMONIA")):
        image = io.BytesIO()
        Image.new("RGB", (40, 32), (index * 20, 40, 80)).save(image, format="PNG")
        response = client.post(f"/api/datasets/upload?dataset_id=preview-study&split=train&label={label}",
                               files=[("files", (f"sample-{index}.png", image.getvalue(), "image/png"))])
        assert response.status_code == 201
    preview = client.get("/api/datasets/partition-preview?dataset_id=preview-study&version=v6&strategy=balanced")
    assert preview.status_code == 200
    result = preview.json()
    assert result["total_samples"] == 6
    assert [item["samples"] for item in result["clients"]] == [2, 2, 2]
    assert all(item["class_distribution"] == {"NORMAL": 1, "PNEUMONIA": 1} for item in result["clients"])
