from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field
from typing import Literal
from pathlib import Path
from collections import Counter, defaultdict
import json, zipfile
from ..cnn.configuration import ArchitectureConfig, DEFAULT_ARCHITECTURE, architecture_summary
from ..experiments import orchestration, registry, storage
from .routes.prediction import predict_upload, load_model, selected_model_path, store

app = FastAPI(title="AntiPneumo API", version="0.1.0", description="Experimental pneumonia X-ray classification backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1):(184[0-9]{2}|185[0-9]{2}|5173|3000)$",
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)
status = {"state": "ready", "current_round": 0, "metrics": []}

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": load_model() is not None}

@app.get("/api/model/info")
def model_info():
    path = Path(selected_model_path())
    model = load_model(str(path))
    selected = path.relative_to(orchestration.ROOT).as_posix()
    architecture = getattr(getattr(model, "config", None), "model_dump", lambda: None)()
    return {"model_path": selected, "image_size": architecture["image_size"] if architecture else 128,
            "classes": architecture["classes"] if architecture else ["NORMAL", "PNEUMONIA"],
            "model_loaded": model is not None, "active_model_id": orchestration.active_model_id()}

@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    return await predict_upload(file)

@app.get("/api/training/status")
def training_status():
    return status

@app.get("/api/training/metrics")
def training_metrics():
    path = Path("models/global_model/training_history.json")
    if path.exists():
        import json
        return json.loads(path.read_text())
    return status["metrics"]


class ClientCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    client_id: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=100)
    active: bool = True
    local_epochs: int | None = Field(default=None, ge=1, le=50)
    batch_size: int | None = Field(default=None, ge=1, le=512)


class ClientUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    client_id: str | None = Field(default=None, min_length=1, max_length=64)
    name: str | None = Field(default=None, min_length=1, max_length=100)
    active: bool | None = None
    local_epochs: int | None = Field(default=None, ge=1, le=50)
    batch_size: int | None = Field(default=None, ge=1, le=512)


class DatasetReassignment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    assignments: dict[str, str | None]


@app.get("/api/config/architecture/default")
def default_architecture():
    return architecture_summary(DEFAULT_ARCHITECTURE)


@app.get("/api/config/architecture")
def current_architecture():
    return architecture_summary(orchestration.saved_architecture())


@app.put("/api/config/architecture")
def save_current_architecture(config: ArchitectureConfig):
    return architecture_summary(orchestration.save_architecture(config))


@app.post("/api/config/architecture/validate")
def validate_architecture(config: ArchitectureConfig):
    return architecture_summary(config)


@app.get("/api/clients")
def clients_list(dataset_id: str | None = None, version: str | None = None):
    clients = registry.list_clients()
    manifest = registry.get_dataset(dataset_id, version) if dataset_id else None
    if manifest:
        counts = manifest.get("client_distribution", {})
        for client in clients:
            class_distribution = {"NORMAL": 0, "PNEUMONIA": 0}
            for owner in [client["client_id"], *client.get("alias_ids", [])]:
                for label_name in class_distribution:
                    class_distribution[label_name] += counts.get(owner, {}).get(label_name, 0)
            client["dataset_samples"] = sum(class_distribution.values())
            client["class_distribution"] = class_distribution
    else:
        for client in clients:
            client["dataset_samples"] = None
            client["class_distribution"] = None
    return clients


@app.post("/api/clients", status_code=201)
def clients_add(payload: ClientCreate):
    try:
        return registry.add_client(**payload.model_dump())[-1]
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.patch("/api/clients/{client_id}")
def clients_update(client_id: str, payload: ClientUpdate):
    try:
        registry.update_client(client_id, payload.model_dump(exclude_unset=True))
        return next(item for item in registry.list_clients() if item["client_id"] == payload.client_id or item["client_id"] == client_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.delete("/api/clients/{client_id}")
def clients_delete(client_id: str):
    try:
        registry.delete_client(client_id)
        return {"deleted": client_id}
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.get("/api/datasets")
def datasets_list():
    # Keep dataset discovery lightweight; image manifests are fetched only when
    # a user opens a particular managed version.
    summaries = []
    for dataset in orchestration.available_dataset_info():
        summary = dict(dataset)
        summary.pop("images", None)
        summary.pop("hashes", None)
        summaries.append(summary)
    return summaries


@app.get("/api/datasets/partition-preview")
def dataset_partition_preview(dataset_id: str, version: str | None = None,
                              strategy: Literal["iid", "non_iid", "balanced", "unbalanced"] = "iid",
                              seed: int = Query(42, ge=0)):
    try:
        return orchestration.partition_preview(dataset_id, version, strategy, seed=seed)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/datasets/{dataset_id}/{version}")
def dataset_details(dataset_id: str, version: str):
    result = registry.dataset_stats(dataset_id, version)
    if not result:
        raise HTTPException(404, "Dataset version not found")
    return result


@app.post("/api/datasets/{dataset_id}/{version}/reassign")
def dataset_reassign(dataset_id: str, version: str, payload: DatasetReassignment):
    current_ids = {item["client_id"] for item in registry.list_clients()}
    invalid = {target for target in payload.assignments.values() if target is not None and target not in current_ids}
    if invalid:
        raise HTTPException(422, f"Unknown target clients: {sorted(invalid)}")
    try:
        return registry.reassign_dataset(dataset_id, version, payload.assignments)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.post("/api/datasets/upload", status_code=201)
async def datasets_upload(dataset_id: str, files: list[UploadFile] = File(...), split: str = Query("train"),
                          label: str = Query("NORMAL"), client_id: str | None = Query(None)):
    if len(files) > 100:
        raise HTTPException(413, "Upload batches are limited to 100 images")
    if client_id and not any(item["client_id"] == client_id for item in registry.list_clients()):
        raise HTTPException(422, "Unknown client_id")
    try:
        uploaded = []
        batch_bytes = 0
        for file in files:
            content = await file.read(10 * 1024 * 1024 + 1)
            if len(content) > 10 * 1024 * 1024:
                raise ValueError(f"{file.filename}: image exceeds 10 MB")
            batch_bytes += len(content)
            if batch_bytes > 200 * 1024 * 1024:
                raise HTTPException(413, "Upload batch exceeds 200 MB")
            uploaded.append({"filename": file.filename or "image", "content": content})
        result = registry.import_images(dataset_id, uploaded, split, label, client_id)
        result.update(registry.summarize_dataset(result))
        return result
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/api/datasets/upload-zip", status_code=201)
async def datasets_upload_zip(dataset_id: str, file: UploadFile = File(...)):
    content = await file.read(500 * 1024 * 1024 + 1)
    if len(content) > 500 * 1024 * 1024:
        raise HTTPException(413, "ZIP exceeds 500 MB")
    try:
        result = registry.import_zip(dataset_id, content)
        result.update(registry.summarize_dataset(result))
        return result
    except (ValueError, zipfile.BadZipFile) as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/datasets/{dataset_id}/{version}/images/{relative_path:path}")
def dataset_image(dataset_id: str, version: str, relative_path: str):
    try:
        path = registry.manifest_file_path(dataset_id, version, relative_path)
    except ValueError as exc:
        raise HTTPException(404, "Dataset image not found") from exc
    return FileResponse(path)


@app.delete("/api/datasets/{dataset_id}/{version}")
def datasets_delete(dataset_id: str, version: str, confirmed: bool = Query(False)):
    if not confirmed:
        raise HTTPException(400, "Set confirmed=true after user confirmation")
    try:
        registry.delete_dataset(dataset_id, version)
        return {"deleted": dataset_id, "version": version}
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.post("/api/experiments", status_code=202)
def experiment_start(payload: orchestration.RunConfig):
    try:
        return orchestration.create_and_start(payload.model_dump(mode="json"), background=True)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/experiments")
def experiments_list():
    return storage.list_runs()


@app.get("/api/experiments/{run_id}")
def experiment_get(run_id: str):
    result = storage.get_run(run_id)
    if not result:
        raise HTTPException(404, "Experiment not found")
    return result


@app.get("/api/experiments/{run_id}/metrics")
def experiment_metrics(run_id: str):
    result = storage.get_run(run_id)
    if not result:
        raise HTTPException(404, "Experiment not found")
    return {"run_id": run_id, "rounds": result["metrics"], "test_metrics": result["test_metrics"]}


@app.post("/api/experiments/{run_id}/stop")
def experiment_stop(run_id: str):
    try:
        return orchestration.request_cancel(run_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@app.get("/api/models")
def models_list():
    return orchestration.list_models()


@app.post("/api/models/{model_id}/activate")
def models_activate(model_id: str):
    try:
        item = orchestration.activate_model(model_id)
        store.model, store.model_path = None, None
        return item
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.get("/api/models/{model_id}/download")
def models_download(model_id: str):
    item = orchestration.model_artifact(model_id)
    if item is None:
        raise HTTPException(404, "Model version not found")
    path, metadata = item
    return FileResponse(path, filename=f"antipneumo-{metadata['version']}.pth", media_type="application/octet-stream")


@app.get("/api/models/{model_id}/config")
def models_config(model_id: str):
    item = orchestration.model_artifact(model_id)
    if item is None:
        raise HTTPException(404, "Model version not found")
    return item[1]["architecture"]


@app.get("/api/models/{model_id}/metadata")
def models_metadata(model_id: str):
    item = orchestration.model_artifact(model_id)
    if item is None:
        raise HTTPException(404, "Model version not found")
    return item[1]


@app.get("/api/models/{model_id}/metrics")
def models_metrics(model_id: str):
    item = orchestration.model_artifact(model_id)
    if item is None:
        raise HTTPException(404, "Model version not found")
    return item[1]["test_metrics"]
