"""Single-resource asynchronous orchestration for persisted FL experiments."""
from __future__ import annotations

import json
import logging
import random
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from torch.utils.data import DataLoader, Dataset
from PIL import Image

from ..cnn.configuration import ArchitectureConfig, DEFAULT_ARCHITECTURE, architecture_summary, build_model
from ..data.preprocessing import get_transform
from ..cnn.train import evaluate
from ..clients.client import FederatedClient
from ..server.coordinator import FederatedCoordinator
from ..evaluation.evaluate import evaluate_model
from ..data.partitioning import iid_partition, non_iid_partition, balanced_partition, unbalanced_partition
from . import registry, storage

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[3]
RUNS_ROOT = ROOT / "models" / "runs"
VERSIONS_ROOT = ROOT / "models" / "versions"
ACTIVE_MODEL_FILE = ROOT / "models" / "active_model.json"
DEFAULT_DATASET_ID = "mmenendezg/pneumonia_x_ray"
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="antipneumo-training")
_future_lock = threading.RLock()
_futures = {}
SAVED_ARCHITECTURE_FILE = ROOT / "config" / "architecture.json"


def saved_architecture():
    try:
        return ArchitectureConfig.model_validate_json(SAVED_ARCHITECTURE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return DEFAULT_ARCHITECTURE


def save_architecture(config: ArchitectureConfig):
    SAVED_ARCHITECTURE_FILE.parent.mkdir(parents=True, exist_ok=True)
    SAVED_ARCHITECTURE_FILE.write_text(config.model_dump_json(indent=2), encoding="utf-8")
    return config


class RunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(default="Federated experiment", min_length=1, max_length=120)
    dataset_id: str = DEFAULT_DATASET_ID
    dataset_version: str | None = None
    client_ids: list[str] | None = None
    rounds: int = Field(default=5, ge=1, le=500)
    local_epochs: int = Field(default=2, ge=1, le=50)
    batch_size: int = Field(default=16, ge=1, le=512)
    learning_rate: float = Field(default=0.001, gt=0, le=1)
    optimizer: Literal["adam", "sgd"] = "adam"
    loss_function: Literal["cross_entropy"] = "cross_entropy"
    aggregation: Literal["fedavg"] = "fedavg"
    client_fraction: float = Field(default=1.0, gt=0, le=1)
    partition_strategy: Literal["iid", "non_iid", "balanced", "unbalanced"] = "iid"
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    min_rounds: int = Field(default=1, ge=1, le=500)
    target_metric: Literal["accuracy", "macro_f1", "loss"] | None = None
    target_value: float | None = Field(default=None, ge=0, le=1_000_000)
    early_stopping_patience: int | None = Field(default=None, ge=1, le=100)
    architecture: ArchitectureConfig = Field(default_factory=saved_architecture)

    @model_validator(mode="after")
    def validate_experiment(self):
        if self.min_rounds > self.rounds:
            raise ValueError("min_rounds cannot exceed rounds")
        if (self.target_metric is None) != (self.target_value is None):
            raise ValueError("target_metric and target_value must be set together")
        if self.target_metric in {"accuracy", "macro_f1"} and self.target_value is not None and self.target_value > 1:
            raise ValueError("Accuracy and Macro-F1 thresholds must be between 0 and 1")
        return self


class FolderImageDataset(Dataset):
    def __init__(self, records: list[dict], base: Path, image_size: int):
        self.records = records
        self.base = base
        self.transform = get_transform(image_size)
        self.label_ids = {"NORMAL": 0, "PNEUMONIA": 1}
        self.labels = [self.label_ids[record["label"]] for record in records]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(self.base / record["path"]) as source:
            image = source.convert("RGB").convert("L")
        return self.transform(image), self.label_ids[record["label"]]


def _cached_hf_splits():
    from datasets import Dataset as HFDataset, config as datasets_config
    cache = Path(datasets_config.HF_DATASETS_CACHE)
    candidates = list(cache.glob("mmenendezg___pneumonia_x_ray/default/0.0.0/*"))
    candidates = [path for path in candidates if path.is_dir() and (path / "pneumonia_x_ray-train.arrow").exists()]
    if not candidates:
        raise RuntimeError("The built-in dataset is not cached. Import a dataset on the Datasets page before training.")
    path = max(candidates, key=lambda item: item.stat().st_mtime)
    splits = {}
    for name in ("train", "validation", "test"):
        arrow = path / f"pneumonia_x_ray-{name}.arrow"
        if arrow.exists():
            splits[name] = HFDataset.from_file(str(arrow))
    return splits


def available_dataset_info():
    managed = registry.list_datasets()
    try:
        splits = _cached_hf_splits()
        counts = {}
        for split_name, split in splits.items():
            distribution = {"NORMAL": 0, "PNEUMONIA": 0}
            for label in split["label"]:
                distribution["NORMAL" if int(label) == 0 else "PNEUMONIA"] += 1
            counts[split_name] = distribution
        managed.append({"dataset_id": DEFAULT_DATASET_ID, "version": "cached", "source": "Hugging Face cache (read-only)",
                        "split_counts": counts, "split_totals": {key: sum(value.values()) for key, value in counts.items()},
                        "total_images": sum(sum(value.values()) for value in counts.values()), "rejected_files": [],
                        "client_distribution": {}, "class_imbalance": {}})
    except Exception as exc:
        log.info("Built-in dataset unavailable: %s", exc)
    return managed


def _load_splits(config: RunConfig):
    managed = registry.get_dataset(config.dataset_id, config.dataset_version) if config.dataset_id != DEFAULT_DATASET_ID else None
    if managed:
        base = registry.dataset_version_dir(config.dataset_id, managed["version"])
        grouped = {split: [item for item in managed["images"] if item["split"] == split]
                   for split in ("train", "validation", "test")}
        train = FolderImageDataset(grouped["train"], base, config.architecture.image_size)
        validation = FolderImageDataset(grouped["validation"], base, config.architecture.image_size) if grouped["validation"] else None
        test = FolderImageDataset(grouped["test"], base, config.architecture.image_size) if grouped["test"] else None
        assigned = [item.get("client_id") for item in grouped["train"]]
        return train, validation, test, assigned, managed
    if config.dataset_id != DEFAULT_DATASET_ID:
        raise ValueError(f"Dataset/version not found: {config.dataset_id} {config.dataset_version or ''}".strip())
    from ..data.dataset import HuggingFaceXRayDataset
    source = _cached_hf_splits()
    train = HuggingFaceXRayDataset(source["train"], config.architecture.classes, config.architecture.image_size)
    validation = HuggingFaceXRayDataset(source["validation"], config.architecture.classes, config.architecture.image_size) if "validation" in source else None
    test = HuggingFaceXRayDataset(source["test"], config.architecture.classes, config.architecture.image_size) if "test" in source else None
    return train, validation, test, [None] * len(train), {"dataset_id": DEFAULT_DATASET_ID, "version": "cached"}


def _partition(train_dataset, client_ids, assigned, strategy, seed):
    if assigned and any(assigned_item is not None for assigned_item in assigned):
        partitions = {client_id: [] for client_id in client_ids}
        alias_map = {}
        for client in registry.list_clients():
            alias_map[client["client_id"]] = client["client_id"]
            alias_map.update({alias: client["client_id"] for alias in client.get("alias_ids", [])})
        unassigned = []
        for index, owner in enumerate(assigned):
            if owner is None:
                unassigned.append(index)
            elif alias_map.get(owner) in partitions:
                partitions[alias_map[owner]].append(index)
            else:
                raise ValueError(f"Imported dataset assigns images to inactive/unknown client '{owner}'")
        empty_clients = [client_id for client_id, indices in partitions.items() if not indices]
        targets = empty_clients or client_ids
        if unassigned:
            split = _partition_indices(train_dataset, len(targets), strategy, seed, unassigned)
            for target_id, shard in zip(targets, split):
                partitions[target_id].extend(shard)
        return [partitions[client_id] for client_id in client_ids]
    return _partition_indices(train_dataset, len(client_ids), strategy, seed)


def _partition_indices(dataset, count, strategy, seed, indices=None):
    indices = list(range(len(dataset))) if indices is None else list(indices)
    if strategy == "unbalanced":
        return unbalanced_partition(indices, count, seed)
    from torch.utils.data import Subset
    subset = Subset(dataset, indices)
    if hasattr(dataset, "labels"):
        subset.labels = [dataset.labels[index] for index in indices]
    if strategy == "iid":
        local_parts = iid_partition(range(len(indices)), count, seed)
        return [[indices[local_index] for local_index in part] for part in local_parts]
    if strategy == "non_iid":
        local_parts = non_iid_partition(subset, count, seed)
        return [[indices[local_index] for local_index in part] for part in local_parts]
    if strategy == "balanced":
        local_parts = balanced_partition(subset, count, seed)
        return [[indices[local_index] for local_index in part] for part in local_parts]
    raise ValueError(f"Unsupported partitioning strategy: {strategy}")


def partition_preview(dataset_id: str, version: str | None, strategy: str, client_ids: list[str] | None = None, seed: int = 42):
    clients_config = registry.list_clients()
    selected = client_ids or [item["client_id"] for item in clients_config if item.get("active", True)]
    if not selected:
        raise ValueError("At least one active client is required")
    config = RunConfig(dataset_id=dataset_id, dataset_version=version, client_ids=selected,
                       partition_strategy=strategy, seed=seed)
    train, _, _, assigned, _ = _load_splits(config)
    partitions = _partition(train, selected, assigned, strategy, seed)
    labels = getattr(train, "labels", None)
    result = []
    for client_id, indices in zip(selected, partitions):
        counts = {"NORMAL": 0, "PNEUMONIA": 0}
        for index in indices:
            label = int(labels[index]) if labels is not None else int(train.split[index]["label"])
            counts["NORMAL" if label == 0 else "PNEUMONIA"] += 1
        result.append({"client_id": client_id, "samples": len(indices), "class_distribution": counts})
    return {"dataset_id": dataset_id, "dataset_version": version or "cached", "strategy": strategy,
            "seed": seed, "clients": result, "total_samples": sum(item["samples"] for item in result)}


def _register_model(run_id: str, artifact: Path, config: RunConfig, metrics: dict | None, dataset: dict):
    VERSIONS_ROOT.mkdir(parents=True, exist_ok=True)
    manifest = {"model_id": run_id, "version": f"run-{run_id[:8]}", "run_id": run_id,
                "created_at": storage.now(), "artifact": str(artifact.relative_to(ROOT)),
                "size_bytes": artifact.stat().st_size, "architecture": config.architecture.model_dump(),
                "architecture_summary": architecture_summary(config.architecture),
                "dataset_id": dataset["dataset_id"], "dataset_version": dataset["version"],
                "classes": config.architecture.classes, "image_size": config.architecture.image_size,
                "preprocessing": "grayscale, resize, tensor, normalize mean=0.5 std=0.5",
                "test_metrics": metrics,
                "python_example": """import torch\nfrom PIL import Image\nfrom antipneumo.cnn.configuration import ArchitectureConfig, build_model\nfrom antipneumo.cnn.inference import predict\npayload = torch.load('model.pth', map_location='cpu', weights_only=True)\nmodel = build_model(ArchitectureConfig.model_validate(payload['architecture']))\nmodel.load_state_dict(payload['state_dict']); model.eval()\nprint(predict(model, Image.open('xray.png').convert('RGB')))"""}
    path = VERSIONS_ROOT / f"{run_id}.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def list_models():
    result = []
    if VERSIONS_ROOT.exists():
        for path in VERSIONS_ROOT.glob("*.json"):
            try:
                result.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                pass
    baseline_path = ROOT / "models" / "global_model" / "final_global_model.pth"
    if baseline_path.is_file():
        result.append({"model_id": "baseline", "version": "baseline-v1", "run_id": None,
                       "created_at": __import__("datetime").datetime.fromtimestamp(baseline_path.stat().st_mtime).astimezone().isoformat(),
                       "artifact": baseline_path.relative_to(ROOT).as_posix(), "size_bytes": baseline_path.stat().st_size,
                       "architecture": DEFAULT_ARCHITECTURE.model_dump(), "dataset_id": DEFAULT_DATASET_ID,
                       "architecture_summary": architecture_summary(DEFAULT_ARCHITECTURE),
                       "dataset_version": "cached", "classes": DEFAULT_ARCHITECTURE.classes,
                       "image_size": 128, "preprocessing": "grayscale, resize 128x128, tensor, normalize mean=0.5 std=0.5",
                       "test_metrics": None, "baseline": True})
    active = active_model_id()
    for item in result:
        item["active"] = item["model_id"] == active
    return sorted(result, key=lambda item: item["created_at"], reverse=True)


def active_model_id():
    try:
        return json.loads(ACTIVE_MODEL_FILE.read_text(encoding="utf-8"))["model_id"]
    except (OSError, KeyError, json.JSONDecodeError):
        return "baseline"


def activate_model(model_id: str):
    if model_id == "baseline":
        artifact = ROOT / "models" / "global_model" / "final_global_model.pth"
        if not artifact.is_file():
            raise KeyError("Baseline model not found")
        ACTIVE_MODEL_FILE.write_text(json.dumps({"model_id": model_id,
                                                 "artifact": artifact.relative_to(ROOT).as_posix()}, indent=2), encoding="utf-8")
        return next(item for item in list_models() if item["model_id"] == "baseline")
    manifest_path = VERSIONS_ROOT / f"{model_id}.json"
    if not manifest_path.is_file():
        raise KeyError("Model version not found")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifact = (ROOT / manifest["artifact"]).resolve()
    if ROOT not in artifact.parents or not artifact.is_file():
        raise ValueError("Model artifact is unavailable")
    ACTIVE_MODEL_FILE.write_text(json.dumps({"model_id": model_id, "artifact": manifest["artifact"]}, indent=2), encoding="utf-8")
    return manifest


def model_artifact(model_id: str):
    if model_id == "baseline":
        manifest = next((item for item in list_models() if item["model_id"] == "baseline"), None)
        if not manifest:
            return None
        return ROOT / manifest["artifact"], manifest
    manifest_path = VERSIONS_ROOT / f"{model_id}.json"
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifact = (ROOT / manifest["artifact"]).resolve()
    if ROOT not in artifact.parents or not artifact.is_file():
        return None
    return artifact, manifest


def run_training(run_id: str, raw_config: dict):
    config = RunConfig.model_validate(raw_config)
    run_root = RUNS_ROOT / run_id
    run_root.mkdir(parents=True, exist_ok=False)
    started = storage.now()
    storage.update_run(run_id, status="running", started_at=started)
    storage.append_log(run_id, f"Starting {config.name}; dataset={config.dataset_id}")
    natural_stop = {"triggered": False}
    artifact = run_root / "final_global_model.pth"
    try:
        if storage.stop_requested(run_id):
            storage.update_run(run_id, status="cancelled", finished_at=storage.now())
            return
        random.seed(config.seed)
        import torch
        torch.manual_seed(config.seed)
        train_data, val_data, test_data, assignments, dataset_meta = _load_splits(config)
        if len(train_data) == 0:
            raise ValueError("Training split contains no images")
        if val_data is None or len(val_data) == 0:
            raise ValueError("A separate validation split is required; test data are never used for tuning")
        clients_config = registry.list_clients()
        client_map = {item["client_id"]: item for item in clients_config}
        selected_ids = config.client_ids or [item["client_id"] for item in clients_config if item.get("active", True)]
        if not selected_ids or len(set(selected_ids)) != len(selected_ids):
            raise ValueError("Select at least one unique client")
        missing = set(selected_ids) - set(client_map)
        inactive = [cid for cid in selected_ids if cid in client_map and not client_map[cid].get("active", True)]
        if missing or inactive:
            raise ValueError(f"Unknown or inactive clients: {sorted(missing | set(inactive))}")
        partitions = _partition(train_data, selected_ids, assignments, config.partition_strategy, config.seed)
        empty = [client_id for client_id, indices in zip(selected_ids, partitions) if not indices]
        if empty:
            raise ValueError(f"Selected clients have no training samples: {empty}")
        clients = [FederatedClient(
            client_id, train_data, indices, val_data,
            batch_size=client_map[client_id].get("batch_size") or config.batch_size,
            local_epochs=client_map[client_id].get("local_epochs") or config.local_epochs,
            name=client_map[client_id].get("name"), seed=config.seed,
        ) for client_id, indices in zip(selected_ids, partitions)]
        validation_loader = DataLoader(val_data, batch_size=config.batch_size, shuffle=False, num_workers=0)
        global_model = build_model(config.architecture)
        coordinator = FederatedCoordinator(clients, rounds=config.rounds, checkpoint_dir=run_root,
                                           run_id=run_id, global_model=global_model)
        best = float("-inf") if config.target_metric != "loss" else float("inf")
        stale_rounds = 0

        def on_round(model, round_id, base_metrics):
            nonlocal best, stale_rounds
            started_eval = time.monotonic()
            validation = evaluate_model(model, validation_loader)
            validation_seconds = time.monotonic() - started_eval
            entry = {"global_validation": validation, "validation_seconds": validation_seconds,
                     "client_participation": list(base_metrics["client_metrics"])}
            storage.save_round(run_id, round_id, {**base_metrics, **entry})
            storage.append_log(run_id, f"Round {round_id}/{config.rounds} — validation macro-F1={validation['macro_f1']:.4f}")
            metric_name = config.target_metric or ("macro_f1" if config.early_stopping_patience else None)
            if metric_name:
                value = validation[metric_name]
                improved = (value <= config.target_value if metric_name == "loss" else value >= config.target_value) if config.target_value is not None else False
                if config.target_metric and improved and round_id >= config.min_rounds:
                    natural_stop["triggered"] = True
                if (value < best - 1e-8) if metric_name == "loss" else (value > best + 1e-8):
                    best, stale_rounds = value, 0
                else:
                    stale_rounds += 1
                if config.early_stopping_patience and round_id >= config.min_rounds and stale_rounds >= config.early_stopping_patience:
                    natural_stop["triggered"] = True
            return entry

        history = coordinator.run(epochs=config.local_epochs, lr=config.learning_rate,
                                  optimizer_name=config.optimizer, client_fraction=config.client_fraction,
                                  seed=config.seed, on_round=on_round,
                                  stop_requested=lambda: storage.stop_requested(run_id) or natural_stop["triggered"])
        was_cancelled = storage.stop_requested(run_id)
        if was_cancelled:
            storage.update_run(run_id, status="cancelled", finished_at=storage.now())
            storage.append_log(run_id, "Stopped after the current round; checkpoint retained in the run directory.")
            return
        final_test = None
        if test_data is not None and len(test_data):
            test_loader = DataLoader(test_data, batch_size=config.batch_size, shuffle=False, num_workers=0)
            final_test = evaluate_model(coordinator.global_model, test_loader)
            storage.update_run(run_id, test_metrics_json=json.dumps(final_test))
        if not history:
            raise RuntimeError("Training stopped before completing a round")
        import torch
        torch.save({"run_id": run_id, "state_dict": coordinator.global_model.state_dict(),
                    "architecture": config.architecture.model_dump(), "classes": config.architecture.classes,
                    "image_size": config.architecture.image_size, "completed_rounds": len(history)}, artifact)
        _register_model(run_id, artifact, config, final_test, dataset_meta)
        storage.update_run(run_id, status="completed", finished_at=storage.now())
        storage.append_log(run_id, f"Completed {len(history)} round(s). Test metrics evaluated once at completion.")
    except Exception as exc:
        log.exception("Experiment %s failed", run_id)
        storage.update_run(run_id, status="failed", finished_at=storage.now(), error=str(exc))
        storage.append_log(run_id, f"ERROR: {exc}")


def create_and_start(raw_config: dict, background=True):
    config = RunConfig.model_validate(raw_config)
    run_id = str(uuid.uuid4())
    storage.create_run(run_id, config.rounds, config.model_dump(mode="json"))
    if background:
        with _future_lock:
            _futures[run_id] = _executor.submit(run_training, run_id, config.model_dump(mode="json"))
        return storage.get_run(run_id)
    run_training(run_id, config.model_dump(mode="json"))
    return storage.get_run(run_id)


def request_cancel(run_id: str):
    run = storage.get_run(run_id)
    if not run:
        raise KeyError("Run not found")
    if run["status"] not in {"pending", "running"}:
        raise ValueError(f"Run cannot be stopped in state {run['status']}")
    storage.request_stop(run_id)
    storage.append_log(run_id, "Stop requested; the current local round will finish before stopping.")
    return storage.get_run(run_id)
