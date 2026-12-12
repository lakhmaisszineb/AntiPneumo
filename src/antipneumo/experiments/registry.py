"""Versioned client and dataset registries; source datasets remain immutable."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import threading
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from PIL import Image

from .storage import ROOT

DATASETS_ROOT = ROOT / "data" / "managed_datasets"
REGISTRY_ROOT = ROOT / "data" / "registry"
CLIENTS_FILE = REGISTRY_ROOT / "clients.json"
_registry_lock = threading.RLock()
LABELS = {"NORMAL": 0, "PNEUMONIA": 1}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def _slug(value: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9_-]+", "-", value.strip()).strip("-_")[:64]
    if not value:
        raise ValueError("Identifier must contain letters or numbers")
    return value


def list_clients():
    REGISTRY_ROOT.mkdir(parents=True, exist_ok=True)
    with _registry_lock:
        if not CLIENTS_FILE.exists():
            CLIENTS_FILE.write_text(json.dumps([
                {"client_id": f"client_{i}", "name": f"Simulated hospital {i}", "active": True,
                 "local_epochs": None, "batch_size": None, "alias_ids": []}
                for i in range(1, 4)
            ], indent=2), encoding="utf-8")
        clients = json.loads(CLIENTS_FILE.read_text(encoding="utf-8"))
        for client in clients:
            client.setdefault("alias_ids", [])
        return clients


def save_clients(clients):
    with _registry_lock:
        REGISTRY_ROOT.mkdir(parents=True, exist_ok=True)
        CLIENTS_FILE.write_text(json.dumps(clients, indent=2), encoding="utf-8")
    return clients


def add_client(client_id: str, name: str, active=True, local_epochs=None, batch_size=None):
    client_id = _slug(client_id)
    with _registry_lock:
        clients = list_clients()
        if any(item["client_id"] == client_id for item in clients):
            raise ValueError("Client ID already exists")
        clients.append({"client_id": client_id, "name": name.strip() or client_id, "active": active,
                        "local_epochs": local_epochs, "batch_size": batch_size, "alias_ids": []})
        return save_clients(clients)


def update_client(client_id: str, updates: dict):
    with _registry_lock:
        clients = list_clients()
        client = next((item for item in clients if item["client_id"] == client_id), None)
        if client is None:
            raise KeyError("Client not found")
        if "client_id" in updates:
            new_id = _slug(updates["client_id"])
            if any(item["client_id"] == new_id and item is not client for item in clients):
                raise ValueError("Client ID already exists")
            old_id = client["client_id"]
            if old_id != new_id:
                client.setdefault("alias_ids", []).append(old_id)
                client["client_id"] = new_id
        client.update({key: value for key, value in updates.items() if key in {"name", "active", "local_epochs", "batch_size"}})
        return save_clients(clients)


def delete_client(client_id: str):
    with _registry_lock:
        clients = list_clients()
        if len(clients) <= 1:
            raise ValueError("At least one client must remain registered")
        remaining = [item for item in clients if item["client_id"] != client_id]
        if len(remaining) == len(clients):
            raise KeyError("Client not found")
        removed = next(item for item in clients if item["client_id"] == client_id)
        ids = {client_id, *removed.get("alias_ids", [])}
        latest_by_dataset = {}
        for dataset in list_datasets():
            latest_by_dataset[dataset["dataset_id"]] = dataset
        for dataset in latest_by_dataset.values():
            if any(item.get("client_id") in ids for item in dataset.get("images", [])):
                raise ValueError("This client owns samples in the latest dataset version. Reassign them before removing the client.")
        return save_clients(remaining)


def dataset_version_dir(dataset_id: str, version: str):
    return DATASETS_ROOT / _slug(dataset_id) / _slug(version)


def _manifest_path(path: Path):
    return path / "manifest.json"


def _new_version(dataset_id: str, source_version: str | None = None):
    base = DATASETS_ROOT / _slug(dataset_id)
    version = 1
    while (base / f"v{version}").exists():
        version += 1
    path = base / f"v{version}"
    path.mkdir(parents=True, exist_ok=False)
    if source_version:
        previous = base / _slug(source_version)
    elif version > 1:
        previous = base / f"v{version - 1}"
    else:
        previous = None
    if previous and previous.is_dir():
        for child in previous.iterdir():
            destination = path / child.name
            shutil.copytree(child, destination) if child.is_dir() else shutil.copy2(child, destination)
    return f"v{version}", path


def list_datasets():
    result = []
    if not DATASETS_ROOT.exists():
        return result
    for manifest in DATASETS_ROOT.glob("*/v*/manifest.json"):
        try:
            item = json.loads(manifest.read_text(encoding="utf-8"))
            item.update(summarize_dataset(item))
            result.append(item)
        except (OSError, json.JSONDecodeError):
            continue
    return sorted(result, key=lambda item: (item["dataset_id"], int(item["version"][1:])))


def get_dataset(dataset_id: str, version: str | None = None):
    versions = [item for item in list_datasets() if item["dataset_id"] == dataset_id]
    if not versions:
        return None
    if version is None:
        return versions[-1]
    return next((item for item in versions if item["version"] == version), None)


def dataset_stats(dataset_id: str, version: str | None = None):
    item = get_dataset(dataset_id, version)
    if not item:
        return None
    item.update(summarize_dataset(item))
    return item


def summarize_dataset(manifest: dict):
    counts = {split: {label: 0 for label in LABELS} for split in ("train", "validation", "test")}
    assigned = defaultdict(lambda: {label: 0 for label in LABELS})
    for record in manifest.get("images", []):
        counts[record["split"]][record["label"]] += 1
        if record.get("client_id"):
            assigned[record["client_id"]][record["label"]] += 1
    totals = {split: sum(classes.values()) for split, classes in counts.items()}
    return {"split_counts": counts, "split_totals": totals, "total_images": sum(totals.values()),
            "rejected_files": manifest.get("rejected", []), "client_distribution": dict(assigned),
            "class_imbalance": {split: abs(classes["NORMAL"] - classes["PNEUMONIA"]) / total if total else 0
                                for split, classes in counts.items() for total in [totals[split]]}}


def _add_image(base: Path, manifest: dict, image_bytes: bytes, filename: str, split: str,
               label: str, client_id: str | None):
    if split not in {"train", "validation", "test"}:
        raise ValueError("Split must be train, validation, or test")
    if label not in LABELS:
        raise ValueError("Label must be NORMAL or PNEUMONIA")
    if len(image_bytes) > 10 * 1024 * 1024:
        raise ValueError(f"{filename}: image exceeds 10 MB")
    digest = hashlib.sha256(image_bytes).hexdigest()
    if digest in manifest["hashes"]:
        manifest["rejected"].append({"filename": filename, "reason": "duplicate"})
        return
    try:
        from io import BytesIO
        with Image.open(BytesIO(image_bytes)) as image:
            image.verify()
        with Image.open(BytesIO(image_bytes)) as image:
            width, height = image.size
            image_format = (image.format or "").lower()
    except Exception as exc:
        manifest["rejected"].append({"filename": filename, "reason": f"invalid image: {exc}"})
        return
    if image_format not in {"jpeg", "png", "webp"}:
        manifest["rejected"].append({"filename": filename, "reason": "only JPEG, PNG, and WebP images are supported"})
        return
    if width < 16 or height < 16 or width > 10000 or height > 10000 or width * height > 100_000_000:
        manifest["rejected"].append({"filename": filename, "reason": "image dimensions must be between 16 and 10000 pixels per side (100 megapixel max)"})
        return
    extension = {"jpeg": ".jpg", "png": ".png", "webp": ".webp"}[image_format]
    safe_name = f"{digest[:16]}{extension}"
    relative = Path(split) / label / safe_name
    target = base / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(image_bytes)
    manifest["hashes"].append(digest)
    manifest["images"].append({"path": relative.as_posix(), "filename": Path(filename).name,
                               "split": split, "label": label, "client_id": client_id,
                               "width": width, "height": height, "bytes": len(image_bytes), "sha256": digest})


def import_images(dataset_id: str, files: list[dict], split: str, label: str, client_id: str | None = None):
    dataset_id = _slug(dataset_id)
    if not files:
        raise ValueError("No image files were uploaded")
    with _registry_lock:
        version, base = _new_version(dataset_id)
        previous_manifest = _manifest_path(base)
        if previous_manifest.exists():
            manifest = json.loads(previous_manifest.read_text(encoding="utf-8"))
            manifest["version"] = version
            manifest["created_at"] = __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()
        else:
            manifest = {"dataset_id": dataset_id, "version": version, "created_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
                        "images": [], "hashes": [], "rejected": []}
        for uploaded in files:
            _add_image(base, manifest, uploaded["content"], uploaded["filename"],
                       uploaded.get("split", split), uploaded.get("label", label),
                       uploaded.get("client_id", client_id))
        manifest["hashes"] = list(set(manifest["hashes"]))
        manifest_path = _manifest_path(base)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def import_zip(dataset_id: str, content: bytes):
    dataset_id = _slug(dataset_id)
    from io import BytesIO
    files = []
    with zipfile.ZipFile(BytesIO(content)) as archive:
        entries = [info for info in archive.infolist() if not info.is_dir()]
        if len(entries) > 5000:
            raise ValueError("ZIP contains more than 5000 files")
        if sum(info.file_size for info in entries) > 500 * 1024 * 1024:
            raise ValueError("Expanded ZIP exceeds 500 MB")
        for info in entries:
            path = PurePosixPath(info.filename)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("ZIP contains an unsafe path")
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            parts = path.parts
            if len(parts) < 3:
                raise ValueError("ZIP layout must be <train|validation|test>/<NORMAL|PNEUMONIA>/<image>")
            split, label = parts[-3].lower(), parts[-2].upper()
            split = "validation" if split in {"val", "valid"} else split
            if split not in {"train", "validation", "test"} or label not in LABELS:
                raise ValueError(f"Invalid ZIP image path: {info.filename}")
            files.append({"filename": path.name, "content": archive.read(info), "split": split, "label": label})
    if not files:
        raise ValueError("ZIP has no images in <split>/<class>/ paths")
    # A ZIP becomes a single immutable version; split labels are retained per file.
    return import_images(dataset_id, files, "train", "NORMAL")


def delete_dataset(dataset_id: str, version: str):
    path = dataset_version_dir(dataset_id, version).resolve()
    root = DATASETS_ROOT.resolve()
    if root not in path.parents or path.name == "":
        raise ValueError("Invalid dataset path")
    manifest = get_dataset(dataset_id, version)
    if not manifest:
        raise KeyError("Dataset version not found")
    shutil.rmtree(path)
    return manifest


def reassign_dataset(dataset_id: str, version: str, assignments: dict[str, str | None]):
    source = get_dataset(dataset_id, version)
    if not source:
        raise KeyError("Dataset version not found")
    with _registry_lock:
        new_version, target = _new_version(dataset_id, source_version=version)
        manifest_path = _manifest_path(target)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for item in manifest["images"]:
            if item.get("client_id") in assignments:
                item["client_id"] = assignments[item["client_id"]]
        manifest["version"] = new_version
        manifest["created_at"] = __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest.update(summarize_dataset(manifest))
    return manifest


def manifest_file_path(dataset_id: str, version: str, relative_path: str):
    base = dataset_version_dir(dataset_id, version).resolve()
    path = (base / relative_path).resolve()
    if base not in path.parents or not path.is_file():
        raise ValueError("Invalid dataset file")
    return path


def class_counts(records):
    return dict(Counter(record["label"] for record in records))
