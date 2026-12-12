import io
import shutil
import zipfile

import pytest
import torch
from PIL import Image

from antipneumo.cnn.configuration import (
    ArchitectureConfig, ConvBlockConfig, DEFAULT_ARCHITECTURE,
    architecture_summary, build_model,
)
from antipneumo.data.partitioning import balanced_partition, iid_partition, non_iid_partition, unbalanced_partition
from antipneumo.experiments import registry, storage
from antipneumo.experiments import orchestration


def png_bytes(color, size=(40, 36)):
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def test_default_architecture_retains_legacy_parameter_layout():
    from antipneumo.cnn.model import PneumoniaCNN
    model = build_model(DEFAULT_ARCHITECTURE)
    old = PneumoniaCNN()
    assert type(model) is PneumoniaCNN
    assert list(model.state_dict()) == list(old.state_dict())
    assert architecture_summary(DEFAULT_ARCHITECTURE)["parameters"] == sum(p.numel() for p in old.parameters())


def test_custom_architecture_shape_and_parameter_limits():
    config = ArchitectureConfig(
        name="small", image_size=64,
        conv_blocks=[ConvBlockConfig(filters=8, kernel_size=5, padding=2, pooling="average", activation="gelu")],
        dense_layers=[16], dense_dropout=0,
    )
    output = build_model(config)(torch.randn(2, 1, 64, 64))
    assert output.shape == (2, 2)
    with pytest.raises(ValueError, match="safety limit"):
        ArchitectureConfig(image_size=512, conv_blocks=[ConvBlockConfig(filters=512, kernel_size=3, padding=1, pooling="none")], dense_layers=[4096])


@pytest.mark.parametrize("partition", [iid_partition, balanced_partition, unbalanced_partition])
def test_partition_strategies_preserve_each_sample(partition):
    parts = partition(range(23), 4, seed=11)
    joined = [sample for client in parts for sample in client]
    assert sorted(joined) == list(range(23))
    assert len(joined) == len(set(joined))


def test_non_iid_partition_is_complete_and_deterministic():
    dataset = [{"label": label} for label in [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]]
    a = non_iid_partition(dataset, 3, seed=17)
    b = non_iid_partition(dataset, 3, seed=17)
    assert a == b
    assert sorted(index for part in a for index in part) == list(range(10))


def test_dataset_import_versions_splits_and_duplicate_checks(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "DATASETS_ROOT", tmp_path / "datasets")
    monkeypatch.setattr(registry, "REGISTRY_ROOT", tmp_path / "registry")
    monkeypatch.setattr(registry, "CLIENTS_FILE", tmp_path / "registry" / "clients.json")
    first = registry.import_images("study", [{"filename": "x.png", "content": png_bytes("red")}], "train", "NORMAL")
    second = registry.import_images("study", [{"filename": "y.png", "content": png_bytes("red")},
                                               {"filename": "z.png", "content": png_bytes("blue")}], "validation", "PNEUMONIA")
    assert first["version"] == "v1"
    assert second["version"] == "v2"
    assert len(second["images"]) == 2
    assert second["rejected"][0]["reason"] == "duplicate"
    assert registry.dataset_stats("study", "v2")["split_totals"] == {"train": 1, "validation": 1, "test": 0}
    assert registry.manifest_file_path("study", "v2", second["images"][-1]["path"]).is_file()


def test_zip_import_rejects_traversal_and_keeps_split_separation(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "DATASETS_ROOT", tmp_path / "datasets")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("train/NORMAL/train.png", png_bytes("red"))
        archive.writestr("validation/PNEUMONIA/val.png", png_bytes("blue"))
    result = registry.import_zip("zip-study", buffer.getvalue())
    stats = registry.summarize_dataset(result)
    assert stats["split_totals"] == {"train": 1, "validation": 1, "test": 0}
    malicious = io.BytesIO()
    with zipfile.ZipFile(malicious, "w") as archive:
        archive.writestr("../../escape/train/NORMAL/bad.png", png_bytes("black"))
    with pytest.raises(ValueError, match="unsafe"):
        registry.import_zip("bad-study", malicious.getvalue())


def test_experiment_metrics_survive_database_reopen(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "runs.sqlite3")
    storage.create_run("run-test", 2, {"dataset_id": "dataset-v1"})
    storage.update_run("run-test", status="running", started_at=storage.now())
    storage.save_round("run-test", 1, {"global_validation": {"macro_f1": 0.8}, "client_metrics": {"client_1": {"num_samples": 6}}})
    reloaded = storage.get_run("run-test")
    assert reloaded["status"] == "running"
    assert reloaded["metrics"][0]["global_validation"]["macro_f1"] == 0.8
    assert reloaded["config"]["dataset_id"] == "dataset-v1"


def test_real_federated_run_persists_round_and_versions_model(tmp_path, monkeypatch):
    root = orchestration.ROOT
    scratch_runs = root / "models" / "test-runs"
    scratch_versions = root / "models" / "test-versions"
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "runs.sqlite3")
    monkeypatch.setattr(registry, "DATASETS_ROOT", tmp_path / "datasets")
    monkeypatch.setattr(registry, "REGISTRY_ROOT", tmp_path / "registry")
    monkeypatch.setattr(registry, "CLIENTS_FILE", tmp_path / "registry" / "clients.json")
    monkeypatch.setattr(orchestration, "RUNS_ROOT", scratch_runs)
    monkeypatch.setattr(orchestration, "VERSIONS_ROOT", scratch_versions)
    monkeypatch.setattr(orchestration, "ACTIVE_MODEL_FILE", tmp_path / "active.json")
    images = [
        ("train", "NORMAL", "n1.png", "#112233"), ("train", "NORMAL", "n2.png", "#223344"),
        ("train", "PNEUMONIA", "p1.png", "#334455"), ("train", "PNEUMONIA", "p2.png", "#445566"),
        ("validation", "NORMAL", "nv.png", "#556677"), ("validation", "PNEUMONIA", "pv.png", "#667788"),
        ("test", "NORMAL", "nt.png", "#778899"), ("test", "PNEUMONIA", "pt.png", "#8899aa"),
    ]
    manifest = None
    for split, label, filename, color in images:
        manifest = registry.import_images("tiny", [{"filename": filename, "content": png_bytes(color)}], split, label)
    config = orchestration.RunConfig(
        name="small integration run", dataset_id="tiny", dataset_version=manifest["version"],
        client_ids=["client_1", "client_2"], rounds=1, local_epochs=1, batch_size=2,
        partition_strategy="balanced", architecture=ArchitectureConfig(
            name="tiny-cnn", image_size=32,
            conv_blocks=[ConvBlockConfig(filters=4, kernel_size=3, padding=1, pooling="max", batch_norm=False)],
            dense_layers=[8], dense_dropout=0,
        ),
    )
    storage.create_run("integration-run", 1, config.model_dump(mode="json"))
    orchestration.run_training("integration-run", config.model_dump(mode="json"))
    result = storage.get_run("integration-run")
    try:
        assert result["status"] == "completed", result["error"]
        assert len(result["metrics"]) == 1
        assert result["metrics"][0]["global_validation"]["confusion_matrix"]
        assert result["test_metrics"]["accuracy"] >= 0
        assert (scratch_versions / "integration-run.json").is_file()
        assert (scratch_runs / "integration-run" / "final_global_model.pth").is_file()
    finally:
        shutil.rmtree(scratch_runs, ignore_errors=True)
        shutil.rmtree(scratch_versions, ignore_errors=True)
