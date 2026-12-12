"""Terminal management for datasets, clients, architectures, runs, and model versions."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

from .cnn.configuration import ArchitectureConfig, DEFAULT_ARCHITECTURE, architecture_summary
from .experiments import orchestration, registry, storage


def _json(value):
    print(json.dumps(value, indent=2, ensure_ascii=False, default=str))


def _run_config(args):
    config = orchestration.RunConfig().model_dump(mode="json")
    if args.config:
        config.update(json.loads(Path(args.config).read_text(encoding="utf-8")))
    for argument, key in ((args.rounds, "rounds"), (args.local_epochs, "local_epochs"),
                          (args.batch_size, "batch_size"), (args.learning_rate, "learning_rate"),
                          (args.optimizer, "optimizer"), (args.client_fraction, "client_fraction"),
                          (args.partition_strategy, "partition_strategy"), (args.seed, "seed"),
                          (args.min_rounds, "min_rounds"), (args.metric, "target_metric"),
                          (args.threshold, "target_value"), (args.patience, "early_stopping_patience"),
                          (args.dataset_id, "dataset_id"), (args.dataset_version, "dataset_version")):
        if argument is not None:
            config[key] = argument
    if args.architecture:
        config["architecture"] = json.loads(Path(args.architecture).read_text(encoding="utf-8"))
    if args.client_ids:
        config["client_ids"] = [part.strip() for part in args.client_ids.split(",") if part.strip()]
    elif args.clients is not None:
        active = [client["client_id"] for client in registry.list_clients() if client.get("active", True)]
        if args.clients < 1 or args.clients > len(active):
            raise ValueError(f"--clients must be between 1 and {len(active)} (registered active clients)")
        config["client_ids"] = active[:args.clients]
    return orchestration.RunConfig.model_validate(config).model_dump(mode="json")


def _start_cli_run(config):
    run_id = str(uuid.uuid4())
    storage.create_run(run_id, config["rounds"], config)
    root = orchestration.ROOT
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log_handle = (logs / f"experiment-{run_id}.log").open("ab")
    try:
        child = subprocess.Popen(
            [sys.executable, "-m", "antipneumo.cli", "_worker", "--run-id", run_id],
            cwd=root, stdin=subprocess.DEVNULL, stdout=log_handle, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    except Exception as exc:
        log_handle.close()
        storage.update_run(run_id, status="failed", error=str(exc), finished_at=storage.now())
        raise
    log_handle.close()
    storage.append_log(run_id, f"CLI worker started (pid={child.pid}); output: {logs / f'experiment-{run_id}.log'}")
    return {"run_id": run_id, "status": "pending", "worker_pid": child.pid}


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m antipneumo.cli", description="Manage AntiPneumo federated experiments")
    commands = parser.add_subparsers(dest="command", required=True)

    architecture = commands.add_parser("architecture", help="Validate and inspect a JSON CNN architecture")
    architecture_commands = architecture.add_subparsers(dest="action", required=True)
    architecture_commands.add_parser("default", help="Show the compatible default CNN")
    architecture_validate = architecture_commands.add_parser("validate", help="Validate a JSON architecture")
    architecture_validate.add_argument("--config", required=True)
    architecture_save = architecture_commands.add_parser("save", help="Validate and store the default architecture for new runs")
    architecture_save.add_argument("--config", required=True)

    clients = commands.add_parser("clients", help="Manage simulated client definitions")
    client_commands = clients.add_subparsers(dest="action", required=True)
    client_commands.add_parser("list")
    client_add = client_commands.add_parser("add")
    client_add.add_argument("--client-id")
    client_add.add_argument("--name", required=True)
    client_add.add_argument("--local-epochs", type=int)
    client_add.add_argument("--batch-size", type=int)
    client_add.add_argument("--inactive", action="store_true")
    client_delete = client_commands.add_parser("remove", aliases=["delete"])
    client_delete.add_argument("--client-id", required=True)
    client_update = client_commands.add_parser("configure")
    client_update.add_argument("--client-id", required=True)
    client_update.add_argument("--new-id")
    client_update.add_argument("--name")
    client_update.add_argument("--active", choices=("true", "false"))
    client_update.add_argument("--local-epochs", type=int)
    client_update.add_argument("--batch-size", type=int)

    datasets = commands.add_parser("datasets", help="Manage imported, versioned datasets")
    dataset_commands = datasets.add_subparsers(dest="action", required=True)
    dataset_commands.add_parser("list")
    dataset_import = dataset_commands.add_parser("import")
    dataset_import.add_argument("--dataset-id", required=True)
    dataset_import.add_argument("--split", choices=("train", "validation", "test"), required=True)
    dataset_import.add_argument("--label", choices=("NORMAL", "PNEUMONIA"), required=True)
    dataset_import.add_argument("--client-id")
    dataset_import.add_argument("--files", nargs="+", required=True)
    zip_import = dataset_commands.add_parser("import-zip")
    zip_import.add_argument("--dataset-id", required=True)
    zip_import.add_argument("--file", required=True)
    dataset_delete = dataset_commands.add_parser("delete")
    dataset_delete.add_argument("--dataset-id", required=True)
    dataset_delete.add_argument("--version", required=True)
    dataset_delete.add_argument("--confirm", action="store_true")

    train = commands.add_parser("train", help="Create, inspect, and stop experiments")
    train_commands = train.add_subparsers(dest="action", required=True)
    start = train_commands.add_parser("start", help="Start a background experiment and return its run_id")
    start.add_argument("--config")
    start.add_argument("--dataset-id")
    start.add_argument("--dataset-version")
    start.add_argument("--clients", type=int)
    start.add_argument("--client-ids")
    start.add_argument("--rounds", "--max-rounds", dest="rounds", type=int)
    start.add_argument("--local-epochs", "--epochs", dest="local_epochs", type=int)
    start.add_argument("--batch-size", type=int)
    start.add_argument("--learning-rate", "--lr", dest="learning_rate", type=float)
    start.add_argument("--optimizer", choices=("adam", "sgd"))
    start.add_argument("--client-fraction", type=float)
    start.add_argument("--partition-strategy", choices=("iid", "non_iid", "balanced", "unbalanced"))
    start.add_argument("--seed", type=int)
    start.add_argument("--min-rounds", type=int)
    start.add_argument("--metric", choices=("accuracy", "macro_f1", "loss"))
    start.add_argument("--threshold", type=float)
    start.add_argument("--patience", type=int)
    start.add_argument("--architecture", help="Path to architecture JSON")
    status = train_commands.add_parser("status")
    status.add_argument("--run-id", required=True)
    metrics = train_commands.add_parser("metrics")
    metrics.add_argument("--run-id", required=True)
    stop = train_commands.add_parser("stop")
    stop.add_argument("--run-id", required=True)
    train_commands.add_parser("list")
    worker = train_commands.add_parser("_worker", help=argparse.SUPPRESS)
    worker.add_argument("--run-id", required=True)

    experiment = commands.add_parser("experiments", help="Compare finished or running experiments")
    experiment_commands = experiment.add_subparsers(dest="action", required=True)
    comparison = experiment_commands.add_parser("compare")
    comparison.add_argument("--run-ids", nargs="*")

    models = commands.add_parser("models", help="List, activate, and export model versions")
    model_commands = models.add_subparsers(dest="action", required=True)
    model_commands.add_parser("list")
    activate = model_commands.add_parser("activate")
    activate.add_argument("--version", required=True)
    export = model_commands.add_parser("export")
    export.add_argument("--version", required=True)
    export.add_argument("--format", choices=("pytorch",), default="pytorch")
    export.add_argument("--output", default=".")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "architecture":
            config = DEFAULT_ARCHITECTURE if args.action == "default" else ArchitectureConfig.model_validate_json(Path(args.config).read_text())
            if args.action == "save":
                config = orchestration.save_architecture(config)
            _json(architecture_summary(config))
        elif args.command == "clients":
            if args.action == "list":
                _json(registry.list_clients())
            elif args.action == "add":
                client_id = args.client_id or f"hospital_{len(registry.list_clients()) + 1}"
                _json(registry.add_client(client_id, args.name, not args.inactive, args.local_epochs, args.batch_size))
            elif args.action in {"delete", "remove"}:
                _json(registry.delete_client(args.client_id))
            else:
                updates = {key: value for key, value in {"name": args.name, "active": None if args.active is None else args.active == "true",
                                                          "local_epochs": args.local_epochs, "batch_size": args.batch_size,
                                                          "client_id": args.new_id}.items() if value is not None}
                _json(registry.update_client(args.client_id, updates))
        elif args.command == "datasets":
            if args.action == "list":
                _json(orchestration.available_dataset_info())
            elif args.action == "import":
                files = [{"filename": Path(path).name, "content": Path(path).read_bytes()} for path in args.files]
                result = registry.import_images(args.dataset_id, files, args.split, args.label, args.client_id)
                result.update(registry.summarize_dataset(result)); _json(result)
            elif args.action == "import-zip":
                result = registry.import_zip(args.dataset_id, Path(args.file).read_bytes())
                result.update(registry.summarize_dataset(result)); _json(result)
            else:
                if not args.confirm:
                    raise ValueError("Pass --confirm to delete this imported dataset version")
                _json(registry.delete_dataset(args.dataset_id, args.version))
        elif args.command == "train":
            if args.action == "start":
                _json(_start_cli_run(_run_config(args)))
            elif args.action == "_worker":
                run = storage.get_run(args.run_id)
                if not run:
                    raise ValueError("Run not found")
                orchestration.run_training(args.run_id, run["config"])
                result = storage.get_run(args.run_id)
                if result["status"] == "failed":
                    raise RuntimeError(result["error"])
                _json({"run_id": args.run_id, "status": result["status"]})
            elif args.action == "list":
                _json(storage.list_runs())
            elif args.action == "status":
                result = storage.get_run(args.run_id)
                if not result:
                    raise ValueError("Run not found")
                _json(result)
            elif args.action == "metrics":
                result = storage.get_run(args.run_id)
                if not result:
                    raise ValueError("Run not found")
                _json({"rounds": result["metrics"], "test_metrics": result["test_metrics"]})
            else:
                _json(orchestration.request_cancel(args.run_id))
        elif args.command == "experiments":
            runs = storage.list_runs()
            if args.run_ids:
                wanted = set(args.run_ids)
                runs = [run for run in runs if run["run_id"] in wanted]
            _json([{"run_id": run["run_id"], "status": run["status"], "rounds": run["current_round"],
                    "test_metrics": run["test_metrics"]} for run in runs])
        elif args.command == "models":
            if args.action == "list":
                _json(orchestration.list_models())
            elif args.action == "activate":
                model_id = next((item["model_id"] for item in orchestration.list_models() if item["version"] == args.version), args.version)
                _json(orchestration.activate_model(model_id))
            else:
                model_id = next((item["model_id"] for item in orchestration.list_models() if item["version"] == args.version), args.version)
                artifact = orchestration.model_artifact(model_id)
                if artifact is None:
                    raise ValueError("Model version not found")
                source, metadata = artifact
                output = Path(args.output)
                if output.is_dir() or not output.suffix or str(args.output).endswith(("/", "\\")):
                    output.mkdir(parents=True, exist_ok=True)
                    output = output / f"antipneumo-{metadata['version']}.pth"
                else:
                    output.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, output)
                metadata_path = output.with_suffix(".metadata.json")
                metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
                _json({"model": str(output), "metadata": str(metadata_path)})
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
