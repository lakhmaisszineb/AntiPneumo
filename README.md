# AntiPneumo

Experimental federated-learning backend for two-class chest X-ray classification. This project uses a simulated three-hospital setup on one machine; it does not deploy real hospitals or provide a medical diagnosis.

## Dataset

The implementation uses `mmenendezg/pneumonia_x_ray` on Hugging Face. Inspect the real features and class counts before training:

```bash
source .venv/bin/activate
python scripts/inspect_dataset.py
python scripts/prepare_dataset.py
```

The exact split strategy depends on the dataset's own `train`, validation, and test splits. Training is partitioned IID or non-IID for three clients. Validation and test splits are never distributed to client training partitions. Patient-level separation cannot be claimed unless patient identifiers are present.

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
cp .env.example .env
```

`requirements.txt` includes PyTorch without guaranteeing CPU-only wheels. For this environment CPU wheels are installed from the PyTorch CPU index.

## Training

```bash
python scripts/train_centralized.py
python scripts/run_federated.py
```

The final federated model is saved to `models/global_model/final_global_model.pth`.

## Experiment control

Start the complete local application with `./run.sh`, then use the **Manage** menu:

- **CNN architecture** validates a JSON architecture, shows output dimensions and parameter counts, and stores the selected architecture for future runs. The legacy three-block CNN remains the default and loads its existing weights. Custom architectures are data-only configurations; arbitrary Python is never accepted.
- **Clients** maintains the persistent simulated-client roster, local epoch and batch-size overrides, and previews the exact IID, non-IID, balanced, or unbalanced training partition for a selected dataset.
- **Datasets** imports multiple JPEG/PNG/WebP images, or ZIP archives arranged as `train/NORMAL/...`, `validation/PNEUMONIA/...`, and `test/...`. Each import creates a new immutable version; reassignments also create a version. Training, validation, and test paths remain separate.
- **Federated Learning** configures and launches asynchronous runs. SQLite stores run status and round metrics. The global validation set is evaluated after each round, and the test set is evaluated once at completion. Stop requests take effect after the current local round.
- **Runs** shows persisted history and compares completed runs using their final test metrics.
- **Models** retains the bundled baseline and completed run checkpoints. Download a PyTorch checkpoint, its JSON architecture, metadata, and metric report. A run never changes the prediction model; select **Set active** to switch versions.

The cached `mmenendezg/pneumonia_x_ray` dataset is read-only. Imported datasets are stored under `data/managed_datasets/`; SQLite state is in `data/antipneumo.sqlite3`. The dataset has no patient identifiers, so patient-level independence is not claimed. Client execution remains sequential on one machine; Kafka is not started automatically for the in-process FedAvg runner.

The architecture editor supports convolution filters, kernel, stride, padding, activation, max/average/no pooling, batch normalization, dropout, dense widths, and image size. The current dataset/API supports exactly the `NORMAL` and `PNEUMONIA` output classes, Cross Entropy loss, and Adam or SGD. Validation prevents incompatible spatial dimensions and models over 20 million parameters. ONNX export and pause/resume are not implemented.

## CLI

The same persistent registries and runs are available from the terminal:

```bash
python -m antipneumo.cli --help
python -m antipneumo.cli clients list
python -m antipneumo.cli clients add --name hospital_4
python -m antipneumo.cli datasets list
python -m antipneumo.cli datasets import --dataset-id ward-xray --split train --label NORMAL --files /path/to/xray.png
python -m antipneumo.cli train start --clients 3 --rounds 20 --local-epochs 2 --batch-size 32 --learning-rate 0.001
python -m antipneumo.cli train status --run-id RUN_ID
python -m antipneumo.cli train metrics --run-id RUN_ID
python -m antipneumo.cli train stop --run-id RUN_ID
python -m antipneumo.cli experiments compare
python -m antipneumo.cli models list
python -m antipneumo.cli models export --version MODEL_VERSION --format pytorch --output ./export
```

`train start` launches a detached local worker and returns a `run_id`; `train stop` requests a stop after the current round. The same SQLite database prevents simultaneous experiments across the API and CLI.

## Kafka

```bash
docker compose up -d
python scripts/run_kafka_demo.py
python scripts/run_federated.py --rounds 1 --epochs 1 --lr 0.001 --kafka --timeout 180
```

Topics: `model-updates`, `global-model`, `training-metrics`. Kafka is separate from Python training and uses the KRaft single-broker Compose service.

## FastAPI

```bash
uvicorn antipneumo.api.main:app --reload --host 0.0.0.0 --port 8000
curl http://127.0.0.1:8000/health
curl -F "file=@/path/to/xray.png" http://127.0.0.1:8000/api/predict
```

Online mode sends the uploaded image to the backend. Uploaded images are limited to 10 MB and are not permanently stored.

## Local inference

```bash
python local_inference/predict.py --image /path/to/xray.png
```

## Spark

After installing PySpark:

```bash
python -m pip install 'pyspark>=3.5,<4.0'
ANTIPNEUMO_RUN_ID=<new-run-uuid> python scripts/run_spark_streaming.py
```

## Tests

```bash
pytest -q
```

## Status

- Real Kafka two-run isolation is tested with identical round 1 and distinct run UUIDs.
- Spark Kafka connector is tested and filtered to a specific run UUID.
- Comparative results are documented in `PERFORMANCE.md` and `reports/comparative_results.json`.

## Distributed execution limitation

The Kafka coordinator publishes and consumes real messages, but the current simulated clients are invoked sequentially inside the Python coordinator process. Therefore this is a Kafka-integrated prototype, not a cluster of autonomous distributed client processes.
