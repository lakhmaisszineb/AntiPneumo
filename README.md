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

- `pytest -q`: 17 tests passing.
- Real Kafka two-run isolation tested with identical round 1 and distinct run UUIDs.
- Spark Kafka connector tested and filtered to a specific run UUID.
- Comparative results are documented in `PERFORMANCE.md` and `reports/comparative_results.json`.

## Distributed execution limitation

The Kafka coordinator publishes and consumes real messages, but the current simulated clients are invoked sequentially inside the Python coordinator process. Therefore this is a Kafka-integrated prototype, not a cluster of autonomous distributed client processes.
