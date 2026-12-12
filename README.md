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
python scripts/run_spark_streaming.py
```

## Tests

```bash
pytest -q
```

## Status

Core CNN, FedAvg, direct in-process federated orchestration, serialization, API, local inference, and tests are implemented. Docker Kafka and Spark depend on external service availability and must be validated at runtime. Dataset loading and real training require network access and may take substantial disk/CPU time.

## Verified Status

- Environment: Python 3.12 virtual environment with CPU-only PyTorch 2.6.0.
- Dataset: Hugging Face `mmenendezg/pneumonia_x_ray` loaded successfully. Train: 4,187 (`NORMAL` 1,080, `PNEUMONIA` 3,107); validation: 1,045 (`NORMAL` 269, `PNEUMONIA` 776); test: 624 (`NORMAL` 234, `PNEUMONIA` 390).
- Direct federation: one real round completed across all three IID partitions.
- Kafka federation: one real round completed through `global-model` and `model-updates`; real client metrics were published to `training-metrics` and FedAvg completed.
- Kafka broker: Docker KRaft running with 10 MB model payload limits.
- Spark: PySpark 3.5.10 consumed real Kafka metrics with connector `org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.10` and displayed aggregation by round/client.
- API: health and multipart prediction smoke-tested successfully.
- Tests: 12 passed after the class-weight audit test was added.
- Baseline test: 79.81% accuracy, pneumonia recall 99.74%, pneumonia F1 86.06%, `[[109,125],[1,389]]` after one round.
- Class-weight test: 78.69% test accuracy and no normal-recall improvement; retained only as a validated experiment. See `PERFORMANCE.md`.

Remaining work includes multi-round experiments, final comparative JSON/plots, and optional threshold calibration using validation data only.
