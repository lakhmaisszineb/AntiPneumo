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
python scripts/run_kafka_demo.py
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
- Real training: one federated round completed sequentially across all three simulated clients using 1 local epoch. Final model saved to `models/global_model/final_global_model.pth`.
- Held-out test accuracy: 79.81%; pneumonia precision: 75.68%; recall: 99.74%; F1: 86.06%; loss: 0.3918. Confusion matrix: `[[109,125],[1,389]]`. These results are from one round only and are not a claim of medical validity.
- Tests: 11 passed.
- Kafka: Docker KRaft broker running, all topics created, a metrics message was published and consumed successfully.
- API: health and multipart prediction smoke-tested successfully.
- Spark: PySpark 3.5.10 session starts locally. Kafka Structured Streaming code is implemented; a full Kafka jar-backed streaming run was not used for this final validation.

Core CNN, FedAvg, direct in-process federated orchestration, serialization, API, and local inference are implemented. Remaining work includes multi-round experiments, centralized/local baselines, Kafka-connected federated orchestration, plot generation, and a full Kafka+Spark streaming run.
