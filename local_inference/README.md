# Local AntiPneumo Inference

No Kafka, Spark, or network connection is needed.

```bash
source .venv/bin/activate
python local_inference/predict.py --image /path/to/xray.png
```

The model is experimental and must not be used as an approved medical diagnostic tool.
