import json, sys, time
sys.path.insert(0, "src")
from antipneumo.kafka.producer import KafkaProducer
from antipneumo.kafka.consumer import KafkaConsumer
from antipneumo.kafka.serialization import encode_model_message, decode_model_message, json_payload

if __name__ == "__main__":
    producer = KafkaProducer()
    payload = {"client_id": "client_1", "round_id": 1, "num_samples": 1,
               "model_version": 1, "training_metrics": {"train_loss": 0.0}}
    producer.produce("model-updates", "client_1", encode_model_message(payload, {}))
    producer.produce("training-metrics", "client_1", json_payload({**payload, "epoch": 1, "timestamp": time.time()}))
    producer.flush()
    print("Published model-updates and training-metrics messages")
