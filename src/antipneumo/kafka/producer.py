import logging
try:
    from confluent_kafka import Producer
except Exception:
    Producer = None

log = logging.getLogger(__name__)

class KafkaProducer:
    def __init__(self, bootstrap="localhost:9092"):
        if Producer is None:
            raise RuntimeError("confluent-kafka is not available")
        self.delivery_errors = []
        self.client = Producer({"bootstrap.servers": bootstrap, "enable.idempotence": True,
                                "acks": "all", "socket.timeout.ms": 5000,
                                "message.max.bytes": 10485760})

    def produce(self, topic, key, value):
        self.client.produce(topic, key=key.encode("utf-8") if isinstance(key, str) else key,
                            value=value, on_delivery=self._delivery)
        self.client.poll(0)

    def flush(self, timeout=10):
        remaining = self.client.flush(timeout)
        if remaining:
            raise RuntimeError(f"Kafka flush timed out with {remaining} pending message(s)")
        if self.delivery_errors:
            errors = "; ".join(self.delivery_errors)
            raise RuntimeError(f"Kafka delivery failed: {errors}")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def close(self):
        try:
            self.flush()
        finally:
            self.delivery_errors.clear()

    def _delivery(self, error, message):
        if error:
            log.error("Kafka delivery failed for %s: %s", message.topic(), error)
            self.delivery_errors.append(str(error))
