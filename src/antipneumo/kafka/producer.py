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
        self.client = Producer({"bootstrap.servers": bootstrap, "enable.idempotence": True,
                                "acks": "all", "socket.timeout.ms": 5000,
                                "message.max.bytes": 10485760})
    def produce(self, topic, key, value):
        self.client.produce(topic, key=key.encode("utf-8") if isinstance(key, str) else key,
                            value=value, on_delivery=self._delivery)
        self.client.poll(0)
    def flush(self, timeout=10):
        return self.client.flush(timeout)
    @staticmethod
    def _delivery(error, message):
        if error:
            log.error("Kafka delivery failed: %s", error)
