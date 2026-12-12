try:
    from confluent_kafka import Consumer
except Exception:
    Consumer = None

class KafkaConsumer:
    def __init__(self, topics, bootstrap="localhost:9092", group="antipneumo"):
        if Consumer is None:
            raise RuntimeError("confluent-kafka is not available")
        self.client = Consumer({"bootstrap.servers": bootstrap, "group.id": group,
                                "enable.auto.commit": False, "auto.offset.reset": "earliest",
                                "fetch.message.max.bytes": 10485760})
        self.client.subscribe(topics)
    def poll(self, timeout=1.0):
        return self.client.poll(timeout)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def close(self):
        self.client.close()
