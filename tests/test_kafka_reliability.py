from antipneumo.kafka import producer as producer_module


class FakeConfluentProducer:
    def __init__(self, config):
        self.config = config
        self.pending = 0

    def produce(self, topic, key=None, value=None, on_delivery=None):
        self.pending = 1

    def poll(self, timeout):
        return 0

    def flush(self, timeout):
        self.pending = 0
        return self.pending


def test_producer_flush_success(monkeypatch):
    monkeypatch.setattr(producer_module, "Producer", FakeConfluentProducer)
    kafka = producer_module.KafkaProducer("localhost:9092")
    kafka.produce("training-metrics", "client_1", b"{}")
    kafka.flush()
    kafka.close()


def test_producer_flush_pending_raises(monkeypatch):
    class PendingProducer(FakeConfluentProducer):
        def flush(self, timeout):
            return 1

    monkeypatch.setattr(producer_module, "Producer", PendingProducer)
    kafka = producer_module.KafkaProducer("localhost:9092")
    kafka.produce("training-metrics", "client_1", b"{}")
    try:
        kafka.flush()
    except RuntimeError:
        return
    raise AssertionError("Flush timeout was not detected")
