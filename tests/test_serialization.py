import torch
from antipneumo.kafka.serialization import encode_model_message, decode_model_message

def test_model_message_round_trip():
    state = {"weight": torch.tensor([1.0, 2.0])}
    payload = {"client_id":"client_1","round_id":2,"num_samples":10,"model_version":2}
    decoded_payload, decoded_state = decode_model_message(encode_model_message(payload, state))
    assert decoded_payload["round_id"] == 2
    assert torch.allclose(decoded_state["weight"], state["weight"])
