import torch
from antipneumo.kafka.serialization import encode_model_message, decode_model_message, validate_model_metadata


def test_two_runs_same_round_are_isolated():
    state = {"weight": torch.tensor([1.0])}
    run_a = {"run_id": "run-a", "round_id": 1, "model_version": 1, "client_id": "client_1", "num_samples": 10}
    run_b = {"run_id": "run-b", "round_id": 1, "model_version": 1, "client_id": "client_1", "num_samples": 10}

    _, state_a = decode_model_message(encode_model_message(run_a, state))
    payload_b, state_b = decode_model_message(encode_model_message(run_b, state))

    validate_model_metadata(payload_b, expected_run_id="run-b", expected_round_id=1, require_client=True)
    assert payload_b["run_id"] != run_a["run_id"]
    assert torch.allclose(state_a["weight"], state_b["weight"])


def test_wrong_run_or_round_is_rejected():
    metadata = {"run_id": "old", "round_id": 1, "model_version": 1, "client_id": "client_1"}
    try:
        validate_model_metadata(metadata, expected_run_id="new", expected_round_id=1)
    except ValueError:
        pass
    else:
        raise AssertionError("Old run_id was accepted")

    try:
        validate_model_metadata(metadata, expected_run_id="old", expected_round_id=2)
    except ValueError:
        pass
    else:
        raise AssertionError("Wrong round_id was accepted")


def test_missing_isolation_metadata_is_rejected():
    try:
        validate_model_metadata({"round_id": 1, "model_version": 1})
    except ValueError:
        return
    raise AssertionError("Missing run_id was accepted")
