import torch
from antipneumo.server.aggregation import fedavg

def test_weighted_fedavg():
    a = {"weight": torch.tensor([1.0]), "count": torch.tensor(7)}
    b = {"weight": torch.tensor([3.0]), "count": torch.tensor(7)}
    result = fedavg([{"client_id":"a","round_id":1,"num_samples":1,"state_dict":a},
                     {"client_id":"b","round_id":1,"num_samples":3,"state_dict":b}])
    assert torch.allclose(result["weight"], torch.tensor([2.5]))
    assert result["count"].item() == 7

def test_duplicate_update_rejected():
    state = {"x": torch.tensor([1.0])}
    updates = [{"client_id":"a","round_id":1,"num_samples":1,"state_dict":state}] * 2
    try:
        fedavg(updates)
    except ValueError:
        return
    raise AssertionError("Duplicate update accepted")
