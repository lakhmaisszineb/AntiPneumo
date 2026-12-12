import torch

def validate_updates(updates):
    if not updates:
        raise ValueError("No updates supplied")
    round_ids = {u["round_id"] for u in updates}
    if len(round_ids) != 1:
        raise ValueError("Updates belong to different rounds")
    clients = [u["client_id"] for u in updates]
    if len(clients) != len(set(clients)):
        raise ValueError("Duplicate client update")
    reference = updates[0]["state_dict"]
    for update in updates:
        if set(update["state_dict"]) != set(reference):
            raise ValueError("Model parameter keys differ")
        for key in reference:
            if update["state_dict"][key].shape != reference[key].shape:
                raise ValueError(f"Shape mismatch for {key}")

def fedavg(updates):
    validate_updates(updates)
    total_samples = sum(int(u["num_samples"]) for u in updates)
    if total_samples <= 0:
        raise ValueError("Invalid sample count")
    result = {}
    for key, reference in updates[0]["state_dict"].items():
        if not torch.is_floating_point(reference) and not torch.is_complex(reference):
            result[key] = reference.detach().cpu().clone()
        else:
            accumulator = torch.zeros_like(reference, dtype=torch.float32)
            for update in updates:
                weight = int(update["num_samples"]) / total_samples
                accumulator.add_(update["state_dict"][key].detach().cpu().float(), alpha=weight)
            result[key] = accumulator
    return result
