import random
from collections import defaultdict


def iid_partition(indices, num_clients=3, seed=42):
    rng = random.Random(seed)
    indices = list(indices)
    rng.shuffle(indices)
    return [indices[i::num_clients] for i in range(num_clients)]


def non_iid_partition(dataset, num_clients=3, seed=42):
    rng = random.Random(seed)
    by_label = defaultdict(list)
    for i, row in enumerate(dataset):
        by_label[int(row["label"])].append(i)
    parts = [[] for _ in range(num_clients)]
    labels = sorted(by_label)
    # Repeated label-major allocation produces deliberately skewed hospital distributions.
    for client_id in range(num_clients):
        preferred = labels[client_id % len(labels)]
        remaining = labels
        pool = list(by_label[preferred])
        rng.shuffle(pool)
        cut = max(1, len(pool) // 2)
        parts[client_id].extend(pool[:cut])
        by_label[preferred] = pool[cut:] if cut < len(pool) else []
    remaining_indices = [i for group in by_label.values() for i in group]
    rng.shuffle(remaining_indices)
    for i, index in enumerate(remaining_indices):
        parts[i % num_clients].append(index)
    return [sorted(part) for part in parts]
