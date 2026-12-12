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
    labels_data = getattr(dataset, "labels", None)
    for i in range(len(dataset)):
        row = dataset[i] if labels_data is None else None
        label = labels_data[i] if labels_data is not None else (row["label"] if isinstance(row, dict) else row[1] if isinstance(row, (tuple, list)) and len(row) > 1 else 0)
        by_label[int(label)].append(i)
    parts = [[] for _ in range(num_clients)]
    labels = sorted(by_label)
    if num_clients < 1:
        raise ValueError("num_clients must be positive")
    for label_index, label in enumerate(labels):
        pool = by_label[label]
        rng.shuffle(pool)
        preferred = label_index % num_clients
        weights = [0.8 if i == preferred else 0.2 / max(num_clients - 1, 1) for i in range(num_clients)]
        remaining = len(pool)
        counts = [int(remaining * weight) for weight in weights]
        for i in range(remaining - sum(counts)):
            counts[(preferred + i) % num_clients] += 1
        offset = 0
        for client_index, count in enumerate(counts):
            parts[client_index].extend(pool[offset:offset + count])
            offset += count
    return [sorted(part) for part in parts]


def balanced_partition(dataset, num_clients=3, seed=42):
    """Stratified IID assignment with near-equal class counts at each client."""
    rng = random.Random(seed)
    if num_clients < 1:
        raise ValueError("num_clients must be positive")
    by_label = defaultdict(list)
    labels_data = getattr(dataset, "labels", None)
    for index in range(len(dataset)):
        row = dataset[index] if labels_data is None else None
        label = labels_data[index] if labels_data is not None else (row["label"] if isinstance(row, dict) else row[1] if isinstance(row, (tuple, list)) and len(row) > 1 else 0)
        by_label[int(label)].append(index)
    parts = [[] for _ in range(num_clients)]
    for indices in by_label.values():
        rng.shuffle(indices)
        for offset, index in enumerate(indices):
            parts[offset % num_clients].append(index)
    return [sorted(part) for part in parts]


def unbalanced_partition(indices, num_clients=3, seed=42):
    """Deterministic 50/30/20-style shards while preserving each sample once."""
    if num_clients < 1:
        raise ValueError("num_clients must be positive")
    indices = list(indices)
    random.Random(seed).shuffle(indices)
    weights = [1 / (index + 1) for index in range(num_clients)]
    total_weight = sum(weights)
    counts = [int(len(indices) * weight / total_weight) for weight in weights]
    for index in range(len(indices) - sum(counts)):
        counts[index % num_clients] += 1
    parts, offset = [], 0
    for count in counts:
        parts.append(indices[offset:offset + count])
        offset += count
    return parts
