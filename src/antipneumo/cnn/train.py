import time
from copy import deepcopy
import torch
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from torch.utils.data import DataLoader

@torch.no_grad()
def evaluate(model, loader, criterion=None):
    model.eval()
    criterion = criterion or torch.nn.CrossEntropyLoss()
    loss_sum, correct, total = 0.0, 0, 0
    targets, predictions = [], []
    for images, labels in loader:
        logits = model(images)
        loss_sum += criterion(logits, labels).item() * labels.size(0)
        pred = logits.argmax(dim=1)
        total += labels.size(0)
        correct += (pred == labels).sum().item()
        targets.extend(labels.tolist())
        predictions.extend(pred.tolist())
    precision, recall, f1, _ = precision_recall_fscore_support(targets, predictions, average="binary", zero_division=0)
    macro_f1 = precision_recall_fscore_support(targets, predictions, average="macro", zero_division=0)[2]
    weighted_f1 = precision_recall_fscore_support(targets, predictions, average="weighted", zero_division=0)[2]
    return {"loss": loss_sum / max(total, 1), "accuracy": correct / max(total, 1), "precision": float(precision), "recall": float(recall), "f1": float(f1), "macro_f1": float(macro_f1), "weighted_f1": float(weighted_f1), "confusion_matrix": confusion_matrix(targets, predictions, labels=[0, 1]).tolist()}

def train_local(model, train_loader, val_loader=None, epochs=2, lr=0.001, class_weights=None, optimizer_name="adam"):
    model = deepcopy(model).cpu()
    optimizers = {"adam": torch.optim.Adam, "sgd": torch.optim.SGD}
    if optimizer_name not in optimizers:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")
    optimizer = optimizers[optimizer_name](model.parameters(), lr=lr)
    weights = None if class_weights is None else torch.tensor(class_weights, dtype=torch.float32)
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    validation_criterion = torch.nn.CrossEntropyLoss()
    history = []
    started = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum, total = 0.0, 0
        for images, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * labels.size(0)
            total += labels.size(0)
        metrics = {"epoch": epoch, "train_loss": loss_sum / max(total, 1)}
        if val_loader:
            metrics.update({f"validation_{k}": v for k, v in evaluate(model, val_loader, validation_criterion).items()})
        history.append(metrics)
    return model, history, time.time() - started
