import json, time
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix
import torch


def evaluate_model(model, test_loader):
    model.eval()
    targets, predictions = [], []
    loss_sum = 0.0
    criterion = torch.nn.CrossEntropyLoss()
    with torch.no_grad():
        for images, labels in test_loader:
            logits = model(images)
            loss_sum += criterion(logits, labels).item() * labels.size(0)
            targets.extend(labels.tolist())
            predictions.extend(logits.argmax(1).tolist())
    report = classification_report(targets, predictions, labels=[0, 1], target_names=["NORMAL", "PNEUMONIA"], output_dict=True, zero_division=0)
    return {"accuracy": report["accuracy"], "loss": loss_sum / max(len(targets), 1),
            "precision": report["PNEUMONIA"]["precision"], "recall": report["PNEUMONIA"]["recall"],
            "f1": report["PNEUMONIA"]["f1-score"], "macro_precision": report["macro avg"]["precision"],
            "macro_recall": report["macro avg"]["recall"], "macro_f1": report["macro avg"]["f1-score"],
            "weighted_precision": report["weighted avg"]["precision"], "weighted_recall": report["weighted avg"]["recall"],
            "weighted_f1": report["weighted avg"]["f1-score"],
            "normal_precision": report["NORMAL"]["precision"], "normal_recall": report["NORMAL"]["recall"],
            "normal_f1": report["NORMAL"]["f1-score"],
            "confusion_matrix": confusion_matrix(targets, predictions, labels=[0, 1]).tolist(), "classification_report": report}


def save_evaluation(results, path="data/processed/evaluation_results.json"):
    destination = Path(path); destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(results, indent=2), encoding="utf-8")
