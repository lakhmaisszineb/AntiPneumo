import json
from pathlib import Path
import matplotlib.pyplot as plt

results_path = Path("data/processed/comparison_results.json")
if not results_path.exists():
    raise SystemExit("Run scripts/run_comparison.py first")
results = json.loads(results_path.read_text())

accuracy_names = [name for name in results["methods"] if "accuracy" in results["methods"][name]]
accuracies = [results["methods"][name]["accuracy"] for name in accuracy_names]
plt.figure(figsize=(9, 5))
plt.bar(accuracy_names, accuracies)
plt.xticks(rotation=30, ha="right")
plt.ylabel("Test accuracy")
plt.tight_layout()
plots = Path("data/processed/plots")
plots.mkdir(parents=True, exist_ok=True)
plt.savefig(plots / "comparison_accuracy.png", dpi=150)

plt.figure(figsize=(9, 5))
for name, history in results["learning_curves"].items():
    if isinstance(history, list) and history:
        losses = [entry.get("train_loss", entry.get("epoch", 0)) for entry in history]
        if name.startswith("client") or name == "centralized":
            plt.plot(range(1, len(losses)+1), losses, marker="o", label=name)
plt.xlabel("Epoch / round")
plt.ylabel("Training loss")
plt.legend()
plt.tight_layout()
plt.savefig(plots / "learning_curves.png", dpi=150)
print("Saved comparison plots to data/processed/plots")
