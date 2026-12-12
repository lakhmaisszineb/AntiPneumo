import sys
sys.path.insert(0, "src")
from antipneumo.data.dataset import inspect_and_load, save_dataset_summary

if __name__ == "__main__":
    dataset = inspect_and_load()
    save_dataset_summary(dataset)
