# CNN Performance Analysis

## Observed baseline

A first real federated one-round model produced:

- Accuracy: 79.81%
- Pneumonia precision: 75.68%
- Pneumonia recall: 99.74%
- Pneumonia F1: 86.06%
- Confusion matrix: `[[109, 125], [1, 389]]`
- NORMAL recall: 46.58%

## Class distribution

The Hugging Face training split is imbalanced: 1,080 NORMAL versus 3,107 PNEUMONIA. The validation split contains 269 NORMAL and 776 PNEUMONIA. The model therefore has substantially more pneumonia examples and default cross-entropy can favor the pneumonia-positive class.

## Preprocessing

Images are converted to grayscale, resized to 128×128, converted to tensor, and normalized to approximately `[-1, 1]` with mean and standard deviation 0.5. This is consistent across training, validation, test, API, and local inference. It does not currently use class-specific augmentation or uncertainty handling.

## Loss and decision behavior

The baseline used unweighted CrossEntropyLoss and the default argmax threshold. A validation-aware inverse-frequency weighted CrossEntropyLoss experiment was implemented. It used training-only weights NORMAL: 1.94 and PNEUMONIA: 0.67 approximately, preserving the test split exclusively for final evaluation.

The one-round class-balanced test produced:

- Accuracy: 78.69%
- Pneumonia precision: 74.66%
- Pneumonia recall: 99.74%
- Pneumonia F1: 85.40%
- Confusion matrix: `[[102, 132], [1, 389]]`
- NORMAL recall: 43.59%

The weighted experiment did not improve test recall or overall accuracy in this one-round result and should not be considered the production configuration. It remains available for future validation-led experiments.

## Recommended next evaluation

1. Compare validation metrics over multiple rounds.
2. Try two or three moderate weight ratios rather than an arbitrary threshold.
3. Compare a weighted sampler with weighted loss.
4. Analyze validation precision-recall curves and choose a threshold only from validation data.
5. Run the test split once after model and threshold selection.

No test-derived threshold adjustment was performed in this implementation.

## Comparative one-round results

The following values come from `data/processed/comparison_results.json`, using 1 epoch, IID client partitions, batch size 16, image size 128, seed 42, and the separate test split:

| Method | Accuracy | Pneumonia precision | Pneumonia recall | Pneumonia F1 | NORMAL recall | Macro F1 | Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| Centralized | 80.13% | 75.88% | 100.00% | 86.28% | 47.01% | 75.12% | 71.98 s |
| Local client 1 | 78.69% | 74.57% | 100.00% | 85.43% | 43.16% | 72.87% | 30.75 s |
| Local client 2 | 84.29% | 80.04% | 99.74% | 88.81% | 58.55% | 81.23% | 31.39 s |
| Local client 3 | 80.93% | 76.73% | 99.74% | 86.73% | 49.57% | 76.42% | 32.51 s |
| Federated FedAvg | 79.81% | 75.68% | 99.74% | 86.06% | 46.58% | 74.72% | 86.23 s |

The NORMAL class remains weak across the experiment: recall ranges from 43.16% to 58.55%. The test split was used for final reporting only; it was not used to select class weights or decision thresholds.

## Kafka and execution isolation

Each federated run receives a UUID `run_id`. Global-model, model-update, and training-metrics messages carry that identifier. Kafka consumers reject mismatched run or round identifiers. The current simulated clients remain sequential within the coordinator process; this has not been reclassified as a true distributed client deployment.
