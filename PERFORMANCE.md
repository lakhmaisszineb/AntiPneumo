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
