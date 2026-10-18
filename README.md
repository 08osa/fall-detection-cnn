# Fall Detection with a CNN

> AI course mini-project · TensorFlow/Keras · Kaggle

This project detects whether a person in an image has **fallen**, for contactless monitoring of elderly people. A compact 3-layer CNN reaches **97.3 % accuracy with 100 % recall**, so no fall in the test set was missed.

| Metric (test set) | Value |
|---|---|
| Accuracy | **97.3 %** |
| Recall (falls) | **100 %**: every fall was detected |
| Precision | 96.6 %, with a single false alarm |

Recall was the priority on purpose. A false alarm costs little, but a missed fall can be dangerous.

## Model

<p align="center"><img src="docs/architecture.png" width="300" alt="CNN architecture"></p>

- Input 256×256 RGB, scaled to [0, 1]
- Conv2D(16) → MaxPool → Conv2D(32) → MaxPool → Conv2D(16) → MaxPool → Flatten → Dense(256) → Dense(1, sigmoid)
- Augmentation with random flips, 90° rotations, and brightness and contrast jitter
- Adam optimiser with binary cross-entropy, up to 100 epochs, and early stopping (patience 10)

## Training and evaluation
| Accuracy | Loss | Confusion matrix |
|---|---|---|
| <img src="docs/accuracy.png" width="280"> | <img src="docs/loss.png" width="280"> | <img src="docs/confusion_matrix.png" width="230"> |

## Dataset
[Kaggle fall-detection dataset](https://www.kaggle.com/datasets/uttejkumarkandagatla/fall-detection-dataset) with 485 images in *Fall* and *Non-Fall* classes, split 70 / 20 / 10. The images are not redistributed here.

## Run it
The notebook [`fall_detection_cnn.ipynb`](fall_detection_cnn.ipynb) was written for Kaggle:

1. Open the Kaggle notebook: **https://www.kaggle.com/code/osamaalmaliki/fall-cnn**
2. Click **Copy & Edit** and enable the **GPU T4 x2** accelerator in *Settings*.
3. Click **Run All**.

To run it locally, download the dataset and point `dataset_path` in the first cell at it.

## Possible improvements
Temporal models (CNN-LSTM on video clips) would help separate a fall from sitting down quickly, which was the one false positive.
