# Fall Detection using a CNN

Binary image classifier (fall / non-fall) built with TensorFlow/Keras for an AI course mini-project.

## Approach
- Images loaded with `image_dataset_from_directory`, scaled to [0, 1], split 70 / 20 / 10 (train / validation / test).
- Augmentation: random flips, 90-degree rotations, brightness and contrast jitter.
- Model: 3 x (Conv2D + MaxPooling) -> Flatten -> Dense(256) -> Dense(1, sigmoid), trained with Adam and early stopping.
- Evaluation: accuracy, precision, recall, F1 and a confusion matrix on the held-out test set.

## Run
The notebook (`fall_detection_cnn.ipynb`) was written for Kaggle and expects the dataset at `/kaggle/input/fall-2/fall_dataset`.

1. Open the Kaggle notebook: https://www.kaggle.com/code/osamaalmaliki/fall-cnn
2. Click **Copy & Edit**.
3. Enable the **GPU T4 x2** accelerator in *Settings*.
4. Click **Run All**.

To run locally, change `dataset_path` in the first cell to your own dataset folder.
