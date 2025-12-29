# Project Overview

This repository implements a **Polyp Segmentation System** using deep learning, designed to identify and segment polyps in medical images.

## 1. System Overview & Architecture

The system follows a modular pipeline orchestrated by `main.py`. Here is how the components work together:

*   **Configuration (`config.py`)**:
    *   Acts as the central control hub. All hyperparameters (learning rate, batch size), model choices (`DeepLabv3`, `SegFormer`), and file paths are defined here.
    *   Changing settings here propagates to all other modules.

*   **Data Pipeline (`data.py`)**:
    *   **Loading**: Scans the `images/` and `masks/` directories and pairs files by name.
    *   **Splitting**: Automatically splits data into Training (70%), Validation (15%), and Test (15%) sets.
    *   **Preprocessing**: Resizes images to 512x512, normalizes them (using ImageNet stats), and applies data augmentation (flips, rotations, color jitter) to the training set.

*   **Model Definitions (`model.py`)**:
    *   Provides two main architectures:
        1.  **DeepLabv3+**: Uses backbones like `ResNet50` (default), `ResNet101`, or `MobileNetV3`.
        2.  **SegFormer**: A transformer-based option (requires `transformers` library) with variants `mit_b0` through `mit_b5`.
    *   Includes a wrapper to standardize outputs across different model types.

*   **Training Loop (`train.py`)**:
    *   Manages the training process using the `Trainer` class.
    *   Calculates loss using a combined **BCE + Dice Loss** (default) or **Focal-Tversky Loss** to handle class imbalance.
    *   Optimizes weights using **AdamW** and adjusts learning rate with a scheduler (`CosineAnnealingLR` or `StepLR`).
    *   Saves the best model checkpoint based on validation Dice score.

*   **Evaluation (`eval.py`)**:
    *   Runs post-training inference on the **Test Set**.
    *   Computes metrics (`Dice Score`, `IoU Score`) and generates visualizations.
    *   Includes post-processing to clean up masks (e.g., keeping only the largest connected component).

## 2. Technologies & Libraries Used

*   **Core Framework**: `PyTorch` (`torch`, `torchvision`)
*   **Data Handling**: `NumPy`, `PIL` (Pillow), `Pandas` (for saving CSV metrics)
*   **Image Processing**: `scikit-image` (`measure`), `scipy` (`ndimage` for connected components)
*   **Utilities**: `tqdm` (progress bars), `scikit-learn` (`train_test_split`)
*   **Visualization**: `Matplotlib`
*   **Optional**: `HuggingFace Transformers` (if using SegFormer)

## 3. Potential Outputs

When you run the system, it creates an `outputs/` directory (specifically `outputs/DeepLabv3_ResNet50/` by default). This folder contains:

| File | Description |
| :--- | :--- |
| **`best_model.pth`** | The saved model weights that achieved the highest Dice score on the validation set. |
| **`run_config.txt`** | A text file snapshot of all configuration parameters used for that specific run (for reproducibility). |
| **`training_curves.png`** | Graphs showing Training/Validation Loss and Validation Dice/IoU scores over epochs. |
| **`test_metrics.txt`** | A summary file containing the final Mean Dice and Mean IoU scores on the test set. |
| **`test_metrics.csv`** | The same final metrics in CSV format for easy data analysis. |
| **`qualitative_results.png`** | A visualization grid showing 8 random test samples. It displays: <br>1. Input Image<br>2. Ground Truth Mask<br>3. Predicted Mask<br>4. Overlay (Red=Ground Truth, Green=Prediction) |

