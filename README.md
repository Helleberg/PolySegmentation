# Polyp Segmentation with Deep Learning

This project implements a **Deep Learning-based Polyp Segmentation** system using state-of-the-art segmentation architectures. The goal is to accurately segment polyps (abnormal tissue growths) from medical images, which is critical for early detection and treatment of colorectal cancer.

## Features

- **Task**: Binary Semantic Segmentation (Polyp vs Background)
- **Models**: 
  - **DeepLabv3+** with ImageNet-pretrained ResNet50/101 or MobileNetV3-Large backbones
  - **SegFormer** with pretrained Vision Transformer encoders (optional)
- **Loss Functions**: 
  - Combined BCE + Dice Loss (handles class imbalance)
  - Focal-Tversky Loss (alternative)
- **Training**: 
  - AdamW optimizer with learning rate scheduling
  - Mixed precision training (if GPU available)
  - Best model checkpointing based on validation Dice/IoU
- **Evaluation**: 
  - Dice Score and IoU (Intersection over Union) metrics
  - Comprehensive metrics table
  - Training curves visualization
  - Qualitative results with overlays
- **Post-processing**: 
  - Binary thresholding
  - Largest connected component filtering (reduces false positives)

## Project Structure

```
PolypSegmentation/
├── config.py          # Configuration and hyperparameters
├── data.py            # Dataset loading and data augmentation
├── model.py           # Model architectures (DeepLabv3+, SegFormer)
├── train.py           # Training loop with loss functions
├── eval.py            # Evaluation and visualization
├── utils.py           # Utility functions (metrics, post-processing)
├── main.py            # Main entry point
└── README.md          # This file
```

## Installation

### Requirements

```bash
pip install torch torchvision
pip install scikit-image scikit-learn
pip install matplotlib pandas tqdm
pip install scipy
```

For SegFormer support (optional):
```bash
pip install transformers
```

### Dataset Setup

1. Organize your dataset in the following structure:
```
data/
├── images/
│   ├── image1.jpg
│   ├── image2.png
│   └── ...
└── masks/
    ├── image1.png
    ├── image2.png
    └── ...
```

2. **Important**: 
   - Images and masks should have matching filenames (extension can differ)
   - Masks should be binary (0 = background, 255 = polyp) or grayscale
   - The code will automatically resize images and masks to the configured size

3. Update `config.py` to point to your data directory:
```python
self.DATA_ROOT = "."  # Change to your data path
```

## Usage

### Training

1. **Configure your experiment** in `config.py`:
   - Set `MODEL_ARCH` to "DeepLabv3" or "SegFormer"
   - Choose backbone (for DeepLabv3: "resnet50", "resnet101", or "mobilenet_v3_large")
   - Adjust `IMAGE_SIZE`, `BATCH_SIZE`, `EPOCHS`, `LEARNING_RATE`
   - Set `OUTPUT_DIR` for saving results

2. **Run training**:
```bash
python main.py
```

The script will:
- Load and split the dataset (train/val/test)
- Train the model with validation monitoring
- Save the best model checkpoint
- Evaluate on test set
- Generate metrics table, training curves, and qualitative visualizations

### Evaluation Only

To evaluate a trained model:

```python
from config import config
from model import get_model, SegmentationWrapper
from data import DataLoaderManager
from eval import Evaluator

# Load model
base_model = get_model(config)
model = SegmentationWrapper(base_model, config.MODEL_ARCH)
model.load_state_dict(torch.load('outputs/DeepLabv3_ResNet50/best_model.pth'))

# Evaluate
data_manager = DataLoaderManager(config)
_, _, test_loader = data_manager.get_dataloaders()
evaluator = Evaluator(config, model, test_loader)
metrics = evaluator.evaluate(load_best=False)
```

## Configuration Options

### Model Architecture
- `MODEL_ARCH`: "DeepLabv3" or "SegFormer"
- `BACKBONE`: For DeepLabv3 - "resnet50", "resnet101", "mobilenet_v3_large"
- `SEGFORMER_MODEL`: For SegFormer - "mit_b0" through "mit_b5"

### Loss Function
- `LOSS_TYPE`: "BCE_Dice" or "Focal_Tversky"
- `DICE_WEIGHT`, `BCE_WEIGHT`: Weights for combined loss (default: 0.5 each)

### Training
- `EPOCHS`: Number of training epochs
- `LEARNING_RATE`: Initial learning rate
- `BATCH_SIZE`: Batch size
- `USE_MIXED_PRECISION`: Enable mixed precision training (GPU only)
- `SCHEDULER_TYPE`: "StepLR" or "CosineAnnealingLR"

### Post-processing
- `THRESHOLD`: Binary threshold for predictions (default: 0.5)
- `KEEP_LARGEST_COMPONENT`: Filter to keep only largest connected component

## Output Files

After training, the following files are saved in `OUTPUT_DIR`:

- `best_model.pth`: Best model checkpoint (by validation Dice/IoU)
- `run_config.txt`: Configuration used for the run
- `test_metrics.csv`: Test set metrics table
- `test_metrics.txt`: Human-readable metrics summary
- `training_curves.png`: Training and validation curves
- `qualitative_results.png`: Visual comparison of predictions

## Methodology

### Problem Formulation

The polyp segmentation task is formulated as a binary semantic segmentation problem:
- **Input**: RGB medical image $I \in \mathbb{R}^{H \times W \times 3}$
- **Output**: Binary mask $M \in \{0, 1\}^{H \times W}$ where 1 indicates polyp pixels

### Architecture

**DeepLabv3+** uses:
- **Encoder**: ImageNet-pretrained ResNet or MobileNet backbone
- **Atrous Spatial Pyramid Pooling (ASPP)**: Captures multi-scale context
- **Decoder**: Refines segmentation boundaries

**SegFormer** uses:
- **Encoder**: Pretrained Vision Transformer (Mix Transformer)
- **Lightweight MLP Decoder**: Efficient segmentation head

### Loss Function

**BCE + Dice Loss**:
$$\mathcal{L} = \lambda_{BCE} \cdot \mathcal{L}_{BCE} + \lambda_{Dice} \cdot \mathcal{L}_{Dice}$$

where:
- $\mathcal{L}_{BCE}$: Binary Cross-Entropy loss
- $\mathcal{L}_{Dice} = 1 - \frac{2|P \cap G| + \epsilon}{|P| + |G| + \epsilon}$
- $P$: Predicted mask, $G$: Ground truth mask

This combination handles class imbalance (typically more background than polyp pixels).

## Results Interpretation

- **Dice Score**: Measures overlap between prediction and ground truth. Range: [0, 1], higher is better.
- **IoU (Intersection over Union)**: Similar to Dice but more sensitive to false positives. Range: [0, 1], higher is better.

Typical good performance:
- Dice > 0.85
- IoU > 0.75

## Notes

- The code automatically creates train/val/test splits if not provided
- Masks are resized using nearest-neighbor interpolation to preserve binary values
- Data augmentation (flips, rotations, color jitter) is applied during training
- The model uses ImageNet normalization for pretrained backbones

## License

This project is for educational/research purposes.

