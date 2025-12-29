import torch
import os

class Config:
    def __init__(self):
        # ---------------------------------------------------------------------
        # System / General
        # ---------------------------------------------------------------------
        self.PROJECT_NAME = "Polyp_Segmentation_System"
        self.SEED = 42
        self.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        self.NUM_WORKERS = 2
        self.OUTPUT_DIR = "./outputs/DeepLabv3_ResNet101"
        self.USE_MIXED_PRECISION = True if torch.cuda.is_available() else False
        
        # ---------------------------------------------------------------------
        # Data Configuration
        # ---------------------------------------------------------------------
        self.DATA_ROOT = "."  # Root directory containing images and masks
        self.IMAGE_DIR = "images"  # Subdirectory for images
        self.MASK_DIR = "masks"    # Subdirectory for masks
        self.IMAGE_SIZE = (512, 512)  # (height, width) - resize images and masks
        self.TRAIN_SPLIT = 0.7
        self.VAL_SPLIT = 0.15
        self.TEST_SPLIT = 0.15
        self.BATCH_SIZE = 8
        
        # ---------------------------------------------------------------------
        # Model Architecture
        # ---------------------------------------------------------------------
        # Options: "DeepLabv3" or "SegFormer"
        self.MODEL_ARCH = "DeepLabv3"
        # Backbone for DeepLabv3: "resnet50", "resnet101", "mobilenet_v3_large"
        self.BACKBONE = "resnet101"
        # For SegFormer: "mit_b0", "mit_b1", "mit_b2", "mit_b3", "mit_b4", "mit_b5"
        self.SEGFORMER_MODEL = "mit_b2"
        self.NUM_CLASSES = 2  # Background (0) and Polyp (1)
        self.INPUT_CHANNELS = 3  # RGB images
        
        # ---------------------------------------------------------------------
        # Training Hyperparameters
        # ---------------------------------------------------------------------
        self.EPOCHS = 5
        self.LEARNING_RATE = 1e-4
        self.OPTIMIZER = "AdamW"
        self.WEIGHT_DECAY = 1e-4
        
        # Loss Configuration
        self.LOSS_TYPE = "BCE_Dice"  # "BCE_Dice" or "Focal_Tversky"
        self.DICE_WEIGHT = 0.5  # Weight for Dice loss component
        self.BCE_WEIGHT = 0.5   # Weight for BCE loss component
        
        # Focal-Tversky parameters (if used)
        self.ALPHA = 0.7
        self.BETA = 0.3
        self.GAMMA = 0.75
        
        # Scheduler
        self.USE_SCHEDULER = True
        self.SCHEDULER_TYPE = "CosineAnnealingLR"  # "StepLR" or "CosineAnnealingLR"
        self.SCHEDULER_STEP_SIZE = 10  # For StepLR
        self.SCHEDULER_GAMMA = 0.1     # For StepLR
        self.SCHEDULER_T_MAX = 50      # For CosineAnnealingLR
        
        # ---------------------------------------------------------------------
        # Evaluation / Post-processing
        # ---------------------------------------------------------------------
        self.THRESHOLD = 0.5  # Binary threshold for predictions
        self.KEEP_LARGEST_COMPONENT = True  # Post-process: keep only largest connected component
        
        # ---------------------------------------------------------------------
        # Logging / Checkpointing
        # ---------------------------------------------------------------------
        self.LOG_INTERVAL = 10
        self.SAVE_MODEL = True
        self.SAVE_BEST_ONLY = True
        self.MONITOR_METRIC = "val_dice"  # "val_dice" or "val_iou"
        
    def save_config(self, path):
        """Saves the configuration to a text file for reproducibility."""
        with open(path, 'w') as f:
            f.write(str(self))
            
    def __str__(self):
        return "\n".join([f"{k}: {v}" for k, v in self.__dict__.items()])

config = Config()

