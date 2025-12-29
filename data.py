import torch
from torch.utils.data import Dataset, DataLoader
import os
from PIL import Image
import numpy as np
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from sklearn.model_selection import train_test_split
import glob

class PolypSegmentationDataset(Dataset):
    """
    Dataset for polyp segmentation with paired images and binary masks.
    Ensures masks are resized with nearest-neighbor interpolation.
    """
    def __init__(self, image_paths, mask_paths, config, is_train=True):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.config = config
        self.is_train = is_train
        self.image_size = config.IMAGE_SIZE
        
        # Image transforms (normalization for ImageNet-pretrained models)
        self.image_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        # Augmentation for training
        if is_train:
            self.augmentation = transforms.Compose([
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
            ])
        else:
            self.augmentation = None
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Load image
        image_path = self.image_paths[idx]
        image = Image.open(image_path).convert('RGB')
        
        # Load mask
        mask_path = self.mask_paths[idx]
        mask = Image.open(mask_path).convert('L')  # Grayscale
        
        # Resize both to target size
        # Use nearest-neighbor for mask to preserve binary values
        image = image.resize(self.image_size, Image.BILINEAR)
        mask = mask.resize(self.image_size, Image.NEAREST)
        
        # Convert mask to binary (0 or 1)
        mask_np = np.array(mask)
        mask_np = (mask_np > 127).astype(np.uint8)  # Threshold at 127
        
        # Apply augmentation (same spatial transforms to both image and mask)
        if self.is_train:
            # Random horizontal flip
            if np.random.random() < 0.5:
                image = TF.hflip(image)
                mask_np = np.flip(mask_np, axis=1)
            
            # Random vertical flip
            if np.random.random() < 0.5:
                image = TF.vflip(image)
                mask_np = np.flip(mask_np, axis=0)
            
            # Random rotation
            if np.random.random() < 0.5:
                angle = np.random.uniform(-15, 15)
                image = TF.rotate(image, angle, interpolation=TF.InterpolationMode.BILINEAR)
                mask_pil = Image.fromarray(mask_np)
                mask_pil = TF.rotate(mask_pil, angle, interpolation=TF.InterpolationMode.NEAREST)
                mask_np = np.array(mask_pil)
            
            # Color jitter (only on image, not mask)
            image = transforms.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1
            )(image)
        
        # Transform image
        image_tensor = self.image_transform(image)
        
        # Convert mask to tensor (long for CrossEntropyLoss compatibility)
        mask_np = mask_np.copy()  # Ensure positive stride
        mask_tensor = torch.from_numpy(mask_np).long()
        
        return image_tensor, mask_tensor


class DataLoaderManager:
    """
    Manages dataset splits and creates DataLoaders.
    Creates train/val/test splits if not provided.
    """
    def __init__(self, config):
        self.config = config
        self.data_root = config.DATA_ROOT
        self.image_dir = os.path.join(config.DATA_ROOT, config.IMAGE_DIR)
        self.mask_dir = os.path.join(config.DATA_ROOT, config.MASK_DIR)
        
    def get_image_mask_pairs(self):
        """
        Finds all image-mask pairs in the data directory.
        Assumes images and masks have matching filenames (e.g., image.jpg -> mask.jpg)
        """
        # Find all image files
        image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
        image_paths = []
        for ext in image_extensions:
            image_paths.extend(glob.glob(os.path.join(self.image_dir, ext)))
            image_paths.extend(glob.glob(os.path.join(self.image_dir, ext.upper())))
        
        image_paths = sorted(image_paths)
        
        # Find corresponding mask files
        mask_paths = []
        valid_image_paths = []
        
        for img_path in image_paths:
            img_name = os.path.basename(img_path)
            img_name_no_ext = os.path.splitext(img_name)[0]
            
            # Try to find mask with same name
            mask_extensions = ['.png', '.jpg', '.jpeg', '.bmp']
            mask_found = False
            
            for mask_ext in mask_extensions:
                mask_path = os.path.join(self.mask_dir, img_name_no_ext + mask_ext)
                if os.path.exists(mask_path):
                    mask_paths.append(mask_path)
                    valid_image_paths.append(img_path)
                    mask_found = True
                    break
            
            if not mask_found:
                print(f"Warning: No mask found for {img_name}, skipping...")
        
        return valid_image_paths, mask_paths
    
    def get_dataloaders(self):
        """
        Creates train/val/test splits and returns DataLoaders.
        """
        image_paths, mask_paths = self.get_image_mask_pairs()
        
        if len(image_paths) == 0:
            raise ValueError(f"No image-mask pairs found in {self.image_dir} and {self.mask_dir}")
        
        print(f"Found {len(image_paths)} image-mask pairs")
        
        # Split into train/val/test
        # First split: train vs (val+test)
        train_ratio = self.config.TRAIN_SPLIT
        val_test_ratio = self.config.VAL_SPLIT + self.config.TEST_SPLIT
        
        X_train, X_temp, y_train, y_temp = train_test_split(
            image_paths, mask_paths, 
            test_size=val_test_ratio, 
            random_state=self.config.SEED,
            shuffle=True
        )
        
        # Second split: val vs test
        val_ratio = self.config.VAL_SPLIT / val_test_ratio
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp,
            test_size=(1 - val_ratio),
            random_state=self.config.SEED,
            shuffle=True
        )
        
        print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
        
        # Create datasets
        train_dataset = PolypSegmentationDataset(X_train, y_train, self.config, is_train=True)
        val_dataset = PolypSegmentationDataset(X_val, y_val, self.config, is_train=False)
        test_dataset = PolypSegmentationDataset(X_test, y_test, self.config, is_train=False)
        
        # Create dataloaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.BATCH_SIZE,
            shuffle=True,
            num_workers=self.config.NUM_WORKERS,
            pin_memory=True if torch.cuda.is_available() else False
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.BATCH_SIZE,
            shuffle=False,
            num_workers=self.config.NUM_WORKERS,
            pin_memory=True if torch.cuda.is_available() else False
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.config.BATCH_SIZE,
            shuffle=False,
            num_workers=self.config.NUM_WORKERS,
            pin_memory=True if torch.cuda.is_available() else False
        )
        
        return train_loader, val_loader, test_loader

