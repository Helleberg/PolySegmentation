import torch
import torch.nn as nn
import torch.optim as optim
import os
from tqdm import tqdm
import time
from utils import dice_score, iou_score


class BCEDiceLoss(nn.Module):
    """
    Combined BCE and Dice loss for binary segmentation.
    Handles class imbalance better than BCE alone.
    """
    def __init__(self, bce_weight=0.5, dice_weight=0.5, smooth=1e-6):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss()
    
    def forward(self, pred, target):
        # BCE loss
        if pred.dim() == 4 and pred.shape[1] > 1:
            # Multi-class: use CrossEntropy or convert to binary
            bce_loss = nn.functional.cross_entropy(pred, target)
            # For Dice, convert to binary
            pred_probs = torch.softmax(pred, dim=1)[:, 1, :, :]
        else:
            # Binary: use BCEWithLogitsLoss
            if pred.dim() == 4:
                pred_binary = pred.squeeze(1)
            else:
                pred_binary = pred
            target_float = target.float()
            bce_loss = self.bce(pred_binary, target_float)
            pred_probs = torch.sigmoid(pred_binary)
        
        # Dice loss
        target_float = target.float()
        if pred_probs.dim() == 4:
            pred_probs = pred_probs.squeeze(1)
        
        pred_flat = pred_probs.contiguous().view(-1)
        target_flat = target_float.contiguous().view(-1)
        
        intersection = (pred_flat * target_flat).sum()
        dice_loss = 1 - (2. * intersection + self.smooth) / (
            pred_flat.sum() + target_flat.sum() + self.smooth
        )
        
        # Combined loss
        total_loss = self.bce_weight * bce_loss + self.dice_weight * dice_loss
        
        return total_loss


class FocalTverskyLoss(nn.Module):
    """
    Focal-Tversky loss for handling class imbalance.
    Alternative to BCE+Dice if needed.
    """
    def __init__(self, alpha=0.7, beta=0.3, gamma=0.75, smooth=1e-6):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.smooth = smooth
    
    def forward(self, pred, target):
        if pred.dim() == 4 and pred.shape[1] > 1:
            pred_probs = torch.softmax(pred, dim=1)[:, 1, :, :]
        else:
            if pred.dim() == 4:
                pred_probs = torch.sigmoid(pred.squeeze(1))
            else:
                pred_probs = torch.sigmoid(pred)
        
        target_float = target.float()
        
        pred_flat = pred_probs.contiguous().view(-1)
        target_flat = target_float.contiguous().view(-1)
        
        # True Positives, False Positives, False Negatives
        tp = (pred_flat * target_flat).sum()
        fp = (pred_flat * (1 - target_flat)).sum()
        fn = ((1 - pred_flat) * target_flat).sum()
        
        tversky = (tp + self.smooth) / (tp + self.alpha * fn + self.beta * fp + self.smooth)
        focal_tversky = (1 - tversky) ** self.gamma
        
        return focal_tversky


class Trainer:
    def __init__(self, config, model, train_loader, val_loader, test_loader):
        self.config = config
        self.model = model.to(config.DEVICE)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        
        # Loss function
        if config.LOSS_TYPE == "BCE_Dice":
            self.criterion = BCEDiceLoss(
                bce_weight=config.BCE_WEIGHT,
                dice_weight=config.DICE_WEIGHT
            )
        elif config.LOSS_TYPE == "Focal_Tversky":
            self.criterion = FocalTverskyLoss(
                alpha=config.ALPHA,
                beta=config.BETA,
                gamma=config.GAMMA
            )
        else:
            raise ValueError(f"Unknown loss type: {config.LOSS_TYPE}")
        
        # Optimizer
        if config.OPTIMIZER == "AdamW":
            self.optimizer = optim.AdamW(
                model.parameters(),
                lr=config.LEARNING_RATE,
                weight_decay=config.WEIGHT_DECAY
            )
        elif config.OPTIMIZER == "Adam":
            self.optimizer = optim.Adam(
                model.parameters(),
                lr=config.LEARNING_RATE,
                weight_decay=config.WEIGHT_DECAY
            )
        else:
            raise ValueError(f"Unknown optimizer: {config.OPTIMIZER}")
        
        # Scheduler
        if config.USE_SCHEDULER:
            if config.SCHEDULER_TYPE == "StepLR":
                self.scheduler = optim.lr_scheduler.StepLR(
                    self.optimizer,
                    step_size=config.SCHEDULER_STEP_SIZE,
                    gamma=config.SCHEDULER_GAMMA
                )
            elif config.SCHEDULER_TYPE == "CosineAnnealingLR":
                self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                    self.optimizer,
                    T_max=config.SCHEDULER_T_MAX
                )
            else:
                self.scheduler = None
        else:
            self.scheduler = None
        
        # Mixed precision training
        self.scaler = torch.cuda.amp.GradScaler() if config.USE_MIXED_PRECISION else None
        
        # Training state
        self.best_metric = 0.0  # For Dice or IoU (higher is better)
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_dice': [],
            'val_iou': []
        }
        
        os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    
    def train_epoch(self, epoch):
        self.model.train()
        running_loss = 0.0
        
        progress_bar = tqdm(
            enumerate(self.train_loader),
            total=len(self.train_loader),
            desc=f"Epoch {epoch}/{self.config.EPOCHS}"
        )
        
        for i, (images, masks) in progress_bar:
            images = images.to(self.config.DEVICE)
            masks = masks.to(self.config.DEVICE)
            
            self.optimizer.zero_grad()
            
            # Forward pass with mixed precision
            if self.scaler is not None:
                with torch.cuda.amp.autocast():
                    outputs = self.model(images)
                    loss = self.criterion(outputs, masks)
                
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, masks)
                loss.backward()
                self.optimizer.step()
            
            running_loss += loss.item()
            progress_bar.set_postfix({'loss': running_loss / (i + 1)})
        
        return running_loss / len(self.train_loader)
    
    def validate(self, loader):
        self.model.eval()
        running_loss = 0.0
        total_dice = 0.0
        total_iou = 0.0
        
        with torch.no_grad():
            for images, masks in loader:
                images = images.to(self.config.DEVICE)
                masks = masks.to(self.config.DEVICE)
                
                if self.scaler is not None:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(images)
                        loss = self.criterion(outputs, masks)
                else:
                    outputs = self.model(images)
                    loss = self.criterion(outputs, masks)
                
                running_loss += loss.item()
                
                # Calculate metrics
                dice = dice_score(outputs, masks)
                iou = iou_score(outputs, masks)
                
                total_dice += dice
                total_iou += iou
        
        n_batches = len(loader)
        return (
            running_loss / n_batches,
            total_dice / n_batches,
            total_iou / n_batches
        )
    
    def train(self):
        print(f"Starting training on {self.config.DEVICE}...")
        if self.scaler is not None:
            print("Using mixed precision training")
        start_time = time.time()
        
        for epoch in range(1, self.config.EPOCHS + 1):
            train_loss = self.train_epoch(epoch)
            val_loss, val_dice, val_iou = self.validate(self.val_loader)
            
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['val_dice'].append(val_dice)
            self.history['val_iou'].append(val_iou)
            
            if self.scheduler:
                self.scheduler.step()
            
            # Monitor metric (Dice or IoU)
            monitor_value = val_dice if self.config.MONITOR_METRIC == "val_dice" else val_iou
            
            print(f"Epoch [{epoch}/{self.config.EPOCHS}] "
                  f"Loss: {train_loss:.6f} | "
                  f"Val Loss: {val_loss:.6f} | "
                  f"Dice: {val_dice:.4f} | IoU: {val_iou:.4f}")
            
            # Save best model
            if monitor_value > self.best_metric:
                self.best_metric = monitor_value
                if self.config.SAVE_MODEL:
                    torch.save(
                        self.model.state_dict(),
                        os.path.join(self.config.OUTPUT_DIR, 'best_model.pth')
                    )
                    print(f"Saved best model (metric: {monitor_value:.4f})")
        
        total_time = time.time() - start_time
        print(f"Training complete in {total_time // 60:.0f}m {total_time % 60:.0f}s")
        
        return self.history

