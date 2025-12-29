import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from tqdm import tqdm
from utils import dice_score, iou_score, post_process_batch
from model import SegmentationWrapper
import pandas as pd


class Evaluator:
    """
    Evaluates model on test set with Dice and IoU metrics.
    Generates metrics table, training curves, and qualitative visualizations.
    """
    def __init__(self, config, model, test_loader):
        self.config = config
        self.model = model.to(config.DEVICE)
        self.test_loader = test_loader
        self.model.eval()
    
    def evaluate(self, load_best=True):
        """
        Evaluate model on test set.
        
        Args:
            load_best: If True, load best model checkpoint
        
        Returns:
            Dictionary with metrics
        """
        if load_best and self.config.SAVE_MODEL:
            checkpoint_path = os.path.join(self.config.OUTPUT_DIR, 'best_model.pth')
            if os.path.exists(checkpoint_path):
                self.model.load_state_dict(torch.load(checkpoint_path))
                print(f"Loaded best model from {checkpoint_path}")
        
        print("Evaluating on test set...")
        
        all_dice_scores = []
        all_iou_scores = []
        
        with torch.no_grad():
            for images, masks in tqdm(self.test_loader, desc="Evaluating"):
                images = images.to(self.config.DEVICE)
                masks = masks.to(self.config.DEVICE)
                
                outputs = self.model(images)
                
                # Calculate metrics per sample
                batch_size = images.shape[0]
                for i in range(batch_size):
                    dice = dice_score(outputs[i:i+1], masks[i:i+1])
                    iou = iou_score(outputs[i:i+1], masks[i:i+1])
                    all_dice_scores.append(dice)
                    all_iou_scores.append(iou)
        
        metrics = {
            'dice_mean': np.mean(all_dice_scores),
            'dice_std': np.std(all_dice_scores),
            'iou_mean': np.mean(all_iou_scores),
            'iou_std': np.std(all_iou_scores),
            'dice_scores': all_dice_scores,
            'iou_scores': all_iou_scores
        }
        
        print(f"Test Dice: {metrics['dice_mean']:.4f} ± {metrics['dice_std']:.4f}")
        print(f"Test IoU: {metrics['iou_mean']:.4f} ± {metrics['iou_std']:.4f}")
        
        return metrics
    
    def save_metrics_table(self, metrics, history=None):
        """
        Save metrics table to CSV and text file.
        """
        # Test metrics
        metrics_data = {
            'Metric': ['Dice Score', 'IoU Score'],
            'Mean': [metrics['dice_mean'], metrics['iou_mean']],
            'Std': [metrics['dice_std'], metrics['iou_std']]
        }
        
        df = pd.DataFrame(metrics_data)
        
        # Save CSV
        csv_path = os.path.join(self.config.OUTPUT_DIR, 'test_metrics.csv')
        df.to_csv(csv_path, index=False)
        print(f"Metrics table saved to {csv_path}")
        
        # Save text file
        txt_path = os.path.join(self.config.OUTPUT_DIR, 'test_metrics.txt')
        with open(txt_path, 'w') as f:
            f.write("=" * 50 + "\n")
            f.write("Test Set Evaluation Metrics\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Dice Score: {metrics['dice_mean']:.4f} ± {metrics['dice_std']:.4f}\n")
            f.write(f"IoU Score: {metrics['iou_mean']:.4f} ± {metrics['iou_std']:.4f}\n")
            f.write("\n" + "=" * 50 + "\n")
        
        print(f"Metrics text saved to {txt_path}")
    
    def plot_training_curves(self, history):
        """
        Plot training curves: loss, Dice, and IoU.
        """
        epochs = range(1, len(history['train_loss']) + 1)
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        # Loss
        axes[0].plot(epochs, history['train_loss'], label='Train Loss', marker='o')
        axes[0].plot(epochs, history['val_loss'], label='Val Loss', marker='s')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training and Validation Loss')
        axes[0].legend()
        axes[0].grid(True)
        
        # Dice
        axes[1].plot(epochs, history['val_dice'], label='Val Dice', marker='o', color='green')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Dice Score')
        axes[1].set_title('Validation Dice Score')
        axes[1].legend()
        axes[1].grid(True)
        
        # IoU
        axes[2].plot(epochs, history['val_iou'], label='Val IoU', marker='o', color='orange')
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('IoU Score')
        axes[2].set_title('Validation IoU Score')
        axes[2].legend()
        axes[2].grid(True)
        
        plt.tight_layout()
        
        save_path = os.path.join(self.config.OUTPUT_DIR, 'training_curves.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Training curves saved to {save_path}")
    
    def visualize_predictions(self, num_samples=8):
        """
        Generate qualitative visualizations:
        Input image | Ground truth mask | Predicted mask | Overlay
        """
        self.model.eval()
        
        # Get a batch
        images, masks = next(iter(self.test_loader))
        images = images.to(self.config.DEVICE)
        masks = masks.to(self.config.DEVICE)
        
        # Limit number of samples
        num_samples = min(num_samples, images.shape[0])
        images = images[:num_samples]
        masks = masks[:num_samples]
        
        with torch.no_grad():
            outputs = self.model(images)
        
        # Post-process predictions
        pred_masks = post_process_batch(
            outputs.cpu(),
            threshold=self.config.THRESHOLD,
            keep_largest_component=self.config.KEEP_LARGEST_COMPONENT
        )
        
        # Denormalize images for visualization
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        
        fig, axes = plt.subplots(num_samples, 4, figsize=(16, 4 * num_samples))
        
        if num_samples == 1:
            axes = axes.reshape(1, -1)
        
        for i in range(num_samples):
            # Denormalize image
            img_np = images[i].cpu().permute(1, 2, 0).numpy()
            img_np = img_np * std + mean
            img_np = np.clip(img_np, 0, 1)
            
            # Ground truth mask
            gt_mask = masks[i].cpu().numpy().astype(float)
            
            # Predicted mask
            pred_mask = pred_masks[i].astype(float)
            
            # Overlay: image with colored mask overlay
            overlay = img_np.copy()
            # Red overlay for ground truth
            overlay[gt_mask > 0.5, 0] = 1.0
            overlay[gt_mask > 0.5, 1] = 0.0
            overlay[gt_mask > 0.5, 2] = 0.0
            # Green overlay for prediction
            overlay[pred_mask > 0.5, 0] = 0.0
            overlay[pred_mask > 0.5, 1] = 1.0
            overlay[pred_mask > 0.5, 2] = 0.0
            
            # Plot
            axes[i, 0].imshow(img_np)
            axes[i, 0].set_title('Input Image')
            axes[i, 0].axis('off')
            
            axes[i, 1].imshow(gt_mask, cmap='gray')
            axes[i, 1].set_title('Ground Truth')
            axes[i, 1].axis('off')
            
            axes[i, 2].imshow(pred_mask, cmap='gray')
            axes[i, 2].set_title('Predicted Mask')
            axes[i, 2].axis('off')
            
            axes[i, 3].imshow(overlay)
            axes[i, 3].set_title('Overlay (Red=GT, Green=Pred)')
            axes[i, 3].axis('off')
        
        plt.tight_layout()
        
        save_path = os.path.join(self.config.OUTPUT_DIR, 'qualitative_results.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Qualitative results saved to {save_path}")

