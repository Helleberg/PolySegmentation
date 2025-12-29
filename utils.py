import torch
import numpy as np
from scipy import ndimage
from skimage import measure
import torch.nn.functional as F


def dice_score(pred, target, smooth=1e-6):
    """
    Calculate Dice coefficient for binary segmentation.
    
    Args:
        pred: Predicted binary mask (B, H, W) or (B, C, H, W) with logits
        target: Ground truth binary mask (B, H, W)
        smooth: Smoothing factor to avoid division by zero
    
    Returns:
        Dice score (scalar)
    """
    if pred.dim() == 4:
        # If logits, apply sigmoid and threshold
        pred = torch.sigmoid(pred)
        pred = (pred > 0.5).float()
        # Take class 1 (polyp) if multi-class
        if pred.shape[1] > 1:
            pred = pred[:, 1, :, :]
        else:
            pred = pred.squeeze(1)
    
    # Flatten
    pred_flat = pred.contiguous().view(-1)
    target_flat = target.contiguous().view(-1).float()
    
    # Calculate intersection and union
    intersection = (pred_flat * target_flat).sum()
    dice = (2. * intersection + smooth) / (pred_flat.sum() + target_flat.sum() + smooth)
    
    return dice.item()


def iou_score(pred, target, smooth=1e-6):
    """
    Calculate Intersection over Union (IoU) for binary segmentation.
    
    Args:
        pred: Predicted binary mask (B, H, W) or (B, C, H, W) with logits
        target: Ground truth binary mask (B, H, W)
        smooth: Smoothing factor
    
    Returns:
        IoU score (scalar)
    """
    if pred.dim() == 4:
        # If logits, apply sigmoid and threshold
        pred = torch.sigmoid(pred)
        pred = (pred > 0.5).float()
        # Take class 1 (polyp) if multi-class
        if pred.shape[1] > 1:
            pred = pred[:, 1, :, :]
        else:
            pred = pred.squeeze(1)
    
    # Flatten
    pred_flat = pred.contiguous().view(-1)
    target_flat = target.contiguous().view(-1).float()
    
    # Calculate intersection and union
    intersection = (pred_flat * target_flat).sum()
    union = pred_flat.sum() + target_flat.sum() - intersection
    iou = (intersection + smooth) / (union + smooth)
    
    return iou.item()


def post_process_mask(mask, threshold=0.5, keep_largest_component=True):
    """
    Post-process predicted mask.
    
    Args:
        mask: Predicted mask as numpy array (H, W) with values in [0, 1]
        threshold: Binary threshold
        keep_largest_component: If True, keep only largest connected component
    
    Returns:
        Binary mask (H, W) with values 0 or 1
    """
    # Threshold
    binary_mask = (mask > threshold).astype(np.uint8)
    
    # Keep largest connected component
    if keep_largest_component:
        labeled_mask, num_features = ndimage.label(binary_mask)
        if num_features > 0:
            # Find largest component
            component_sizes = ndimage.sum(binary_mask, labeled_mask, range(1, num_features + 1))
            if len(component_sizes) > 0:
                largest_component = np.argmax(component_sizes) + 1
                binary_mask = (labeled_mask == largest_component).astype(np.uint8)
    
    return binary_mask


def post_process_batch(pred_logits, threshold=0.5, keep_largest_component=True):
    """
    Post-process a batch of predictions.
    
    Args:
        pred_logits: Model output logits (B, C, H, W) or (B, H, W)
        threshold: Binary threshold
        keep_largest_component: If True, keep only largest connected component
    
    Returns:
        Binary masks (B, H, W) with values 0 or 1
    """
    batch_size = pred_logits.shape[0]
    
    # Convert logits to probabilities
    if pred_logits.dim() == 4:
        if pred_logits.shape[1] > 1:
            # Multi-class: take class 1 (polyp)
            probs = torch.softmax(pred_logits, dim=1)[:, 1, :, :].cpu().numpy()
        else:
            # Binary: apply sigmoid
            probs = torch.sigmoid(pred_logits).squeeze(1).cpu().numpy()
    else:
        probs = torch.sigmoid(pred_logits).cpu().numpy()
    
    # Post-process each mask in batch
    processed_masks = []
    for i in range(batch_size):
        processed = post_process_mask(probs[i], threshold, keep_largest_component)
        processed_masks.append(processed)
    
    return np.stack(processed_masks)


def set_seed(seed):
    """Set random seed for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

