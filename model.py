import torch
import torch.nn as nn
from torchvision import models
try:
    from transformers import SegformerForSemanticSegmentation
    SEGFORMER_AVAILABLE = True
except ImportError:
    SEGFORMER_AVAILABLE = False
    print("Warning: transformers library not available. SegFormer option will not work.")


def get_model(config):
    """
    Returns a segmentation model based on config.
    Options: DeepLabv3+ or SegFormer with ImageNet-pretrained backbones.
    """
    if config.MODEL_ARCH == "DeepLabv3":
        return get_deeplabv3(config)
    elif config.MODEL_ARCH == "SegFormer":
        if not SEGFORMER_AVAILABLE:
            raise ImportError("transformers library required for SegFormer. Install with: pip install transformers")
        return get_segformer(config)
    else:
        raise ValueError(f"Unknown model architecture: {config.MODEL_ARCH}")


def get_deeplabv3(config):
    """
    Creates DeepLabv3+ model with pretrained backbone.
    Supports ResNet50, ResNet101, and MobileNetV3-Large backbones.
    """
    if config.BACKBONE == "resnet50":
        model = models.segmentation.deeplabv3_resnet50(
            pretrained=True,
            num_classes=21  # Pretrained on COCO with 21 classes
        )
    elif config.BACKBONE == "resnet101":
        model = models.segmentation.deeplabv3_resnet101(
            pretrained=True,
            num_classes=21
        )
    elif config.BACKBONE == "mobilenet_v3_large":
        model = models.segmentation.deeplabv3_mobilenet_v3_large(
            pretrained=True,
            num_classes=21
        )
    else:
        raise ValueError(f"Unknown backbone: {config.BACKBONE}")
    
    # Replace classifier head for binary segmentation (2 classes: background + polyp)
    # DeepLabv3 classifier is a Sequential with 5 layers, last one is the final conv
    # Get the input channels from the current classifier
    in_channels = model.classifier[4].in_channels
    model.classifier[4] = nn.Conv2d(
        in_channels=in_channels,
        out_channels=config.NUM_CLASSES,
        kernel_size=1
    )
    
    # Also update aux classifier if present
    if hasattr(model, 'aux_classifier') and model.aux_classifier is not None:
        aux_in_channels = model.aux_classifier[4].in_channels
        model.aux_classifier[4] = nn.Conv2d(
            in_channels=aux_in_channels,
            out_channels=config.NUM_CLASSES,
            kernel_size=1
        )
    
    return model


def get_segformer(config):
    """
    Creates SegFormer model with pretrained encoder.
    Uses HuggingFace transformers library.
    """
    model_name_map = {
        "mit_b0": "nvidia/segformer-b0-finetuned-ade-640-640",
        "mit_b1": "nvidia/segformer-b1-finetuned-ade-640-640",
        "mit_b2": "nvidia/segformer-b2-finetuned-ade-640-640",
        "mit_b3": "nvidia/segformer-b3-finetuned-ade-640-640",
        "mit_b4": "nvidia/segformer-b4-finetuned-ade-640-640",
        "mit_b5": "nvidia/segformer-b5-finetuned-ade-640-640",
    }
    
    if config.SEGFORMER_MODEL not in model_name_map:
        raise ValueError(f"Unknown SegFormer model: {config.SEGFORMER_MODEL}")
    
    pretrained_model_name = model_name_map[config.SEGFORMER_MODEL]
    
    # Load pretrained model
    model = SegformerForSemanticSegmentation.from_pretrained(
        pretrained_model_name,
        num_labels=config.NUM_CLASSES,
        ignore_mismatched_sizes=True
    )
    
    return model


class SegmentationWrapper(nn.Module):
    """
    Wrapper to handle different model output formats.
    DeepLabv3 outputs dict with 'out' key, SegFormer outputs different format.
    """
    def __init__(self, model, model_type):
        super().__init__()
        self.model = model
        self.model_type = model_type
    
    def forward(self, x):
        if self.model_type == "DeepLabv3":
            output = self.model(x)
            # DeepLabv3 returns dict with 'out' key
            if isinstance(output, dict):
                return output['out']
            return output
        elif self.model_type == "SegFormer":
            output = self.model(pixel_values=x)
            # SegFormer returns logits in 'logits' key
            return output.logits
        else:
            return self.model(x)

