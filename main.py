import torch
import os
from config import config
from data import DataLoaderManager
from model import get_model, SegmentationWrapper
from train import Trainer
from eval import Evaluator
from utils import set_seed


def main():
    print(f"Initializing {config.PROJECT_NAME}...")
    print(f"Model: {config.MODEL_ARCH} with {config.BACKBONE if config.MODEL_ARCH == 'DeepLabv3' else config.SEGFORMER_MODEL}")
    
    # Save config state
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    config.save_config(os.path.join(config.OUTPUT_DIR, 'run_config.txt'))
    print(f"Configuration saved to {os.path.join(config.OUTPUT_DIR, 'run_config.txt')}")
    
    # Set seed for reproducibility
    set_seed(config.SEED)
    
    # Setup data
    print("Loading dataset...")
    data_manager = DataLoaderManager(config)
    train_loader, val_loader, test_loader = data_manager.get_dataloaders()
    
    # Create model
    print("Creating model...")
    base_model = get_model(config)
    model = SegmentationWrapper(base_model, config.MODEL_ARCH)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Train
    print("\n" + "=" * 50)
    print("Starting Training")
    print("=" * 50)
    trainer = Trainer(config, model, train_loader, val_loader, test_loader)
    history = trainer.train()
    
    # Evaluate
    print("\n" + "=" * 50)
    print("Evaluating on Test Set")
    print("=" * 50)
    evaluator = Evaluator(config, model, test_loader)
    metrics = evaluator.evaluate(load_best=True)
    
    # Save results
    print("\n" + "=" * 50)
    print("Saving Results")
    print("=" * 50)
    evaluator.save_metrics_table(metrics, history)
    evaluator.plot_training_curves(history)
    evaluator.visualize_predictions(num_samples=8)
    
    print("\n" + "=" * 50)
    print("Process Completed Successfully!")
    print("=" * 50)
    print(f"Results saved to: {config.OUTPUT_DIR}")


if __name__ == "__main__":
    main()

