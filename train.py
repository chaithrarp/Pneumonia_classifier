from src.training.trainer import Trainer
from src.models.resnet_model import ResNet50Model
from src.data.data_loader import get_data_loaders
from src.utils.config import Config
import torch

def main():
    # Load config
    config = Config('config.yaml')
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load model
    model = ResNet50Model(num_classes=2)  # Adjust num_classes if needed
    
    # Load data
    train_loader, val_loader, _ = get_data_loaders(config)

    
    # Initialize trainer
    trainer = Trainer(model, train_loader, val_loader, config, device)
    
    # Train
    trainer.train()
    print("Training complete.")

if __name__ == "__main__":
    main()
