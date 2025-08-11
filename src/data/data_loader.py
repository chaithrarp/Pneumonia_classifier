import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
import pandas as pd
from pathlib import Path

class PneumoniaDataset(Dataset):
    def __init__(self, data_dir, transform=None, split='train'):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.split = split
        self.image_paths = []
        self.labels = []
        self.classes = ['NORMAL', 'PNEUMONIA']
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        
        self._load_data()
    
    def _load_data(self):
        split_dir = self.data_dir / self.split
        for class_name in self.classes:
            class_dir = split_dir / class_name
            if class_dir.exists():
                # Updated to handle both .jpeg and .jpg extensions
                for img_path in list(class_dir.glob('*.jpeg')) + list(class_dir.glob('*.jpg')):
                    self.image_paths.append(str(img_path))
                    self.labels.append(self.class_to_idx[class_name])
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
            
        return image, label

def get_data_loaders(config):
    """
    Create data loaders for training, validation, and testing.
    
    Args:
        config: Configuration object containing all necessary parameters
        
    Returns:
        tuple: (train_loader, val_loader, test_loader)
    """
    # Get image size as tuple
    image_size = config.get('data.image_size')
    if isinstance(image_size, list):
        image_size = tuple(image_size)
    
    train_transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.RandomHorizontalFlip(config.get('augmentation.horizontal_flip')),
        transforms.RandomRotation(config.get('augmentation.rotation')),
        transforms.ColorJitter(
            brightness=config.get('augmentation.brightness'),
            contrast=config.get('augmentation.contrast')
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_test_transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    train_dataset = PneumoniaDataset(
        config.get('data.raw_path'), 
        transform=train_transform, 
        split='train'
    )
    val_dataset = PneumoniaDataset(
        config.get('data.raw_path'), 
        transform=val_test_transform, 
        split='val'
    )
    test_dataset = PneumoniaDataset(
        config.get('data.raw_path'), 
        transform=val_test_transform, 
        split='test'
    )
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config.get('data.batch_size'),
        shuffle=True, 
        num_workers=config.get('data.num_workers')
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config.get('data.batch_size'),
        shuffle=False, 
        num_workers=config.get('data.num_workers')
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=config.get('data.batch_size'),
        shuffle=False, 
        num_workers=config.get('data.num_workers')
    )
    
    return train_loader, val_loader, test_loader