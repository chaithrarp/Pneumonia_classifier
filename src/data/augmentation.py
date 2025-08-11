import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import random

class DataAugmentor:
    def __init__(self, config):
        self.config = config
        self.transform = A.Compose([
            A.HorizontalFlip(p=config.get('augmentation.horizontal_flip')),
            A.Rotate(limit=config.get('augmentation.rotation'), p=0.7),
            A.RandomBrightnessContrast(
                brightness_limit=config.get('augmentation.brightness'),
                contrast_limit=config.get('augmentation.contrast'),
                p=0.6
            ),
            A.ShiftScaleRotate(
                shift_limit=0.1,
                scale_limit=0.2,
                rotate_limit=15,
                p=0.5
            ),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
            A.ElasticTransform(p=0.3),
        ])
    
    def augment_image(self, image_path):
        image = cv2.imread(str(image_path))
        if image is not None:
            augmented = self.transform(image=image)
            return augmented['image']
        return None
    
    def create_augmented_dataset(self, input_dir, output_dir, augment_factor=3):
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        for split in ['train']:
            split_input = input_path / split
            split_output = output_path / split
            
            if split_input.exists():
                for class_name in ['NORMAL', 'PNEUMONIA']:
                    class_input = split_input / class_name
                    class_output = split_output / class_name
                    class_output.mkdir(parents=True, exist_ok=True)
                    
                    if class_input.exists():
                        image_files = list(class_input.glob('*.jpeg'))
                        
                        for img_file in tqdm(image_files, 
                                           desc=f'Augmenting {split}/{class_name}'):
                            original_image = cv2.imread(str(img_file))
                            if original_image is not None:
                                cv2.imwrite(str(class_output / img_file.name), original_image)
                                
                                for i in range(augment_factor):
                                    aug_image = self.augment_image(img_file)
                                    if aug_image is not None:
                                        aug_filename = f"{img_file.stem}_aug_{i}{img_file.suffix}"
                                        cv2.imwrite(str(class_output / aug_filename), aug_image)

def create_augmented_data(config):
    augmentor = DataAugmentor(config)
    augmentor.create_augmented_dataset(
        config.get('data.processed_path'),
        config.get('data.augmented_path'),
        augment_factor=2
    )