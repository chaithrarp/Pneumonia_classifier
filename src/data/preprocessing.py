import cv2
import numpy as np
from PIL import Image
import os
from pathlib import Path
from tqdm import tqdm

class ImagePreprocessor:
    def __init__(self, target_size=(224, 224)):
        self.target_size = target_size
    
    def resize_image(self, image_path, output_path):
        image = cv2.imread(str(image_path))
        if image is not None:
            resized = cv2.resize(image, self.target_size)
            cv2.imwrite(str(output_path), resized)
            return True
        return False
    
    def enhance_contrast(self, image_path, output_path):
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if image is not None:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            enhanced = clahe.apply(image)
            enhanced_rgb = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
            cv2.imwrite(str(output_path), enhanced_rgb)
            return True
        return False
    
    def normalize_image(self, image_path, output_path):
        image = cv2.imread(str(image_path))
        if image is not None:
            normalized = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
            cv2.imwrite(str(output_path), normalized)
            return True
        return False
    
    def preprocess_dataset(self, input_dir, output_dir, operations=['resize']):
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        for split in ['train', 'val', 'test']:
            split_input = input_path / split
            split_output = output_path / split
            
            if split_input.exists():
                for class_name in ['NORMAL', 'PNEUMONIA']:
                    class_input = split_input / class_name
                    class_output = split_output / class_name
                    class_output.mkdir(parents=True, exist_ok=True)
                    
                    if class_input.exists():
                        for img_file in tqdm(class_input.glob('*.jpeg'), 
                                           desc=f'Processing {split}/{class_name}'):
                            output_file = class_output / img_file.name
                            
                            if 'resize' in operations:
                                self.resize_image(img_file, output_file)
                            elif 'enhance' in operations:
                                self.enhance_contrast(img_file, output_file)
                            elif 'normalize' in operations:
                                self.normalize_image(img_file, output_file)

def preprocess_data(config):
    preprocessor = ImagePreprocessor(
        target_size=tuple(config.get('data.image_size'))
    )
    
    preprocessor.preprocess_dataset(
        config.get('data.raw_path'),
        config.get('data.processed_path'),
        operations=['resize', 'enhance']
    )