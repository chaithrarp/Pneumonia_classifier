import unittest
import torch
import numpy as np
from PIL import Image
import tempfile
import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data.preprocessing import ImagePreprocessor, normalize_xray, enhance_contrast
from src.data.augmentation import PneumoniaAugmentation

class TestPreprocessing(unittest.TestCase):
    
    def setUp(self):
        """Create test images"""
        self.test_image_rgb = Image.new('RGB', (512, 512), color=(128, 128, 128))
        self.test_image_grayscale = Image.new('L', (300, 400), color=100)
        self.preprocessor = ImagePreprocessor(target_size=(224, 224))
        
    def test_image_resize(self):
        """Test image resizing functionality"""
        resized = self.preprocessor.resize_image(self.test_image_rgb, (224, 224))
        
        self.assertEqual(resized.size, (224, 224))
        self.assertEqual(resized.mode, 'RGB')
        
    def test_grayscale_to_rgb_conversion(self):
        """Test grayscale to RGB conversion"""
        rgb_image = self.preprocessor.convert_to_rgb(self.test_image_grayscale)
        
        self.assertEqual(rgb_image.mode, 'RGB')
        self.assertEqual(rgb_image.size, self.test_image_grayscale.size)
        
    def test_normalization_values(self):
        """Test image normalization produces correct value ranges"""
        # Create test tensor
        test_tensor = torch.randn(3, 224, 224)
        normalized = normalize_xray(test_tensor)
        
        # Check if normalization maintains tensor shape
        self.assertEqual(normalized.shape, test_tensor.shape)
        
        # ImageNet normalization should center around 0
        self.assertLess(abs(normalized.mean().item()), 1.0)
        
    def test_contrast_enhancement(self):
        """Test contrast enhancement functionality"""
        # Create low contrast image
        low_contrast = Image.new('RGB', (100, 100), color=(127, 127, 127))
        enhanced = enhance_contrast(low_contrast, factor=2.0)
        
        # Enhanced image should be different
        self.assertNotEqual(list(low_contrast.getdata()), list(enhanced.getdata()))
        
    def test_augmentation_pipeline(self):
        """Test data augmentation pipeline"""
        augmenter = PneumoniaAugmentation(
            rotation_range=15,
            brightness_range=0.2,
            zoom_range=0.1
        )
        
        # Apply augmentation
        augmented = augmenter(self.test_image_rgb)
        
        # Should return PIL Image
        self.assertIsInstance(augmented, Image.Image)
        self.assertEqual(augmented.mode, 'RGB')
        
    def test_preprocessing_pipeline_consistency(self):
        """Test full preprocessing pipeline consistency"""
        pipeline_results = []
        
        # Run same image through pipeline multiple times
        for _ in range(5):
            processed = self.preprocessor.preprocess(
                self.test_image_rgb,
                apply_normalization=True
            )
            pipeline_results.append(processed)
            
        # Results should be identical (deterministic preprocessing)
        for result in pipeline_results[1:]:
            self.assertTrue(torch.allclose(pipeline_results[0], result))
            
    def test_batch_preprocessing(self):
        """Test batch processing efficiency"""
        images = [self.test_image_rgb] * 10
        
        # Process batch
        batch_result = self.preprocessor.preprocess_batch(images)
        
        # Check batch dimensions
        self.assertEqual(batch_result.shape[0], 10)  # Batch size
        self.assertEqual(batch_result.shape[1:], torch.Size([3, 224, 224]))  # Image dims
        
    def test_edge_cases(self):
        """Test preprocessing with edge cases"""
        # Very small image
        tiny_image = Image.new('RGB', (10, 10), color='red')
        processed_tiny = self.preprocessor.preprocess(tiny_image)
        self.assertEqual(processed_tiny.shape, torch.Size([3, 224, 224]))
        
        # Very large image
        large_image = Image.new('RGB', (2000, 3000), color='blue')
        processed_large = self.preprocessor.preprocess(large_image)
        self.assertEqual(processed_large.shape, torch.Size([3, 224, 224]))
        
    def test_memory_efficiency(self):
        """Test memory usage during preprocessing"""
        import gc
        import psutil
        import os
        
        process = psutil.Process(os.getpid())
        initial_memory = process.memory_info().rss
        
        # Process many images
        for _ in range(100):
            large_img = Image.new('RGB', (1000, 1000), color='white')
            _ = self.preprocessor.preprocess(large_img)
            del large_img
            
        gc.collect()
        final_memory = process.memory_info().rss
        memory_increase = (final_memory - initial_memory) / 1024 / 1024  # MB
        
        # Memory increase should be reasonable (<100MB)
        self.assertLess(memory_increase, 100)

if __name__ == '__main__':
    unittest.main()