import unittest
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
import tempfile
import os
from PIL import Image
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data.data_loader import PneumoniaDataset, get_data_loaders

class TestDataLoader(unittest.TestCase):
    
    def setUp(self):
        """Create temporary test data"""
        self.temp_dir = tempfile.mkdtemp()
        self.create_mock_dataset()
        
    def create_mock_dataset(self):
        """Create mock chest X-ray images"""
        for split in ['train', 'val', 'test']:
            for class_name in ['NORMAL', 'PNEUMONIA']:
                class_dir = os.path.join(self.temp_dir, split, class_name)
                os.makedirs(class_dir, exist_ok=True)
                
                # Create 5 mock images per class
                for i in range(5):
                    img = Image.new('RGB', (512, 512), color='gray')
                    img.save(os.path.join(class_dir, f'image_{i}.jpg'))
    
    def test_dataset_creation(self):
        """Test dataset initialization"""
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])
        
        dataset = PneumoniaDataset(
            root_dir=os.path.join(self.temp_dir, 'train'),
            transform=transform
        )
        
        self.assertEqual(len(dataset), 10)  # 5 normal + 5 pneumonia
        
    def test_data_loader_output(self):
        """Test data loader returns correct tensor shapes"""
        train_loader, val_loader, test_loader = get_data_loaders(
            data_dir=self.temp_dir,
            batch_size=2,
            num_workers=0
        )
        
        # Test batch shape
        batch = next(iter(train_loader))
        images, labels = batch
        
        self.assertEqual(images.shape, torch.Size([2, 3, 224, 224]))
        self.assertEqual(labels.shape, torch.Size([2]))
        self.assertTrue(torch.all(labels < 2))  # Labels should be 0 or 1
        
    def test_class_balance_tracking(self):
        """Test if dataset tracks class distribution"""
        dataset = PneumoniaDataset(os.path.join(self.temp_dir, 'train'))
        class_counts = dataset.get_class_distribution()
        
        self.assertEqual(class_counts['NORMAL'], 5)
        self.assertEqual(class_counts['PNEUMONIA'], 5)
        
    def tearDown(self):
        """Clean up temporary files"""
        import shutil
        shutil.rmtree(self.temp_dir)

if __name__ == '__main__':
    unittest.main()