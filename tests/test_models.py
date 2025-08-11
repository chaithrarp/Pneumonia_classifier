import unittest
import torch
import torch.nn as nn
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.models.resnet_model import ResNet50Model
from src.models.vgg_model import VGG16Model
from src.models.custom_model import CustomCNNModel

class TestModels(unittest.TestCase):
    
    def setUp(self):
        """Initialize test parameters"""
        self.batch_size = 4
        self.num_classes = 2
        self.input_tensor = torch.randn(self.batch_size, 3, 224, 224)
        
    def test_resnet50_architecture(self):
        """Test ResNet50 model architecture and output shape"""
        model = ResNet50Model(num_classes=self.num_classes)
        output = model(self.input_tensor)
        
        # Test output shape
        self.assertEqual(output.shape, torch.Size([self.batch_size, self.num_classes]))
        
        # Test if model parameters are trainable
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        self.assertGreater(total_params, 1000000)  # ResNet50 should have >1M params
        self.assertEqual(total_params, trainable_params)  # All params should be trainable
        
    def test_vgg16_forward_pass(self):
        """Test VGG16 model forward pass"""
        model = VGG16Model(num_classes=self.num_classes)
        model.eval()
        
        with torch.no_grad():
            output = model(self.input_tensor)
            
        self.assertEqual(output.shape, torch.Size([self.batch_size, self.num_classes]))
        self.assertFalse(torch.isnan(output).any())  # No NaN values
        
    def test_custom_model_gradients(self):
        """Test custom model gradient computation"""
        model = CustomCNNModel(num_classes=self.num_classes)
        criterion = nn.CrossEntropyLoss()
        
        # Forward pass
        output = model(self.input_tensor)
        target = torch.randint(0, self.num_classes, (self.batch_size,))
        loss = criterion(output, target)
        
        # Backward pass
        loss.backward()
        
        # Check if gradients are computed
        has_gradients = any(p.grad is not None for p in model.parameters())
        self.assertTrue(has_gradients)
        
    def test_model_inference_mode(self):
        """Test model behavior in inference mode"""
        model = ResNet50Model(num_classes=self.num_classes)
        
        # Training mode
        model.train()
        output_train = model(self.input_tensor)
        
        # Eval mode
        model.eval()
        with torch.no_grad():
            output_eval = model(self.input_tensor)
            
        # Outputs should be different due to dropout/batch norm
        self.assertFalse(torch.allclose(output_train, output_eval, atol=1e-6))
        
    def test_model_save_load(self):
        """Test model state dict save/load functionality"""
        model1 = ResNet50Model(num_classes=self.num_classes)
        model2 = ResNet50Model(num_classes=self.num_classes)
        
        # Get initial outputs
        output1_before = model1(self.input_tensor)
        output2_before = model2(self.input_tensor)
        
        # They should be different (random initialization)
        self.assertFalse(torch.allclose(output1_before, output2_before))
        
        # Save and load state dict
        state_dict = model1.state_dict()
        model2.load_state_dict(state_dict)
        
        # Now outputs should be identical
        output1_after = model1(self.input_tensor)
        output2_after = model2(self.input_tensor)
        self.assertTrue(torch.allclose(output1_after, output2_after))

if __name__ == '__main__':
    unittest.main()