import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import ResNet50_Weights, ResNet18_Weights

class ResNet50Model(nn.Module):
    def __init__(self, num_classes=2, pretrained=True, dropout=0.5):
        super(ResNet50Model, self).__init__()
        
        # Use the new weights parameter instead of pretrained
        if pretrained:
            weights = ResNet50_Weights.IMAGENET1K_V2  # Latest weights
        else:
            weights = None
            
        self.resnet = models.resnet50(weights=weights)
        
        in_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        return self.resnet(x)

class ResNet18Model(nn.Module):
    def __init__(self, num_classes=2, pretrained=True, dropout=0.5):
        super(ResNet18Model, self).__init__()
        
        # Use the new weights parameter instead of pretrained
        if pretrained:
            weights = ResNet18_Weights.IMAGENET1K_V1  # Latest weights
        else:
            weights = None
            
        self.resnet = models.resnet18(weights=weights)
        
        in_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        return self.resnet(x)

def get_resnet_model(model_type='resnet50', config=None):
    """
    Factory function to create ResNet models based on configuration.
    
    Args:
        model_type (str): Either 'resnet50' or 'resnet18'
        config: Configuration object containing model parameters
        
    Returns:
        ResNet model instance
    """
    if config is None:
        # Default values if no config provided
        num_classes = 2
        pretrained = True
        dropout = 0.5
    else:
        num_classes = config.get('models.resnet50.num_classes', 2)
        pretrained = config.get('models.resnet50.pretrained', True)
        dropout = config.get('models.resnet50.dropout', 0.5)
    
    if model_type.lower() == 'resnet50':
        return ResNet50Model(
            num_classes=num_classes,
            pretrained=pretrained,
            dropout=dropout
        )
    elif model_type.lower() == 'resnet18':
        return ResNet18Model(
            num_classes=num_classes,
            pretrained=pretrained,
            dropout=dropout
        )
    else:
        raise ValueError(f"Unsupported model type: {model_type}. Choose 'resnet50' or 'resnet18'.")