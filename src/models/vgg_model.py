import torch
import torch.nn as nn
import torchvision.models as models

class VGG16Model(nn.Module):
    def __init__(self, num_classes=2, pretrained=True, dropout=0.5):
        super(VGG16Model, self).__init__()
        self.vgg = models.vgg16(pretrained=pretrained)
        
        self.vgg.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(True),
            nn.Dropout(dropout),
            nn.Linear(4096, 4096),
            nn.ReLU(True),
            nn.Dropout(dropout),
            nn.Linear(4096, 1024),
            nn.ReLU(True),
            nn.Dropout(dropout),
            nn.Linear(1024, num_classes)
        )
    
    def forward(self, x):
        return self.vgg(x)

class VGG11Model(nn.Module):
    def __init__(self, num_classes=2, pretrained=True, dropout=0.5):
        super(VGG11Model, self).__init__()
        self.vgg = models.vgg11(pretrained=pretrained)
        
        self.vgg.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 2048),
            nn.ReLU(True),
            nn.Dropout(dropout),
            nn.Linear(2048, 1024),
            nn.ReLU(True),
            nn.Dropout(dropout),
            nn.Linear(1024, num_classes)
        )
    
    def forward(self, x):
        return self.vgg(x)

def get_vgg_model(model_type='vgg16', config=None):
    if model_type == 'vgg16':
        return VGG16Model(
            num_classes=config.get('models.vgg16.num_classes', 2),
            pretrained=config.get('models.vgg16.pretrained', True),
            dropout=config.get('models.vgg16.dropout', 0.5)
        )
    elif model_type == 'vgg11':
        return VGG11Model(
            num_classes=config.get('models.vgg16.num_classes', 2),
            pretrained=config.get('models.vgg16.pretrained', True),
            dropout=config.get('models.vgg16.dropout', 0.5)
        )