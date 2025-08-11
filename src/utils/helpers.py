import torch
import numpy as np
import random
import os
from pathlib import Path
import json

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def save_model(model, path, epoch, loss, accuracy):
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'loss': loss,
        'accuracy': accuracy,
    }, path)

def load_model(model, path):
    checkpoint = torch.load(path, map_location=torch.device('cpu'))
    model.load_state_dict(checkpoint['model_state_dict'])
    return model, checkpoint

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def save_metrics(metrics, path):
    with open(path, 'w') as f:
        json.dump(metrics, f, indent=4)