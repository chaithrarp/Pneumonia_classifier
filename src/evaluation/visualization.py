import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import torch
from torchvision import transforms
from PIL import Image
import cv2

class ModelVisualizer:
    def __init__(self, model, device, class_names=['NORMAL', 'PNEUMONIA']):
        self.model = model
        self.device = device
        self.class_names = class_names
        
    def plot_sample_predictions(self, test_loader, num_samples=8, save_path=None):
        self.model.eval()
        
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        axes = axes.ravel()
        
        with torch.no_grad():
            for i, (images, labels) in enumerate(test_loader):
                if i >= num_samples:
                    break
                    
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                probs = torch.softmax(outputs, dim=1)
                _, preds = torch.max(outputs, 1)
                
                for j in range(min(len(images), num_samples - i * len(images))):
                    idx = i * test_loader.batch_size + j
                    if idx >= num_samples:
                        break
                        
                    img = images[j].cpu()
                    img = img.permute(1, 2, 0)
                    img = img * torch.tensor([0.229, 0.224, 0.225]) + torch.tensor([0.485, 0.456, 0.406])
                    img = torch.clamp(img, 0, 1)
                    
                    true_label = self.class_names[labels[j].item()]
                    pred_label = self.class_names[preds[j].item()]
                    confidence = probs[j][preds[j]].item() * 100
                    
                    color = 'green' if preds[j] == labels[j] else 'red'
                    
                    axes[idx].imshow(img)
                    axes[idx].set_title(f'True: {true_label}\nPred: {pred_label} ({confidence:.1f}%)', 
                                      color=color, fontsize=10)
                    axes[idx].axis('off')
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_feature_maps(self, image_path, layer_name=None, save_path=None):
        def hook_function(module, input, output):
            self.feature_maps = output
        
        if layer_name is None:
            if hasattr(self.model, 'resnet'):
                target_layer = self.model.resnet.layer4
            elif hasattr(self.model, 'vgg'):
                target_layer = self.model.vgg.features[-3]
            else:
                target_layer = self.model.conv_block4
        
        hook = target_layer.register_forward_hook(hook_function)
        
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        image = Image.open(image_path).convert('RGB')
        input_tensor = transform(image).unsqueeze(0).to(self.device)
        
        self.model.eval()
        with torch.no_grad():
            _ = self.model(input_tensor)
        
        feature_maps = self.feature_maps[0].cpu()
        
        num_maps = min(16, feature_maps.shape[0])
        fig, axes = plt.subplots(4, 4, figsize=(12, 12))
        
        for i in range(num_maps):
            row = i // 4
            col = i % 4
            axes[row, col].imshow(feature_maps[i], cmap='viridis')
            axes[row, col].set_title(f'Feature Map {i+1}')
            axes[row, col].axis('off')
        
        plt.suptitle('Feature Maps Visualization')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        hook.remove()
    
    def plot_class_distribution(self, data_loader, save_path=None):
        class_counts = {name: 0 for name in self.class_names}
        
        for _, labels in data_loader:
            for label in labels:
                class_counts[self.class_names[label.item()]] += 1
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(class_counts.keys(), class_counts.values(), 
                      color=['lightblue', 'lightcoral'])
        
        plt.title('Class Distribution in Dataset')
        plt.xlabel('Classes')
        plt.ylabel('Number of Samples')
        
        for bar, count in zip(bars, class_counts.values()):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                    str(count), ha='center', va='bottom')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_grad_cam(self, image_path, save_path=None):
        def get_gradcam(model, image_tensor, target_class):
            gradients = []
            activations = []
            
            def backward_hook(module, grad_input, grad_output):
                gradients.append(grad_output[0])
            
            def forward_hook(module, input, output):
                activations.append(output)
            
            if hasattr(model, 'resnet'):
                target_layer = model.resnet.layer4
            elif hasattr(model, 'vgg'):
                target_layer = model.vgg.features[-1]
            else:
                target_layer = model.conv_block4
            
            backward_hook_handle = target_layer.register_backward_hook(backward_hook)
            forward_hook_handle = target_layer.register_forward_hook(forward_hook)
            
            model.eval()
            output = model(image_tensor)
            model.zero_grad()
            
            output[0][target_class].backward()
            
            gradient = gradients[0][0]
            activation = activations[0][0]
            
            weights = torch.mean(gradient, dim=(1, 2))
            grad_cam = torch.zeros(activation.shape[1:])
            
            for i, w in enumerate(weights):
                grad_cam += w * activation[i]
            
            grad_cam = torch.relu(grad_cam)
            grad_cam = grad_cam / torch.max(grad_cam)
            
            backward_hook_handle.remove()
            forward_hook_handle.remove()
            
            return grad_cam.cpu().numpy()
        
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        image = Image.open(image_path).convert('RGB')
        input_tensor = transform(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            output = self.model(input_tensor)
            _, predicted = torch.max(output, 1)
            predicted_class = predicted.item()
        
        grad_cam = get_gradcam(self.model, input_tensor, predicted_class)
        grad_cam_resized = cv2.resize(grad_cam, (224, 224))
        
        original_image = np.array(image.resize((224, 224)))
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        axes[0].imshow(original_image)
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        axes[1].imshow(grad_cam_resized, cmap='jet')
        axes[1].set_title('Grad-CAM')
        axes[1].axis('off')
        
        superimposed = original_image * 0.6 + np.expand_dims(grad_cam_resized, axis=2) * 0.4 * 255
        axes[2].imshow(superimposed.astype(np.uint8))
        axes[2].set_title(f'Superimposed (Pred: {self.class_names[predicted_class]})')
        axes[2].axis('off')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()