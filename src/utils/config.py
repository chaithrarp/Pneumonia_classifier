import yaml
import os
from typing import Any, Optional

class Config:
    """Configuration manager for the pneumonia detection project."""
    
    def __init__(self, config_path: str):
        """
        Initialize configuration from YAML file.
        
        Args:
            config_path (str): Path to the configuration YAML file
        """
        self.config_path = config_path
        self.config_data = {}
        self.load_config()
    
    def load_config(self):
        """Load configuration from YAML file."""
        try:
            if os.path.exists(self.config_path):
                with open(self.config_path, 'r', encoding='utf-8') as file:
                    self.config_data = yaml.safe_load(file) or {}
                print(f"✅ Configuration loaded from {self.config_path}")
            else:
                print(f"⚠️ Configuration file not found: {self.config_path}")
                print("Using default configuration...")
                self.config_data = self._get_default_config()
        except yaml.YAMLError as e:
            print(f"❌ Error parsing YAML configuration: {e}")
            print("Using default configuration...")
            self.config_data = self._get_default_config()
        except Exception as e:
            print(f"❌ Error loading configuration: {e}")
            print("Using default configuration...")
            self.config_data = self._get_default_config()
    
    def _get_default_config(self) -> dict:
        """Return default configuration if file is not available."""
        return {
            'data': {
                'raw_path': 'data/raw/chest_xray',
                'processed_path': 'data/processed',
                'augmented_path': 'data/augmented',
                'image_size': [224, 224],
                'batch_size': 32,
                'num_workers': 4
            },
            'training': {
                'epochs': 50,
                'learning_rate': 0.001,
                'weight_decay': 0.0001,
                'patience': 10,
                'validation_split': 0.2
            },
            'models': {
                'resnet50': {
                    'pretrained': True,
                    'num_classes': 2,
                    'dropout': 0.5
                },
                'vgg16': {
                    'pretrained': True,
                    'num_classes': 2,
                    'dropout': 0.5
                },
                'custom': {
                    'num_classes': 2,
                    'dropout': 0.3
                }
            },
            'augmentation': {
                'horizontal_flip': 0.5,
                'rotation': 15,
                'brightness': 0.2,
                'contrast': 0.2
            },
            'logging': {
                'log_dir': 'results/logs',
                'save_dir': 'models'
            },
            'deployment': {
                'model_path': 'models/best_model.pth',
                'host': '0.0.0.0',
                'port': 5000
            }
        }
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value using dot notation.
        
        Args:
            key (str): Configuration key in dot notation (e.g., 'models.resnet50.num_classes')
            default: Default value to return if key is not found
            
        Returns:
            Configuration value or default
        """
        try:
            keys = key.split('.')
            value = self.config_data
            
            for k in keys:
                if isinstance(value, dict) and k in value:
                    value = value[k]
                else:
                    return default
            
            return value
        except Exception:
            return default
    
    def set(self, key: str, value: Any):
        """
        Set configuration value using dot notation.
        
        Args:
            key (str): Configuration key in dot notation
            value: Value to set
        """
        keys = key.split('.')
        config = self.config_data
        
        # Navigate to the parent dictionary
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        # Set the value
        config[keys[-1]] = value
    
    def save_config(self, path: Optional[str] = None):
        """
        Save current configuration to YAML file.
        
        Args:
            path (str, optional): Path to save configuration. Uses original path if None.
        """
        save_path = path or self.config_path
        try:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, 'w', encoding='utf-8') as file:
                yaml.safe_dump(self.config_data, file, default_flow_style=False, indent=2)
            print(f"✅ Configuration saved to {save_path}")
        except Exception as e:
            print(f"❌ Error saving configuration: {e}")
    
    def update(self, updates: dict):
        """
        Update configuration with a dictionary of values.
        
        Args:
            updates (dict): Dictionary of configuration updates
        """
        def deep_update(base_dict, update_dict):
            for key, value in update_dict.items():
                if key in base_dict and isinstance(base_dict[key], dict) and isinstance(value, dict):
                    deep_update(base_dict[key], value)
                else:
                    base_dict[key] = value
        
        deep_update(self.config_data, updates)
    
    def to_dict(self) -> dict:
        """Return the entire configuration as a dictionary."""
        return self.config_data.copy()
    
    def print_config(self):
        """Print the current configuration in a readable format."""
        print("\n📋 Current Configuration:")
        print("=" * 50)
        self._print_dict(self.config_data)
        print("=" * 50)
    
    def _print_dict(self, d: dict, indent: int = 0):
        """Recursively print dictionary with indentation."""
        for key, value in d.items():
            if isinstance(value, dict):
                print("  " * indent + f"{key}:")
                self._print_dict(value, indent + 1)
            else:
                print("  " * indent + f"{key}: {value}")

# Convenience function to create config instance
def load_config(config_path: str = 'config.yaml') -> Config:
    """
    Load configuration from file.
    
    Args:
        config_path (str): Path to configuration file
        
    Returns:
        Config instance
    """
    return Config(config_path)