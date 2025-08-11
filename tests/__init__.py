"""
Pneumonia Detection Project - Test Suite
========================================

Comprehensive test suite for the pneumonia detection system.

Test Modules:
- test_data_loader: Data loading and preprocessing validation
- test_models: Model architecture and training tests  
- test_preprocessing: Image preprocessing and augmentation tests

Usage:
    # Run all tests
    python -m pytest tests/
    
    # Run specific test file
    python -m pytest tests/test_models.py
    
    # Run with coverage
    python -m pytest tests/ --cov=src/
    
    # Run specific test method
    python -m pytest tests/test_models.py::TestModels::test_resnet50_architecture
"""

import sys
import os

# Add project root to Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

__version__ = "1.0.0"
__author__ = "Pneumonia Detection Team"