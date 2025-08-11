# app.py - Fixed Flask application with proper model loading
from flask import Flask, request, jsonify, render_template, redirect, url_for, send_from_directory
import torch
import torch.nn.functional as F
from torchvision import transforms, models
from torchvision.models import ResNet50_Weights, VGG16_Weights
from PIL import Image
import io
import base64
import sys
import os
import uuid
from datetime import datetime
import traceback
import numpy as np
import json
import torch.nn as nn

# Add the src directory to the Python path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

class ResNet50Model(nn.Module):
    """Custom ResNet50 model for pneumonia detection"""
    def __init__(self, num_classes=2, pretrained=True, dropout=0.5):
        super(ResNet50Model, self).__init__()
        
        if pretrained:
            weights = ResNet50_Weights.IMAGENET1K_V2
        else:
            weights = None
            
        self.resnet = models.resnet50(weights=weights)
        
        # Replace the final classification layer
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

class VGG16Model(nn.Module):
    """Custom VGG16 model for pneumonia detection"""
    def __init__(self, num_classes=2, pretrained=True, dropout=0.5):
        super(VGG16Model, self).__init__()
        
        if pretrained:
            weights = VGG16_Weights.IMAGENET1K_V1
        else:
            weights = None
            
        self.vgg = models.vgg16(weights=weights)
        
        # Replace the final classification layer
        self.vgg.classifier[6] = nn.Linear(self.vgg.classifier[6].in_features, num_classes)
        
        # Add dropout to classifier if needed
        if dropout > 0:
            classifier = list(self.vgg.classifier.children())
            classifier.insert(-1, nn.Dropout(dropout))
            self.vgg.classifier = nn.Sequential(*classifier)
    
    def forward(self, x):
        return self.vgg(x)

app = Flask(__name__, template_folder='templates', static_folder='static')

# Configuration
base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
models_dir = os.path.join(base_dir, 'models')

# Create necessary directories
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'static', 'uploads')
REPORTS_FOLDER = os.path.join(os.path.dirname(__file__), 'static', 'reports')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(REPORTS_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['REPORTS_FOLDER'] = REPORTS_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🖥️ Using device: {device}")

# Global variables
model = None
model_loaded = False
model_type = None
model_path = None
analysis_history = []

def find_best_model():
    """Find the best available model in the models directory"""
    print("🔍 Searching for trained models...")
    
    # Priority order: resnet50 > vgg16 > custom
    model_priorities = ['resnet50', 'vgg16', 'custom']
    
    for model_name in model_priorities:
        model_dir = os.path.join(models_dir, model_name)
        if not os.path.exists(model_dir):
            continue
            
        print(f"📂 Checking {model_dir}...")
        
        # Look for best_model.pth first, then other .pth files
        potential_files = []
        
        if os.path.exists(os.path.join(model_dir, 'best_model.pth')):
            potential_files.append(('best_model.pth', 'best'))
        
        # Look for other .pth files, prioritize higher epoch numbers
        for file in os.listdir(model_dir):
            if file.endswith('.pth') and file != 'best_model.pth':
                if 'checkpoint_epoch_' in file:
                    try:
                        epoch_num = int(file.split('_')[-1].replace('.pth', ''))
                        potential_files.append((file, epoch_num))
                    except:
                        potential_files.append((file, 0))
                else:
                    potential_files.append((file, 0))
        
        if potential_files:
            # Sort by priority (best model first, then highest epoch)
            potential_files.sort(key=lambda x: (x[1] == 'best', x[1] if isinstance(x[1], int) else 0), reverse=True)
            
            selected_file = potential_files[0][0]
            full_path = os.path.join(model_dir, selected_file)
            
            print(f"✅ Found model: {full_path}")
            return full_path, model_name
    
    print("❌ No trained models found!")
    return None, None

def load_model():
    """Load the trained model with proper error handling"""
    global model, model_loaded, model_type, model_path
    
    try:
        # Find the best available model
        model_path, model_type = find_best_model()
        
        if not model_path:
            print("❌ No trained models found. Using pretrained ImageNet model as fallback.")
            model = ResNet50Model(num_classes=2, pretrained=True, dropout=0.5)
            model.to(device)
            model.eval()
            model_loaded = True
            model_type = 'resnet50_pretrained'
            print("⚠️ WARNING: Using untrained model - predictions will be unreliable!")
            return True
        
        print(f"🔄 Loading model from: {model_path}")
        print(f"🏗️ Model type: {model_type}")
        
        # Create model architecture based on type
        if model_type == 'resnet50':
            print("🏗️ Creating ResNet50 architecture...")
            model = ResNet50Model(num_classes=2, pretrained=False, dropout=0.5)
        elif model_type == 'vgg16':
            print("🏗️ Creating VGG16 architecture...")
            model = VGG16Model(num_classes=2, pretrained=False, dropout=0.5)
        else:
            print("🏗️ Creating default ResNet50 architecture...")
            model = ResNet50Model(num_classes=2, pretrained=False, dropout=0.5)
        
        # Load checkpoint
        print("📥 Loading checkpoint...")
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        
        print(f"📋 Checkpoint keys: {list(checkpoint.keys()) if isinstance(checkpoint, dict) else 'Direct state dict'}")
        
        # Handle different checkpoint formats
        if isinstance(checkpoint, dict):
            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
                print("📋 Using model_state_dict from checkpoint")
            elif 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
                print("📋 Using state_dict from checkpoint")
            elif 'model' in checkpoint:
                state_dict = checkpoint['model']
                print("📋 Using model from checkpoint")
            else:
                state_dict = checkpoint
                print("📋 Using entire checkpoint as state_dict")
        else:
            state_dict = checkpoint
            print("📋 Checkpoint is direct state_dict")
        
        # Clean state dict keys (remove 'module.' prefix if present)
        cleaned_state_dict = {}
        for key, value in state_dict.items():
            new_key = key.replace('module.', '') if key.startswith('module.') else key
            cleaned_state_dict[new_key] = value
        
        # Load state dict
        try:
            model.load_state_dict(cleaned_state_dict, strict=True)
            print("✅ Model loaded with strict=True")
        except RuntimeError as e:
            print(f"⚠️ Strict loading failed: {e}")
            print("🔄 Trying with strict=False...")
            missing_keys, unexpected_keys = model.load_state_dict(cleaned_state_dict, strict=False)
            if missing_keys:
                print(f"⚠️ Missing keys: {missing_keys}")
            if unexpected_keys:
                print(f"⚠️ Unexpected keys: {unexpected_keys}")
            print("✅ Model loaded with strict=False")
        
        model.to(device)
        model.eval()
        model_loaded = True
        
        # Print model info if available
        if isinstance(checkpoint, dict):
            if 'epoch' in checkpoint:
                print(f"📊 Model trained for {checkpoint['epoch']} epochs")
            if 'best_acc' in checkpoint:
                print(f"📊 Best accuracy: {checkpoint['best_acc']:.4f}")
            if 'val_acc' in checkpoint:
                print(f"📊 Validation accuracy: {checkpoint['val_acc']:.4f}")
            if 'train_acc' in checkpoint:
                print(f"📊 Training accuracy: {checkpoint['train_acc']:.4f}")
        
        # Test the model
        print("🧪 Testing model with dummy input...")
        dummy_input = torch.randn(1, 3, 224, 224).to(device)
        with torch.no_grad():
            test_output = model(dummy_input)
            print(f"✅ Model test successful. Output shape: {test_output.shape}")
            if test_output.shape[1] != 2:
                print(f"❌ ERROR: Model outputs {test_output.shape[1]} classes, expected 2")
                return False
        
        print("✅ Model loaded and validated successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        print(f"❌ Traceback: {traceback.format_exc()}")
        
        # Fallback to pretrained model
        try:
            print("🔄 Using pretrained model as fallback...")
            model = ResNet50Model(num_classes=2, pretrained=True, dropout=0.5)
            model.to(device)
            model.eval()
            model_loaded = True
            model_type = 'resnet50_pretrained'
            print("⚠️ WARNING: Using untrained pretrained model!")
            return True
        except Exception as fallback_error:
            print(f"❌ Fallback also failed: {fallback_error}")
            model_loaded = False
            return False

# Load the model on startup
print("🚀 Initializing model...")
load_model()

# Image preprocessing - match training preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def save_uploaded_file(file):
    """Save uploaded file to disk and return file info"""
    try:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        unique_id = str(uuid.uuid4())[:8]
        filename = f"{timestamp}_{unique_id}_{file.filename}"
        
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        print(f"✅ File saved to: {filepath}")
        
        return {
            'filename': filename,
            'filepath': filepath,
            'original_name': file.filename,
            'size': os.path.getsize(filepath),
            'upload_time': datetime.now().isoformat()
        }
    except Exception as e:
        print(f"❌ Error saving file: {e}")
        return None

def generate_professional_report(prediction_data, file_info):
    """Generate professional medical report"""
    timestamp = datetime.now()
    report_id = f"PD-{timestamp.strftime('%Y%m%d')}-{str(uuid.uuid4())[:8].upper()}"
    
    if prediction_data['prediction'] == 'PNEUMONIA':
        severity = "Abnormal - Requires Immediate Medical Attention"
        urgency = "HIGH PRIORITY"
        color_class = "critical"
    else:
        severity = "Normal - No Abnormalities Detected"
        urgency = "ROUTINE"
        color_class = "normal"
    
    report_data = {
        'report_id': report_id,
        'patient_info': {
            'report_date': timestamp.strftime("%d/%m/%Y"),
            'report_time': timestamp.strftime("%I:%M %p"),
            'study_type': "Chest X-Ray AI Analysis",
            'modality': "Digital Radiography"
        },
        'technical_info': {
            'file_name': file_info['original_name'],
            'file_size': f"{file_info['size'] / 1024:.1f} KB" if file_info else "Unknown",
            'processing_time': f"{prediction_data.get('processing_time', 0)} seconds",
            'ai_model': f"{model_type.upper()} Deep Learning Model",
            'confidence': f"{prediction_data['confidence'] * 100:.1f}%",
            'model_status': 'Trained Model' if 'pretrained' not in model_type else 'Pretrained Model (Untrained)'
        },
        'findings': {
            'primary_finding': prediction_data['prediction'],
            'confidence_level': prediction_data['confidence'],
            'severity': severity,
            'urgency': urgency,
            'color_class': color_class
        },
        'recommendations': prediction_data.get('recommendations', []),
        'disclaimer': """This AI-assisted analysis is for screening purposes only and should not replace professional medical evaluation. 
                        The system has been trained on chest X-ray datasets but may not account for all medical conditions. 
                        Always consult qualified radiologists and healthcare professionals for final diagnosis and treatment decisions."""
    }
    
    # Save report
    report_filename = f"report_{report_id}.json"
    report_path = os.path.join(app.config['REPORTS_FOLDER'], report_filename)
    
    try:
        with open(report_path, 'w') as f:
            json.dump(report_data, f, indent=2, default=str)
        print(f"✅ Report saved to: {report_path}")
    except Exception as e:
        print(f"❌ Error saving report: {e}")
    
    return report_data

# Flask Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analysis')
def analysis():
    return render_template('analysis.html')

@app.route('/symptoms')
def symptoms():
    return render_template('symptoms.html')

@app.route('/precautions')
def precautions():
    return render_template('precautions.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/doctors')
def doctors():
    return render_template('doctors.html')

@app.route('/results')
def results():
    return render_template('results.html', analysis_history=analysis_history)

@app.route('/predict', methods=['POST'])
def predict():
    """Enhanced prediction endpoint"""
    global model, model_loaded, analysis_history
    
    if not model_loaded or model is None:
        print("❌ Model not loaded, attempting to reload...")
        if not load_model():
            return jsonify({
                'error': 'Model not available. Please check server logs.',
                'timestamp': datetime.now().isoformat()
            }), 500
    
    start_time = datetime.now()
    
    try:
        print("📤 Received prediction request")
        
        # Validate request
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Validate file type
        if not file.content_type.startswith('image/'):
            return jsonify({'error': 'Invalid file type. Please upload an image file.'}), 400
        
        # Save and process file
        file_info = save_uploaded_file(file)
        if not file_info:
            return jsonify({'error': 'Failed to save uploaded file'}), 500
        
        # Load and preprocess image
        try:
            with open(file_info['filepath'], 'rb') as f:
                image_bytes = f.read()
            
            image = Image.open(io.BytesIO(image_bytes))
            print(f"📊 Image info: {image.size}, {image.mode}")
            
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            input_tensor = transform(image).unsqueeze(0).to(device)
            print(f"📐 Input tensor shape: {input_tensor.shape}")
            
        except Exception as img_error:
            print(f"❌ Image processing error: {img_error}")
            return jsonify({'error': 'Invalid image file format'}), 400
        
        # Make prediction
        print("🧠 Running AI prediction...")
        with torch.no_grad():
            outputs = model(input_tensor)
            print(f"🔢 Raw outputs: {outputs}")
            
            # Validate model output
            if outputs.shape[1] == 1000:
                return jsonify({
                    'error': 'Model is outputting ImageNet classes. Model not properly loaded.',
                    'model_status': 'ImageNet pretrained model detected',
                    'timestamp': datetime.now().isoformat()
                }), 500
            elif outputs.shape[1] != 2:
                return jsonify({
                    'error': f'Model output shape mismatch. Expected 2 classes, got {outputs.shape[1]}',
                    'timestamp': datetime.now().isoformat()
                }), 500
            
            # Apply softmax to get probabilities
            probabilities = F.softmax(outputs, dim=1)
            prob_tensor = probabilities[0].detach().cpu().numpy()
            normal_prob = float(prob_tensor[0])
            pneumonia_prob = float(prob_tensor[1])
            
            print(f"🎯 Probabilities - Normal: {normal_prob:.4f}, Pneumonia: {pneumonia_prob:.4f}")
            
            # ENHANCED CONSERVATIVE PREDICTION LOGIC
            PNEUMONIA_HIGH_CONFIDENCE = 0.85
            PNEUMONIA_MEDIUM_CONFIDENCE = 0.70
            NORMAL_HIGH_CONFIDENCE = 0.80
            NORMAL_MEDIUM_CONFIDENCE = 0.60
            
            if pneumonia_prob >= PNEUMONIA_HIGH_CONFIDENCE:
                prediction = "PNEUMONIA"
                confidence_score = pneumonia_prob
                confidence_level = "HIGH"
                print(f"🔴 HIGH confidence pneumonia: {pneumonia_prob:.4f}")
                
            elif pneumonia_prob >= PNEUMONIA_MEDIUM_CONFIDENCE and pneumonia_prob > normal_prob + 0.20:
                prediction = "PNEUMONIA"
                confidence_score = pneumonia_prob
                confidence_level = "MEDIUM"
                print(f"🟡 MEDIUM confidence pneumonia: {pneumonia_prob:.4f}")
                
            elif normal_prob >= NORMAL_HIGH_CONFIDENCE:
                prediction = "NORMAL"
                confidence_score = normal_prob
                confidence_level = "HIGH"
                print(f"🟢 HIGH confidence normal: {normal_prob:.4f}")
                
            elif normal_prob >= NORMAL_MEDIUM_CONFIDENCE:
                prediction = "NORMAL"
                confidence_score = normal_prob
                confidence_level = "MEDIUM"
                print(f"🟢 MEDIUM confidence normal: {normal_prob:.4f}")
                
            else:
                # Ambiguous case - be very conservative
                if pneumonia_prob >= 0.65 and pneumonia_prob > normal_prob + 0.25:
                    prediction = "PNEUMONIA"
                    confidence_score = pneumonia_prob
                    confidence_level = "LOW"
                    print(f"🟡 LOW confidence pneumonia (ambiguous): {pneumonia_prob:.4f}")
                else:
                    prediction = "NORMAL"
                    confidence_score = max(normal_prob, pneumonia_prob)
                    confidence_level = "LOW"
                    print(f"🟢 LOW confidence normal (ambiguous): {max(normal_prob, pneumonia_prob):.4f}")
            
            print(f"🎯 FINAL: {prediction} ({confidence_score:.4f}, {confidence_level})")
        
        processing_time = (datetime.now() - start_time).total_seconds()
        
        # Generate recommendations
        recommendations = []
        if prediction == 'NORMAL':
            recommendations.extend([
                'No signs of pneumonia detected in the chest X-ray',
                'Continue regular health monitoring and preventive care',
                'Maintain good respiratory hygiene practices',
                'Consult healthcare provider for routine check-ups'
            ])
            if 'pretrained' in model_type:
                recommendations.append('⚠️ Note: This prediction is from an untrained model and may be unreliable')
        else:  # PNEUMONIA
            recommendations.extend([
                'URGENT: Potential pneumonia detected - seek immediate medical attention',
                'Consult a pulmonologist or emergency physician immediately',
                'Do not delay professional medical evaluation and treatment',
                'Follow prescribed treatment protocols if diagnosed'
            ])
            if 'pretrained' in model_type:
                recommendations.append('⚠️ Note: This prediction is from an untrained model and may be unreliable')
        
        # Construct result
        result = {
            'prediction': prediction,
            'confidence': confidence_score,
            'confidence_level': confidence_level,
            'probabilities': {
                'NORMAL': normal_prob,
                'PNEUMONIA': pneumonia_prob
            },
            'processing_time': round(processing_time, 2),
            'timestamp': datetime.now().isoformat(),
            'image_size': list(image.size),
            'model_info': f'{model_type.upper()} Model',
            'model_loaded': model_loaded,
            'model_trained': 'pretrained' not in model_type,
            'device': str(device),
            'file_info': file_info,
            'recommendations': recommendations
        }
        
        # Generate report
        report_data = generate_professional_report(result, file_info)
        result['report'] = report_data
        
        # Add to history
        analysis_entry = {
            'id': len(analysis_history) + 1,
            'timestamp': datetime.now().isoformat(),
            'filename': file_info['original_name'],
            'prediction': prediction,
            'confidence': confidence_score,
            'processing_time': processing_time,
            'report_id': report_data['report_id'],
            'model_type': model_type
        }
        analysis_history.append(analysis_entry)
        
        # Keep only last 100 analyses
        if len(analysis_history) > 100:
            analysis_history = analysis_history[-100:]
        
        print(f"✅ Prediction complete: {prediction} ({confidence_score:.3f})")
        return jsonify(result)
        
    except Exception as e:
        error_msg = f"Prediction failed: {str(e)}"
        print(f"❌ Error: {error_msg}")
        print(f"❌ Traceback: {traceback.format_exc()}")
        
        return jsonify({
            'error': error_msg,
            'error_type': type(e).__name__,
            'timestamp': datetime.now().isoformat(),
            'model_loaded': model_loaded
        }), 500

@app.route('/get_analysis_stats')
def get_analysis_stats():
    """Get analysis statistics for dashboard"""
    try:
        total_analyses = len(analysis_history)
        
        if total_analyses == 0:
            return jsonify({
                'total_analyses': 0,
                'normal_count': 0,
                'pneumonia_count': 0,
                'avg_confidence': 0,
                'recent_analyses': []
            })
        
        normal_count = sum(1 for a in analysis_history if a['prediction'] == 'NORMAL')
        pneumonia_count = sum(1 for a in analysis_history if a['prediction'] == 'PNEUMONIA')
        avg_confidence = sum(a['confidence'] for a in analysis_history) / total_analyses
        
        recent_analyses = analysis_history[-10:]
        
        return jsonify({
            'total_analyses': total_analyses,
            'normal_count': normal_count,
            'pneumonia_count': pneumonia_count,
            'avg_confidence': round(avg_confidence, 3),
            'recent_analyses': recent_analyses
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health_check():
    """Enhanced health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model_loaded,
        'model_type': model_type,
        'model_path': model_path,
        'model_trained': 'pretrained' not in (model_type or ''),
        'device': str(device),
        'total_analyses': len(analysis_history),
        'timestamp': datetime.now().isoformat()
    })

@app.route('/reload_model', methods=['POST'])
def reload_model():
    """Reload model endpoint"""
    print("🔄 Manual model reload requested")
    
    if load_model():
        return jsonify({
            'status': 'success',
            'message': 'Model reloaded successfully',
            'model_loaded': model_loaded,
            'model_type': model_type,
            'model_path': model_path,
            'timestamp': datetime.now().isoformat()
        })
    else:
        return jsonify({
            'status': 'error',
            'message': 'Failed to reload model',
            'model_loaded': model_loaded,
            'timestamp': datetime.now().isoformat()
        }), 500

@app.route('/download_report/<report_id>')
def download_report(report_id):
    """Download report"""
    try:
        report_filename = f"report_{report_id}.json"
        return send_from_directory(app.config['REPORTS_FOLDER'], report_filename, as_attachment=True)
    except Exception as e:
        return jsonify({'error': f'Report not found: {str(e)}'}), 404

if __name__ == '__main__':
    print(f"🚀 Starting PneumoDetect AI System...")
    print(f"🖥️ Device: {device}")
    print(f"📁 Models directory: {models_dir}")
    print(f"🤖 Model loaded: {model_loaded}")
    print(f"🎯 Model type: {model_type}")
    print(f"📂 Model path: {model_path}")
    print(f"⚠️ Model trained: {'Yes' if model_loaded and 'pretrained' not in (model_type or '') else 'No - Using pretrained'}")
    print(f"🌐 Server: http://localhost:5000")
    print(f"🔍 Health check: http://localhost:5000/health")
    
    app.run(host='0.0.0.0', port=5000, debug=True)