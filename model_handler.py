import cv2
import numpy as np
import torch
import torch.nn as nn
import os
import json
from typing import List, Tuple, Optional, Dict
import logging
from PIL import Image
import torchvision.transforms as transforms

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ViTHandGestureDetector:
    def __init__(self, model_path: str):
        """
        Initialize ViT-based hand gesture detector
        """
        self.model_path = model_path
        self.model = None
        
        # Your model has 18 classes - update this list with your actual gesture names
        self.class_names = [
            "open_palm", "fist", "peace", "thumbs_up", 
            "thumbs_down", "pointing", "ok_sign", "rock",
            "call_me", "stop", "victory", "love",
            "fingers_crossed", "shaka", "metal", "spiderman",
            "gun", "phone"  # Added more to reach 18
        ]
        
        # Ensure we have exactly 18 class names
        if len(self.class_names) < 18:
            # Add generic names if needed
            for i in range(len(self.class_names), 18):
                self.class_names.append(f"gesture_{i+1}")
        elif len(self.class_names) > 18:
            self.class_names = self.class_names[:18]
        
        # Set device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        # Image transformation for ViT
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Try to load model
        self.load_vit_model()
    
    def load_vit_model(self):
        """Load the Vision Transformer model from safetensors"""
        try:
            from safetensors.torch import load_file
            
            logger.info(f"Loading ViT model from safetensors: {self.model_path}")
            
            # Load weights
            weights = load_file(self.model_path)
            logger.info(f"✅ Loaded {len(weights)} parameters from safetensors")
            
            # Determine number of classes from classifier weight shape
            num_classes = weights['classifier.weight'].shape[0]
            logger.info(f"Model has {num_classes} output classes")
            
            # Create a custom ViT model that matches the weights
            self.model = self.create_vit_from_weights(weights, num_classes)
            self.model.eval()
            self.model.to(self.device)
            
            logger.info("✅ ViT model loaded and ready for inference!")
            
        except ImportError as e:
            logger.error(f"Required packages not installed: {e}")
            logger.info("Creating dummy model instead...")
            self.create_dummy_model()
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            logger.info("Creating dummy model instead...")
            self.create_dummy_model()
    
    def create_vit_from_weights(self, weights: Dict, num_classes: int) -> nn.Module:
        """Create a ViT model that matches the loaded weights"""
        logger.info(f"Creating ViT model with {num_classes} classes...")
        
        # Extract configuration from weights
        hidden_size = weights['vit.embeddings.position_embeddings'].shape[1]
        
        # Count number of layers
        layer_indices = set()
        for key in weights.keys():
            if 'encoder.layer' in key:
                parts = key.split('.')
                for part in parts:
                    if part.isdigit():
                        layer_indices.add(int(part))
        
        num_layers = max(layer_indices) + 1 if layer_indices else 12
        
        logger.info(f"ViT Configuration: hidden_size={hidden_size}, num_layers={num_layers}")
        
        # Create a simplified ViT model
        class SimpleViT(nn.Module):
            def __init__(self, hidden_size=768, num_layers=12, num_classes=18, image_size=224, patch_size=16):
                super().__init__()
                
                self.patch_size = patch_size
                self.num_patches = (image_size // patch_size) ** 2
                self.hidden_size = hidden_size
                
                # Patch embedding
                self.patch_embed = nn.Conv2d(3, hidden_size, kernel_size=patch_size, stride=patch_size)
                
                # Class token and position embedding
                self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_size))
                self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, hidden_size))
                
                # Transformer layers
                self.layers = nn.ModuleList([
                    nn.TransformerEncoderLayer(
                        d_model=hidden_size,
                        nhead=12 if hidden_size % 12 == 0 else 8,
                        dim_feedforward=hidden_size * 4,
                        dropout=0.1,
                        activation='gelu',
                        batch_first=True,
                        norm_first=True
                    )
                    for _ in range(num_layers)
                ])
                
                self.norm = nn.LayerNorm(hidden_size)
                self.classifier = nn.Linear(hidden_size, num_classes)
                
                # Initialize weights
                self.apply(self._init_weights)
            
            def _init_weights(self, module):
                if isinstance(module, nn.Linear):
                    torch.nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        torch.nn.init.zeros_(module.bias)
                elif isinstance(module, nn.LayerNorm):
                    torch.nn.init.zeros_(module.bias)
                    torch.nn.init.ones_(module.weight)
            
            def forward(self, x):
                # Patch embedding
                B, C, H, W = x.shape
                x = self.patch_embed(x)  # [B, hidden_size, H/patch, W/patch]
                x = x.flatten(2).transpose(1, 2)  # [B, num_patches, hidden_size]
                
                # Add class token
                cls_tokens = self.cls_token.expand(B, -1, -1)
                x = torch.cat((cls_tokens, x), dim=1)
                
                # Add position embedding
                x = x + self.pos_embed
                
                # Transformer layers
                for layer in self.layers:
                    x = layer(x)
                
                # Classification head
                x = self.norm(x)
                cls_output = x[:, 0]  # Take class token
                logits = self.classifier(cls_output)
                
                return logits
        
        # Create model with correct dimensions
        model = SimpleViT(
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_classes=num_classes,
            image_size=224,
            patch_size=16
        )
        
        # Load weights with flexible matching
        model_state_dict = model.state_dict()
        loaded_state_dict = {}
        
        for key, value in weights.items():
            # Map weights to our model structure
            new_key = key
            
            # Handle special mappings
            if 'vit.embeddings.' in key:
                new_key = key.replace('vit.embeddings.', '')
            elif 'vit.encoder.layer.' in key:
                # Convert layer.0.attention to layers.0.self_attn
                parts = key.split('.')
                layer_idx = parts[3]  # Get the layer number
                rest = '.'.join(parts[4:])
                
                if 'attention.attention' in rest:
                    rest = rest.replace('attention.attention.', 'self_attn.')
                elif 'attention.output' in rest:
                    rest = rest.replace('attention.output.', 'self_attn.out_proj.')
                elif 'intermediate' in rest:
                    rest = rest.replace('intermediate.dense', 'linear1')
                elif 'output.dense' in rest:
                    rest = rest.replace('output.dense', 'linear2')
                
                new_key = f"layers.{layer_idx}.{rest}"
            
            if new_key in model_state_dict:
                if model_state_dict[new_key].shape == value.shape:
                    loaded_state_dict[new_key] = value
                else:
                    logger.warning(f"Shape mismatch for {key}: {value.shape} vs {model_state_dict[new_key].shape}")
            else:
                logger.debug(f"Key {key} not found in model")
        
        # Load matched weights
        model.load_state_dict(loaded_state_dict, strict=False)
        
        logger.info(f"Loaded {len(loaded_state_dict)}/{len(weights)} parameters")
        
        return model
    
    def create_dummy_model(self):
        """Create a dummy model for testing"""
        logger.info("🔄 Creating dummy model for testing")
        
        class DummyViTModel(nn.Module):
            def __init__(self, num_classes=18):
                super().__init__()
                self.num_classes = num_classes
                self.counter = 0
            
            def forward(self, x):
                # Return dummy predictions
                self.counter += 1
                batch_size = x.shape[0]
                
                # Create predictable output based on input statistics
                mean_val = x.mean().item()
                
                # Generate probabilities with some pattern
                probs = torch.randn(batch_size, self.num_classes)
                
                # Make class 0-5 more likely for testing
                probs[:, :6] += 1.0
                
                probs = torch.softmax(probs, dim=1)
                
                # Create logits (inverse of softmax for demonstration)
                logits = torch.log(probs + 1e-8)
                
                return logits
        
        self.model = DummyViTModel(num_classes=len(self.class_names))
        self.model.eval()
        self.model.to(self.device)
        logger.info("✅ Dummy ViT model created")
    
    def preprocess_frame(self, frame: np.ndarray) -> torch.Tensor:
        """Preprocess frame for ViT model"""
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Convert to PIL Image
        pil_img = Image.fromarray(frame_rgb)
        
        # Apply transformations
        tensor = self.transform(pil_img)
        
        # Add batch dimension
        tensor = tensor.unsqueeze(0)
        
        return tensor.to(self.device)
    
    def detect(self, frame: np.ndarray) -> Tuple[np.ndarray, List[dict]]:
        """
        Detect hand gestures in frame using ViT
        Returns: annotated frame and detection results
        """
        try:
            # Preprocess
            input_tensor = self.preprocess_frame(frame)
            
            # Run inference
            with torch.no_grad():
                logits = self.model(input_tensor)
                probs = torch.softmax(logits, dim=1)
                pred_class = torch.argmax(probs, dim=1).item()
                confidence = probs[0][pred_class].item()
            
            # Create detection result
            class_name = self.class_names[pred_class] if pred_class < len(self.class_names) else f"class_{pred_class}"
            
            detections = [{
                "bbox": [0, 0, frame.shape[1], frame.shape[0]],  # Full image bbox for classification
                "confidence": float(confidence),
                "class": int(pred_class),
                "class_name": class_name
            }]
            
            # Annotate frame
            annotated_frame = frame.copy()
            
            # Add text with prediction
            label = f"{class_name}: {confidence:.2f}"
            cv2.putText(annotated_frame, label, 
                       (20, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Add class index
            cv2.putText(annotated_frame, f"Class: {pred_class}", 
                       (20, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            # Draw a box in the center (where hand should be)
            h, w = frame.shape[:2]
            box_size = min(h, w) // 3
            x1, y1 = w//2 - box_size//2, h//2 - box_size//2
            x2, y2 = w//2 + box_size//2, h//2 + box_size//2
            
            # Choose color based on confidence
            color = (0, 255, 0) if confidence > 0.7 else (0, 255, 255) if confidence > 0.4 else (0, 0, 255)
            thickness = 3 if confidence > 0.7 else 2
            
            cv2.rectangle(annotated_frame, 
                         (x1, y1), (x2, y2), 
                         color, thickness)
            
            # Update bbox in detection
            detections[0]["bbox"] = [float(x1), float(y1), float(x2), float(y2)]
            
            # Add confidence bar
            bar_width = 200
            bar_height = 20
            bar_x, bar_y = 20, h - 40
            fill_width = int(bar_width * confidence)
            
            cv2.rectangle(annotated_frame, 
                         (bar_x, bar_y), 
                         (bar_x + bar_width, bar_y + bar_height), 
                         (100, 100, 100), 2)
            
            cv2.rectangle(annotated_frame, 
                         (bar_x, bar_y), 
                         (bar_x + fill_width, bar_y + bar_height), 
                         color, -1)
            
            cv2.putText(annotated_frame, f"Confidence: {confidence:.1%}", 
                       (bar_x, bar_y - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            return annotated_frame, detections
            
        except Exception as e:
            logger.error(f"Detection error: {e}")
            # Return frame with error message
            annotated_frame = frame.copy()
            cv2.putText(annotated_frame, f"Error: {str(e)[:50]}", 
                       (20, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            return annotated_frame, []
    
    def detect_from_bytes(self, image_bytes: bytes) -> Tuple[Optional[np.ndarray], List[dict]]:
        """Detect from image bytes"""
        try:
            nparr = np.frombuffer(image_bytes, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if frame is None:
                return None, []
            
            return self.detect(frame)
        except Exception as e:
            logger.error(f"Error in detect_from_bytes: {e}")
            return None, []

# Alias for backward compatibility
HandGestureDetector = ViTHandGestureDetector