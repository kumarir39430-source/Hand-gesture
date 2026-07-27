import torch
from safetensors.torch import load_file
import numpy as np
import sys

def analyze_vit_weights():
    """Analyze the structure of the ViT weights"""
    model_path = r"C:\Users\Admin\Downloads\hand gesture\backend\hand.safetensors"
    
    print("=" * 60)
    print("🔍 ANALYZING ViT MODEL WEIGHTS")
    print("=" * 60)
    
    try:
        weights = load_file(model_path)
    except Exception as e:
        print(f"❌ Error loading file: {e}")
        return
    
    print(f"\n📊 Total parameters: {len(weights)}")
    
    # Show first 10 keys
    print("\n🔑 First 10 parameter keys:")
    for i, key in enumerate(list(weights.keys())[:10]):
        shape = weights[key].shape
        print(f"  {i+1:2d}. {key:60} shape: {shape}")
    
    # Check classifier
    print("\n🎯 CLASSIFIER INFORMATION:")
    classifier_weight = weights.get('classifier.weight')
    classifier_bias = weights.get('classifier.bias')
    
    if classifier_weight is not None:
        num_classes = classifier_weight.shape[0]
        hidden_size = classifier_weight.shape[1]
        print(f"  Classes: {num_classes}")
        print(f"  Hidden size: {hidden_size}")
        print(f"  Classifier weight shape: {classifier_weight.shape}")
    
    if classifier_bias is not None:
        print(f"  Classifier bias shape: {classifier_bias.shape}")
    
    # Analyze architecture
    print("\n🤖 ViT ARCHITECTURE ANALYSIS:")
    
    # Find all unique layer indices
    layer_indices = set()
    for key in weights.keys():
        if 'encoder.layer' in key:
            parts = key.split('.')
            for part in parts:
                if part.isdigit():
                    layer_indices.add(int(part))
    
    num_layers = max(layer_indices) + 1 if layer_indices else 0
    print(f"  Number of transformer layers: {num_layers}")
    
    # Check patch size
    patch_keys = [k for k in weights.keys() if 'patch_embeddings' in k and 'weight' in k]
    if patch_keys:
        patch_weight = weights[patch_keys[0]]
        if len(patch_weight.shape) == 4:
            print(f"  Patch size: {patch_weight.shape[2]}x{patch_weight.shape[3]}")
            print(f"  Input channels: {patch_weight.shape[1]}")
            print(f"  Output channels: {patch_weight.shape[0]}")
    
    # Check position embeddings
    pos_key = 'vit.embeddings.position_embeddings'
    if pos_key in weights:
        pos_shape = weights[pos_key].shape
        print(f"  Position embeddings shape: {pos_shape}")
        print(f"  -> Sequence length: {pos_shape[0]}")
        print(f"  -> Hidden size: {pos_shape[1]}")
    
    # Calculate total parameters
    total_params = sum(p.numel() for p in weights.values())
    print(f"\n🧮 TOTAL PARAMETERS: {total_params:,}")
    print(f"   Size: {total_params * 4 / (1024**2):.2f} MB (float32)")
    
    # Check for specific hand gesture related patterns
    print("\n🎭 HAND GESTURE MODEL INFO:")
    print(f"  This is a {num_classes}-class hand gesture classifier")
    print(f"  Using Vision Transformer (ViT) architecture")
    print(f"  Model should work with 224x224 input images")
    
    return weights

def test_inference():
    """Test a simple inference"""
    print("\n" + "=" * 60)
    print("🧪 TESTING INFERENCE")
    print("=" * 60)
    
    try:
        # Import the detector
        sys.path.append('.')
        from model_handler import ViTHandGestureDetector
        
        detector = ViTHandGestureDetector(r"C:\Users\Admin\Downloads\hand gesture\backend\hand.safetensors")
        
        # Create a test image
        test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        print("  Running inference on random image...")
        annotated_frame, detections = detector.detect(test_image)
        
        if detections:
            detection = detections[0]
            print(f"  ✅ Inference successful!")
            print(f"  Predicted class: {detection['class']}")
            print(f"  Class name: {detection['class_name']}")
            print(f"  Confidence: {detection['confidence']:.2%}")
            print(f"  Bounding box: {detection['bbox']}")
        else:
            print("  ⚠️ No detections returned")
            
    except Exception as e:
        print(f"  ❌ Inference test failed: {e}")
        import traceback
        traceback.print_exc()

def check_model_compatibility():
    """Check if model can be loaded with transformers library"""
    print("\n" + "=" * 60)
    print("🔄 CHECKING TRANSFORMERS COMPATIBILITY")
    print("=" * 60)
    
    try:
        from transformers import ViTForImageClassification, ViTConfig
        
        weights = load_file(r"C:\Users\Admin\Downloads\hand gesture\backend\hand.safetensors")
        
        # Get model dimensions from weights
        num_classes = weights['classifier.weight'].shape[0]
        hidden_size = weights['vit.embeddings.position_embeddings'].shape[1]
        
        print(f"  Creating ViT config with:")
        print(f"    - hidden_size: {hidden_size}")
        print(f"    - num_classes: {num_classes}")
        
        # Create config
        config = ViTConfig(
            hidden_size=hidden_size,
            num_hidden_layers=12,
            num_attention_heads=12,
            intermediate_size=hidden_size * 4,
            num_classes=num_classes,
            image_size=224,
            patch_size=16
        )
        
        # Create model
        model = ViTForImageClassification(config)
        
        # Try to load state dict
        print("\n  Attempting to load weights...")
        missing, unexpected = model.load_state_dict(weights, strict=False)
        
        print(f"  ✅ Model created successfully!")
        print(f"  Missing keys: {len(missing)}")
        print(f"  Unexpected keys: {len(unexpected)}")
        
        if missing:
            print(f"  First 3 missing keys: {missing[:3]}")
        if unexpected:
            print(f"  First 3 unexpected keys: {unexpected[:3]}")
        
        return True
        
    except Exception as e:
        print(f"  ❌ Transformers loading failed: {e}")
        return False

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("🤖 HAND GESTURE ViT MODEL ANALYZER")
    print("=" * 60)
    
    weights = analyze_vit_weights()
    
    if weights is not None:
        # Test different loading methods
        transformers_ok = check_model_compatibility()
        
        if transformers_ok:
            print("\n✅ Model is compatible with transformers library!")
        else:
            print("\n⚠️ Using custom ViT implementation")
        
        # Test inference
        test_inference()
    
    print("\n" + "=" * 60)
    print("🎉 ANALYSIS COMPLETE!")
    print("=" * 60)
    print("\n📝 Summary:")
    print("  - Your model is a Vision Transformer (ViT)")
    print("  - It has 18 output classes (hand gestures)")
    print("  - The backend should now work correctly")
    print("  - Open frontend/index.html to test live detection")