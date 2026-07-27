import os
import torch
from safetensors.torch import load_file

model_path = r"C:\Users\Admin\Downloads\hand gesture\backend\hand.safetensors"

print(f"Checking model at: {model_path}")
print(f"File exists: {os.path.exists(model_path)}")
print(f"File size: {os.path.getsize(model_path) / (1024*1024):.2f} MB")

# Try to identify the format
try:
    # Try as safetensors
    weights = load_file(model_path)
    print("✅ File is a valid safetensors file")
    print(f"Keys in safetensors: {list(weights.keys())[:10]}")
    print(f"Total keys: {len(weights.keys())}")
except:
    print("❌ Not a valid safetensors file")

try:
    # Try as PyTorch
    data = torch.load(model_path, map_location='cpu')
    print("✅ File is a valid PyTorch file")
    print(f"Type: {type(data)}")
    if isinstance(data, dict):
        print(f"Dict keys: {list(data.keys())}")
except:
    print("❌ Not a valid PyTorch file")

# Check file extension
print(f"\nFile extension: {os.path.splitext(model_path)[1]}")

# Try to read as raw file
try:
    with open(model_path, 'rb') as f:
        header = f.read(100)
    print(f"\nFirst 100 bytes (hex): {header.hex()}")
    print(f"First 100 bytes (ascii): {header[:50]}")
except Exception as e:
    print(f"Error reading file: {e}")