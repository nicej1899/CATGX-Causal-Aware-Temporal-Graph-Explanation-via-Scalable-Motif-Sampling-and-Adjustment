"""
Test script to diagnose import issues
"""

import sys
import os

# Get paths
current_dir = os.path.dirname(os.path.abspath(__file__))
catgx_root = os.path.dirname(current_dir)
cody_root = os.path.dirname(catgx_root)

print(f"Current dir: {current_dir}")
print(f"CATGX root: {catgx_root}")
print(f"CoDy root: {cody_root}")

# Add to path
sys.path.insert(0, cody_root)
sys.path.insert(0, catgx_root)

print("\nTesting imports...")

# Test CoDy imports
try:
    from cody.implementations.tgn import TGNWrapper
    print("✓ CoDy TGNWrapper imported successfully")
except ImportError as e:
    print(f"✗ Failed to import TGNWrapper: {e}")

try:
    import cody.data
    print(f"✓ cody.data module found")
    print(f"  Available: {dir(cody.data)}")
except ImportError as e:
    print(f"✗ Failed to import cody.data: {e}")

# Test CATGX imports
try:
    from explainer.catgx_full import CATGX
    print("✓ CATGX imported successfully")
except ImportError as e:
    print(f"✗ Failed to import CATGX: {e}")

try:
    from explainer.motifs import MOTIF_LIBRARY
    print(f"✓ MOTIF_LIBRARY imported successfully")
    print(f"  Motifs: {[m.name for m in MOTIF_LIBRARY]}")
except ImportError as e:
    print(f"✗ Failed to import MOTIF_LIBRARY: {e}")

# Check data files
data_path = os.path.join(cody_root, 'resources', 'datasets', 'processed', 'ucim')
print(f"\nChecking data path: {data_path}")
if os.path.exists(data_path):
    print("✓ Data directory exists")
    files = os.listdir(data_path)
    print(f"  Files: {files}")
else:
    print("✗ Data directory not found")

# Check model
model_path = os.path.join(cody_root, 'resources', 'models', 'ucim', 'TGN-ucim.pth')
print(f"\nChecking model: {model_path}")
if os.path.exists(model_path):
    print("✓ Model file exists")
else:
    print("✗ Model file not found")

print("\n" + "="*50)
print("Diagnostic complete!")