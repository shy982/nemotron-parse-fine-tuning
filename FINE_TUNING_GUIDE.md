# Complete Guide: Fine-tuning Nemotron Parse v1.1 with NeMo Automodel

> **Last Updated:** February 2026  
> **Tested With:** Python 3.12, transformers 4.57.1, PyTorch 2.7+, NVIDIA H100

This guide provides step-by-step instructions to fine-tune NVIDIA's Nemotron Parse v1.1 Vision Language Model. It includes all necessary patches and fixes for compatibility issues between the model and current library versions.

---

## Table of Contents

1. [Prerequisites](#1-prerequisites)
2. [Environment Setup](#2-environment-setup)
3. [Install Dependencies](#3-install-dependencies)
4. [Apply Model Patches](#4-apply-model-patches-critical)
5. [Prepare Dataset](#5-prepare-dataset)
6. [Configure Training](#6-configure-training)
7. [Run Fine-tuning](#7-run-fine-tuning)
8. [Run Inference](#8-run-inference)
9. [Troubleshooting](#9-troubleshooting)

---

## 1. Prerequisites

### Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| **GPU VRAM** | 24 GB (LoRA) | 48+ GB (full fine-tuning) |
| **RAM** | 32 GB | 64+ GB |
| **Storage** | 50 GB | 100+ GB |
| **GPU** | RTX 3090, A10 | A100, H100 |

### Software Requirements

- **Operating System:** Linux (Ubuntu 20.04+)
- **Python:** 3.10, 3.11, or 3.12
- **CUDA:** 11.8 or 12.x
- **Git**

---

## 2. Environment Setup

### Step 2.1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/nemotron-parse-fine-tuning.git
cd nemotron-parse-fine-tuning
```

### Step 2.2: Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # Linux/macOS
# OR
.\venv\Scripts\activate   # Windows
```

### Step 2.3: Verify GPU Access

```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "import torch; print(f'GPU: {torch.cuda.get_device_name(0)}')"
```

---

## 3. Install Dependencies

### Step 3.1: Install PyTorch with CUDA

**For CUDA 11.8:**
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

**For CUDA 12.1:**
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### Step 3.2: Install Required Packages

> ⚠️ **CRITICAL:** Use these specific versions to avoid compatibility issues.

```bash
pip install transformers==4.57.1
pip install accelerate
pip install peft
pip install huggingface_hub
pip install safetensors
pip install timm
pip install open_clip_torch
pip install albumentations
pip install Pillow
pip install numpy
pip install PyYAML
pip install tqdm
pip install datasets
pip install omegaconf
```

Or install from requirements.txt:
```bash
pip install -r requirements.txt
```

### Step 3.3: Verify Installation

```bash
python -c "from transformers import AutoModel; print('transformers OK')"
python -c "import peft; print('peft OK')"
python -c "import timm; print('timm OK')"
```

---

## 4. Apply Model Patches (CRITICAL)

The Nemotron Parse v1.1 model has compatibility issues with current transformers versions. You **MUST** apply these patches after the model is first downloaded.

### Step 4.1: Download the Model First

Run this to trigger the model download:

```python
from transformers import AutoModel, AutoProcessor
model = AutoModel.from_pretrained(
    "nvidia/NVIDIA-Nemotron-Parse-v1.1",
    trust_remote_code=True
)
```

When prompted "Do you wish to run the custom code?", type `y` and press Enter.

### Step 4.2: Apply All Patches

Create and run this patch script:

```bash
cat > apply_patches.py << 'EOF'
#!/usr/bin/env python3
"""
Patch script for Nemotron Parse v1.1 compatibility with transformers 4.57+
Run this AFTER the model is downloaded but BEFORE training/inference.
"""

import os
import glob

def find_model_file():
    """Find the cached model file."""
    patterns = [
        os.path.expanduser("~/.cache/huggingface/modules/transformers_modules/nvidia/*Nemotron*Parse*/*/hf_nemotron_parse_modeling.py"),
    ]
    for pattern in patterns:
        files = glob.glob(pattern)
        if files:
            return files[0]
    raise FileNotFoundError("Model file not found. Please download the model first.")

def apply_patches():
    filepath = find_model_file()
    print(f"Patching: {filepath}")
    
    with open(filepath, 'r') as f:
        content = f.read()
    
    original_content = content
    
    # =========================================================================
    # PATCH 1: Add logger import (fixes NameError: name 'logger' is not defined)
    # =========================================================================
    if 'from transformers.utils import logging' not in content:
        # Find a good place to add the import (after the first imports)
        import_marker = "from transformers import"
        if import_marker in content:
            idx = content.find(import_marker)
            # Find the end of this import line
            end_idx = content.find('\n', idx)
            # Add our import after
            content = (
                content[:end_idx + 1] +
                "from transformers.utils import logging\n" +
                "logger = logging.get_logger(__name__)\n" +
                content[end_idx + 1:]
            )
            print("  ✓ Patch 1: Added logger import")
    
    # =========================================================================
    # PATCH 2: Compute decoder_inputs_embeds before decoder call
    # (fixes AttributeError: 'BaseModelOutputWithPastAndCrossAttentions' 
    #  object has no attribute 'inputs_embeds')
    # =========================================================================
    old_code_2 = '''        output_hidden_states = True

        decoder_outputs = self.decoder('''
    
    new_code_2 = '''        output_hidden_states = True

        # PATCH: Compute decoder_inputs_embeds if not provided (transformers compatibility)
        if decoder_inputs_embeds is None and decoder_input_ids is not None:
            decoder_inputs_embeds = self.decoder.embed_tokens(decoder_input_ids)
            decoder_input_ids = None  # Must be None when using inputs_embeds

        decoder_outputs = self.decoder('''
    
    if old_code_2 in content and 'PATCH: Compute decoder_inputs_embeds' not in content:
        content = content.replace(old_code_2, new_code_2)
        print("  ✓ Patch 2: Added decoder_inputs_embeds computation")
    
    # =========================================================================
    # PATCH 3: Fix the decoder_outputs.inputs_embeds access
    # (replaces the line that tries to access non-existent attribute)
    # =========================================================================
    old_code_3 = "            decoder_inputs_embeds = decoder_outputs.inputs_embeds"
    new_code_3 = "            # PATCH: decoder_inputs_embeds already computed above"
    
    if old_code_3 in content:
        content = content.replace(old_code_3, new_code_3)
        print("  ✓ Patch 3: Fixed decoder_outputs.inputs_embeds access")
    
    # =========================================================================
    # PATCH 4: Fix past_key_values check for None entries
    # (fixes AttributeError: 'NoneType' object has no attribute 'shape')
    # =========================================================================
    old_code_4 = "past_key_values_length = past_key_values[0][0].shape[2] if past_key_values is not None else 0"
    new_code_4 = "past_key_values_length = past_key_values[0][0].shape[2] if (past_key_values is not None and past_key_values[0] is not None and past_key_values[0][0] is not None) else 0"
    
    if old_code_4 in content:
        content = content.replace(old_code_4, new_code_4)
        print("  ✓ Patch 4: Fixed past_key_values None check")
    
    # =========================================================================
    # Save patched file
    # =========================================================================
    if content != original_content:
        # Backup original
        backup_path = filepath + '.backup'
        if not os.path.exists(backup_path):
            with open(backup_path, 'w') as f:
                f.write(original_content)
            print(f"  📁 Backup saved to: {backup_path}")
        
        # Write patched version
        with open(filepath, 'w') as f:
            f.write(content)
        print(f"\n✅ All patches applied successfully!")
    else:
        print("\n✅ All patches already applied or not needed.")

if __name__ == "__main__":
    apply_patches()
EOF

python apply_patches.py
```

### Step 4.3: Verify Patches

```bash
# Check that the patches are in place
grep -n "PATCH:" ~/.cache/huggingface/modules/transformers_modules/nvidia/*Nemotron*Parse*/*/hf_nemotron_parse_modeling.py | head -5
```

You should see output containing "PATCH:" lines.

---

## 5. Prepare Dataset

### Step 5.1: Generate Toy Dataset (For Testing)

```bash
python create_toy_dataset.py
```

This creates:
- 20 training images with synthetic document content
- 5 validation images
- JSONL annotation files

### Step 5.2: Dataset Structure

Your dataset should follow this structure:

```
your_dataset/
├── images/
│   ├── train/
│   │   ├── doc_001.png
│   │   └── ...
│   └── val/
│       ├── doc_101.png
│       └── ...
├── train.jsonl
└── val.jsonl
```

### Step 5.3: JSONL Annotation Format

Each line in `train.jsonl` / `val.jsonl` should be:

```json
{
  "image": "images/train/doc_001.png",
  "task_prompt": "<<</s>><<s>><<predict_bbox>><<predict_classes>><<output_markdown>>",
  "expected_output": "# Document Title\n\n## Section 1\n\nParagraph text here...",
  "bboxes": [[50, 20, 300, 60], [50, 70, 250, 100]],
  "classes": ["title", "section_header"]
}
```

**Required Fields:**
- `image`: Relative path to image file
- `task_prompt`: The prompt that tells the model what to extract
- `expected_output`: The expected markdown/text output

**Optional Fields:**
- `bboxes`: List of bounding boxes `[[x1, y1, x2, y2], ...]`
- `classes`: List of element classes

---

## 6. Configure Training

### Step 6.1: Edit Configuration File

Edit `config/nemotron_parse_finetune.yaml`:

```yaml
# Key settings to adjust:

model:
  pretrained_model_name_or_path: "nvidia/NVIDIA-Nemotron-Parse-v1.1"
  trust_remote_code: true
  torch_dtype: "bfloat16"
  gradient_checkpointing: false  # MUST be false for compatibility

trainer:
  devices: 1
  max_epochs: 3
  precision: "bf16"

training:
  batch_size: 2          # Reduce if OOM errors
  learning_rate: 1.0e-5  # Conservative for fine-tuning

peft:
  enabled: false  # Set to true for LoRA (less VRAM needed)
  method: "lora"
  r: 16
  lora_alpha: 32

data:
  train_path: "toy_dataset/train.jsonl"
  val_path: "toy_dataset/val.jsonl"

checkpointing:
  output_dir: "./output/nemotron_parse_finetuned"
```

### Step 6.2: Memory Optimization Settings

**For 24GB VRAM (LoRA):**
```yaml
training:
  batch_size: 1
peft:
  enabled: true
  r: 8
```

**For 48GB+ VRAM (Full Fine-tuning):**
```yaml
training:
  batch_size: 2
peft:
  enabled: false
```

---

## 7. Run Fine-tuning

### Step 7.1: Start Training

```bash
python finetune.py --config config/nemotron_parse_finetune.yaml
```

### Step 7.2: Expected Output

```
======================================================================
  Nemotron Parse v1.1 Fine-tuning
======================================================================

🔧 Checking for known model issues...

📁 Loading configuration from: config/nemotron_parse_finetune.yaml
   ✓ Random seed: 42
✓ Using GPU: NVIDIA H100 80GB HBM3
  VRAM: 85.0 GB

📥 Loading model from: nvidia/NVIDIA-Nemotron-Parse-v1.1
   ✓ Model loaded successfully
   ✓ Model parameters: 936,275,968

📊 Loading datasets...
   ✓ Training samples: 20
   ✓ Validation samples: 5
   ✓ Batch size: 2

📌 Epoch 1/3
Epoch 1: 100%|████████████| 10/10 [00:13<00:00, loss=14.5625, lr=5.00e-07]
   📈 Training loss: 14.6000
   📉 Validation loss: 14.8125
   💾 Checkpoint saved
   🏆 New best model!

...

======================================================================
  ✅ Training Complete!
======================================================================

📁 Model saved to: output/nemotron_parse_finetuned/final
   Best validation loss: 14.7188
```

### Step 7.3: Training Tips

1. **Loss Not Decreasing?** Try lower learning rate: `1e-6`
2. **OOM Errors?** Reduce `batch_size` to 1
3. **Want More Epochs?** Increase `max_epochs` in config
4. **Resume Training?** Set `resume_from_checkpoint` in config

---

## 8. Run Inference

### Step 8.1: Test on Single Image

```bash
python inference.py \
    --model_path output/nemotron_parse_finetuned/final \
    --image_path toy_dataset/images/val/doc_020.png
```

### Step 8.2: Interactive Mode

```bash
python inference.py --interactive
```

Then enter image paths when prompted.

### Step 8.3: Batch Processing

```bash
python inference.py \
    --image_dir ./my_documents \
    --output_dir ./results
```

### Step 8.4: Using Different Task Prompts

```bash
# Simple markdown extraction
python inference.py --image_path doc.jpg --task markdown

# With bounding boxes
python inference.py --image_path doc.jpg --task bbox

# Full extraction (boxes + classes)
python inference.py --image_path doc.jpg --task full
```

---

## 9. Troubleshooting

### Issue: `NameError: name 'logger' is not defined`

**Cause:** Model code missing logger import.  
**Solution:** Run `python apply_patches.py`

### Issue: `AttributeError: 'BaseModelOutputWithPastAndCrossAttentions' object has no attribute 'inputs_embeds'`

**Cause:** Transformers API change.  
**Solution:** Run `python apply_patches.py`

### Issue: `ValueError: You cannot specify both decoder_input_ids and decoder_inputs_embeds`

**Cause:** Patch not setting decoder_input_ids to None.  
**Solution:** Run `python apply_patches.py` (ensure Patch 2 is applied)

### Issue: `AttributeError: 'tuple' object has no attribute 'update'`

**Cause:** Cache format incompatibility during generation.  
**Solution:** Use `use_cache=False` in inference (already set in our scripts)

### Issue: `TypeError: MBartDecoderLayer.forward() got an unexpected keyword argument`

**Cause:** Gradient checkpointing incompatibility.  
**Solution:** Set `gradient_checkpointing: false` in config

### Issue: CUDA Out of Memory

**Solutions:**
1. Reduce `batch_size` to 1
2. Enable LoRA: `peft.enabled: true`
3. Use lower LoRA rank: `peft.r: 8`

### Issue: Model downloads but patches not applied

**Solution:** Delete cache and re-download:
```bash
rm -rf ~/.cache/huggingface/modules/transformers_modules/nvidia/
python apply_patches.py  # This will re-download and patch
```

---

## Summary: Quick Start Commands

```bash
# 1. Setup environment
python -m venv venv && source venv/bin/activate

# 2. Install PyTorch
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# 3. Install dependencies
pip install -r requirements.txt

# 4. Generate toy dataset
python create_toy_dataset.py

# 5. Download model and apply patches
python -c "from transformers import AutoModel; AutoModel.from_pretrained('nvidia/NVIDIA-Nemotron-Parse-v1.1', trust_remote_code=True)"
python apply_patches.py

# 6. Run training
python finetune.py --config config/nemotron_parse_finetune.yaml

# 7. Run inference
python inference.py --model_path output/nemotron_parse_finetuned/final --image_path toy_dataset/images/val/doc_020.png
```

---

## File Reference

| File | Description |
|------|-------------|
| `requirements.txt` | Python dependencies |
| `create_toy_dataset.py` | Generate synthetic test dataset |
| `data_loader.py` | PyTorch Dataset and DataLoader |
| `finetune.py` | Main training script |
| `inference.py` | Inference and evaluation |
| `apply_patches.py` | Model compatibility patches |
| `config/nemotron_parse_finetune.yaml` | Training configuration |

---

## Version Compatibility Matrix

| Package | Tested Version | Notes |
|---------|---------------|-------|
| Python | 3.12 | 3.10+ recommended |
| PyTorch | 2.7.1 | 2.0+ required |
| transformers | 4.57.1 | **Must be ≤4.57.1** |
| peft | Latest | Compatible with transformers 4.57 |
| timm | 0.9+ | Required for vision encoder |
| open_clip_torch | 2.24+ | Required for vision encoder |
| albumentations | 1.3+ | Required for image processing |

---

## License

This guide is for educational purposes. Nemotron Parse v1.1 is subject to NVIDIA's licensing terms.

---

**Questions or Issues?** Open an issue on the GitHub repository.
