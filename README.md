# Nemotron Parse v1.1 Fine-tuning with NeMo Automodel

A complete, beginner-friendly guide to fine-tuning NVIDIA's Nemotron Parse v1.1 Vision Language Model (VLM) for document understanding tasks.

## 📋 Table of Contents

1. [Overview](#overview)
2. [Prerequisites](#prerequisites)
3. [Environment Setup](#environment-setup)
4. [Quick Start](#quick-start)
5. [Understanding Nemotron Parse](#understanding-nemotron-parse)
6. [Dataset Preparation](#dataset-preparation)
7. [Configuration Guide](#configuration-guide)
8. [Fine-tuning Process](#fine-tuning-process)
9. [Inference](#inference)
10. [Troubleshooting](#troubleshooting)
11. [Advanced Topics](#advanced-topics)

---

## Overview

**Nemotron Parse v1.1** is a Vision Language Model (VLM) developed by NVIDIA for document understanding. It can:

- Extract text from document images (PDFs, scanned documents, screenshots)
- Detect and classify document elements (titles, sections, tables, captions, etc.)
- Output structured markdown with spatial grounding (bounding boxes)
- Follow reading order for natural document flow

This repository provides everything you need to fine-tune Nemotron Parse on your custom document dataset.

### What's Included

```
nemotron-parse-fine-tuning/
├── README.md                          # This guide
├── requirements.txt                   # Python dependencies
├── create_toy_dataset.py              # Script to generate test dataset
├── data_loader.py                     # PyTorch Dataset and DataLoader
├── finetune.py                        # Main fine-tuning script
├── inference.py                       # Inference and evaluation script
└── config/
    └── nemotron_parse_finetune.yaml   # Training configuration
```

---

## Prerequisites

### Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| **GPU VRAM** | 24 GB (LoRA) | 48+ GB (full fine-tuning) |
| **RAM** | 32 GB | 64+ GB |
| **Storage** | 50 GB | 100+ GB |
| **GPU** | NVIDIA A10, RTX 3090 | A100, H100, RTX 4090 |

### Software Requirements

- **Operating System**: Linux (Ubuntu 20.04+), macOS, or Windows (with WSL2)
- **Python**: 3.9, 3.10, or 3.11
- **CUDA**: 11.8 or 12.x
- **cuDNN**: 8.6+

---

## Environment Setup

### Step 1: Create a Virtual Environment

```bash
# Navigate to the project directory
cd nemotron-parse-fine-tuning

# Create a virtual environment
python -m venv venv

# Activate the virtual environment
# On Linux/macOS:
source venv/bin/activate

# On Windows:
.\venv\Scripts\activate
```

### Step 2: Install PyTorch with CUDA Support

**For CUDA 11.8:**
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

**For CUDA 12.1:**
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Verify Installation

```bash
# Verify CUDA is available
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "import torch; print(f'CUDA version: {torch.version.cuda}')"
python -c "import torch; print(f'GPU: {torch.cuda.get_device_name(0)}')"
```

**Expected output:**
```
CUDA available: True
CUDA version: 11.8
GPU: NVIDIA A100-SXM4-80GB
```

### Step 5: Authenticate with HuggingFace (Optional but Recommended)

Some models may require authentication:

```bash
pip install huggingface-hub
huggingface-cli login
# Enter your HuggingFace token when prompted
```

---

## Quick Start

Follow these steps to run a complete fine-tuning experiment:

### 1. Generate the Toy Dataset

```bash
python create_toy_dataset.py
```

This creates a synthetic dataset in `toy_dataset/` with:
- 20 training images with document-like content
- 5 validation images
- JSONL annotation files

### 2. Run Fine-tuning

```bash
python finetune.py --config config/nemotron_parse_finetune.yaml
```

This will:
- Download the Nemotron Parse model from HuggingFace
- Apply LoRA (Parameter-Efficient Fine-Tuning)
- Train for 3 epochs
- Save checkpoints to `./output/nemotron_parse_finetuned/`

### 3. Test the Fine-tuned Model

```bash
# Test on a single image
python inference.py \
    --model_path ./output/nemotron_parse_finetuned/final \
    --image_path toy_dataset/images/val/doc_020.png

# Interactive demo mode
python inference.py \
    --model_path ./output/nemotron_parse_finetuned/final \
    --interactive
```

---

## Understanding Nemotron Parse

### Model Architecture

Nemotron Parse v1.1 is based on a Vision-Language architecture:

```
Input Image → Vision Encoder → Cross-Attention → Language Model → Output Text
                                    ↑
                              Task Prompt
```

### Task Prompts

The model uses special tokens to control output format:

| Prompt | Description | Output |
|--------|-------------|--------|
| `<<output_markdown>>` | Basic text extraction | Markdown text |
| `<<predict_bbox>><<output_markdown>>` | With bounding boxes | Text + coordinates |
| `<<predict_bbox>><<predict_classes>><<output_markdown>>` | Full extraction | Text + boxes + classes |

### Semantic Classes

The model recognizes these document elements:

- `title` - Main document title
- `section_header` - Section headings
- `text_block` - Paragraphs and body text
- `table` - Tables and structured data
- `figure` - Images and diagrams
- `caption` - Figure/table captions
- `list` - Bulleted/numbered lists
- `footer` - Page footers
- `header` - Page headers
- `footnote` - Footnotes

---

## Dataset Preparation

### Dataset Format

Your dataset should be in JSONL format (one JSON object per line):

**train.jsonl:**
```json
{"image": "images/doc_001.png", "task_prompt": "<<</s>><<s>><<predict_bbox>><<predict_classes>><<output_markdown>>", "expected_output": "# Title\n\nParagraph text here..."}
{"image": "images/doc_002.png", "task_prompt": "<<</s>><<s>><<predict_bbox>><<predict_classes>><<output_markdown>>", "expected_output": "# Another Title\n\n## Section\n\nMore content..."}
```

### Directory Structure

```
your_dataset/
├── images/
│   ├── train/
│   │   ├── doc_001.png
│   │   ├── doc_002.png
│   │   └── ...
│   └── val/
│       ├── doc_101.png
│       └── ...
├── train.jsonl
└── val.jsonl
```

### Annotation Schema

Each annotation should include:

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `image` | string | Yes | Path to image file |
| `task_prompt` | string | Yes | Task control prompt |
| `expected_output` | string | Yes | Target markdown output |
| `bboxes` | array | No | List of bounding boxes `[[x1,y1,x2,y2], ...]` |
| `classes` | array | No | List of semantic classes |
| `annotations` | array | No | Detailed element annotations |

### Example: Creating Your Own Dataset

```python
import json
from PIL import Image

# Your annotation for one document
annotation = {
    "image": "images/train/invoice_001.png",
    "task_prompt": "<<</s>><<s>><<predict_bbox>><<predict_classes>><<output_markdown>>",
    "expected_output": """# Invoice #12345

**Date:** 2024-01-15
**Due:** 2024-02-15

| Item | Quantity | Price |
|------|----------|-------|
| Widget A | 5 | $50.00 |
| Widget B | 3 | $75.00 |

**Total: $325.00**
""",
    "bboxes": [
        [50, 20, 300, 60],   # Invoice number
        [50, 70, 250, 100],  # Date
        [50, 150, 400, 300], # Table
        [50, 320, 200, 350], # Total
    ],
    "classes": ["title", "text_block", "table", "text_block"]
}

# Save to JSONL
with open("train.jsonl", "a") as f:
    f.write(json.dumps(annotation) + "\n")
```

### Data Quality Tips

1. **Image Quality**: Use high-resolution images (at least 800x1000 pixels)
2. **Consistent Formatting**: Keep markdown output format consistent across samples
3. **Balanced Classes**: Include examples of all document element types
4. **Diverse Documents**: Include various document styles and layouts
5. **Accurate Bounding Boxes**: Ensure coordinates match actual element positions

---

## Configuration Guide

The configuration file (`config/nemotron_parse_finetune.yaml`) controls all training parameters.

### Key Sections

#### Model Configuration

```yaml
model:
  pretrained_model_name_or_path: "nvidia/NVIDIA-Nemotron-Parse-v1.1"
  trust_remote_code: true          # Required for Nemotron Parse
  torch_dtype: "bfloat16"          # Use bfloat16 for stability
  gradient_checkpointing: true     # Enable to reduce VRAM usage
```

#### Training Parameters

```yaml
training:
  batch_size: 2                    # Reduce if OOM errors
  learning_rate: 1.0e-5            # Conservative for fine-tuning
  weight_decay: 0.01               # Regularization
  warmup_steps: 100                # LR warmup
  max_grad_norm: 1.0               # Gradient clipping
```

#### PEFT (LoRA) Configuration

```yaml
peft:
  enabled: true                    # Enable LoRA
  r: 16                            # LoRA rank (higher = more capacity)
  lora_alpha: 32                   # Scaling factor
  lora_dropout: 0.05               # Dropout for regularization
  target_modules:                  # Layers to adapt
    - "q_proj"
    - "k_proj"
    - "v_proj"
    - "o_proj"
```

#### Memory vs Quality Tradeoffs

| Setting | Low Memory | Balanced | High Quality |
|---------|------------|----------|--------------|
| batch_size | 1 | 2 | 4 |
| peft.r | 8 | 16 | 32 |
| gradient_checkpointing | true | true | false |
| accumulate_grad_batches | 4 | 2 | 1 |
| torch_dtype | float16 | bfloat16 | bfloat16 |

---

## Fine-tuning Process

### Standard Training

```bash
python finetune.py --config config/nemotron_parse_finetune.yaml
```

### Monitor Training

The script displays real-time progress:

```
======================================================================
  Nemotron Parse v1.1 Fine-tuning
======================================================================

📁 Loading configuration from: config/nemotron_parse_finetune.yaml
   ✓ Random seed: 42
✓ Using GPU: NVIDIA A100-SXM4-80GB
  VRAM: 80.0 GB

📥 Loading model from: nvidia/NVIDIA-Nemotron-Parse-v1.1
   This may take a few minutes on first run...
   ✓ Gradient checkpointing enabled
   ✓ Model loaded successfully
   ✓ Model parameters: 8,030,109,696

🔧 Configuring PEFT (LoRA)...
   ✓ LoRA rank: 16
   ✓ LoRA alpha: 32
   ✓ Trainable parameters: 16,777,216 (0.21%)
   ✓ Total parameters: 8,046,886,912

📊 Loading datasets...
Loaded 20 samples from toy_dataset/train.jsonl
Loaded 5 samples from toy_dataset/val.jsonl
   ✓ Training samples: 20
   ✓ Validation samples: 5
   ✓ Batch size: 2

📌 Epoch 1/3
Epoch 1: 100%|████████████| 10/10 [02:15<00:00, loss=2.3456, lr=9.5e-06]
   📈 Training loss: 2.3456
   📉 Validation loss: 2.1234
   💾 Checkpoint saved to: ./output/nemotron_parse_finetuned/checkpoint-epoch-1
   🏆 New best model! (val_loss: 2.1234)
```

### Resume from Checkpoint

Edit the config file:

```yaml
checkpointing:
  resume_from_checkpoint: "./output/nemotron_parse_finetuned/checkpoint-epoch-2"
```

Then run:
```bash
python finetune.py --config config/nemotron_parse_finetune.yaml
```

---

## Inference

### Basic Usage

```bash
# Using the original model
python inference.py --image_path document.jpg

# Using your fine-tuned model
python inference.py \
    --model_path ./output/nemotron_parse_finetuned/final \
    --image_path document.jpg
```

### Batch Processing

```bash
python inference.py \
    --model_path ./output/nemotron_parse_finetuned/final \
    --image_dir ./my_documents \
    --output_dir ./results
```

### Interactive Mode

```bash
python inference.py --interactive
```

### Task Prompts

```bash
# Simple markdown extraction
python inference.py --image_path doc.jpg --task markdown

# With bounding boxes
python inference.py --image_path doc.jpg --task bbox

# Full extraction (boxes + classes)
python inference.py --image_path doc.jpg --task full
```

### Python API

```python
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor, GenerationConfig

# Load model
model_path = "./output/nemotron_parse_finetuned/final"
device = "cuda"

model = AutoModel.from_pretrained(
    model_path,
    trust_remote_code=True,
    torch_dtype=torch.bfloat16
).to(device).eval()

processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
gen_config = GenerationConfig.from_pretrained(model_path, trust_remote_code=True)

# Process image
image = Image.open("document.jpg").convert('RGB')
task_prompt = "<<</s>><<s>><<predict_bbox>><<predict_classes>><<output_markdown>>"

inputs = processor(images=[image], text=task_prompt, return_tensors="pt").to(device)

with torch.no_grad():
    outputs = model.generate(**inputs, generation_config=gen_config)

result = processor.batch_decode(outputs, skip_special_tokens=True)[0]
print(result)
```

---

## Troubleshooting

### Common Issues

#### 1. CUDA Out of Memory (OOM)

**Symptoms:**
```
torch.cuda.OutOfMemoryError: CUDA out of memory
```

**Solutions:**
1. Reduce batch size:
   ```yaml
   training:
     batch_size: 1
   ```

2. Enable gradient accumulation:
   ```yaml
   trainer:
     accumulate_grad_batches: 4
   ```

3. Enable gradient checkpointing:
   ```yaml
   model:
     gradient_checkpointing: true
   ```

4. Use lower LoRA rank:
   ```yaml
   peft:
     r: 8  # Instead of 16
   ```

5. Use float16 instead of bfloat16:
   ```yaml
   model:
     torch_dtype: "float16"
   ```

#### 2. Model Not Converging

**Symptoms:**
- Loss doesn't decrease
- Output quality doesn't improve

**Solutions:**
1. Lower learning rate:
   ```yaml
   training:
     learning_rate: 5.0e-6  # Instead of 1.0e-5
   ```

2. Increase warmup steps:
   ```yaml
   training:
     warmup_steps: 200  # Instead of 100
   ```

3. Train for more epochs:
   ```yaml
   trainer:
     max_epochs: 10  # Instead of 3
   ```

4. Check dataset quality and format

#### 3. Import Errors

**Symptoms:**
```
ModuleNotFoundError: No module named 'peft'
```

**Solutions:**
```bash
pip install -r requirements.txt
# Or install specific package
pip install peft
```

#### 4. trust_remote_code Warning

**Symptoms:**
```
Warning: trust_remote_code=True is required
```

**Solution:** This is expected for Nemotron Parse. Always use:
```python
model = AutoModel.from_pretrained(
    model_path,
    trust_remote_code=True,  # Required!
    ...
)
```

#### 5. Slow Training

**Solutions:**
1. Use multiple data loading workers:
   ```yaml
   data:
     num_workers: 8
     pin_memory: true
   ```

2. Enable TensorFloat32 (on Ampere+ GPUs):
   ```python
   torch.backends.cuda.matmul.allow_tf32 = True
   torch.backends.cudnn.allow_tf32 = True
   ```

---

## Advanced Topics

### Multi-GPU Training

Edit the config:
```yaml
trainer:
  devices: 4        # Number of GPUs
  strategy: "ddp"   # Distributed Data Parallel
```

Run with:
```bash
torchrun --nproc_per_node=4 finetune.py --config config/nemotron_parse_finetune.yaml
```

### Full Fine-tuning (No LoRA)

Disable PEFT in config:
```yaml
peft:
  enabled: false
```

**Note:** Requires 48+ GB VRAM

### Custom LoRA Targets

For maximum adaptation, target all linear layers:
```yaml
peft:
  target_modules:
    - "q_proj"
    - "k_proj"
    - "v_proj"
    - "o_proj"
    - "gate_proj"
    - "up_proj"
    - "down_proj"
    - "lm_head"  # Optional: include output layer
```

### Mixed Precision Training

```yaml
trainer:
  precision: "bf16"  # Options: "32", "16", "bf16"
```

### Weights & Biases Integration

1. Install wandb:
   ```bash
   pip install wandb
   wandb login
   ```

2. Enable in config:
   ```yaml
   logging:
     wandb:
       enabled: true
       project: "nemotron-parse-finetune"
       entity: "your-username"
   ```

### Exporting for Production

After fine-tuning, merge LoRA weights for faster inference:

```python
from peft import PeftModel
from transformers import AutoModel

# Load base model
base_model = AutoModel.from_pretrained(
    "nvidia/NVIDIA-Nemotron-Parse-v1.1",
    trust_remote_code=True
)

# Load and merge LoRA
model = PeftModel.from_pretrained(base_model, "./output/nemotron_parse_finetuned/final")
merged_model = model.merge_and_unload()

# Save merged model
merged_model.save_pretrained("./production_model")
```

---

## References

- [Nemotron Parse v1.1 on HuggingFace](https://huggingface.co/nvidia/NVIDIA-Nemotron-Parse-v1.1)
- [NeMo Automodel GitHub](https://github.com/NVIDIA-NeMo/Automodel)
- [NeMo Automodel Fine-tuning Guide](https://docs.nvidia.com/nemo/automodel/latest/guides/llm/finetune.html)
- [PEFT Documentation](https://huggingface.co/docs/peft)

---

## License

This project is provided for educational purposes. The Nemotron Parse model is subject to NVIDIA's licensing terms.

---

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.
