# Nemotron Parse Fine-tuning

Fine-tune NVIDIA's [Nemotron Parse v1.1](https://huggingface.co/nvidia/NVIDIA-Nemotron-Parse-v1.1) using NeMo Automodel.

## Prerequisites

**Hardware:** NVIDIA GPU with 24GB+ VRAM (40GB+ recommended)

**Software:** Docker with [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)

**NGC API Key:**
```bash
# Get key from: https://ngc.nvidia.com/setup/api-key
export NGC_API_KEY="your_key_here"
```

## Quick Start

```bash
# FUNSD dataset (form understanding - 149 samples, quick test)
docker compose up train-funsd

# CORD-v2 dataset (receipt parsing - larger dataset)
docker compose up train
```

Or use the shell script:
```bash
./run_docker.sh --train-funsd
./run_docker.sh --train
```

## Project Structure

```
├── config/
│   ├── nemotron_parse_v1_1_funsd.yaml    # FUNSD config
│   ├── nemotron_parse_v1_1_cord_v2.yaml  # CORD-v2 config
│   └── nemotron_parse_v1_1_custom.yaml   # Custom dataset template
├── dataset_utils.py        # Dataset creation helpers
├── funsd_dataset.py        # FUNSD dataset loader
├── docker-compose.yml      # Docker services
├── run_docker.sh           # CLI runner
└── inference.py            # Inference script
```

## Configurations

| Config | Dataset | Samples | Steps | Use Case |
|--------|---------|---------|-------|----------|
| `nemotron_parse_v1_1_funsd.yaml` | FUNSD | 149 | 200 | Quick testing |
| `nemotron_parse_v1_1_cord_v2.yaml` | CORD-v2 | ~800 | 1000 | Production |
| `nemotron_parse_v1_1_custom.yaml` | Your data | - | 500 | Custom training |

## Commands

```bash
# Training
docker compose up train-funsd          # FUNSD single GPU
docker compose up train-funsd-multigpu # FUNSD multi-GPU
docker compose up train                # CORD-v2 single GPU

# Interactive shell
docker compose run shell

# Inference
docker compose run inference --image_path /data/document.png

# Custom config
./run_docker.sh --config config/nemotron_parse_v1_1_custom.yaml
```

---

## Custom Dataset Guide

### Data Format

Nemotron Parse expects data in a **conversation format**:

```python
{
    "conversation": [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": <PIL.Image>},
                {"type": "text", "text": "Your instruction prompt"}
            ]
        },
        {
            "role": "assistant", 
            "content": [
                {"type": "text", "text": "<s_field1>value1</s_field1><s_field2>value2</s_field2>"}
            ]
        }
    ]
}
```

### Token Format

Structured output uses special tokens:

| Data Type | Example Input | Token Output |
|-----------|---------------|--------------|
| Dict | `{"name": "John", "age": 30}` | `<s_name>John</s_name><s_age>30</s_age>` |
| List | `{"items": ["a", "b"]}` | `<s_items>a<sep/>b</s_items>` |
| Nested | `{"header": {"title": "Doc"}}` | `<s_header><s_title>Doc</s_title></s_header>` |

### Option 1: Use DatasetBuilder (Recommended)

```python
from dataset_utils import DatasetBuilder

# Create builder with your prompt
builder = DatasetBuilder(prompt="Extract invoice details.")

# Add samples
builder.add_sample(
    image="invoices/001.png",
    target={
        "vendor": "ACME Corp",
        "date": "2024-01-15",
        "total": "$500.00",
        "items": ["Widget A", "Widget B"]
    }
)

# Build dataset
dataset = builder.build()

# Or save for later
builder.save("my_dataset.json")
```

### Option 2: Create Annotations File

**1. Prepare your data:**
```
data/
├── images/
│   ├── doc001.png
│   ├── doc002.png
│   └── ...
└── annotations.json
```

**2. Create `annotations.json`:**
```json
[
    {
        "image": "doc001.png",
        "target": {
            "title": "Invoice #123",
            "vendor": "ACME Corp",
            "total": "$500.00"
        }
    },
    {
        "image": "doc002.png",
        "target": {
            "title": "Invoice #124",
            "vendor": "XYZ Inc",
            "total": "$750.00"
        }
    }
]
```

**3. Update config:**

Edit `config/nemotron_parse_v1_1_custom.yaml`:
```yaml
dataset:
  _target_: "/workspace/nemotron-parse/dataset_utils.py:make_custom_dataset"
  annotations_file: /data/annotations.json
  image_dir: /data/images
  prompt: "Extract invoice details."
  split: train
```

**4. Run training:**
```bash
# Mount your data directory
docker run --gpus all -v ./data:/data -v .:/workspace/nemotron-parse ...

# Or add to docker-compose.yml volumes:
#   - ./data:/data
```

### Option 3: Custom Dataset Loader

Create your own loader in `my_dataset.py`:

```python
from PIL import Image
from dataset_utils import json2token

def make_my_dataset(data_path, split="train", **kwargs):
    """Custom dataset loader."""
    samples = []
    
    # Load your data however you need
    for item in your_data:
        # Convert your annotations to token format
        target = json2token({
            "field1": item["annotation"]["field1"],
            "field2": item["annotation"]["field2"],
        })
        
        samples.append({
            "conversation": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": Image.open(item["image_path"])},
                        {"type": "text", "text": "Extract document fields."},
                    ]
                },
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": target}]
                },
            ],
        })
    
    return samples
```

Then reference in your config:
```yaml
dataset:
  _target_: "/workspace/nemotron-parse/my_dataset.py:make_my_dataset"
  data_path: /data/my_dataset
  split: train
```

### Validate Your Dataset

```python
from dataset_utils import validate_sample, print_sample_format

# See expected format
print_sample_format()

# Validate a sample
validate_sample(my_sample)  # Raises ValueError if invalid
```

---

## Checkpoints

Saved to:
- FUNSD: `./funsd_checkpoints/`
- CORD-v2: `./vlm_checkpoints/`
- Custom: `./custom_checkpoints/`

## Troubleshooting

| Issue | Solution |
|-------|----------|
| NGC login fails | Verify API key at ngc.nvidia.com |
| OOM error | Reduce `local_batch_size` to 1 |
| No GPU found | Install nvidia-container-toolkit |
| "No samples" error | Check annotations.json path and format |

## Resources

- [NeMo Automodel](https://github.com/NVIDIA-NeMo/Automodel)
- [Nemotron Parse v1.1](https://huggingface.co/nvidia/NVIDIA-Nemotron-Parse-v1.1)
- [FUNSD Dataset](https://huggingface.co/datasets/nielsr/funsd)
- [CORD-v2 Dataset](https://huggingface.co/datasets/naver-clova-ix/cord-v2)
