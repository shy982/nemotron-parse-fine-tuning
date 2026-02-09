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
│   ├── nemotron_parse_v1_1_funsd.yaml    # FUNSD config (small, quick test)
│   └── nemotron_parse_v1_1_cord_v2.yaml  # CORD-v2 config (larger dataset)
├── funsd_dataset.py        # Custom FUNSD dataset loader
├── docker-compose.yml      # Docker services
├── run_docker.sh           # CLI runner
└── inference.py            # Inference script
```

## Configurations

| Config | Dataset | Samples | Steps | Learning Rate | Use Case |
|--------|---------|---------|-------|---------------|----------|
| `nemotron_parse_v1_1_funsd.yaml` | FUNSD (forms) | 149 | 200 | 2e-5 | Quick testing |
| `nemotron_parse_v1_1_cord_v2.yaml` | CORD-v2 (receipts) | ~800 | 1000 | 1e-5 | Production |

## Commands

```bash
# Training
docker compose up train-funsd          # FUNSD single GPU
docker compose up train-funsd-multigpu # FUNSD multi-GPU
docker compose up train                # CORD-v2 single GPU
docker compose up train-multigpu       # CORD-v2 multi-GPU

# Interactive shell
docker compose run shell

# Inference
docker compose run inference --image_path /data/document.png

# With config overrides
./run_docker.sh --train-funsd step_scheduler.max_steps=500
```

## Custom Dataset

Create a dataset loader following `funsd_dataset.py`:

```python
def make_my_dataset(path_or_dataset, split="train"):
    """Return list of conversation dicts."""
    return [{
        "conversation": [
            {"role": "user", "content": [
                {"type": "image", "image": pil_image},
                {"type": "text", "text": "Your prompt"}
            ]},
            {"role": "assistant", "content": [
                {"type": "text", "text": "Expected output"}
            ]}
        ]
    }]
```

Then update your config:
```yaml
dataset:
  _target_: "/workspace/nemotron-parse/my_dataset.py:make_my_dataset"
  path_or_dataset: your/dataset
  split: train
```

## Checkpoints

Saved to:
- FUNSD: `./funsd_checkpoints/`
- CORD-v2: `./vlm_checkpoints/`

## Troubleshooting

| Issue | Solution |
|-------|----------|
| NGC login fails | Verify API key at ngc.nvidia.com |
| OOM error | Reduce `local_batch_size` to 1 |
| No GPU found | Install nvidia-container-toolkit |

## Resources

- [NeMo Automodel](https://github.com/NVIDIA-NeMo/Automodel)
- [Nemotron Parse v1.1](https://huggingface.co/nvidia/NVIDIA-Nemotron-Parse-v1.1)
- [FUNSD Dataset](https://huggingface.co/datasets/nielsr/funsd)
- [CORD-v2 Dataset](https://huggingface.co/datasets/naver-clova-ix/cord-v2)
