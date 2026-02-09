#!/usr/bin/env python3
"""
Nemotron Parse v1.1 Inference Script
=====================================

Run inside the NeMo Automodel container:
    docker compose run inference --image_path /data/document.png

Or with run_docker.sh:
    ./run_docker.sh --inference --image_path /data/document.png
"""

import argparse
import json
import os
from pathlib import Path
from datetime import datetime

import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor


TASK_PROMPTS = {
    "markdown": "<<</s>><<s>><<output_markdown>>",
    "bbox": "<<</s>><<s>><<predict_bbox>><<output_markdown>>",
    "full": "<<</s>><<s>><<predict_bbox>><<predict_classes>><<output_markdown>>",
}


def load_model(model_path: str = "nvidia/NVIDIA-Nemotron-Parse-v1.1"):
    """Load Nemotron Parse model and processor."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"Loading model: {model_path}")
    model = AutoModel.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    ).to(device).eval()
    
    try:
        processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    except Exception:
        processor = AutoProcessor.from_pretrained(
            "nvidia/NVIDIA-Nemotron-Parse-v1.1",
            trust_remote_code=True
        )
    
    print(f"Model loaded on {device}")
    return model, processor, device


def process_image(image_path: str, model, processor, device, task: str = "full"):
    """Process a single image."""
    image = Image.open(image_path).convert('RGB')
    prompt = TASK_PROMPTS.get(task, task)
    
    inputs = processor(images=[image], text=prompt, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items() if v is not None}
    
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=2048, use_cache=False)
    
    result = processor.batch_decode(outputs, skip_special_tokens=True)[0]
    if prompt in result:
        result = result.replace(prompt, "").strip()
    
    return result


def main():
    parser = argparse.ArgumentParser(description="Nemotron Parse Inference")
    parser.add_argument("--model_path", default="nvidia/NVIDIA-Nemotron-Parse-v1.1")
    parser.add_argument("--image_path", required=True, help="Path to image")
    parser.add_argument("--task", default="full", choices=["markdown", "bbox", "full"])
    parser.add_argument("--output", help="Output JSON file")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.image_path):
        print(f"Error: Image not found: {args.image_path}")
        return
    
    model, processor, device = load_model(args.model_path)
    result = process_image(args.image_path, model, processor, device, args.task)
    
    print("\n" + "=" * 60)
    print("OUTPUT:")
    print("=" * 60)
    print(result)
    print("=" * 60)
    
    if args.output:
        with open(args.output, 'w') as f:
            json.dump({
                "image": args.image_path,
                "output": result,
                "timestamp": datetime.now().isoformat()
            }, f, indent=2)
        print(f"\nSaved to: {args.output}")


if __name__ == "__main__":
    main()
