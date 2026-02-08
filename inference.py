#!/usr/bin/env python3
"""
Nemotron Parse v1.1 Inference Script
======================================

This script runs inference using either the original or fine-tuned
Nemotron Parse model to extract structured information from document images.

Usage:
    # Using original model
    python inference.py --image_path document.jpg
    
    # Using fine-tuned model
    python inference.py --model_path ./output/nemotron_parse_finetuned/final --image_path document.jpg
    
    # Batch inference on a directory
    python inference.py --image_dir ./documents --output_dir ./results

Task Prompts:
    - Markdown output: <<</s>><<s>><<output_markdown>>
    - With bounding boxes: <<</s>><<s>><<predict_bbox>><<output_markdown>>
    - With classes: <<</s>><<s>><<predict_bbox>><<predict_classes>><<output_markdown>>
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional, List
from datetime import datetime

import torch
from PIL import Image
from tqdm import tqdm
from transformers import (
    AutoModel,
    AutoProcessor,
    AutoTokenizer,
    GenerationConfig,
)


# Default task prompts
TASK_PROMPTS = {
    "markdown": "<<</s>><<s>><<output_markdown>>",
    "bbox": "<<</s>><<s>><<predict_bbox>><<output_markdown>>",
    "full": "<<</s>><<s>><<predict_bbox>><<predict_classes>><<output_markdown>>",
}


def load_model(
    model_path: str = "nvidia/NVIDIA-Nemotron-Parse-v1.1",
    device: Optional[str] = None,
    torch_dtype: str = "bfloat16"
):
    """
    Load the Nemotron Parse model and processors.
    
    Args:
        model_path: HuggingFace model ID or path to local model
        device: Target device (auto-detected if None)
        torch_dtype: Data type for model weights
    
    Returns:
        Tuple of (model, processor, tokenizer, device)
    """
    # Setup device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    
    print(f"🔧 Loading model from: {model_path}")
    print(f"   Device: {device}")
    
    # Determine dtype
    dtype_map = {
        'bfloat16': torch.bfloat16,
        'float16': torch.float16,
        'float32': torch.float32,
    }
    dtype = dtype_map.get(torch_dtype, torch.bfloat16)
    
    # Load model
    model = AutoModel.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=dtype,
    ).to(device).eval()
    
    # Load processor and tokenizer
    # For fine-tuned models, processor might be saved with it
    try:
        processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    except Exception:
        # Fall back to original model's processor
        processor = AutoProcessor.from_pretrained(
            "nvidia/NVIDIA-Nemotron-Parse-v1.1",
            trust_remote_code=True
        )
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained("nvidia/NVIDIA-Nemotron-Parse-v1.1")
    
    print(f"   ✓ Model loaded successfully")
    
    # Try to load generation config
    try:
        gen_config = GenerationConfig.from_pretrained(model_path, trust_remote_code=True)
    except Exception:
        gen_config = GenerationConfig.from_pretrained(
            "nvidia/NVIDIA-Nemotron-Parse-v1.1",
            trust_remote_code=True
        )
    
    return model, processor, tokenizer, gen_config, device


def process_single_image(
    image_path: str,
    model,
    processor,
    gen_config,
    device,
    task_prompt: str = "full",
    max_new_tokens: int = 2048,
    temperature: float = 0.1,
) -> dict:
    """
    Process a single image and extract document structure.
    
    Args:
        image_path: Path to the image file
        model: Loaded Nemotron Parse model
        processor: Model processor
        gen_config: Generation configuration
        device: Target device
        task_prompt: Task prompt key or custom prompt string
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature
    
    Returns:
        Dictionary with extracted information
    """
    # Load image
    image = Image.open(image_path).convert('RGB')
    
    # Get task prompt
    prompt = TASK_PROMPTS.get(task_prompt, task_prompt)
    
    # Process inputs
    inputs = processor(
        images=[image],
        text=prompt,
        return_tensors="pt"
    )
    
    # Move tensors to device, handling potential None values
    inputs_on_device = {}
    for k, v in inputs.items():
        if v is not None and hasattr(v, 'to'):
            inputs_on_device[k] = v.to(device)
        elif v is not None:
            inputs_on_device[k] = v
    
    # Update generation config - only set valid parameters
    gen_config.max_new_tokens = max_new_tokens
    # Remove temperature if it causes issues
    if hasattr(gen_config, 'temperature'):
        try:
            gen_config.temperature = temperature
        except Exception:
            pass
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs_on_device,
            max_new_tokens=max_new_tokens,
            use_cache=False,  # Disable caching to avoid compatibility issues
        )
    
    # Decode output - use tokenizer if processor.batch_decode fails
    try:
        generated_text = processor.batch_decode(outputs, skip_special_tokens=True)[0]
    except Exception:
        # Fallback to tokenizer
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("nvidia/NVIDIA-Nemotron-Parse-v1.1")
        generated_text = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]
    
    # Clean up the output (remove the prompt if echoed)
    if prompt in generated_text:
        generated_text = generated_text.replace(prompt, "").strip()
    
    return {
        "image_path": str(image_path),
        "task_prompt": prompt,
        "output": generated_text,
        "timestamp": datetime.now().isoformat(),
    }


def process_directory(
    image_dir: str,
    model,
    processor,
    gen_config,
    device,
    output_dir: Optional[str] = None,
    task_prompt: str = "full",
    max_new_tokens: int = 2048,
    temperature: float = 0.1,
) -> List[dict]:
    """
    Process all images in a directory.
    
    Args:
        image_dir: Directory containing images
        model: Loaded Nemotron Parse model
        processor: Model processor
        gen_config: Generation configuration
        device: Target device
        output_dir: Optional directory to save results
        task_prompt: Task prompt key or custom prompt
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature
    
    Returns:
        List of result dictionaries
    """
    image_dir = Path(image_dir)
    
    # Find all images
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
    image_files = [
        f for f in image_dir.iterdir()
        if f.suffix.lower() in image_extensions
    ]
    
    if not image_files:
        print(f"No images found in {image_dir}")
        return []
    
    print(f"📁 Found {len(image_files)} images in {image_dir}")
    
    # Process each image
    results = []
    for image_path in tqdm(image_files, desc="Processing images"):
        try:
            result = process_single_image(
                image_path,
                model, processor, gen_config, device,
                task_prompt, max_new_tokens, temperature
            )
            results.append(result)
            
            # Save individual result if output_dir specified
            if output_dir:
                output_path = Path(output_dir)
                output_path.mkdir(parents=True, exist_ok=True)
                
                result_file = output_path / f"{image_path.stem}.json"
                with open(result_file, 'w') as f:
                    json.dump(result, f, indent=2)
                
                # Also save markdown output
                md_file = output_path / f"{image_path.stem}.md"
                with open(md_file, 'w') as f:
                    f.write(result['output'])
        
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            results.append({
                "image_path": str(image_path),
                "error": str(e),
                "timestamp": datetime.now().isoformat(),
            })
    
    # Save combined results
    if output_dir:
        combined_file = Path(output_dir) / "all_results.json"
        with open(combined_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n📄 Results saved to: {output_dir}")
    
    return results


def interactive_demo(model, processor, gen_config, device):
    """Run an interactive demo session."""
    print("\n" + "=" * 60)
    print("  Interactive Demo Mode")
    print("=" * 60)
    print("Enter image paths to process. Type 'quit' to exit.")
    print("Available task prompts: markdown, bbox, full (default)")
    print()
    
    while True:
        image_path = input("Image path (or 'quit'): ").strip()
        
        if image_path.lower() == 'quit':
            print("Goodbye!")
            break
        
        if not os.path.exists(image_path):
            print(f"File not found: {image_path}")
            continue
        
        task = input("Task [full]: ").strip() or "full"
        
        print("\nProcessing...")
        try:
            result = process_single_image(
                image_path, model, processor, gen_config, device, task
            )
            print("\n" + "-" * 40)
            print("OUTPUT:")
            print("-" * 40)
            print(result['output'])
            print("-" * 40 + "\n")
        except Exception as e:
            print(f"Error: {e}\n")


def main():
    """Main entry point for inference script."""
    parser = argparse.ArgumentParser(
        description="Run inference with Nemotron Parse v1.1",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process a single image with the original model
  python inference.py --image_path document.jpg
  
  # Process with a fine-tuned model
  python inference.py --model_path ./output/final --image_path document.jpg
  
  # Batch process a directory
  python inference.py --image_dir ./documents --output_dir ./results
  
  # Interactive demo mode
  python inference.py --interactive
        """
    )
    
    # Model arguments
    parser.add_argument(
        "--model_path",
        type=str,
        default="nvidia/NVIDIA-Nemotron-Parse-v1.1",
        help="HuggingFace model ID or path to fine-tuned model"
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (cuda, cpu). Auto-detected if not specified"
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["bfloat16", "float16", "float32"],
        help="Model data type"
    )
    
    # Input arguments
    parser.add_argument(
        "--image_path",
        type=str,
        help="Path to a single image file"
    )
    parser.add_argument(
        "--image_dir",
        type=str,
        help="Path to directory containing images"
    )
    
    # Output arguments
    parser.add_argument(
        "--output_dir",
        type=str,
        help="Directory to save results"
    )
    parser.add_argument(
        "--output_file",
        type=str,
        help="Output file for single image result (JSON)"
    )
    
    # Generation arguments
    parser.add_argument(
        "--task",
        type=str,
        default="full",
        choices=["markdown", "bbox", "full"],
        help="Task prompt type"
    )
    parser.add_argument(
        "--custom_prompt",
        type=str,
        help="Custom task prompt (overrides --task)"
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=2048,
        help="Maximum tokens to generate"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.1,
        help="Sampling temperature"
    )
    
    # Mode arguments
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Run in interactive demo mode"
    )
    
    args = parser.parse_args()
    
    # Validate arguments
    if not args.interactive and not args.image_path and not args.image_dir:
        parser.error("Must specify --image_path, --image_dir, or --interactive")
    
    # Load model
    model, processor, tokenizer, gen_config, device = load_model(
        args.model_path, args.device, args.dtype
    )
    
    # Determine task prompt
    task_prompt = args.custom_prompt if args.custom_prompt else args.task
    
    # Run appropriate mode
    if args.interactive:
        interactive_demo(model, processor, gen_config, device)
    
    elif args.image_path:
        if not os.path.exists(args.image_path):
            print(f"Error: Image not found: {args.image_path}")
            sys.exit(1)
        
        print(f"\n📷 Processing: {args.image_path}")
        result = process_single_image(
            args.image_path, model, processor, gen_config, device,
            task_prompt, args.max_tokens, args.temperature
        )
        
        # Print output
        print("\n" + "=" * 60)
        print("  EXTRACTED OUTPUT")
        print("=" * 60)
        print(result['output'])
        print("=" * 60)
        
        # Save if output file specified
        if args.output_file:
            with open(args.output_file, 'w') as f:
                json.dump(result, f, indent=2)
            print(f"\n📄 Result saved to: {args.output_file}")
    
    elif args.image_dir:
        results = process_directory(
            args.image_dir, model, processor, gen_config, device,
            args.output_dir, task_prompt, args.max_tokens, args.temperature
        )
        
        print(f"\n✅ Processed {len(results)} images")
        
        # Print summary
        successful = sum(1 for r in results if 'error' not in r)
        print(f"   Successful: {successful}")
        print(f"   Failed: {len(results) - successful}")


if __name__ == "__main__":
    main()
