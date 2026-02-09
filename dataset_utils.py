"""
Dataset utilities for Nemotron Parse fine-tuning.

This module provides helpers to create custom training datasets
in the format expected by Nemotron Parse.

Usage:
    from dataset_utils import DatasetBuilder, json2token

    # Create dataset from local images and annotations
    builder = DatasetBuilder(prompt="Extract all text and structure.")
    builder.add_sample("image.png", {"title": "Hello", "body": "World"})
    dataset = builder.build()
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from PIL import Image


# =============================================================================
# Token Format Utilities
# =============================================================================

def json2token(obj: Any, sort_json_key: bool = True) -> str:
    """Convert a JSON-like object to Nemotron Parse token format.
    
    Nemotron Parse uses a special token format for structured output:
    - Dicts become: <s_key>value</s_key>
    - Lists become: item1<sep/>item2<sep/>item3
    - Primitives become: str(value)
    
    Args:
        obj: Dict, list, or primitive value
        sort_json_key: Sort dict keys for deterministic output
    
    Returns:
        String in Nemotron Parse token format
    
    Examples:
        >>> json2token({"name": "John", "age": 30})
        '<s_name>John</s_name><s_age>30</s_age>'
        
        >>> json2token({"items": ["a", "b", "c"]})
        '<s_items>a<sep/>b<sep/>c</s_items>'
        
        >>> json2token({"header": {"title": "Doc", "date": "2024"}})
        '<s_header><s_title>Doc</s_title><s_date>2024</s_date></s_header>'
    """
    if isinstance(obj, dict):
        if len(obj) == 1 and "text_sequence" in obj:
            return obj["text_sequence"]
        out = ""
        keys = sorted(obj.keys(), reverse=True) if sort_json_key else obj.keys()
        for k in keys:
            out += f"<s_{k}>" + json2token(obj[k], sort_json_key) + f"</s_{k}>"
        return out
    if isinstance(obj, list):
        return "<sep/>".join(json2token(i, sort_json_key) for i in obj)
    return str(obj)


def token2json(token_str: str) -> Dict[str, Any]:
    """Convert Nemotron Parse token format back to JSON (basic parser).
    
    Note: This is a simple parser for validation. For production use,
    consider the official Nemotron Parse postprocessing utilities.
    
    Args:
        token_str: String in Nemotron Parse token format
    
    Returns:
        Parsed dictionary
    """
    import re
    
    result = {}
    # Find all top-level tags
    pattern = r'<s_([^>]+)>(.*?)</s_\1>'
    
    for match in re.finditer(pattern, token_str, re.DOTALL):
        key = match.group(1)
        value = match.group(2)
        
        # Check if value contains nested tags
        if '<s_' in value:
            result[key] = token2json(value)
        elif '<sep/>' in value:
            result[key] = value.split('<sep/>')
        else:
            result[key] = value
    
    return result


# =============================================================================
# Dataset Builder
# =============================================================================

class DatasetBuilder:
    """Builder for creating Nemotron Parse training datasets.
    
    Example:
        builder = DatasetBuilder(prompt="Extract invoice details.")
        
        # Add samples one by one
        builder.add_sample(
            image="invoices/001.png",
            target={"vendor": "ACME Corp", "total": "$500.00"}
        )
        
        # Or load from a directory
        builder.load_from_directory(
            image_dir="images/",
            annotations_file="annotations.json"
        )
        
        # Build the dataset
        dataset = builder.build()
        
        # Save for later use
        builder.save("my_dataset.json")
    """
    
    def __init__(self, prompt: str = "Extract document information."):
        """Initialize the dataset builder.
        
        Args:
            prompt: The instruction prompt for the model
        """
        self.prompt = prompt
        self.samples: List[Dict] = []
    
    def add_sample(
        self,
        image: Union[str, Path, Image.Image],
        target: Union[str, Dict, List],
        prompt: Optional[str] = None
    ) -> "DatasetBuilder":
        """Add a single training sample.
        
        Args:
            image: Path to image file or PIL Image object
            target: Expected output (dict/list will be converted to token format)
            prompt: Optional override for the default prompt
        
        Returns:
            self (for chaining)
        """
        # Load image if path provided
        if isinstance(image, (str, Path)):
            image_path = Path(image)
            if not image_path.exists():
                raise FileNotFoundError(f"Image not found: {image_path}")
            img = Image.open(image_path).convert("RGB")
        else:
            img = image
        
        # Convert target to token format if needed
        if isinstance(target, (dict, list)):
            target_str = json2token(target)
        else:
            target_str = str(target)
        
        sample = {
            "conversation": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img},
                        {"type": "text", "text": prompt or self.prompt},
                    ]
                },
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": target_str}]
                },
            ],
        }
        
        self.samples.append(sample)
        return self
    
    def add_samples_from_list(
        self,
        samples: List[Dict[str, Any]]
    ) -> "DatasetBuilder":
        """Add multiple samples from a list of dicts.
        
        Args:
            samples: List of dicts with 'image' and 'target' keys
                     Optional 'prompt' key for per-sample prompts
        
        Returns:
            self (for chaining)
        """
        for s in samples:
            self.add_sample(
                image=s["image"],
                target=s["target"],
                prompt=s.get("prompt")
            )
        return self
    
    def load_from_directory(
        self,
        image_dir: Union[str, Path],
        annotations_file: Union[str, Path],
        image_key: str = "image",
        target_key: str = "target"
    ) -> "DatasetBuilder":
        """Load samples from a directory of images and JSON annotations.
        
        Expected annotations.json format:
        [
            {"image": "001.png", "target": {"field1": "value1", ...}},
            {"image": "002.png", "target": {"field1": "value2", ...}},
            ...
        ]
        
        Args:
            image_dir: Directory containing images
            annotations_file: Path to JSON file with annotations
            image_key: Key for image filename in annotations
            target_key: Key for target data in annotations
        
        Returns:
            self (for chaining)
        """
        image_dir = Path(image_dir)
        
        with open(annotations_file, "r") as f:
            annotations = json.load(f)
        
        for ann in annotations:
            image_path = image_dir / ann[image_key]
            self.add_sample(
                image=image_path,
                target=ann[target_key],
                prompt=ann.get("prompt")
            )
        
        return self
    
    def build(self) -> List[Dict]:
        """Build and return the dataset.
        
        Returns:
            List of conversation dicts ready for training
        """
        if not self.samples:
            raise ValueError("No samples added. Use add_sample() first.")
        return self.samples
    
    def save(self, path: Union[str, Path], save_images: bool = True) -> None:
        """Save dataset to disk for later use.
        
        Args:
            path: Output path (JSON file)
            save_images: If True, save images to a subdirectory
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        if save_images:
            image_dir = path.parent / f"{path.stem}_images"
            image_dir.mkdir(exist_ok=True)
        
        serializable = []
        for i, sample in enumerate(self.samples):
            conv = sample["conversation"]
            user_content = conv[0]["content"]
            
            # Handle image
            for item in user_content:
                if item["type"] == "image":
                    if save_images:
                        img_path = image_dir / f"{i:05d}.png"
                        item["image"].save(img_path)
                        item["image"] = str(img_path)
                    else:
                        item["image"] = f"<PIL.Image #{i}>"
            
            serializable.append(sample)
        
        with open(path, "w") as f:
            json.dump(serializable, f, indent=2, default=str)
        
        print(f"Saved {len(serializable)} samples to {path}")
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __repr__(self) -> str:
        return f"DatasetBuilder(samples={len(self.samples)}, prompt='{self.prompt[:50]}...')"


# =============================================================================
# Dataset Loader for Training
# =============================================================================

def make_custom_dataset(
    annotations_file: str,
    image_dir: str,
    prompt: str = "Extract document information.",
    split: str = "train",
    train_ratio: float = 0.9,
    **kwargs
) -> List[Dict]:
    """Load a custom dataset for Nemotron Parse training.
    
    This function is designed to be used directly in the YAML config:
    
        dataset:
          _target_: "/workspace/nemotron-parse/dataset_utils.py:make_custom_dataset"
          annotations_file: /data/annotations.json
          image_dir: /data/images
          prompt: "Extract invoice fields."
          split: train
    
    Expected annotations.json format:
    [
        {"image": "001.png", "target": {"field1": "value1", ...}},
        {"image": "002.png", "target": {"field1": "value2", ...}},
        ...
    ]
    
    Args:
        annotations_file: Path to JSON annotations file
        image_dir: Directory containing images
        prompt: Instruction prompt for the model
        split: 'train' or 'test' (will split based on train_ratio)
        train_ratio: Ratio of data to use for training (default 0.9)
        **kwargs: Additional arguments (ignored)
    
    Returns:
        List of conversation dicts for training
    """
    builder = DatasetBuilder(prompt=prompt)
    builder.load_from_directory(
        image_dir=image_dir,
        annotations_file=annotations_file
    )
    
    samples = builder.build()
    
    # Split into train/test
    split_idx = int(len(samples) * train_ratio)
    
    if split == "train":
        return samples[:split_idx]
    else:
        return samples[split_idx:]


# =============================================================================
# Example Usage & Validation
# =============================================================================

def validate_sample(sample: Dict) -> bool:
    """Validate a sample has the correct format.
    
    Args:
        sample: A conversation dict
    
    Returns:
        True if valid, raises ValueError otherwise
    """
    if "conversation" not in sample:
        raise ValueError("Sample missing 'conversation' key")
    
    conv = sample["conversation"]
    if len(conv) < 2:
        raise ValueError("Conversation must have at least 2 turns (user + assistant)")
    
    # Check user turn
    user_turn = conv[0]
    if user_turn.get("role") != "user":
        raise ValueError("First turn must be 'user'")
    
    content = user_turn.get("content", [])
    has_image = any(c.get("type") == "image" for c in content)
    has_text = any(c.get("type") == "text" for c in content)
    
    if not has_image:
        raise ValueError("User turn must contain an image")
    if not has_text:
        raise ValueError("User turn must contain a text prompt")
    
    # Check assistant turn
    assistant_turn = conv[1]
    if assistant_turn.get("role") != "assistant":
        raise ValueError("Second turn must be 'assistant'")
    
    return True


def print_sample_format():
    """Print the expected sample format for reference."""
    example = {
        "conversation": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": "<PIL.Image or path>"},
                    {"type": "text", "text": "Your instruction prompt here"},
                ]
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "<s_field1>value1</s_field1><s_field2>value2</s_field2>"}
                ]
            },
        ],
    }
    
    print("=" * 60)
    print("NEMOTRON PARSE TRAINING SAMPLE FORMAT")
    print("=" * 60)
    print(json.dumps(example, indent=2, default=str))
    print()
    print("Token Format Examples:")
    print("-" * 40)
    print(f"Dict:   {json2token({'name': 'John', 'age': 30})}")
    print(f"List:   {json2token({'items': ['a', 'b', 'c']})}")
    print(f"Nested: {json2token({'header': {'title': 'Doc'}})}")
    print("=" * 60)


if __name__ == "__main__":
    print_sample_format()
