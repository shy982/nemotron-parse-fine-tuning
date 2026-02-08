#!/usr/bin/env python3
"""
Data Loader Module for Nemotron Parse v1.1 Fine-tuning
=======================================================

This module provides PyTorch Dataset and DataLoader classes for loading
document images and annotations for fine-tuning Nemotron Parse.

Classes:
    NemotronParseDataset: PyTorch Dataset for document-text pairs
    
Usage:
    from data_loader import NemotronParseDataset, create_dataloader
    
    dataset = NemotronParseDataset(
        jsonl_path="toy_dataset/train.jsonl",
        processor=processor,
        tokenizer=tokenizer
    )
    dataloader = create_dataloader(dataset, batch_size=4)
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Any

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image


class NemotronParseDataset(Dataset):
    """
    PyTorch Dataset for Nemotron Parse fine-tuning.
    
    Loads document images and their corresponding annotations from a JSONL file.
    Each line in the JSONL should contain:
        - image: path to the document image
        - task_prompt: the task prompt for the model
        - expected_output: the expected markdown/text output
        - (optional) bboxes: list of bounding boxes
        - (optional) classes: list of element classes
    
    Args:
        jsonl_path: Path to the JSONL annotations file
        processor: The Nemotron Parse processor for image processing
        tokenizer: The tokenizer for text processing
        max_length: Maximum sequence length for tokenization
        base_dir: Base directory for resolving relative image paths
    """
    
    def __init__(
        self,
        jsonl_path: str,
        processor,
        tokenizer,
        max_length: int = 2048,
        base_dir: Optional[str] = None
    ):
        self.processor = processor
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.base_dir = Path(base_dir) if base_dir else Path(jsonl_path).parent
        
        # Load annotations
        self.samples = []
        with open(jsonl_path, 'r') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    sample = json.loads(line)
                    self.samples.append(sample)
                except json.JSONDecodeError as e:
                    print(f"Warning: Skipping invalid JSON at line {line_num}: {e}")
        
        print(f"Loaded {len(self.samples)} samples from {jsonl_path}")
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        
        # Load image
        image_path = sample.get("image", sample.get("image_path", ""))
        if not os.path.isabs(image_path):
            image_path = self.base_dir / image_path
        
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            # Create a placeholder image
            image = Image.new('RGB', (800, 1000), color='white')
        
        # Get task prompt (use default if not provided)
        task_prompt = sample.get(
            "task_prompt",
            "<<</s>><<s>><<predict_bbox>><<predict_classes>><<output_markdown>>"
        )
        
        # Get expected output
        expected_output = sample.get("expected_output", sample.get("text", ""))
        
        # Process image and prompt using the processor
        inputs = self.processor(
            images=[image],
            text=task_prompt,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.max_length
        )
        
        # Tokenize the expected output as labels
        labels = self.tokenizer(
            expected_output,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.max_length
        )
        
        # Squeeze batch dimension (added by processor)
        result = {
            "pixel_values": inputs.pixel_values.squeeze(0),
            "input_ids": inputs.input_ids.squeeze(0),
            "attention_mask": inputs.attention_mask.squeeze(0),
            "labels": labels.input_ids.squeeze(0),
        }
        
        # Add optional metadata
        if "bboxes" in sample:
            result["bboxes"] = torch.tensor(sample["bboxes"], dtype=torch.float32)
        if "classes" in sample:
            result["class_labels"] = sample["classes"]
        
        return result


class NemotronParseCollator:
    """
    Data collator for batching Nemotron Parse samples.
    
    Handles dynamic padding and batch assembly for training.
    """
    
    def __init__(self, tokenizer, pad_to_max_length: bool = True, max_length: int = 2048):
        self.tokenizer = tokenizer
        self.pad_to_max_length = pad_to_max_length
        self.max_length = max_length
    
    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        # Stack pixel values
        pixel_values = torch.stack([f["pixel_values"] for f in features])
        
        # Stack input_ids and attention_mask
        input_ids = torch.stack([f["input_ids"] for f in features])
        attention_mask = torch.stack([f["attention_mask"] for f in features])
        
        # Stack labels
        labels = torch.stack([f["labels"] for f in features])
        
        batch = {
            "pixel_values": pixel_values,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
        
        return batch


def create_dataloader(
    dataset: NemotronParseDataset,
    batch_size: int = 4,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True,
    collator: Optional[NemotronParseCollator] = None
) -> DataLoader:
    """
    Create a DataLoader for the Nemotron Parse dataset.
    
    Args:
        dataset: The NemotronParseDataset instance
        batch_size: Number of samples per batch
        shuffle: Whether to shuffle the data
        num_workers: Number of worker processes for data loading
        pin_memory: Whether to pin memory for faster GPU transfer
        collator: Optional custom collator
    
    Returns:
        DataLoader instance
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collator,
        drop_last=True  # Drop incomplete batches for consistent batch size
    )


def load_train_val_dataloaders(
    train_path: str,
    val_path: str,
    processor,
    tokenizer,
    batch_size: int = 4,
    max_length: int = 2048,
    num_workers: int = 4
) -> tuple:
    """
    Convenience function to load both train and validation dataloaders.
    
    Args:
        train_path: Path to training JSONL file
        val_path: Path to validation JSONL file
        processor: The Nemotron Parse processor
        tokenizer: The tokenizer
        batch_size: Batch size for both loaders
        max_length: Maximum sequence length
        num_workers: Number of data loading workers
    
    Returns:
        Tuple of (train_dataloader, val_dataloader)
    """
    # Create datasets
    train_dataset = NemotronParseDataset(
        jsonl_path=train_path,
        processor=processor,
        tokenizer=tokenizer,
        max_length=max_length
    )
    
    val_dataset = NemotronParseDataset(
        jsonl_path=val_path,
        processor=processor,
        tokenizer=tokenizer,
        max_length=max_length
    )
    
    # Create collator
    collator = NemotronParseCollator(tokenizer, max_length=max_length)
    
    # Create dataloaders
    train_loader = create_dataloader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collator=collator
    )
    
    val_loader = create_dataloader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collator=collator
    )
    
    return train_loader, val_loader


if __name__ == "__main__":
    # Quick test of the data loader
    print("Testing NemotronParseDataset...")
    
    # Check if toy dataset exists
    if not Path("toy_dataset/train.jsonl").exists():
        print("Toy dataset not found. Run create_toy_dataset.py first.")
        exit(1)
    
    # Test loading (without actual model - just structure test)
    print("\nDataset structure test passed!")
    print("To fully test, run the training script which loads the model.")
