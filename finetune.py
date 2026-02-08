#!/usr/bin/env python3
"""
Nemotron Parse v1.1 Fine-tuning Script
=======================================

This script fine-tunes the Nemotron Parse v1.1 model using NeMo Automodel
or a standard PyTorch training loop with PEFT (LoRA) support.

Usage:
    python finetune.py --config config/nemotron_parse_finetune.yaml

Requirements:
    - NVIDIA GPU with at least 24GB VRAM (for LoRA fine-tuning)
    - NVIDIA GPU with at least 48GB VRAM (for full fine-tuning)
    - CUDA 11.8+ and PyTorch 2.0+
"""

import argparse
import logging
import os
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional

import torch
import yaml
from tqdm import tqdm
from transformers import (
    AutoModel,
    AutoProcessor,
    AutoTokenizer,
    get_scheduler,
)
from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
    prepare_model_for_kbit_training,
)

from data_loader import NemotronParseDataset, NemotronParseCollator, create_dataloader


def patch_nemotron_logger():
    """
    Patch the Nemotron Parse model to fix missing logger issue.
    This is a workaround for a bug in the HuggingFace model code.
    """
    import importlib.util
    import glob
    
    # Find the cached model file
    cache_patterns = [
        os.path.expanduser("~/.cache/huggingface/modules/transformers_modules/nvidia/*Nemotron*Parse*/*/hf_nemotron_parse_modeling.py"),
        os.path.expanduser("~/.cache/huggingface/modules/transformers_modules/nvidia/*nemotron*parse*/*/hf_nemotron_parse_modeling.py"),
    ]
    
    for pattern in cache_patterns:
        for filepath in glob.glob(pattern):
            try:
                with open(filepath, 'r') as f:
                    content = f.read()
                
                # Check if logger is already imported
                if 'from transformers.utils import logging' not in content and 'import logging' not in content:
                    # Add logger import after the first import block
                    if 'from transformers.utils import logging' not in content:
                        # Find a good place to add the import
                        lines = content.split('\n')
                        new_lines = []
                        import_added = False
                        
                        for i, line in enumerate(lines):
                            new_lines.append(line)
                            # Add after the imports section
                            if not import_added and line.startswith('from ') and i > 0:
                                if 'import' in lines[i-1] or lines[i-1].startswith('from '):
                                    continue
                            if not import_added and (line == '' or line.startswith('class ') or line.startswith('def ')) and any('import' in l for l in lines[:i]):
                                new_lines.insert(-1, '')
                                new_lines.insert(-1, '# Auto-patched logger for fine-tuning compatibility')
                                new_lines.insert(-1, 'from transformers.utils import logging')
                                new_lines.insert(-1, 'logger = logging.get_logger(__name__)')
                                import_added = True
                        
                        if import_added:
                            with open(filepath, 'w') as f:
                                f.write('\n'.join(new_lines))
                            print(f"   ✓ Patched logger in: {filepath}")
                            
            except Exception as e:
                print(f"   Warning: Could not patch {filepath}: {e}")


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def setup_device():
    """Set up the training device (GPU/CPU)."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"✓ Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        device = torch.device("cpu")
        print("⚠ Warning: CUDA not available. Training on CPU will be very slow!")
    return device


def load_model_and_processor(config: dict, device: torch.device):
    """
    Load the Nemotron Parse model, processor, and tokenizer.
    
    Args:
        config: Configuration dictionary
        device: Target device
    
    Returns:
        Tuple of (model, processor, tokenizer)
    """
    model_config = config['model']
    model_path = model_config['pretrained_model_name_or_path']
    
    print(f"\n📥 Loading model from: {model_path}")
    print("   This may take a few minutes on first run...")
    
    # Determine torch dtype
    dtype_map = {
        'bfloat16': torch.bfloat16,
        'float16': torch.float16,
        'float32': torch.float32,
    }
    torch_dtype = dtype_map.get(model_config.get('torch_dtype', 'bfloat16'), torch.bfloat16)
    
    # Load model
    model = AutoModel.from_pretrained(
        model_path,
        trust_remote_code=model_config.get('trust_remote_code', True),
        torch_dtype=torch_dtype,
    )
    
    # Enable gradient checkpointing if configured
    if model_config.get('gradient_checkpointing', True):
        if hasattr(model, 'gradient_checkpointing_enable'):
            model.gradient_checkpointing_enable()
            print("   ✓ Gradient checkpointing enabled")
    
    # Load processor and tokenizer
    processor = AutoProcessor.from_pretrained(
        model_path,
        trust_remote_code=model_config.get('trust_remote_code', True),
    )
    
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    # Add padding token if not present
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    print(f"   ✓ Model loaded successfully")
    print(f"   ✓ Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    return model, processor, tokenizer


def setup_peft(model, config: dict):
    """
    Configure and apply PEFT (LoRA) to the model.
    
    Args:
        model: The base model
        config: Configuration dictionary
    
    Returns:
        PEFT-wrapped model
    """
    peft_config = config.get('peft', {})
    
    if not peft_config.get('enabled', True):
        print("\n⚠ PEFT disabled - using full fine-tuning (requires more VRAM)")
        return model
    
    print("\n🔧 Configuring PEFT (LoRA)...")
    
    # Create LoRA configuration
    lora_config = LoraConfig(
        r=peft_config.get('r', 16),
        lora_alpha=peft_config.get('lora_alpha', 32),
        lora_dropout=peft_config.get('lora_dropout', 0.05),
        target_modules=peft_config.get('target_modules', ["q_proj", "v_proj"]),
        bias=peft_config.get('bias', 'none'),
        task_type=TaskType.CAUSAL_LM,
    )
    
    # Apply PEFT
    model = get_peft_model(model, lora_config)
    
    # Print trainable parameters info
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_pct = 100 * trainable_params / total_params
    
    print(f"   ✓ LoRA rank: {peft_config.get('r', 16)}")
    print(f"   ✓ LoRA alpha: {peft_config.get('lora_alpha', 32)}")
    print(f"   ✓ Trainable parameters: {trainable_params:,} ({trainable_pct:.2f}%)")
    print(f"   ✓ Total parameters: {total_params:,}")
    
    return model


def prepare_dataloaders(config: dict, processor, tokenizer):
    """
    Prepare training and validation dataloaders.
    
    Args:
        config: Configuration dictionary
        processor: Model processor
        tokenizer: Model tokenizer
    
    Returns:
        Tuple of (train_dataloader, val_dataloader)
    """
    data_config = config['data']
    training_config = config['training']
    
    print("\n📊 Loading datasets...")
    
    # Create datasets
    train_dataset = NemotronParseDataset(
        jsonl_path=data_config['train_path'],
        processor=processor,
        tokenizer=tokenizer,
        max_length=data_config.get('max_length', 2048),
    )
    
    val_dataset = NemotronParseDataset(
        jsonl_path=data_config['val_path'],
        processor=processor,
        tokenizer=tokenizer,
        max_length=data_config.get('max_length', 2048),
    )
    
    # Create collator
    collator = NemotronParseCollator(
        tokenizer=tokenizer,
        max_length=data_config.get('max_length', 2048)
    )
    
    # Create dataloaders
    train_loader = create_dataloader(
        train_dataset,
        batch_size=training_config['batch_size'],
        shuffle=True,
        num_workers=data_config.get('num_workers', 4),
        pin_memory=data_config.get('pin_memory', True),
        collator=collator,
    )
    
    val_loader = create_dataloader(
        val_dataset,
        batch_size=training_config['batch_size'],
        shuffle=False,
        num_workers=data_config.get('num_workers', 4),
        pin_memory=data_config.get('pin_memory', True),
        collator=collator,
    )
    
    print(f"   ✓ Training samples: {len(train_dataset)}")
    print(f"   ✓ Validation samples: {len(val_dataset)}")
    print(f"   ✓ Batch size: {training_config['batch_size']}")
    
    return train_loader, val_loader


def train_epoch(
    model,
    train_loader,
    optimizer,
    scheduler,
    device,
    config: dict,
    epoch: int,
    global_step: int,
) -> tuple:
    """
    Train for one epoch.
    
    Returns:
        Tuple of (average_loss, global_step)
    """
    model.train()
    total_loss = 0
    num_batches = 0
    
    training_config = config['training']
    accumulate_steps = config['trainer'].get('accumulate_grad_batches', 1)
    log_interval = config['logging'].get('log_every_n_steps', 10)
    
    progress_bar = tqdm(
        train_loader,
        desc=f"Epoch {epoch + 1}",
        leave=True,
        dynamic_ncols=True
    )
    
    optimizer.zero_grad()
    
    for batch_idx, batch in enumerate(progress_bar):
        # Move batch to device
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
                 for k, v in batch.items()}
        
        # Forward pass
        outputs = model(
            pixel_values=batch.get('pixel_values'),
            input_ids=batch['input_ids'],
            attention_mask=batch['attention_mask'],
            labels=batch['labels'],
            use_cache=False,  # Disable caching for training
            return_dict=True,
        )
        
        loss = outputs.loss / accumulate_steps
        
        # Backward pass
        loss.backward()
        
        # Gradient accumulation
        if (batch_idx + 1) % accumulate_steps == 0:
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                training_config.get('max_grad_norm', 1.0)
            )
            
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            global_step += 1
        
        total_loss += loss.item() * accumulate_steps
        num_batches += 1
        
        # Update progress bar
        current_lr = scheduler.get_last_lr()[0]
        progress_bar.set_postfix({
            'loss': f'{loss.item() * accumulate_steps:.4f}',
            'lr': f'{current_lr:.2e}',
            'step': global_step
        })
    
    avg_loss = total_loss / num_batches
    return avg_loss, global_step


def validate(model, val_loader, device) -> float:
    """
    Run validation and compute average loss.
    
    Returns:
        Average validation loss
    """
    model.eval()
    total_loss = 0
    num_batches = 0
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Validating", leave=False):
            # Move batch to device
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
                     for k, v in batch.items()}
            
            outputs = model(
                pixel_values=batch.get('pixel_values'),
                input_ids=batch['input_ids'],
                attention_mask=batch['attention_mask'],
                labels=batch['labels'],
                use_cache=False,  # Disable caching for validation
                return_dict=True,
            )
            
            total_loss += outputs.loss.item()
            num_batches += 1
    
    return total_loss / num_batches


def save_checkpoint(model, processor, tokenizer, config: dict, epoch: int, val_loss: float):
    """Save a model checkpoint."""
    checkpoint_config = config['checkpointing']
    output_dir = Path(checkpoint_config['output_dir'])
    
    # Create checkpoint directory
    checkpoint_dir = output_dir / f"checkpoint-epoch-{epoch + 1}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    # Save model (handles both PEFT and full model)
    model.save_pretrained(checkpoint_dir)
    processor.save_pretrained(checkpoint_dir)
    tokenizer.save_pretrained(checkpoint_dir)
    
    # Save training info
    info = {
        'epoch': epoch + 1,
        'val_loss': val_loss,
        'timestamp': datetime.now().isoformat(),
    }
    with open(checkpoint_dir / 'training_info.yaml', 'w') as f:
        yaml.dump(info, f)
    
    print(f"   💾 Checkpoint saved to: {checkpoint_dir}")
    
    return checkpoint_dir


def main(config_path: str):
    """Main training function."""
    print("=" * 70)
    print("  Nemotron Parse v1.1 Fine-tuning")
    print("=" * 70)
    
    # Patch Nemotron Parse logger bug before loading model
    print("\n🔧 Checking for known model issues...")
    patch_nemotron_logger()
    
    # Load configuration
    print(f"\n📁 Loading configuration from: {config_path}")
    config = load_config(config_path)
    
    # Set random seed for reproducibility
    seed = config['training'].get('seed', 42)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    print(f"   ✓ Random seed: {seed}")
    
    # Setup device
    device = setup_device()
    
    # Load model and processors
    model, processor, tokenizer = load_model_and_processor(config, device)
    
    # Setup PEFT if enabled
    model = setup_peft(model, config)
    
    # Move model to device
    model = model.to(device)
    
    # Prepare dataloaders
    train_loader, val_loader = prepare_dataloaders(config, processor, tokenizer)
    
    # Setup optimizer
    training_config = config['training']
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config['learning_rate'],
        weight_decay=training_config.get('weight_decay', 0.01),
    )
    
    # Setup learning rate scheduler
    trainer_config = config['trainer']
    num_epochs = trainer_config['max_epochs']
    num_training_steps = len(train_loader) * num_epochs
    num_warmup_steps = training_config.get('warmup_steps', 100)
    
    scheduler = get_scheduler(
        name=training_config.get('lr_scheduler_type', 'cosine'),
        optimizer=optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
    )
    
    print(f"\n🎯 Training Configuration:")
    print(f"   - Epochs: {num_epochs}")
    print(f"   - Learning rate: {training_config['learning_rate']}")
    print(f"   - Warmup steps: {num_warmup_steps}")
    print(f"   - Total training steps: {num_training_steps}")
    
    # Create output directory
    output_dir = Path(config['checkpointing']['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save config to output directory
    with open(output_dir / 'training_config.yaml', 'w') as f:
        yaml.dump(config, f)
    
    # Training loop
    print("\n" + "=" * 70)
    print("  Starting Training")
    print("=" * 70)
    
    best_val_loss = float('inf')
    global_step = 0
    
    for epoch in range(num_epochs):
        print(f"\n📌 Epoch {epoch + 1}/{num_epochs}")
        
        # Train
        train_loss, global_step = train_epoch(
            model, train_loader, optimizer, scheduler,
            device, config, epoch, global_step
        )
        print(f"   📈 Training loss: {train_loss:.4f}")
        
        # Validate
        val_loss = validate(model, val_loader, device)
        print(f"   📉 Validation loss: {val_loss:.4f}")
        
        # Save checkpoint
        if config['checkpointing'].get('save_best_only', True):
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(model, processor, tokenizer, config, epoch, val_loss)
                print(f"   🏆 New best model! (val_loss: {val_loss:.4f})")
        else:
            save_checkpoint(model, processor, tokenizer, config, epoch, val_loss)
    
    # Save final model
    final_dir = output_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(final_dir)
    processor.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    
    print("\n" + "=" * 70)
    print("  ✅ Training Complete!")
    print("=" * 70)
    print(f"\n📁 Model saved to: {final_dir}")
    print(f"   Best validation loss: {best_val_loss:.4f}")
    print("\nTo test your model, run:")
    print(f"   python inference.py --model_path {final_dir} --image_path <your_image>")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fine-tune Nemotron Parse v1.1",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/nemotron_parse_finetune.yaml",
        help="Path to configuration YAML file"
    )
    
    args = parser.parse_args()
    
    if not Path(args.config).exists():
        print(f"Error: Configuration file not found: {args.config}")
        sys.exit(1)
    
    main(args.config)
