#!/usr/bin/env python3
"""
Patch Script for Nemotron Parse v1.1 Compatibility
===================================================

This script patches NVIDIA's Nemotron Parse v1.1 model code to be compatible
with transformers 4.57+ and current PyTorch versions.

IMPORTANT: Run this script AFTER the model is downloaded but BEFORE training.

Usage:
    python apply_patches.py

The script will:
1. Find the cached model file in ~/.cache/huggingface/
2. Apply all necessary patches
3. Create a backup of the original file

Patches Applied:
1. Add missing logger import
2. Compute decoder_inputs_embeds before decoder call
3. Fix decoder_outputs.inputs_embeds access
4. Fix past_key_values None check
"""

import os
import sys
import glob
from pathlib import Path


def find_model_file():
    """Find the cached Nemotron Parse model file."""
    cache_dir = os.path.expanduser("~/.cache/huggingface/modules/transformers_modules")
    
    patterns = [
        os.path.join(cache_dir, "nvidia", "*Nemotron*Parse*", "*", "hf_nemotron_parse_modeling.py"),
        os.path.join(cache_dir, "nvidia", "*nemotron*parse*", "*", "hf_nemotron_parse_modeling.py"),
    ]
    
    for pattern in patterns:
        files = glob.glob(pattern)
        if files:
            return files[0]
    
    return None


def download_model_if_needed():
    """Download the model if not already cached."""
    print("📥 Model not found in cache. Downloading...")
    print("   (You may be prompted to accept the model's custom code)")
    print()
    
    try:
        from transformers import AutoModel
        model = AutoModel.from_pretrained(
            "nvidia/NVIDIA-Nemotron-Parse-v1.1",
            trust_remote_code=True,
        )
        del model
        return find_model_file()
    except Exception as e:
        print(f"❌ Error downloading model: {e}")
        return None


def apply_patches():
    """Apply all compatibility patches to the model file."""
    print("=" * 60)
    print("  Nemotron Parse v1.1 Compatibility Patches")
    print("=" * 60)
    print()
    
    # Find model file
    filepath = find_model_file()
    
    if filepath is None:
        print("⚠ Model not found in cache.")
        filepath = download_model_if_needed()
        if filepath is None:
            print("❌ Could not download model. Please download manually:")
            print('   python -c "from transformers import AutoModel; AutoModel.from_pretrained(\'nvidia/NVIDIA-Nemotron-Parse-v1.1\', trust_remote_code=True)"')
            return False
    
    print(f"📁 Found model file:")
    print(f"   {filepath}")
    print()
    
    # Read file
    with open(filepath, 'r') as f:
        content = f.read()
    
    original_content = content
    patches_applied = []
    
    # =========================================================================
    # PATCH 1: Add logger import
    # Fixes: NameError: name 'logger' is not defined
    # =========================================================================
    if 'logger = logging.get_logger(__name__)' not in content:
        # Find the imports section
        lines = content.split('\n')
        new_lines = []
        import_section_ended = False
        logger_added = False
        
        for i, line in enumerate(lines):
            new_lines.append(line)
            
            # Add after the last import statement before class definitions
            if not logger_added and not import_section_ended:
                if line.strip().startswith('class ') or line.strip().startswith('def '):
                    import_section_ended = True
                    # Insert before this line
                    new_lines.insert(-1, '')
                    new_lines.insert(-1, '# PATCH 1: Add logger for transformers compatibility')
                    new_lines.insert(-1, 'from transformers.utils import logging')
                    new_lines.insert(-1, 'logger = logging.get_logger(__name__)')
                    new_lines.insert(-1, '')
                    logger_added = True
        
        if logger_added:
            content = '\n'.join(new_lines)
            patches_applied.append("Patch 1: Added logger import")
    
    # =========================================================================
    # PATCH 2: Compute decoder_inputs_embeds before decoder call
    # Fixes: AttributeError: 'BaseModelOutputWithPastAndCrossAttentions' 
    #        object has no attribute 'inputs_embeds'
    # =========================================================================
    old_code_2 = '''        output_hidden_states = True

        decoder_outputs = self.decoder('''
    
    new_code_2 = '''        output_hidden_states = True

        # PATCH 2: Compute decoder_inputs_embeds if not provided (transformers compatibility)
        if decoder_inputs_embeds is None and decoder_input_ids is not None:
            decoder_inputs_embeds = self.decoder.embed_tokens(decoder_input_ids)
            decoder_input_ids = None  # Must be None when using inputs_embeds

        decoder_outputs = self.decoder('''
    
    if old_code_2 in content and 'PATCH 2:' not in content:
        content = content.replace(old_code_2, new_code_2)
        patches_applied.append("Patch 2: Added decoder_inputs_embeds computation")
    
    # =========================================================================
    # PATCH 3: Fix the decoder_outputs.inputs_embeds access
    # =========================================================================
    old_code_3 = "            decoder_inputs_embeds = decoder_outputs.inputs_embeds"
    new_code_3 = "            # PATCH 3: decoder_inputs_embeds already computed above (transformers compatibility)"
    
    if old_code_3 in content:
        content = content.replace(old_code_3, new_code_3)
        patches_applied.append("Patch 3: Fixed decoder_outputs.inputs_embeds access")
    
    # =========================================================================
    # PATCH 4: Fix past_key_values check for None entries
    # Fixes: AttributeError: 'NoneType' object has no attribute 'shape'
    # =========================================================================
    old_code_4 = "past_key_values_length = past_key_values[0][0].shape[2] if past_key_values is not None else 0"
    new_code_4 = "past_key_values_length = past_key_values[0][0].shape[2] if (past_key_values is not None and past_key_values[0] is not None and past_key_values[0][0] is not None) else 0  # PATCH 4: Handle None entries"
    
    if old_code_4 in content and 'PATCH 4:' not in content:
        content = content.replace(old_code_4, new_code_4)
        patches_applied.append("Patch 4: Fixed past_key_values None check")
    
    # =========================================================================
    # Save patched file
    # =========================================================================
    if content != original_content:
        # Create backup
        backup_path = filepath + '.original'
        if not os.path.exists(backup_path):
            with open(backup_path, 'w') as f:
                f.write(original_content)
            print(f"📁 Backup saved to: {backup_path}")
            print()
        
        # Write patched version
        with open(filepath, 'w') as f:
            f.write(content)
        
        print("✅ Patches applied:")
        for patch in patches_applied:
            print(f"   ✓ {patch}")
        print()
        print("=" * 60)
        print("  Patching Complete!")
        print("=" * 60)
        return True
    else:
        print("✅ All patches already applied or not needed.")
        print()
        
        # Verify patches are present
        patch_checks = [
            ('PATCH 1:', 'Logger import'),
            ('PATCH 2:', 'decoder_inputs_embeds computation'),
            ('PATCH 3:', 'decoder_outputs.inputs_embeds fix'),
            ('PATCH 4:', 'past_key_values None check'),
        ]
        
        print("Verification:")
        for marker, description in patch_checks:
            if marker in content or (marker == 'PATCH 1:' and 'logger = logging.get_logger' in content):
                print(f"   ✓ {description}")
            else:
                print(f"   ⚠ {description} (may not be needed)")
        
        return True


def restore_original():
    """Restore the original unpatched file from backup."""
    filepath = find_model_file()
    if filepath is None:
        print("❌ Model file not found.")
        return False
    
    backup_path = filepath + '.original'
    if not os.path.exists(backup_path):
        print("❌ No backup file found.")
        return False
    
    with open(backup_path, 'r') as f:
        original = f.read()
    
    with open(filepath, 'w') as f:
        f.write(original)
    
    print(f"✅ Restored original file from backup.")
    return True


def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="Apply compatibility patches to Nemotron Parse v1.1"
    )
    parser.add_argument(
        '--restore',
        action='store_true',
        help="Restore original file from backup"
    )
    parser.add_argument(
        '--check',
        action='store_true',
        help="Check if patches are needed/applied"
    )
    
    args = parser.parse_args()
    
    if args.restore:
        restore_original()
    elif args.check:
        filepath = find_model_file()
        if filepath:
            print(f"Model file found: {filepath}")
            with open(filepath, 'r') as f:
                content = f.read()
            if 'PATCH' in content or 'logger = logging.get_logger' in content:
                print("Status: Patches appear to be applied")
            else:
                print("Status: Patches NOT applied - run: python apply_patches.py")
        else:
            print("Model not downloaded yet")
    else:
        apply_patches()


if __name__ == "__main__":
    main()
