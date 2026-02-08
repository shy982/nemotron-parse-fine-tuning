#!/usr/bin/env python3
"""
Toy Dataset Generator for Nemotron Parse v1.1 Fine-tuning
==========================================================

This script creates a simple synthetic dataset for testing the fine-tuning
pipeline. It generates document-like images with text, tables, and annotations.

Usage:
    python create_toy_dataset.py

Output Structure:
    toy_dataset/
    ├── images/
    │   ├── train/
    │   │   ├── doc_000.png
    │   │   ├── doc_001.png
    │   │   └── ...
    │   └── val/
    │       ├── doc_000.png
    │       └── ...
    ├── train.jsonl
    └── val.jsonl
"""

import json
import os
import random
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from typing import List, Dict, Tuple


# Configuration
DATASET_DIR = Path("toy_dataset")
TRAIN_SAMPLES = 20  # Number of training samples
VAL_SAMPLES = 5     # Number of validation samples
IMAGE_WIDTH = 800   # Document image width
IMAGE_HEIGHT = 1000 # Document image height


def get_font(size: int = 20):
    """Get a font for drawing text. Falls back to default if custom fonts unavailable."""
    try:
        # Try common system fonts
        font_paths = [
            "/System/Library/Fonts/Helvetica.ttc",  # macOS
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",  # Linux
            "C:\\Windows\\Fonts\\arial.ttf",  # Windows
            "/System/Library/Fonts/SFNS.ttf",  # macOS (SF)
        ]
        for font_path in font_paths:
            if os.path.exists(font_path):
                return ImageFont.truetype(font_path, size)
    except Exception:
        pass
    # Fall back to default
    return ImageFont.load_default()


def create_document_image(doc_id: int, split: str) -> Tuple[str, Dict]:
    """
    Create a synthetic document image with annotations.
    
    Returns:
        Tuple of (image_path, annotation_dict)
    """
    # Create white background
    img = Image.new('RGB', (IMAGE_WIDTH, IMAGE_HEIGHT), color='white')
    draw = ImageDraw.Draw(img)
    
    # Fonts
    title_font = get_font(36)
    heading_font = get_font(28)
    body_font = get_font(18)
    
    annotations = []
    markdown_output = []
    current_y = 50
    
    # === Document Title ===
    title = f"Sample Document {doc_id:03d}"
    title_bbox = [50, current_y, 750, current_y + 50]
    draw.text((50, current_y), title, fill='black', font=title_font)
    annotations.append({
        "text": title,
        "bbox": title_bbox,
        "class": "title"
    })
    markdown_output.append(f"# {title}")
    current_y += 80
    
    # === Section 1: Introduction ===
    section1_title = "1. Introduction"
    section1_bbox = [50, current_y, 400, current_y + 40]
    draw.text((50, current_y), section1_title, fill='black', font=heading_font)
    annotations.append({
        "text": section1_title,
        "bbox": section1_bbox,
        "class": "section_header"
    })
    markdown_output.append(f"\n## {section1_title}")
    current_y += 50
    
    # Paragraph text
    paragraphs = [
        "This is a sample document created for testing the Nemotron Parse",
        "fine-tuning pipeline. It contains various document elements such as",
        "titles, sections, paragraphs, and tables.",
    ]
    
    para_start_y = current_y
    for line in paragraphs:
        draw.text((50, current_y), line, fill='black', font=body_font)
        current_y += 25
    
    para_bbox = [50, para_start_y, 750, current_y]
    annotations.append({
        "text": " ".join(paragraphs),
        "bbox": para_bbox,
        "class": "text_block"
    })
    markdown_output.append(" ".join(paragraphs))
    current_y += 30
    
    # === Section 2: Data Table ===
    section2_title = "2. Data Summary"
    section2_bbox = [50, current_y, 400, current_y + 40]
    draw.text((50, current_y), section2_title, fill='black', font=heading_font)
    annotations.append({
        "text": section2_title,
        "bbox": section2_bbox,
        "class": "section_header"
    })
    markdown_output.append(f"\n## {section2_title}")
    current_y += 50
    
    # Draw a simple table
    table_x, table_y = 50, current_y
    table_width, table_height = 400, 150
    cell_width = table_width // 3
    cell_height = table_height // 4
    
    # Table headers
    headers = ["Item", "Quantity", "Price"]
    # Table data
    table_data = [
        ["Product A", str(random.randint(10, 99)), f"${random.randint(10, 99)}.99"],
        ["Product B", str(random.randint(10, 99)), f"${random.randint(10, 99)}.99"],
        ["Product C", str(random.randint(10, 99)), f"${random.randint(10, 99)}.99"],
    ]
    
    # Draw table grid
    for i in range(5):  # Horizontal lines
        y = table_y + i * cell_height
        draw.line([(table_x, y), (table_x + table_width, y)], fill='black', width=1)
    for i in range(4):  # Vertical lines
        x = table_x + i * cell_width
        draw.line([(x, table_y), (x, table_y + table_height)], fill='black', width=1)
    
    # Draw header text
    for i, header in enumerate(headers):
        x = table_x + i * cell_width + 10
        draw.text((x, table_y + 5), header, fill='black', font=body_font)
    
    # Draw data
    for row_idx, row in enumerate(table_data):
        for col_idx, cell in enumerate(row):
            x = table_x + col_idx * cell_width + 10
            y = table_y + (row_idx + 1) * cell_height + 5
            draw.text((x, y), cell, fill='black', font=body_font)
    
    table_bbox = [table_x, table_y, table_x + table_width, table_y + table_height]
    annotations.append({
        "text": f"| {' | '.join(headers)} |\n| --- | --- | --- |\n" + 
                "\n".join([f"| {' | '.join(row)} |" for row in table_data]),
        "bbox": table_bbox,
        "class": "table"
    })
    
    # Build markdown table
    markdown_output.append("")
    markdown_output.append(f"| {' | '.join(headers)} |")
    markdown_output.append("| --- | --- | --- |")
    for row in table_data:
        markdown_output.append(f"| {' | '.join(row)} |")
    
    current_y += table_height + 40
    
    # === Section 3: Additional Notes ===
    section3_title = "3. Notes"
    section3_bbox = [50, current_y, 300, current_y + 40]
    draw.text((50, current_y), section3_title, fill='black', font=heading_font)
    annotations.append({
        "text": section3_title,
        "bbox": section3_bbox,
        "class": "section_header"
    })
    markdown_output.append(f"\n## {section3_title}")
    current_y += 50
    
    # Bullet points
    bullets = [
        "• Important item number one",
        "• Critical note about the process",
        "• Final observation and recommendation",
    ]
    
    bullet_start_y = current_y
    for bullet in bullets:
        draw.text((60, current_y), bullet, fill='black', font=body_font)
        current_y += 28
    
    bullet_bbox = [50, bullet_start_y, 500, current_y]
    annotations.append({
        "text": "\n".join(bullets),
        "bbox": bullet_bbox,
        "class": "list"
    })
    
    for bullet in bullets:
        markdown_output.append(f"- {bullet[2:]}")  # Remove bullet character
    
    current_y += 30
    
    # === Footer ===
    footer_text = f"Document ID: {doc_id:03d} | Page 1 of 1 | Generated for Testing"
    footer_bbox = [50, IMAGE_HEIGHT - 50, 750, IMAGE_HEIGHT - 20]
    draw.text((50, IMAGE_HEIGHT - 40), footer_text, fill='gray', font=body_font)
    annotations.append({
        "text": footer_text,
        "bbox": footer_bbox,
        "class": "footer"
    })
    
    # Save image
    image_dir = DATASET_DIR / "images" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    image_path = image_dir / f"doc_{doc_id:03d}.png"
    img.save(image_path)
    
    # Build annotation dictionary
    # Use relative path from DATASET_DIR (where the JSONL files are)
    relative_image_path = f"images/{split}/doc_{doc_id:03d}.png"
    annotation = {
        "image": relative_image_path,
        "task_prompt": "<<</s>><<s>><<predict_bbox>><<predict_classes>><<output_markdown>>",
        "expected_output": "\n".join(markdown_output),
        "annotations": annotations,
        "bboxes": [a["bbox"] for a in annotations],
        "classes": [a["class"] for a in annotations],
        "doc_id": doc_id,
        "split": split
    }
    
    return str(image_path), annotation


def create_dataset():
    """Create the complete toy dataset."""
    print("=" * 60)
    print("Creating Toy Dataset for Nemotron Parse Fine-tuning")
    print("=" * 60)
    
    # Create directory structure
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    (DATASET_DIR / "images" / "train").mkdir(parents=True, exist_ok=True)
    (DATASET_DIR / "images" / "val").mkdir(parents=True, exist_ok=True)
    
    # Generate training samples
    print(f"\n📝 Generating {TRAIN_SAMPLES} training samples...")
    train_annotations = []
    for i in range(TRAIN_SAMPLES):
        image_path, annotation = create_document_image(i, "train")
        train_annotations.append(annotation)
        print(f"  ✓ Created {image_path}")
    
    # Save training annotations
    train_jsonl_path = DATASET_DIR / "train.jsonl"
    with open(train_jsonl_path, 'w') as f:
        for ann in train_annotations:
            f.write(json.dumps(ann) + '\n')
    print(f"\n📄 Saved training annotations to {train_jsonl_path}")
    
    # Generate validation samples
    print(f"\n📝 Generating {VAL_SAMPLES} validation samples...")
    val_annotations = []
    for i in range(VAL_SAMPLES):
        image_path, annotation = create_document_image(TRAIN_SAMPLES + i, "val")
        val_annotations.append(annotation)
        print(f"  ✓ Created {image_path}")
    
    # Save validation annotations
    val_jsonl_path = DATASET_DIR / "val.jsonl"
    with open(val_jsonl_path, 'w') as f:
        for ann in val_annotations:
            f.write(json.dumps(ann) + '\n')
    print(f"\n📄 Saved validation annotations to {val_jsonl_path}")
    
    # Print summary
    print("\n" + "=" * 60)
    print("✅ Dataset Creation Complete!")
    print("=" * 60)
    print(f"\nDataset Structure:")
    print(f"  {DATASET_DIR}/")
    print(f"  ├── images/")
    print(f"  │   ├── train/ ({TRAIN_SAMPLES} images)")
    print(f"  │   └── val/ ({VAL_SAMPLES} images)")
    print(f"  ├── train.jsonl ({TRAIN_SAMPLES} annotations)")
    print(f"  └── val.jsonl ({VAL_SAMPLES} annotations)")
    print("\nYou can now use this dataset for fine-tuning!")
    print("Run: python finetune.py")


if __name__ == "__main__":
    create_dataset()
