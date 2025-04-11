#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2025/4/11 (Adjusted Date)
# @Author  : AI Assistant & User Input
# @File    : create_yolo_split_dataset_v2.py # Renamed to reflect new version
# @Desc    : Reads a source YOLO dataset (images/Train, labels/Train, data.yaml),
#            handles list or dict 'names' in YAML, shuffles all data,
#            splits into train/validation sets, includes 'kpt_shape' in output YAML,
#            and saves in the final YOLOv8 training format.

import argparse
import shutil
from pathlib import Path
import yaml
import sys
import random
import traceback

# Define common image and label extensions
IMAGE_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.bmp', '.webp']
LABEL_EXTENSION = '.txt'


def read_and_process_yaml(yaml_path: Path):
    """Reads the YAML file, extracts class names (handling list/dict), and returns them."""
    class_names = None
    print(f"Reading YAML file: {yaml_path}")
    try:
        with open(yaml_path, 'r', encoding='utf-8') as f:
            data_config = yaml.safe_load(f)

        names_value = data_config.get('names')
        nc_value = data_config.get('nc')  # Get nc value if present
        # kpt_shape_value_source = data_config.get('kpt_shape') # Optional: could try to read from source here

        if isinstance(names_value, list):
            print("  Found 'names' as a standard list.")
            class_names = names_value
            if nc_value is not None and nc_value != len(class_names):
                print(
                    f"  Warning: 'nc' value ({nc_value}) in YAML does not match length of 'names' list ({len(class_names)}). Using length of 'names'.")

        elif isinstance(names_value, dict):
            print("  Found 'names' as a dictionary. Converting...")
            extracted_names = {}
            for key, value in names_value.items():
                try:
                    index = int(key)
                    if index < 0: continue  # Skip negative indices
                    if not isinstance(value, str): continue  # Skip non-string values
                    if index in extracted_names: continue  # Skip duplicate indices
                    extracted_names[index] = value
                except (ValueError, TypeError):
                    continue  # Skip non-integer keys

            if not extracted_names:
                print("  ERROR: The 'names' dictionary was empty or contained no valid index-name pairs.")
                return None

            sorted_indices = sorted(extracted_names.keys())
            expected_indices = list(range(len(sorted_indices)))
            if sorted_indices != expected_indices:
                print(
                    f"  Warning: Class indices in 'names' dictionary ({sorted_indices}) do not form a consecutive sequence starting from 0.")

            class_names = [extracted_names[i] for i in sorted_indices]
            print(f"  Successfully converted dictionary to list: {class_names}")
            if nc_value is not None and nc_value != len(class_names):
                print(
                    f"  Warning: 'nc' value ({nc_value}) in YAML does not match length of converted 'names' list ({len(class_names)}). Using length of list.")

        else:
            print(f"  ERROR: 'names' key not found, or is not a list or a dictionary.")
            return None

        if not class_names:
            print(f"  ERROR: Failed to extract any valid class names.")
            return None

        print(f"  Successfully processed {len(class_names)} classes.")
        # Returning only class_names for simplicity, kpt_shape is handled in main()
        return class_names

    except Exception as e:
        print(f"  ERROR reading or processing YAML: {e}")
        traceback.print_exc()
        return None


def collect_image_label_pairs(source_images_dir: Path, source_labels_dir: Path):
    """Scans source directories and collects valid image/label pairs."""
    print(f"\nScanning for image/label pairs...")
    print(f"  Images directory: {source_images_dir}")
    print(f"  Labels directory: {source_labels_dir}")

    all_items = []  # List to store {'src': Path, 'base_name': str} for images with labels
    found_images = 0
    missing_labels = 0

    for img_path in source_images_dir.rglob('*'):
        if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTENSIONS:
            found_images += 1
            relative_img_path = img_path.relative_to(source_images_dir)
            lbl_path = source_labels_dir / relative_img_path.with_suffix(LABEL_EXTENSION)

            if lbl_path.is_file():
                # Store the source image path and a base name (filename without suffix)
                all_items.append({
                    'src_img': img_path,
                    'src_lbl': lbl_path,
                    'dst_base_name': img_path.name  # Keep original name for destination
                })
            else:
                missing_labels += 1

    print(f"  Scan complete: Found {found_images} images.")
    print(f"  Valid pairs (image + label): {len(all_items)}")
    if missing_labels > 0:
        print(f"  Images skipped due to missing labels: {missing_labels}")

    if not all_items:
        print("ERROR: No valid image/label pairs found in the source directories.")
        return None

    return all_items


def save_split_files(items, img_dir, lbl_dir):
    """Saves image and label files to the target train/validation directories."""
    processed_count = 0
    error_count = 0
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    for item in items:
        target_img_path = img_dir / item['dst_base_name']
        # Construct label name based on image name, replacing extension
        target_lbl_path = lbl_dir / Path(item['dst_base_name']).with_suffix(LABEL_EXTENSION)

        try:
            shutil.copy2(str(item['src_img']), str(target_img_path))
            shutil.copy2(str(item['src_lbl']), str(target_lbl_path))  # Copy label file directly
            processed_count += 1
        except Exception as e:
            print(f"  ERROR saving file pair for {item['dst_base_name']}: {e}")
            error_count += 1
            if target_img_path.exists(): target_img_path.unlink(missing_ok=True)
            if target_lbl_path.exists(): target_lbl_path.unlink(missing_ok=True)

    print(f"  Saved {processed_count} file pairs.")
    if error_count > 0:
        print(f"  Failed to save {error_count} file pairs.")
    return processed_count, error_count


def main():
    # parser = argparse.ArgumentParser(
    #     description="Reads a source YOLO dataset, splits it into train/validation sets, "
    #                 "and saves it in the standard YOLOv8 training format, including kpt_shape."
    # )
    # parser.add_argument(
    #     "source_directory",
    #     type=str,
    #     help="Path to the source dataset directory (containing images/, labels/, data.yaml)."
    # )
    # parser.add_argument(
    #     "output_directory",
    #     type=str,
    #     help="Path to the directory where the final split dataset (train/, valid/, data.yaml) will be created."
    # )
    # parser.add_argument(
    #     "--train-ratio",
    #     type=float,
    #     default=0.8,
    #     help="Ratio of data to be used for the training set (default: 0.8)."
    # )
    # parser.add_argument(
    #     "--seed",
    #     type=int,
    #     default=42,
    #     help="Random seed for reproducible train/validation split (default: 42)."
    # )
    # # Add argument for kpt_shape, making it easier to specify
    # parser.add_argument(
    #     "--kpt-shape",
    #     type=str,
    #     default="17,3",  # Default to COCO standard
    #     help="Keypoint shape as 'N,D' (e.g., '17,3' for COCO). Number of keypoints (N) and dimensions per keypoint (D)."
    # )
    #
    # args = parser.parse_args()

    source_dir = Path("/Users/zg/Downloads/ykk_keypoint")
    output_dir = Path("/Users/zg/Downloads/ykk_keypoint_1")
    train_ratio = 0.8
    random_seed = 42

    # Parse kpt_shape argument
    try:
        kpt_shape_parts = [int(x.strip()) for x in "17,3".split(',')]
        if len(kpt_shape_parts) != 2 or kpt_shape_parts[0] <= 0 or kpt_shape_parts[1] <= 0:
            raise ValueError("kpt_shape must have two positive integers.")
        kpt_shape_value = kpt_shape_parts
    except Exception as e:
        print(f"ERROR: Invalid --kpt-shape format '17,3'. Use 'N,D' e.g., '17,3'. Error: {e}")
        sys.exit(1)

    print("=" * 40)
    print(" Starting YOLO Dataset Split Script ")
    print("=" * 40)
    print(f"Source Dataset: {source_dir}")
    print(f"Output Directory: {output_dir}")
    print(f"Train Ratio: {train_ratio}")
    print(f"Random Seed: {random_seed}")
    print(f"Keypoint Shape (N, D): {kpt_shape_value}")  # Print the determined kpt_shape
    print("-" * 40)

    # --- 1. Validate Source Directory ---
    source_images_dir = source_dir / 'images'
    source_labels_dir = source_dir / 'labels'
    source_yaml_path = source_dir / 'data.yaml'

    if not source_dir.is_dir():
        print(f"ERROR: Source directory '{source_dir}' not found or is not a directory.")
        sys.exit(1)
    if not source_images_dir.is_dir():
        print(f"ERROR: Source 'images' directory not found in {source_dir}")
        sys.exit(1)
    if not source_labels_dir.is_dir():
        print(f"ERROR: Source 'labels' directory not found in {source_dir}")
        sys.exit(1)
    if not source_yaml_path.is_file():
        print(f"ERROR: Source 'data.yaml' not found in {source_dir}")
        sys.exit(1)

    # --- 2. Read Class Names from YAML ---
    class_names = read_and_process_yaml(source_yaml_path)
    if class_names is None:
        print("\nERROR: Failed to process class names from YAML. Exiting.")
        sys.exit(1)

    # --- 3. Collect all valid Image/Label Pairs ---
    all_items = collect_image_label_pairs(source_images_dir, source_labels_dir)
    if all_items is None:
        print("\nERROR: Failed to collect image/label pairs. Exiting.")
        sys.exit(1)

    # --- 4. Shuffle and Split Data ---
    print(f"\nShuffling {len(all_items)} items with seed {random_seed}...")
    random.seed(random_seed)
    random.shuffle(all_items)

    split_idx = int(len(all_items) * train_ratio)
    train_items = all_items[:split_idx]
    valid_items = all_items[split_idx:]

    print(f"Splitting data:")
    print(f"  Train set size: {len(train_items)}")
    print(f"  Validation set size: {len(valid_items)}")

    # --- 5. Create Output Directories ---
    train_img_dir = output_dir / 'train' / 'images'
    train_lbl_dir = output_dir / 'train' / 'labels'
    valid_img_dir = output_dir / 'valid' / 'images'
    valid_lbl_dir = output_dir / 'valid' / 'labels'

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        print(f"ERROR: Could not create output directory '{output_dir}': {e}")
        sys.exit(1)

    # --- 6. Save Split Files ---
    print("\nSaving training files...")
    train_processed, train_errors = save_split_files(train_items, train_img_dir, train_lbl_dir)

    print("\nSaving validation files...")
    valid_processed, valid_errors = save_split_files(valid_items, valid_img_dir, valid_lbl_dir)

    total_processed = train_processed + valid_processed
    total_errors = train_errors + valid_errors

    if total_processed == 0 and total_errors == 0 and len(all_items) > 0:
        print("\nWARNING: No files were saved. Check write permissions or if files already exist in output.")
    elif total_errors > 0:
        print("\nWARNING: Some errors occurred during file saving.")

    # --- 7. Generate Final data.yaml ---
    print("\nGenerating final data.yaml...")

    # *** Use the kpt_shape_value determined from the argument parser ***
    final_yaml_data = {
        'path': str(output_dir.resolve()),
        'train': str(Path('train') / 'images'),
        'val': str(Path('valid') / 'images'),
        'nc': len(class_names),
        'names': class_names,
        'kpt_shape': kpt_shape_value  # <-- Include the key here using the parsed value
    }

    final_yaml_path = output_dir / 'data.yaml'
    try:
        with open(final_yaml_path, 'w', encoding='utf-8') as f:
            # Use block style for readability, don't sort keys, allow unicode
            yaml.dump(final_yaml_data, f, default_flow_style=None, sort_keys=False, allow_unicode=True)
        print(f"  Successfully generated {final_yaml_path}")
    except Exception as e:
        print(f"  ERROR generating {final_yaml_path}: {e}")

    # --- 8. Final Summary ---
    print("\n" + "=" * 40)
    print("      Dataset Splitting Complete! ")
    print("=" * 40)
    print(f"Output directory: {output_dir}")
    print(f"Total file pairs saved: {total_processed}")
    if total_errors > 0: print(f"Total file pairs failed to save: {total_errors}")
    print(f"Final classes ({final_yaml_data['nc']}): {final_yaml_data['names']}")
    print(
        f"Keypoint Shape ({len(final_yaml_data['kpt_shape'])}): {final_yaml_data['kpt_shape']}")  # Also print kpt_shape
    print(f"Check '{final_yaml_path.name}' for dataset configuration.")
    print("=" * 40)


if __name__ == "__main__":
    main()
