#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 2025/4/12 (Adjusted Date)
# @Author  : AI Assistant & User Input
# @File    : create_yolo_split_dataset_v3.py # Renamed for multi-folder processing
# @Desc    : Reads multiple source YOLO datasets located in subfolders of a main directory.
#            Each subfolder should contain 'images/train' and 'labels/train'.
#            It finds the first 'data.yaml' in a subfolder to determine class names (handling list/dict 'names').
#            Combines all data, shuffles, splits into train/validation sets, includes 'kpt_shape' in output YAML,
#            and saves in the final YOLOv8 training format with prefixed filenames to avoid collisions.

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
    print(f"Attempting to read class names from YAML: {yaml_path}")
    try:
        with open(yaml_path, 'r', encoding='utf-8') as f:
            data_config = yaml.safe_load(f)

        names_value = data_config.get('names')
        nc_value = data_config.get('nc') # Get nc value if present

        if isinstance(names_value, list):
            print("  Found 'names' as a standard list.")
            class_names = names_value
            if nc_value is not None and nc_value != len(class_names):
                print(
                    f"  Warning: 'nc' value ({nc_value}) in source YAML does not match length of 'names' list ({len(class_names)}). Using length of 'names'.")

        elif isinstance(names_value, dict):
            print("  Found 'names' as a dictionary. Converting...")
            extracted_names = {}
            for key, value in names_value.items():
                try:
                    index = int(key)
                    if index < 0: continue
                    if not isinstance(value, str): continue
                    if index in extracted_names: continue
                    extracted_names[index] = value
                except (ValueError, TypeError):
                    continue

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
                    f"  Warning: 'nc' value ({nc_value}) in source YAML does not match length of converted 'names' list ({len(class_names)}). Using length of list.")

        else:
            print(f"  ERROR: 'names' key not found in {yaml_path}, or is not a list or a dictionary.")
            return None

        if not class_names:
            print(f"  ERROR: Failed to extract any valid class names from {yaml_path}.")
            return None

        print(f"  Successfully processed {len(class_names)} classes from {yaml_path}.")
        return class_names

    except FileNotFoundError:
        print(f"  INFO: YAML file not found at {yaml_path}.")
        return None
    except Exception as e:
        print(f"  ERROR reading or processing YAML {yaml_path}: {e}")
        traceback.print_exc()
        return None


def collect_image_label_pairs(source_images_dir: Path, source_labels_dir: Path, subfolder_name: str):
    """
    Scans source directories within a specific subfolder and collects valid image/label pairs.
    Prefixes destination filenames with the subfolder name.
    """
    print(f"Scanning subfolder '{subfolder_name}':")
    print(f"  Images directory: {source_images_dir}")
    print(f"  Labels directory: {source_labels_dir}")

    subfolder_items = [] # List to store items from this specific subfolder
    found_images = 0
    missing_labels = 0

    # Use rglob to find images even if they are nested within 'train' (though spec says they are directly in train)
    for img_path in source_images_dir.rglob('*'):
        if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTENSIONS:
            found_images += 1
            # Calculate relative path from the *specific* images dir for this subfolder
            relative_img_path = img_path.relative_to(source_images_dir)
            # Construct the corresponding label path within the *specific* labels dir
            lbl_path = source_labels_dir / relative_img_path.with_suffix(LABEL_EXTENSION)

            if lbl_path.is_file():
                # Create a unique destination base name by prefixing with the subfolder name
                dst_base_name = f"{subfolder_name}_{img_path.name}"
                subfolder_items.append({
                    'src_img': img_path,
                    'src_lbl': lbl_path,
                    'dst_base_name': dst_base_name # Use prefixed name for destination
                })
            else:
                print(f"    Warning: Missing label for image {img_path.name} (expected at {lbl_path})")
                missing_labels += 1

    print(f"  Scan of '{subfolder_name}' complete: Found {found_images} images.")
    print(f"  Valid pairs in this subfolder: {len(subfolder_items)}")
    if missing_labels > 0:
        print(f"  Images skipped in this subfolder due to missing labels: {missing_labels}")

    if not subfolder_items and found_images > 0:
         print(f"  Warning: Found images in '{subfolder_name}' but no corresponding labels.")

    return subfolder_items


def save_split_files(items, img_dir, lbl_dir):
    """Saves image and label files to the target train/validation directories."""
    processed_count = 0
    error_count = 0
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    for item in items:
        # Use the pre-generated unique destination base name
        target_img_path = img_dir / item['dst_base_name']
        target_lbl_path = lbl_dir / Path(item['dst_base_name']).with_suffix(LABEL_EXTENSION)

        try:
            # Check for existence before copying to avoid unnecessary work/potential issues
            # Although copy2 handles overwriting, being explicit can help debugging.
            if target_img_path.exists() or target_lbl_path.exists():
                 print(f"  Warning: Overwriting existing file(s) for base name {item['dst_base_name']} in {img_dir.parent}")
                 # Decide if you want to skip instead:
                 # print(f"  Skipping copy for existing base name {item['dst_base_name']}")
                 # continue

            shutil.copy2(str(item['src_img']), str(target_img_path))
            shutil.copy2(str(item['src_lbl']), str(target_lbl_path))
            processed_count += 1
        except Exception as e:
            print(f"  ERROR saving file pair for {item['dst_base_name']} (Source: {item['src_img']}): {e}")
            error_count += 1
            # Attempt cleanup if error occurred during copy
            if target_img_path.exists(): target_img_path.unlink(missing_ok=True)
            if target_lbl_path.exists(): target_lbl_path.unlink(missing_ok=True)

    print(f"  Saved {processed_count} file pairs to {img_dir.parent.name} directories.")
    if error_count > 0:
        print(f"  Failed to save {error_count} file pairs.")
    return processed_count, error_count


def main():
    # parser = argparse.ArgumentParser(
    #     description="Reads multiple source YOLO datasets from subfolders, combines them, splits into "
    #                 "train/validation, and saves in YOLOv8 format with prefixed filenames and kpt_shape."
    # )
    # parser.add_argument(
    #     "source_directory",
    #     type=str,
    #     help="Path to the main directory containing subfolders (e.g., '卢喆', '张三'), "
    #          "each with its own 'images/train' and 'labels/train'."
    # )
    # parser.add_argument(
    #     "output_directory",
    #     type=str,
    #     help="Path to the directory where the final combined and split dataset "
    #          "(train/, valid/, data.yaml) will be created."
    # )
    # parser.add_argument(
    #     "--train-ratio",
    #     type=float,
    #     default=0.8,
    #     help="Ratio of the *combined* data to be used for the training set (default: 0.8)."
    # )
    # parser.add_argument(
    #     "--seed",
    #     type=int,
    #     default=42,
    #     help="Random seed for reproducible train/validation split (default: 42)."
    # )
    # parser.add_argument(
    #     "--kpt-shape",
    #     type=str,
    #     default="17,3",  # Default to COCO standard
    #     help="Keypoint shape as 'N,D' (e.g., '17,3'). Number of keypoints (N) and dimensions per keypoint (D)."
    # )
    # # Add option to force using a specific data.yaml if needed
    # parser.add_argument(
    #     "--force-yaml",
    #     type=str,
    #     default=None,
    #     help="Optional path to a specific data.yaml file to use for class names, overriding auto-detection."
    # )


    # args = parser.parse_args()
    source_dir = Path(r"Z:\标注\标注结果\关键点检测标注结果\卢喆")
    output_dir = Path(r"D:\train_model_pose\ykk_keypoint_re")
    train_ratio = 0.8
    random_seed = 42
    # train_ratio = args.train_ratio
    # random_seed = args.seed
    forced_yaml_path = None

    # Parse kpt_shape argument
    try:
        kpt_shape_parts = [int(x.strip()) for x in '17,3'.split(',')]
        if len(kpt_shape_parts) != 2 or kpt_shape_parts[0] <= 0 or kpt_shape_parts[1] <= 0:
            raise ValueError("kpt_shape must have two positive integers.")
        kpt_shape_value = kpt_shape_parts
    except Exception as e:
        # print(f"ERROR: Invalid --kpt-shape format '{args.kpt_shape}'. Use 'N,D' e.g., '17,3'. Error: {e}")
        sys.exit(1)

    print("=" * 50)
    print(" Starting YOLO Multi-Dataset Combine & Split Script ")
    print("=" * 50)
    print(f"Main Source Directory: {source_dir}")
    print(f"Output Directory:      {output_dir}")
    print(f"Train Ratio:           {train_ratio}")
    print(f"Random Seed:           {random_seed}")
    print(f"Keypoint Shape (N, D): {kpt_shape_value}")
    if forced_yaml_path:
        print(f"Forcing Class Names from: {forced_yaml_path}")
    print("-" * 50)

    # --- 1. Validate Source Directory ---
    if not source_dir.is_dir():
        print(f"ERROR: Source directory '{source_dir}' not found or is not a directory.")
        sys.exit(1)

    # --- 2. Initialize Collection ---
    all_items = []
    class_names = None
    found_yaml_source = None # Keep track of where class names came from

    # --- 3. Process Forced YAML (if provided) ---
    if forced_yaml_path:
        if not forced_yaml_path.is_file():
            print(f"ERROR: Forced YAML file '{forced_yaml_path}' not found.")
            sys.exit(1)
        class_names = read_and_process_yaml(forced_yaml_path)
        if class_names is None:
            print(f"ERROR: Failed to read or process forced YAML '{forced_yaml_path}'. Exiting.")
            sys.exit(1)
        found_yaml_source = forced_yaml_path
        print(f"Successfully loaded class names from forced YAML: {found_yaml_source}")

    # --- 4. Iterate Through Subdirectories and Collect Data ---
    print("\nScanning source directory for subfolders...")
    potential_subdirs = [d for d in source_dir.iterdir() if d.is_dir()]
    if not potential_subdirs:
        print(f"ERROR: No subdirectories found directly within '{source_dir}'.")
        sys.exit(1)

    processed_subdirs = 0
    for sub_dir in potential_subdirs:
        sub_dir_name = sub_dir.name
        # Define expected paths within the subfolder
        # IMPORTANT: Assuming 'train' folder inside 'images' and 'labels'
        sub_images_dir = sub_dir / 'images' / 'train'
        sub_labels_dir = sub_dir / 'labels' / 'train'
        sub_yaml_path = sub_dir / 'data.yaml' # Look for yaml in subfolder root

        # Check if the essential directories exist for this subfolder
        if sub_images_dir.is_dir() and sub_labels_dir.is_dir():
            processed_subdirs += 1
            print(f"\nProcessing valid subfolder: {sub_dir_name}")

            # --- 4a. Find Class Names (if not already found/forced) ---
            if class_names is None: # Only look for YAML if we don't have class names yet
                if sub_yaml_path.is_file():
                    print(f"  Found potential data.yaml: {sub_yaml_path}")
                    current_sub_classes = read_and_process_yaml(sub_yaml_path)
                    if current_sub_classes:
                        class_names = current_sub_classes
                        found_yaml_source = sub_yaml_path
                        print(f"  Using class names from '{found_yaml_source}' for the combined dataset.")
                    else:
                         print(f"  Warning: Failed to read valid class names from {sub_yaml_path}. Will check next subfolder.")
                else:
                     print(f"  Info: No 'data.yaml' found in this subfolder ({sub_dir_name}).")


            # --- 4b. Collect Image/Label Pairs from this subfolder ---
            subfolder_items = collect_image_label_pairs(sub_images_dir, sub_labels_dir, sub_dir_name)
            if subfolder_items:
                all_items.extend(subfolder_items)
            # else: # Already printed info/warnings inside the function
            #     print(f"  No valid image/label pairs collected from {sub_dir_name}.")

        else:
            print(f"\nSkipping '{sub_dir_name}': Missing required 'images/train' or 'labels/train' directory.")

    print("-" * 50)
    print(f"Finished scanning subfolders. Processed {processed_subdirs} valid subdirectories.")

    # --- 5. Final Checks ---
    if class_names is None:
        print("\nERROR: Could not determine class names. ")
        if not forced_yaml_path:
            print("  No 'data.yaml' with valid 'names' found in any processed subfolder.")
            print("  Consider placing a valid 'data.yaml' in one of the subfolders or use the --force-yaml argument.")
        else:
             print(f"  Failed to load class names from the specified --force-yaml file: {forced_yaml_path}")
        sys.exit(1)

    if not all_items:
        print("\nERROR: No valid image/label pairs were collected from any subfolder. Cannot create dataset.")
        sys.exit(1)

    print(f"\nTotal image/label pairs collected across all subfolders: {len(all_items)}")
    print(f"Using {len(class_names)} class names defined by: {found_yaml_source}")


    # --- 6. Shuffle and Split Combined Data ---
    print(f"\nShuffling {len(all_items)} items with seed {random_seed}...")
    random.seed(random_seed)
    random.shuffle(all_items)

    split_idx = int(len(all_items) * train_ratio)
    train_items = all_items[:split_idx]
    valid_items = all_items[split_idx:]

    print(f"Splitting combined data:")
    print(f"  Train set size: {len(train_items)}")
    print(f"  Validation set size: {len(valid_items)}")

    # --- 7. Create Output Directories ---
    train_img_dir = output_dir / 'train' / 'images'
    train_lbl_dir = output_dir / 'train' / 'labels'
    valid_img_dir = output_dir / 'valid' / 'images'
    valid_lbl_dir = output_dir / 'valid' / 'labels'

    try:
        # Create the main output dir first, then subdirs handled by save_split_files
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"\nEnsured output directory exists: {output_dir}")
    except OSError as e:
        print(f"ERROR: Could not create output directory '{output_dir}': {e}")
        sys.exit(1)

    # --- 8. Save Split Files ---
    print("\nSaving training files...")
    train_processed, train_errors = save_split_files(train_items, train_img_dir, train_lbl_dir)

    print("\nSaving validation files...")
    valid_processed, valid_errors = save_split_files(valid_items, valid_img_dir, valid_lbl_dir)

    total_processed = train_processed + valid_processed
    total_errors = train_errors + valid_errors

    if total_processed == 0 and total_errors == 0 and len(all_items) > 0:
        print("\nWARNING: No files were saved. Check write permissions or potential overwrite issues.")
    elif total_errors > 0:
        print(f"\nWARNING: {total_errors} errors occurred during file saving.")

    # --- 9. Generate Final data.yaml ---
    print("\nGenerating final data.yaml...")

    final_yaml_data = {
        'path': str(output_dir.resolve()),
        # Use relative paths for train/val within the YAML for portability
        'train': str(Path('train') / 'images'),
        'val': str(Path('valid') / 'images'),
        'nc': len(class_names),
        'names': class_names, # Class names derived earlier
        'kpt_shape': kpt_shape_value  # From args
    }

    final_yaml_path = output_dir / 'data.yaml'
    try:
        with open(final_yaml_path, 'w', encoding='utf-8') as f:
            yaml.dump(final_yaml_data, f, default_flow_style=None, sort_keys=False, allow_unicode=True)
        print(f"  Successfully generated {final_yaml_path}")
    except Exception as e:
        print(f"  ERROR generating {final_yaml_path}: {e}")

    # --- 10. Final Summary ---
    print("\n" + "=" * 50)
    print("      Multi-Dataset Processing Complete! ")
    print("=" * 50)
    print(f"Output directory: {output_dir}")
    print(f"Total file pairs collected: {len(all_items)}")
    print(f"Total file pairs saved: {total_processed} (Train: {train_processed}, Valid: {valid_processed})")
    if total_errors > 0: print(f"Total file pairs failed to save: {total_errors}")
    print(f"Class names source: {found_yaml_source}")
    print(f"Final classes ({final_yaml_data['nc']}): {final_yaml_data['names']}")
    print(f"Keypoint Shape: {final_yaml_data['kpt_shape']}")
    print(f"Check '{final_yaml_path.name}' for final dataset configuration.")
    print("=" * 50)


if __name__ == "__main__":
    main()


