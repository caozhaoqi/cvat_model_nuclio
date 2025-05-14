# -*- coding: utf-8 -*-
"""
Time:     2025/5/14 13:48
Author:   ZhaoQi Cao(Clara)
Version:  V 1.0
File:     action_excel_json.py
date:     2025/5/14.py
Describe: Write during the python at Tianjin
GitHub link: https://github.com/caozhaoqi
Blog link: https://caozhaoqi.github.io
WeChat Official Account: 码间拾遗（Code Snippets）
Power by macOS on Mac mini m4(2024)
"""
import pandas as pd
import json
import os
import logging
import re

# --- Configuration ---
EXCEL_FILE_PATH = 'your_excel_file.xlsx'  # <<<<<<< UPDATE THIS
OUTPUT_JSON_DIR = 'output_json_files'  # <<<<<<< Directory to save JSON files
LOG_FILE = 'excel_to_json_converter.log'

# Define the columns as they appear in your Excel file
# It's good practice to list them explicitly to ensure order and handle missing ones if necessary
COLUMNS = [
    '序号', '视频名', '分辨率', '画面质量', '速度',
    '画面中人物/物体是否被截断', '人物性别', '姿态', '一级分类',
    '二级分类', '年龄分组', '视频内容描述', '备注', '标注人'
]


# --- Logger Setup ---
def setup_logger():
    logger = logging.getLogger('ExcelToJsonConverter')
    logger.setLevel(logging.INFO)

    # File Handler
    fh = logging.FileHandler(LOG_FILE, encoding='utf-8')
    fh.setLevel(logging.INFO)

    # Console Handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)

    # Formatter
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


logger = setup_logger()


# --- Helper Function ---
def sanitize_filename(filename):
    """
    Removes or replaces characters that are invalid in filenames.
    """
    if not isinstance(filename, str):
        filename = str(filename)
    # Remove characters that are definitely problematic on most OS
    filename = re.sub(r'[\\/*?:"<>|]', "", filename)
    # Replace other common separators or long spaces with a single underscore
    filename = re.sub(r'[\s\.\(\)\[\]]+', '_', filename)
    # Remove leading/trailing underscores
    filename = filename.strip('_')
    if not filename:  # If filename becomes empty after sanitization
        filename = "unnamed_video"
    return filename


# --- Main Processing Function ---
def process_excel_to_json(excel_path, output_dir):
    logger.info(f"Starting processing of Excel file: {excel_path}")
    logger.info(f"JSON files will be saved to: {output_dir}")

    if not os.path.exists(excel_path):
        logger.error(f"Excel file not found at: {excel_path}")
        return

    os.makedirs(output_dir, exist_ok=True)
    logger.info(f"Ensured output directory exists: {output_dir}")

    try:
        df = pd.read_excel(excel_path, dtype=str)  # Read all as string initially to preserve formatting
        logger.info(f"Successfully read Excel file. Found {len(df)} rows.")
    except Exception as e:
        logger.error(f"Error reading Excel file: {e}")
        return

    processed_count = 0
    error_count = 0

    for index, row in df.iterrows():
        row_number = index + 2  # Excel rows are 1-indexed, and header is row 1
        logger.info(f"Processing row {row_number}...")

        try:
            # Check if '视频名' column exists and has a value
            if '视频名' not in row or pd.isna(row['视频名']) or str(row['视频名']).strip() == "":
                logger.warning(f"Row {row_number}: '视频名' is missing or empty. Skipping this row.")
                error_count += 1
                continue

            video_name = str(row['视频名'])
            json_data = {}

            for col_name in COLUMNS:
                if col_name in row and not pd.isna(row[col_name]):
                    json_data[col_name] = str(row[col_name])  # Ensure all values are strings for consistency
                else:
                    json_data[col_name] = None  # Or "" if you prefer empty string for missing values
                    logger.debug(
                        f"Row {row_number}, Video '{video_name}': Column '{col_name}' is missing or NaN. Setting to None.")

            # Ensure all defined COLUMNS are present in json_data, even if value is None
            for col_name in COLUMNS:
                if col_name not in json_data:
                    json_data[col_name] = None

            sanitized_video_name = sanitize_filename(video_name)
            output_filename = os.path.join(output_dir, f"{sanitized_video_name}.json")

            with open(output_filename, 'w', encoding='utf-8') as json_file:
                json.dump(json_data, json_file, ensure_ascii=False, indent=4)

            logger.info(f"Row {row_number}: Successfully created JSON for '{video_name}' -> {output_filename}")
            processed_count += 1

        except Exception as e:
            logger.error(
                f"Row {row_number}: Error processing video '{video_name if 'video_name' in locals() else 'N/A'}': {e}")
            error_count += 1

    logger.info("--- Processing Summary ---")
    logger.info(f"Total rows in Excel: {len(df)}")
    logger.info(f"Successfully processed and created JSON files: {processed_count}")
    logger.info(f"Rows with errors or skipped: {error_count}")
    logger.info("Processing complete.")


if __name__ == "__main__":
    # --- IMPORTANT: Update EXCEL_FILE_PATH before running! ---
    # Example: EXCEL_FILE_PATH = '/path/to/your/data.xlsx'
    #          OUTPUT_JSON_DIR = '/path/to/your/json_output'

    if EXCEL_FILE_PATH == 'your_excel_file.xlsx':
        logger.warning(
            "Please update the 'EXCEL_FILE_PATH' variable in the script with the actual path to your Excel file.")
    else:
        process_excel_to_json(EXCEL_FILE_PATH, OUTPUT_JSON_DIR)