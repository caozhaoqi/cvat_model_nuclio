# -*- coding: utf-8 -*-
"""
Time:     2025/5/8 16:49
Author:   ZhaoQi Cao(czq)
Version:  V 1.2 (JSON Output Only, Improved Scanning & Logging)
File:     action_xml_to_json.py
date:     2025/5/12.py # Updated date
Describe: Parses CVAT XML and outputs annotations to JSON, with improved file scanning and logging.
GitHub link: https://github.com/caozhaoqi
Blog link: https://caozhaoqi.github.io
WeChat Official Account: 码间拾遗（Code Snippets）
Power by macOS on Mac mini m4(2024)
"""
import sys
import xml.etree.ElementTree as ET
import os
import argparse
from tqdm import tqdm
from pathlib import Path
import json
import traceback
import logging  # Import logging

# --- Logging Setup ---
# (It's better to configure logging once at the top level of your application)
# For this script, we'll configure it directly.
LOG_DIR = Path("./logs_xml_to_json")  # Separate log directory
LOG_FILE_NAME = "xml_to_json_process.log"
LOG_DIR.mkdir(parents=True, exist_ok=True)
log_file_path = LOG_DIR / LOG_FILE_NAME

logger = logging.getLogger("XML_TO_JSON_PROCESSOR")  # Specific logger name
logger.setLevel(logging.DEBUG)  # Set to DEBUG to capture more details

# Clear existing handlers to avoid duplicate logs if script is re-run in some environments
if logger.hasHandlers():
    logger.handlers.clear()

# File Handler
file_handler = logging.FileHandler(log_file_path, mode='a', encoding='utf-8')
file_handler.setLevel(logging.DEBUG)
file_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
file_handler.setFormatter(file_formatter)
logger.addHandler(file_handler)

# Console Handler
stream_handler = logging.StreamHandler()
stream_handler.setLevel(logging.INFO)  # Console shows INFO and above
stream_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
stream_handler.setFormatter(stream_formatter)
logger.addHandler(stream_handler)

# --- Configuration ---
DEFAULT_INPUT_DIR = '/Volumes/shared/数据标注/动作标签标注-0508/交通工具/交通工具-13'  # Keep your default
DEFAULT_OUTPUT_DIR = "/Volumes/shared/数据标注/动作标签标注-0508/交通工具/交通工具-13"  # Suggest a distinct output default

XML_EXTENSION = '.xml'
# VIDEO_EXTENSIONS are used for a more robust naming convention if a video exists.
VIDEO_EXTENSIONS = ('.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.mpg', '.mpeg', '.ts')


# --- Helper Functions ---
def parse_cvat_xml(xml_file_path: Path):
    """Parses CVAT XML and extracts all annotations."""
    logger.debug(f"Attempting to parse XML: {xml_file_path}")
    try:
        tree = ET.parse(str(xml_file_path))  # ET.parse expects a string path
        root = tree.getroot()
    except ET.ParseError as e:
        logger.error(f"Error parsing XML file '{xml_file_path}': {e}")
        return None
    except FileNotFoundError:
        logger.error(f"Error: XML file not found at '{xml_file_path}'")
        return None
    except Exception as e:
        logger.error(f"Unexpected error opening/parsing XML file '{xml_file_path}': {e}", exc_info=True)
        return None

    task_info = {
        "source_xml": xml_file_path.name,
        "original_xml_path": str(xml_file_path.resolve()),  # Store full original path
        "size": None,
        "mode": None,
        "labels": []
    }

    meta_task = root.find('./meta/task')
    if meta_task is not None:
        size_element = meta_task.find('size')
        if size_element is not None and size_element.text:
            try:
                task_info["size"] = int(size_element.text)
            except ValueError:
                task_info["size"] = size_element.text  # Store as text if not int
                logger.debug(f"Meta task size for {xml_file_path.name} is not an integer: {size_element.text}")

        mode_element = meta_task.find('mode')
        if mode_element is not None:
            task_info["mode"] = mode_element.text

        labels_meta = meta_task.find('labels')
        if labels_meta is not None:
            for label_meta in labels_meta.findall('label'):
                label_name_element = label_meta.find('name')
                if label_name_element is not None and label_name_element.text:
                    task_info["labels"].append(label_name_element.text)
    else:
        logger.debug(f"No <meta><task> section found in {xml_file_path.name}")

    frames_data = {}
    tracks_processed = 0
    boxes_processed = 0

    for track in root.findall('.//track'):
        tracks_processed += 1
        track_id = track.get('id')
        label = track.get('label')
        group_id = track.get('group_id')  # CVAT for tracks sometimes has group_id

        for box_element_type in ['./box', './polygon', './polyline', './points', './cuboid',
                                 './mask']:  # Support more shapes
            for element in track.findall(box_element_type):
                boxes_processed += 1
                try:
                    frame_id_str = element.get('frame')
                    if frame_id_str is None:
                        logger.warning(
                            f"Skipping element in track {track_id} due to missing frame ID. Element: {ET.tostring(element, encoding='unicode')[:100]}")
                        continue
                    frame_id = int(frame_id_str)

                    outside_str = element.get('outside', '0')  # Default to '0' if not present
                    outside = outside_str == '1'
                    keyframe_str = element.get('keyframe', '0')  # Default to '0'
                    keyframe = keyframe_str == '1'

                    annotation_data = {
                        'track_id': track_id,
                        'label': label,
                        'type': box_element_type.strip('./'),  # Store the type of annotation
                        'outside': outside,
                        'keyframe': keyframe,
                        'attributes': {},
                    }
                    if group_id:  # Add group_id if present
                        annotation_data['group_id'] = group_id

                    # Shape specific attributes
                    if box_element_type == './box':
                        xtl_str, ytl_str, xbr_str, ybr_str = element.get('xtl'), element.get('ytl'), element.get(
                            'xbr'), element.get('ybr')
                        if None in [xtl_str, ytl_str, xbr_str, ybr_str]:
                            logger.warning(
                                f"Skipping box in track {track_id} at frame {frame_id} due to missing coordinates.")
                            continue
                        annotation_data.update({
                            'xtl': float(xtl_str), 'ytl': float(ytl_str),
                            'xbr': float(xbr_str), 'ybr': float(ybr_str)
                        })
                    elif element.get('points'):  # For polygon, polyline, points
                        annotation_data['points'] = element.get('points')
                    # Add more shape-specific parsing if needed (e.g., cuboid's xtl1, ytl1, ... zbr2)

                    for attr in element.findall('./attribute'):
                        attr_name = attr.get('name')
                        attr_value = attr.text if attr.text is not None else ""
                        if attr_name:
                            annotation_data['attributes'][attr_name] = attr_value

                    if frame_id not in frames_data:
                        frames_data[frame_id] = []
                    frames_data[frame_id].append(annotation_data)
                except (ValueError, TypeError, AttributeError) as e:
                    logger.warning(
                        f"Skipping an annotation element in track {track_id} at frame '{frame_id_str}' due to parsing error: {e}. Element attrs: {element.attrib}")
                    continue

    logger.debug(f"Parsed {tracks_processed} tracks and {boxes_processed} annotation elements for {xml_file_path.name}")
    output_data = {
        "task_info": task_info,
        "frames": frames_data
    }
    return output_data


def process_xml_to_json(xml_file_path: Path, output_dir_path: Path, input_root_dir_for_relative_path: Path):
    """Parses XML, creates corresponding output subdirectories, and saves annotations to a JSON file."""
    logger.info("-" * 30)
    logger.info(f"Processing XML for JSON output: {xml_file_path}")

    # Determine output subdirectory structure based on XML's relative path from input_root_dir
    try:
        relative_xml_dir = xml_file_path.parent.relative_to(input_root_dir_for_relative_path)
        current_output_dir = output_dir_path / relative_xml_dir
    except ValueError:  # Happens if xml_file_path is not under input_root_dir (e.g. xml_file_path == input_root_dir)
        current_output_dir = output_dir_path

    base_name_for_json = xml_file_path.stem  # Use XML stem for JSON filename
    output_json_filename = f"{base_name_for_json}_annotations.json"
    output_json_file_path = current_output_dir / output_json_filename

    parsed_annotations = parse_cvat_xml(xml_file_path)
    if parsed_annotations is None:
        logger.error(f"Skipping JSON output for '{xml_file_path.name}' due to XML parsing error.")
        return False

    try:
        current_output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_json_file_path, 'w', encoding='utf-8') as f_json:
            json.dump(parsed_annotations, f_json, ensure_ascii=False, indent=4)
        logger.info(f"Annotations saved to JSON: {output_json_file_path}")
        return True
    except IOError as e:
        logger.error(f"Error: Could not write JSON file to '{output_json_file_path}': {e}")
    except TypeError as e:
        logger.error(f"Error: Could not serialize annotations to JSON (TypeError) for '{xml_file_path.name}': {e}",
                     exc_info=True)
    except Exception as e:
        logger.error(f"An unexpected error occurred while writing JSON for {xml_file_path.name}: {e}", exc_info=True)
    return False


# --- Main Execution Logic ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Parses CVAT XML files from an input directory (and its subdirectories if --recursive is used) "
                    "and outputs annotations to JSON format, maintaining the relative directory structure.",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--input_dir", default=os.getenv("ANNOTATION_INPUT_DIR", DEFAULT_INPUT_DIR),
                        help=f"Directory containing XML files.\n(default: {DEFAULT_INPUT_DIR})")
    parser.add_argument("--output_dir", default=os.getenv("JSON_OUTPUT_DIR", DEFAULT_OUTPUT_DIR),
                        help=f"Directory to save the output JSON files.\n(default: {DEFAULT_OUTPUT_DIR})")
    parser.add_argument("--recursive", action='store_true',
                        help="Search for XML files recursively in subdirectories of --input-dir.")

    args = parser.parse_args()

    input_root_dir = Path(args.input_dir).resolve()  # Resolve to absolute path
    output_root_dir = Path(args.output_dir).resolve()

    logger.info(f"XML to JSON Processor Started.")
    logger.info(f"Input Directory: {input_root_dir}")
    logger.info(f"Output Directory: {output_root_dir}")
    logger.info(f"Recursive Scan: {args.recursive}")

    if not input_root_dir.is_dir():
        logger.critical(f"Error: Input directory not found or not a directory: '{input_root_dir}'")
        sys.exit(1)

    try:
        output_root_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Ensured output directory exists: {output_root_dir}")
    except OSError as e:
        logger.critical(f"Error: Could not create output directory '{output_root_dir}': {e}")
        sys.exit(1)

    xml_files_to_process = []
    if args.recursive:
        logger.info(f"Scanning recursively in '{input_root_dir}' for XML files...")
        for xml_file in input_root_dir.rglob(f"*{XML_EXTENSION}"):  # rglob is recursive
            if xml_file.is_file():
                # Avoid processing files that might be in the output directory if it's a subpath of input
                try:
                    if output_root_dir in xml_file.parents or output_root_dir == xml_file.parent:
                        logger.debug(f"Skipping XML file in output directory: {xml_file}")
                        continue
                except ValueError:  # if paths are on different drives on Windows
                    pass
                xml_files_to_process.append(xml_file)
    else:
        logger.info(f"Scanning non-recursively in '{input_root_dir}' for XML files...")
        for xml_file in input_root_dir.glob(f"*{XML_EXTENSION}"):  # glob is non-recursive
            if xml_file.is_file():
                # Avoid processing files that might be in the output directory
                try:
                    if output_root_dir == xml_file.parent:  # only check immediate parent for non-recursive
                        logger.debug(f"Skipping XML file in output directory: {xml_file}")
                        continue
                except ValueError:
                    pass
                xml_files_to_process.append(xml_file)

    logger.info("-" * 30)
    if not xml_files_to_process:
        logger.info("No XML files found to process. Exiting.")
        sys.exit(0)

    logger.info(f"Found {len(xml_files_to_process)} XML file(s) to process for JSON output.")
    logger.info("-" * 30)

    successful_json_count = 0
    failed_json_count = 0

    with tqdm(total=len(xml_files_to_process), unit="XML file", desc="Processing XML to JSON") as pbar:
        for xml_path in xml_files_to_process:
            try:
                success = process_xml_to_json(
                    xml_path,
                    output_root_dir,  # Pass the main output root
                    input_root_dir  # Pass the main input root for relative path calculation
                )
                if success:
                    successful_json_count += 1
                else:
                    failed_json_count += 1
            except Exception as e:
                logger.error(f"!!! Critical error processing XML {xml_path.name} for JSON output: {e}", exc_info=True)
                failed_json_count += 1
            finally:
                pbar.update(1)

    logger.info("=" * 30)
    logger.info("JSON Output Summary:")
    logger.info(f"  Successfully processed XML files to JSON: {successful_json_count}")
    logger.info(f"  Failed JSON outputs: {failed_json_count}")
    logger.info(f"  JSON files saved in subdirectories under: '{output_root_dir.resolve()}'")
    logger.info("=" * 30)
    logger.info("Script finished.")