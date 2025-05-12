# -*- coding: utf-8 -*-
"""
Time:     2025/5/8 16:49
Author:   ZhaoQi Cao(czq)
Version:  V 1.1 (JSON Output Only)
File:     action_xml_to_json.py (New suggested name)
date:     2025/5/9.py
Describe: Parses CVAT XML and outputs annotations to JSON.
GitHub link: https://github.com/caozhaoqi
Blog link: https://caozhaoqi.github.io
WeChat Official Account: 码间拾遗（Code Snippets）
Power by macOS on Mac mini m4(2024)
"""
import xml.etree.ElementTree as ET
import os
import argparse
from tqdm import tqdm  # Can be removed if no per-file progress is needed
from pathlib import Path
import json
import traceback

# --- Configuration ---
DEFAULT_INPUT_DIR = '/Volumes/shared/数据标注/动作标签标注-0508/表情/单人/单人复杂动作-03'
DEFAULT_OUTPUT_DIR = "/Volumes/shared/数据标注/动作标签标注-0508/表情/单人/单人复杂动作-03"  # Changed default output dir name

XML_EXTENSION = '.xml'
# VIDEO_EXTENSIONS are not strictly needed if we only pair XML with video names for output naming
VIDEO_EXTENSIONS = ('.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv')


# --- Helper Functions ---

def parse_cvat_xml(xml_file_path):
    """Parses CVAT XML and extracts all annotations."""
    try:
        tree = ET.parse(xml_file_path)
        root = tree.getroot()
    except ET.ParseError as e:
        print(f"Error parsing XML file '{xml_file_path}': {e}")
        return None
    except FileNotFoundError:
        print(f"Error: XML file not found at '{xml_file_path}'")
        return None

    annotations = {}
    task_info = {
        "source_xml": str(xml_file_path.name),
        "size": None,  # Placeholder for image/video size if available in XML meta
        "mode": None,  # Placeholder
        "labels": []  # Placeholder for label list
    }

    # Attempt to get some metadata from the <meta><task> section if it exists
    meta_task = root.find('./meta/task')
    if meta_task is not None:
        size_element = meta_task.find('size')
        if size_element is not None:
            task_info["size"] = int(
                size_element.text) if size_element.text and size_element.text.isdigit() else size_element.text

        mode_element = meta_task.find('mode')
        if mode_element is not None:
            task_info["mode"] = mode_element.text

        labels_meta = meta_task.find('labels')
        if labels_meta is not None:
            for label_meta in labels_meta.findall('label'):
                label_name = label_meta.find('name')
                if label_name is not None:
                    task_info["labels"].append(label_name.text)

    # Store annotations per frame
    frames_data = {}

    for track in root.findall('.//track'):
        track_id = track.get('id')
        label = track.get('label')

        for box in track.findall('./box'):
            try:
                frame_id_str = box.get('frame')
                if frame_id_str is None: continue  # Skip if frame ID is missing
                frame_id = int(frame_id_str)

                outside = box.get('outside') == '1'
                # Depending on your needs, you might want to include 'outside' boxes or filter them
                # if outside: continue

                xtl_str, ytl_str, xbr_str, ybr_str = box.get('xtl'), box.get('ytl'), box.get('xbr'), box.get('ybr')
                if None in [xtl_str, ytl_str, xbr_str, ybr_str]: continue

                xtl, ytl, xbr, ybr = float(xtl_str), float(ytl_str), float(xbr_str), float(ybr_str)

                keyframe = box.get('keyframe') == '1'

                all_attributes = {}
                for attr in box.findall('./attribute'):
                    attr_name = attr.get('name')
                    attr_value = attr.text if attr.text is not None else ""
                    if attr_name:
                        all_attributes[attr_name] = attr_value

                annotation_data = {
                    'track_id': track_id,
                    'label': label,
                    'xtl': xtl,
                    'ytl': ytl,
                    'xbr': xbr,
                    'ybr': ybr,
                    'outside': outside,  # Include outside status
                    'keyframe': keyframe,
                    'attributes': all_attributes,
                }

                if frame_id not in frames_data:
                    frames_data[frame_id] = []
                frames_data[frame_id].append(annotation_data)
            except (ValueError, TypeError, AttributeError) as e:
                print(
                    f"Warning: Skipping box in track {track_id} at frame '{frame_id_str}' due to parsing error: {e}. Box attrs: {box.attrib}")
                continue

    # Structure the final JSON
    output_data = {
        "task_info": task_info,
        "frames": frames_data  # keys are frame numbers (int), values are lists of annotations
    }
    return output_data


# --- Function to process a single XML file and output JSON ---
def process_xml_to_json(xml_file_path, video_file_path, output_dir_path):  # video_file_path is for naming convention
    """Parses XML and saves annotations to a JSON file."""
    print("-" * 30)
    print(f"Processing XML for JSON output:")
    print(f"  XML:   {xml_file_path}")
    if video_file_path:  # If a corresponding video file was found for naming
        base_name = Path(video_file_path).stem
        print(f"  (Associated video for naming: {video_file_path.name})")
    else:  # If only XML was found (e.g., no video in dir or different pairing logic)
        base_name = Path(xml_file_path).stem
        print(f"  (No associated video found, using XML name for output: {xml_file_path.name})")

    output_json_filename = f"{base_name}_annotations.json"
    output_json_file_path = output_dir_path / output_json_filename

    parsed_annotations = parse_cvat_xml(xml_file_path)  # Call the modified parser
    if parsed_annotations is None:
        print(f"Skipping JSON output for '{xml_file_path.name}' due to XML parsing error.")
        return False

    # --- Save annotations to JSON file ---
    try:
        output_dir_path.mkdir(parents=True, exist_ok=True)  # Ensure output directory exists
        with open(output_json_file_path, 'w', encoding='utf-8') as f_json:
            json.dump(parsed_annotations, f_json, ensure_ascii=False, indent=4)
        print(f"Annotations saved to JSON: {output_json_file_path}")
        return True
    except IOError as e:
        print(f"Error: Could not write JSON file to '{output_json_file_path}': {e}")
    except TypeError as e:
        print(f"Error: Could not serialize annotations to JSON (TypeError): {e}")
        print("This might happen if annotations contain non-serializable data types.")
    except Exception as e:
        print(f"An unexpected error occurred while writing JSON for {xml_file_path.name}: {e}")
        traceback.print_exc()
    return False


# --- Main Execution Logic ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Parses CVAT XML files and outputs annotations to JSON format.",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--input-dir", default=os.getenv("ANNOTATION_INPUT_DIR", DEFAULT_INPUT_DIR),
                        help=f"Directory containing XML files or subdirectories with XML/video pairs.\n(default: {DEFAULT_INPUT_DIR})")
    parser.add_argument("--output-dir", default=os.getenv("JSON_OUTPUT_DIR", DEFAULT_OUTPUT_DIR),
                        help=f"Directory to save the output JSON files.\n(default: {DEFAULT_OUTPUT_DIR})")
    parser.add_argument("--recursive", action='store_true',
                        help="Search for XML files recursively in subdirectories.")
    # parser.add_argument("--debug", action='store_true', # Optional for more verbose parsing logs
    #                     help="Enable detailed print statements during parsing.")

    args = parser.parse_args()

    input_root_dir = Path(args.input_dir)
    output_root_dir = Path(args.output_dir)

    if not input_root_dir.is_dir():
        print(f"Error: Input directory not found or not a directory: '{input_root_dir}'")
        exit(1)

    try:
        output_root_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        print(f"Error: Could not create output directory '{output_root_dir}': {e}")
        exit(1)

    print(f"Scanning {'recursively in' if args.recursive else 'in'} directory: '{input_root_dir}' for XML files...")

    # Find XML files and optionally associated video files (for naming convention)
    # The pairing logic here is to find an XML and a video in the same directory.
    # If only XML is needed, this can be simplified.
    files_to_process = []  # List of tuples (xml_path, video_path_or_None)

    dirs_to_scan = []
    if args.recursive:
        for root_str, dirs_list, files_list in os.walk(input_root_dir):
            current_scan_path = Path(root_str)
            if output_root_dir.resolve() in current_scan_path.resolve().parents or \
                    output_root_dir.resolve() == current_scan_path.resolve():
                dirs_list[:] = [d for d in dirs_list if (current_scan_path / d).resolve() != output_root_dir.resolve()]
                if current_scan_path.resolve() == output_root_dir.resolve():
                    continue
            dirs_to_scan.append(current_scan_path)
    else:
        dirs_to_scan.append(input_root_dir)

    skipped_dirs_info = {}
    unique_dirs_to_scan = sorted(list(set(dirs_to_scan)))

    for current_dir in unique_dirs_to_scan:
        xml_files_in_dir = []
        video_files_in_dir = []  # Still find videos for naming convention

        if not args.recursive and current_dir.resolve() == output_root_dir.resolve():
            if current_dir not in skipped_dirs_info:
                skipped_dirs_info[current_dir] = "Output directory (non-recursive scan)"
            continue

        try:
            items = list(current_dir.iterdir())
        except OSError as e:
            if current_dir not in skipped_dirs_info:
                skipped_dirs_info[current_dir] = f"Access error: {e}"
            continue

        for item in items:
            if item.name.startswith('.'): continue
            if item.is_file():
                if item.suffix.lower() == XML_EXTENSION:
                    xml_files_in_dir.append(item)
                elif item.suffix.lower() in VIDEO_EXTENSIONS:  # Still look for videos for naming
                    video_files_in_dir.append(item)

        # Logic: If one XML and one Video, pair them.
        # If one XML and NO Video, process XML with its own name.
        # If multiple XMLs, process each with its own name (or pair with video if only one video).
        if len(xml_files_in_dir) == 1 and len(video_files_in_dir) == 1:
            files_to_process.append((xml_files_in_dir[0], video_files_in_dir[0]))
            print(
                f"Found pair in {current_dir.relative_to(input_root_dir) if current_dir != input_root_dir else '.'}: {xml_files_in_dir[0].name} | {video_files_in_dir[0].name}")
        elif len(xml_files_in_dir) == 1 and not video_files_in_dir:
            files_to_process.append((xml_files_in_dir[0], None))  # XML only, no associated video for naming
            print(
                f"Found XML in {current_dir.relative_to(input_root_dir) if current_dir != input_root_dir else '.'}: {xml_files_in_dir[0].name} (no video for naming)")
        elif len(xml_files_in_dir) > 1:  # Multiple XMLs
            for xml_f in xml_files_in_dir:
                # Try to find a video with the same base name, or just use XML name
                potential_video_name = xml_f.stem
                found_matching_video = None
                for vid_f in video_files_in_dir:
                    if vid_f.stem == potential_video_name:
                        found_matching_video = vid_f
                        break
                files_to_process.append((xml_f, found_matching_video))
                status = f"(paired with {found_matching_video.name})" if found_matching_video else "(no matching video for naming)"
                print(
                    f"Found XML in {current_dir.relative_to(input_root_dir) if current_dir != input_root_dir else '.'}: {xml_f.name} {status}")
        elif len(xml_files_in_dir) == 0 and (len(video_files_in_dir) > 0):  # Only videos, no XML
            if current_dir not in skipped_dirs_info:
                skipped_dirs_info[current_dir] = f"Found {len(video_files_in_dir)} video(s) but no XML files."

    print("-" * 30)
    print(f"Scan complete. Found {len(files_to_process)} XML file(s) to process for JSON output.")
    if skipped_dirs_info:
        print(
            f"Skipped {len(skipped_dirs_info)} directories that did not conform to expected pairing or had access errors.")
    print("-" * 30)

    if not files_to_process:
        print("No XML files found to process. Exiting.")
        exit(0)

    successful_json_count = 0
    failed_json_count = 0

    # Using tqdm for overall progress of XML files
    overall_progress = tqdm(total=len(files_to_process), unit="file", desc="Processing XML to JSON")

    for xml_path, video_path_for_naming in files_to_process:
        try:
            relative_path_from_input_root = Path(".")
            try:
                relative_path_from_input_root = xml_path.parent.relative_to(input_root_dir)
            except ValueError:
                relative_path_from_input_root = Path(xml_path.parent.name)

            current_output_json_dir = output_root_dir / relative_path_from_input_root
            # No need to mkdir here, process_xml_to_json will do it.

            success = process_xml_to_json(
                xml_path,
                video_path_for_naming,  # Pass this for naming convention
                current_output_json_dir
            )

            if success:
                successful_json_count += 1
            else:
                failed_json_count += 1
        except Exception as e:
            print(f"\n!!! Critical error processing XML {xml_path.name} for JSON output !!!")
            traceback.print_exc()
            failed_json_count += 1
        finally:
            overall_progress.update(1)

    overall_progress.close()

    print("=" * 30)
    print("JSON Output Summary:")
    print(f"  Successfully processed XML files to JSON: {successful_json_count}")
    print(f"  Failed JSON outputs: {failed_json_count}")
    print(f"  JSON files saved in subdirectories under: '{output_root_dir.resolve()}'")
    print("=" * 30)