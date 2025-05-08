# -*- coding: utf-8 -*-
"""
Time:     2025/5/8 16:49
Author:   ZhaoQi Cao(czq)
Version:  V 1.0
File:     action_xml_view.py 动作标签标注结果可视化
date:     2025/5/8.py
Describe: Write during the python at Tianjin
GitHub link: https://github.com/caozhaoqi
Blog link: https://caozhaoqi.github.io
WeChat Official Account: 码间拾遗（Code Snippets）
Power by macOS on Mac mini m4(2024)
"""
import cv2
import xml.etree.ElementTree as ET
import os
import argparse
from tqdm import tqdm
import random
from pathlib import Path
import numpy as np
import traceback  # For printing detailed error tracebacks

# --- Pillow Import ---
try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    print("错误：Pillow 库未安装。请运行 'pip install Pillow'")
    exit(1)

# --- Configuration ---
DEFAULT_INPUT_DIR = '/Users/zg/Downloads/动作标签标注样例 2'  # Example, will be overridden by CLI default
DEFAULT_OUTPUT_DIR = "./annotated_videos"

VIDEO_EXTENSIONS = ('.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv')
XML_EXTENSION = '.xml'

# --- Default Fallback Key Attributes to Display ---
# This list will be used if --display-attributes is not provided by the user.
DEFAULT_KEY_ATTRIBUTES_TO_DISPLAY = [
    "Body_Detail_Action",
    "Duration_State",
    "Body_Action",
    "Speed",
    "Facial_Expression",
    "Torso_Action",
    "Leg_Action_Right",
    "Head_Action",
    "Leg_Action_Left",
    "Foot_Action_Left / Foot_Action_Right", # Note: Spaces in attribute names are fine
    "Body_Posture",
    "occluded", # This is from <attribute name="occluded">
    "quality",
    "description",
    "age_group",
    "gender",
    "is_interacting",
    "Object_Interacted_With",
    "Force / Intensity", # Note: Spaces and slashes in attribute names
    "Interaction_State",
    "Pose_Orientation",
    "Hand_Action_Left / Hand_Action_Right",
    "Target_Object / Target_Person",
    "truncated" # This is from <attribute name="truncated">
]
# --- Font Path Configuration ---
# This is an example path, actual path will be taken from CLI or this default if CLI not specified.
DEFAULT_FONT_PATH_CHINESE = "/Users/zg/PycharmProjects/CVAT_model_nuclio/src/可视化/ZhouZiFangTi241010-TTF-2.ttf"

# Visualization settings (initial defaults for argparse, globals will be set from args)
BOX_THICKNESS = 2
TEXT_COLOR_PIL = (255, 255, 255, 255)  # Pillow RGBA White
TEXT_BG_COLOR_PIL = (0, 0, 0, 180)  # Pillow RGBA Black (semi-transparent)
INITIAL_DEFAULT_FONT_SIZE = 16
INITIAL_DEFAULT_MAX_ATTR_VALUE_LENGTH = 45
INITIAL_DEFAULT_LINE_SPACING = 4
INITIAL_DEFAULT_TEXT_PADDING = 3

# --- Global Font Object ---
FONT_TRUETYPE = None
# --- Globals to be set by argparse or fallback defaults ---
DISPLAY_ATTRIBUTES_LIST = []
FONT_SIZE = INITIAL_DEFAULT_FONT_SIZE
MAX_ATTR_VALUE_LENGTH = INITIAL_DEFAULT_MAX_ATTR_VALUE_LENGTH
LINE_SPACING = INITIAL_DEFAULT_LINE_SPACING
TEXT_PADDING = INITIAL_DEFAULT_TEXT_PADDING
FONT_PATH_ACTUAL = DEFAULT_FONT_PATH_CHINESE  # Will be updated by CLI if provided


# --- Helper Functions ---

def parse_cvat_xml(xml_file):
    """Parses CVAT XML, extracts all annotations and attributes."""
    try:
        tree = ET.parse(xml_file)
        root = tree.getroot()
    except ET.ParseError as e:
        print(f"Error parsing XML file '{xml_file}': {e}")
        return None
    except FileNotFoundError:
        print(f"Error: XML file not found at '{xml_file}'")
        return None

    annotations = {}
    for track in root.findall('.//track'):
        track_id = track.get('id')
        label = track.get('label')
        try:
            track_id_int_seed = int(track_id)
        except (ValueError, TypeError):
            track_id_int_seed = hash(str(track_id)) % (10 ** 9)

        for box in track.findall('./box'):
            try:
                frame_id = int(box.get('frame'))
                outside = box.get('outside') == '1'
                if outside: continue

                xtl_str, ytl_str, xbr_str, ybr_str = box.get('xtl'), box.get('ytl'), box.get('xbr'), box.get('ybr')
                if None in [xtl_str, ytl_str, xbr_str, ybr_str]: continue

                xtl, ytl, xbr, ybr = float(xtl_str), float(ytl_str), float(xbr_str), float(ybr_str)
                # occluded_attr_val = box.get('occluded') # Not directly used unless 'occluded_box_attr' is in DISPLAY_ATTRIBUTES_LIST
                keyframe = box.get('keyframe') == '1'

                all_attributes = {}
                for attr in box.findall('./attribute'):
                    attr_name = attr.get('name')
                    attr_value = attr.text if attr.text is not None else ""
                    if attr_name:
                        all_attributes[attr_name] = attr_value

                annotation_data = {
                    'track_id': track_id, 'track_id_seed': track_id_int_seed,
                    'label': label, 'xtl': xtl, 'ytl': ytl, 'xbr': xbr, 'ybr': ybr,
                    'keyframe': keyframe,
                    'attributes': all_attributes,
                }
                if frame_id not in annotations: annotations[frame_id] = []
                annotations[frame_id].append(annotation_data)
            except (ValueError, TypeError, AttributeError) as e:
                print(f"Warning: Skipping box in track {track_id} due to parsing error: {e}. Box attrs: {box.attrib}")
                continue
    return annotations


def generate_random_color(seed):
    random.seed(seed)
    return (random.randint(50, 255), random.randint(50, 255), random.randint(50, 255))


# --- Modified draw_annotations with Debugging ---
def draw_annotations(frame_bgr, frame_annotations, frame_idx=0, debug_mode=False, save_debug_images=False,
                     output_dir_path=Path("./debug_imgs")):
    """Draws bounding boxes (OpenCV) and configured text (Pillow) on a frame."""
    # Access globals that are set by argparse
    global FONT_TRUETYPE, TEXT_COLOR_PIL, TEXT_BG_COLOR_PIL
    global MAX_ATTR_VALUE_LENGTH, LINE_SPACING, TEXT_PADDING, DISPLAY_ATTRIBUTES_LIST, FONT_SIZE

    if not frame_annotations:
        return frame_bgr

    frame_with_boxes = frame_bgr.copy()
    # Draw boxes first
    for ann in frame_annotations:
        try:
            xtl, ytl, xbr, ybr = map(int, [ann['xtl'], ann['ytl'], ann['xbr'], ann['ybr']])
            track_id_seed = ann['track_id_seed']
            color = generate_random_color(track_id_seed)
            h_img, w_img = frame_with_boxes.shape[:2]
            xtl, ytl, xbr, ybr = max(0, xtl), max(0, ytl), min(w_img - 1, xbr), min(h_img - 1, ybr)
            if xbr <= xtl or ybr <= ytl: continue
            cv2.rectangle(frame_with_boxes, (xtl, ytl), (xbr, ybr), color, BOX_THICKNESS)
        except Exception as e:
            print(f"\nError drawing box for annotation: {ann}. Error: {e}")

    # --- Draw text using Pillow ---
    if FONT_TRUETYPE is None:
        if debug_mode: print(f"Frame {frame_idx}: Font not loaded, skipping text drawing.")
        return frame_with_boxes

    frame_rgba = cv2.cvtColor(frame_with_boxes, cv2.COLOR_BGR2RGBA)
    pil_image = Image.fromarray(frame_rgba)
    draw = ImageDraw.Draw(pil_image)

    for ann_idx, ann in enumerate(frame_annotations):
        if debug_mode: print(f"\n--- Frame {frame_idx}, Annotation {ann_idx + 1} (Track ID {ann.get('track_id')}) ---")
        try:
            xtl, ytl, xbr, ybr = map(int, [ann['xtl'], ann['ytl'], ann['xbr'], ann['ybr']])
            track_id = ann['track_id']
            label = ann['label'] if ann['label'] else "NoLabel"
            all_attrs_from_xml = ann.get('attributes', {})

            lines_to_draw = []
            lines_to_draw.append(f"ID:{track_id} {label}")

            attributes_to_iterate = []
            if "_ALL_" in DISPLAY_ATTRIBUTES_LIST:
                attributes_to_iterate = sorted(all_attrs_from_xml.keys())
            elif DISPLAY_ATTRIBUTES_LIST:
                attributes_to_iterate = DISPLAY_ATTRIBUTES_LIST

            for attr_name in attributes_to_iterate:
                if attr_name in all_attrs_from_xml:
                    value = all_attrs_from_xml[attr_name]
                    display_value = str(value)[:MAX_ATTR_VALUE_LENGTH] + (
                        '...' if len(str(value)) > MAX_ATTR_VALUE_LENGTH else '')
                    lines_to_draw.append(f"{attr_name}: {display_value}")
                elif attr_name != "_ALL_" and debug_mode:
                    print(f"  Attribute '{attr_name}' requested but not found in annotation for track ID {track_id}.")

            if len(lines_to_draw) <= 1 and not attributes_to_iterate:
                if debug_mode: print(
                    f"  No configured attributes to display for track ID {track_id}. Only ID/Label will be shown (if any).")
                if not lines_to_draw: continue  # Skip if even ID/Label somehow missing

            if debug_mode: print(f"Font object valid: {FONT_TRUETYPE is not None}")
            if debug_mode: print(f"Lines to draw: {lines_to_draw}")

            text_x = max(xtl + TEXT_PADDING, TEXT_PADDING)
            current_y_for_block_start = ytl - TEXT_PADDING

            total_text_height_for_block = 0
            line_heights_with_padding = []
            max_line_width = 0

            for line_idx_calc, line_calc in enumerate(lines_to_draw):
                current_line_width = 0
                current_line_render_height = FONT_SIZE
                current_line_block_height = FONT_SIZE + TEXT_PADDING

                if debug_mode: print(f"  Calculating size for line {line_idx_calc}: '{line_calc}'")

                if FONT_TRUETYPE is not None:
                    try:
                        text_bbox_calc = draw.textbbox((0, 0), line_calc, font=FONT_TRUETYPE)
                        current_line_width = text_bbox_calc[2] - text_bbox_calc[0]
                        current_line_render_height = text_bbox_calc[3] - text_bbox_calc[1]
                        current_line_block_height = current_line_render_height + TEXT_PADDING
                        if debug_mode:
                            print(
                                f"    Line '{line_calc}': bbox={text_bbox_calc}, w={current_line_width}, rendered_h={current_line_render_height}, final_block_h={current_line_block_height}")
                    except AttributeError as e_attr_calc:  # Should not happen if FONT_TRUETYPE is loaded
                        print(f"Warning (AttributeError) calculating text size for '{line_calc}': {e_attr_calc}.")
                        try:
                            current_line_width = FONT_TRUETYPE.getlength(line_calc) if FONT_TRUETYPE else 50
                        except:
                            current_line_width = 50
                        current_line_block_height = FONT_SIZE + TEXT_PADDING
                    except Exception as e_size_calc:
                        print(f"Warning (Other Exception) calculating text size for '{line_calc}': {e_size_calc}.")
                        traceback.print_exc()
                        try:
                            current_line_width = FONT_TRUETYPE.getlength(line_calc) if FONT_TRUETYPE else 50
                        except:
                            current_line_width = 50
                        current_line_block_height = FONT_SIZE + TEXT_PADDING
                else:  # FONT_TRUETYPE is None (should have been caught earlier)
                    if debug_mode: print(f"    Font not loaded, using default size for line: '{line_calc}'")
                    current_line_width = len(line_calc) * (FONT_SIZE // 2)
                    current_line_block_height = FONT_SIZE + TEXT_PADDING

                line_heights_with_padding.append(current_line_block_height)
                total_text_height_for_block += (current_line_block_height + LINE_SPACING)
                max_line_width = max(max_line_width, current_line_width)

            if lines_to_draw:
                total_text_height_for_block -= LINE_SPACING  # Remove last spacing

            if current_y_for_block_start - total_text_height_for_block < 0:
                current_y_for_block_start = ybr + TEXT_PADDING
                if current_y_for_block_start + total_text_height_for_block > pil_image.height:
                    current_y_for_block_start = ytl + TEXT_PADDING  # Fallback to top of box, may clip

            if debug_mode: print(
                f"Calculated Text Block Anchor X: {text_x}, Initial Y for block: {current_y_for_block_start}, Total Block Height: {total_text_height_for_block}")

            draw_y_current_line_block_starts = current_y_for_block_start
            for i_draw, line_draw in enumerate(lines_to_draw):
                line_block_height_from_calc = line_heights_with_padding[i_draw]
                line_actual_rendered_width = 0
                text_baseline_y_position = 0
                line_actual_rendered_width_fallback = max_line_width if max_line_width > 0 else len(line_draw) * (
                            FONT_SIZE // 2)
                line_render_bbox_top_fallback = -(FONT_SIZE * 0.8)  # Approx ascent

                if FONT_TRUETYPE is not None:
                    try:
                        line_render_bbox = draw.textbbox((0, 0), line_draw, font=FONT_TRUETYPE)
                        line_actual_rendered_width = line_render_bbox[2] - line_render_bbox[0]
                        text_baseline_y_position = draw_y_current_line_block_starts + (TEXT_PADDING / 2) - \
                                                   line_render_bbox[1]
                    except Exception as e_size_draw:
                        print(f"Warning: Error calculating text metrics (for drawing) for '{line_draw}': {e_size_draw}")
                        line_actual_rendered_width = line_actual_rendered_width_fallback
                        text_baseline_y_position = draw_y_current_line_block_starts + (
                                    TEXT_PADDING / 2) - line_render_bbox_top_fallback
                else:  # FONT_TRUETYPE is None
                    line_actual_rendered_width = line_actual_rendered_width_fallback
                    text_baseline_y_position = draw_y_current_line_block_starts + (
                                TEXT_PADDING / 2) - line_render_bbox_top_fallback

                bg_y0 = draw_y_current_line_block_starts
                bg_y1 = draw_y_current_line_block_starts + line_block_height_from_calc
                bg_rect_width = line_actual_rendered_width + TEXT_PADDING  # Padding on both sides of text

                draw.rectangle(
                    (text_x - TEXT_PADDING / 2, bg_y0, text_x - TEXT_PADDING / 2 + bg_rect_width, bg_y1),
                    fill=TEXT_BG_COLOR_PIL
                )
                draw.text((text_x, text_baseline_y_position), line_draw, font=FONT_TRUETYPE, fill=TEXT_COLOR_PIL)

                if debug_mode:
                    print(f"  Drawing line '{line_draw}' at text_xy=({text_x}, {text_baseline_y_position:.2f}), "
                          f"bg_y0={bg_y0}, bg_y1={bg_y1}, bg_w={bg_rect_width}")

                draw_y_current_line_block_starts = bg_y1 + LINE_SPACING
        except Exception as e:
            print(f"\nError drawing annotation text block for annotation: {ann}. Error: {e}")
            traceback.print_exc()

    if save_debug_images and frame_idx < 5:
        debug_img_dir = output_dir_path / "pillow_debug"
        try:
            debug_img_dir.mkdir(parents=True, exist_ok=True)
            debug_img_path = debug_img_dir / f"frame_{frame_idx:05d}_pillow.png"
            pil_image.save(debug_img_path)
            if debug_mode: print(f"Saved Pillow debug image: {debug_img_path}")
        except Exception as save_err:
            print(f"Error saving Pillow debug image: {save_err}")

    try:
        frame_final_bgr = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGBA2BGR)
    except Exception as e_conv:
        print(f"Error converting Pillow image back to OpenCV format: {e_conv}")
        return frame_with_boxes
    return frame_final_bgr


# --- Function to process a single video ---
def process_video(xml_file_path, video_file_path, output_dir_path, debug_mode=False, save_debug_images=False):
    """Parses XML, reads video, draws annotations, and saves the output video."""
    print("-" * 30)
    print(f"Processing pair:")
    print(f"  XML:   {xml_file_path}")
    print(f"  Video: {video_file_path}")

    base_name = Path(video_file_path).stem
    output_filename = f"{base_name}_annotated.mp4"
    output_file_path = output_dir_path / output_filename

    annotations = parse_cvat_xml(xml_file_path)
    if annotations is None:
        print(f"Skipping video '{video_file_path.name}' due to XML parsing error.")
        return False

    cap = cv2.VideoCapture(str(video_file_path))
    if not cap.isOpened():
        print(f"Error: Could not open video file '{video_file_path.name}'")
        return False

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        print(f"Warning: Video '{video_file_path.name}' reported 0 or negative frames ({total_frames}). Skipping.")
        cap.release()
        return False
    if fps <= 0:
        print(f"Warning: Video '{video_file_path.name}' reported invalid FPS ({fps}). Using default 30 FPS for output.")
        fps = 30.0  # Ensure float for VideoWriter

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_file_path), fourcc, fps, (frame_width, frame_height))
    if not out.isOpened():
        print(f"Error: Could not open video writer for '{output_file_path}'. Check codec and permissions.")
        cap.release()
        return False
    print(f"Output will be saved to: {output_file_path}")

    frame_count = 0
    progress_bar = tqdm(total=total_frames, unit="frame", desc=f"Annotating {base_name}", leave=False)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        current_frame_annotations = annotations.get(frame_count, [])
        annotated_frame = draw_annotations(
            frame,
            current_frame_annotations,
            frame_idx=frame_count,
            debug_mode=debug_mode,
            save_debug_images=save_debug_images,
            output_dir_path=output_dir_path
        )
        out.write(annotated_frame)

        frame_count += 1
        progress_bar.update(1)

    if total_frames > 0 and progress_bar.n < total_frames:
        progress_bar.n = total_frames  # Ensure progress bar completes visually
        progress_bar.refresh()
    progress_bar.close()

    if frame_count > 0:
        print(f"\nProcessed {frame_count} frames for '{base_name}'.")
    else:
        print(f"\nNo frames processed for '{base_name}'.")

    cap.release()
    out.release()
    print(f"Finished processing '{base_name}'.")
    return True


# --- Main Execution Logic ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Finds pairs of XML/Video files and visualizes configured annotations.",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--input-dir", default=os.getenv("ANNOTATION_INPUT_DIR", DEFAULT_INPUT_DIR),
                        # Allow env var override
                        help=f"Directory containing data files or subdirectories with pairs.\n(default: {DEFAULT_INPUT_DIR})")
    parser.add_argument("--output-dir", default=os.getenv("ANNOTATION_OUTPUT_DIR", DEFAULT_OUTPUT_DIR),
                        help=f"Directory to save annotated videos.\n(default: {DEFAULT_OUTPUT_DIR})")
    parser.add_argument("--recursive", action='store_true',
                        help="Search for pairs recursively in subdirectories.")
    parser.add_argument("--font-path", default=os.getenv("ANNOTATION_FONT_PATH", DEFAULT_FONT_PATH_CHINESE),
                        help=f"Path to a .ttf or .otf font file (e.g., for Chinese).\n(default: {DEFAULT_FONT_PATH_CHINESE})")

    parser.add_argument("--font-size", type=int, default=INITIAL_DEFAULT_FONT_SIZE,
                        help=f"Font size for annotations.\n(default: {INITIAL_DEFAULT_FONT_SIZE})")
    parser.add_argument("--text-padding", type=int, default=INITIAL_DEFAULT_TEXT_PADDING,
                        help=f"Padding around text within its background block.\n(default: {INITIAL_DEFAULT_TEXT_PADDING})")
    parser.add_argument("--line-spacing", type=int, default=INITIAL_DEFAULT_LINE_SPACING,
                        help=f"Vertical spacing between lines of text annotations.\n(default: {INITIAL_DEFAULT_LINE_SPACING})")
    parser.add_argument("--max-attr-length", type=int, default=INITIAL_DEFAULT_MAX_ATTR_VALUE_LENGTH,
                        help=f"Maximum length for attribute values before truncating with '...'.\n(default: {INITIAL_DEFAULT_MAX_ATTR_VALUE_LENGTH})")

    parser.add_argument("--display-attributes", type=str, default=None,
                        help='Comma-separated list of attribute names to display.\n'
                             'Example: "attr1,attr2,attr3"\n'
                             'Use "_ALL_" to display all attributes found in the XML.\n'
                             'Use "" (empty string) to display no attributes (only ID/Label).\n'
                             f'(If not provided, defaults to: {", ".join(DEFAULT_KEY_ATTRIBUTES_TO_DISPLAY)})')

    parser.add_argument("--debug-text", action='store_true',
                        help="Enable detailed print statements during text drawing.")
    parser.add_argument("--save-pillow-debug", action='store_true',
                        help="Save intermediate Pillow images for the first 5 frames (slows down processing).")

    args = parser.parse_args()

    # --- Update global settings from args ---
    FONT_SIZE = args.font_size
    TEXT_PADDING = args.text_padding
    LINE_SPACING = args.line_spacing
    MAX_ATTR_VALUE_LENGTH = args.max_attr_length
    FONT_PATH_ACTUAL = args.font_path  # Store the actual font path to be used

    if args.display_attributes is not None:
        attr_arg_val = args.display_attributes.strip()
        if attr_arg_val.upper() == "_ALL_":
            DISPLAY_ATTRIBUTES_LIST = ["_ALL_"]
        elif attr_arg_val == "":
            DISPLAY_ATTRIBUTES_LIST = []  # Empty string means no attributes beyond ID/Label
        else:
            DISPLAY_ATTRIBUTES_LIST = [attr.strip() for attr in attr_arg_val.split(',') if attr.strip()]
    else:
        DISPLAY_ATTRIBUTES_LIST = DEFAULT_KEY_ATTRIBUTES_TO_DISPLAY
        print(f"Using default attribute list for display: {DISPLAY_ATTRIBUTES_LIST}")

    print(f"Attributes to display: {DISPLAY_ATTRIBUTES_LIST if DISPLAY_ATTRIBUTES_LIST else 'ID/Label only'}")

    # Load Font
    if FONT_PATH_ACTUAL:
        try:
            FONT_TRUETYPE = ImageFont.truetype(FONT_PATH_ACTUAL, FONT_SIZE)
            print(f"使用字体: {FONT_PATH_ACTUAL} (大小: {FONT_SIZE})")
        except IOError:
            print(f"错误：无法从路径加载字体文件 '{FONT_PATH_ACTUAL}'。")
            print("请确保路径正确且文件有效。文本将不会被绘制。")
            FONT_TRUETYPE = None
    else:  # No font path provided and default might be invalid
        print(f"错误：未指定字体路径。文本将不会被绘制。")
        FONT_TRUETYPE = None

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

    print(f"Scanning {'recursively in' if args.recursive else 'in'} directory: '{input_root_dir}'...")

    matched_pairs = []
    dirs_to_scan = []

    if args.recursive:
        for root_str, dirs_list, files_list in os.walk(input_root_dir):
            current_scan_path = Path(root_str)
            # Skip output directory if it's under input directory
            if output_root_dir.resolve() in current_scan_path.resolve().parents or \
                    output_root_dir.resolve() == current_scan_path.resolve():

                # Modify dirs_list in place to prevent os.walk from descending into output_root_dir's subdirs
                dirs_list[:] = [d for d in dirs_list if (current_scan_path / d).resolve() != output_root_dir.resolve()]

                if current_scan_path.resolve() == output_root_dir.resolve():
                    continue  # Don't add the output_root_dir itself if it's the one being walked
            dirs_to_scan.append(current_scan_path)
    else:
        dirs_to_scan.append(input_root_dir)

    skipped_dirs_info = {}
    unique_dirs_to_scan = sorted(list(set(dirs_to_scan)))  # Ensure unique and sorted

    for current_dir in unique_dirs_to_scan:
        xml_files_in_dir = []
        video_files_in_dir = []

        # Extra check for non-recursive case to explicitly skip output_dir
        if not args.recursive and current_dir.resolve() == output_root_dir.resolve():
            if current_dir not in skipped_dirs_info:  # Log only once
                # print(f"  Explicitly skipping output directory {current_dir} for non-recursive scan.")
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
                elif item.suffix.lower() in VIDEO_EXTENSIONS:
                    video_files_in_dir.append(item)

        if len(xml_files_in_dir) == 1 and len(video_files_in_dir) == 1:
            relative_dir_display = "."
            try:
                relative_dir_display = current_dir.relative_to(input_root_dir)
            except ValueError:  # current_dir might not be under input_root_dir if symlinks are involved
                relative_dir_display = current_dir.name

            print(
                f"Found pair in {relative_dir_display}: {xml_files_in_dir[0].name} | {video_files_in_dir[0].name}")
            matched_pairs.append((xml_files_in_dir[0], video_files_in_dir[0]))
        elif len(xml_files_in_dir) > 0 or len(video_files_in_dir) > 0:
            if current_dir not in skipped_dirs_info:
                skipped_dirs_info[current_dir] = (f"Found {len(xml_files_in_dir)} XML and "
                                                  f"{len(video_files_in_dir)} video files (expected 1 of each).")

    print("-" * 30)
    print(f"Scan complete. Found {len(matched_pairs)} pair(s) to process.")
    if skipped_dirs_info:
        print(
            f"Skipped {len(skipped_dirs_info)} directories that did not contain a single XML/video pair or had access errors.")
        # for dir_path, reason in skipped_dirs_info.items():
        #     rel_skip_path = "."
        #     try: rel_skip_path = dir_path.relative_to(input_root_dir)
        #     except ValueError: rel_skip_path = dir_path.name
        #     if args.debug_text: print(f"  - Skipped ./{rel_skip_path}: {reason}")
    print("-" * 30)

    if not matched_pairs:
        print("No valid XML-Video pairs found. Exiting.")
        exit(0)

    successful_count = 0
    failed_count = 0
    for xml_path, video_path in matched_pairs:
        try:
            relative_path_from_input_root = Path(".")
            try:
                relative_path_from_input_root = xml_path.parent.relative_to(input_root_dir)
            except ValueError:  # If xml_path.parent is not under input_root_dir (e.g. different drive or complex symlink)
                # Fallback to using the parent directory name of the xml, or just output to root of output_dir
                relative_path_from_input_root = Path(xml_path.parent.name)

            current_output_dir = output_root_dir / relative_path_from_input_root
            current_output_dir.mkdir(parents=True, exist_ok=True)

            success = process_video(
                xml_path,
                video_path,
                current_output_dir,
                debug_mode=args.debug_text,
                save_debug_images=args.save_pillow_debug
            )

            if success:
                successful_count += 1
            else:
                failed_count += 1
        except Exception as e:
            print(f"\n!!! Critical error processing pair {xml_path.name} / {video_path.name} !!!")
            traceback.print_exc()
            failed_count += 1

    print("=" * 30)
    print("Processing Summary:")
    print(f"  Successfully processed pairs: {successful_count}")
    print(f"  Failed pairs: {failed_count}")
    print(f"  Annotated videos saved in subdirectories under: '{output_root_dir.resolve()}'")
    print("=" * 30)