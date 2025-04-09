# -*- coding: utf-8 -*-
"""
Time:     2025/4/8 09:56
Author:   ZhaoQi Cao(czq)
Version:  V 1.3 (CVAT XML Video Output - Fixed Declaration)
File:     model_http_yolo_to_cvat.py
date:     2025/4/9
Describe: Write during the python at Tianjin
GitHub link: https://github.com/caozhaoqi
Blog link: https://caozhaoqi.github.io
WeChat Official Account: 码间拾遗（Code Snippets）
Power by macOS on Mac mini m4(2024)
"""
import cv2
import base64
import requests
import json
import os
import logging
import time
from datetime import timedelta
import xml.etree.ElementTree as ET
from xml.dom import minidom # For pretty printing XML

# --- Configuration ---
VIDEO_PATH = "/Users/zg/PycharmProjects/CVAT_model_nuclio/src/run/data/6007147.mp4"  # <<<--- CHANGE THIS: Full path to your video file
NUCLIO_FUNCTION_URL = "http://192.168.10.158:32774" # YOLOv8 detector port
OUTPUT_DIR = "./data/"  # Directory for the output XML file
LOG_FILE = "./logs/video_processing_cvat.log"  # Name for the log file
FRAME_SKIP = 5  # Process every Nth frame (1 = process all, 5 = process 1 out of 5)
REQUEST_TIMEOUT = 30  # Seconds to wait for a response from Nuclio

os.makedirs('./logs/', exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


# --- Set up Logging ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE, encoding='utf-8'),  # Log to file with utf-8 encoding
        logging.StreamHandler()  # Log to console
    ]
)


# --- Helper Functions ---
def encode_frame_to_base64(frame):
    """Encodes a NumPy frame (from cv2) to base64 string."""
    try:
        is_success, buffer = cv2.imencode(".jpg", frame)
        if not is_success:
            logging.error("Failed to encode frame to JPEG.")
            return None
        b64_string = base64.b64encode(buffer).decode('utf-8')
        return b64_string
    except Exception as e:
        logging.error(f"Error during frame encoding: {e}")
        return None

def call_nuclio_detector(base64_image_string, frame_number):
    """Sends the base64 image to the Nuclio function and returns detections."""
    payload = json.dumps({"image": base64_image_string})
    headers = {'Content-Type': 'application/json'}

    try:
        start_time = time.time()
        response = requests.post(NUCLIO_FUNCTION_URL, headers=headers, data=payload, timeout=REQUEST_TIMEOUT)
        end_time = time.time()
        logging.info(f"Frame {frame_number}: Nuclio request took {end_time - start_time:.2f} seconds.")

        if response.status_code == 200:
            try:
                detections = response.json()
                if not isinstance(detections, list):
                     logging.error(f"Frame {frame_number}: Nuclio response is not a list. Got: {type(detections)}")
                     return None
                valid_detections = []
                for det in detections:
                    # Basic validation of detection structure
                    if isinstance(det, dict) and 'label' in det and 'points' in det and 'confidence' in det:
                         if isinstance(det['points'], list) and len(det['points']) == 4:
                              valid_detections.append(det)
                         else:
                              logging.warning(f"Frame {frame_number}: Skipping detection with invalid 'points': {det.get('points')}")
                    else:
                         logging.warning(f"Frame {frame_number}: Skipping detection with missing keys or wrong type: {det}")
                logging.info(f"Frame {frame_number}: Received {len(valid_detections)} valid detections.")
                return valid_detections
            except json.JSONDecodeError:
                logging.error(f"Frame {frame_number}: Failed to decode JSON response. Status: {response.status_code}, Body: {response.text[:200]}...")
                return None
            except Exception as e_val:
                 logging.error(f"Frame {frame_number}: Error validating Nuclio response structure: {e_val}")
                 return None
        else:
            logging.error(f"Frame {frame_number}: Nuclio function error. Status: {response.status_code}, Body: {response.text[:200]}...")
            return None
    except requests.exceptions.Timeout:
        logging.error(f"Frame {frame_number}: Request timed out ({REQUEST_TIMEOUT}s).")
        return None
    except requests.exceptions.RequestException as e:
        logging.error(f"Frame {frame_number}: Request failed: {e}")
        return None
    except Exception as e:
        logging.error(f"Frame {frame_number}: Unexpected error during Nuclio call: {e}")
        return None


# --- XML Generation ---
def pretty_print_xml(elem):
    """Return a pretty-printed XML string including the declaration."""
    try:
        # Convert the ElementTree Element to a byte string
        rough_string = ET.tostring(elem, 'utf-8')
        # Parse the byte string using minidom
        reparsed = minidom.parseString(rough_string)
        # Use toprettyxml to format with indentation and get the XML declaration.
        # Ensure it returns a utf-8 encoded byte string, then decode to python string.
        xml_str = reparsed.toprettyxml(indent="  ", encoding="utf-8").decode('utf-8')
        return xml_str
    except Exception as e:
        logging.error(f"Error during XML pretty printing: {e}")
        # Return None to signal fallback needed in the calling function
        return None

def save_results_to_cvat_xml(all_results, xml_output_path, video_filename, frame_width, frame_height, total_frames, fps):
    """Saves detection results to CVAT XML 1.1 for Video format."""
    logging.info(f"Building CVAT XML output for {len(all_results)} processed frames...")

    # --- Build XML Structure ---
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"

    # Meta Information
    meta = ET.SubElement(root, "meta")
    task = ET.SubElement(meta, "task")
    ET.SubElement(task, "id").text = "N/A" # Placeholder
    ET.SubElement(task, "name").text = video_filename
    ET.SubElement(task, "size").text = str(total_frames)
    ET.SubElement(task, "mode").text = "interpolation"
    ET.SubElement(task, "overlap").text = "0"
    ET.SubElement(task, "bugtracker").text = ""
    current_time_utc = time.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3] + "+00:00"
    ET.SubElement(task, "created").text = current_time_utc
    ET.SubElement(task, "updated").text = current_time_utc
    ET.SubElement(task, "start_frame").text = "0"
    ET.SubElement(task, "stop_frame").text = str(total_frames - 1)
    ET.SubElement(task, "frame_filter").text = ""

    # Extract and add labels
    labels = set()
    if all_results: # Check if there are any results before iterating
        for frame_dets in all_results.values():
            if frame_dets: # Check if frame_dets is not None or empty
                for det in frame_dets:
                    labels.add(str(det.get('label', 'unknown')))

    labels_elem = ET.SubElement(task, "labels")
    if not labels: # Add a default label if none were found
        logging.warning("No labels found in detections, adding a default 'unknown' label.")
        labels.add('unknown')

    for label_name in sorted(list(labels)):
         label_elem = ET.SubElement(labels_elem, "label")
         ET.SubElement(label_elem, "name").text = label_name
         ET.SubElement(label_elem, "color").text = "" # CVAT will auto-assign
         ET.SubElement(label_elem, "type").text = "rectangle"
         ET.SubElement(label_elem, "attributes")

    # Add minimal segments info
    segments = ET.SubElement(task, "segments")
    segment = ET.SubElement(segments, "segment")
    ET.SubElement(segment, "id").text = "0"
    ET.SubElement(segment, "start").text = "0"
    ET.SubElement(segment, "stop").text = str(total_frames - 1)
    ET.SubElement(segment, "url").text = "N/A" # Placeholder

    ET.SubElement(task, "owner")
    ET.SubElement(task, "assignee")
    ET.SubElement(task, "subset").text = "Default"

    # Original size info
    original_size = ET.SubElement(meta, "original_size")
    ET.SubElement(original_size, "width").text = str(frame_width)
    ET.SubElement(original_size, "height").text = str(frame_height)

    ET.SubElement(meta, "dumped").text = current_time_utc

    # Tracks (One track per detection)
    track_id_counter = 0
    if all_results:
        for frame_number in sorted(all_results.keys()):
            detections = all_results[frame_number]
            if not detections: # Skip if frame has no detections (shouldn't happen with current logic, but safe)
                continue

            for det in detections:
                track = ET.SubElement(root, "track")
                track.set("id", str(track_id_counter))
                track.set("label", str(det.get('label', 'unknown')))

                box = ET.SubElement(track, "box")
                box.set("frame", str(frame_number - 1)) # CVAT is 0-indexed

                points = det.get('points', [0, 0, 0, 0])
                # Ensure coordinates are floats formatted to 2 decimal places
                box.set("xtl", f"{float(points[0]):.2f}")
                box.set("ytl", f"{float(points[1]):.2f}")
                box.set("xbr", f"{float(points[2]):.2f}")
                box.set("ybr", f"{float(points[3]):.2f}")

                box.set("outside", "0")
                box.set("occluded", "0")
                box.set("keyframe", "1")

                # Add confidence as an attribute
                attr_conf = ET.SubElement(box, "attribute", name="confidence")
                # Ensure confidence is a float before formatting
                try:
                    confidence_val = float(det.get('confidence', 0.0))
                except (ValueError, TypeError):
                    confidence_val = 0.0
                attr_conf.text = f"{confidence_val:.4f}"

                track_id_counter += 1
    # --- End Build XML Structure ---


    # --- Write XML File ---
    try:
        # Get the COMPLETE pretty-printed XML string, INCLUDING declaration
        full_xml_string = pretty_print_xml(root)

        if full_xml_string:
            # Ensure the string starts correctly before writing
            if not full_xml_string.strip().startswith("<?xml"):
                 logging.error("Pretty printing failed to produce a valid XML start.")
                 raise ValueError("Pretty printing failed.")

            with open(xml_output_path, "w", encoding="utf-8") as f:
                # Write the entire string directly
                f.write(full_xml_string)
            logging.info(f"Detection results saved to CVAT XML: {xml_output_path}")
        else:
            # Fallback if pretty printing function returned None
            logging.warning("Pretty printing failed, falling back to basic XML writer.")
            tree = ET.ElementTree(root)
            # Add indentation using ET.indent (Python 3.9+) if available
            if hasattr(ET, 'indent'):
                 ET.indent(tree, space="  ", level=0)
            # Write using ElementTree, requesting the XML declaration
            tree.write(xml_output_path, encoding='utf-8', xml_declaration=True)
            logging.info(f"Detection results saved to basic CVAT XML (fallback): {xml_output_path}")

    except Exception as e:
        logging.error(f"Failed to save results to CVAT XML file: {e}")


# --- Main Processing Logic ---
def main():
    logging.info(f"Starting video processing for: {VIDEO_PATH}")
    logging.info(f"Nuclio function URL: {NUCLIO_FUNCTION_URL}")
    logging.info(f"Processing every {FRAME_SKIP} frame(s).")

    if not os.path.exists(VIDEO_PATH):
        logging.error(f"Video file not found: {VIDEO_PATH}")
        return

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        logging.error(f"Error opening video file: {VIDEO_PATH}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # Handle potential zero total_frames for safety
    if total_frames <= 0:
        logging.error(f"Video file seems empty or metadata is incorrect (Total Frames: {total_frames}).")
        cap.release()
        return
    logging.info(f"Video Info: Total Frames: {total_frames}, FPS: {fps:.2f}, Size: {frame_width}x{frame_height}")

    frame_count = 0
    processed_frame_count = 0
    all_results = {} # {frame_number: [detections]}
    start_process_time = time.time()

    while True:
        ret, frame = cap.read()

        # Check if frame reading was successful
        if not ret:
            # Distinguish between end of video and read error if possible (though often just means end)
            if frame_count < total_frames:
                logging.warning(f"Could not read frame {frame_count + 1} despite total frames being {total_frames}. Assuming end.")
            else:
                 logging.info("End of video reached.")
            break # Exit loop

        frame_count += 1 # Increment frame number (1-based for user display)

        # Frame Skipping
        if FRAME_SKIP > 1 and frame_count % FRAME_SKIP != 0 :
            continue

        processed_frame_count += 1
        logging.info(f"Processing frame {frame_count}/{total_frames}...")

        # Encode Frame
        b64_string = encode_frame_to_base64(frame)
        if not b64_string:
            logging.warning(f"Skipping frame {frame_count} due to encoding error.")
            continue

        # Call Nuclio Detector
        detections = call_nuclio_detector(b64_string, frame_count)

        # Store Results (only store if detections is a non-empty list)
        if detections: # Checks for None and empty list implicitly
            all_results[frame_count] = detections # Use 1-based frame_count as key

        # Progress Estimation (Optional)
        if processed_frame_count > 0 and processed_frame_count % 10 == 0:
            try:
                elapsed_time = time.time() - start_process_time
                # Estimate total frames to be processed
                estimated_total_to_process = (total_frames // FRAME_SKIP) if FRAME_SKIP > 1 else total_frames
                if estimated_total_to_process > 0:
                    fraction_done = processed_frame_count / estimated_total_to_process
                    if fraction_done > 0 and fraction_done <= 1: # Avoid division by zero and estimates > 100%
                        total_estimated_time = elapsed_time / fraction_done
                        estimated_remaining_time = max(0, total_estimated_time - elapsed_time) # Ensure non-negative
                        logging.info(
                            f"Progress: Frame {frame_count}/{total_frames}. Processed {processed_frame_count} frames. Est. time remaining: {timedelta(seconds=int(estimated_remaining_time))}")
            except ZeroDivisionError:
                logging.warning("Could not estimate remaining time (division by zero).")
            except Exception as e_est:
                logging.warning(f"Could not estimate remaining time: {e_est}")


    # --- Cleanup and Save ---
    cap.release()
    logging.info("Video capture released.")

    # Determine Output XML Filename
    video_basename = os.path.basename(VIDEO_PATH)
    video_name_no_ext, _ = os.path.splitext(video_basename)
    xml_output_filename = f"{video_name_no_ext}_cvat.xml"
    xml_output_path = os.path.join(OUTPUT_DIR, xml_output_filename)

    # Save to CVAT XML
    if all_results:
         save_results_to_cvat_xml(
             all_results,
             xml_output_path,
             video_basename, # Task name
             frame_width,
             frame_height,
             total_frames,
             fps
         )
    else:
         logging.warning("No detections were recorded. CVAT XML file will not be created.")

    end_process_time = time.time()
    total_time = max(0, end_process_time - start_process_time)
    logging.info(f"Video processing complete. Total time: {timedelta(seconds=int(total_time))}")
    logging.info(f"Total frames read: {frame_count}. Frames processed: {processed_frame_count}")


if __name__ == "__main__":
    main()