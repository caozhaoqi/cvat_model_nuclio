# -*- coding: utf-8 -*-
"""
Time:     2025/4/8 09:56
Author:   ZhaoQi Cao(czq)
Version:  V 1.0
File:     model_http.py
date:     2025/4/8.py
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

# --- Configuration ---
VIDEO_PATH = "/Users/zg/PycharmProjects/CVAT_model_nuclio/src/run/data/6007147.mp4"  # <<<--- CHANGE THIS: Full path to your video file
NUCLIO_FUNCTION_URL = "http://192.168.10.158:32775"  # <<<--- CHANGE THIS: URL of your running Nuclio function
OUTPUT_JSON_FILE = "./data/detection_results.json"  # Name for the output JSON file
LOG_FILE = "./logs/video_processing.log"  # Name for the log file
FRAME_SKIP = 5  # Process every Nth frame (1 = process all, 5 = process 1 out of 5)
REQUEST_TIMEOUT = 30  # Seconds to wait for a response from Nuclio

os.makedirs('./logs/', exist_ok=True)
os.makedirs('./data/', exist_ok=True)


# --- Set up Logging ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE),  # Log to file
        logging.StreamHandler()  # Log to console
    ]
)


def encode_frame_to_base64(frame):
    """Encodes a NumPy frame (from cv2) to base64 string."""
    try:
        # Encode frame to JPEG format in memory
        is_success, buffer = cv2.imencode(".jpg", frame)
        if not is_success:
            logging.error("Failed to encode frame to JPEG.")
            return None
        # Encode the byte buffer to base64 string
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
                logging.info(f"Frame {frame_number}: Received {len(detections)} detections.")
                return detections
            except json.JSONDecodeError:
                logging.error(
                    f"Frame {frame_number}: Failed to decode JSON response from Nuclio. Status: {response.status_code}, Body: {response.text[:200]}...")  # Log first 200 chars
                return None
        else:
            logging.error(
                f"Frame {frame_number}: Nuclio function returned error. Status: {response.status_code}, Body: {response.text[:200]}...")
            return None

    except requests.exceptions.Timeout:
        logging.error(f"Frame {frame_number}: Request to Nuclio function timed out after {REQUEST_TIMEOUT} seconds.")
        return None
    except requests.exceptions.RequestException as e:
        logging.error(f"Frame {frame_number}: Request to Nuclio function failed: {e}")
        return None
    except Exception as e:
        logging.error(f"Frame {frame_number}: An unexpected error occurred during Nuclio call: {e}")
        return None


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
    logging.info(f"Video Info: Total Frames: {total_frames}, FPS: {fps:.2f}")

    frame_count = 0
    processed_frame_count = 0
    all_results = {}  # Dictionary to store results {frame_number: [detections]}
    start_process_time = time.time()

    while True:
        ret, frame = cap.read()

        if not ret:
            logging.info("End of video reached.")
            break  # Exit loop if no frame is read

        frame_count += 1

        # --- Frame Skipping ---
        if frame_count % FRAME_SKIP != 0 and FRAME_SKIP != 1:
            if frame_count % (FRAME_SKIP * 10) == 0:  # Log progress occasionally even when skipping
                logging.debug(f"Skipping frame {frame_count}...")
            continue  # Skip this frame

        processed_frame_count += 1
        logging.info(f"Processing frame {frame_count}/{total_frames}...")

        # --- Encode Frame ---
        b64_string = encode_frame_to_base64(frame)
        if not b64_string:
            logging.warning(f"Skipping frame {frame_count} due to encoding error.")
            continue  # Skip if encoding failed

        # --- Call Nuclio Detector ---
        detections = call_nuclio_detector(b64_string, frame_count)

        # --- Store Results ---
        if detections is not None:
            # Store detections associated with the frame number
            all_results[frame_count] = detections
        # else: errors are already logged in call_nuclio_detector

        # Optional: Estimate remaining time
        if processed_frame_count % 10 == 0 and processed_frame_count > 0:  # Update every 10 processed frames
            elapsed_time = time.time() - start_process_time
            frames_left = (total_frames - frame_count) / FRAME_SKIP  # Estimate frames left to process
            avg_time_per_frame = elapsed_time / processed_frame_count
            estimated_remaining_time = avg_time_per_frame * frames_left
            logging.info(
                f"Progress: Frame {frame_count}/{total_frames}. Estimated time remaining: {timedelta(seconds=int(estimated_remaining_time))}")

    # --- Cleanup and Save ---
    cap.release()
    logging.info("Video capture released.")

    try:
        with open(OUTPUT_JSON_FILE, 'w') as f:
            json.dump(all_results, f, indent=4)
        logging.info(f"Detection results saved to: {OUTPUT_JSON_FILE}")
    except Exception as e:
        logging.error(f"Failed to save results to JSON file: {e}")

    end_process_time = time.time()
    total_time = end_process_time - start_process_time
    logging.info(f"Video processing complete. Total time: {timedelta(seconds=int(total_time))}")
    logging.info(f"Total frames read: {frame_count - 1}. Frames processed: {processed_frame_count}")


if __name__ == "__main__":
    main()
