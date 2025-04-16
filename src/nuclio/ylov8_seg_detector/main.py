# -*- coding: utf-8 -*-
"""
Time:     2025/04/16
Author:   ZhaoQi Cao(czq)
Version:  V 1.2 (Enhanced debugging for Env Vars)
File:     main.py
Describe: Nuclio handler for YOLOv8 segmentation, with model download capability.
"""
import os
import json
import base64
import cv2
import numpy as np
from ultralytics import YOLO
import nuclio_sdk
import requests
import time

# --- Global variables ---
yolo_model = None

# --- Constants ---
DOWNLOAD_CHUNK_SIZE = 8192

def download_file(url, destination, context: nuclio_sdk.Context):
    """Downloads a file from a URL to a destination path with logging."""
    context.logger.info(f"Attempting download from URL: {url}")
    context.logger.info(f"Target destination: {destination}")
    start_time = time.time()
    try:
        # Ensure target directory exists
        dest_dir = os.path.dirname(destination)
        if not os.path.exists(dest_dir):
             context.logger.info(f"Creating directory: {dest_dir}")
             os.makedirs(dest_dir, exist_ok=True)
        elif not os.path.isdir(dest_dir):
             context.logger.error(f"Target destination parent is not a directory: {dest_dir}")
             return False

        with requests.get(url, stream=True, timeout=300) as r:
            r.raise_for_status()
            with open(destination, 'wb') as f:
                downloaded_size = 0
                for chunk in r.iter_content(chunk_size=DOWNLOAD_CHUNK_SIZE):
                    f.write(chunk)
                    downloaded_size += len(chunk)
                    # Optional: Add progress logging if needed for very large files
                    # context.logger.debug(f"Downloaded {downloaded_size / (1024*1024):.2f} MB...")
        end_time = time.time()
        final_size = os.path.getsize(destination)
        context.logger.info(f"Model downloaded successfully in {end_time - start_time:.2f} seconds. Size: {final_size / (1024*1024):.2f} MB.")
        return True
    except requests.exceptions.Timeout:
        context.logger.error(f"Download timed out after 300 seconds from {url}")
        return False
    except requests.exceptions.RequestException as e:
        context.logger.error(f"Error downloading model from {url}: {e}")
        if os.path.exists(destination):
            try: os.remove(destination)
            except OSError as rm_err: context.logger.warn(f"Could not remove incomplete download {destination}: {rm_err}")
        return False
    except Exception as e:
        context.logger.error(f"An unexpected error occurred during download or directory creation: {e}", exc_info=True)
        return False

def init_context(context: nuclio_sdk.Context):
    global yolo_model
    context.logger.info("--- Starting init_context ---")

    # --- Explicitly Log Environment Variables Being Read ---
    model_download_url_env = os.getenv("MODEL_DOWNLOAD_URL")
    model_local_path_env = os.getenv("MODEL_LOCAL_PATH")
    context.logger.info(f"Read from Env: MODEL_DOWNLOAD_URL = '{model_download_url_env}' (Type: {type(model_download_url_env)})")
    context.logger.info(f"Read from Env: MODEL_LOCAL_PATH = '{model_local_path_env}' (Type: {type(model_local_path_env)})")

    # --- Determine Local Model Path ---
    # Use MODEL_LOCAL_PATH if set, otherwise construct a default.
    if model_local_path_env:
        local_model_path = model_local_path_env
        context.logger.info(f"Using MODEL_LOCAL_PATH from environment: {local_model_path}")
    else:
        # Default path construction
        default_model_dir = "/opt/nuclio/models" # Make sure this dir is appropriate/writable if needed
        default_model_name = "yolov8x-seg.pt" # Default model name if not specified by path
        local_model_path = os.path.join(default_model_dir, default_model_name)
        context.logger.info(f"MODEL_LOCAL_PATH not set, using default constructed path: {local_model_path}")

    # --- Check if model exists, download if not ---
    context.logger.info(f"Checking for model file at: {local_model_path}")
    if not os.path.exists(local_model_path):
        context.logger.info(f"Model not found locally.")

        # Re-check the download URL variable *directly* before attempting download
        # Use the value read from the environment earlier
        model_download_url = model_download_url_env

        context.logger.info(f"Checking download URL variable: '{model_download_url}'") # Log the URL value again
        if model_download_url and model_download_url.strip(): # Check if it's not None and not just whitespace
            context.logger.info(f"Download URL found. Attempting download...")
            download_successful = download_file(model_download_url, local_model_path, context)
            if not download_successful:
                # Download failed, raise error
                # Make the error message very specific about download failure
                raise RuntimeError(f"Download failed for model from URL: {model_download_url}")
            # If download was successful, the file should now exist.
            # We might want to re-check os.path.exists here for paranoia, but download_file should handle errors.

        else:
            # This is the path leading to the FileNotFoundError
            context.logger.error("Model not found locally AND MODEL_DOWNLOAD_URL environment variable was not set or is empty.")
            # Raise the error using the *actual path* that was checked
            # This is LINE 46 (or near it, depending on exact edits) where the error happens
            raise FileNotFoundError(f"Model file not found at '{local_model_path}' and no valid MODEL_DOWNLOAD_URL was provided.")

    else:
        context.logger.info(f"Model found locally at {local_model_path}. Skipping download.")

    # --- Load Model ---
    context.logger.info(f"Proceeding to load model from: {local_model_path}")
    try:
        device = 'cuda' if os.getenv('NVIDIA_VISIBLE_DEVICES') else 'cpu'
        context.logger.info(f"Loading model on device: {device}")
        yolo_model = YOLO(local_model_path)
        context.logger.info("YOLOv8 model loaded successfully.")
        # Optional: Warmup
        # context.logger.info("Performing model warmup...")
        # yolo_model.predict(np.zeros((640, 640, 3)), verbose=False)
        # context.logger.info("Model warmup complete.")

    except Exception as e:
        context.logger.error(f"Error loading YOLOv8 model from {local_model_path}: {e}", exc_info=True)
        raise RuntimeError(f"Error loading YOLOv8 model: {e}")

    context.logger.info("--- init_context finished successfully ---")


# --- Handler function remains the same ---
def handler(context: nuclio_sdk.Context, event: nuclio_sdk.Event):
    """
    Nuclio handler function for inference requests.
    """
    global yolo_model

    # Check if model loaded during init_context
    if yolo_model is None:
        context.logger.error("Model object is None in handler. init_context likely failed.")
        # Check context attribute as well, maybe init_context failed before global assignment?
        # Although the panic should have prevented the handler from being called.
        return nuclio_sdk.Response(body="Internal server error: Model not initialized",
                                   content_type="text/plain",
                                   status_code=500)

    # ... (rest of handler code - parsing, decoding, inference, results) ...
    try:
        # --- Input Parsing ---
        if isinstance(event.body, bytes):
            body = json.loads(event.body.decode('utf-8'))
        else:
            body = event.body

        if 'image' not in body:
            return nuclio_sdk.Response(body="Bad request: 'image' field missing", status_code=400)

        img_b64 = body['image']
        img_bytes = base64.b64decode(img_b64)

        # --- Image Decoding ---
        img_arr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)

        if img is None:
             return nuclio_sdk.Response(body="Bad request: Could not decode image data", status_code=400)

        context.logger.info(f"Received image of size: {img.shape}")

        # --- Model Inference ---
        results = yolo_model.predict(source=img, task='segment', verbose=False, conf=0.25)

        # --- Process Results ---
        output_results = []
        if results and results[0].masks is not None:
            boxes = results[0].boxes.xyxyn.cpu().numpy()
            confs = results[0].boxes.conf.cpu().numpy()
            cls_ids = results[0].boxes.cls.cpu().numpy().astype(int)
            masks_segments = results[0].masks.xyn
            class_names = results[0].names

            for i in range(len(boxes)):
                mask_polygon = masks_segments[i].tolist()
                output_results.append({
                    "box_normalized": boxes[i].tolist(),
                    "confidence": float(confs[i]),
                    "class_id": int(cls_ids[i]),
                    "class_name": class_names[int(cls_ids[i])],
                    "mask_polygon_normalized": mask_polygon
                })

        context.logger.info(f"Detected {len(output_results)} instances.")

        # --- Return Results ---
        return nuclio_sdk.Response(body=json.dumps(output_results),
                                   content_type="application/json",
                                   status_code=200)

    except json.JSONDecodeError:
         context.logger.warn("Failed to decode JSON body", exc_info=True)
         return nuclio_sdk.Response(body="Bad request: Invalid JSON format", status_code=400)
    except Exception as e:
        context.logger.error(f"Error during inference: {e}", exc_info=True)
        return nuclio_sdk.Response(body=f"Internal server error: {e}", status_code=500)