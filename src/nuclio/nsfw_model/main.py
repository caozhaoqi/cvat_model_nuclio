import json
import base64
import os
import tempfile
import cv2 # opencv-python
import numpy as np
from PIL import Image # Pillow for image conversion
import torch # To check for GPU
from transformers import pipeline # Hugging Face pipeline
import traceback # For manual traceback logging
import io # For handling image bytes

# --- Constants (Adjust these) ---
MODEL_ID = "Falconsai/nsfw_image_detection"
FRAME_SAMPLE_RATE = 1 # Process 1 frame per second
NSFW_THRESHOLD = 0.7 # Confidence score threshold to classify as NSFW
# Determine device: use GPU if available, otherwise CPU
# Ensure your Nuclio environment is configured for GPU if DEVICE is 0
DEVICE = 0 if torch.cuda.is_available() else -1 # pipeline device argument: 0 for cuda:0, -1 for cpu

# --- Nuclio Initialization ---
def init_context(context):
    """Initializes the function context, loading the model."""
    context.logger.info(f"Initializing NSFW detection pipeline for model: {MODEL_ID}...")
    context.logger.info(f"Using device: {'GPU (cuda:0)' if DEVICE == 0 else 'CPU'}")
    try:
        # Load the Hugging Face image classification pipeline
        # This will download the model on first run if not cached/built-in
        # Ensure the container has internet access or the model is pre-downloaded/mounted
        classifier = pipeline(
            "image-classification",
            model=MODEL_ID,
            device=DEVICE # Use GPU if available
        )
        context.user_data.classifier = classifier
        context.logger.info("NSFW detection pipeline loaded successfully.")
    except Exception as e:
        # Log error correctly without exc_info
        context.logger.error(f"Failed to load NSFW pipeline: {e}")
        context.logger.error(f"Traceback: {traceback.format_exc()}") # Manual traceback logging
        # Raise error to prevent function becoming ready if model fails to load
        raise RuntimeError(f"Failed to load NSFW pipeline: {e}")

# --- Helper function for frame processing and inference ---
def process_and_infer_frame(context, classifier, frame):
    """
    Preprocesses an OpenCV frame and runs it through the NSFW classifier.
    """
    try:
        # 1. Preprocess Frame: Convert OpenCV BGR to PIL RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(frame_rgb)

        # 2. Run Inference
        results = classifier(pil_image)
        current_nsfw_score = 0.0
        for result in results:
            if result.get('label') == 'nsfw':
                current_nsfw_score = float(result.get('score', 0.0))
                break

        return current_nsfw_score

    except Exception as infer_err:
        context.logger.error(f"Error during frame inference: {infer_err}")
        context.logger.debug(f"Traceback: {traceback.format_exc()}")
        return 0.0 # Return a default low score on error for this frame


# --- Nuclio Handler ---
def handler(context, event):
    """Handles incoming requests to classify video or image NSFW status."""
    context.logger.info("Received classification request...")
    tmp_video_path = None
    video_b64 = None
    image_b64 = None
    is_video = False

    try:
        # 1. Get Input Data - Expect JSON payload
        if isinstance(event.body, bytes):
            body_data = event.body
        elif hasattr(event.body, 'read'):
             body_data = event.body.read()
        else: # Assume string-like, try encoding (less common for HTTP body)
             # Use info or debug instead of warning
             context.logger.info(f"Received unexpected body type: {type(event.body)}. Attempting to encode to bytes.")
             body_data = str(event.body).encode('utf-8')

        # --- Workaround to fix single quotes received from some Nuclio environments ---
        body_data_str = None
        try:
            body_data_str = body_data.decode('utf-8')
            if body_data_str.startswith("{'") and "':" in body_data_str:
                 # Use info or debug instead of warning
                 context.logger.info("Detected potential single-quoted body format, attempting to replace single quotes with double quotes.")
                 fixed_body_str = body_data_str.replace("'", '"')
                 context.logger.debug(f"Fixed Body (first 100 chars): {fixed_body_str[:100]}")
                 body_data = fixed_body_str.encode('utf-8')
                 context.logger.info("Single quote replacement applied.")
            elif body_data_str.startswith('{"') and '":' in body_data_str:
                 context.logger.debug("Detected double-quoted body format, no replacement needed.")
            else:
                 context.logger.debug(f"Body format unclear (first 100 chars): {body_data_str[:100]}. Attempting json.loads directly.")
        except UnicodeDecodeError:
             context.logger.error("Could not decode body as utf-8 to check for single quotes. Cannot apply fix.")
        except Exception as fix_err:
             context.logger.error(f"Error applying single quote fix: {fix_err}")
             context.logger.debug(f"Traceback: {traceback.format_exc()}")
        # --- End Workaround ---


        try:
            # Attempt to parse the (potentially fixed) body as JSON
            body = json.loads(body_data) # Accepts bytes or str

            video_b64 = body.get('video_base64')
            image_b64 = body.get('image_base64')

            if video_b64 and image_b64:
                 context.logger.error("Request contains both 'video_base64' and 'image_base64'. Only one allowed.")
                 return context.Response(body="Request must contain either 'video_base64' or 'image_base64', not both.",
                                        content_type='text/plain', status_code=400)

            if video_b64:
                 is_video = True
                 if not isinstance(video_b64, str):
                      context.logger.error("'video_base64' value is not a string.")
                      return context.Response(body="'video_base64' value must be a string", content_type='text/plain', status_code=400)

            elif image_b64:
                 is_video = False # It's an image
                 if not isinstance(image_b64, str):
                      context.logger.error("'image_base64' value is not a string.")
                      return context.Response(body="'image_base64' value must be a string", content_type='text/plain', status_code=400)
            else:
                 context.logger.error("Request JSON missing either 'video_base64' or 'image_base64' key.")
                 return context.Response(body="Request JSON missing either 'video_base64' or 'image_base64' key",
                                        content_type='text/plain', status_code=400)

        except json.JSONDecodeError as json_err:
            context.logger.error(f"Invalid JSON input AFTER fix attempt: {json_err}")
            context.logger.debug(f"Data that failed json.loads (first 500 chars): {body_data[:500]}")
            return context.Response(body=f"Invalid JSON input even after fix attempt: {json_err}",
                                    content_type='text/plain', status_code=400)
        except Exception as key_check_err:
            context.logger.error(f"Error checking JSON keys or types: {key_check_err}")
            context.logger.debug(f"Traceback: {traceback.format_exc()}")
            return context.Response(body=f"Error processing JSON payload: {key_check_err}",
                                    content_type='text/plain', status_code=400)

        # Get loaded pipeline
        classifier = context.user_data.classifier

        # Initialize results variables
        max_nsfw_score = 0.0
        items_analyzed = 0
        items_above_threshold = 0
        total_items = 0 # e.g., total frames for video

        if is_video:
            # 2. Decode Base64 and Save Video Temporarily
            try:
                video_data = base64.b64decode(video_b64)
            except base64.binascii.Error as b64_err:
                context.logger.error(f"Invalid base64 data for video: {b64_err}")
                return context.Response(body=f"Invalid base64 data for video: {b64_err}",
                                        content_type='text/plain', status_code=400)

            # --- Handle large video file size ---
            # if len(video_data) > MAX_ALLOWED_VIDEO_SIZE_BYTES:
            #    context.logger.error("Video data size exceeds internal limit.")
            #    return context.Response(body="Video file size too large.", status_code=413)


            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_video_file:
                tmp_video_path = tmp_video_file.name
                tmp_video_file.write(video_data)
            context.logger.debug(f"Video saved temporarily to {tmp_video_path}")

            # 3. Process Video Frames
            cap = cv2.VideoCapture(tmp_video_path)
            if not cap.isOpened():
                context.logger.error(f"Could not open temporary video file: {tmp_video_path}")
                return context.Response(body="Could not open video file for processing",
                                        content_type='text/plain', status_code=500)

            fps = cap.get(cv2.CAP_PROP_FPS)
            total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            total_items = total_video_frames # For response
            context.logger.debug(f"Video has approx {total_video_frames} frames.")


            # Handle cases where fps might be 0 or invalid
            if fps is None or fps <= 0:
                 context.logger.info(f"Invalid FPS ({fps}) read from video. Defaulting sample interval to 30 frames.")
                 frame_interval = 30
            else:
                 frame_interval = int(fps / FRAME_SAMPLE_RATE) if FRAME_SAMPLE_RATE > 0 else 1
            if frame_interval == 0: frame_interval = 1


            frames_analyzed = 0
            frames_above_threshold = 0
            current_frame_index = 0

            while True:
                ret, frame = cap.read()
                if not ret:
                    break # End of video

                # Sample frames
                if current_frame_index % frame_interval == 0:
                    frames_analyzed += 1
                    context.logger.debug(f"Processing frame {current_frame_index}")

                    # 4. Preprocess Frame & Run Inference (Call helper function)
                    current_nsfw_score = process_and_infer_frame(context, classifier, frame)

                    context.logger.debug(f"Frame {current_frame_index} NSFW score: {current_nsfw_score:.4f}")
                    max_nsfw_score = max(max_nsfw_score, current_nsfw_score)
                    if current_nsfw_score >= NSFW_THRESHOLD:
                        frames_above_threshold += 1

                current_frame_index += 1
            cap.release()
            items_analyzed = frames_analyzed # For response
            items_above_threshold = frames_above_threshold # For response


        else: # It's an image
            # 2. Decode and Process Image Directly
            try:
                image_data = base64.b64decode(image_b64)
            except base64.binascii.Error as b64_err:
                context.logger.error(f"Invalid base64 data for image: {b64_err}")
                return context.Response(body=f"Invalid base64 data for image: {b64_err}",
                                        content_type='text/plain', status_code=400)

            # --- Handle large image file size ---
            # if len(image_data) > MAX_ALLOWED_IMAGE_SIZE_BYTES:
            #    context.logger.error("Image data size exceeds internal limit.")
            #    return context.Response(body="Image file size too large.", status_code=413)


            try:
                # Open image from bytes
                pil_image = Image.open(io.BytesIO(image_data))
                context.logger.debug("Image opened from base64 bytes.")
            except Exception as img_open_err:
                context.logger.error(f"Could not open image from bytes: {img_open_err}")
                context.logger.debug(f"Traceback: {traceback.format_exc()}")
                return context.Response(body=f"Could not open image from data: {img_open_err}",
                                        content_type='text/plain', status_code=400)

            # Process the single image
            items_analyzed = 1 # It's just one item analyzed
            items_above_threshold = 0 # Initialize for single image
            total_items = 1 # It's just one image

            # 4. Preprocess & Run Inference (Call helper function)
            # Need to convert PIL Image to OpenCV format for the helper
            try:
                 # Convert PIL RGB to OpenCV BGR
                 open_cv_image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
                 current_nsfw_score = process_and_infer_frame(context, classifier, open_cv_image)

                 max_nsfw_score = current_nsfw_score
                 if current_nsfw_score >= NSFW_THRESHOLD:
                      items_above_threshold = 1

                 context.logger.debug(f"Image NSFW score: {max_nsfw_score:.4f}")

            except Exception as infer_img_err:
                 context.logger.error(f"Inference failed for image: {infer_img_err}", exc_info=True)
                 return context.Response(body=f"Inference failed for image: {infer_img_err}",
                                        content_type='text/plain', status_code=500)


        # --- Prepare Response ---
        is_nsfw = max_nsfw_score >= NSFW_THRESHOLD
        response_data = {
            "model_id": MODEL_ID,
            "max_nsfw_score": round(max_nsfw_score, 6),
            "is_nsfw": is_nsfw,
            "threshold": NSFW_THRESHOLD,
            "items_analyzed": items_analyzed, # Renamed for generality (frames or 1 image)
            "items_above_threshold": items_above_threshold, # Renamed
            "total_items": total_items # Total frames or 1 image
        }
        context.logger.info(f"Processing finished. Max score: {max_nsfw_score:.4f}, is_nsfw: {is_nsfw}")
        return context.Response(body=json.dumps(response_data),
                                content_type='application/json',
                                status_code=200)

    # --- Top-level Error Handling ---
    except ValueError as ve:
         context.logger.error(f"Processing error (ValueError): {ve}", exc_info=True)
         return context.Response(body=f"Processing input error: {ve}", content_type='text/plain', status_code=400)

    except Exception as e:
        # Generic error handler: Log correctly and return 500
        context.logger.error(f"Internal server error caught in handler: {e}", exc_info=True)
        return context.Response(body=f"An internal server error occurred.",
                                content_type='text/plain',
                                status_code=500)
    finally:
        # Ensure temporary files are removed
        if tmp_video_path and os.path.exists(tmp_video_path):
            try:
                os.remove(tmp_video_path)
                context.logger.debug(f"Removed temporary video file {tmp_video_path}")
            except OSError as e:
                context.logger.info(f"Could not remove temp video file {tmp_video_path} during cleanup: {e}")