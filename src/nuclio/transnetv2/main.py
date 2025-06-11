# /Users/zg/PycharmProjects/CVAT_model_nuclio/src/nuclio/transnetv2/main.py
# -*- coding: utf-8 -*-
"""
Time:     2025/6/9 (实际时间)
Author:   ZhaoQi Cao(Clara) & Gemini Code Assist
Version:  V 2.1 # Changed self.logger.warning to self.logger.warn
File:     main.py
date:     2025/6/11 (实际日期)
Describe: Nuclio handler for TransNetV2, supports video file upload.
"""
import json
import os
import sys
import numpy as np
import tensorflow as tf
import traceback
import tempfile
import shutil
import io
import cgi # For cgi.FieldStorage fallback

from werkzeug.formparser import FormDataParser

# --- TransNetV2 Class Definition (ensure it's complete and correct) ---
class TransNetV2:
    def __init__(self, model_dir=None, context=None):
        if context and hasattr(context, 'logger') and callable(getattr(context.logger, 'info', None)):
            self.logger = context.logger
        else:
            class PrintLogger:
                def info(self, msg, **kwargs): print(f"INFO: {msg}")
                def error(self, msg, **kwargs): print(f"ERROR: {msg}")
                def warn(self, msg, **kwargs): print(f"WARN: {msg}")
                def warning(self, msg, **kwargs): print(f"WARNING: {msg}") # Keep for compatibility if PrintLogger is used elsewhere
                def debug(self, msg, **kwargs): print(f"DEBUG: {msg}")
            self.logger = PrintLogger()
            if context and hasattr(context, 'logger'):
                self.logger.warn("[TransNetV2 Nuclio] context.logger was not standard, using fallback print logger.")

        if model_dir is None:
            model_dir = os.environ.get("MODEL_DIR_NUCLIO", "/opt/nuclio/transnetv2-weights")
            self.logger.info(f"[TransNetV2 Nuclio] Using model_dir: {model_dir}")

        if not os.path.isdir(model_dir):
            self.logger.error(f"[TransNetV2 Nuclio] ERROR: Model directory {model_dir} is not a directory.")
            raise FileNotFoundError(f"[TransNetV2 Nuclio] ERROR: {model_dir} is not a directory.")

        self._input_size = (27, 48, 3)
        try:
            self._model = tf.saved_model.load(model_dir)
            self.logger.info(f"[TransNetV2 Nuclio] Model loaded successfully from {model_dir}.")
        except OSError as exc:
            self.logger.error(f"[TransNetV2 Nuclio] OSError loading model from {model_dir}: {exc}")
            raise IOError(f"[TransNetV2 Nuclio] Files in {model_dir} corrupted/missing.") from exc
        except Exception as e:
            self.logger.error(f"[TransNetV2 Nuclio] Generic error loading model from {model_dir}: {e}")
            raise

    def predict_raw(self, frames: np.ndarray):
        assert len(frames.shape) == 5 and frames.shape[2:] == self._input_size, \
            "[TransNetV2 Nuclio] Input shape must be [batch, frames, height, width, 3]."
        frames = tf.cast(frames, tf.float32)
        logits, dict_ = self._model(frames)
        single_frame_pred = tf.sigmoid(logits)
        all_frames_pred = tf.sigmoid(dict_["many_hot"])
        return single_frame_pred, all_frames_pred

    def predict_frames(self, frames: np.ndarray):
        assert len(frames.shape) == 4 and frames.shape[1:] == self._input_size, \
            "[TransNetV2 Nuclio] Input shape must be [frames, height, width, 3]."
        if frames.shape[0] == 0:
            self.logger.info("[TransNetV2 Nuclio] predict_frames received 0 frames. Returning empty arrays.")
            return np.array([]), np.array([])

        def input_iterator():
            no_padded_frames_start = 25
            no_padded_frames_end = 25 + 50 - (len(frames) % 50 if len(frames) % 50 != 0 else 50)
            start_frame = np.expand_dims(frames[0], 0)
            end_frame = np.expand_dims(frames[-1], 0)
            list_of_arrs = []
            list_of_arrs.extend([start_frame] * no_padded_frames_start)
            list_of_arrs.append(frames)
            list_of_arrs.extend([end_frame] * no_padded_frames_end)
            padded_inputs = np.concatenate(list_of_arrs, axis=0)
            ptr = 0
            while ptr + 100 <= len(padded_inputs):
                out = padded_inputs[ptr:ptr + 100]
                ptr += 50
                yield out[np.newaxis]

        predictions = []
        processed_frames_count = 0
        for inp in input_iterator():
            single_frame_pred, all_frames_pred = self.predict_raw(inp)
            predictions.append((single_frame_pred.numpy()[0, 25:75, 0],
                                all_frames_pred.numpy()[0, 25:75, 0]))
            processed_frames_count = min(len(predictions) * 50, len(frames))
            self.logger.info(f"[TransNetV2 Nuclio] Processing video frames {processed_frames_count}/{len(frames)}")


        if not predictions:
            self.logger.warn( # Changed from warning to warn
                f"[TransNetV2 Nuclio WARNING] No predictions generated for video of length {len(frames)}. Returning zeros.")
            return np.zeros((len(frames),), dtype=np.float32), np.zeros((len(frames),), dtype=np.float32)

        single_frame_pred_list = [p[0] for p in predictions]
        all_frames_pred_list = [p[1] for p in predictions]
        single_frame_pred_concatenated = np.concatenate(single_frame_pred_list)
        all_frames_pred_concatenated = np.concatenate(all_frames_pred_list)
        return single_frame_pred_concatenated[:len(frames)], all_frames_pred_concatenated[:len(frames)]

    def predict_video(self, video_fn: str):
        try:
            import ffmpeg
        except ModuleNotFoundError:
            self.logger.error("[TransNetV2 Nuclio ERROR] ffmpeg-python module not found.")
            raise
        self.logger.info(f"[TransNetV2 Nuclio] Extracting frames from {video_fn}")
        try:
            process = (
                ffmpeg
                .input(video_fn)
                .output("pipe:", format="rawvideo", pix_fmt="rgb24", s="48x27")
                .run_async(pipe_stdout=True, pipe_stderr=True)
            )
            video_stream, err_bytes = process.communicate()
            if process.returncode != 0:
                err_msg = err_bytes.decode(errors='ignore') if err_bytes else "Unknown ffmpeg error"
                self.logger.error(
                    f"[TransNetV2 Nuclio ERROR] ffmpeg failed for {os.path.basename(video_fn)} (code {process.returncode}): {err_msg}")
                return np.array([]), np.array([]), np.array([])
            if err_bytes:
                self.logger.warn( # Changed from warning to warn
                    f"[TransNetV2 Nuclio WARNING] ffmpeg stderr for {os.path.basename(video_fn)}:\n{err_bytes.decode(errors='ignore')}")
            if not video_stream:
                self.logger.error(
                    f"[TransNetV2 Nuclio ERROR] ffmpeg produced no video stream for {os.path.basename(video_fn)}.")
                return np.array([]), np.array([]), np.array([])
        except ffmpeg.Error as e:
            err_msg = e.stderr.decode(errors='ignore') if e.stderr else str(e)
            self.logger.error(f"[TransNetV2 Nuclio ERROR] ffmpeg.Error for {os.path.basename(video_fn)}: {err_msg}")
            return np.array([]), np.array([]), np.array([])
        except Exception as e:
            self.logger.error(
                f"[TransNetV2 Nuclio ERROR] Generic ffmpeg exception for {os.path.basename(video_fn)}: {str(e)}")
            return np.array([]), np.array([]), np.array([])
        try:
            video = np.frombuffer(video_stream, np.uint8).reshape([-1, 27, 48, 3])
        except ValueError as e_reshape:
            self.logger.error(
                f"[TransNetV2 Nuclio ERROR] Reshape error for {os.path.basename(video_fn)}: {e_reshape}. Stream len: {len(video_stream)}")
            return np.array([]), np.array([]), np.array([])
        if video.shape[0] == 0:
            self.logger.error(f"[TransNetV2 Nuclio ERROR] Extracted 0 frames from {os.path.basename(video_fn)}.")
            return np.array([]), np.array([]), np.array([])
        return (video, *self.predict_frames(video))

    @staticmethod
    def predictions_to_scenes(predictions: np.ndarray, threshold: float = 0.5):
        if predictions is None or predictions.size == 0:
            return np.array([], dtype=np.int32)
        predictions_uint8 = (predictions > threshold).astype(np.uint8)
        scenes = []
        t_prev, start = 0, 0
        for i, t_current_frame_pred in enumerate(predictions_uint8):
            if t_prev == 1 and t_current_frame_pred == 0: start = i
            if t_prev == 0 and t_current_frame_pred == 1 and i != 0: scenes.append([start, i])
            t_prev = t_current_frame_pred
        if t_prev == 0 and len(predictions_uint8) > 0 and start < len(predictions_uint8):
            scenes.append([start, len(predictions_uint8) - 1])
        if not scenes and len(predictions_uint8) > 0:
            return np.array([[0, len(predictions_uint8) - 1]], dtype=np.int32)
        return np.array(scenes, dtype=np.int32) if scenes else np.array([], dtype=np.int32)


# --- End of TransNetV2 Class ---

def init_context(context):
    model_dir_env = os.environ.get("MODEL_DIR_NUCLIO", "/opt/nuclio/transnetv2-weights")
    context.logger.info(f"Initializing TransNetV2 model from: {model_dir_env}")
    try:
        model = TransNetV2(model_dir=model_dir_env, context=context)
        setattr(context.user_data, 'model', model)
        context.logger.info("TransNetV2 model loaded and ready.")
    except Exception as e:
        context.logger.error(f"Failed to load TransNetV2 model in init_context: {str(e)}")
        context.logger.error(f"Traceback: {traceback.format_exc()}")
        raise RuntimeError(f"Model loading failed: {str(e)}") from e


def handler(context, event):
    temp_video_path = None
    temp_dir = None
    video_data = None
    original_filename = "default_uploaded_video.mp4"
    info_field_value = None

    context.logger.info(f"--- New Request Received ---")
    context.logger.info(f"Event Content-Type: {event.content_type}")
    context.logger.info(f"Event Body Type: {type(event.body)}")
    context.logger.info(f"Event ID: {event.id if hasattr(event, 'id') else 'N/A'}")
    context.logger.info(f"Event Method: {event.method if hasattr(event, 'method') else 'N/A'}")
    context.logger.info(f"Event Path: {event.path if hasattr(event, 'path') else 'N/A'}")

    if hasattr(event, 'headers'):
        context.logger.info(f"Event Headers (event.headers): {event.headers}")
    else:
        context.logger.info("Event has no 'headers' attribute.")

    if hasattr(event, 'fields'):
        context.logger.info(f"Event Fields (event.fields): {event.fields}")
    else:
        context.logger.info("Event has no 'fields' attribute.")

    try:
        # Check if event.fields is populated by Nuclio
        if hasattr(event, 'fields') and event.fields:
            if 'info' in event.fields:
                info_field_value = str(event.fields['info'])
                context.logger.info(f"Got 'info' field via event.fields: {info_field_value}")

            if 'video_file' in event.fields:
                context.logger.info("Accessing 'video_file' via event.fields")
                video_field = event.fields['video_file']
                current_original_filename = getattr(video_field, 'filename', None)
                if current_original_filename:
                    original_filename = current_original_filename

                if isinstance(video_field, bytes):
                    video_data = video_field
                elif hasattr(video_field, 'file') and hasattr(video_field.file, 'read'):
                    video_data = video_field.file.read()
                elif hasattr(video_field, 'read'):
                    video_data = video_field.read()

                if video_data:
                    context.logger.info(
                        f"Extracted video data ({len(video_data)} bytes) for '{original_filename}' via event.fields.")
                else:
                    context.logger.warn(
                        f"Could not read video data from event.fields['video_file'] (Type: {type(video_field)}).")
            else:
                context.logger.info("'video_file' not found in event.fields keys.")

        # If event.fields didn't yield video_data, and body is bytes, parse manually using Werkzeug
        if not video_data and isinstance(event.body,
                                         bytes) and event.content_type and 'multipart/form-data' in event.content_type:
            context.logger.info(
                "event.fields did not yield video_data or was empty. Attempting manual multipart parsing of event.body with Werkzeug.")
            try:
                context.logger.info(f"Length of event.body before creating BytesIO for Werkzeug: {len(event.body)}")
                body_file_werkzeug = io.BytesIO(event.body)

                if hasattr(body_file_werkzeug, 'read') and hasattr(body_file_werkzeug, 'seek'):
                    try:
                        pos_before_diag = body_file_werkzeug.tell()
                        chunk_diag = body_file_werkzeug.read(256)
                        pos_after_diag = body_file_werkzeug.tell()
                        context.logger.info(f"Werkzeug: Diagnostic read from body_file_werkzeug (first 256 bytes): {chunk_diag!r}")
                        context.logger.info(f"Werkzeug: body_file_werkzeug position before diagnostic read: {pos_before_diag}, after: {pos_after_diag}")
                        body_file_werkzeug.seek(0)
                        context.logger.info(f"Werkzeug: body_file_werkzeug position after seek(0): {body_file_werkzeug.tell()}")
                    except Exception as e_diag_read:
                        context.logger.error(f"Werkzeug: Diagnostic read/seek on body_file_werkzeug failed: {e_diag_read}")

                mimetype_werkzeug = event.content_type
                content_length_str_werkzeug = event.headers.get('Content-Length')

                if not mimetype_werkzeug:
                    context.logger.error("Werkzeug: mimetype (event.content_type) is missing or empty!")
                    raise ValueError("Missing Content-Type for Werkzeug parser")

                if not content_length_str_werkzeug:
                    context.logger.error("Werkzeug: Content-Length header is missing!")
                    raise ValueError("Missing Content-Length for Werkzeug parser")
                else:
                    try:
                        content_length_werkzeug = int(content_length_str_werkzeug)
                    except ValueError:
                        context.logger.error(f"Werkzeug: Could not parse Content-Length '{content_length_str_werkzeug}' to int.")
                        raise ValueError("Invalid Content-Length for Werkzeug parser")

                context.logger.info(f"Werkzeug: Preparing to parse. Mimetype: '{mimetype_werkzeug}', Content-Length: {content_length_werkzeug}, Body stream type: {type(body_file_werkzeug)}, body_file_werkzeug pos: {body_file_werkzeug.tell()}")

                parser_werkzeug = FormDataParser(silent=False)
                _stream, form_data_werkzeug, files_werkzeug = parser_werkzeug.parse(
                    body_file_werkzeug,
                    mimetype_werkzeug,
                    content_length_werkzeug
                )

                context.logger.info(f"Werkzeug parsed form_data keys: {list(form_data_werkzeug.keys())}")
                context.logger.info(f"Werkzeug parsed files keys: {list(files_werkzeug.keys())}")

                if 'info' in form_data_werkzeug:
                    info_field_value = form_data_werkzeug.get('info')
                    if info_field_value:
                        context.logger.info(f"Extracted 'info' field via Werkzeug: {info_field_value}")

                if 'video_file' in files_werkzeug:
                    file_storage_item = files_werkzeug.get('video_file')
                    if file_storage_item:
                        video_data = file_storage_item.read()
                        original_filename = file_storage_item.filename
                        context.logger.info(
                            f"Extracted '{original_filename}' ({len(video_data)} bytes) using Werkzeug.")
                    else:
                        context.logger.warn("'video_file' key present but item is None in files parsed by Werkzeug.")
                else:
                    context.logger.warn("'video_file' not found in files parsed by Werkzeug.")

            except Exception as e_werkzeug_parse:
                context.logger.error(f"Error during manual multipart parsing with Werkzeug: {str(e_werkzeug_parse)}")
                context.logger.error(f"Traceback for Werkzeug: {traceback.format_exc()}")
                context.logger.error(f"Mimetype for Werkzeug during error: {event.content_type}")
                context.logger.error(
                    f"Content-Length for Werkzeug during error: {event.headers.get('Content-Length', 'Not Found')}")

        # Fallback to cgi.FieldStorage if Werkzeug didn't get video_data
        if not video_data and isinstance(event.body, bytes) and event.content_type and 'multipart/form-data' in event.content_type:
            context.logger.info("Werkzeug failed or did not find video_data. Attempting with cgi.FieldStorage as a diagnostic.")
            try:
                context.logger.info(f"Length of event.body before creating BytesIO for CGI: {len(event.body)}")
                body_file_cgi = io.BytesIO(event.body)
                body_file_cgi.seek(0)

                cgi_headers = {
                    'content-type': event.content_type,
                    'content-length': str(len(event.body))
                }
                environ_cgi = {'REQUEST_METHOD': 'POST',
                               'CONTENT_TYPE': event.content_type,
                               'CONTENT_LENGTH': str(len(event.body))}


                context.logger.info(f"CGI: Preparing to parse. Headers: {cgi_headers}, Environ subset: {environ_cgi}, body_file_cgi pos: {body_file_cgi.tell()}")

                fs = cgi.FieldStorage(fp=body_file_cgi, headers=cgi_headers, environ=environ_cgi)

                context.logger.info(f"cgi.FieldStorage parsed keys: {list(fs.keys())}")

                if 'info' in fs:
                    info_val_cgi = fs.getvalue('info')
                    context.logger.info(f"cgi.FieldStorage: 'info' field value: {info_val_cgi}")
                    if not info_field_value:
                        info_field_value = info_val_cgi


                if 'video_file' in fs:
                    video_file_item_cgi = fs['video_file']
                    if isinstance(video_file_item_cgi, list):
                        video_file_item_cgi = video_file_item_cgi[0]

                    if hasattr(video_file_item_cgi, 'filename') and video_file_item_cgi.filename:
                        original_filename_cgi = video_file_item_cgi.filename
                        video_data_cgi = video_file_item_cgi.file.read()
                        context.logger.info(
                            f"Extracted '{original_filename_cgi}' ({len(video_data_cgi)} bytes) using cgi.FieldStorage.")
                        video_data = video_data_cgi
                        original_filename = original_filename_cgi
                    else:
                        context.logger.warn("cgi.FieldStorage: 'video_file' item found but no filename or data could be read properly.")
                else:
                    context.logger.warn("'video_file' not found by cgi.FieldStorage.")

            except Exception as e_cgi:
                context.logger.error(f"Error during cgi.FieldStorage parsing: {str(e_cgi)}")
                context.logger.error(f"Traceback for CGI: {traceback.format_exc()}")


        elif not video_data:
            context.logger.warn(
                "Video data not found via event.fields and manual parsing prerequisites not met (e.g., event.body not bytes or no multipart content-type).")

        if not video_data:
            if isinstance(event.body, bytes):
                body_len = len(event.body)
                log_limit = 256
                context.logger.warn(
                    f"Final check: Raw event.body (first {min(body_len, log_limit)} of {body_len} bytes): {event.body[:log_limit]!r}")
            elif event.body is not None:
                context.logger.warn(f"Final check: event.body is of type {type(event.body)}. Value (first 200 chars): {str(event.body)[:200]}")
            else:
                context.logger.warn("Final check: event.body is None.")

            context.logger.error("Critical: Failed to extract 'video_file' data after trying all available methods.")
            return context.Response(
                body='Error: Missing "video_file" in form-data or unrecognized format (all methods failed).',
                content_type='text/plain', status_code=400)

        context.logger.info(
            f"Proceeding with video data for filename '{original_filename}', size: {len(video_data)} bytes.")

        temp_dir = tempfile.mkdtemp(prefix="nuclio_video_")
        base_fn, file_ext_fn = os.path.splitext(original_filename)
        safe_basename = "".join(c if c.isalnum() or c in ['.', '-', '_'] else '_' for c in base_fn)
        file_ext = file_ext_fn.lower() if file_ext_fn else '.mp4'
        temp_video_filename = f"{safe_basename}{file_ext}"
        if not safe_basename:
            temp_video_filename = f"uploaded_video{file_ext}"

        temp_video_path = os.path.join(temp_dir, temp_video_filename)

        with open(temp_video_path, 'wb') as f:
            f.write(video_data)
        context.logger.info(
            f"Video '{original_filename}' (saved as '{temp_video_filename}') temporarily to: {temp_video_path}")

        model = getattr(context.user_data, 'model')
        video_frames, single_frame_predictions, _ = model.predict_video(temp_video_path)

        if video_frames is None or video_frames.size == 0:
            context.logger.error(f"predict_video returned no frames for {original_filename} (temp: {temp_video_path}).")
            return context.Response(body=f'Error: TransNetV2 failed to process video {original_filename} (no frames).',
                                    content_type='text/plain', status_code=500)

        if single_frame_predictions is None:
            context.logger.error(
                f"predict_video returned None for single_frame_predictions for {original_filename} (temp: {temp_video_path}).")
            return context.Response(
                body=f'Error: TransNetV2 failed to process video {original_filename} (no predictions).',
                content_type='text/plain', status_code=500)

        scenes = model.predictions_to_scenes(single_frame_predictions)
        scenes_list = scenes.tolist() if scenes.size > 0 else []

        response_data = {
            'scenes': scenes_list,
            'original_filename': original_filename,
            'total_frames_in_video': len(video_frames) if video_frames is not None else 0,
            'info_field_received': info_field_value
        }
        context.logger.info(f"Successfully processed '{original_filename}', found {len(scenes_list)} scenes.")
        return context.Response(body=json.dumps(response_data),
                                content_type='application/json',
                                status_code=200)

    except Exception as e:
        context.logger.error(f"Unhandled exception in handler: {str(e)}")
        context.logger.error(f"Traceback: {traceback.format_exc()}")
        return context.Response(body=f'Error: Internal server error during processing: {str(e)}',
                                content_type='text/plain',
                                status_code=500)
    finally:
        if temp_dir and os.path.exists(temp_dir):
            try:
                shutil.rmtree(temp_dir)
                context.logger.info(f"Cleaned up temporary directory: {temp_dir}")
            except Exception as e_clean:
                context.logger.error(f"Error cleaning up temporary directory {temp_dir}: {e_clean}")
        elif temp_video_path and os.path.exists(temp_video_path): # This case might be redundant if temp_dir is always created
            try:
                # Ensure temp_video_path is within temp_dir before attempting separate removal
                # However, if temp_dir was not created but temp_video_path was (unlikely with current logic),
                # this could be a fallback. Given current logic, rmtree on temp_dir should suffice.
                if not (temp_dir and temp_video_path.startswith(os.path.realpath(temp_dir))):
                    os.remove(temp_video_path)
                    context.logger.info(f"Cleaned up temporary file (outside temp_dir logic): {temp_video_path}")
            except Exception as e_clean_file:
                context.logger.error(f"Error cleaning up temporary file {temp_video_path}: {e_clean_file}")