# -*- coding: utf-8 -*-
"""
Time:     2025/6/9 15:23
Author:   ZhaoQi Cao(Clara)
Version:  V 1.1 # Corrected logger usage and exception handling
File:     main.py
date:     2025/6/9
Describe: Write during the python at Tianjin
GitHub link: https://github.com/caozhaoqi
Blog link: https://caozhaoqi.github.io
WeChat Official Account: 码间拾遗（Code Snippets）
Power by macOS on Mac mini m4(2024)
"""
import json
import os
import sys
import numpy as np
import tensorflow as tf
import traceback # Added for detailed exception logging


# nuclio: ignore
# The TransNetV2 class definition would be here.
# For brevity, I'm assuming it's the class from your 'inference/transnetv2.py'
# In a real deployment, you'd package 'inference/transnetv2.py' or ensure the class is importable.

# Placeholder for TransNetV2 class - In a real Nuclio function,
# you would include the full class definition from your inference/transnetv2.py
# or package it appropriately.
class TransNetV2:
    def __init__(self, model_dir=None, context=None):
        # Use context.logger if available, otherwise default to print
        if context and hasattr(context, 'logger') and callable(getattr(context.logger, 'info', None)):
            self.logger = context.logger
        else:
            # Fallback logger if context.logger is not standard
            class PrintLogger:
                def info(self, msg, **kwargs): print(f"INFO: {msg}")
                def error(self, msg, **kwargs): print(f"ERROR: {msg}")
                def warn(self, msg, **kwargs): print(f"WARN: {msg}") # Alias for warning
                def warning(self, msg, **kwargs): print(f"WARNING: {msg}")
                def debug(self, msg, **kwargs): print(f"DEBUG: {msg}")
            self.logger = PrintLogger()
            if context and hasattr(context, 'logger'):
                 self.logger.warn("[TransNetV2 Nuclio] context.logger was not standard, using fallback print logger.")


        if model_dir is None:
            # Default path within Nuclio container, can be overridden by env var
            model_dir = os.environ.get("MODEL_DIR_NUCLIO", "/opt/nuclio/transnetv2-weights")
            self.logger.info(f"[TransNetV2 Nuclio] Using model_dir: {model_dir}")

        if not os.path.isdir(model_dir):
            # Corrected logger call
            self.logger.error(f"[TransNetV2 Nuclio] ERROR: Model directory {model_dir} is not a directory.")
            raise FileNotFoundError(f"[TransNetV2 Nuclio] ERROR: {model_dir} is not a directory.")

        self._input_size = (27, 48, 3)
        try:
            self._model = tf.saved_model.load(model_dir)
            # Corrected logger call
            self.logger.info(f"[TransNetV2 Nuclio] Model loaded successfully from {model_dir}.")
        except OSError as exc:
            # Corrected logger call
            self.logger.error(f"[TransNetV2 Nuclio] OSError loading model from {model_dir}: {exc}")
            raise IOError(f"[TransNetV2 Nuclio] Files in {model_dir} corrupted/missing.") from exc
        except Exception as e:
            # Corrected logger call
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
            # Corrected logger call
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
            # Corrected logger call (using .info for progress, assuming print handles \r correctly)
            if isinstance(self.logger, print): # Special handling for print to avoid extra newlines with end=""
                 print(f"\r[TransNetV2 Nuclio] Processing video frames {processed_frames_count}/{len(frames)}", end="")
            else:
                 self.logger.info(f"[TransNetV2 Nuclio] Processing video frames {processed_frames_count}/{len(frames)}") # Nuclio logger might not handle \r well

        if len(frames) > 0:
            if isinstance(self.logger, print): print("") # Newline after processing if using print
            # else: self.logger.info("") # No need for empty log with proper logger

        if not predictions:
            # Corrected logger call
            self.logger.warning(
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
            # Corrected logger call
            self.logger.error("[TransNetV2 Nuclio ERROR] ffmpeg-python module not found.")
            raise
        # Corrected logger call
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
                # Corrected logger call
                self.logger.error(
                    f"[TransNetV2 Nuclio ERROR] ffmpeg failed for {os.path.basename(video_fn)} (code {process.returncode}): {err_msg}")
                return np.array([]), np.array([]), np.array([])
            if err_bytes:
                # Corrected logger call
                self.logger.warning(
                    f"[TransNetV2 Nuclio WARNING] ffmpeg stderr for {os.path.basename(video_fn)}:\n{err_bytes.decode(errors='ignore')}")
            if not video_stream:
                # Corrected logger call
                self.logger.error(
                    f"[TransNetV2 Nuclio ERROR] ffmpeg produced no video stream for {os.path.basename(video_fn)}.")
                return np.array([]), np.array([]), np.array([])
        except ffmpeg.Error as e:
            err_msg = e.stderr.decode(errors='ignore') if e.stderr else str(e)
            # Corrected logger call
            self.logger.error(f"[TransNetV2 Nuclio ERROR] ffmpeg.Error for {os.path.basename(video_fn)}: {err_msg}")
            return np.array([]), np.array([]), np.array([])
        except Exception as e:
            # Corrected logger call
            self.logger.error(
                f"[TransNetV2 Nuclio ERROR] Generic ffmpeg exception for {os.path.basename(video_fn)}: {str(e)}")
            return np.array([]), np.array([]), np.array([])

        try:
            video = np.frombuffer(video_stream, np.uint8).reshape([-1, 27, 48, 3])
        except ValueError as e_reshape:
            # Corrected logger call
            self.logger.error(
                f"[TransNetV2 Nuclio ERROR] Reshape error for {os.path.basename(video_fn)}: {e_reshape}. Stream len: {len(video_stream)}")
            return np.array([]), np.array([]), np.array([])
        if video.shape[0] == 0:
            # Corrected logger call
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
        if t_prev == 0 and len(predictions_uint8) > 0 and start < len(predictions_uint8): # Ensure start is valid index
            scenes.append([start, len(predictions_uint8) - 1])
        if not scenes and len(predictions_uint8) > 0:
            return np.array([[0, len(predictions_uint8) - 1]], dtype=np.int32)
        return np.array(scenes, dtype=np.int32) if scenes else np.array([], dtype=np.int32)


# --- End of TransNetV2 Class Placeholder ---

def init_context(context):
    """Nuclio init_context: Called once when the function is initialized."""
    model_dir_env = os.environ.get("MODEL_DIR_NUCLIO", "/opt/nuclio/transnetv2-weights")
    context.logger.info(f"Initializing TransNetV2 model from: {model_dir_env}")
    try:
        model = TransNetV2(model_dir=model_dir_env, context=context)
        setattr(context.user_data, 'model', model)
        context.logger.info("TransNetV2 model loaded and ready.")
    except Exception as e:
        # Corrected exception logging
        context.logger.error(f"Failed to load TransNetV2 model in init_context: {str(e)}")
        context.logger.error(f"Traceback: {traceback.format_exc()}")
        # Critical error, function should not become ready
        raise RuntimeError(f"Model loading failed: {str(e)}") from e


def handler(context, event):
    """Nuclio handler: Called for each request."""
    try:
        body_data = event.body
        if isinstance(body_data, bytes):
            body_data = body_data.decode('utf-8')

        body = json.loads(body_data)
        video_path = body.get('video_path')

        if not video_path:
            context.logger.warn("Request missing 'video_path'") # Use warn for client errors
            return context.Response(body='Error: Missing video_path in request body',
                                    content_type='text/plain',
                                    status_code=400)

        context.logger.info(f"Processing video: {video_path}")

        if not os.path.exists(video_path):
            context.logger.error(f"Video file not found by Nuclio at: {video_path}")
            return context.Response(body=f'Error: Video file not found at {video_path} by server.',
                                    content_type='text/plain',
                                    status_code=404)

        model = getattr(context.user_data, 'model')
        video_frames, single_frame_predictions, _ = model.predict_video(video_path)

        if video_frames is None or video_frames.size == 0:
            context.logger.error(f"predict_video returned no frames for {video_path}.")
            return context.Response(body=f'Error: TransNetV2 failed to process video {video_path} (no frames).',
                                    content_type='text/plain',
                                    status_code=500)

        if single_frame_predictions is None:
            context.logger.error(f"predict_video returned None for single_frame_predictions for {video_path}.")
            return context.Response(body=f'Error: TransNetV2 failed to process video {video_path} (no predictions).',
                                    content_type='text/plain',
                                    status_code=500)

        scenes = model.predictions_to_scenes(single_frame_predictions)
        scenes_list = scenes.tolist() if scenes.size > 0 else []

        response_data = {
            'scenes': scenes_list,
            'source_video_path': video_path,
            'total_frames_in_video': len(video_frames) if video_frames is not None else 0
        }
        context.logger.info(f"Successfully processed {video_path}, found {len(scenes_list)} scenes.")
        return context.Response(body=json.dumps(response_data),
                                content_type='application/json',
                                status_code=200)

    except json.JSONDecodeError as e:
        context.logger.error(f"JSON decode error: {str(e)}. Body: {event.body}")
        return context.Response(body=f'Error: Invalid JSON in request: {str(e)}',
                                content_type='text/plain',
                                status_code=400)
    except FileNotFoundError as e:
        context.logger.error(f"FileNotFoundError in handler: {str(e)}")
        context.logger.error(f"Traceback: {traceback.format_exc()}")
        return context.Response(body=f'Error: File not found by server - {str(e)}', content_type='text/plain', status_code=404)
    except ModuleNotFoundError as e:
        context.logger.error(f"Server-side ModuleNotFoundError: {str(e)}")
        context.logger.error(f"Traceback: {traceback.format_exc()}")
        return context.Response(body=f'Error: Server dependency missing - {str(e)}', content_type='text/plain',
                                status_code=500)
    except Exception as e:
        context.logger.error(f"Unhandled exception in handler: {str(e)}")
        context.logger.error(f"Traceback: {traceback.format_exc()}")
        return context.Response(body=f'Error: Internal server error during processing: {str(e)}',
                                content_type='text/plain',
                                status_code=500)